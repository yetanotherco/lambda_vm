//! One WHIR round: sample queries, open the current codeword's blocks, fold them
//! locally, and check they match the committed successor.
//!
//! The successor is committed before the queries are drawn, so it cannot be
//! chosen to match. Consistency holds only where the queries land.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::merkle_tree::cap::CappedRoot;
use math::{
    field::{
        element::FieldElement,
        traits::{IsFFTField, IsField, IsPrimeField, IsSubFieldOf},
    },
    traits::AsBytes,
};

use crate::{
    Error,
    whir::Domain,
    whir_commit::{
        CodewordCommitment, Commitment, CosetOpening, LeafOrder, fold_coset, leaf_and_slot,
        verify_joint_opening_capped, verify_opening_capped,
    },
    whir_hash::WhirHash,
};

type Backend<F, H> = <H as WhirHash>::Backend<F>;

/// How hard a round is to cheat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundConfig {
    /// Positions checked. Each one an inconsistent prover must get lucky on.
    pub num_queries: usize,
    /// `k`: the codeword folds by `2^k` and blocks hold `2^k` values.
    pub log_folding: usize,
}

/// How a tree's openings are authenticated in a round.
///
/// A tree is authenticated ONCE: tree 0 by the
/// cap its first opening in round 0 carries, and tree `t ≥ 1` by the cap its
/// first opening as round `t − 1`'s SUCCESSOR carries. Round `t` then opens
/// tree `t` as its current tree against that stored check, and never re-reads
/// a cap from its own first opening.
#[derive(Clone, Copy, Debug)]
pub enum TreeCheck<'a> {
    /// Authenticated in an earlier round.
    Checked(CappedRoot<'a, Commitment>),
    /// Owned by this round: its first opening carries its cap of height
    /// `cap_height` (none at 0). `leaves` is where the tree puts its blocks:
    /// the chain's [`LeafOrder`] for a round-0 tree, natural for a successor.
    Owner {
        root: &'a Commitment,
        cap_height: usize,
        leaves: LeafOrder,
    },
}

impl<'a> TreeCheck<'a> {
    /// The tree position of block `index` in this tree of `2^depth` leaves.
    /// A tree checked in an earlier round is a successor's, in natural order.
    pub(crate) fn position(&self, index: usize, depth: usize) -> usize {
        match self {
            TreeCheck::Checked(_) => index,
            TreeCheck::Owner { leaves, .. } => leaves.position(index, depth),
        }
    }

    /// The tree's check and the siblings of `first`, the tree's first opening
    /// in this round.
    ///
    /// An [`Owner`](Self::Owner) tree's cap is split off `first`'s path and
    /// authenticated against the root here — once, before any opening of the
    /// tree is checked against it. At `cap_height = 0` there is no cap: the
    /// whole path is siblings, and the per-query check enforces its length.
    /// A [`Checked`](Self::Checked) tree must have the depth this round
    /// derives, and `first` carries no cap: its whole path is siblings.
    pub(crate) fn open<C, H>(
        self,
        depth: usize,
        first: &'a CosetOpening<C>,
    ) -> Result<(CappedRoot<'a, Commitment>, &'a [Commitment]), Error>
    where
        C: IsField + 'static,
        FieldElement<C>: AsBytes + Sync + Send,
        H: WhirHash,
    {
        let path = first.proof.merkle_path.as_slice();
        match self {
            TreeCheck::Checked(check) => {
                if check.depth() != depth {
                    return Err(Error::CapRejected);
                }
                Ok((check, path))
            }
            TreeCheck::Owner {
                root,
                cap_height: 0,
                ..
            } => Ok((CappedRoot::uncapped(root, depth), path)),
            TreeCheck::Owner {
                root, cap_height, ..
            } => CappedRoot::from_owner::<Backend<C, H>>(root, path, depth, cap_height)
                .ok_or(Error::CapRejected),
        }
    }
}

/// What the verifier already knows about the two codewords: how the current
/// tree is authenticated, the successor's root, how the successor was blocked,
/// and its cap height.
#[derive(Clone, Copy, Debug)]
pub struct RoundCommitments<'a> {
    pub current: TreeCheck<'a>,
    pub next_root: &'a Commitment,
    /// Leaves in the successor's tree, needed to locate a position in it.
    pub next_num_leaves: usize,
    /// The successor tree's cap height. Its cap rides this round's first
    /// successor opening, which is that tree's first opening in proof order.
    pub next_cap_height: usize,
}

/// The cap heights a round opens its two trees under (prover side).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundCaps {
    /// The current tree's cap height.
    pub current: usize,
    /// True when this round's first current opening is the current tree's
    /// first opening in proof order (round 0), and so carries its cap.
    pub current_owner: bool,
    /// The successor tree's cap height. The successor is always owned by the
    /// round that commits it.
    pub next: usize,
}

/// The openings one round sends.
///
/// The two value fields differ in the first round of a chain: the committed
/// codeword is base-field, because a trace is, while its successor has been
/// folded with an extension challenge. Later rounds have `C = N`.
#[derive(
    Clone,
    Debug,
    serde::Serialize,
    serde::Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[serde(bound = "")]
pub struct RoundProof<C: IsField, N: IsField> {
    /// Per query: the block of the current codeword that folds onto the query.
    pub current: Vec<CosetOpening<C>>,
    /// Per query: the successor block holding the folded value.
    pub next: Vec<CosetOpening<N>>,
}

/// Grouped round 0 uses one transcript query set for all round-0 trees.
/// `current[i]` holds one block per tree in tree order at query `i`.
/// Each tree's cap rides its first opening, `current[0][p]`.
#[derive(
    Clone,
    Debug,
    serde::Serialize,
    serde::Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[serde(bound = "")]
pub struct GroupedRoundProof<C: IsField, N: IsField> {
    /// Per query: one block per round-0 tree, in tree order.
    pub current: Vec<Vec<CosetOpening<C>>>,
    /// Per query: the successor block holding the folded value. Empty when
    /// round 0 is the last round.
    pub next: Vec<CosetOpening<N>>,
}

/// Draws the query positions. Both sides run this on the same transcript.
///
/// Positions index the *folded* codeword, which is also the block index of the
/// current one.
pub(crate) fn sample_queries<F, T>(
    transcript: &mut T,
    num_queries: usize,
    bound: usize,
) -> Vec<usize>
where
    F: IsField,
    T: IsTranscript<F>,
{
    (0..num_queries)
        .map(|_| transcript.sample_u64(bound as u64) as usize)
        .collect()
}

/// Produces the openings for one round.
///
/// `current` and `next` must already be committed, and `next` must be the fold
/// of `current` by `alphas` — [`verify`] is what checks that claim.
///
/// `caps` is the Merkle cap each tree is opened under ([`RoundCaps`]); the
/// default is no cap on either.
pub fn prove<C, N, T, H>(
    current: &CodewordCommitment<C, H>,
    next: &CodewordCommitment<N, H>,
    config: &RoundConfig,
    caps: RoundCaps,
    transcript: &mut T,
) -> Result<RoundProof<C, N>, Error>
where
    C: IsField + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    FieldElement<N>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
    H: WhirHash,
{
    // The transcript squeezes that choose the indices, and the map onto the
    // successor's leaves. Host work, and the only part of a round's openings
    // that is not `open_many`.
    let __wq_sample = crate::whir_split::mark();
    let queries = sample_queries(transcript, config.num_queries, current.num_leaves());

    let leaves: Vec<usize> = queries
        .iter()
        .map(|q| leaf_and_slot(*q, next.num_leaves()).0)
        .collect();
    crate::whir_split::add(&crate::whir_split::QUERY_SAMPLE, __wq_sample);

    Ok(RoundProof {
        current: current.open_many_capped(&queries, caps.current, caps.current_owner)?,
        next: next.open_many_capped(&leaves, caps.next, true)?,
    })
}

/// The successor value a query's fold must land on: slot `slot` of a
/// successor opening, which must hold exactly one block of the successor's
/// word, `folded / successor_leaves` values (`2^k` of the next round). The
/// leaf hash binds whatever the opening holds, so a block of another width
/// authenticates; its width is held here, where the slot is read.
fn successor_value<N: IsField>(
    values: &[FieldElement<N>],
    folded: usize,
    successor_leaves: usize,
    slot: usize,
) -> Result<&FieldElement<N>, Error> {
    let expected = folded
        .checked_div(successor_leaves)
        .filter(|w| w * successor_leaves == folded)
        .ok_or(Error::NotPowerOfTwo(successor_leaves))?;
    if values.len() != expected {
        return Err(Error::SuccessorWidth {
            expected,
            got: values.len(),
        });
    }
    values.get(slot).ok_or(Error::QueryOutOfRange {
        index: slot,
        bound: values.len(),
    })
}

/// Checks a round against the two commitments.
///
/// Re-derives the queries from the transcript, so the prover could not have
/// chosen them. Returns the successor tree's authenticated check, which the
/// next round opens its current tree against.
///
/// ⚠ ORDER. The opening counts are checked before any opening is indexed or
/// any cap is read, so a proof with too few openings is refused and never
/// panics.
pub fn verify<'a, F, C, N, T, H>(
    proof: &'a RoundProof<C, N>,
    commitments: RoundCommitments<'a>,
    domain: &Domain<F>,
    alphas: &[FieldElement<N>],
    config: &RoundConfig,
    transcript: &mut T,
) -> Result<CappedRoot<'a, Commitment>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<C> + IsSubFieldOf<N>,
    C: IsField + IsSubFieldOf<N> + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    FieldElement<N>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
    H: WhirHash,
{
    if alphas.len() != config.log_folding {
        return Err(Error::VariableCountMismatch {
            expected: config.log_folding,
            got: alphas.len(),
        });
    }
    if proof.current.len() != config.num_queries || proof.next.len() != config.num_queries {
        return Err(Error::QueryCountMismatch {
            expected: config.num_queries,
            got: proof.current.len().min(proof.next.len()),
        });
    }

    let num_leaves = domain.size() >> config.log_folding;
    let current_depth = num_leaves.trailing_zeros() as usize;
    if !commitments.next_num_leaves.is_power_of_two() {
        return Err(Error::NotPowerOfTwo(commitments.next_num_leaves));
    }
    let next_depth = commitments.next_num_leaves.trailing_zeros() as usize;

    // Both trees' checks, each built once from the tree's first opening —
    // after the count guard above, so index 0 exists (M2). With no openings
    // (`num_queries == 0`) no cap exists either: `CapPolicy::height` is 0 for
    // an unopened tree, and the successor's check is its bare root.
    let (current_check, current_first, next_check, next_first) =
        match (proof.current.first(), proof.next.first()) {
            (Some(cur), Some(nxt)) => {
                let (current_check, current_first) =
                    commitments.current.open::<C, H>(current_depth, cur)?;
                let (next_check, next_first) = TreeCheck::Owner {
                    root: commitments.next_root,
                    cap_height: commitments.next_cap_height,
                    leaves: LeafOrder::Natural,
                }
                .open::<N, H>(next_depth, nxt)?;
                (current_check, current_first, next_check, next_first)
            }
            _ => {
                if commitments.next_cap_height != 0 {
                    return Err(Error::CapRejected);
                }
                return Ok(CappedRoot::uncapped(commitments.next_root, next_depth));
            }
        };

    let queries = sample_queries(transcript, config.num_queries, num_leaves);

    for (i, (&q, (cur, nxt))) in queries
        .iter()
        .zip(proof.current.iter().zip(&proof.next))
        .enumerate()
    {
        let (cur_siblings, nxt_siblings) = if i == 0 {
            (current_first, next_first)
        } else {
            (
                cur.proof.merkle_path.as_slice(),
                nxt.proof.merkle_path.as_slice(),
            )
        };
        let at = commitments.current.position(q, current_depth);
        if !verify_opening_capped::<C, H>(&current_check, at, cur, cur_siblings) {
            return Err(Error::OpeningRejected { query: i });
        }
        let (leaf, slot) = leaf_and_slot(q, commitments.next_num_leaves);
        if !verify_opening_capped::<N, H>(&next_check, leaf, nxt, nxt_siblings) {
            return Err(Error::OpeningRejected { query: i });
        }

        let folded = fold_coset::<F, C, N>(&cur.values, domain, q, alphas)?;
        let claimed = successor_value(&nxt.values, num_leaves, commitments.next_num_leaves, slot)?;
        if folded != *claimed {
            return Err(Error::FoldInconsistent { query: i });
        }
    }

    Ok(next_check)
}

/// Produces round 0's openings in a grouped chain: every round-0 tree opened
/// at ONE position set, drawn once, and the successor at the same positions'
/// leaves — or no successor block when round 0 is the last round.
///
/// Each tree is owned by this round (round 0), so each carries its cap on its
/// first opening, `current[0][p]`.
pub fn prove_grouped<C, N, T, H>(
    current: &[&CodewordCommitment<C, H>],
    next: Option<&CodewordCommitment<N, H>>,
    config: &RoundConfig,
    caps: RoundCaps,
    transcript: &mut T,
) -> Result<GroupedRoundProof<C, N>, Error>
where
    C: IsField + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    FieldElement<N>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
    H: WhirHash,
{
    let first = current.first().ok_or(Error::GroupedShape(
        crate::whir_chain::GroupedShape::RunWidth { polys: 0 },
    ))?;
    let __wq_sample = crate::whir_split::mark();
    let queries = sample_queries(transcript, config.num_queries, first.num_leaves());
    let leaves: Vec<usize> = match next {
        Some(next) => queries
            .iter()
            .map(|q| leaf_and_slot(*q, next.num_leaves()).0)
            .collect(),
        None => Vec::new(),
    };
    crate::whir_split::add(&crate::whir_split::QUERY_SAMPLE, __wq_sample);

    let mut rows: Vec<Vec<CosetOpening<C>>> = (0..queries.len())
        .map(|_| Vec::with_capacity(current.len()))
        .collect();
    // Each tree past the first is an `open_many` call a per-polynomial round 0
    // does not make: arm F's identity counts it.
    crate::whir_split::bump_by(
        &crate::whir_split::GROUPED_TREES,
        current.len().saturating_sub(1) as u64,
    );
    for tree in current {
        let opened = tree.open_many_capped(&queries, caps.current, caps.current_owner)?;
        for (row, opening) in rows.iter_mut().zip(opened) {
            row.push(opening);
        }
    }
    let next = match next {
        Some(next) => next.open_many_capped(&leaves, caps.next, true)?,
        None => Vec::new(),
    };
    Ok(GroupedRoundProof {
        current: rows,
        next,
    })
}

/// Produces round 0's openings in a grouped chain at `queries`, positions
/// the caller drew: every round-0 tree opened there and no successor block —
/// the round form's round 0 ([`crate::whir_chain::RoundForm::Whir`]), whose
/// successor is checked through its claims. Each tree is owned by this round,
/// so each carries its cap on its first opening, `current[0][p]`.
pub(crate) fn prove_grouped_at<C, N, H>(
    current: &[&CodewordCommitment<C, H>],
    queries: &[usize],
    caps: RoundCaps,
) -> Result<GroupedRoundProof<C, N>, Error>
where
    C: IsField + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    H: WhirHash,
{
    if current.is_empty() {
        return Err(Error::GroupedShape(
            crate::whir_chain::GroupedShape::RunWidth { polys: 0 },
        ));
    }
    let mut rows: Vec<Vec<CosetOpening<C>>> = (0..queries.len())
        .map(|_| Vec::with_capacity(current.len()))
        .collect();
    crate::whir_split::bump_by(
        &crate::whir_split::GROUPED_TREES,
        current.len().saturating_sub(1) as u64,
    );
    for tree in current {
        let opened = tree.open_many_capped(queries, caps.current, caps.current_owner)?;
        for (row, opening) in rows.iter_mut().zip(opened) {
            row.push(opening);
        }
    }
    Ok(GroupedRoundProof {
        current: rows,
        next: Vec::new(),
    })
}

/// Where a grouped round 0's folds must land: the committed successor, or,
/// when round 0 is the chain's last round, the constant the prover sent, or
/// — under the round form ([`crate::whir_chain::RoundForm::Whir`]) — nowhere
/// here: each query's fold value is handed back as a claim on the successor
/// ([`Claims`](Self::Claims)).
#[derive(Debug)]
pub enum GroupedEnd<'a, N: IsField> {
    Successor {
        root: &'a Commitment,
        /// Leaves in the successor's tree.
        num_leaves: usize,
        cap_height: usize,
    },
    Final(&'a FieldElement<N>),
    /// No successor block is opened; each query's `(position, fold value)`
    /// is written to the caller's list, in query order.
    Claims,
}

// By hand: a derive would ask `N: Copy`, and the variants hold references.
impl<N: IsField> Clone for GroupedEnd<'_, N> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<N: IsField> Copy for GroupedEnd<'_, N> {}

/// The shape a grouped round 0's openings must have, checked whole before any
/// of them is indexed, zipped or hashed: `queries` queries,
/// each exactly `trees` blocks of exactly `block` values, and `successors`
/// successor blocks (one a query, or none on a final round).
fn check_grouped_shape<C: IsField, N: IsField>(
    proof: &GroupedRoundProof<C, N>,
    trees: usize,
    block: usize,
    queries: usize,
    successors: usize,
) -> Result<(), Error> {
    use crate::whir_chain::GroupedShape;
    if proof.current.len() != queries {
        return Err(Error::GroupedShape(GroupedShape::Queries {
            expected: queries,
            got: proof.current.len(),
        }));
    }
    if proof.next.len() != successors {
        return Err(Error::GroupedShape(GroupedShape::SuccessorBlocks {
            expected: successors,
            got: proof.next.len(),
        }));
    }
    for (query, blocks) in proof.current.iter().enumerate() {
        if blocks.len() != trees {
            return Err(Error::GroupedShape(GroupedShape::BlocksPerQuery {
                query,
                expected: trees,
                got: blocks.len(),
            }));
        }
        for (tree, opening) in blocks.iter().enumerate() {
            if opening.values.len() != block {
                return Err(Error::GroupedShape(GroupedShape::BlockWidth {
                    query,
                    tree,
                    expected: block,
                    got: opening.values.len(),
                }));
            }
        }
    }
    Ok(())
}

/// The coefficients a grouped round 0 combines its trees' blocks with:
/// `eq(ρ, p)` for each tree `p` ([`crate::whir_chain::eq_index`]). Only the
/// `trees` present slots: an absent slot is zero and has no block.
pub(crate) fn combine_weights<N: IsField>(
    rho: &[FieldElement<N>],
    trees: usize,
) -> Vec<FieldElement<N>> {
    #[cfg(test)]
    if crate::whir_chain::grouped_faults::get()
        == crate::whir_chain::grouped_faults::Fault::SwapRhoInCombine
    {
        let swapped: Vec<FieldElement<N>> = rho.iter().rev().cloned().collect();
        return (0..trees)
            .map(|p| crate::whir_chain::eq_index(&swapped, p))
            .collect();
    }
    (0..trees)
        .map(|p| crate::whir_chain::eq_index(rho, p))
        .collect()
}

/// `Σ_p eqs[p]·block_p`, value by value: the one `2^k0` block a grouped round
/// 0 folds. The base values are lifted here, and only from the blocks the
/// trees authenticate. Widths were checked before ([`check_grouped_shape`]).
pub(crate) fn combine_blocks<C, N>(
    blocks: &[CosetOpening<C>],
    eqs: &[FieldElement<N>],
) -> Vec<FieldElement<N>>
where
    C: IsField + IsSubFieldOf<N>,
    N: IsField,
{
    let width = blocks.first().map_or(0, |b| b.values.len());
    (0..width)
        .map(|t| {
            blocks
                .iter()
                .zip(eqs)
                .fold(FieldElement::<N>::zero(), |acc, (block, eq)| {
                    acc + &block.values[t] * eq
                })
        })
        .collect()
}

/// Verify grouped round 0 at one transcript-derived query set. Authenticate
/// each block against its own tree, then fold `Σ_p eq(ρ,p)·block_p` and match
/// the successor's value or final constant. Return the successor's authenticated
/// check. [`GroupedEnd::Claims`] records the positions and folded values for
/// later checking without reading successor blocks.
///
/// `check_grouped_shape` must run before indexing openings or reading caps.
/// A malformed count could otherwise panic or skip a check through a short zip.
#[allow(clippy::too_many_arguments)]
pub fn verify_grouped<'a, F, E, T, H>(
    proof: &'a GroupedRoundProof<F, E>,
    trees: &[TreeCheck<'a>],
    end: GroupedEnd<'a, E>,
    domain: &Domain<F>,
    alphas: &[FieldElement<E>],
    rho: &[FieldElement<E>],
    config: &RoundConfig,
    folds: &mut Vec<(usize, FieldElement<E>)>,
    transcript: &mut T,
) -> Result<Option<CappedRoot<'a, Commitment>>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    H: WhirHash,
{
    use crate::whir_chain::{GroupedShape, MAX_INDEX_POLYS, index_vars};
    if !(2..=MAX_INDEX_POLYS).contains(&trees.len()) {
        return Err(Error::GroupedShape(GroupedShape::RunWidth {
            polys: trees.len(),
        }));
    }
    if alphas.len() != config.log_folding {
        return Err(Error::VariableCountMismatch {
            expected: config.log_folding,
            got: alphas.len(),
        });
    }
    if rho.len() != index_vars(trees.len()) {
        return Err(Error::VariableCountMismatch {
            expected: index_vars(trees.len()),
            got: rho.len(),
        });
    }
    let successors = match end {
        GroupedEnd::Successor { .. } => config.num_queries,
        GroupedEnd::Final(_) | GroupedEnd::Claims => 0,
    };
    check_grouped_shape(
        proof,
        trees.len(),
        1usize << config.log_folding,
        config.num_queries,
        successors,
    )?;

    let num_leaves = domain.size() >> config.log_folding;
    let current_depth = num_leaves.trailing_zeros() as usize;
    let next_tree = match end {
        GroupedEnd::Successor {
            num_leaves,
            root,
            cap_height,
        } => {
            if !num_leaves.is_power_of_two() {
                return Err(Error::NotPowerOfTwo(num_leaves));
            }
            Some((root, num_leaves, cap_height))
        }
        GroupedEnd::Final(_) | GroupedEnd::Claims => None,
    };

    // Every tree's check, built once from its first opening — after the shape
    // guard above, so index 0 exists. With no queries nothing is opened, as in
    // [`verify`].
    let Some(first) = proof.current.first() else {
        return match next_tree {
            Some((_, _, cap_height)) if cap_height != 0 => Err(Error::CapRejected),
            Some((root, num_leaves, _)) => Ok(Some(CappedRoot::uncapped(
                root,
                num_leaves.trailing_zeros() as usize,
            ))),
            None => Ok(None),
        };
    };
    let mut checks = Vec::with_capacity(trees.len());
    for (tree, opening) in trees.iter().zip(first) {
        checks.push(tree.open::<F, H>(current_depth, opening)?);
    }
    let next_check = match (next_tree, proof.next.first()) {
        (Some((root, num_leaves, cap_height)), Some(opening)) => Some(
            TreeCheck::Owner {
                root,
                cap_height,
                leaves: LeafOrder::Natural,
            }
            .open::<E, H>(num_leaves.trailing_zeros() as usize, opening)?,
        ),
        _ => None,
    };

    let queries = sample_queries(transcript, config.num_queries, num_leaves);
    let eqs = combine_weights(rho, trees.len());

    for (i, (&q, blocks)) in queries.iter().zip(&proof.current).enumerate() {
        // One position for every tree: the oracle read is the run's tuple at
        // block `q`, each component against its own root.
        for (tree, (opening, (check, first_siblings))) in blocks.iter().zip(&checks).enumerate() {
            let siblings = if i == 0 {
                *first_siblings
            } else {
                opening.proof.merkle_path.as_slice()
            };
            let at = trees[tree].position(q, current_depth);
            if !verify_opening_capped::<F, H>(check, at, opening, siblings) {
                return Err(Error::GroupedOpeningRejected { query: i, tree });
            }
        }
        let folded = fold_coset::<F, E, E>(&combine_blocks(blocks, &eqs), domain, q, alphas)?;
        match (end, &next_check) {
            (GroupedEnd::Final(value), _) => {
                if folded != *value {
                    return Err(Error::FoldInconsistent { query: i });
                }
            }
            (GroupedEnd::Claims, _) => folds.push((q, folded)),
            (GroupedEnd::Successor { num_leaves, .. }, Some((check, next_first))) => {
                let nxt = &proof.next[i];
                let siblings = if i == 0 {
                    *next_first
                } else {
                    nxt.proof.merkle_path.as_slice()
                };
                let (leaf, slot) = leaf_and_slot(q, num_leaves);
                if !verify_opening_capped::<E, H>(check, leaf, nxt, siblings) {
                    return Err(Error::OpeningRejected { query: i });
                }
                let claimed = successor_value(
                    &nxt.values,
                    domain.size() >> config.log_folding,
                    num_leaves,
                    slot,
                )?;
                if folded != *claimed {
                    return Err(Error::FoldInconsistent { query: i });
                }
            }
            (GroupedEnd::Successor { .. }, None) => {
                return Err(Error::GroupedShape(GroupedShape::SuccessorBlocks {
                    expected: config.num_queries,
                    got: proof.next.len(),
                }));
            }
        }
    }

    Ok(next_check.map(|(check, _)| check))
}

/// Produces round 0 of a grouped chain over a JOINT tree
/// (`whir_chain::Round0Trees::One`): ONE position set, each query one leaf of
/// `current` — every polynomial's block end to end — and one path, then the
/// successor's blocks as [`prove`]'s (none when round 0 is the last round).
pub fn prove_joint<C, N, T, H>(
    current: &CodewordCommitment<C, H>,
    next: Option<&CodewordCommitment<N, H>>,
    config: &RoundConfig,
    caps: RoundCaps,
    transcript: &mut T,
) -> Result<RoundProof<C, N>, Error>
where
    C: IsField + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    FieldElement<N>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
    H: WhirHash,
{
    let __wq_sample = crate::whir_split::mark();
    let queries = sample_queries(transcript, config.num_queries, current.num_leaves());
    let leaves: Vec<usize> = match next {
        Some(next) => queries
            .iter()
            .map(|q| leaf_and_slot(*q, next.num_leaves()).0)
            .collect(),
        None => Vec::new(),
    };
    crate::whir_split::add(&crate::whir_split::QUERY_SAMPLE, __wq_sample);
    Ok(RoundProof {
        current: current.open_many_capped(&queries, caps.current, caps.current_owner)?,
        next: match next {
            Some(next) => next.open_many_capped(&leaves, caps.next, true)?,
            None => Vec::new(),
        },
    })
}

/// Checks round 0 of a grouped chain over `polys` polynomials committed as
/// ONE joint tree (`tree`, its root's check).
///
/// Re-derives the one position set; at each position the opening — `polys`
/// blocks of `2^k0` values end to end — must open against the tree under the
/// joint leaf, and the blocks' combination `Σ_p eq(ρ, p)·block_p`, folded by
/// the data challenges, must be the successor's value there (or the final
/// constant). Returns the successor tree's authenticated check, `None` on a
/// final round. Under [`GroupedEnd::Claims`] each query's `(position, fold
/// value)` is pushed to `folds` instead, and `None` is returned.
///
/// ⚠ ORDER. The whole shape — `Q` openings of exactly `polys·2^k0` values, and
/// the successor count — is checked before any opening is indexed or any cap
/// is read, as [`verify_grouped`] does.
#[allow(clippy::too_many_arguments)]
pub fn verify_joint<'a, F, E, T, H>(
    proof: &'a RoundProof<F, E>,
    tree: TreeCheck<'a>,
    polys: usize,
    end: GroupedEnd<'a, E>,
    domain: &Domain<F>,
    alphas: &[FieldElement<E>],
    rho: &[FieldElement<E>],
    config: &RoundConfig,
    folds: &mut Vec<(usize, FieldElement<E>)>,
    transcript: &mut T,
) -> Result<Option<CappedRoot<'a, Commitment>>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    H: WhirHash,
{
    use crate::whir_chain::{GroupedShape, MAX_INDEX_POLYS, index_vars};
    if !(2..=MAX_INDEX_POLYS).contains(&polys) {
        return Err(Error::GroupedShape(GroupedShape::RunWidth { polys }));
    }
    if alphas.len() != config.log_folding {
        return Err(Error::VariableCountMismatch {
            expected: config.log_folding,
            got: alphas.len(),
        });
    }
    if rho.len() != index_vars(polys) {
        return Err(Error::VariableCountMismatch {
            expected: index_vars(polys),
            got: rho.len(),
        });
    }
    let successors = match end {
        GroupedEnd::Successor { .. } => config.num_queries,
        GroupedEnd::Final(_) | GroupedEnd::Claims => 0,
    };
    let block = 1usize << config.log_folding;
    let width = polys * block;
    if proof.current.len() != config.num_queries {
        return Err(Error::GroupedShape(GroupedShape::Queries {
            expected: config.num_queries,
            got: proof.current.len(),
        }));
    }
    if proof.next.len() != successors {
        return Err(Error::GroupedShape(GroupedShape::SuccessorBlocks {
            expected: successors,
            got: proof.next.len(),
        }));
    }
    for (query, opening) in proof.current.iter().enumerate() {
        if opening.values.len() != width {
            return Err(Error::GroupedShape(GroupedShape::BlockWidth {
                query,
                tree: 0,
                expected: width,
                got: opening.values.len(),
            }));
        }
    }

    let num_leaves = domain.size() >> config.log_folding;
    let current_depth = num_leaves.trailing_zeros() as usize;
    let next_tree = match end {
        GroupedEnd::Successor {
            num_leaves,
            root,
            cap_height,
        } => {
            if !num_leaves.is_power_of_two() {
                return Err(Error::NotPowerOfTwo(num_leaves));
            }
            Some((root, num_leaves, cap_height))
        }
        GroupedEnd::Final(_) | GroupedEnd::Claims => None,
    };
    let Some(first) = proof.current.first() else {
        return match next_tree {
            Some((_, _, cap_height)) if cap_height != 0 => Err(Error::CapRejected),
            Some((root, num_leaves, _)) => Ok(Some(CappedRoot::uncapped(
                root,
                num_leaves.trailing_zeros() as usize,
            ))),
            None => Ok(None),
        };
    };
    let (check, first_siblings) = tree.open::<F, H>(current_depth, first)?;
    let next_check = match (next_tree, proof.next.first()) {
        (Some((root, num_leaves, cap_height)), Some(opening)) => Some(
            TreeCheck::Owner {
                root,
                cap_height,
                leaves: LeafOrder::Natural,
            }
            .open::<E, H>(num_leaves.trailing_zeros() as usize, opening)?,
        ),
        _ => None,
    };

    let queries = sample_queries(transcript, config.num_queries, num_leaves);
    let eqs = combine_weights(rho, polys);

    for (i, (&q, opening)) in queries.iter().zip(&proof.current).enumerate() {
        let siblings = if i == 0 {
            first_siblings
        } else {
            opening.proof.merkle_path.as_slice()
        };
        let at = tree.position(q, current_depth);
        if !verify_joint_opening_capped::<F, H>(&check, at, opening, siblings, polys) {
            return Err(Error::GroupedOpeningRejected { query: i, tree: 0 });
        }
        // Block `p` is the leaf's `p`-th run of `2^k0` values.
        let combined: Vec<FieldElement<E>> = (0..block)
            .map(|t| {
                (0..polys).fold(FieldElement::<E>::zero(), |acc, p| {
                    acc + &opening.values[p * block + t] * &eqs[p]
                })
            })
            .collect();
        let folded = fold_coset::<F, E, E>(&combined, domain, q, alphas)?;
        match (end, &next_check) {
            (GroupedEnd::Final(value), _) => {
                if folded != *value {
                    return Err(Error::FoldInconsistent { query: i });
                }
            }
            (GroupedEnd::Claims, _) => folds.push((q, folded)),
            (GroupedEnd::Successor { num_leaves, .. }, Some((check, next_first))) => {
                let nxt = &proof.next[i];
                let siblings = if i == 0 {
                    *next_first
                } else {
                    nxt.proof.merkle_path.as_slice()
                };
                let (leaf, slot) = leaf_and_slot(q, num_leaves);
                if !verify_opening_capped::<E, H>(check, leaf, nxt, siblings) {
                    return Err(Error::OpeningRejected { query: i });
                }
                let claimed = successor_value(
                    &nxt.values,
                    domain.size() >> config.log_folding,
                    num_leaves,
                    slot,
                )?;
                if folded != *claimed {
                    return Err(Error::FoldInconsistent { query: i });
                }
            }
            (GroupedEnd::Successor { .. }, None) => {
                return Err(Error::GroupedShape(GroupedShape::SuccessorBlocks {
                    expected: config.num_queries,
                    got: proof.next.len(),
                }));
            }
        }
    }

    Ok(next_check.map(|(check, _)| check))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use math::field::goldilocks::GoldilocksField as F;

    use crypto::merkle_tree::{
        cap::verify_merkle_path_to_cap_from_leaf_hash, traits::IsMerkleTreeBackend,
    };

    use crate::{
        mle::Mle,
        whir::{encode, fold_codeword_k, monomial_coefficients},
        whir_hash::Blake3Whir,
    };

    type FE = FieldElement<F>;

    fn transcript() -> DefaultTranscript<F> {
        DefaultTranscript::<F>::new(b"whir-round-test")
    }

    struct Fixture {
        current: CodewordCommitment<F, Blake3Whir>,
        next: CodewordCommitment<F, Blake3Whir>,
        domain: Domain<F>,
        alphas: Vec<FE>,
        config: RoundConfig,
    }

    /// An honest round: `next` really is `current` folded by `alphas`.
    fn fixture(num_vars: usize, log_blowup: usize, k: usize) -> Fixture {
        let vals: Vec<FE> = (0..(1u64 << num_vars))
            .map(|i| FE::from((i.wrapping_mul(6364136223846793005).wrapping_add(7)) >> 13))
            .collect();
        let f = Mle::new(vals).unwrap();
        let domain = Domain::<F>::new(num_vars + log_blowup).unwrap();
        let cw = encode(&monomial_coefficients(&f), &domain).unwrap();

        let alphas: Vec<FE> = (0..k).map(|i| FE::from(17 + i as u64)).collect();
        let (folded, _) = fold_codeword_k(&cw, &domain, &alphas).unwrap();

        Fixture {
            current: CodewordCommitment::new(&cw, k).unwrap(),
            next: CodewordCommitment::new(&folded, k.min(1)).unwrap(),
            domain,
            alphas,
            config: RoundConfig {
                num_queries: 4,
                log_folding: k,
            },
        }
    }

    fn commitments<'a>(
        fx: &Fixture,
        current_root: &'a Commitment,
        next_root: &'a Commitment,
    ) -> RoundCommitments<'a> {
        RoundCommitments {
            current: TreeCheck::Owner {
                root: current_root,
                cap_height: 0,
                leaves: LeafOrder::Natural,
            },
            next_root,
            next_num_leaves: fx.next.num_leaves(),
            next_cap_height: 0,
        }
    }

    fn run(fx: &Fixture, proof: &RoundProof<F, F>) -> Result<(), Error> {
        let (current_root, next_root) = (fx.current.root(), fx.next.root());
        verify::<F, F, F, _, Blake3Whir>(
            proof,
            commitments(fx, &current_root, &next_root),
            &fx.domain,
            &fx.alphas,
            &fx.config,
            &mut transcript(),
        )
        .map(|_| ())
    }

    #[test]
    fn an_honest_round_verifies() {
        for k in 1..=3usize {
            let mut fx = fixture(4, 2, k);
            fx.config.num_queries = 4;
            let proof = prove(
                &fx.current,
                &fx.next,
                &fx.config,
                RoundCaps::default(),
                &mut transcript(),
            )
            .unwrap();
            run(&fx, &proof).unwrap_or_else(|e| panic!("k={k}: {e:?}"));
        }
    }

    #[test]
    fn the_prover_and_verifier_draw_the_same_queries() {
        let fx = fixture(4, 2, 2);
        let a = sample_queries::<F, _>(&mut transcript(), 8, fx.current.num_leaves());
        let b = sample_queries::<F, _>(&mut transcript(), 8, fx.current.num_leaves());
        assert_eq!(a, b);
        assert!(a.iter().all(|q| *q < fx.current.num_leaves()));
    }

    #[test]
    fn a_tampered_current_opening_is_rejected() {
        let fx = fixture(4, 2, 2);
        let mut proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        proof.current[0].values[0] += FE::one();

        assert!(matches!(
            run(&fx, &proof).unwrap_err(),
            Error::OpeningRejected { query: 0 }
        ));
    }

    #[test]
    fn a_tampered_successor_opening_is_rejected() {
        let fx = fixture(4, 2, 2);
        let mut proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        proof.next[1].values[0] += FE::one();

        assert!(matches!(
            run(&fx, &proof).unwrap_err(),
            Error::OpeningRejected { query: 1 }
        ));
    }

    /// The check the whole round exists for: a successor that is *validly
    /// committed* but is not the fold of the current codeword.
    #[test]
    fn a_successor_that_is_not_the_fold_is_rejected() {
        let mut fx = fixture(4, 2, 2);

        // Commit a different codeword, honestly. Every Merkle opening will
        // verify; only the fold relation breaks.
        let vals: Vec<FE> = (0..(1u64 << 2)).map(|i| FE::from(i + 100)).collect();
        let other = Mle::new(vals).unwrap();
        let other_domain = Domain::<F>::new(2 + 2).unwrap();
        let other_cw = encode(&monomial_coefficients(&other), &other_domain).unwrap();
        fx.next = CodewordCommitment::new(&other_cw, 1).unwrap();

        let proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        assert!(matches!(
            run(&fx, &proof).unwrap_err(),
            Error::FoldInconsistent { .. }
        ));
    }

    #[test]
    fn the_wrong_folding_randomness_is_rejected() {
        let mut fx = fixture(4, 2, 2);
        let proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();

        fx.alphas[0] += FE::one();
        assert!(matches!(
            run(&fx, &proof).unwrap_err(),
            Error::FoldInconsistent { .. }
        ));
    }

    #[test]
    fn a_proof_replayed_under_another_transcript_is_rejected() {
        // Queries are redrawn, so the openings no longer line up with them.
        let fx = fixture(4, 2, 2);
        let proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        run(&fx, &proof).unwrap();

        let mut other = DefaultTranscript::<F>::new(b"a-different-statement");
        let (current_root, next_root) = (fx.current.root(), fx.next.root());
        let result = verify::<F, F, F, _, Blake3Whir>(
            &proof,
            commitments(&fx, &current_root, &next_root),
            &fx.domain,
            &fx.alphas,
            &fx.config,
            &mut other,
        );
        assert!(result.is_err());
    }

    #[test]
    fn a_proof_with_too_few_openings_is_rejected() {
        let fx = fixture(4, 2, 2);
        let mut proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        proof.current.pop();

        assert!(matches!(
            run(&fx, &proof).unwrap_err(),
            Error::QueryCountMismatch {
                expected: 4,
                got: 3
            }
        ));
    }

    #[test]
    fn randomness_of_the_wrong_arity_is_rejected() {
        let mut fx = fixture(4, 2, 2);
        let proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        fx.alphas.pop();

        assert!(matches!(
            run(&fx, &proof).unwrap_err(),
            Error::VariableCountMismatch {
                expected: 2,
                got: 1
            }
        ));
    }

    #[test]
    fn more_queries_check_more_positions() {
        // The knob is real: it changes how many openings travel.
        let mut fx = fixture(4, 2, 1);
        fx.config.num_queries = 7;
        let proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        assert_eq!(proof.current.len(), 7);
        run(&fx, &proof).unwrap();
    }

    // ---------------------------------------------------------------- caps

    type B = <Blake3Whir as WhirHash>::Backend<F>;

    /// A round opened and checked under caps, both trees.
    fn run_capped(
        fx: &Fixture,
        proof: &RoundProof<F, F>,
        caps: RoundCaps,
        label: &[u8],
    ) -> Result<(), Error> {
        let (current_root, next_root) = (fx.current.root(), fx.next.root());
        verify::<F, F, F, _, Blake3Whir>(
            proof,
            RoundCommitments {
                current: TreeCheck::Owner {
                    root: &current_root,
                    cap_height: caps.current,
                    leaves: LeafOrder::Natural,
                },
                next_root: &next_root,
                next_num_leaves: fx.next.num_leaves(),
                next_cap_height: caps.next,
            },
            &fx.domain,
            &fx.alphas,
            &fx.config,
            &mut DefaultTranscript::<F>::new(label),
        )
        .map(|_| ())
    }

    #[test]
    fn a_capped_round_verifies_and_carries_its_caps_on_the_first_openings() {
        // current: 32 leaves (depth 5); successor: 16 leaves (depth 4).
        let mut fx = fixture(4, 2, 1);
        fx.config.num_queries = 5;
        for (c_cur, c_next) in [(0, 0), (1, 0), (0, 2), (3, 2), (5, 4)] {
            let caps = RoundCaps {
                current: c_cur,
                current_owner: true,
                next: c_next,
            };
            let proof = prove(&fx.current, &fx.next, &fx.config, caps, &mut transcript()).unwrap();
            for (i, (cur, nxt)) in proof.current.iter().zip(&proof.next).enumerate() {
                let own = |c: usize| if i == 0 && c > 0 { 1usize << c } else { 0 };
                assert_eq!(cur.proof.merkle_path.len(), 5 - c_cur + own(c_cur));
                assert_eq!(nxt.proof.merkle_path.len(), 4 - c_next + own(c_next));
            }
            run_capped(&fx, &proof, caps, b"whir-round-test")
                .unwrap_or_else(|e| panic!("caps ({c_cur}, {c_next}): {e:?}"));
        }
    }

    /// A cap node no query reaches, flipped. Every
    /// per-query check still accepts against the forged cap — shown below —
    /// so ONLY the cap-to-root check can refuse it. The error names it.
    #[test]
    fn a_cap_node_no_query_reaches_is_refused_by_the_cap_check_alone() {
        let mut fx = fixture(4, 2, 1);
        fx.config.num_queries = 2;
        let (d_cur, c_cur, d_next, c_next) = (5usize, 3usize, 4usize, 2usize);
        let caps = RoundCaps {
            current: c_cur,
            current_owner: true,
            next: c_next,
        };
        let proof = prove(&fx.current, &fx.next, &fx.config, caps, &mut transcript()).unwrap();
        run_capped(&fx, &proof, caps, b"whir-round-test").unwrap();
        let queries = sample_queries::<F, _>(&mut transcript(), 2, fx.current.num_leaves());

        // The current tree.
        let reached: Vec<usize> = queries.iter().map(|q| q >> (d_cur - c_cur)).collect();
        let j = (0..1 << c_cur).find(|j| !reached.contains(j)).unwrap();
        let mut forged = proof.clone();
        forged.current[0].proof.merkle_path[d_cur - c_cur + j][0] ^= 1;
        let cap = forged.current[0].proof.merkle_path[d_cur - c_cur..].to_vec();
        for (q, opening) in queries.iter().zip(&forged.current) {
            let siblings = &opening.proof.merkle_path[..d_cur - c_cur];
            assert!(
                verify_merkle_path_to_cap_from_leaf_hash::<B>(
                    siblings,
                    &cap,
                    d_cur,
                    *q,
                    B::hash_data(&opening.values)
                ),
                "every query must still fold onto the forged cap, or this is not the fixture"
            );
        }
        assert!(matches!(
            run_capped(&fx, &forged, caps, b"whir-round-test"),
            Err(Error::CapRejected)
        ));

        // The successor tree: leaf `q mod 16`.
        let leaves: Vec<usize> = queries
            .iter()
            .map(|q| leaf_and_slot(*q, fx.next.num_leaves()).0)
            .collect();
        let reached: Vec<usize> = leaves.iter().map(|l| l >> (d_next - c_next)).collect();
        let j = (0..1 << c_next).find(|j| !reached.contains(j)).unwrap();
        let mut forged = proof.clone();
        forged.next[0].proof.merkle_path[d_next - c_next + j][0] ^= 1;
        let cap = forged.next[0].proof.merkle_path[d_next - c_next..].to_vec();
        for (leaf, opening) in leaves.iter().zip(&forged.next) {
            let siblings = &opening.proof.merkle_path[..d_next - c_next];
            assert!(verify_merkle_path_to_cap_from_leaf_hash::<B>(
                siblings,
                &cap,
                d_next,
                *leaf,
                B::hash_data(&opening.values)
            ));
        }
        assert!(matches!(
            run_capped(&fx, &forged, caps, b"whir-round-test"),
            Err(Error::CapRejected)
        ));
    }

    /// The WHIR analogue of the STARK's exact path-length check: a leaf forged from an
    /// INTERNAL node. Under keccak a 64-byte block (eight base values at
    /// `k = 3`) is a valid parent input, so values whose bytes are the level-1
    /// node's two children hash to that node, and a path one sibling short
    /// then folds to the root — the raw fold accepts it (asserted). At index 0
    /// or all-ones the shifted index bits agree with the true ones, so the
    /// fixture needs a statement whose first query lands there.
    ///
    /// Only the exact-length check can refuse it: without it the Merkle check
    /// passes and the round fails later at the FOLD (`FoldInconsistent`), so
    /// the `OpeningRejected { query: 0 }` this asserts is the length check's.
    #[test]
    fn a_leaf_forged_from_an_internal_node_is_refused_by_the_path_length_alone() {
        const P: u64 = 0xFFFF_FFFF_0000_0001;
        let fx = fixture(4, 2, 3);
        let depth = fx.current.depth();
        let leaves = fx.current.num_leaves();
        assert_eq!((depth, leaves), (3, 8));
        let root = fx.current.root();

        let (label, proof, forged) = (0u64..256)
            .find_map(|i| {
                let label = format!("m1a-{i}");
                let mut proof = prove(
                    &fx.current,
                    &fx.next,
                    &fx.config,
                    RoundCaps::default(),
                    &mut DefaultTranscript::<F>::new(label.as_bytes()),
                )
                .ok()?;
                let q0 = sample_queries::<F, _>(
                    &mut DefaultTranscript::<F>::new(label.as_bytes()),
                    1,
                    leaves,
                )[0];
                if q0 != 0 && q0 != leaves - 1 {
                    return None;
                }
                let honest = &proof.current[0];
                let leaf = B::hash_data(&honest.values);
                let s0 = honest.proof.merkle_path[0];
                let (l, r) = if q0 % 2 == 0 { (leaf, s0) } else { (s0, leaf) };
                let values: Vec<FE> = l
                    .iter()
                    .chain(r.iter())
                    .copied()
                    .collect::<Vec<u8>>()
                    .chunks_exact(8)
                    .map(|c| u64::from_be_bytes(c.try_into().unwrap()))
                    .map(|v| (v < P).then(|| FE::from(v)))
                    .collect::<Option<_>>()?;
                assert_eq!(
                    B::hash_data(&values),
                    B::hash_new_parent(&l, &r),
                    "the forged block must hash to the level-1 node"
                );
                let forged = CosetOpening {
                    values,
                    proof: crypto::merkle_tree::proof::Proof {
                        merkle_path: honest.proof.merkle_path[1..].to_vec(),
                    },
                };
                // The bare fold, written out (the crate's is private): it
                // reads only the index's low bits and takes any path length.
                let folded_root = forged.proof.merkle_path.iter().enumerate().fold(
                    B::hash_data(&forged.values),
                    |node, (level, sibling)| {
                        if (q0 >> level) % 2 == 0 {
                            B::hash_new_parent(&node, sibling)
                        } else {
                            B::hash_new_parent(sibling, &node)
                        }
                    },
                );
                assert_eq!(
                    folded_root, root,
                    "the raw fold must accept the short path, or the fixture tests nothing"
                );
                assert!(!crate::whir_commit::verify_opening::<F, Blake3Whir>(
                    &root, depth, q0, &forged
                ));
                proof.current[0] = forged.clone();
                Some((label, proof, forged))
            })
            .expect("a statement whose first query is 0 or all-ones");
        assert_eq!(forged.proof.merkle_path.len(), depth - 1);
        assert!(matches!(
            run_capped(&fx, &proof, RoundCaps::default(), label.as_bytes()),
            Err(Error::OpeningRejected { query: 0 })
        ));
    }

    /// A successor opening is one block of the successor's word: a successor
    /// tree whose leaves hold one value more than a block (the honest block,
    /// then anything) authenticates every opening and reads the honest slot,
    /// so the round accepted it; the width is now held where the slot is read.
    #[test]
    fn a_successor_block_of_another_width_is_refused() {
        let fx = fixture(4, 2, 1);
        let proof = prove(
            &fx.current,
            &fx.next,
            &fx.config,
            RoundCaps::default(),
            &mut transcript(),
        )
        .unwrap();
        run(&fx, &proof).expect("the honest round");

        let num_leaves = fx.domain.size() >> fx.config.log_folding;
        let next_leaves = fx.next.num_leaves();
        let block = num_leaves / next_leaves;
        let queries = sample_queries::<F, _>(&mut transcript(), fx.config.num_queries, num_leaves);
        // Every leaf one value wider: the queried ones keep their honest block
        // in front.
        let mut leaves: Vec<Vec<FE>> = (0..next_leaves as u64)
            .map(|j| {
                (0..=block as u64)
                    .map(|s| FE::from(1000 + 10 * j + s))
                    .collect()
            })
            .collect();
        for (&q, opening) in queries.iter().zip(&proof.next) {
            let (leaf, _) = leaf_and_slot(q, next_leaves);
            assert_eq!(opening.values.len(), block);
            leaves[leaf][..block].clone_from_slice(&opening.values);
        }
        let tree = crypto::merkle_tree::merkle::MerkleTree::<B>::build(&leaves).unwrap();
        let mut wide = proof.clone();
        for (&q, opening) in queries.iter().zip(wide.next.iter_mut()) {
            let (leaf, _) = leaf_and_slot(q, next_leaves);
            opening.values = leaves[leaf].clone();
            opening.proof = tree.get_proof_by_pos(leaf).unwrap();
        }
        let current_root = fx.current.root();
        let verdict = verify::<F, F, F, _, Blake3Whir>(
            &wide,
            commitments(&fx, &current_root, &tree.root),
            &fx.domain,
            &fx.alphas,
            &fx.config,
            &mut transcript(),
        )
        .map(|_| ());
        assert_eq!(
            verdict,
            Err(Error::SuccessorWidth {
                expected: block,
                got: block + 1
            })
        );
    }

    /// M2: a proof with no openings at all is refused by the count guard, not
    /// by a panic on the owner's index.
    #[test]
    fn a_capped_round_with_no_openings_is_refused_without_panicking() {
        let mut fx = fixture(4, 2, 1);
        fx.config.num_queries = 3;
        let caps = RoundCaps {
            current: 2,
            current_owner: true,
            next: 2,
        };
        let mut proof = prove(&fx.current, &fx.next, &fx.config, caps, &mut transcript()).unwrap();
        proof.current.clear();
        proof.next.clear();
        assert!(matches!(
            run_capped(&fx, &proof, caps, b"whir-round-test"),
            Err(Error::QueryCountMismatch { .. })
        ));
    }
}
