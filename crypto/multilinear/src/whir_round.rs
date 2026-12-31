//! A WHIR round's openings: sample queries, open the current codeword's
//! blocks, fold them locally, and hand each fold back as a claim on the
//! successor (`whir_chain`) or match it against the final constant.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::merkle_tree::{
    cap::CappedRoot, frontier::verify_frontier, traits::IsMerkleTreeBackend,
};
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
    whir_chain::PathForm,
    whir_commit::{
        CodewordCommitment, Commitment, CosetOpening, LeafOrder, fold_coset,
        verify_joint_opening_capped, verify_opening_capped,
    },
};

type Backend<F> = crate::whir_hash::WhirBackend<F>;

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
    pub(crate) fn open<C>(
        self,
        depth: usize,
        first: &'a CosetOpening<C>,
    ) -> Result<(CappedRoot<'a, Commitment>, &'a [Commitment]), Error>
    where
        C: IsField + 'static,
        FieldElement<C>: AsBytes + Sync + Send,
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
            } => CappedRoot::from_owner::<Backend<C>>(root, path, depth, cap_height)
                .ok_or(Error::CapRejected),
        }
    }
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
    /// The chain's path form: under [`PathForm::Frontier`] no tree has a cap.
    pub form: PathForm,
}

/// One tree's openings under [`PathForm::Frontier`], authenticated together: the leaf `hashes` of
/// the blocks at `positions` (a round's, in query order, repeats kept) against the tree's root,
/// with the tree's nodes taken from the front of `nodes`. Positions outside the tree, a repeated
/// position with two leaves, too few nodes or another root are refused; nodes that are no tree's
/// are the chain's to refuse.
fn check_tree_frontier<C>(
    tree: &TreeCheck<'_>,
    depth: usize,
    positions: impl Iterator<Item = usize>,
    hashes: Vec<Commitment>,
    nodes: &mut &[Commitment],
) -> Result<(), Error>
where
    C: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
{
    let TreeCheck::Owner { root, .. } = tree else {
        return Err(Error::FrontierShape("a tree checked in an earlier round"));
    };
    let openings: Vec<_> = positions
        .map(|q| tree.position(q, depth))
        .zip(hashes)
        .collect();
    let _phase = math::opcount::phase(math::opcount::p::Q_PATH);
    let before = nodes.len();
    if !verify_frontier::<Backend<C>>(root, depth, openings, nodes) {
        return Err(Error::FrontierRejected { depth });
    }
    math::opcount::add(
        math::opcount::k::NODES,
        ((before - nodes.len()) * size_of::<Commitment>()) as u64,
    );
    Ok(())
}

/// [`check_tree_frontier`] of a tree whose leaves are single blocks, `openings` one a position.
pub(crate) fn check_frontier<C>(
    tree: &TreeCheck<'_>,
    depth: usize,
    positions: &[usize],
    openings: &[CosetOpening<C>],
    nodes: &mut &[Commitment],
) -> Result<(), Error>
where
    C: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
{
    if openings.len() != positions.len() {
        return Err(Error::QueryCountMismatch {
            expected: positions.len(),
            got: openings.len(),
        });
    }
    let _phase = math::opcount::phase(math::opcount::p::Q_LEAF);
    math::opcount::add(math::opcount::k::LEAVES, openings.len() as u64);
    for opening in openings {
        math::opcount::add(
            math::opcount::k::OPENED,
            size_of_val(opening.values.as_slice()) as u64,
        );
    }
    let hashes = (openings.iter())
        .map(|opening| Backend::<C>::hash_data(&opening.values))
        .collect();
    check_tree_frontier::<C>(tree, depth, positions.iter().copied(), hashes, nodes)
}

/// The openings one round sends.
///
/// The two value fields differ in the first round of a chain: the committed
/// codeword is base-field, because a trace is, while its successor has been
/// folded with an extension challenge. Later rounds have `C = N`.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(
    not(feature = "blake2b-320"),
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub struct RoundProof<C: IsField, N: IsField> {
    /// Per query: the block of the current codeword that folds onto the query.
    pub current: Vec<CosetOpening<C>>,
    /// Per query: the successor block holding the folded value.
    pub next: Vec<CosetOpening<N>>,
}

/// Grouped round 0 uses one transcript query set for all round-0 trees.
/// `current[i]` holds one block per tree in tree order at query `i`.
/// Each tree's cap rides its first opening, `current[0][p]`.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(
    not(feature = "blake2b-320"),
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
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
    let _phase = math::opcount::phase(math::opcount::p::Q_SAMPLE);
    (0..num_queries)
        .map(|_| transcript.sample_u64(bound as u64) as usize)
        .collect()
}

/// Produces the openings of a grouped round 0 that is the chain's last round:
/// every round-0 tree opened at ONE position set, drawn once, and no successor
/// block.
///
/// Each tree is owned by this round (round 0), so each carries its cap on its
/// first opening, `current[0][p]`.
pub fn prove_grouped<C, N, T>(
    current: &[&CodewordCommitment<C>],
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
{
    let first = current.first().ok_or(Error::GroupedShape(
        crate::whir_chain::GroupedShape::RunWidth { polys: 0 },
    ))?;
    let __wq_sample = crate::whir_split::mark();
    let queries = sample_queries(transcript, config.num_queries, first.num_leaves());
    crate::whir_split::add(&crate::whir_split::QUERY_SAMPLE, __wq_sample);
    prove_grouped_at(current, &queries, caps)
}

/// Produces round 0's openings in a grouped chain at `queries`, positions
/// the caller drew: every round-0 tree opened there and no successor block
/// (the successor, if any, is checked through its claims). Each tree is owned by this round,
/// so each carries its cap on its first opening, `current[0][p]`.
pub(crate) fn prove_grouped_at<C, N>(
    current: &[&CodewordCommitment<C>],
    queries: &[usize],
    caps: RoundCaps,
) -> Result<GroupedRoundProof<C, N>, Error>
where
    C: IsField + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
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

/// Where a grouped round 0's folds must land: when round 0 is the chain's
/// last round, the constant the prover sent; otherwise nowhere here: each
/// query's fold value is handed back as a claim on the successor
/// ([`Claims`](Self::Claims)).
#[derive(Debug)]
pub enum GroupedEnd<'a, N: IsField> {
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
/// each exactly `trees` blocks of exactly `block` values, and no successor
/// block.
fn check_grouped_shape<C: IsField, N: IsField>(
    proof: &GroupedRoundProof<C, N>,
    trees: usize,
    block: usize,
    queries: usize,
) -> Result<(), Error> {
    use crate::whir_chain::GroupedShape;
    if proof.current.len() != queries {
        return Err(Error::GroupedShape(GroupedShape::Queries {
            expected: queries,
            got: proof.current.len(),
        }));
    }
    if !proof.next.is_empty() {
        return Err(Error::GroupedShape(GroupedShape::SuccessorBlocks {
            expected: 0,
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
/// the final constant ([`GroupedEnd::Final`]), or record the positions and
/// folded values for later checking ([`GroupedEnd::Claims`]).
///
/// `check_grouped_shape` must run before indexing openings or reading caps.
/// A malformed count could otherwise panic or skip a check through a short zip.
#[allow(clippy::too_many_arguments)]
pub fn verify_grouped<'a, F, E, T>(
    proof: &'a GroupedRoundProof<F, E>,
    trees: &[TreeCheck<'a>],
    end: GroupedEnd<'a, E>,
    domain: &Domain<F>,
    alphas: &[FieldElement<E>],
    rho: &[FieldElement<E>],
    config: &RoundConfig,
    folds: &mut Vec<(usize, FieldElement<E>)>,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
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
    check_grouped_shape(
        proof,
        trees.len(),
        1usize << config.log_folding,
        config.num_queries,
    )?;

    let num_leaves = domain.size() >> config.log_folding;
    let current_depth = num_leaves.trailing_zeros() as usize;

    // Every tree's check, built once from its first opening — after the shape
    // guard above, so index 0 exists. With no queries nothing is opened.
    let Some(first) = proof.current.first() else {
        return Ok(());
    };
    let mut checks = Vec::with_capacity(trees.len());
    for (tree, opening) in trees.iter().zip(first) {
        checks.push(tree.open::<F>(current_depth, opening)?);
    }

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
            if !verify_opening_capped::<F>(check, at, opening, siblings) {
                return Err(Error::GroupedOpeningRejected { query: i, tree });
            }
        }
        let folded = fold_coset::<F, E, E>(&combine_blocks(blocks, &eqs), domain, q, alphas)?;
        match end {
            GroupedEnd::Final(value) => {
                if folded != *value {
                    return Err(Error::FoldInconsistent { query: i });
                }
            }
            GroupedEnd::Claims => folds.push((q, folded)),
        }
    }

    Ok(())
}

/// Authenticate both native leaves before restricting and folding the logical tuple.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_joint_prefix<F, E, T>(
    proof: &GroupedRoundProof<F, E>,
    trees: &[TreeCheck<'_>],
    prefix: crate::whir_chain::JointPrefix,
    log_blowup: usize,
    domain: &Domain<F>,
    alphas: &[FieldElement<E>],
    rho: &[FieldElement<E>],
    config: &RoundConfig,
    folds: &mut Vec<(usize, FieldElement<E>)>,
    nodes: Option<&mut &[Commitment]>,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    let [main_tree, fixed_tree] = trees else {
        return Err(Error::JointPrefix("expected two root roles"));
    };
    let k = config.log_folding;
    let block = 1usize << k;
    let main_depth = domain.log_size() - k;
    if proof.current.len() != config.num_queries
        || proof.current.is_empty()
        || !proof.next.is_empty()
    {
        return Err(Error::JointPrefix("wrong round-zero query shape"));
    }
    let fixed_depth = prefix.fixed_vars + log_blowup - k;
    let main_leaves = 1usize << main_depth;
    let fixed_leaves = 1usize << fixed_depth;
    let [first_main, first_fixed] = proof.current[0].as_slice() else {
        return Err(Error::JointPrefix("expected one leaf from each tree"));
    };
    let eqs = combine_weights(rho, prefix.main_width + 1);
    let queries = sample_queries(transcript, config.num_queries, main_leaves);
    // The trees' checks per opening (paths to each tree's cap), or both trees settled here.
    let capped = match nodes {
        None => Some((
            main_tree.open::<F>(main_depth, first_main)?,
            fixed_tree.open::<F>(fixed_depth, first_fixed)?,
        )),
        Some(nodes) => {
            let mut hashes = [Vec::new(), Vec::new()];
            let _phase = math::opcount::phase(math::opcount::p::Q_LEAF);
            for leaves in &proof.current {
                for leaf in leaves {
                    math::opcount::hit(math::opcount::k::LEAVES);
                    math::opcount::add(
                        math::opcount::k::OPENED,
                        size_of_val(leaf.values.as_slice()) as u64,
                    );
                }
                let [main, fixed] = leaves.as_slice() else {
                    return Err(Error::JointPrefix("expected one leaf from each tree"));
                };
                if main.values.len() != block * prefix.main_width || fixed.values.len() != block {
                    return Err(Error::JointPrefix("wrong native leaf width"));
                }
                hashes[0].push(if prefix.main_width == 1 {
                    Backend::<F>::hash_data(&main.values)
                } else {
                    crate::whir_hash::joint_leaf(&main.values, prefix.main_width)
                        .ok_or(Error::JointPrefix("wrong native leaf width"))?
                });
                hashes[1].push(Backend::<F>::hash_data(&fixed.values));
            }
            let [main, fixed] = hashes;
            let at = queries.iter().copied();
            check_tree_frontier::<F>(main_tree, main_depth, at.clone(), main, nodes)?;
            let at = at.map(|q| q % fixed_leaves);
            check_tree_frontier::<F>(fixed_tree, fixed_depth, at, fixed, nodes)?;
            None
        }
    };
    let _phase = math::opcount::phase(math::opcount::p::Q_FOLD);
    for (i, (&q, leaves)) in queries.iter().zip(&proof.current).enumerate() {
        let [main, fixed] = leaves.as_slice() else {
            return Err(Error::JointPrefix("expected one leaf from each tree"));
        };
        if main.values.len() != block * prefix.main_width || fixed.values.len() != block {
            return Err(Error::JointPrefix("wrong native leaf width"));
        }
        if let Some(((main_check, main_first), (fixed_check, fixed_first))) = &capped {
            let main_at = main_tree.position(q, main_depth);
            let main_path = if i == 0 {
                main_first
            } else {
                main.proof.merkle_path.as_slice()
            };
            let main_auth = if prefix.main_width == 1 {
                verify_opening_capped::<F>(main_check, main_at, main, main_path)
            } else {
                verify_joint_opening_capped::<F>(
                    main_check,
                    main_at,
                    main,
                    main_path,
                    prefix.main_width,
                )
            };
            if !main_auth {
                return Err(Error::GroupedOpeningRejected { query: i, tree: 0 });
            }
            let fixed_at = fixed_tree.position(q % fixed_leaves, fixed_depth);
            let fixed_path = if i == 0 {
                fixed_first
            } else {
                fixed.proof.merkle_path.as_slice()
            };
            if !verify_opening_capped::<F>(fixed_check, fixed_at, fixed, fixed_path) {
                return Err(Error::GroupedOpeningRejected { query: i, tree: 1 });
            }
        }

        // A main exponent q + t L_m reduces modulo the fixed domain size.
        let combined: Vec<FieldElement<E>> = (0..block)
            .map(|t| {
                let fixed_slot = ((q + t * main_leaves) / fixed_leaves) % block;
                let mut value = &fixed.values[fixed_slot] * &eqs[prefix.main_width];
                for (p, eq) in eqs[..prefix.main_width].iter().enumerate() {
                    value += &main.values[p * block + t] * eq;
                }
                value
            })
            .collect();
        folds.push((q, fold_coset::<F, E, E>(&combined, domain, q, alphas)?));
    }
    Ok(())
}

/// Produces round 0 of a grouped chain over a JOINT tree
/// (`whir_chain::Round0Trees::One`) that is the chain's last round: ONE
/// position set, each query one leaf of `current` — every polynomial's block
/// end to end — and one path, and no successor block.
pub fn prove_joint<C, N, T>(
    current: &CodewordCommitment<C>,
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
{
    let __wq_sample = crate::whir_split::mark();
    let queries = sample_queries(transcript, config.num_queries, current.num_leaves());
    crate::whir_split::add(&crate::whir_split::QUERY_SAMPLE, __wq_sample);
    Ok(RoundProof {
        current: current.open_round(&queries, caps)?,
        next: Vec::new(),
    })
}

/// Checks round 0 of a grouped chain over `polys` polynomials committed as
/// ONE joint tree (`tree`, its root's check).
///
/// Re-derives the one position set; at each position the opening — `polys`
/// blocks of `2^k0` values end to end — must open against the tree under the
/// joint leaf, and the blocks' combination `Σ_p eq(ρ, p)·block_p`, folded by
/// the data challenges, must be the final constant ([`GroupedEnd::Final`]).
/// Under [`GroupedEnd::Claims`] each query's `(position, fold value)` is
/// pushed to `folds` instead.
///
/// ⚠ ORDER. The whole shape — `Q` openings of exactly `polys·2^k0` values, and
/// no successor block — is checked before any opening is indexed or any cap
/// is read, as [`verify_grouped`] does.
#[allow(clippy::too_many_arguments)]
pub fn verify_joint<'a, F, E, T>(
    proof: &'a RoundProof<F, E>,
    tree: TreeCheck<'a>,
    polys: usize,
    end: GroupedEnd<'a, E>,
    domain: &Domain<F>,
    alphas: &[FieldElement<E>],
    rho: &[FieldElement<E>],
    config: &RoundConfig,
    folds: &mut Vec<(usize, FieldElement<E>)>,
    nodes: Option<&mut &[Commitment]>,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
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
    let block = 1usize << config.log_folding;
    let width = polys * block;
    if proof.current.len() != config.num_queries {
        return Err(Error::GroupedShape(GroupedShape::Queries {
            expected: config.num_queries,
            got: proof.current.len(),
        }));
    }
    if !proof.next.is_empty() {
        return Err(Error::GroupedShape(GroupedShape::SuccessorBlocks {
            expected: 0,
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
    let Some(first) = proof.current.first() else {
        return Ok(());
    };
    let queries = sample_queries(transcript, config.num_queries, num_leaves);
    let eqs = combine_weights(rho, polys);
    let capped = match nodes {
        None => Some(tree.open::<F>(current_depth, first)?),
        Some(nodes) => {
            let hashes = (proof.current.iter())
                .map(|opening| crate::whir_hash::joint_leaf(&opening.values, polys))
                .collect::<Option<Vec<_>>>()
                .ok_or(Error::FrontierShape("a joint leaf of unequal blocks"))?;
            let at = queries.iter().copied();
            check_tree_frontier::<F>(&tree, current_depth, at, hashes, nodes)?;
            None
        }
    };

    for (i, (&q, opening)) in queries.iter().zip(&proof.current).enumerate() {
        if let Some((check, first_siblings)) = &capped {
            let siblings = if i == 0 {
                first_siblings
            } else {
                opening.proof.merkle_path.as_slice()
            };
            let at = tree.position(q, current_depth);
            if !verify_joint_opening_capped::<F>(check, at, opening, siblings, polys) {
                return Err(Error::GroupedOpeningRejected { query: i, tree: 0 });
            }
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
        match end {
            GroupedEnd::Final(value) => {
                if folded != *value {
                    return Err(Error::FoldInconsistent { query: i });
                }
            }
            GroupedEnd::Claims => folds.push((q, folded)),
        }
    }

    Ok(())
}
