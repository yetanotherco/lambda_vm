//! Settling many column claims against **few** commitments.
//!
//! [`stacking`](crate::stacking) puts each column in a subcube of a shared
//! polynomial, so `column(z) = stacked(prefix ‖ z)` with no protocol. What is
//! left is a multi-point claim on one committed polynomial, and one weighted
//! sumcheck settles it:
//!
//! ```text
//! Σ_i gamma^i·column_i(z) = Σ_x [Σ_i gamma^i·eq(prefix_i ‖ z, x)]·stacked(x)
//! ```
//!
//! The columns of one table share a height and — once the claim reduction has
//! run — a point, so the weight **factors**: a slot table over the prefix bits
//! times `eq(z, ·)` over the column's own variables. Building it is then one
//! pass over the stacked cube instead of one per column, which is what makes
//! this cheap enough to be worth doing.
//!
//! The claim is settled by [`whir_chain`](crate::whir_chain), so the stack pays
//! **one** round schedule and query set for the whole trace — where a
//! per-column path would pay one each. That is where stacking earns its keep;
//! with a single-round WHIR it only changed the shape.
//!
//! The stacked polynomials stay in the **base field**: a trace is base-field,
//! and nothing extension-valued touches it until the first fold. The claims and
//! the weight are in the extension, which is what the mixed evaluation is for.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::{
    field::{
        element::FieldElement,
        traits::{IsFFTField, IsField, IsPrimeField, IsSubFieldOf},
    },
    traits::AsBytes,
};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    Error, challenge_powers,
    eq::{eq_eval, eq_evals_into},
    mle::Mle,
    narrow::HostColumn,
    stacking::{Placement, StackedLayout},
    whir::Domain,
    whir_chain::{
        self, ChainConfig, ChainProof, GroupFold, GroupedShape, MAX_INDEX_POLYS, Round0Trees,
        check_index_domain, eq_index, index_vars,
    },
    whir_commit::{CodewordCommitment, Commitment},
};

/// The chains a stack of `num_polys` polynomials is opened by, each a range of
/// its polynomials: one each under [`GroupFold::PerPoly`]; under
/// [`GroupFold::Indexed`], consecutive runs of [`MAX_INDEX_POLYS`], the
/// remainder last (38 → nine runs of 4 and one of 2).
///
/// ★ THE ONE SPLIT. A pure function of the verifier's own
/// layout and config, so the prover, the host verifier (groups and prepared
/// stacks alike) and the recursion's plan and emitter all cut the same chains,
/// and no chain binds more than `MAX_INDEX_VARS` index variables however wide
/// a statement makes a group: a single table stated at 2^27 rows stacks into
/// one polynomial per column, and a refusal would make that
/// honest block unprovable where the per-polynomial format proves it.
pub fn index_chains(num_polys: usize, group: GroupFold) -> Vec<std::ops::Range<usize>> {
    let run = match group {
        GroupFold::PerPoly => 1,
        GroupFold::Indexed => MAX_INDEX_POLYS,
    };
    (0..num_polys)
        .step_by(run)
        .map(|start| start..(start + run).min(num_polys))
        .collect()
}

/// The round-0 trees a stack of `num_polys` polynomials is committed as, each
/// a range of its polynomials in slot order: one a polynomial, or under
/// [`Round0Trees::One`] one for each run of [`index_chains`] of at least two
/// (the run's joint tree). A pure function of the verifier's own layout and
/// config, like [`index_chains`]: it fixes how many roots a stack carries.
pub fn round0_trees(num_polys: usize, config: &ChainConfig) -> Vec<std::ops::Range<usize>> {
    match config.format.round0 {
        Round0Trees::Each => (0..num_polys).map(|i| i..i + 1).collect(),
        Round0Trees::One => index_chains(num_polys, config.format.group)
            .into_iter()
            .flat_map(|run| {
                if run.len() >= 2 {
                    vec![run]
                } else {
                    run.map(|i| i..i + 1).collect()
                }
            })
            .collect(),
    }
}

/// Each polynomial's round-0 tree: its index in [`round0_trees`].
fn tree_of(trees: &[std::ops::Range<usize>]) -> Vec<usize> {
    trees
        .iter()
        .enumerate()
        .flat_map(|(t, range)| range.clone().map(move |_| t))
        .collect()
}

/// [`index_chains`] for `layout` under `config`, each grouped run's virtual
/// domain checked to exist ([`check_index_domain`]): what both sides run
/// before anything is opened or read.
fn layout_chains<F: IsFFTField>(
    layout: &StackedLayout,
    config: &ChainConfig,
) -> Result<Vec<std::ops::Range<usize>>, Error> {
    let chains = index_chains(layout.num_polys(), config.format.group);
    for run in chains.iter().filter(|run| run.len() >= 2) {
        check_index_domain(
            layout.n_stack(),
            index_vars(run.len()),
            config.log_blowup,
            F::TWO_ADICITY as usize,
        )?;
    }
    Ok(chains)
}

/// A group committed to be retired before it is opened
/// ([`StackedCommitment::commit_to_retire`]): its roots, and its retire.
/// Nothing else, since a joint run streamed into its leaves keeps no
/// codeword to open.
pub struct ToRetire<F: IsFFTField + IsPrimeField + 'static>(StackedCommitment<F>)
where
    FieldElement<F>: AsBytes + Sync + Send;

impl<F: IsFFTField + IsPrimeField + Send + Sync + 'static> ToRetire<F>
where
    FieldElement<F>: AsBytes + Sync + Send,
{
    pub fn roots(&self) -> Vec<Commitment> {
        self.0.roots()
    }

    /// [`StackedCommitment::retire`].
    pub fn retire(
        self,
        drop: crate::whir_commit::TreeDrop,
        config: &ChainConfig,
    ) -> Result<RetiredStack<F>, Error> {
        self.0.retire(drop, config)
    }
}

/// The stacked polynomials, committed. Base-field, like the trace they hold.
pub struct StackedCommitment<F: IsFFTField + IsPrimeField + 'static>
where
    FieldElement<F>: AsBytes + Sync + Send,
{
    layout: StackedLayout,
    commitments: Vec<CodewordCommitment<F>>,
    domain: Domain<F>,
    /// The room the commits and the openings take turns with, promised once
    /// for the whole group.
    room: Room,
}

/// What a group has promised the card for the working set its commits and its
/// openings take turns with.
enum Room {
    /// Nothing to take back: each codeword promised its own working set,
    /// because the card would not promise the group's when it committed — or
    /// there is no card.
    Own,
    /// The group's room, held from its first commit to its last opening, across
    /// the argument between them (`gpu::room_park`). Never read:
    /// holding it is the promise.
    Held(#[allow(dead_code)] crate::gpu::DeviceRoom),
    /// Given back when the commits ended; the openings take it again
    /// ([`crate::gpu::take_turn`]).
    Parked,
}

/// Which of a group's turns a room is promised for.
#[derive(Clone, Copy)]
enum Turn {
    Commit,
    Open,
    /// Held from the first commit to the last opening: the larger of the two.
    Both,
}

/// What a group's room promises for `turn`: the working set the kernels that
/// run it allocate beside the codewords ([`crate::gpu::room_turns_for`]), or
/// one base codeword whatever the turn under `gpu::room_resize`.
fn room_bytes(layout: &StackedLayout, config: &ChainConfig, staged: bool, turn: Turn) -> u64 {
    crate::gpu::note_room_sized(crate::gpu::room_resize());
    room_bytes_unnoted(layout, config, staged, turn)
}

/// [`room_bytes`] without counting the sizing: a plan's read of it.
fn room_bytes_unnoted(
    layout: &StackedLayout,
    config: &ChainConfig,
    staged: bool,
    turn: Turn,
) -> u64 {
    let resize = crate::gpu::room_resize();
    if !resize {
        return (1u64 << (layout.n_stack() + config.log_blowup)) * 8;
    }
    let turns = crate::gpu::room_turns_for(layout, config, staged);
    match turn {
        Turn::Commit => turns.commit,
        Turn::Open => turns.open,
        Turn::Both => turns.commit.max(turns.open),
    }
}

/// What a card commit of a stack laid out as `layout` holds at most, a plan's
/// number: its room for the turn the commit holds it ([`room_bytes`]; the
/// columns staged from the host, as a commit with no store stages them), every
/// polynomial's codeword, and what each keeps of its tree, half a codeword
/// (the whole tree at the production fold width, the larger of the two
/// retentions). A planner's stand-in for a commit whose growth on the ledger
/// it did not see (one that fell back to the host).
pub fn commit_card_bytes(layout: &StackedLayout, config: &ChainConfig) -> u64 {
    let turn = if crate::gpu::room_park() {
        Turn::Commit
    } else {
        Turn::Both
    };
    let codeword = (1u64 << (layout.n_stack() + config.log_blowup)) * 8;
    room_bytes_unnoted(layout, config, true, turn)
        .saturating_add((codeword + codeword / 2).saturating_mul(layout.num_polys() as u64))
}

/// Where a group's columns sit in a resident store.
///
/// `From(first)` is the contiguous run every group has always been — column `c`
/// of the group at store column `first + c`. `Map(store)` names each column's
/// store position, for a group whose columns are NOT one run of the store: a
/// stack that leaves each table's leading prefix out (the W-LFM's policy B),
/// while the store keeps every table's columns contiguous for its argument.
#[derive(Clone, Copy, Debug)]
pub enum ColumnsAt<'a> {
    From(usize),
    Map(&'a [usize]),
}

impl ColumnsAt<'_> {
    /// The store column holding the group's column `column`.
    pub fn store_column(&self, column: usize) -> usize {
        match self {
            Self::From(first) => first + column,
            Self::Map(map) => map[column],
        }
    }
}

std::thread_local! {
    /// Whether this thread's commits run each pair on threads of their own
    /// ([`with_pairs_off_pool`]).
    static PAIRS_OFF_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with this thread's [`StackedCommitment`] commits taking each pair
/// on this thread and one of its own (`on`), or on the global rayon pool, as
/// they always have (`off`). The commits, and so the roots, are the same.
///
/// A caller outside the pool hands its pair to the pool's injector, which a
/// worker reads only once its own deque and every other worker's are empty:
/// beside a long parallel phase (the block's finish) the card waits for that.
/// A pair on its own threads waits for nothing but the card.
pub fn with_pairs_off_pool<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PAIRS_OFF_POOL.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(PAIRS_OFF_POOL.with(|c| c.replace(on)));
    f()
}

/// Commits `pair` (one or two polynomials) with `commit`, the second on a
/// thread of its own; in order, as the pool's `collect` would.
#[cfg(feature = "parallel")]
fn commit_pair_off_pool<P: Sync, T: Send>(
    pair: &[P],
    commit: &(dyn Fn(&P) -> Result<T, Error> + Sync),
) -> Result<Vec<T>, Error> {
    // The second polynomial's thread works in this thread's device role
    // (the openings' card under the two-card openings, the second card in its
    // commit lane) and counts on its card.
    let here = crate::gpu::card_here();
    std::thread::scope(|scope| {
        let second = pair.get(1).map(|p| {
            scope.spawn(move || {
                let _card = here.enter();
                commit(p)
            })
        });
        let first = pair.first().map(commit);
        let second = second.map(|h| {
            h.join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        });
        first.into_iter().chain(second).collect()
    })
}

impl<F: IsFFTField + IsPrimeField + Send + Sync + 'static> StackedCommitment<F>
where
    FieldElement<F>: AsBytes + Sync + Send,
{
    /// Packs `columns` into `layout` and commits each stacked polynomial.
    ///
    /// Every stacked polynomial has `n_stack` variables, so they share one
    /// evaluation domain. Takes the columns as they already are — copying them
    /// into `Vec`s first would be one more resident copy of the whole trace.
    pub fn commit<C: HostColumn<F>>(
        layout: StackedLayout,
        columns: &[&C],
        resident: Option<(&crate::gpu::ResidentColumns, usize)>,
        config: &ChainConfig,
    ) -> Result<Self, Error> {
        Self::commit_mapped(
            layout,
            columns,
            resident.map(|(store, first)| (store, ColumnsAt::From(first))),
            config,
        )
    }

    /// [`Self::commit`] with the columns' store positions named by a
    /// [`ColumnsAt`] rather than one contiguous run.
    pub fn commit_mapped<C: HostColumn<F>>(
        layout: StackedLayout,
        columns: &[&C],
        resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
        config: &ChainConfig,
    ) -> Result<Self, Error> {
        Self::commit_signalled(layout, columns, resident, config, &|| {})
    }

    /// [`Self::commit_mapped`], calling `on_room` once the group's room has
    /// been asked of the card (promised or not) and before the first commit:
    /// a caller that uploads beside the commit waits for it, so its upload
    /// never takes the bytes the commits were about to be promised.
    pub fn commit_signalled<C: HostColumn<F>>(
        layout: StackedLayout,
        columns: &[&C],
        resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
        config: &ChainConfig,
        on_room: &dyn Fn(),
    ) -> Result<Self, Error> {
        Self::commit_inner(layout, columns, resident, config, on_room, false)
    }

    /// [`Self::commit_signalled`] for a group retired before it is opened —
    /// the block prover's phase A: what comes back can give its roots and be
    /// retired, nothing else, so a joint run may be streamed into its leaves
    /// and keep no codeword ([`crate::gpu::streamed_joint_leaves`]).
    pub fn commit_to_retire<C: HostColumn<F>>(
        layout: StackedLayout,
        columns: &[&C],
        resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
        config: &ChainConfig,
        on_room: &dyn Fn(),
    ) -> Result<ToRetire<F>, Error> {
        Self::commit_inner(layout, columns, resident, config, on_room, true).map(ToRetire)
    }

    /// The commit behind [`Self::commit_signalled`] and
    /// [`Self::commit_to_retire`]: `retired` says the group is retired before
    /// it is opened.
    fn commit_inner<C: HostColumn<F>>(
        layout: StackedLayout,
        columns: &[&C],
        resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
        config: &ChainConfig,
        on_room: &dyn Fn(),
        retired: bool,
    ) -> Result<Self, Error> {
        if let Some((_, ColumnsAt::Map(map))) = resident
            && map.len() != columns.len()
        {
            return Err(Error::QueryCountMismatch {
                expected: columns.len(),
                got: map.len(),
            });
        }
        // The stacked polynomials are not built here: each is its columns at
        // their offsets, and both the commit and the opening write those
        // straight into the device's buffer. Assembling a copy on the way is a
        // pass over every byte about to be uploaded.
        let sources: Vec<whir_chain::Stacked<'_, F>> = (0..layout.num_polys())
            .map(|poly| whir_chain::Stacked {
                parts: layout
                    .parts_of(poly)
                    .into_iter()
                    .map(|(column, offset)| (columns[column] as &dyn HostColumn<F>, offset))
                    .collect(),
                resident: resident.map(|(store, at)| {
                    (
                        store,
                        layout
                            .parts_of(poly)
                            .into_iter()
                            .map(|(column, offset)| (at.store_column(column), offset))
                            .collect(),
                    )
                }),
                num_vars: layout.n_stack(),
            })
            .collect();
        // The commits and the openings take turns with the same working set —
        // two commits in flight, then one opening at a time — so the group
        // promises one turn's worth rather than every polynomial promising its
        // own. For eight of them that is nine codewords of room instead of
        // sixteen, and what the difference buys is the widest tables getting a
        // device at all. If the card will not promise it, each commitment
        // promises its own, which is the conservative accounting.
        //
        // ★ AND WHAT EACH COMMITMENT KEEPS OF ITS TREE IS IN THIS NUMBER, as a
        // named term rather than as a surprise. A commitment that is opened
        // keeps its whole tree by default — `(2·num_leaves − 1) × 32` ≈
        // `C · 2^(6−k)` bytes at fold width `k`, HALF a base codeword at the
        // production `k = 4` — or, under `whir::whole_trees` off, its leaf
        // layer alone, `C · 2^(5−k)`, a quarter. So a group of `n` commitments
        // holds up to `n · C/2` more than the codewords alone. It is not
        // reserved here, because the width is not known until the tree is
        // built: each codeword grows THIS reservation when it captures
        // (`DeviceCodeword::capture_leaves`), and `grow` refuses without
        // changing anything when the budget will not take it. A refused
        // retention costs the leaf pass again and nothing else.
        //
        // ⚠ NOTHING of a tree may be held OUTSIDE this number. H4 kept whole
        // node arrays outside any promise, and the card reached 96%, after
        // which commits fell back to the host at ~1.5 GiB each. What is kept
        // now is grown into the room and handed to the evictor for any request
        // it can cover, so a request gets the budget it would get with nothing
        // kept, and the worst case is the old rebuild.
        //
        // ★ HOW MUCH: the turn it is held for (`room_bytes`) — the commits'
        // when it is given back before the openings, which then take their
        // own, and the larger of the two when it is held throughout.
        let park = crate::gpu::room_park();
        let room = if sources.is_empty() {
            None
        } else {
            let turn = if park { Turn::Commit } else { Turn::Both };
            let room =
                crate::gpu::reserve_room(room_bytes(&layout, config, resident.is_none(), turn));
            if room.is_none() && crate::gpu::reserve_budget() > 0 {
                crate::gpu::note_commit_room_refused();
            }
            room
        };
        on_room();
        let transient = room.is_none();
        // A commit spends most of its wall time waiting on a device — the tree
        // coming back — with the next polynomial's transform not yet launched.
        // Committing in pairs covers that wait and no more: a third in flight
        // has nothing left to hide behind, and each one holds a codeword and a
        // tree on the device while it runs. Every polynomial has the same
        // variable count, so they share a domain.
        let commit = |poly: &whir_chain::Stacked<'_, F>| {
            whir_chain::commit_stacked::<F>(poly, config, transient)
        };
        let mut domain = None;
        let mut commitments = Vec::with_capacity(sources.len());
        // ★ One tree a run: each joint run is committed whole (its codewords
        // encoded, then one leaf launch over all of them), every polynomial on
        // its own as today; one run at a time.
        if config.format.round0 == Round0Trees::One {
            for range in round0_trees(sources.len(), config) {
                let (commitment, d) = if range.len() == 1 {
                    commit(&sources[range.start])?
                } else {
                    whir_chain::commit_joint_stacked_for::<F>(
                        &sources[range],
                        config,
                        transient,
                        retired,
                    )?
                };
                commitments.push(commitment);
                domain = Some(d);
            }
        }
        #[cfg(feature = "parallel")]
        let off_pool = PAIRS_OFF_POOL.with(std::cell::Cell::get);
        let pairs = if config.format.round0 == Round0Trees::One {
            &[][..]
        } else {
            &sources[..]
        };
        for pair in pairs.chunks(2) {
            #[cfg(feature = "parallel")]
            let built = if off_pool {
                commit_pair_off_pool(pair, &commit)?
            } else {
                pair.par_iter()
                    .map(commit)
                    .collect::<Result<Vec<_>, Error>>()?
            };
            #[cfg(not(feature = "parallel"))]
            let built = pair.iter().map(commit).collect::<Result<Vec<_>, Error>>()?;
            for (commitment, d) in built {
                commitments.push(commitment);
                domain = Some(d);
            }
        }
        #[cfg(feature = "test-cuda-faults")]
        if commitments.iter().any(|c| c.codeword().on_device())
            && crate::whir_commit::DeviceStackFault::Commit.take()
        {
            return Err(Error::DeviceFailed {
                stage: "committing a prepared stack on CUDA (injected)",
            });
        }
        // ★ THE COMMITS ARE OVER, SO IS THEIR TURN. What runs next is the
        // per-table argument — the whole of it, every table — and only then
        // the openings; the argument reserves against the same budget and
        // takes no turn of the group's. The codewords stay promised: they are
        // what the openings open. The room goes back, and each opening takes
        // it again (`prove`).
        let room = match room {
            None => Room::Own,
            Some(room) if park => {
                room.give_back();
                crate::gpu::note_room_parked();
                Room::Parked
            }
            Some(room) => Room::Held(room),
        };
        Ok(Self {
            layout,
            commitments,
            domain: domain.ok_or(Error::EmptyPolynomial)?,
            room,
        })
    }

    /// [`Self::commit`] with every codeword encoded and every tree hashed on
    /// the host, whatever a card would do — the same roots, since the card's
    /// kernels are checked against these host functions. What a VERIFIER that
    /// derives a commitment of its own (the block's prepared stacks) commits
    /// with, so no card kernel sits on its acceptance path.
    pub fn commit_on_host<C: HostColumn<F>>(
        layout: StackedLayout,
        columns: &[&C],
        config: &ChainConfig,
    ) -> Result<Self, Error> {
        let sources: Vec<whir_chain::Stacked<'_, F>> = (0..layout.num_polys())
            .map(|poly| whir_chain::Stacked {
                parts: layout
                    .parts_of(poly)
                    .into_iter()
                    .map(|(column, offset)| (columns[column] as &dyn HostColumn<F>, offset))
                    .collect(),
                resident: None,
                num_vars: layout.n_stack(),
            })
            .collect();
        let mut domain = None;
        let mut commitments = Vec::with_capacity(sources.len());
        for range in round0_trees(sources.len(), config) {
            let (commitment, d) = if range.len() == 1 {
                whir_chain::commit_stacked_on_host::<F>(&sources[range.start], config)?
            } else {
                whir_chain::commit_joint_stacked_on_host::<F>(&sources[range], config)?
            };
            commitments.push(commitment);
            domain = Some(d);
        }
        Ok(Self {
            layout,
            commitments,
            domain: domain.ok_or(Error::EmptyPolynomial)?,
            room: Room::Own,
        })
    }

    pub fn roots(&self) -> Vec<Commitment> {
        self.commitments.iter().map(|c| c.root()).collect()
    }

    /// Each stacked polynomial's commitment, for a test that reads its paths
    /// on the card.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn commitments_mut(&mut self) -> &mut [CodewordCommitment<F>] {
        &mut self.commitments
    }

    pub fn domain(&self) -> &Domain<F> {
        &self.domain
    }

    pub fn layout(&self) -> &StackedLayout {
        &self.layout
    }

    /// Lets every codeword go — and the room the group promised the card —
    /// keeping the roots and each tree's top (all but its bottom `drop` levels,
    /// [`crate::whir_commit::TreeDrop`]) on the host. See
    /// [`RetiredStack::revive`].
    pub fn retire(
        self,
        drop: crate::whir_commit::TreeDrop,
        config: &ChainConfig,
    ) -> Result<RetiredStack<F>, Error> {
        // The group's room goes back here (`room: _` drops it); each codeword
        // goes as its top comes home, so the card never holds more than it did
        // at the commit.
        let Self {
            layout,
            commitments,
            domain,
            room: _,
        } = self;
        let commitments = commitments
            .into_iter()
            .map(|commitment| commitment.retire(drop, config.format.cap))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(RetiredStack {
            layout,
            commitments,
            domain,
        })
    }
}

/// A group committed and then let go: its layout, its domain, and per stacked
/// polynomial the root and the top of its tree.
///
/// ★ THE BLOCK PROVER'S HOLD BETWEEN ITS TWO PHASES. Every group is committed
/// before any challenge exists, and no card holds every group's codewords, so
/// each group gives its codewords back as soon as its roots are taken and
/// rebuilds them for its opening. What it keeps of a tree is the top: the
/// paths an opening sends are the whole tree's, byte for byte, because the
/// dropped levels are re-hashed from the rebuilt codeword and checked against
/// the kept node before a path leaves (`CodewordCommitment::retire`).
///
/// A clone is the same roots and tops: what a prover that opens the same
/// commitment in more than one proof revives each time.
#[derive(Clone)]
pub struct RetiredStack<F: IsFFTField + IsPrimeField + 'static> {
    layout: StackedLayout,
    commitments: Vec<crate::whir_commit::RetiredCommitment>,
    domain: Domain<F>,
}

impl<F: IsFFTField + IsPrimeField + Send + Sync + 'static> RetiredStack<F>
where
    FieldElement<F>: AsBytes + Sync + Send,
{
    pub fn roots(&self) -> Vec<Commitment> {
        self.commitments.iter().map(|c| c.root()).collect()
    }

    pub fn layout(&self) -> &StackedLayout {
        &self.layout
    }

    pub fn domain(&self) -> &Domain<F> {
        &self.domain
    }

    /// Host bytes kept of the trees.
    pub fn tree_bytes(&self) -> usize {
        self.commitments.iter().map(|c| c.tree_bytes()).sum()
    }

    /// What [`Self::revive`] promises the card, at most, and so what an opening
    /// over it holds: its openings' room and, unless its codewords are revived
    /// over a resident stack as cosets (`resident`, a coset-ordered round 0 and
    /// coset openings in effect, which hold no codeword of their own), every
    /// codeword re-encoded. A plan's number, for a caller deciding what fits
    /// beside other work; the revive takes its own promises as it always has.
    pub fn revive_card_bytes(&self, config: &ChainConfig, resident: bool) -> u64 {
        if self.commitments.is_empty() {
            return 0;
        }
        let room = room_bytes_unnoted(&self.layout, config, !resident, Turn::Open);
        let from_stack = resident
            && config.format.leaves == crate::whir_commit::LeafOrder::Coset
            && crate::gpu::coset_openings_in_effect();
        if from_stack {
            return room;
        }
        let codeword = (1u64 << (self.layout.n_stack() + config.log_blowup))
            .saturating_mul(core::mem::size_of::<FieldElement<F>>() as u64);
        room.saturating_add(codeword.saturating_mul(self.layout.num_polys() as u64))
    }

    /// [`Self::revive_card_bytes`] over a resident store of the columns, as
    /// the upload once revives a stack: on coset leaves with coset openings in
    /// effect, its room alone.
    pub fn revive_over_store_card_bytes(&self, config: &ChainConfig) -> u64 {
        self.revive_card_bytes(config, true)
    }

    /// [`Self::revive_card_bytes`] over the host's columns: its room and every
    /// codeword re-encoded.
    pub fn revive_whole_card_bytes(&self, config: &ChainConfig) -> u64 {
        self.revive_card_bytes(config, false)
    }

    /// The group openable again: every codeword recomputed from `columns` —
    /// the group's columns, in the order they were committed — with no tree
    /// built. `resident` names them on the card as at the commit.
    pub fn revive<C: HostColumn<F>>(
        self,
        columns: &[&C],
        resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
        config: &ChainConfig,
    ) -> Result<StackedCommitment<F>, Error> {
        if let Some((_, ColumnsAt::Map(map))) = resident
            && map.len() != columns.len()
        {
            return Err(Error::QueryCountMismatch {
                expected: columns.len(),
                got: map.len(),
            });
        }
        let Self {
            layout,
            commitments: retired,
            domain,
        } = self;
        // The openings' turn, held from here to the last opening: the codewords
        // come back one at a time and the chain works beside each. The block
        // prover can revive a group while the next group's argument holds its
        // own reservations (its phase-B overlap); a room refused then is
        // counted, and each codeword promises its own working set instead.
        let room = if retired.is_empty() {
            None
        } else {
            let room = crate::gpu::reserve_room(room_bytes(
                &layout,
                config,
                resident.is_none(),
                Turn::Open,
            ));
            if room.is_none() && crate::gpu::reserve_budget() > 0 {
                crate::gpu::note_revive_room_refused();
            }
            room
        };
        let transient = room.is_none();
        // ★ A coset-ordered round 0 is revived over its stack, not re-encoded:
        // each opening evaluates the cosets its queries fall in, a polynomial's
        // own chain and every tree of a grouped run alike (both open a tree
        // through `open_many_capped`). Only where the stack is resident. The
        // successor must then be encoded from the bound message, a run's from
        // its combined one; the chain refuses a fold
        // (`Error::CosetSuccessorNotEncoded`).
        let from_stack = config.format.leaves == crate::whir_commit::LeafOrder::Coset
            && crate::gpu::coset_openings_in_effect();
        // One retired tree a round-0 tree: a joint one revives over every
        // codeword of its run, in slot order.
        let trees = round0_trees(layout.num_polys(), config);
        if trees.len() != retired.len() {
            return Err(Error::JointTreeWidth {
                expected: trees.len(),
                got: retired.len(),
            });
        }
        let mut commitments = Vec::with_capacity(retired.len());
        for (range, retired) in trees.into_iter().zip(retired) {
            let mut codewords = Vec::with_capacity(range.len());
            for poly in range {
                let source = whir_chain::Stacked {
                    parts: layout
                        .parts_of(poly)
                        .into_iter()
                        .map(|(column, offset)| (columns[column] as &dyn HostColumn<F>, offset))
                        .collect(),
                    resident: resident.map(|(store, at)| {
                        (
                            store,
                            layout
                                .parts_of(poly)
                                .into_iter()
                                .map(|(column, offset)| (at.store_column(column), offset))
                                .collect(),
                        )
                    }),
                    num_vars: layout.n_stack(),
                };
                let held = match (&source.resident, from_stack) {
                    (Some((store, parts)), true) => crate::gpu::CosetSource::from_resident(
                        store,
                        parts,
                        layout.n_stack(),
                        config.log_blowup,
                    ),
                    _ => None,
                };
                let codeword = match held {
                    Some(held) => crate::whir_commit::Codeword::Source(
                        crate::whir_commit::SourceCodeword::new(held),
                    ),
                    None => whir_chain::encode_stacked::<F>(&source, config, transient)?,
                };
                codewords.push(codeword);
            }
            commitments.push(retired.revive_joint::<F>(codewords)?);
        }
        Ok(StackedCommitment {
            layout,
            commitments,
            domain,
            room: match room {
                Some(room) => Room::Held(room),
                None => Room::Own,
            },
        })
    }
}

/// One weighted, chained evaluation proof per chain: per stacked polynomial,
/// or per run of them under [`GroupFold::Indexed`] ([`index_chains`]).
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(
    not(feature = "blake2b-320"),
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub struct StackedProof<F: IsField, E: IsField> {
    pub polys: Vec<ChainProof<F, E>>,
}

impl<F: IsField, E: IsField> StackedProof<F, E> {
    /// Codeword elements the openings carry, across every stacked polynomial.
    pub fn opened_elements(&self) -> usize {
        self.polys.iter().map(ChainProof::opened_elements).sum()
    }
}

/// Where each column is claimed.
///
/// One table's sumcheck leaves every one of its columns at the **same** point,
/// which is [`Shared`](Self::Shared). Stacking several tables into one
/// commitment does not: each settles at its own, and the weight stops
/// factoring into slots times a single `eq`.
#[derive(Clone, Copy, Debug)]
pub enum Claimed<'a, E: IsField> {
    Shared(&'a [FieldElement<E>]),
    PerColumn(&'a [Vec<FieldElement<E>>]),
}

impl<E: IsField> Claimed<'_, E> {
    fn point(&self, column: usize) -> Result<&[FieldElement<E>], Error> {
        match self {
            Self::Shared(point) => Ok(point),
            Self::PerColumn(points) => {
                points
                    .get(column)
                    .map(Vec::as_slice)
                    .ok_or(Error::UnknownPolynomial {
                        index: column,
                        len: points.len(),
                    })
            }
        }
    }
}

/// The columns one stacked polynomial holds, as `(column index, placement)`.
fn columns_in(layout: &StackedLayout, poly: usize) -> impl Iterator<Item = (usize, &Placement)> {
    layout
        .placements()
        .iter()
        .enumerate()
        .filter(move |(_, place)| place.poly == poly)
}

/// One column's share of a stacked polynomial's weight: the subcube it owns,
/// the point it is claimed at, and the scale it carries.
///
/// The weight is the sum of these, and each lands in its own range — which is
/// what lets whoever builds it write the cells where they go, here or on a
/// device.
pub struct WeightShare<'a, E: IsField> {
    pub offset: usize,
    pub point: &'a [FieldElement<E>],
    pub scale: FieldElement<E>,
}

/// The shares of `poly`'s weight, one per column it holds.
fn weight_shares<'a, E: IsField>(
    layout: &StackedLayout,
    poly: usize,
    points: &'a Claimed<'a, E>,
    weights: &'a [FieldElement<E>],
) -> Result<Vec<WeightShare<'a, E>>, Error> {
    columns_in(layout, poly)
        .map(|(column, place)| {
            let point = points.point(column)?;
            if point.len() != place.num_vars {
                return Err(Error::VariableCountMismatch {
                    expected: place.num_vars,
                    got: point.len(),
                });
            }
            Ok(WeightShare {
                offset: place.offset,
                point,
                scale: weights[column].clone(),
            })
        })
        .collect()
}

/// `Σ_i gamma^i·eq(prefix_i ‖ point_i, ·)` as a table.
///
/// Each column owns a contiguous subcube of the stack, so its share of the
/// weight is written straight into that range and the gaps stay zero. Columns
/// of different heights cost nothing extra here — the range is just shorter.
pub fn weight_table<E: IsField + 'static>(
    shares: &[WeightShare<'_, E>],
    n_stack: usize,
) -> Result<Mle<E>, Error>
where
    FieldElement<E>: Send + Sync,
{
    let mut table = vec![FieldElement::<E>::zero(); 1usize << n_stack];
    for share in shares {
        let cells = 1usize << share.point.len();
        eq_evals_into(
            share.point,
            &share.scale,
            &mut table[share.offset..share.offset + cells],
        )?;
    }
    Mle::new(table)
}

/// The same weight at an arbitrary point, in closed form.
///
/// A column's prefix picks its subcube out of the stack, so its term is the
/// prefix indicator at the high variables times `eq(point_i, ·)` at the low
/// ones — and how many are "high" is the column's own business, which is what
/// lets heights differ.
///
/// The indicators are the nodes of one binary tree over the stack's subcubes
/// ([`PrefixWalk`]), and columns claimed at one point share its `eq`: about a
/// product a tree node and one a column.
fn weight_at<E: IsField>(
    layout: &StackedLayout,
    poly: usize,
    points: &Claimed<'_, E>,
    weights: &[FieldElement<E>],
    at: &[FieldElement<E>],
) -> Result<FieldElement<E>, Error> {
    if at.len() != layout.n_stack() {
        return Err(Error::VariableCountMismatch {
            expected: layout.n_stack(),
            got: at.len(),
        });
    }
    let mut columns: Vec<(usize, &Placement)> = columns_in(layout, poly).collect();
    columns.sort_unstable_by_key(|(_, place)| place.offset);
    // Per distinct claim point, the weighted indicators of the columns claimed there. Columns of
    // one table lie side by side, so the last group is the likely one.
    let mut groups: Vec<(&[FieldElement<E>], FieldElement<E>)> = Vec::new();
    let mut walk = PrefixWalk::new(at);
    for (column, place) in columns {
        let point = points.point(column)?;
        if point.len() != place.num_vars {
            return Err(Error::VariableCountMismatch {
                expected: place.num_vars,
                got: point.len(),
            });
        }
        let share = &weights[column] * walk.indicator(place);
        match groups.iter_mut().rev().find(|(seen, _)| *seen == point) {
            Some((_, sum)) => *sum += share,
            None => groups.push((point, share)),
        }
    }
    groups
        .iter()
        .try_fold(FieldElement::zero(), |total, (point, sum)| {
            let low = &at[at.len() - point.len()..];
            Ok(total + sum * eq_eval(point, low)?)
        })
}

/// The prefix indicators of a stack's columns at one point, in increasing offset order.
///
/// A column's indicator is `Π_k (at_k or 1 − at_k)` over its prefix bits: a node of a binary tree.
/// The walk holds the path from the root to the last column's node, so the next one forms only the
/// nodes below their common ancestor, one product each; the first of them is the sibling of the
/// node it replaces, which is a subtraction.
struct PrefixWalk<'a, E: IsField> {
    at: &'a [FieldElement<E>],
    /// `path[k]`: the depth-`k` node's index (its first `k` bits) and value.
    path: Vec<(usize, FieldElement<E>)>,
}

impl<'a, E: IsField> PrefixWalk<'a, E> {
    fn new(at: &'a [FieldElement<E>]) -> Self {
        Self {
            at,
            path: vec![(0, FieldElement::one())],
        }
    }

    fn indicator(&mut self, place: &Placement) -> &FieldElement<E> {
        let depth = place.n_stack - place.num_vars;
        let index = place.offset >> place.num_vars;
        let node_at = |k: usize| index >> (depth - k);
        let shared = (1..=depth)
            .take_while(|&k| self.path.get(k).is_some_and(|(i, _)| *i == node_at(k)))
            .count();
        let replaced = self.path.get(shared + 1).map(|(_, value)| value.clone());
        self.path.truncate(shared + 1);
        for k in shared + 1..=depth {
            let parent = &self.path[k - 1].1;
            let value = match &replaced {
                Some(sibling) if k == shared + 1 => parent - sibling,
                _ if node_at(k) & 1 == 1 => parent * &self.at[k - 1],
                _ => parent * (FieldElement::<E>::one() - &self.at[k - 1]),
            };
            self.path.push((node_at(k), value));
        }
        &self.path[depth].1
    }
}

/// A stack's commit-time point over the stack and every polynomial's scale,
/// as a chain's weight reads them ([`ood_scales`]).
type OodAt<'a, E> = (&'a [FieldElement<E>], &'a [FieldElement<E>]);

/// A grouped chain's weight at its `n + m` challenges in binding order
/// (`k0` data, `m` index, the rest): `Σ_p eq(ρ, p)·weight_at_p` with each
/// polynomial's weight read at the `n` data challenges, `at[..k0] ‖
/// at[k0+m..]`. The index sits after the column
/// selectors' first `k0` bits, so a selector longer than `k0` straddles it,
/// and only the data challenges reach `weight_at`.
///
/// With `ood` (the commit-time point over the stack and every polynomial's
/// scale), each polynomial's weight also carries `scale_p·eq(point, data)`
/// ([`crate::commit_ood`]).
#[allow(clippy::too_many_arguments)]
fn grouped_weight_at<E: IsField>(
    layout: &StackedLayout,
    run: std::ops::Range<usize>,
    k0: usize,
    points: &Claimed<'_, E>,
    weights: &[FieldElement<E>],
    ood: Option<OodAt<'_, E>>,
    at: &[FieldElement<E>],
) -> Result<FieldElement<E>, Error> {
    let m = index_vars(run.len());
    if at.len() != layout.n_stack() + m || k0 > layout.n_stack() {
        return Err(Error::VariableCountMismatch {
            expected: layout.n_stack() + m,
            got: at.len(),
        });
    }
    let (head, rest) = at.split_at(k0);
    let (rho, tail) = rest.split_at(m);
    let data: Vec<FieldElement<E>> = head.iter().chain(tail).cloned().collect();
    let ood_eq = match ood {
        Some((point, _)) => Some(eq_eval(point, &data)?),
        None => None,
    };
    let mut total = FieldElement::<E>::zero();
    for (p, poly) in run.clone().enumerate() {
        let eq = eq_index(rho, p);
        let mut weight = weight_at(layout, poly, points, weights, &data)?;
        if let (Some((_, scales)), Some(ood_eq)) = (ood, &ood_eq) {
            weight += &scales[poly] * ood_eq;
        }
        total += eq * weight;
    }
    Ok(total)
}

/// The claimed sum for one stacked polynomial: its columns' values, batched.
fn claimed<E: IsField>(
    layout: &StackedLayout,
    poly: usize,
    values: &[FieldElement<E>],
    weights: &[FieldElement<E>],
) -> Result<FieldElement<E>, Error> {
    Ok(
        columns_in(layout, poly).fold(FieldElement::<E>::zero(), |acc, (column, _)| {
            acc + &weights[column] * &values[column]
        }),
    )
}

/// Where [`ood_claims`] found its column values: how many columns the card
/// evaluated in place and how many the host did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OodCounts {
    pub on_card: usize,
    pub on_host: usize,
}

/// ★ A stack's commit-time out-of-domain claims as the prover holds them from
/// its commit to its opening (WHIR's commitment step, [`crate::commit_ood`]):
/// the point, every column's value at its share of it, and every stacked
/// polynomial's answer.
///
/// The answers are what a transcript absorbs before the challenges the column
/// claims depend on; the column values are what the opening's device rounds
/// read the overlay's share from ([`crate::commit_ood::partial`]).
#[derive(Clone, Debug)]
pub struct OodClaims<E: IsField> {
    pub z0: FieldElement<E>,
    /// Column `c`'s value at the last `h_c` coordinates of
    /// `ood_point(z0, n_stack)`, in placement order.
    pub columns: Vec<FieldElement<E>>,
    /// `F_i(ood_point(z0, n_stack))`, one per stacked polynomial, in
    /// commitment order.
    pub answers: Vec<FieldElement<E>>,
}

/// ★ [`OodClaims`] at `z0` from the columns where they lie: each run of
/// equal-height columns the store holds side by side evaluated on the card in
/// place, in one call, and every other column on the host. The answers follow
/// from the column values ([`crate::commit_ood::answers`]).
pub fn ood_claims<F, E, C>(
    layout: &StackedLayout,
    columns: &[&C],
    resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
    z0: &FieldElement<E>,
) -> Result<(OodClaims<E>, OodCounts), Error>
where
    F: IsField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<E>: Send + Sync,
    C: HostColumn<F>,
{
    let placements = layout.placements();
    if columns.len() != placements.len() {
        return Err(Error::QueryCountMismatch {
            expected: placements.len(),
            got: columns.len(),
        });
    }
    let point = whir_chain::ood_point(z0, layout.n_stack());
    let at = |c: usize| crate::commit_ood::column_point(layout, c, &point);
    let mut values: Vec<Option<FieldElement<E>>> = vec![None; placements.len()];
    let mut counts = OodCounts::default();
    // Every run the card holds is read there, however small: a resident
    // table may be held narrow or as records, and a host read of it would
    // widen the whole table (and keep the copy) for a few columns' values.
    if let Some((store, map)) = &resident {
        let mut c = 0usize;
        while c < placements.len() {
            let height = placements[c].num_vars;
            let first = map.store_column(c);
            let mut end = c + 1;
            while end < placements.len()
                && placements[end].num_vars == height
                && map.store_column(end) == first + (end - c)
            {
                end += 1;
            }
            if let Some(run) = crate::gpu::evaluate_resident_run(store, first, end - c, at(c), 0) {
                counts.on_card += run.len();
                for (slot, value) in values[c..end].iter_mut().zip(run) {
                    *slot = Some(value);
                }
            }
            c = end;
        }
    }
    let missing: Vec<usize> = (0..placements.len())
        .filter(|&c| values[c].is_none())
        .collect();
    counts.on_host = missing.len();
    // ⚠ Each column's host copy is fetched HERE, on the calling thread, before
    // the parallel map. A table held narrow or as records widens on its first
    // host read, once, behind a `OnceLock`, and the widen is itself a parallel
    // map. Fetched inside a job, the worker running the widen picks up a
    // sibling job of the same table while it waits and re-enters the
    // `OnceLock` it is initialising: the pool deadlocks
    // (`a_narrow_tables_answers_end_and_match_its_widened_columns`).
    let hosts: Vec<(usize, &Mle<F>)> = missing.iter().map(|&c| (c, columns[c].host())).collect();
    let one = |&(c, column): &(usize, &Mle<F>)| -> Result<(usize, FieldElement<E>), Error> {
        Ok((c, column.evaluate_in(at(c))?))
    };
    #[cfg(feature = "parallel")]
    let host: Vec<(usize, FieldElement<E>)> =
        hosts.par_iter().map(one).collect::<Result<_, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let host: Vec<(usize, FieldElement<E>)> = hosts.iter().map(one).collect::<Result<_, _>>()?;
    for (c, value) in host {
        values[c] = Some(value);
    }
    let values: Vec<FieldElement<E>> = values
        .into_iter()
        .enumerate()
        .map(|(c, value)| {
            value.ok_or(Error::UnknownPolynomial {
                index: c,
                len: placements.len(),
            })
        })
        .collect::<Result<_, _>>()?;
    let answers = crate::commit_ood::answers(layout, &point, &values)?;
    Ok((
        OodClaims {
            z0: z0.clone(),
            columns: values,
            answers,
        },
        counts,
    ))
}

/// A stack's commit-time out-of-domain claims as the verifier reads them: the
/// point, and one answer per stacked polynomial in commitment order — absorbed
/// by the caller's transcript where they were given, before the challenges,
/// so NOT absorbed again here.
#[derive(Clone, Copy, Debug)]
pub struct CommitOod<'a, E: IsField> {
    /// The point, as the univariate value [`whir_chain::ood_point`] lifts.
    pub z0: &'a FieldElement<E>,
    pub answers: &'a [FieldElement<E>],
}

/// The commit-time claims' batching: after the column claims' challenge, one
/// more, `γ`, and polynomial `i`'s answer carried at `γ^(i+1)`. Distinct
/// powers, so a run's claims cannot cancel one another; none of them `1`, so
/// no answer merges into the column claims' first term. Returns the point over
/// the stack and the scales. Drawn on both sides from here.
fn ood_scales<E, T>(
    z0: &FieldElement<E>,
    layout: &StackedLayout,
    transcript: &mut T,
) -> (Vec<FieldElement<E>>, Vec<FieldElement<E>>)
where
    E: IsField + 'static,
    T: IsTranscript<E>,
{
    let gamma: FieldElement<E> = transcript.sample_field_element();
    let mut scales = challenge_powers(&gamma, layout.num_polys() + 1);
    scales.remove(0);
    (whir_chain::ood_point(z0, layout.n_stack()), scales)
}

/// Proves that every column takes its claimed value at the shared `point`.
///
/// The claims are absorbed before the batching challenge, so the prover cannot
/// pick them after seeing it.
pub fn prove<F, E, T, C>(
    stacked: &StackedCommitment<F>,
    columns: &[&C],
    resident: Option<(&crate::gpu::ResidentColumns, usize)>,
    point: &Claimed<'_, E>,
    values: &[FieldElement<E>],
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<StackedProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    C: HostColumn<F>,
{
    prove_mapped::<F, E, T, C>(
        stacked,
        columns,
        resident.map(|(store, first)| (store, ColumnsAt::From(first))),
        point,
        values,
        config,
        transcript,
    )
}

/// [`prove`] with the columns' store positions named by a [`ColumnsAt`] — the
/// same map the group was committed with.
pub fn prove_mapped<F, E, T, C>(
    stacked: &StackedCommitment<F>,
    columns: &[&C],
    resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
    point: &Claimed<'_, E>,
    values: &[FieldElement<E>],
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<StackedProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    C: HostColumn<F>,
{
    prove_mapped_ood::<F, E, T, C>(
        stacked, columns, resident, point, values, None, config, transcript,
    )
}

/// [`prove_mapped`] with the stack's commit-time out-of-domain claims
/// ([`OodClaims`]) batched into its chains: after the column claims'
/// challenge, `γ` ([`ood_scales`]), and each polynomial's chain proves its
/// column claims plus `γ^(i+1)·y_i` under its weight plus
/// `γ^(i+1)·eq(ood_point(z0), ·)` ([`crate::commit_ood`]). The answers were
/// absorbed where they were given, before the challenges; they are not
/// absorbed here. `None` is [`prove_mapped`], byte for byte.
#[allow(clippy::too_many_arguments)]
pub fn prove_mapped_ood<F, E, T, C>(
    stacked: &StackedCommitment<F>,
    columns: &[&C],
    resident: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
    point: &Claimed<'_, E>,
    values: &[FieldElement<E>],
    ood: Option<&OodClaims<E>>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<StackedProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    C: HostColumn<F>,
{
    if let Some((_, ColumnsAt::Map(map))) = resident
        && map.len() != columns.len()
    {
        return Err(Error::QueryCountMismatch {
            expected: columns.len(),
            got: map.len(),
        });
    }
    let layout = &stacked.layout;
    if values.len() != layout.placements().len() {
        return Err(Error::QueryCountMismatch {
            expected: layout.placements().len(),
            got: values.len(),
        });
    }
    if let Some(claims) = ood
        && (claims.answers.len() != layout.num_polys()
            || claims.columns.len() != layout.placements().len())
    {
        return Err(Error::CommitOodCount {
            expected: layout.num_polys(),
            got: claims.answers.len(),
        });
    }
    for value in values {
        transcript.append_field_element(value);
    }
    let weights = challenge_powers(&transcript.sample_field_element(), values.len());
    let ood = ood.map(|claims| (claims, ood_scales(&claims.z0, layout, transcript)));
    // Polynomial `i`'s overlay: its scale, and the table a card's first rounds
    // read the overlay's share from.
    let overlay_of = |i: usize| -> Result<Option<crate::commit_ood::Overlay<'_, E>>, Error> {
        let Some((claims, (ood_at, scales))) = &ood else {
            return Ok(None);
        };
        Ok(Some(crate::commit_ood::Overlay {
            point: ood_at,
            scale: scales[i].clone(),
            partial: crate::commit_ood::partial(
                layout,
                i,
                ood_at,
                &claims.columns,
                crate::commit_ood::partial_vars(layout, i),
            )?,
        }))
    };

    // ★ THE GROUP'S TURN, TAKEN BACK for as long as its openings run — one at a
    // time, so one turn covers them all — and given back when they end. A
    // refusal is counted and said, and the openings run anyway: see
    // `take_turn` for why there is no other path.
    let _turn = match &stacked.room {
        Room::Parked => crate::gpu::take_turn(
            room_bytes(layout, config, resident.is_none(), Turn::Open),
            stacked.commitments.len(),
            layout.n_stack(),
        ),
        Room::Own | Room::Held(_) => None,
    };
    // The polynomial is its columns at their offsets, handed over as they
    // are — see `StackedCommitment::commit`.
    let poly_of = |i: usize| whir_chain::Stacked {
        parts: layout
            .parts_of(i)
            .into_iter()
            .map(|(column, offset)| (columns[column] as &dyn HostColumn<F>, offset))
            .collect(),
        resident: resident.map(|(store, at)| {
            (
                store,
                layout
                    .parts_of(i)
                    .into_iter()
                    .map(|(column, offset)| (at.store_column(column), offset))
                    .collect(),
            )
        }),
        num_vars: layout.n_stack(),
    };
    let chains = layout_chains::<F>(layout, config)?;
    let trees = round0_trees(layout.num_polys(), config);
    if trees.len() != stacked.commitments.len() {
        return Err(Error::JointTreeWidth {
            expected: trees.len(),
            got: stacked.commitments.len(),
        });
    }
    let tree_of = tree_of(&trees);
    let mut polys = Vec::with_capacity(chains.len());
    for run in chains {
        if run.len() == 1 {
            let i = run.start;
            // The weight goes down as its shares: a device writes them into its
            // own buffer, and the host materializes the table only if none does.
            polys.push(whir_chain::prove_shared_ood::<F, E, T>(
                &poly_of(i),
                &weight_shares(layout, i, point, &weights)?,
                overlay_of(i)?.as_ref(),
                layout.n_stack(),
                &stacked.commitments[tree_of[i]],
                &stacked.domain,
                config,
                transcript,
            )?);
            continue;
        }
        let sources: Vec<whir_chain::Stacked<'_, F>> = run.clone().map(&poly_of).collect();
        let shares = run
            .clone()
            .map(|i| weight_shares(layout, i, point, &weights))
            .collect::<Result<Vec<_>, Error>>()?;
        let overlays = run
            .clone()
            .map(&overlay_of)
            .collect::<Result<Option<Vec<_>>, Error>>()?;
        if config.format.round0 == Round0Trees::One {
            polys.push(whir_chain::prove_joint_shared_ood::<F, E, T>(
                &sources,
                &shares,
                overlays.as_deref(),
                layout.n_stack(),
                &stacked.commitments[tree_of[run.start]],
                &stacked.domain,
                config,
                transcript,
            )?);
            continue;
        }
        let commitments: Vec<&CodewordCommitment<F>> =
            run.map(|i| &stacked.commitments[tree_of[i]]).collect();
        polys.push(whir_chain::prove_grouped_shared_ood::<F, E, T>(
            &sources,
            &shares,
            overlays.as_deref(),
            layout.n_stack(),
            &commitments,
            &stacked.domain,
            config,
            transcript,
        )?);
    }

    Ok(StackedProof { polys })
}

/// Verifies the column claims against the stacked commitments.
///
/// The layout is public and derived from the column heights, so it is not part
/// of the proof. A chain's refusal is reported as its first polynomial's
/// `ColumnOpeningRejected` (a shape refusal by its own name); the cause is
/// [`verify_traced`]'s.
#[allow(clippy::too_many_arguments)]
pub fn verify<F, E, T>(
    proof: &StackedProof<F, E>,
    layout: &StackedLayout,
    roots: &[Commitment],
    point: &Claimed<'_, E>,
    values: &[FieldElement<E>],
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    verify_traced::<F, E, T>(
        proof, layout, roots, point, values, domain, config, transcript,
    )
    .map_err(Refusal::into_error)
}

/// [`verify`] with the stack's commit-time out-of-domain claims
/// ([`CommitOod`]): after the column claims' challenge, `γ`; each chain's
/// claim gains `γ^(i+1)·y_i` and its weight `γ^(i+1)·eq(ood_point(z0), ·)`,
/// evaluated in closed form at the chain's final point. A count of answers
/// other than one per polynomial is refused before anything is absorbed.
/// `None` is [`verify`], byte for byte.
#[allow(clippy::too_many_arguments)]
pub fn verify_ood<F, E, T>(
    proof: &StackedProof<F, E>,
    layout: &StackedLayout,
    roots: &[Commitment],
    point: &Claimed<'_, E>,
    values: &[FieldElement<E>],
    ood: Option<CommitOod<'_, E>>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    verify_traced_ood::<F, E, T>(
        proof, layout, roots, point, values, ood, domain, config, transcript,
    )
    .map_err(Refusal::into_error)
}

/// Why [`verify_traced`] refused: before any chain ran, with the error
/// [`verify`] returns as it is, or in chain `chain` — whose first polynomial is
/// `poly` — with the chain verifier's own error, the check that refused.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    Before(Error),
    Chain {
        chain: usize,
        poly: usize,
        cause: Error,
    },
}

impl Refusal {
    /// The error [`verify`] reports: a shape refusal by its own name, any other
    /// chain refusal as the chain's first polynomial's `ColumnOpeningRejected`.
    pub fn into_error(self) -> Error {
        match self {
            Refusal::Before(e) => e,
            Refusal::Chain { cause, poly, .. } => match cause {
                Error::GroupedShape(_)
                | Error::FrontierShape(_)
                | Error::FrontierRejected { .. }
                | Error::FrontierLeftover { .. } => cause,
                _ => Error::ColumnOpeningRejected { column: poly },
            },
        }
    }
}

/// [`verify`], its refusal carrying the cause ([`Refusal`]): which chain, and
/// the check inside it that refused. The verdict and the transcript are
/// [`verify`]'s.
#[allow(clippy::too_many_arguments)]
pub fn verify_traced<F, E, T>(
    proof: &StackedProof<F, E>,
    layout: &StackedLayout,
    roots: &[Commitment],
    point: &Claimed<'_, E>,
    values: &[FieldElement<E>],
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Refusal>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    verify_traced_ood::<F, E, T>(
        proof, layout, roots, point, values, None, domain, config, transcript,
    )
}

/// [`verify_ood`], its refusal carrying the cause, as [`verify_traced`]'s.
#[allow(clippy::too_many_arguments)]
pub fn verify_traced_ood<F, E, T>(
    proof: &StackedProof<F, E>,
    layout: &StackedLayout,
    roots: &[Commitment],
    point: &Claimed<'_, E>,
    values: &[FieldElement<E>],
    ood: Option<CommitOod<'_, E>>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Refusal>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    if let Some(ood) = &ood
        && ood.answers.len() != layout.num_polys()
    {
        return Err(Refusal::Before(Error::CommitOodCount {
            expected: layout.num_polys(),
            got: ood.answers.len(),
        }));
    }
    if values.len() != layout.placements().len() {
        return Err(Refusal::Before(Error::QueryCountMismatch {
            expected: layout.placements().len(),
            got: values.len(),
        }));
    }
    // One root per round-0 tree (one a polynomial, or one a joint run), and —
    // before anything is absorbed — one chain per run of the verifier's own
    // split, never the proof's count.
    let chains = layout_chains::<F>(layout, config).map_err(Refusal::Before)?;
    let trees = round0_trees(layout.num_polys(), config);
    let tree_of = tree_of(&trees);
    let per_poly = config.format.group == GroupFold::PerPoly;
    if roots.len() != trees.len() || (per_poly && proof.polys.len() != layout.num_polys()) {
        return Err(Refusal::Before(Error::QueryCountMismatch {
            expected: trees.len(),
            // Today's report under `PerPoly`; under `Indexed` the root count,
            // the chain count being refused by name below.
            got: if per_poly {
                proof.polys.len().min(roots.len())
            } else {
                roots.len()
            },
        }));
    }
    if proof.polys.len() != chains.len() {
        return Err(Refusal::Before(Error::GroupedShape(
            GroupedShape::ChainCount {
                expected: chains.len(),
                got: proof.polys.len(),
            },
        )));
    }
    for value in values {
        transcript.append_field_element(value);
    }
    let weights = challenge_powers(&transcript.sample_field_element(), values.len());
    let ood = ood.map(|ood| (ood.answers, ood_scales(ood.z0, layout, transcript)));
    // Polynomial `i`'s answer, at its scale, on its chain's claim.
    let ood_claim = |i: usize| match &ood {
        Some((answers, (_, scales))) => &scales[i] * &answers[i],
        None => FieldElement::<E>::zero(),
    };
    let ood_at = ood
        .as_ref()
        .map(|(_, (at, scales))| (at.as_slice(), scales.as_slice()));

    for (chain, (eval_proof, run)) in proof.polys.iter().zip(chains).enumerate() {
        let refused = |cause: Error| Refusal::Chain {
            chain,
            poly: run.start,
            cause,
        };
        if run.len() == 1 {
            let i = run.start;
            whir_chain::verify_weighted::<F, E, T, _>(
                eval_proof,
                &roots[tree_of[i]],
                |at: &[FieldElement<E>]| {
                    let mut weight = weight_at(layout, i, point, &weights, at)?;
                    if let Some((ood_point, scales)) = ood_at {
                        weight += &scales[i] * eq_eval(ood_point, at)?;
                    }
                    Ok(weight)
                },
                claimed(layout, i, values, &weights).map_err(Refusal::Before)? + ood_claim(i),
                layout.n_stack(),
                domain,
                config,
                transcript,
            )
            .map_err(refused)?;
            continue;
        }
        // The run's claim is its polynomials' claims summed: one γ for the
        // whole group, its powers indexed by the group's columns, so no two
        // polynomials share an exponent (the exponents are distinct). Their
        // commit-time answers ride along at their own powers.
        let mut claim = FieldElement::<E>::zero();
        for i in run.clone() {
            claim += claimed(layout, i, values, &weights).map_err(Refusal::Before)? + ood_claim(i);
        }
        let k0 = config
            .schedule(layout.n_stack())
            .first()
            .copied()
            .unwrap_or(0);
        if config.format.round0 == Round0Trees::One {
            whir_chain::verify_joint::<F, E, T, _>(
                eval_proof,
                &roots[tree_of[run.start]],
                run.len(),
                |at: &[FieldElement<E>]| {
                    grouped_weight_at(layout, run.clone(), k0, point, &weights, ood_at, at)
                },
                claim,
                layout.n_stack(),
                domain,
                config,
                transcript,
            )
            .map_err(refused)?;
            continue;
        }
        whir_chain::verify_grouped::<F, E, T, _>(
            eval_proof,
            &roots[run.clone()],
            |at: &[FieldElement<E>]| {
                grouped_weight_at(layout, run.clone(), k0, point, &weights, ood_at, at)
            },
            claim,
            layout.n_stack(),
            domain,
            config,
            transcript,
        )
        .map_err(refused)?;
    }

    Ok(())
}

/// Full reduced claims in table order. The prefix and suffix stacks consume
/// disjoint slices of that order, sharing one sequence of batching powers.
pub struct JointClaims<'a, E: IsField> {
    pub widths: &'a [(usize, usize)],
    pub points: &'a [Vec<FieldElement<E>>],
    pub values: &'a [FieldElement<E>],
}

struct WeightedColumns<E: IsField> {
    points: Vec<Vec<FieldElement<E>>>,
    weights: Vec<FieldElement<E>>,
    values: Vec<FieldElement<E>>,
}

impl<E: IsField + 'static> JointClaims<'_, E> {
    fn batch<T: IsTranscript<E>>(
        &self,
        main: &StackedLayout,
        fixed: &StackedLayout,
        roots: &[Commitment; 2],
        transcript: &mut T,
    ) -> Result<[WeightedColumns<E>; 2], Error> {
        let counts = [main.placements().len(), fixed.placements().len()];
        if self.widths.iter().any(|&(width, prefix)| prefix >= width)
            || self
                .widths
                .iter()
                .map(|&(width, prefix)| width - prefix)
                .sum::<usize>()
                != counts[0]
            || self.widths.iter().map(|&(_, prefix)| prefix).sum::<usize>() != counts[1]
            || self.points.len() != counts.iter().sum::<usize>()
            || self.values.len() != self.points.len()
        {
            return Err(Error::JointPrefix(
                "the claim partition does not cover the two stacks",
            ));
        }
        transcript.append_bytes(b"WHIR JOINT PREFIX V1");
        for (layout, root) in [main, fixed].into_iter().zip(roots) {
            transcript.append_bytes(root);
            transcript.append_bytes(&(layout.n_stack() as u64).to_le_bytes());
            transcript.append_bytes(&(layout.num_polys() as u64).to_le_bytes());
        }
        transcript.append_bytes(&(self.widths.len() as u64).to_le_bytes());
        let mut at = 0;
        for &(width, prefix) in self.widths {
            let point = &self.points[at];
            transcript.append_bytes(&(width as u64).to_le_bytes());
            transcript.append_bytes(&(prefix as u64).to_le_bytes());
            transcript.append_bytes(&(point.len() as u64).to_le_bytes());
            for coordinate in point {
                transcript.append_field_element(coordinate);
            }
            for col in at..at + width {
                if &self.points[col] != point {
                    return Err(Error::JointPrefix(
                        "table columns have different reduced points",
                    ));
                }
                transcript.append_field_element(&self.values[col]);
            }
            at += width;
        }
        let theta = transcript.sample_field_element();
        let weights = challenge_powers(&theta, self.values.len());
        let mut out = counts.map(|len| WeightedColumns {
            points: Vec::with_capacity(len),
            weights: Vec::with_capacity(len),
            values: Vec::with_capacity(len),
        });
        let mut col = 0;
        for &(width, prefix) in self.widths {
            for offset in 0..width {
                let dest = &mut out[usize::from(offset < prefix)];
                dest.points.push(self.points[col].clone());
                dest.weights.push(weights[col].clone());
                dest.values.push(self.values[col].clone());
                col += 1;
            }
        }
        Ok(out)
    }
}

fn joint_roots(main: &[Commitment], fixed: &[Commitment]) -> Result<[Commitment; 2], Error> {
    match (main, fixed) {
        ([main], [fixed]) => Ok([*main, *fixed]),
        _ => Err(Error::JointPrefix(
            "expected one carried root and one fixed root",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prove_joint_prefix<F, E, T, C>(
    main: &StackedCommitment<F>,
    main_columns: &[&C],
    main_store: Option<(&crate::gpu::ResidentColumns, ColumnsAt<'_>)>,
    fixed: &StackedCommitment<F>,
    fixed_columns: &[&Mle<F>],
    fixed_store: Option<&crate::gpu::ResidentColumns>,
    claims: JointClaims<'_, E>,
    ood: Option<&OodClaims<E>>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<StackedProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    C: HostColumn<F>,
{
    let roots = joint_roots(&main.roots(), &fixed.roots())?;
    let [main_tree] = main.commitments.as_slice() else {
        return Err(Error::JointPrefix("expected one carried tree"));
    };
    let [fixed_tree] = fixed.commitments.as_slice() else {
        return Err(Error::JointPrefix("expected one fixed tree"));
    };
    if fixed.layout.num_polys() != 1
        || main_columns.len() != main.layout.placements().len()
        || fixed_columns.len() != fixed.layout.placements().len()
    {
        return Err(Error::JointPrefix("unexpected stack shape"));
    }
    let [main_claims, fixed_claims] =
        claims.batch(&main.layout, &fixed.layout, &roots, transcript)?;
    let main_points = Claimed::PerColumn(&main_claims.points);
    let fixed_points = Claimed::PerColumn(&fixed_claims.points);
    let overlay = ood.map(|claims| ood_scales(&claims.z0, &main.layout, transcript));
    let overlays = match (ood, &overlay) {
        (Some(ood), Some((at, scales))) => {
            if ood.answers.len() != main.layout.num_polys()
                || ood.columns.len() != main_columns.len()
            {
                return Err(Error::JointPrefix("wrong carried answer count"));
            }
            Some(
                scales
                    .iter()
                    .enumerate()
                    .map(|(p, scale)| {
                        Ok(crate::commit_ood::Overlay {
                            point: at,
                            scale: scale.clone(),
                            partial: crate::commit_ood::partial(
                                &main.layout,
                                p,
                                at,
                                &ood.columns,
                                crate::commit_ood::partial_vars(&main.layout, p),
                            )?,
                        })
                    })
                    .collect::<Result<Vec<_>, Error>>()?,
            )
        }
        _ => None,
    };
    let mut sources = Vec::new();
    let mut shares = Vec::new();
    for p in 0..main.layout.num_polys() {
        let parts = main.layout.parts_of(p);
        sources.push(whir_chain::Stacked {
            parts: parts
                .iter()
                .map(|&(col, at)| (main_columns[col] as &dyn HostColumn<F>, at))
                .collect(),
            resident: main_store.as_ref().map(|(store, map)| {
                (
                    *store,
                    parts
                        .iter()
                        .map(|&(col, at)| (map.store_column(col), at))
                        .collect(),
                )
            }),
            num_vars: main.layout.n_stack(),
        });
        shares.push(weight_shares(
            &main.layout,
            p,
            &main_points,
            &main_claims.weights,
        )?);
    }
    let parts = fixed.layout.parts_of(0);
    let fixed_source = whir_chain::Stacked {
        parts: parts
            .iter()
            .map(|&(col, at)| (fixed_columns[col] as &dyn HostColumn<F>, at))
            .collect(),
        resident: fixed_store.map(|store| (store, parts)),
        num_vars: fixed.layout.n_stack(),
    };
    let fixed_shares = weight_shares(&fixed.layout, 0, &fixed_points, &fixed_claims.weights)?;
    let fixed_claim = claimed(
        &fixed.layout,
        0,
        &fixed_claims.values,
        &fixed_claims.weights,
    )?;
    let proof = whir_chain::prove_joint_prefix(
        &sources,
        &shares,
        overlays.as_deref(),
        &fixed_source,
        &fixed_shares,
        fixed_claim,
        &[main_tree, fixed_tree],
        &main.domain,
        &fixed.domain,
        config,
        transcript,
    )?;
    Ok(StackedProof { polys: vec![proof] })
}

#[allow(clippy::too_many_arguments)]
pub fn verify_joint_prefix<F, E, T>(
    proof: &StackedProof<F, E>,
    main: &StackedLayout,
    main_roots: &[Commitment],
    main_domain: &Domain<F>,
    fixed: &StackedLayout,
    fixed_roots: &[Commitment],
    fixed_domain: &Domain<F>,
    claims: JointClaims<'_, E>,
    ood: Option<CommitOod<'_, E>>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    let [proof] = proof.polys.as_slice() else {
        return Err(Error::JointPrefix("expected one opening chain"));
    };
    if fixed.num_polys() != 1
        || ood
            .as_ref()
            .is_some_and(|ood| ood.answers.len() != main.num_polys())
    {
        return Err(Error::JointPrefix(
            "unexpected fixed width or carried answers",
        ));
    }
    let roots = joint_roots(main_roots, fixed_roots)?;
    let prefix = whir_chain::JointPrefix {
        main_width: main.num_polys(),
        fixed_vars: fixed.n_stack(),
    };
    let lift = prefix.lift(main.n_stack(), main_domain, fixed_domain, config)?;
    let [a, b] = claims.batch(main, fixed, &roots, transcript)?;
    let main_points = Claimed::PerColumn(&a.points);
    let fixed_points = Claimed::PerColumn(&b.points);
    let ood = ood.map(|ood| (ood.answers, ood_scales(ood.z0, main, transcript)));
    let mut y = claimed(fixed, 0, &b.values, &b.weights)?;
    for p in 0..main.num_polys() {
        y += claimed(main, p, &a.values, &a.weights)?;
        if let Some((answers, (_, scales))) = &ood {
            y += &answers[p] * &scales[p];
        }
    }
    let k = config.schedule(main.n_stack())[0];
    let m = index_vars(main.num_polys() + 1);
    let weight = |at: &[FieldElement<E>]| -> Result<FieldElement<E>, Error> {
        if at.len() != main.n_stack() + m {
            return Err(Error::JointPrefix("wrong joint challenge count"));
        }
        let (head, rest) = at.split_at(k);
        let (rho, tail) = rest.split_at(m);
        let data: Vec<_> = head.iter().chain(tail).cloned().collect();
        let selector = data[..lift]
            .iter()
            .fold(FieldElement::<E>::one(), |acc, r| {
                acc * (FieldElement::<E>::one() - r)
            });
        let mut total = eq_index(rho, main.num_polys())
            * selector
            * weight_at(fixed, 0, &fixed_points, &b.weights, &data[lift..])?;
        let overlay = ood
            .as_ref()
            .map(|(_, (point, scales))| eq_eval(point, &data).map(|eq| (eq, scales)))
            .transpose()?;
        for p in 0..main.num_polys() {
            let mut weight = weight_at(main, p, &main_points, &a.weights, &data)?;
            if let Some((eq, scales)) = &overlay {
                weight += &scales[p] * eq;
            }
            total += eq_index(rho, p) * weight;
        }
        Ok(total)
    };
    whir_chain::verify_joint_prefix(
        proof,
        &roots,
        prefix,
        weight,
        y,
        main.n_stack(),
        main_domain,
        fixed_domain,
        config,
        transcript,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whir_hash::WhirTranscriptHash;
    /// The block's BLAKE3 sponge (`whir_hash::WhirTranscriptHash`) beside the
    /// BLAKE3 trees, as production pairs them; the crate default is keccak.
    type DefaultTranscript<E> =
        crypto::fiat_shamir::default_transcript::DefaultTranscript<E, WhirTranscriptHash>;
    use math::field::goldilocks::GoldilocksField as F;

    use crate::whir_chain::GrindBits;

    type FE = FieldElement<F>;

    fn transcript() -> DefaultTranscript<F> {
        DefaultTranscript::<F>::new(b"stacked-eval-test")
    }

    fn config() -> ChainConfig {
        ChainConfig {
            log_blowup: 2,
            log_folding: 2,
            num_queries: 3,
            grind: GrindBits::default(),
            format: crate::whir_chain::ChainFormat::DEFAULT,
        }
    }

    fn column(num_vars: usize, seed: u64) -> Mle<F> {
        Mle::new(
            (0..(1u64 << num_vars))
                .map(|i| FE::from(i.wrapping_add(seed).wrapping_mul(6364136223846793005) >> 11))
                .collect(),
        )
        .unwrap()
    }

    fn point(num_vars: usize) -> Vec<FE> {
        (0..num_vars).map(|i| FE::from(101 + i as u64)).collect()
    }

    /// [`weight_at`]'s definition, a column at a time: its prefix indicator times its `eq`.
    fn weight_a_column_at_a_time(
        layout: &StackedLayout,
        poly: usize,
        points: &[Vec<FE>],
        weights: &[FE],
        at: &[FE],
    ) -> FE {
        columns_in(layout, poly).fold(FE::zero(), |total, (column, place)| {
            let corner: Vec<FE> = place
                .prefix_bits()
                .into_iter()
                .map(|bit| FE::from(u64::from(bit)))
                .collect();
            let (high, low) = at.split_at(corner.len());
            total
                + weights[column]
                    * eq_eval(&corner, high).unwrap()
                    * eq_eval(&points[column], low).unwrap()
        })
    }

    /// The final weight from the shared tree is the sum of the columns' own terms: equal and mixed
    /// heights, a stack with gaps, a column that fills a stack, one-row columns, a second
    /// polynomial, shared and distinct claim points, and evaluation points on and off the cube.
    #[test]
    fn the_shared_weight_is_the_columns_own_terms() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            FE::from(state >> 1)
        };
        let stacks: [(&[usize], usize); 9] = [
            (&[3; 8], 6),
            (&[3; 13], 6),
            (&[4, 3, 3, 2, 2, 5], 6),
            (&[5, 5], 5),
            (&[2, 5, 0, 3, 0, 1], 6),
            (&[0; 7], 3),
            (&[1, 4, 1, 4, 1], 5),
            (&[6], 6),
            (&[0], 9),
        ];
        for (heights, n_stack) in stacks {
            let layout = StackedLayout::build(heights, n_stack).unwrap();
            let weights: Vec<FE> = heights.iter().map(|_| random()).collect();
            let shared: Vec<FE> = (0..n_stack).map(|_| random()).collect();
            let of_a_table: Vec<Vec<FE>> = heights.iter().map(|&h| shared[..h].to_vec()).collect();
            let own: Vec<Vec<FE>> = heights
                .iter()
                .map(|&h| (0..h).map(|_| random()).collect())
                .collect();
            let corner = |bit: fn(usize) -> bool| -> Vec<FE> {
                (0..n_stack).map(|k| FE::from(u64::from(bit(k)))).collect()
            };
            let ats = [
                (0..n_stack).map(|_| random()).collect(),
                corner(|_| false),
                corner(|_| true),
                corner(|k| k % 2 == 1),
            ];
            for points in [&of_a_table, &own] {
                for at in &ats {
                    for poly in 0..=layout.num_polys() {
                        let claimed = Claimed::PerColumn(points);
                        assert_eq!(
                            weight_at(&layout, poly, &claimed, &weights, at).unwrap(),
                            weight_a_column_at_a_time(&layout, poly, points, &weights, at),
                            "heights {heights:?} in 2^{n_stack}, polynomial {poly}"
                        );
                    }
                }
            }
        }
    }

    /// A claim point of another height than its column's is refused, for the first column of a
    /// shared point and for a later one.
    #[test]
    fn a_weight_refuses_a_claim_point_of_another_height() {
        let layout = StackedLayout::build(&[3, 3, 2], 5).unwrap();
        let weights = vec![FE::one(); 3];
        let at = point(5);
        let good = vec![point(3), point(3), point(2)];
        assert!(weight_at(&layout, 0, &Claimed::PerColumn(&good), &weights, &at).is_ok());
        for column in 0..3 {
            for height in [1, 4] {
                let mut bad = good.clone();
                bad[column] = point(height);
                assert!(weight_at(&layout, 0, &Claimed::PerColumn(&bad), &weights, &at).is_err());
            }
        }
        let mut swapped = good.clone();
        swapped[2] = point(3);
        assert!(weight_at(&layout, 0, &Claimed::PerColumn(&swapped), &weights, &at).is_err());
        assert!(weight_at(&layout, 0, &Claimed::Shared(&at[..3]), &weights, &at).is_err());
        assert!(weight_at(&layout, 0, &Claimed::PerColumn(&good), &weights, &at[..4]).is_err());
    }

    /// The stack's twin of the chain's zero-variable refusal: one column of
    /// one row stacks to a single polynomial over no variable, whose chain
    /// opens no tree. Whatever the claimed value or the root, the stack's
    /// verifier refuses it (it used to panic inside the chain).
    #[test]
    fn a_one_cell_stack_is_refused_and_never_accepted() {
        let layout = StackedLayout::build(&[0], 0).unwrap();
        assert_eq!((layout.n_stack(), layout.num_polys()), (0, 1));
        let cfg = config();
        let domain = Domain::<F>::new(cfg.log_blowup).unwrap();
        for (root, y) in [([0u8; 32], FE::zero()), ([9u8; 32], FE::from(3u64))] {
            let proof = StackedProof::<F, F> {
                polys: vec![crate::whir_chain::ChainProof {
                    rounds: Vec::new(),
                    final_value: y,
                }],
            };
            let verdict = verify::<F, _, _>(
                &proof,
                &layout,
                &[root],
                &Claimed::Shared(&[]),
                &[y],
                &domain,
                &cfg,
                &mut transcript(),
            );
            assert!(verdict.is_err(), "a one-cell stack verified: {verdict:?}");
        }
    }

    /// A card commit's plan price holds every polynomial's codeword and half
    /// of one for its tree, and (with a card) its room on top: more
    /// polynomials, more bytes.
    #[test]
    fn a_commits_card_price_holds_its_codewords_trees_and_room() {
        let config = config();
        for (count, num_vars, n_stack) in [(1, 10, 10), (4, 10, 10), (7, 9, 11)] {
            let (layout, _) = stack_of(count, num_vars, n_stack);
            let codeword = (1u64 << (layout.n_stack() + config.log_blowup)) * 8;
            let polys = layout.num_polys() as u64;
            let price = super::commit_card_bytes(&layout, &config);
            assert!(
                price >= polys * (codeword + codeword / 2),
                "{count} columns: {price}"
            );
            // The room is the card's kernels' working set: nothing without one.
            if cfg!(feature = "cuda") {
                assert!(
                    price > polys * (codeword + codeword / 2),
                    "{count} columns: the room is in it"
                );
            }
        }
        let (one, _) = stack_of(1, 10, 10);
        let (four, _) = stack_of(4, 10, 10);
        assert!(super::commit_card_bytes(&four, &config) > super::commit_card_bytes(&one, &config));
    }

    /// `count` columns of one height, and the layout that packs them.
    fn stack_of(count: usize, num_vars: usize, n_stack: usize) -> (StackedLayout, Vec<Mle<F>>) {
        let columns: Vec<Mle<F>> = (0..count)
            .map(|i| column(num_vars, 7 + i as u64 * 13))
            .collect();
        let layout = StackedLayout::build(&vec![num_vars; count], n_stack).unwrap();
        (layout, columns)
    }

    fn values(columns: &[Mle<F>], at: &[FE]) -> Vec<FE> {
        columns.iter().map(|c| c.evaluate(at).unwrap()).collect()
    }

    fn run(
        layout: StackedLayout,
        columns: &[Mle<F>],
        at: &[FE],
        claimed: &[FE],
    ) -> Result<usize, Error> {
        let stacked = StackedCommitment::<F>::commit(
            layout,
            &crate::stacking::borrow(columns),
            None,
            &config(),
        )?;
        let roots = stacked.roots();
        let proof = prove(
            &stacked,
            &crate::stacking::borrow(columns),
            None,
            &Claimed::Shared(at),
            claimed,
            &config(),
            &mut transcript(),
        )?;

        verify::<F, _, _>(
            &proof,
            stacked.layout(),
            &roots,
            &Claimed::Shared(at),
            claimed,
            stacked.domain(),
            &config(),
            &mut transcript(),
        )?;
        Ok(roots.len())
    }

    /// A pair committed off the pool is the pair the pool commits: the same roots,
    /// polynomial by polynomial. The flag is this thread's, and is back as it was after
    /// each call.
    #[test]
    fn pairs_off_the_pool_commit_the_same_roots() {
        let off_pool = || PAIRS_OFF_POOL.with(std::cell::Cell::get);
        // Six columns, two slots per stacked polynomial: three polynomials, a pair and
        // one alone.
        let roots = |off| {
            with_pairs_off_pool(off, || {
                let (layout, columns) = stack_of(6, 3, 4);
                StackedCommitment::<F>::commit(
                    layout,
                    &crate::stacking::borrow(&columns),
                    None,
                    &config(),
                )
                .unwrap()
                .roots()
            })
        };
        let pool = roots(false);
        assert_eq!(pool.len(), 3);
        assert_eq!(roots(true), pool);
        assert!(!off_pool());
        with_pairs_off_pool(true, || {
            with_pairs_off_pool(false, || assert!(!off_pool()));
            assert!(off_pool());
        });
        assert!(!off_pool());
    }

    /// Off the pool, a pair runs on its caller's thread and one of its own, never a
    /// pool thread, in order; an error in either is the pair's.
    #[cfg(feature = "parallel")]
    #[test]
    fn a_pair_off_the_pool_runs_on_threads_of_its_own() {
        let caller = std::thread::current().id();
        let seen = std::sync::Mutex::new(Vec::new());
        let commit = |p: &u32| -> Result<u32, Error> {
            seen.lock().unwrap().push((
                *p,
                std::thread::current().id(),
                rayon::current_thread_index(),
            ));
            if *p == 9 {
                Err(Error::EmptyPolynomial)
            } else {
                Ok(p * 10)
            }
        };
        assert_eq!(
            commit_pair_off_pool(&[1, 2], &commit).unwrap(),
            vec![10, 20]
        );
        assert_eq!(commit_pair_off_pool(&[3], &commit).unwrap(), vec![30]);
        assert!(commit_pair_off_pool(&[1, 9], &commit).is_err());
        assert!(commit_pair_off_pool(&[9, 1], &commit).is_err());
        let seen = seen.into_inner().unwrap();
        assert!(seen.iter().all(|&(_, _, pool)| pool.is_none()), "{seen:?}");
        let thread_of = |p| seen.iter().find(|s| s.0 == p).unwrap().1;
        assert_eq!(thread_of(1), caller);
        assert_ne!(thread_of(2), caller);
        assert_eq!(thread_of(3), caller);
    }

    #[test]
    fn a_forged_column_value_is_rejected() {
        let num_vars = 3;
        let (layout, columns) = stack_of(4, num_vars, 5);
        let at = point(num_vars);
        let mut claimed = values(&columns, &at);
        claimed[2] += FE::one();

        assert!(run(layout, &columns, &at, &claimed).is_err());
    }

    #[test]
    fn swapping_two_column_values_is_rejected() {
        let num_vars = 3;
        let (layout, columns) = stack_of(4, num_vars, 5);
        let at = point(num_vars);
        let mut claimed = values(&columns, &at);
        claimed.swap(0, 1);

        assert!(run(layout, &columns, &at, &claimed).is_err());
    }

    /// Right values, wrong point: the weight pins where they were taken.
    #[test]
    fn values_from_another_point_are_rejected() {
        let num_vars = 3;
        let (layout, columns) = stack_of(4, num_vars, 5);
        let at = point(num_vars);
        let elsewhere: Vec<FE> = at.iter().map(|x| x + FE::one()).collect();
        let claimed = values(&columns, &elsewhere);

        assert!(run(layout, &columns, &at, &claimed).is_err());
    }

    /// And the weight really does read each column out of its own subcube.
    #[test]
    fn the_weight_picks_each_column_out_of_its_slot() {
        let num_vars = 2;
        let (layout, columns) = stack_of(3, num_vars, 4);
        let at = point(num_vars);
        let weights: Vec<FE> = (0..3).map(|i| FE::from(3 + i as u64)).collect();

        let stacked = layout.stack(&crate::stacking::borrow(&columns)).unwrap();
        let claimed = Claimed::Shared(&at);
        let shares = weight_shares(&layout, 0, &claimed, &weights).unwrap();
        let table = weight_table(&shares, layout.n_stack()).unwrap();
        // Σ_x w(x)·stacked(x) must be the batched column values.
        let summed = table
            .evals()
            .iter()
            .zip(stacked[0].evals())
            .fold(FE::zero(), |acc, (w, v)| acc + w * v);
        let expected = values(&columns, &at)
            .iter()
            .zip(&weights)
            .fold(FE::zero(), |acc, (v, w)| acc + v * w);
        assert_eq!(summed, expected);
    }

    #[test]
    fn mixed_heights_in_one_stack_are_rejected() {
        let layout = StackedLayout::build(&[3, 2], 5).unwrap();
        let weights = [FE::one(), FE::one()];
        assert!(matches!(
            weight_shares(&layout, 0, &Claimed::Shared(&point(3)), &weights).err(),
            Some(Error::VariableCountMismatch { .. })
        ));
    }

    #[test]
    fn a_value_per_column_is_required() {
        let num_vars = 3;
        let (layout, columns) = stack_of(4, num_vars, 5);
        let at = point(num_vars);
        let claimed = values(&columns, &at);

        let stacked = StackedCommitment::<F>::commit(
            layout,
            &crate::stacking::borrow(&columns),
            None,
            &config(),
        )
        .unwrap();
        assert!(matches!(
            prove(
                &stacked,
                &crate::stacking::borrow(&columns),
                None,
                &Claimed::Shared(&at),
                &claimed[..3],
                &config(),
                &mut transcript()
            )
            .err(),
            Some(Error::QueryCountMismatch {
                expected: 4,
                got: 3
            })
        ));
    }
}
