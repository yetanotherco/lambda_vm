//! Arena reads. Every count comes from the plan (the shapes and the format), never from a proof,
//! and the cursor is opaque: a body advances it by those counts and cannot read where it is.

use alloc::vec::Vec;

use crate::KcBuild;
use crate::chain::{ChainRoundWires, RoundNonces};
use crate::open::{BlockValues, QueryOpening, Siblings};

/// One WHIR round's arena words, in the order the packer writes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundWords {
    /// Sumcheck messages, two evaluations each.
    pub messages: usize,
    /// The nonce slots the layout carries: folding, out-of-domain, query.
    pub carries: [bool; 3],
    /// The current trees' cap nodes, when the round owns its trees (else 0).
    pub cap_nodes: usize,
    /// Openings (queries times trees; 0 when the round opens nothing).
    pub openings: usize,
    /// Values in one opened block.
    pub block: usize,
    /// The opened blocks hold base values (round 0) rather than extension values.
    pub base_block: bool,
    /// Siblings in one opening's path.
    pub path: usize,
    /// The successor's root and its out-of-domain value follow.
    pub next: bool,
    /// The final-polynomial round's sent values (0 elsewhere).
    pub sent: usize,
    /// Words in one Merkle node (root, cap node, sibling): the builder's
    /// [`crate::NodeHash::node_words`] (checked where the words are read).
    pub node: usize,
}

impl RoundWords {
    /// Arena words of this round.
    pub fn words(&self) -> usize {
        let nonces = self.carries.iter().filter(|&&c| c).count();
        2 * self.messages
            + nonces
            + self.openings * (self.block + self.node * self.path)
            + self.node * self.cap_nodes
            + if self.next { self.node + 1 } else { 0 }
            + self.sent
    }
}

/// A current block's wires, in the field its round holds them in.
pub enum CurrentBlock<B: KcBuild> {
    Base(Vec<B::Felt>),
    Ext(Vec<B::Ext>),
}

impl<B: KcBuild> CurrentBlock<B> {
    fn as_block(&self) -> BlockValues<'_, B> {
        match self {
            CurrentBlock::Base(v) => BlockValues::Base(v),
            CurrentBlock::Ext(v) => BlockValues::Ext(v),
        }
    }
}

/// One current opening: the block and its path.
pub type CurrentOpening<B> = (CurrentBlock<B>, Vec<<B as KcBuild>::Digest>);
/// One successor opening: the block and its path.
pub type NextOpening<B> = (Vec<<B as KcBuild>::Ext>, Vec<<B as KcBuild>::Digest>);

/// One chain's round wires, hinted and owned (a [`ChainRoundWires`] borrows them).
pub struct RoundStorage<B: KcBuild> {
    pub sumchecks: Vec<Vec<Vec<B::Ext>>>,
    pub currents: Vec<Vec<CurrentOpening<B>>>,
    pub nexts: Vec<Vec<NextOpening<B>>>,
    pub roots: Vec<Option<B::Digest>>,
    pub oods: Vec<Option<B::Ext>>,
    pub nonces: Vec<RoundNonces<B::Felt>>,
    /// Per round: the current trees' caps when the round owns them.
    pub current_caps: Vec<Vec<B::Digest>>,
    /// Per round: the successor's cap (empty under the round form).
    pub next_caps: Vec<Vec<B::Digest>>,
    /// Per round: the final-polynomial round's sent values (empty elsewhere).
    pub sent: Vec<Vec<B::Ext>>,
}

/// Hinted words served in order.
struct Words<'a, E> {
    w: &'a [E],
    k: usize,
}

impl<E: Copy> Words<'_, E> {
    fn next(&mut self) -> E {
        let e = self.w[self.k];
        self.k += 1;
        e
    }
}

/// The next word as a base wire.
fn felt<B: KcBuild>(b: &mut B, w: &mut Words<'_, B::Ext>) -> B::Felt {
    let c = b.ext_cell(w.next());
    b.cell_felt(c)
}

/// The next node's words as a node ([`crate::NodeHash::node_words`] of them).
fn node<B: KcBuild>(b: &mut B, w: &mut Words<'_, B::Ext>) -> B::Digest {
    let mut words = Vec::with_capacity(B::HASH.node_words());
    for _ in 0..B::HASH.node_words() {
        let e = w.next();
        words.push(b.ext_cell(e));
    }
    b.digest_of(&words)
}

/// Words of one chain whose rounds are `rounds`.
pub fn chain_words(rounds: &[RoundWords]) -> usize {
    rounds.iter().map(RoundWords::words).sum()
}

impl<B: KcBuild> RoundStorage<B> {
    /// Every round's wires from `*at`, in the packer's order: one run of hints (nothing is
    /// emitted between them), served in order. `*at` advances by [`chain_words`].
    pub fn hint(b: &mut B, at: &mut B::Cursor, rounds: &[RoundWords]) -> Self {
        assert!(
            rounds.iter().all(|r| r.node == B::HASH.node_words()),
            "the plan's nodes are the builder's hash's words"
        );
        let pre = b.hint_run(at, chain_words(rounds));
        let mut w = Words { w: &pre, k: 0 };
        let mut out = Self {
            sumchecks: Vec::with_capacity(rounds.len()),
            currents: Vec::with_capacity(rounds.len()),
            nexts: Vec::with_capacity(rounds.len()),
            roots: Vec::with_capacity(rounds.len()),
            oods: Vec::with_capacity(rounds.len()),
            nonces: Vec::with_capacity(rounds.len()),
            current_caps: Vec::with_capacity(rounds.len()),
            next_caps: Vec::with_capacity(rounds.len()),
            sent: Vec::with_capacity(rounds.len()),
        };
        for r in rounds {
            let sumcheck: Vec<Vec<B::Ext>> = (0..r.messages)
                .map(|_| alloc::vec![w.next(), w.next()])
                .collect();
            let [folding, ood, query] = r.carries.map(|c| c.then(|| felt(b, &mut w)));
            let current_cap: Vec<B::Digest> = (0..r.cap_nodes).map(|_| node(b, &mut w)).collect();
            let current: Vec<CurrentOpening<B>> = (0..r.openings)
                .map(|_| {
                    let values = if r.base_block {
                        CurrentBlock::Base((0..r.block).map(|_| felt(b, &mut w)).collect())
                    } else {
                        CurrentBlock::Ext((0..r.block).map(|_| w.next()).collect())
                    };
                    let path = (0..r.path).map(|_| node(b, &mut w)).collect();
                    (values, path)
                })
                .collect();
            let (root, ood_value) = if r.next {
                let root = node(b, &mut w);
                (Some(root), Some(w.next()))
            } else {
                (None, None)
            };
            let sent: Vec<B::Ext> = (0..r.sent).map(|_| w.next()).collect();
            out.sumchecks.push(sumcheck);
            out.currents.push(current);
            out.nexts.push(Vec::new());
            out.roots.push(root);
            out.oods.push(ood_value);
            out.nonces.push(RoundNonces {
                folding,
                ood,
                query,
            });
            out.current_caps.push(current_cap);
            out.next_caps.push(Vec::new());
            out.sent.push(sent);
        }
        assert_eq!(
            w.k,
            pre.len(),
            "the round walk and the word count are one derivation"
        );
        out
    }

    /// The query openings, current and successor, borrowing this storage.
    #[allow(clippy::type_complexity)]
    pub fn openings(&self) -> (Vec<Vec<QueryOpening<'_, B>>>, Vec<Vec<QueryOpening<'_, B>>>) {
        let current = self
            .currents
            .iter()
            .map(|round| {
                round
                    .iter()
                    .map(|(values, path)| QueryOpening {
                        values: values.as_block(),
                        siblings: Siblings::Child(path),
                    })
                    .collect()
            })
            .collect();
        let next = self
            .nexts
            .iter()
            .map(|round| {
                round
                    .iter()
                    .map(|(values, path)| QueryOpening {
                        values: BlockValues::Ext(values),
                        siblings: Siblings::Child(path),
                    })
                    .collect()
            })
            .collect();
        (current, next)
    }

    /// The chain's round wires, borrowing this storage and the openings built from it.
    pub fn wires<'a>(
        &'a self,
        current: &'a [Vec<QueryOpening<'a, B>>],
        next: &'a [Vec<QueryOpening<'a, B>>],
    ) -> Vec<ChainRoundWires<'a, B>> {
        (0..self.sumchecks.len())
            .map(|r| ChainRoundWires {
                sumcheck: &self.sumchecks[r],
                next_root: self.roots[r],
                ood_value: self.oods[r],
                nonces: self.nonces[r],
                current: &current[r],
                next: &next[r],
                current_cap: &self.current_caps[r],
                next_cap: &self.next_caps[r],
                final_poly: &self.sent[r],
            })
            .collect()
    }
}

/// A group's chains: per run, its final value (one word), then its rounds.
pub fn hint_group_chains<B: KcBuild>(
    b: &mut B,
    at: &mut B::Cursor,
    runs: &[Vec<RoundWords>],
) -> (Vec<B::Ext>, Vec<RoundStorage<B>>) {
    let mut finals = Vec::with_capacity(runs.len());
    let mut storage = Vec::with_capacity(runs.len());
    for rounds in runs {
        let w = b.hint_word(at);
        finals.push(b.cell_ext(w));
        storage.push(RoundStorage::hint(b, at, rounds));
    }
    (finals, storage)
}

/// One GKR ladder step's arena words: the shared sumcheck's rounds (`parent` rounds of `degree`
/// evaluations), then `halves` active-tree halves of four values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LadderWords {
    pub parent: usize,
    pub degree: usize,
    pub halves: usize,
}

/// One ladder step as wires: the sumcheck's rounds and each active tree's halves
/// `[p_lo, p_hi, q_lo, q_hi]`.
pub struct LadderStepWires<B: KcBuild> {
    pub sumcheck: Vec<Vec<B::Ext>>,
    pub halves: Vec<[B::Ext; 4]>,
}

/// An argue's bus outputs (`trees` pairs `(p, q)`), then one ladder per bin.
#[allow(clippy::type_complexity)]
pub fn hint_ladders<B: KcBuild>(
    b: &mut B,
    at: &mut B::Cursor,
    trees: usize,
    bins: &[Vec<LadderWords>],
) -> (Vec<(B::Ext, B::Ext)>, Vec<Vec<LadderStepWires<B>>>) {
    let outputs = (0..trees)
        .map(|_| {
            let pq = b.hint_run(at, 2);
            (pq[0], pq[1])
        })
        .collect();
    let gkr = bins
        .iter()
        .map(|bin| {
            bin.iter()
                .map(|step| LadderStepWires {
                    sumcheck: (0..step.parent)
                        .map(|_| b.hint_run(at, step.degree))
                        .collect(),
                    halves: (0..step.halves)
                        .map(|_| {
                            let h = b.hint_run(at, 4);
                            [h[0], h[1], h[2], h[3]]
                        })
                        .collect(),
                })
                .collect()
        })
        .collect();
    (outputs, gkr)
}

/// One table's words after phase G: its factor values, and a shifted table's reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableWords {
    /// Factor values (the table's sources).
    pub sources: usize,
    /// A shifted table's reduction: `(rounds, degree, columns)`.
    pub reduce: Option<(usize, usize, usize)>,
}

/// A batched argue's words after phase G.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AfterGWords {
    /// The constraint sumcheck: `(rounds, evaluations a round)`.
    pub constraint: (usize, usize),
    pub tables: Vec<TableWords>,
    /// A carried stream's whole cell count: its cells past the factor values follow them.
    pub stream_cells: Option<usize>,
}

/// A shifted table's reduction rounds and column values.
pub type ReduceParts<E> = (Vec<Vec<E>>, Vec<E>);

/// A batched argue's wires after phase G.
pub struct AfterGWires<B: KcBuild> {
    pub constraint: Vec<Vec<B::Ext>>,
    pub factor_values: Vec<Vec<B::Ext>>,
    pub stream_tail: Option<Vec<B::Ext>>,
    pub reduce_parts: Vec<Option<ReduceParts<B::Ext>>>,
}

/// A batched argue's wires after phase G, in the packer's order: the constraint rounds, each
/// table's factor values, the stream's remaining cells, then each shifted table's reduction.
pub fn hint_after_g<B: KcBuild>(b: &mut B, at: &mut B::Cursor, w: &AfterGWords) -> AfterGWires<B> {
    let (rounds, width) = w.constraint;
    let constraint = (0..rounds).map(|_| b.hint_run(at, width)).collect();
    let factor_values: Vec<Vec<B::Ext>> =
        w.tables.iter().map(|t| b.hint_run(at, t.sources)).collect();
    let stream_tail = w.stream_cells.map(|total| {
        let c: usize = factor_values.iter().map(Vec::len).sum();
        b.hint_run(at, total.saturating_sub(c))
    });
    let reduce_parts = w
        .tables
        .iter()
        .map(|t| {
            t.reduce.map(|(rounds, degree, columns)| {
                let r = (0..rounds).map(|_| b.hint_run(at, degree)).collect();
                (r, b.hint_run(at, columns))
            })
        })
        .collect();
    AfterGWires {
        constraint,
        factor_values,
        stream_tail,
        reduce_parts,
    }
}
