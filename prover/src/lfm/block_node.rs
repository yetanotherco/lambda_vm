//! Verify each child with [`super::per_table_aggregator::emit_leg`] and its program ID fixed at
//! emission. Compare the children's transcript state digests so they share the statement, roots and
//! challenges. Compare attestation IDs and public output halves so they describe the same block.
//!
//! Non-top nodes publish the sum of child bus contributions; the top node requires zero. The
//! validated partition designates exactly one leaf to subtract the COMMIT target. Each child
//! program ID binds its instance list, whose coverage is checked during emission.

use crate::tables::types::{FE, FEE};

use super::builder::{Ext, LfmBuilder};
use super::per_table_aggregator::{HintedPublicWord, LegCells, assert_words_equal};

/// Words of the block's id in a [`BlockLayout`]: the id is one node wide
/// ([`crate::b2h::bind_digest`]), two words at 32-byte nodes, three under `blake2b-320`.
pub const ID_WORDS: usize = super::edsl::NODE_WORDS;

/// Child public words are `[id…, state…, output halves…, bus share]`. The top node omits the bus
/// share after checking it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    /// Words the transcript state digest occupies: one on an algebraic hash, two
    /// on a byte hash (`edsl::digest_words`).
    pub state_words: usize,
    pub out_halves: usize,
    /// Whether the last word is the bus sum.
    pub has_sum: bool,
}

impl BlockLayout {
    /// What a leaf and a non-top node publish.
    pub fn child(state_words: usize, out_halves: usize) -> Self {
        Self {
            state_words,
            out_halves,
            has_sum: true,
        }
    }

    /// What the top node publishes.
    pub fn top(state_words: usize, out_halves: usize) -> Self {
        Self {
            state_words,
            out_halves,
            has_sum: false,
        }
    }

    pub fn id(&self, half: usize) -> usize {
        half
    }
    pub fn state(&self, w: usize) -> usize {
        ID_WORDS + w
    }
    pub fn out_half(&self, i: usize) -> usize {
        ID_WORDS + self.state_words + i
    }
    pub fn sum(&self) -> usize {
        assert!(self.has_sum, "the top node publishes no sum");
        ID_WORDS + self.state_words + self.out_halves
    }
    pub fn total(&self) -> usize {
        ID_WORDS + self.state_words + self.out_halves + usize::from(self.has_sum)
    }
}

/// Which of the cross-child checks a node emits. Production emits all of them
/// ([`BlockBindings::ALL`]) and no production signature takes another set; the
/// weakened sets exist so each negative test can show its check is the one doing
/// the refusing ([`bind_and_publish_with`], test-only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockBindings {
    id: bool,
    state: bool,
    out: bool,
    /// The top node's zero assert on the bus sum.
    bus: bool,
}

impl BlockBindings {
    pub(crate) const ALL: Self = Self {
        id: true,
        state: true,
        out: true,
        bus: true,
    };

    /// [`Self::ALL`] minus the named check — a mutation, test-only.
    #[cfg(all(test, feature = "test-security"))]
    pub(crate) fn without(check: &str) -> Self {
        let mut b = Self::ALL;
        match check {
            "id" => b.id = false,
            "state" => b.state = false,
            "out" => b.out = false,
            "bus" => b.bus = false,
            other => panic!("no block binding named `{other}`"),
        }
        b
    }
}

/// The sum a child published, as an extension cell. Lanes past `EXT_DEGREE`
/// of an extension publish are zero by construction (lane 3 on the cubic, none
/// under `ext4`); asserted so a word that is not one cannot be summed as if it
/// were.
fn hinted_ext(b: &mut LfmBuilder, w: &HintedPublicWord) -> Ext {
    const D: usize = crate::tables::types::EXT_DEGREE;
    if D < 4 {
        let zero = b.felt_const(FE::from(0u64));
        for lane in &w.lanes[D..] {
            b.assert_eq(*lane, zero);
        }
    }
    b.pack_ext(core::array::from_fn(|i| w.lanes[i]))
}

/// The cross-child checks on verified children's published words, and the sum of
/// their bus shares.
fn emit_block_bindings(
    b: &mut LfmBuilder,
    legs: &[LegCells],
    layout: &BlockLayout,
    checks: BlockBindings,
) -> Ext {
    assert!(!legs.is_empty(), "a node has children");
    assert!(layout.has_sum, "children publish their bus share");
    let first = &legs[0];
    for leg in &legs[1..] {
        if checks.id {
            for half in 0..ID_WORDS {
                assert_words_equal(
                    b,
                    &first.publics[layout.id(half)],
                    &leg.publics[layout.id(half)],
                );
            }
        }
        if checks.state {
            for w in 0..layout.state_words {
                assert_words_equal(
                    b,
                    &first.publics[layout.state(w)],
                    &leg.publics[layout.state(w)],
                );
            }
        }
        if checks.out {
            for i in 0..layout.out_halves {
                assert_words_equal(
                    b,
                    &first.publics[layout.out_half(i)],
                    &leg.publics[layout.out_half(i)],
                );
            }
        }
    }
    let shares: Vec<Ext> = legs
        .iter()
        .map(|leg| hinted_ext(b, &leg.publics[layout.sum()]))
        .collect();
    let (head, rest) = shares.split_first().expect("nonempty");
    rest.iter().fold(*head, |acc, s| b.eadd(acc, *s))
}

/// Everything a node does after verifying its children: the cross-child checks,
/// the top node's bus close, and the publishes.
pub fn bind_and_publish(b: &mut LfmBuilder, legs: &[LegCells], layout: &BlockLayout, top: bool) {
    bind(b, legs, layout, top, BlockBindings::ALL);
}

/// [`bind_and_publish`] under a weakened binding set — a mutation, test-only.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn bind_and_publish_with(
    b: &mut LfmBuilder,
    legs: &[LegCells],
    layout: &BlockLayout,
    top: bool,
    checks: BlockBindings,
) {
    bind(b, legs, layout, top, checks);
}

fn bind(
    b: &mut LfmBuilder,
    legs: &[LegCells],
    layout: &BlockLayout,
    top: bool,
    checks: BlockBindings,
) {
    let sum = emit_block_bindings(b, legs, layout, checks);
    if top && checks.bus {
        let zero = b.ext_const(&FEE::zero());
        b.assert_eq_ext(sum, zero);
    }
    emit_block_publishes(b, &legs[0], layout, (!top).then_some(sum));
}

/// Republish the first child's id, state and output halves in the form a child
/// published them, then the node's sum unless this is the top.
fn emit_block_publishes(
    b: &mut LfmBuilder,
    first: &LegCells,
    layout: &BlockLayout,
    sum: Option<Ext>,
) {
    for half in 0..ID_WORDS {
        let lanes = &first.publics[layout.id(half)].lanes;
        let word = b.pack_word([lanes[0], lanes[1], lanes[2], lanes[3]]);
        b.public(word);
    }
    for w in 0..layout.state_words {
        let lanes = &first.publics[layout.state(w)].lanes;
        let word = b.pack_word([lanes[0], lanes[1], lanes[2], lanes[3]]);
        b.public(word);
    }
    for i in 0..layout.out_halves {
        b.public(first.publics[layout.out_half(i)].lanes[0].as_cell());
    }
    if let Some(s) = sum {
        b.public(s.as_cell());
    }
}

#[cfg(test)]
mod layout_tests {
    use super::BlockLayout;

    /// A layout's positions and total: the id, the state, the output halves, then the bus share
    /// (a child's; the top node publishes none).
    #[test]
    fn a_layout_is_todays() {
        for state in [1usize, 2] {
            for out in [0usize, 1, 48, 50] {
                for (layout, sum) in [
                    (BlockLayout::child(state, out), true),
                    (BlockLayout::top(state, out), false),
                ] {
                    assert_eq!(
                        layout.total(),
                        super::ID_WORDS + state + out + usize::from(sum)
                    );
                    assert_eq!(layout.state(0), super::ID_WORDS);
                    assert_eq!(layout.out_half(0), super::ID_WORDS + state);
                    if sum {
                        assert_eq!(layout.sum(), super::ID_WORDS + state + out);
                    }
                }
            }
        }
    }
}
