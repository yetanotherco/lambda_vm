//! The coset leaf order ([`LeafOrder::Coset`]) on the host: a round-0 tree
//! places block `j` at position `bitrev(j)`, the prover's paths (whole trees
//! and kept tops) and the verifier read it there, and nothing else moves. The
//! order is the 7-round BLAKE3 base's: under any other hash it
//! is refused by name.
//!
//! The refusals across orders are the mutations that show each side's map is
//! load-bearing: a verifier that reads positions in the natural order (the
//! map dropped from the verifier) refuses a coset proof, and a prover whose
//! trees are natural (the map dropped from the prover) is refused by a coset
//! verifier.

use crypto::merkle_tree::cap::CapPolicy;
use math::field::{element::FieldElement, goldilocks::GoldilocksField as F};

use crate::{
    whir_chain::{
        ChainConfig, ChainFormat, FOLD_WORD_COSET, FOLD_WORD_INDEXED, FOLD_WORD_TAG, FirstFold,
        GrindBits, GroupFold, LeafOrder, UnencodedSuccessor, WhirFolds,
    },
    whir_commit::{CodewordCommitment, verify_opening},
};

type FE = FieldElement<F>;

fn config(
    first: Option<usize>,
    log_folding: usize,
    group: GroupFold,
    leaves: LeafOrder,
    cap: CapPolicy,
) -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding,
        num_queries: 9,
        grind: GrindBits::default(),
        format: ChainFormat {
            folds: first.map_or(WhirFolds::Uniform, |k| {
                WhirFolds::First(FirstFold::new(k).unwrap())
            }),
            group,
            leaves,
            cap,
            ..ChainFormat::DEFAULT
        },
    }
}

#[test]
fn the_coset_position_is_an_involution_that_keeps_an_index_past_the_tree() {
    for depth in 0..=10usize {
        let positions: Vec<usize> = (0..1usize << depth)
            .map(|j| LeafOrder::Coset.position(j, depth))
            .collect();
        let mut sorted = positions.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            (0..1usize << depth).collect::<Vec<_>>(),
            "a permutation"
        );
        for (j, &p) in positions.iter().enumerate() {
            assert_eq!(LeafOrder::Coset.position(p, depth), j, "its own inverse");
            assert_eq!(LeafOrder::Natural.position(j, depth), j);
        }
        let past = (1usize << depth) + 3;
        assert_eq!(
            LeafOrder::Coset.position(past, depth),
            past,
            "left for the range check"
        );
    }
    assert_eq!(LeafOrder::Coset.position(1, 3), 4);
    assert_eq!(LeafOrder::Coset.position(3, 3), 6);
    assert_eq!(LeafOrder::Coset.position(6, 5), 12);
}

/// The coset tree holds block `j` at `bitrev(j)` and nowhere else: its opening
/// of `j` authenticates at that position, not at `j`; the natural tree's at
/// `j`.
#[test]
fn a_coset_tree_holds_block_j_at_its_reversed_position() {
    let log_folding = 2;
    let codeword: Vec<FE> = (0..1u64 << 9).map(|i| FE::from(i * i + 17)).collect();
    let natural = CodewordCommitment::<F>::from_codeword_on_host_in(
        codeword.clone(),
        log_folding,
        LeafOrder::Natural,
    )
    .unwrap();
    let coset =
        CodewordCommitment::<F>::from_codeword_on_host_in(codeword, log_folding, LeafOrder::Coset)
            .unwrap();
    assert_ne!(natural.root(), coset.root(), "the order moves the root");
    assert_eq!(coset.leaves(), LeafOrder::Coset);
    let depth = coset.depth();
    for j in [1usize, 2, 5, 6, 77, 100] {
        let at = LeafOrder::Coset.position(j, depth);
        assert_ne!(at, j, "a block whose position moves");
        let opened = coset.open(j).unwrap();
        assert_eq!(
            opened.values,
            natural.open(j).unwrap().values,
            "the same block"
        );
        assert!(
            verify_opening::<F>(&coset.root(), depth, at, &opened),
            "block {j} at {at}"
        );
        assert!(
            !verify_opening::<F>(&coset.root(), depth, j, &opened),
            "block {j} not at {j}"
        );
        assert!(verify_opening::<F>(
            &natural.root(),
            depth,
            j,
            &natural.open(j).unwrap()
        ));
    }
}

/// The order is part of the statement's fold word, on top of every other
/// word, and never part of the default's.
#[test]
fn the_coset_order_has_its_own_fold_word_and_is_not_the_default() {
    assert!(ChainFormat::DEFAULT.is_default());
    assert_eq!(ChainFormat::DEFAULT.leaves, LeafOrder::Natural);
    let mut words = Vec::new();
    for first in [None, Some(6)] {
        for group in [GroupFold::PerPoly, GroupFold::Indexed] {
            let natural = config(first, 4, group, LeafOrder::Natural, CapPolicy::Off);
            let coset = config(first, 4, group, LeafOrder::Coset, CapPolicy::Off);
            assert!(!coset.format.is_default());
            assert_eq!(
                coset.fold_word(),
                natural.fold_word() | FOLD_WORD_TAG | FOLD_WORD_COSET,
                "{first:?} {group:?}"
            );
            assert_eq!(natural.fold_word() & FOLD_WORD_COSET, 0);
            words.push(natural.fold_word());
            words.push(coset.fold_word());
        }
    }
    assert_eq!(
        config(
            None,
            4,
            GroupFold::PerPoly,
            LeafOrder::Natural,
            CapPolicy::Off
        )
        .fold_word(),
        4
    );
    let mut distinct = words.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), words.len(), "eight formats, eight words");
    assert_ne!(FOLD_WORD_COSET, FOLD_WORD_INDEXED);
}

/// A coset round 0 whose successor was not encoded is refused by cause: the
/// knob off whatever the factors, then factors on the host, then the card
/// declining. (The paths themselves need a card: `tests/whir_coset_device_b3.rs`.)
#[test]
fn an_unencoded_successor_is_named_by_its_cause() {
    assert_eq!(
        UnencodedSuccessor::of(false, true),
        UnencodedSuccessor::KnobOff
    );
    assert_eq!(
        UnencodedSuccessor::of(false, false),
        UnencodedSuccessor::KnobOff
    );
    assert_eq!(
        UnencodedSuccessor::of(true, false),
        UnencodedSuccessor::HostFactors
    );
    assert_eq!(
        UnencodedSuccessor::of(true, true),
        UnencodedSuccessor::CardDeclined
    );
}

/// `sample_u64_pow2`'s bits (low first, `depth` of them), reversed as the
/// leaf's `walk_bits` does at round 0, recomposed low first.
fn reversed_walk(q: usize, depth: usize) -> usize {
    let bits: Vec<bool> = (0..depth).map(|t| (q >> t) & 1 == 1).collect();
    bits.iter()
        .rev()
        .enumerate()
        .fold(0usize, |acc, (t, &b)| acc | (usize::from(b) << t))
}

/// ★ The host's coset position is the leaf walk's: the query's bits reversed
/// and recomposed low first, at every depth to 32 (the ends, the middle and
/// pseudo-random samples). And no alias: a bijection of `[0, 2^d)` at every
/// depth a round-0 tree of the block can have below 2^17 leaves, checked whole.
#[test]
fn the_coset_position_is_the_reversed_little_endian_walk() {
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    for depth in 1..=32usize {
        let top = (1usize << depth) - 1;
        let mut samples = vec![0usize, 1, top, top >> 1, 1 << (depth - 1)];
        for _ in 0..64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            samples.push((x as usize) & top);
        }
        for q in samples {
            assert_eq!(
                LeafOrder::Coset.position(q, depth),
                reversed_walk(q, depth),
                "q {q} depth {depth}"
            );
        }
    }
    for depth in 0..=16usize {
        let mut seen = vec![false; 1 << depth];
        for q in 0..1usize << depth {
            let p = LeafOrder::Coset.position(q, depth);
            assert!(p < 1 << depth && !seen[p], "depth {depth}: {q} -> {p}");
            seen[p] = true;
        }
    }
}
