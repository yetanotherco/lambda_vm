#![cfg(feature = "test-faults")]

//! A successor encode the card declines is COUNTED (`gpu::encode_declines`),
//! and the host encode the chain falls to (`gpu::round_form_host_encodes`)
//! proves the same bytes — for a chain of one polynomial and for a grouped
//! chain over a run of three (`GroupFold::Indexed`). Under the WHIR round form
//! every round that commits a successor encodes it from the bound message,
//! never folds, so the knob (`gpu::force_encode_successor`) does not reach
//! these successors: with it off they encode all the same, and that is no
//! decline.
//!
//! ```text
//! cargo test --release -p multilinear --features cuda,test-faults --test encode_decline_counter -- --test-threads=1
//! ```
//!
//! Needs a GPU. One `#[test]`: the arms switch process-wide overrides and read
//! process-wide counters, and a parallel test would move both.
#![cfg(feature = "cuda")]

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::element::FieldElement;
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
use math::field::goldilocks::GoldilocksField as F;
use multilinear::gpu;
use multilinear::mle::Mle;
use multilinear::stacked_eval::{self, Claimed, StackedCommitment};
use multilinear::stacking::StackedLayout;
use multilinear::whir_chain::{
    CapPolicy, ChainConfig, ChainFormat, FirstFold, GrindBits, GroupFold, WhirFolds,
};

type FE = FieldElement<F>;
type EE = FieldElement<Ext>;

fn config() -> ChainConfig {
    // Under the WHIR round form (rounds became mandatory), at the 8-bit test
    // target over the tallest stack here.
    ChainConfig {
        log_blowup: 2,
        log_folding: 4,
        num_queries: 20,
        grind: GrindBits::default(),
        format: ChainFormat {
            cap: CapPolicy::Auto,
            folds: WhirFolds::First(FirstFold::new(6).unwrap()),
            group: GroupFold::Indexed,
            ..ChainFormat::DEFAULT
        },
    }
    .with_test_round_form(16)
}

fn column(num_vars: usize, seed: u64) -> Mle<F> {
    Mle::new(
        (0..(1u64 << num_vars))
            .map(|i| FE::from(i.wrapping_add(seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11))
            .collect(),
    )
    .unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Encoded,
    Declined,
    KnobOff,
}

/// What one prove moved: successors the card encoded, encodes it declined,
/// and round-form successors encoded on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Moved {
    encoded: u64,
    declined: u64,
    on_host: u64,
}

/// Proves `polys` polynomials of `2^16` (one chain: per polynomial for one,
/// grouped for three) under `arm`; returns the bytes and what the counters
/// moved by.
fn prove(polys: usize, arm: Arm) -> (Vec<u8>, Moved) {
    gpu::force_encode_successor(if arm == Arm::KnobOff {
        Some(false)
    } else {
        None
    });
    gpu::force_encode_decline(arm == Arm::Declined);
    let heights = vec![16usize; polys];
    let columns: Vec<Mle<F>> = (0..polys).map(|i| column(16, 5 + 17 * i as u64)).collect();
    let points: Vec<Vec<EE>> = (0..polys)
        .map(|i| {
            (0..16)
                .map(|j| EE::from(301 + 7 * i as u64 + j as u64))
                .collect()
        })
        .collect();
    let values: Vec<EE> = columns
        .iter()
        .zip(&points)
        .map(|(c, z)| c.evaluate_in(z).unwrap())
        .collect();
    let layout = StackedLayout::build(&heights, 16).unwrap();
    assert_eq!(layout.num_polys(), polys);
    let borrowed = multilinear::stacking::borrow(&columns);
    let sponge = || {
        let mut t = multilinear::whir_hash::whir_sponge();
        t.append_bytes(b"encode-decline");
        t
    };
    let (encoded, declined, on_host) = (
        gpu::encoded_successors(),
        gpu::encode_declines(),
        gpu::round_form_host_encodes(),
    );
    let stacked =
        StackedCommitment::<F>::commit(layout.clone(), &borrowed, None, &config()).unwrap();
    let proof = stacked_eval::prove::<F, Ext, _, _>(
        &stacked,
        &borrowed,
        None,
        &Claimed::PerColumn(&points),
        &values,
        &config(),
        &mut sponge(),
    )
    .unwrap();
    let moved = Moved {
        encoded: gpu::encoded_successors() - encoded,
        declined: gpu::encode_declines() - declined,
        on_host: gpu::round_form_host_encodes() - on_host,
    };
    println!("ENCODE DECLINE {polys} polynomial(s) · {arm:?}: {moved:?}");
    stacked_eval::verify::<F, Ext, _>(
        &proof,
        &layout,
        &stacked.roots(),
        &Claimed::PerColumn(&points),
        &values,
        stacked.domain(),
        &config(),
        &mut sponge(),
    )
    .unwrap_or_else(|e| panic!("{polys} polynomials · {arm:?}: the verifier refused: {e:?}"));
    (
        rkyv::to_bytes::<rkyv::rancor::Error>(&proof)
            .unwrap()
            .to_vec(),
        moved,
    )
}

#[test]
fn an_encode_the_card_declines_is_counted_and_proves_the_same_bytes() {
    // A chain commits a successor in every round but its last, and under the
    // round form each is encoded: `schedule(16)` is [6, 4, 4, 2] (First(6),
    // then folds of 4), four rounds, three successors.
    assert_eq!(config().schedule(16), [6, 4, 4, 2]);
    let successors = config().rounds(16) as u64 - 1;
    for polys in [1usize, 3] {
        let (bytes, moved) = prove(polys, Arm::Encoded);
        assert_eq!(
            moved,
            Moved {
                encoded: successors,
                declined: 0,
                on_host: 0
            },
            "{polys}: the one chain's successors encoded on the card"
        );
        // The card is asked for the round-0 successor and declines; the host
        // encodes it, so every later codeword is the host's and the card is
        // not asked again: one decline, and every successor encoded on the
        // host.
        let (on_host, moved) = prove(polys, Arm::Declined);
        assert_eq!(
            moved,
            Moved {
                encoded: 0,
                declined: 1,
                on_host: successors
            },
            "{polys}: the declined encode counted, once, nothing encoded on the card, every \
             successor encoded on the host"
        );
        assert!(
            on_host == bytes,
            "{polys}: the host's encode proves the card's bytes"
        );
        let (chosen, moved) = prove(polys, Arm::KnobOff);
        assert_eq!(
            moved,
            Moved {
                encoded: successors,
                declined: 0,
                on_host: 0
            },
            "{polys}: the knob does not reach a round-form successor, and is no decline"
        );
        assert!(
            chosen == bytes,
            "{polys}: the knob off proves the same bytes"
        );
        println!(
            "ENCODE DECLINE {polys} polynomial(s): counted once, the host's encode the card's {} bytes",
            bytes.len()
        );
    }
    gpu::force_encode_decline(false);
    gpu::force_encode_successor(None);
}
