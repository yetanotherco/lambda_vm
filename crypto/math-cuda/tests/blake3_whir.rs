//! The WHIR base proof's 7-round BLAKE3 on the card: the module
//! loads at 7 rounds whatever the STARK cubin's count, its nonce search
//! returns the host predicate's smallest valid nonce, its coset-ordered base
//! tree is the host's.
//!
//! Needs a GPU, like every test in this crate.

use crypto::grinding::{inner_hash_lanes, is_valid_nonce};
use crypto::hash::blake3::Blake3Std;
use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField as F;
use multilinear::mle::Mle;
use multilinear::whir::{self, Domain};
use multilinear::whir_commit::{CodewordCommitment, LeafOrder};
use multilinear::whir_hash::Blake3Whir;

type FE = FieldElement<F>;

/// The module's kernels are standard BLAKE3, and the STARK cubin keeps its own
/// count (6 under the default `blake3-6round`).
#[test]
fn the_whir_module_is_seven_rounds() {
    assert_eq!(
        math_cuda::blake3_whir::device_rounds().expect("needs a GPU"),
        7
    );
    let stark = math_cuda::blake3::device_rounds().expect("needs a GPU");
    println!("STARK BLAKE3 cubin rounds: {stark}");
}

/// At a factor whose smallest nonce is cheap to scan for, the card returns
/// it: valid under `is_valid_nonce::<Blake3Std>`, and no smaller one is.
#[test]
fn the_blake3_grind_returns_the_smallest_valid_nonce() {
    for (seed, factor) in [([14u8; 32], 14u8), ([3u8; 32], 12)] {
        let nonce = math_cuda::grinding::generate_nonce_blake3_gpu(
            &inner_hash_lanes::<Blake3Std>(&seed, factor),
            factor,
        )
        .expect("GPU grind (needs a GPU)");
        assert!(is_valid_nonce::<Blake3Std>(&seed, nonce, factor));
        assert!(
            (0..nonce).all(|n| !is_valid_nonce::<Blake3Std>(&seed, n, factor)),
            "nonce {nonce} is not the smallest (factor {factor})"
        );
    }
}

/// ★ The joint-leaf kernel's prefix midstate is the host's
/// (`blake3_joint::joint_leaf_midstate`) at every run width and the fold
/// widths a round 0 takes: the card restates the prefix's layout, so this is
/// what holds the two statements to one.
#[test]
fn the_joint_leaf_midstate_is_the_hosts() {
    use crypto::merkle_tree::backends::blake3_joint::joint_leaf_midstate;
    for blocks in 2u64..=4 {
        for log_block in [2u32, 4, 6] {
            assert_eq!(
                math_cuda::blake3_whir::joint_midstate(blocks, log_block).expect("needs a GPU"),
                joint_leaf_midstate(blocks, 1 << log_block, 8),
                "{blocks} blocks of 2^{log_block}"
            );
        }
    }
}

/// At the production grind (18 bits) the card's nonce is valid.
#[test]
fn the_blake3_grind_is_valid_at_the_production_factor() {
    let seed = [18u8; 32];
    let nonce = math_cuda::grinding::generate_nonce_blake3_gpu(
        &inner_hash_lanes::<Blake3Std>(&seed, 18),
        18,
    )
    .expect("GPU grind (needs a GPU)");
    assert!(is_valid_nonce::<Blake3Std>(&seed, nonce, 18));
}

/// The coset-ordered base tree (`LeafOrder::Coset`, block `j` at
/// `bitrev(j)`) the card builds under 7-round BLAKE3 is the host's.
#[test]
fn the_coset_ordered_blake3_tree_is_the_hosts() {
    for (num_vars, log_folding) in [(13usize, 6usize), (11, 4)] {
        let f = Mle::new(
            (0..1u64 << num_vars)
                .map(|i| FE::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 5))
                .collect(),
        )
        .expect("power of two");
        let raw: Vec<u64> = f.evals().iter().map(|v| *v.value()).collect();
        let (_, root) = math_cuda::whir::commit_codeword_parts_placed(
            &[(&raw, 0)],
            num_vars,
            1,
            log_folding,
            true,
            math_cuda::DeviceHash::Blake3,
            math_cuda::whir::LeafPlacement::Reversed,
        )
        .expect("device commit (needs a GPU)");
        let domain = Domain::<F>::new(num_vars + 1).expect("domain");
        let codeword = whir::encode::<F, F>(&whir::lift_coefficients(&f), &domain).expect("encode");
        let host = CodewordCommitment::<F, Blake3Whir>::from_codeword_on_host_in(
            codeword,
            log_folding,
            LeafOrder::Coset,
        )
        .expect("host commit");
        assert_eq!(root, host.root(), "2^{num_vars} at fold {log_folding}");
    }
}
