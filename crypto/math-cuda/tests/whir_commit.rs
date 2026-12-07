//! The device commit of a stacked polynomial against the host pipeline it
//! mirrors: same codeword, same root, and openings that verify against the
//! device tree.
//!
//! Runs on the merge-queue GPU box via `make test-math-cuda` — `commit_codeword`
//! needs a real device, like the other tests here.
//!
//! The reference is `multilinear`'s own pipeline rather than a copy of it: a
//! second implementation of the Möbius transform in this file could drift from
//! the one the prover runs with every test still green.
//!
//! ⚠ **Both hashes, and the device path asserted TAKEN.** The commit falls back
//! to the host silently when the device declines (`gpu::commit_tree_ext3`
//! returns `None` below a size threshold, on a missing card, or under
//! `LAMBDA_VM_NO_GPU_WHIR_COMMIT`). A parity test that let that happen would be
//! comparing the host against itself and passing — the exact shape recon B
//! found in `whir_fold.rs`, where two host paths were checked against each
//! other. So `commit_codeword_to_host` is called directly, which has no host
//! fallback at all: it either runs the kernels or returns an error this test
//! turns into a failure.

use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField as F;
use multilinear::mle::Mle;
use multilinear::whir::{self, Domain};
use multilinear::whir_commit::{CodewordCommitment, verify_opening};

type FE = FieldElement<F>;

/// The kernel family the WHIR trees run (`multilinear::whir_hash`).
fn device_key() -> math_cuda::DeviceHash {
    math_cuda::DeviceHash::Blake3
}

/// A polynomial with no structure a kernel could accidentally satisfy.
fn poly(num_vars: usize, seed: u64) -> Mle<F> {
    let evals: Vec<FE> = (0..(1u64 << num_vars))
        .map(|i| FE::from(i.wrapping_mul(6364136223846793005).wrapping_add(seed) >> 11))
        .collect();
    Mle::new(evals).expect("power of two")
}

fn parity(num_vars: usize, log_blowup: usize, log_folding: usize) {
    let f = poly(num_vars, 1 + num_vars as u64);
    let raw: Vec<u64> = f.evals().iter().map(|v| *v.value()).collect();
    // No host fallback on this entry point: it hashes on the device or errors.
    let (device_codeword, nodes) =
        math_cuda::whir::commit_codeword_to_host(&raw, log_blowup, log_folding, device_key())
            .unwrap_or_else(|e| {
                panic!(
                    "device commit under {} (needs a GPU): {e:?}",
                    multilinear::whir_hash::WHIR_HASH_NAME
                )
            });

    let domain = Domain::<F>::new(num_vars + log_blowup).expect("domain");
    let host_codeword =
        whir::encode::<F, F>(&whir::lift_coefficients(&f), &domain).expect("encode");
    let host = CodewordCommitment::<_>::new(&host_codeword, log_folding).expect("host commit");

    assert_eq!(device_codeword.len(), host_codeword.len());
    for (i, (device, host)) in device_codeword.iter().zip(&host_codeword).enumerate() {
        assert_eq!(
            device,
            host.value(),
            "codeword position {i} differs at 2^{num_vars}, blowup 2^{log_blowup}"
        );
    }

    let nodes: Vec<[u8; 32]> = nodes
        .chunks_exact(32)
        .map(|node| node.try_into().expect("32 bytes"))
        .collect();
    let codeword: Vec<FE> = device_codeword.into_iter().map(FE::from_raw).collect();
    let device = CodewordCommitment::<_>::from_precomputed(codeword, nodes, log_folding)
        .expect("device commitment");
    assert_eq!(
        device.root(),
        host.root(),
        "roots differ under {}",
        multilinear::whir_hash::WHIR_HASH_NAME
    );
    assert_eq!(device.num_leaves(), host.num_leaves());

    // The root alone would pass on a tree whose inner nodes are garbage below
    // it, so an opening is checked against it too.
    for index in [0, 1, device.num_leaves() / 3, device.num_leaves() - 1] {
        let opening = device.open(index).expect("open");
        assert!(
            verify_opening(&device.root(), device.depth(), index, &opening),
            "device opening at {index} does not verify under {}",
            multilinear::whir_hash::WHIR_HASH_NAME
        );
        assert_eq!(
            opening.values,
            host.open(index).expect("open").values,
            "opened block {index} differs"
        );
    }
}

/// The shapes: both sides of the fused-8-level NTT threshold, fold widths 1 to
/// 6 (6 = the `first6` schedule's first round), and the Möbius windows — below the contiguous
/// kernel, exactly one window, one window plus a tiled level, and several full
/// tiles with a partial one on top.
fn every_shape() {
    parity(14, 2, 4);
    parity(16, 2, 4);
    parity(11, 1, 1);
    parity(12, 3, 5);

    parity(5, 2, 3);
    parity(8, 2, 4);
    parity(9, 1, 2);
    parity(13, 2, 5);
    parity(17, 1, 4);

    // ★ k = 6, the widest fold the stack runs (W2 `first6`: tree 0's leaves
    // are 64 base felts, 512 bytes, one leaf-kernel thread each). A production
    // height's shape, a smaller one, and four leaves.
    parity(14, 2, 6);
    parity(12, 2, 6);
    parity(7, 1, 6);
}

/// ★ Blowup 2 (`LAMBDA_VM_ZF_WHIR_BLOWUP=2`): the device commit at the rate's
/// production shapes is the host's, under each block hash — the first fold
/// of `first6` at a production-like height and two others, and a later round's
/// fold of four. Every tree is a level shallower than at blowup 4.
#[test]
fn device_commit_matches_the_host_pipeline_at_blowup_two() {
    for (num_vars, log_folding) in [(16usize, 6usize), (13, 6), (14, 4), (15, 4)] {
        parity(num_vars, 1, log_folding);
    }
}

/// ★ The same under standard 7-round BLAKE3 (`whir_hash`): the device's
/// coset leaves and binary tree (compiled at 7 rounds whatever the STARK
/// cubin's count) are the host's `Blake3Std` tree at every shape.
#[test]
fn device_commit_matches_the_host_pipeline_under_blake3_std() {
    every_shape();
}

/// ★ An extension codeword's tree (a later round's fold blocks, 2^k ext3
/// values a leaf, each value its three canonical big-endian limbs) under
/// 7-round BLAKE3 is the host's, at the production fold of four and at six.
#[test]
fn device_ext3_commit_matches_the_host_under_blake3_std() {
    use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext3;
    for (log_len, log_folding) in [(12usize, 4usize), (14, 4), (13, 6)] {
        let values: Vec<FieldElement<Ext3>> = (0..1u64 << log_len)
            .map(|i| {
                let c = |k: u64| FE::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ k) >> 3);
                FieldElement::<Ext3>::new([c(1), c(2), c(3)])
            })
            .collect();
        let raw: Vec<u64> = values
            .iter()
            .flat_map(|v| v.value().iter().map(|c| *c.value()))
            .collect();
        let nodes = math_cuda::whir::commit_codeword_ext3(&raw, log_folding, device_key())
            .expect("device ext3 commit (needs a GPU)");
        let host = CodewordCommitment::<_>::new(&values, log_folding).expect("host");
        assert_eq!(
            &nodes[..32],
            &host.root()[..],
            "root at 2^{log_len}, fold {log_folding}"
        );
    }
}
