//! PoC throughput: parents/s and base-leaf GB/s on the card for the WHIR
//! BLAKE3 kernels against BLAKE2b-256 / -320. Ignored; run with --nocapture.

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

fn cfg(n: u64) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n as u32).div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn time_level(s: &Arc<CudaStream>, k: &CudaFunction, node: usize, leaves: u64) -> f64 {
    let mut nodes = s.alloc_zeros::<u8>((2 * leaves as usize) * node).unwrap();
    let parent_begin = leaves / 2 - 1;
    let n_pairs = leaves / 2;
    let run = |nodes: &mut cudarc::driver::CudaSlice<u8>| unsafe {
        s.launch_builder(k)
            .arg(nodes)
            .arg(&parent_begin)
            .arg(&n_pairs)
            .launch(cfg(n_pairs))
            .unwrap();
    };
    run(&mut nodes);
    s.synchronize().unwrap();
    let reps = 20;
    let t = Instant::now();
    for _ in 0..reps {
        run(&mut nodes);
    }
    s.synchronize().unwrap();
    (n_pairs as f64 * reps as f64) / t.elapsed().as_secs_f64()
}

fn time_leaves(s: &Arc<CudaStream>, k: &CudaFunction, node: usize, leaves: u64, block: u64) -> f64 {
    let cw = s.alloc_zeros::<u64>((leaves * block) as usize).unwrap();
    let mut out = s.alloc_zeros::<u8>(leaves as usize * node).unwrap();
    let run = |out: &mut cudarc::driver::CudaSlice<u8>| unsafe {
        s.launch_builder(k)
            .arg(&cw)
            .arg(&leaves)
            .arg(&block)
            .arg(out)
            .launch(cfg(leaves))
            .unwrap();
    };
    run(&mut out);
    s.synchronize().unwrap();
    let reps = 10;
    let t = Instant::now();
    for _ in 0..reps {
        run(&mut out);
    }
    s.synchronize().unwrap();
    (leaves * block * 8) as f64 * reps as f64 / t.elapsed().as_secs_f64() / 1e9
}

#[test]
#[ignore = "PoC throughput; needs a GPU"]
fn b2_vs_b3_throughput() {
    let s = math_cuda::device::backend().unwrap().next_stream();
    let b3 = math_cuda::blake3_whir::kernels().unwrap();
    let b2_32 = math_cuda::blake2b_whir::kernels_for(32).unwrap();
    let b2_40 = math_cuda::blake2b_whir::kernels_for(40).unwrap();
    let leaves = 1u64 << 24;
    for (name, lvl, leaf, node) in [
        ("blake3", &b3.merkle_level, &b3.leaves_base_coset, 32usize),
        (
            "blake2b-256",
            &b2_32.merkle_level,
            &b2_32.leaves_base_coset,
            32,
        ),
        (
            "blake2b-320",
            &b2_40.merkle_level,
            &b2_40.leaves_base_coset,
            40,
        ),
    ] {
        let pps = time_level(&s, lvl, node, leaves);
        // Fold block 64 (2^6) values a leaf, as the round-0 trees.
        let gbs = time_leaves(&s, leaf, node, 1 << 22, 64);
        println!(
            "B2BENCH {name}: parents/s = {:.3e}, base leaf GB/s = {gbs:.1}",
            pps
        );
    }
}
