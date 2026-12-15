//! PoC: the WHIR BLAKE2b kernels against the host `blake2` crate, at both
//! digest lengths (32 and 40), whatever the build's node width. Needs a GPU.

use blake2::Blake2bVar;
use blake2::digest::{Update, VariableOutput};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use math_cuda::blake2b_whir::{self, kernels_for};

const P: u64 = 0xFFFF_FFFF_0000_0001;

fn host(outlen: usize, data: &[u8]) -> Vec<u8> {
    let mut h = Blake2bVar::new(outlen).unwrap();
    h.update(data);
    let mut out = vec![0u8; outlen];
    h.finalize_variable(&mut out).unwrap();
    out
}

fn canon(x: u64) -> u64 {
    if x >= P { x - P } else { x }
}

fn felt_bytes(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| canon(*v).to_be_bytes()).collect()
}

fn rng_vals(n: usize, seed: u64) -> Vec<u64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Some non-canonical values (>= p) to check the canonicalisation.
            if i % 17 == 3 { P + (s % 1000) } else { s }
        })
        .collect()
}

fn stream() -> std::sync::Arc<cudarc::driver::CudaStream> {
    math_cuda::device::backend()
        .expect("needs a GPU")
        .next_stream()
}

/// Known answers: RFC 7693's "abc" (BLAKE2b-512 is not built here, so the
/// host crate is the reference), the empty message, 127 / 128 / 129 bytes
/// (the held-full-block rule), an 80-byte parent, and a 300-byte message.
#[test]
fn b2_bytes_match_the_host_at_both_lengths() {
    for outlen in [32usize, 40] {
        let mut cases: Vec<Vec<u8>> = vec![b"abc".to_vec(), vec![]];
        for n in [127usize, 128, 129, 64, 80, 300] {
            cases.push((0..n).map(|i| (i * 7 + 3) as u8).collect());
        }
        for data in cases {
            let dev = blake2b_whir::hash_bytes(outlen, &data).expect("needs a GPU");
            assert_eq!(
                dev,
                host(outlen, &data),
                "outlen {outlen}, {} bytes",
                data.len()
            );
        }
    }
    // Pin the 256 "abc" digest itself (from the reference crate, cross-checked
    // with Python's hashlib.blake2b(b"abc", digest_size=32)).
    let abc = blake2b_whir::hash_bytes(32, b"abc").unwrap();
    println!("b2-256(abc) = {}", hex(&abc));
    println!(
        "b2-320(abc) = {}",
        hex(&blake2b_whir::hash_bytes(40, b"abc").unwrap())
    );
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn launch1(n: u64) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Base and extension coset leaves and the bit-reversed variant: leaf `j`
/// hashes `codeword[j + t * num_leaves]`, canonical big-endian bytes, every
/// coordinate of an extension value (3, or 4 under `ext4`).
#[test]
fn b2_leaves_match_the_host() {
    let s = stream();
    for outlen in [32usize, 40] {
        let k = kernels_for(outlen).unwrap();
        for (num_leaves, block) in [(64u64, 16u64), (32, 20), (8, 1), (16, 64)] {
            let cw = rng_vals((num_leaves * block) as usize, num_leaves + block);
            let d_cw = s.clone_htod(&cw).unwrap();
            let mut out = s.alloc_zeros::<u8>(num_leaves as usize * outlen).unwrap();
            let mut out_rev = s.alloc_zeros::<u8>(num_leaves as usize * outlen).unwrap();
            let bits = num_leaves.trailing_zeros();
            unsafe {
                s.launch_builder(&k.leaves_base_coset)
                    .arg(&d_cw)
                    .arg(&num_leaves)
                    .arg(&block)
                    .arg(&mut out)
                    .launch(launch1(num_leaves))
                    .unwrap();
                s.launch_builder(&k.leaves_base_coset_rev)
                    .arg(&d_cw)
                    .arg(&num_leaves)
                    .arg(&block)
                    .arg(&bits)
                    .arg(&mut out_rev)
                    .launch(launch1(num_leaves))
                    .unwrap();
            }
            let got = s.clone_dtoh(&out).unwrap();
            let got_rev = s.clone_dtoh(&out_rev).unwrap();
            for j in 0..num_leaves as usize {
                let vals: Vec<u64> = (0..block as usize)
                    .map(|t| cw[j + t * num_leaves as usize])
                    .collect();
                let want = host(outlen, &felt_bytes(&vals));
                assert_eq!(
                    &got[j * outlen..(j + 1) * outlen],
                    &want[..],
                    "base leaf {j}"
                );
                let at = if bits == 0 {
                    j
                } else {
                    (j.reverse_bits() >> (64 - bits)) as usize
                };
                assert_eq!(
                    &got_rev[at * outlen..(at + 1) * outlen],
                    &want[..],
                    "rev leaf {j}"
                );
            }
            // Extension leaves: `EXT_DEGREE` coordinates a value (4 under
            // `ext4`), as the host's `whir_hash` leaf streams them.
            let d = math_cuda::EXT_DEGREE;
            let cw3 = rng_vals((num_leaves * block) as usize * d, 7 + block);
            let d_cw3 = s.clone_htod(&cw3).unwrap();
            let mut out3 = s.alloc_zeros::<u8>(num_leaves as usize * outlen).unwrap();
            unsafe {
                s.launch_builder(&k.leaves_ext3_coset)
                    .arg(&d_cw3)
                    .arg(&num_leaves)
                    .arg(&block)
                    .arg(&mut out3)
                    .launch(launch1(num_leaves))
                    .unwrap();
            }
            let got3 = s.clone_dtoh(&out3).unwrap();
            for j in 0..num_leaves as usize {
                let mut vals = vec![];
                for t in 0..block as usize {
                    let at = (j + t * num_leaves as usize) * d;
                    vals.extend_from_slice(&cw3[at..at + d]);
                }
                let want = host(outlen, &felt_bytes(&vals));
                assert_eq!(
                    &got3[j * outlen..(j + 1) * outlen],
                    &want[..],
                    "extension leaf {j} (degree {d})"
                );
            }
        }
    }
}

/// The joint leaf (one launch and stepped) is the prefix then the values
/// under the digest: the host's `whir_hash::joint_leaf` under the feature.
#[test]
fn b2_joint_leaves_match_the_host() {
    use crypto::merkle_tree::backends::blake3_joint::joint_leaf_prefix;
    let s = stream();
    for outlen in [32usize, 40] {
        let k = kernels_for(outlen).unwrap();
        for blocks in 2u64..=4 {
            for log_block in [3u32, 4, 6] {
                let num_leaves = 32u64;
                let per = 1u64 << log_block;
                let cws: Vec<Vec<u64>> = (0..blocks)
                    .map(|p| rng_vals((num_leaves * per) as usize, 100 + p + log_block as u64))
                    .collect();
                let d: Vec<_> = cws.iter().map(|c| s.clone_htod(c).unwrap()).collect();
                let cw = |p: usize| &d[p.min(blocks as usize - 1)];
                let bits = num_leaves.trailing_zeros();
                let mut out = s.alloc_zeros::<u8>(num_leaves as usize * outlen).unwrap();
                let mut out_step = s.alloc_zeros::<u8>(num_leaves as usize * outlen).unwrap();
                let mut state = s
                    .alloc_zeros::<u64>(num_leaves as usize * blake2b_whir::STATE_WORDS)
                    .unwrap();
                unsafe {
                    s.launch_builder(&k.leaves_base_coset_joint)
                        .arg(cw(0))
                        .arg(cw(1))
                        .arg(cw(2))
                        .arg(cw(3))
                        .arg(&blocks)
                        .arg(&num_leaves)
                        .arg(&log_block)
                        .arg(&bits)
                        .arg(&mut out)
                        .launch(launch1(num_leaves))
                        .unwrap();
                    for step in 0..blocks {
                        s.launch_builder(&k.leaves_base_coset_joint_step)
                            .arg(&d[step as usize])
                            .arg(&blocks)
                            .arg(&step)
                            .arg(&num_leaves)
                            .arg(&log_block)
                            .arg(&bits)
                            .arg(&mut out_step)
                            .arg(&mut state)
                            .launch(launch1(num_leaves))
                            .unwrap();
                    }
                }
                let got = s.clone_dtoh(&out).unwrap();
                let got_step = s.clone_dtoh(&out_step).unwrap();
                assert_eq!(
                    got, got_step,
                    "stepped == one launch ({blocks} x 2^{log_block})"
                );
                for j in 0..num_leaves as usize {
                    let mut bytes = joint_leaf_prefix(blocks, per, 8).to_vec();
                    for c in &cws {
                        let vals: Vec<u64> = (0..per as usize)
                            .map(|t| c[j + t * num_leaves as usize])
                            .collect();
                        bytes.extend(felt_bytes(&vals));
                    }
                    let want = host(outlen, &bytes);
                    let at = (j.reverse_bits() >> (64 - bits)) as usize;
                    assert_eq!(
                        &got[at * outlen..(at + 1) * outlen],
                        &want[..],
                        "joint leaf {j}"
                    );
                }
            }
        }
    }
}

/// A small tree's every node (so the root) and its paths are the host's
/// heap: parent = digest(left || right).
#[test]
fn b2_tree_root_and_paths_match_the_host() {
    let s = stream();
    for outlen in [32usize, 40] {
        let k = kernels_for(outlen).unwrap();
        for leaves in [2usize, 8, 1024, 4096] {
            let total = 2 * leaves - 1;
            let mut heap: Vec<Vec<u8>> = vec![vec![]; total];
            for j in 0..leaves {
                heap[leaves - 1 + j] = host(outlen, &(j as u64).to_be_bytes());
            }
            for i in (0..leaves - 1).rev() {
                let mut m = heap[2 * i + 1].clone();
                m.extend_from_slice(&heap[2 * i + 2]);
                heap[i] = host(outlen, &m);
            }
            let flat: Vec<u8> = (0..total)
                .flat_map(|i| {
                    if i >= leaves - 1 {
                        heap[i].clone()
                    } else {
                        vec![0u8; outlen]
                    }
                })
                .collect();
            let mut d = s.clone_htod(&flat).unwrap();
            blake2b_whir::build_inner_levels(outlen, &s, &mut d, leaves).unwrap();
            let got = s.clone_dtoh(&d).unwrap();
            let want: Vec<u8> = heap.concat();
            assert_eq!(
                &got[..outlen],
                &want[..outlen],
                "root, {leaves} leaves, {outlen}"
            );
            assert_eq!(got, want, "nodes, {leaves} leaves, {outlen}");
            // Paths.
            let depth = leaves.trailing_zeros();
            let positions: Vec<u32> = vec![0, (leaves - 1) as u32, (leaves / 2) as u32];
            let d_pos = s.clone_htod(&positions).unwrap();
            let mut out = s
                .alloc_zeros::<u8>(positions.len() * depth as usize * outlen)
                .unwrap();
            let nq = positions.len() as u32;
            let leaves_u = leaves as u64;
            unsafe {
                s.launch_builder(&k.gather_paths)
                    .arg(&d)
                    .arg(&d_pos)
                    .arg(&nq)
                    .arg(&leaves_u)
                    .arg(&depth)
                    .arg(&mut out)
                    .launch(launch1(nq as u64))
                    .unwrap();
            }
            let paths = s.clone_dtoh(&out).unwrap();
            for (q, &p) in positions.iter().enumerate() {
                let mut node = p as usize + leaves - 1;
                for level in 0..depth as usize {
                    let sib = if node % 2 == 1 { node + 1 } else { node - 1 };
                    let at = (q * depth as usize + level) * outlen;
                    assert_eq!(
                        &paths[at..at + outlen],
                        &heap[sib][..],
                        "path q{q} l{level}"
                    );
                    node = if node % 2 == 1 {
                        node / 2
                    } else {
                        (node - 1) / 2
                    };
                }
            }
        }
    }
}

/// The nonce search returns the host predicate's smallest valid nonce:
/// first 8 bytes of digest(inner || nonce BE), read big-endian, < limit.
#[test]
fn b2_grind_returns_the_smallest_valid_nonce() {
    let s = stream();
    for outlen in [32usize, 40] {
        let k = kernels_for(outlen).unwrap();
        for (seed, bits) in [(5u8, 12u32), (9, 14)] {
            let inner = [seed; 32];
            let lanes: Vec<u64> = (0..4)
                .map(|i| u64::from_le_bytes(inner[i * 8..i * 8 + 8].try_into().unwrap()))
                .collect();
            let limit = 1u64 << (64 - bits);
            let valid = |n: u64| {
                let mut m = inner.to_vec();
                m.extend_from_slice(&n.to_be_bytes());
                let d = host(outlen, &m);
                u64::from_be_bytes(d[..8].try_into().unwrap()) < limit
            };
            let want = (0u64..).find(|&n| valid(n)).unwrap();
            let d_lanes = s.clone_htod(&lanes).unwrap();
            let mut result = s.clone_htod(&[u64::MAX]).unwrap();
            let base = 0u64;
            let count = 1u64 << 24;
            unsafe {
                s.launch_builder(&k.grind_search)
                    .arg(&d_lanes)
                    .arg(&limit)
                    .arg(&base)
                    .arg(&count)
                    .arg(&mut result)
                    .launch(LaunchConfig {
                        grid_dim: (256, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let got = s.clone_dtoh(&result).unwrap()[0];
            assert_eq!(got, want, "outlen {outlen} seed {seed} bits {bits}");
        }
    }
}
