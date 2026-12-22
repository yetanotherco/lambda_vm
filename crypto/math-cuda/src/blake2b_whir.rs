//! PoC: the WHIR base proof's BLAKE2b kernels (`kernels/blake2b_whir.cu`),
//! compiled once per digest length (32: BLAKE2b-256, 40: BLAKE2b-320). Under
//! the `blake2b-*` features the `DeviceHash::Blake3` WHIR arm dispatches here
//! ([`crate::blake3_whir`]), with [`crate::NODE_BYTES`]-byte nodes.
//!
//! Both lengths load in every build, so the KATs (`tests/blake2b_whir.rs`)
//! check both against the host's `blake2` whatever the build's node is.

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::Result;
use crate::device::backend;

const CUBIN_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/blake2b_whir_32.cubin"));
const CUBIN_40: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/blake2b_whir_40.cubin"));

/// Threads per block.
pub const BLOCK_DIM: u32 = 256;

/// u64 words of a stepped joint leaf's chain (`b2w_leaves_base_coset_joint_step`).
pub const STATE_WORDS: usize = 25;

/// The kernels at one digest length.
pub struct Kernels {
    _module: Arc<CudaModule>,
    pub outlen: usize,
    pub leaves_base_coset: CudaFunction,
    pub leaves_base_coset_rev: CudaFunction,
    pub leaves_ext3_coset: CudaFunction,
    pub leaves_base_coset_joint: CudaFunction,
    pub leaves_base_coset_joint_step: CudaFunction,
    pub merkle_level: CudaFunction,
    pub merkle_tail: CudaFunction,
    pub gather_paths: CudaFunction,
    pub grind_search: CudaFunction,
    pub hash_bytes_probe: CudaFunction,
}

/// The kernels for a `outlen`-byte digest (32 or 40), loaded once.
pub fn kernels_for(outlen: usize) -> Result<&'static Kernels> {
    static K32: crate::device::PerBackend<Kernels> = crate::device::PerBackend::new();
    static K40: crate::device::PerBackend<Kernels> = crate::device::PerBackend::new();
    let (cell, cubin) = match outlen {
        32 => (K32.current()?, CUBIN_32),
        40 => (K40.current()?, CUBIN_40),
        _ => return Err(crate::invalid_value()),
    };
    if let Some(k) = cell.get() {
        return Ok(k);
    }
    let be = backend()?;
    let module = be.ctx.load_module(Ptx::from_binary(cubin.to_vec()))?;
    let got = {
        let probe = module.load_function("b2w_outlen_probe")?;
        let stream = be.next_stream();
        let mut out = stream.alloc_zeros::<u32>(1)?;
        unsafe {
            stream
                .launch_builder(&probe)
                .arg(&mut out)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let host = crate::readback::clone_dtoh(&stream, &out)?;
        stream.synchronize()?;
        host[0] as usize
    };
    if got != outlen {
        return Err(crate::invalid_value());
    }
    let k = Kernels {
        outlen,
        leaves_base_coset: module.load_function("b2w_leaves_base_coset")?,
        leaves_base_coset_rev: module.load_function("b2w_leaves_base_coset_rev")?,
        leaves_ext3_coset: module.load_function("b2w_leaves_ext3_coset")?,
        leaves_base_coset_joint: module.load_function("b2w_leaves_base_coset_joint")?,
        leaves_base_coset_joint_step: module.load_function("b2w_leaves_base_coset_joint_step")?,
        merkle_level: module.load_function("b2w_merkle_level")?,
        merkle_tail: module.load_function("b2w_merkle_tail")?,
        gather_paths: module.load_function("b2w_gather_paths")?,
        grind_search: module.load_function("b2w_grind_search")?,
        hash_bytes_probe: module.load_function("b2w_hash_bytes_probe")?,
        _module: module,
    };
    Ok(cell.get_or_init(|| k))
}

/// The build's kernels: [`crate::NODE_BYTES`].
pub fn kernels() -> Result<&'static Kernels> {
    kernels_for(crate::NODE_BYTES)
}

pub(crate) fn launch_cfg(threads: u64) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((threads as u32).div_ceil(BLOCK_DIM).max(1), 1, 1),
        block_dim: (BLOCK_DIM, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// BLAKE2b (`outlen` bytes) of `data` on the card: the KAT probe.
pub fn hash_bytes(outlen: usize, data: &[u8]) -> Result<Vec<u8>> {
    let k = kernels_for(outlen)?;
    let stream = backend()?.next_stream();
    let src = stream.clone_htod(&if data.is_empty() {
        vec![0u8]
    } else {
        data.to_vec()
    })?;
    let mut out = stream.alloc_zeros::<u8>(outlen)?;
    let len = data.len() as u64;
    unsafe {
        stream
            .launch_builder(&k.hash_bytes_probe)
            .arg(&src)
            .arg(&len)
            .arg(&mut out)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let host = crate::readback::clone_dtoh(&stream, &out)?;
    stream.synchronize()?;
    Ok(host)
}

/// The inner levels of a tree of `outlen`-byte nodes whose `leaves_len`
/// leaves sit in the tail of `nodes` (root at node 0):
/// [`crate::merkle::walk_inner_levels`] on this module's handles.
pub fn build_inner_levels(
    outlen: usize,
    stream: &cudarc::driver::CudaStream,
    nodes: &mut cudarc::driver::CudaSlice<u8>,
    leaves_len: usize,
) -> Result<()> {
    let k = kernels_for(outlen)?;
    crate::merkle::walk_inner_levels(
        stream,
        nodes,
        leaves_len,
        &k.merkle_level,
        &k.merkle_tail,
        BLOCK_DIM,
    )
}

/// The authentication paths of `positions` in a resident tree of
/// [`crate::NODE_BYTES`]-byte nodes: `depth` siblings a query, leaf first.
pub fn gather_paths(
    nodes: &cudarc::driver::CudaSlice<u8>,
    num_leaves: usize,
    positions: &[u32],
    stream: &Arc<cudarc::driver::CudaStream>,
) -> Result<Vec<u8>> {
    let k = kernels()?;
    let depth = num_leaves.trailing_zeros();
    if positions.is_empty() || depth == 0 {
        return Ok(Vec::new());
    }
    let d_pos = stream.clone_htod(positions)?;
    let mut out = stream.alloc_zeros::<u8>(positions.len() * depth as usize * crate::NODE_BYTES)?;
    let nq = positions.len() as u32;
    let leaves = num_leaves as u64;
    unsafe {
        stream
            .launch_builder(&k.gather_paths)
            .arg(nodes)
            .arg(&d_pos)
            .arg(&nq)
            .arg(&leaves)
            .arg(&depth)
            .arg(&mut out)
            .launch(launch_cfg(nq as u64))?;
    }
    let host = crate::readback::clone_dtoh(stream, &out)?;
    stream.synchronize()?;
    Ok(host)
}

/// The grind kernel and its block size ([`crate::grinding`]).
pub(crate) fn grind_kernel() -> Result<(&'static CudaFunction, u32)> {
    Ok((&kernels()?.grind_search, BLOCK_DIM))
}
