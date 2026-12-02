//! GPU backend for the lambda-vm STARK prover.
//!
//! Primary entry points: [`lde::coset_lde_base`] for the LDE pipeline and
//! [`logup::logup_aux_resident`] for the device-resident LogUp aux build.
//! Everything else (`ntt`, element-wise arith) is either internal to those
//! pipelines or used by the parity test suite.

/// A launcher's precondition, refused as an error rather than a panic: the
/// caller handed a shape the kernel does not take, which is
/// `CUDA_ERROR_INVALID_VALUE` (the callers map a device error to a refusal or
/// a host fallback). The message is the check's documentation; it is not
/// evaluated.
macro_rules! ensure {
    ($cond:expr $(, $($msg:tt)+)?) => {
        if !$cond {
            return Err($crate::invalid_value());
        }
    };
}

/// [`ensure!`] for an equality.
macro_rules! ensure_eq {
    ($left:expr, $right:expr $(, $($msg:tt)+)?) => {
        if $left != $right {
            return Err($crate::invalid_value());
        }
    };
}

// Compile the override and its state only into test builds.
macro_rules! test_setting {
    ($override:expr, $default:expr) => {
        test_setting!(@cfg any(test, feature = "test-faults"), $override, $default)
    };
    (unit $override:expr, $default:expr) => {
        test_setting!(@cfg test, $override, $default)
    };
    (@cfg $enabled:meta, $override:expr, $default:expr) => {{
        #[cfg($enabled)]
        { $override }
        #[cfg(not($enabled))]
        { $default }
    }};
}

pub mod argue_fused;
pub mod argue_probe;
pub mod barycentric;
pub mod blake3;
pub mod blake3_whir;
pub mod card_rows;
pub mod columns;
pub mod constraint_interp;
pub mod deep;
pub mod deep_inv;
pub mod device;
#[cfg(feature = "test-faults")]
pub mod faults;
pub mod fill;
pub mod fri;
pub mod gkr;
pub mod grinding;
pub mod inverse;
pub mod lde;
pub mod lde_cm;
pub mod logup;
pub mod merkle;
pub mod narrow;
pub mod ntt;
pub mod nvtx;
pub mod p1_stark;
pub mod p1w16;
pub mod pinned;
pub mod readback;
pub mod registered;
pub mod round_slot;
pub mod rpx;
pub mod rpx_paths;
pub mod stream_class;
pub mod sumcheck;
pub mod whir;
pub mod whir_coset;
pub mod whir_hash_bench;
pub mod whir_open;

// Re-exported for downstream crates so they can refer to CUDA primitive
// types without depending on cudarc directly.
pub use cudarc::driver::{CudaSlice, CudaStream};

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::device::{Backend, backend};

pub type Result<T> = std::result::Result<T, cudarc::driver::DriverError>;

/// The error a refused launcher precondition returns ([`ensure!`]).
pub(crate) fn invalid_value() -> cudarc::driver::DriverError {
    cudarc::driver::DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_INVALID_VALUE)
}

/// Which hash family a device tree build launches.
///
/// The fused LDE+commit pipelines ([`lde`]), the composition-poly tree
/// builders ([`merkle`] / [`blake3`]) and the FRI layer commits ([`fri`])
/// each exist kernel-for-kernel in both BYTE families; this enum is the
/// dispatch key callers pass down. It deliberately carries no round counts or
/// parameters: within one build each family is a single concrete hash
/// (keccak-256, or `Blake3Chain` at the compiled round count), exactly as on
/// the host.
///
/// ★ Of the three ALGEBRAIC keys, [`DeviceHash::Rpx256`] is ported
/// ([`rpx`]); RPO256 and Poseidon name hashes whose device kernels are not.
/// Every dispatch site in this crate carries an arm for the unported keys that
/// aborts with `unimplemented!` naming the hash — never an arm that launches a
/// byte-hash kernel in its place. The keys exist ahead of their kernels so the
/// host side (`stark::config::DeviceTreeBackend`) can name every commitment
/// hash under `cuda`: a tree labelled RPO is then built by RPO kernels or not
/// built at all. Porting a family means replacing those arms with launches,
/// and the set of arms is the checklist.
///
/// ★ **Why the key travels with the request at all.** On the host a Merkle
/// backend both NAMES a hash and computes it, so a tree cannot wear a name its
/// own code did not produce. On the device the backend only names it — the
/// kernels hash — so without a key travelling alongside, a tree labelled RPX
/// could be built by keccak's kernels and nothing would notice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceHash {
    /// Keccak-256 leaves and parents.
    Keccak256,
    /// `Blake3Chain` leaves and parents at the compiled round count.
    Blake3,
    /// RPX256 (XHash12) leaves and parents — [`rpx`]'s kernels, the
    /// algebraic family's first device port.
    Rpx256,
    /// ZisK's Poseidon1 instance (width 16, rate 12, arity-4 trees) — the
    /// `p1/*` exploration branch. Kernels in [`p1w16`]; a dispatch site not yet
    /// wired aborts loudly on this key.
    Poseidon1,
}

impl DeviceHash {
    /// The name a tree built under this key may be called by.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Keccak256 => "keccak256",
            Self::Blake3 => "blake3-chain",
            Self::Rpx256 => "rpx256",
            Self::Poseidon1 => "poseidon1-w16",
        }
    }

    /// Children per Merkle node: 4 under ZisK's Poseidon1 (its trees are
    /// 4-ary, [`p1_stark`]), 2 under every other key.
    pub const fn arity(self) -> usize {
        match self {
            Self::Poseidon1 => p1_stark::ARITY,
            Self::Keccak256 | Self::Blake3 | Self::Rpx256 => 2,
        }
    }
}

/// Stored nodes of a device tree over `leaves` leaves under `hash`: the binary
/// heap's `2·leaves − 1`, or the arity-4 layout's count ([`p1_stark::tree_nodes`]).
pub fn tree_nodes(hash: DeviceHash, leaves: usize) -> usize {
    match hash.arity() {
        2 => 2 * leaves - 1,
        _ => p1_stark::tree_nodes(leaves),
    }
}

/// Where the leaves start in that node buffer, in nodes: both layouts store
/// the leaves last.
pub fn leaves_offset(hash: DeviceHash, leaves: usize) -> usize {
    tree_nodes(hash, leaves) - leaves
}

/// Toolchain sanity: plain wrapping u64 vector add. Not a field op.
pub fn vector_add_u64(a: &[u64], b: &[u64]) -> Result<Vec<u64>> {
    launch_binary_u64(a, b, |be| &be.vector_add_u64)
}

/// Goldilocks field add on device, element-wise. Inputs may be non-canonical.
pub fn gl_add_u64(a: &[u64], b: &[u64]) -> Result<Vec<u64>> {
    launch_binary_u64(a, b, |be| &be.gl_add)
}

pub fn gl_sub_u64(a: &[u64], b: &[u64]) -> Result<Vec<u64>> {
    launch_binary_u64(a, b, |be| &be.gl_sub)
}

pub fn gl_mul_u64(a: &[u64], b: &[u64]) -> Result<Vec<u64>> {
    launch_binary_u64(a, b, |be| &be.gl_mul)
}

pub fn gl_neg_u64(a: &[u64]) -> Result<Vec<u64>> {
    let n = a.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let be = backend()?;
    let stream = be.next_stream();

    let a_dev = stream.clone_htod(a)?;
    let mut c_dev = stream.alloc_zeros::<u64>(n)?;

    let cfg = LaunchConfig::for_num_elems(n as u32);
    let n_u64 = n as u64;
    unsafe {
        stream
            .launch_builder(&be.gl_neg)
            .arg(&a_dev)
            .arg(&mut c_dev)
            .arg(&n_u64)
            .launch(cfg)?;
    }

    let out = crate::readback::clone_dtoh(&stream, &c_dev)?;
    stream.synchronize()?;
    Ok(out)
}

/// Element-wise ext3 multiply. `a` and `b` are 3n u64s (interleaved
/// [a0,a1,a2,b0,b1,b2,...]). Test helper for the `ext3.cuh` header.
pub fn ext3_mul_u64(a: &[u64], b: &[u64]) -> Result<Vec<u64>> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 3, 0);
    let n = a.len() / 3;
    if n == 0 {
        return Ok(Vec::new());
    }
    let be = backend()?;
    let stream = be.next_stream();
    let a_dev = stream.clone_htod(a)?;
    let b_dev = stream.clone_htod(b)?;
    let mut c_dev = stream.alloc_zeros::<u64>(3 * n)?;
    let cfg = LaunchConfig::for_num_elems(n as u32);
    let n_u64 = n as u64;
    unsafe {
        stream
            .launch_builder(&be.ext3_mul)
            .arg(&a_dev)
            .arg(&b_dev)
            .arg(&mut c_dev)
            .arg(&n_u64)
            .launch(cfg)?;
    }
    let out = crate::readback::clone_dtoh(&stream, &c_dev)?;
    stream.synchronize()?;
    Ok(out)
}

/// Element-wise ext3 subtract. Test helper for `ext3::sub` in `ext3.cuh`.
pub fn ext3_sub_u64(a: &[u64], b: &[u64]) -> Result<Vec<u64>> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 3, 0);
    let n = a.len() / 3;
    if n == 0 {
        return Ok(Vec::new());
    }
    let be = backend()?;
    let stream = be.next_stream();
    let a_dev = stream.clone_htod(a)?;
    let b_dev = stream.clone_htod(b)?;
    let mut c_dev = stream.alloc_zeros::<u64>(3 * n)?;
    let cfg = LaunchConfig::for_num_elems(n as u32);
    let n_u64 = n as u64;
    unsafe {
        stream
            .launch_builder(&be.ext3_sub)
            .arg(&a_dev)
            .arg(&b_dev)
            .arg(&mut c_dev)
            .arg(&n_u64)
            .launch(cfg)?;
    }
    let out = crate::readback::clone_dtoh(&stream, &c_dev)?;
    stream.synchronize()?;
    Ok(out)
}

/// Element-wise ext3 add.
pub fn ext3_add_u64(a: &[u64], b: &[u64]) -> Result<Vec<u64>> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 3, 0);
    let n = a.len() / 3;
    if n == 0 {
        return Ok(Vec::new());
    }
    let be = backend()?;
    let stream = be.next_stream();
    let a_dev = stream.clone_htod(a)?;
    let b_dev = stream.clone_htod(b)?;
    let mut c_dev = stream.alloc_zeros::<u64>(3 * n)?;
    let cfg = LaunchConfig::for_num_elems(n as u32);
    let n_u64 = n as u64;
    unsafe {
        stream
            .launch_builder(&be.ext3_add)
            .arg(&a_dev)
            .arg(&b_dev)
            .arg(&mut c_dev)
            .arg(&n_u64)
            .launch(cfg)?;
    }
    let out = crate::readback::clone_dtoh(&stream, &c_dev)?;
    stream.synchronize()?;
    Ok(out)
}

fn launch_binary_u64<F>(a: &[u64], b: &[u64], pick: F) -> Result<Vec<u64>>
where
    F: for<'a> Fn(&'a Backend) -> &'a cudarc::driver::CudaFunction,
{
    assert_eq!(a.len(), b.len(), "length mismatch");
    let n = a.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let be = backend()?;
    let stream = be.next_stream();

    let a_dev = stream.clone_htod(a)?;
    let b_dev = stream.clone_htod(b)?;
    let mut c_dev = stream.alloc_zeros::<u64>(n)?;

    let cfg = LaunchConfig::for_num_elems(n as u32);
    let n_u64 = n as u64;
    unsafe {
        stream
            .launch_builder(pick(be))
            .arg(&a_dev)
            .arg(&b_dev)
            .arg(&mut c_dev)
            .arg(&n_u64)
            .launch(cfg)?;
    }

    let out = crate::readback::clone_dtoh(&stream, &c_dev)?;
    stream.synchronize()?;
    Ok(out)
}
