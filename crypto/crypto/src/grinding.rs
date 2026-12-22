//! Proof of work over a transcript state: the prover finds a nonce whose hash
//! has `grinding_factor` leading zeros, and absorbs it before the next
//! challenge is drawn.
//!
//! Retrying that challenge then costs `2^grinding_factor` hashes, which is what
//! lets a query count buy more soundness than its own bits.
//!
//! Lives here rather than in a proof-system crate because both the STARK
//! prover and the multilinear one grind against the same primitive, and so does
//! the device dispatch below: `multilinear` cannot reach `stark`, which depends
//! on it.
//!
//! # The hash is a parameter, with NO default
//!
//! The construction is two hashes of one block each — 41 bytes inner, 40 bytes
//! outer — so it costs two compressions whichever hash `D` is, and the seed and
//! the digest are `[u8; 32]` on both sides. Swapping the hash is therefore a
//! type substitution that changes the shape of nothing.
//!
//! `D` is deliberately a parameter rather than a defaulted one: the
//! proof-of-work hash has to be the proof's hash, and a defaulted `D` would
//! silently keep grinding on keccak for a configuration that had moved
//! everything else — self-consistent between prover and verifier, and therefore
//! silent. Every call site states its hash.

use digest::{Digest, OutputSizeUser, typenum::U32};
#[cfg(feature = "parallel")]
use rayon::prelude::{IntoParallelIterator, ParallelIterator};

const PREFIX: [u8; 8] = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xed];

/// Checks if the bit-string `Hash(Hash(prefix || seed || grinding_factor) || nonce)`
/// has at least `grinding_factor` zeros to the left.
/// `prefix` is the bit-string `0x0123456789abcded`
///
/// # Parameters
///
/// * `seed`: the input seed,
/// * `nonce`: the value to be tested,
/// * `grinding_factor`: the number of leading zeros needed; must be in `1..=64`.
///
/// # Returns
///
/// `true` if the number of leading zeros is at least `grinding_factor`, and `false` otherwise,
/// and `false` for a `grinding_factor` outside `1..=64` in every build: the limit's shift
/// would otherwise wrap (the bits enforced would be `grinding_factor mod 64`).
pub fn is_valid_nonce<D>(seed: &[u8; 32], nonce: u64, grinding_factor: u8) -> bool
where
    D: Digest + OutputSizeUser<OutputSize = U32> + 'static,
{
    if !grinding_factor_in_range(grinding_factor) {
        return false;
    }
    let inner_hash = get_inner_hash::<D>(seed, grinding_factor);
    let limit = grinding_limit(grinding_factor);
    is_valid_nonce_for_inner_hash::<D>(&inner_hash, nonce, limit)
}

/// ⚠ **A ground proof is NOT byte-reproducible, and the reason is worse than
/// it looks.**
///
/// [`generate_nonce`] returns *a* valid nonce, not *the* valid nonce: under
/// `parallel` it is rayon's `find_any`, which hands back whichever worker
/// finished first, and on the device arm it is whatever the kernel's scan
/// reached. That much is a known property. What makes it load-bearing for any
/// byte gate is what happens next: **the nonce is absorbed into the
/// transcript** (`multilinear::whir_chain::grind`, and the STARK prover
/// likewise), so every challenge drawn after the first grind depends on which
/// valid nonce the search happened to return. Two honest runs therefore differ
/// in every Merkle root, every out-of-domain value and every opening from the
/// first grind onward — and **no post-hoc normalisation of the nonce fields can
/// recover the agreement**, because the divergence is not in the nonce fields.
///
/// [`deterministic`] is the escape hatch a byte gate needs: with
/// `LAMBDA_VM_DETERMINISTIC_GRIND=1`, the search returns the SMALLEST valid
/// nonce, which is a function of the seed alone, so the whole proof becomes
/// reproducible. It is off by default and changes nothing about validity — the
/// verifier accepts any nonce passing [`is_valid_nonce`] — only about which of
/// them is chosen. Prove time rises: the smallest-first search cannot stop at
/// the first hit any worker finds.
///
/// Read once and cached, a switch ([`math::env_word::switch`]): `1` or `on`
/// turns it on; unset, empty, `0` or `off` leaves it off; any other word
/// refuses the run.
#[cfg(feature = "std")]
pub fn deterministic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or("LAMBDA_VM_DETERMINISTIC_GRIND", false))
}

#[cfg(not(feature = "std"))]
pub fn deterministic() -> bool {
    false
}

/// Performs grinding, returning a new nonce for the proof.
/// The nonce generated is such that:
/// Hash(Hash(prefix || seed || grinding_factor) || nonce) has at least `grinding_factor` zeros
/// to the left.
/// `prefix` is the bit-string `0x0123456789abcded`
///
/// Which valid nonce comes back is NOT a contract — see [`deterministic`] for
/// the one case where it is, and for why that matters to a byte gate.
///
/// # Parameters
///
/// * `seed`: the input seed,
/// * `grinding_factor`: the number of leading zeros needed; must be in `1..=64`.
///
/// # Returns
///
/// A `nonce` satisfying the required condition; `None` for a `grinding_factor` outside
/// `1..=64`.
pub fn generate_nonce<D>(seed: &[u8; 32], grinding_factor: u8) -> Option<u64>
where
    D: Digest + OutputSizeUser<OutputSize = U32> + 'static,
{
    if !grinding_factor_in_range(grinding_factor) {
        return None;
    }
    if deterministic() {
        return generate_nonce_smallest::<D>(seed, grinding_factor);
    }
    let inner_hash = get_inner_hash::<D>(seed, grinding_factor);
    let limit = grinding_limit(grinding_factor);

    #[cfg(not(feature = "parallel"))]
    return (0..=u64::MAX).find(|&candidate_nonce| {
        is_valid_nonce_for_inner_hash::<D>(&inner_hash, candidate_nonce, limit)
    });

    #[cfg(feature = "parallel")]
    return (0..u64::MAX)
        .into_par_iter()
        .find_any(|&candidate_nonce| {
            is_valid_nonce_for_inner_hash::<D>(&inner_hash, candidate_nonce, limit)
        })
        .or_else(|| {
            is_valid_nonce_for_inner_hash::<D>(&inner_hash, u64::MAX, limit).then_some(u64::MAX)
        });
}

/// ★ The SMALLEST valid nonce — a function of the seed and the factor alone,
/// and therefore the thing a byte gate can reproduce.
///
/// Exposed as its own entry point rather than reachable only through the
/// environment, so the property "this is reproducible, and it is genuinely the
/// smallest" is testable without a process-global switch.
///
/// Under `parallel` the range is scanned in consecutive chunks of
/// [`SMALLEST_CHUNK_PER_THREAD`] nonces a thread, each chunk by `find_first`
/// across the pool, stopping at the first chunk that holds a valid nonce: the
/// answer is the smallest valid nonce of that chunk, and no earlier chunk holds
/// one, so it is the smallest valid nonce overall — the same nonce a scan from
/// 0 finds. One `find_first` over the whole of `0..u64::MAX` returns that nonce
/// too, but rayon cuts the range into a piece a thread up front, so every
/// thread but the first scans near 2^64 / threads and only one thread does the
/// useful work: a serial search that also keeps every other core busy.
pub fn generate_nonce_smallest<D>(seed: &[u8; 32], grinding_factor: u8) -> Option<u64>
where
    D: Digest + OutputSizeUser<OutputSize = U32> + 'static,
{
    if !grinding_factor_in_range(grinding_factor) {
        return None;
    }
    let inner_hash = get_inner_hash::<D>(seed, grinding_factor);
    let limit = grinding_limit(grinding_factor);

    #[cfg(not(feature = "parallel"))]
    return (0..=u64::MAX).find(|&candidate_nonce| {
        is_valid_nonce_for_inner_hash::<D>(&inner_hash, candidate_nonce, limit)
    });

    #[cfg(feature = "parallel")]
    return smallest_in_chunks(0..=u64::MAX, SMALLEST_CHUNK_PER_THREAD, |candidate_nonce| {
        is_valid_nonce_for_inner_hash::<D>(&inner_hash, candidate_nonce, limit)
    });
}

/// Nonces a pool thread scans in one chunk of [`generate_nonce_smallest`]'s
/// search: a chunk holds this many times the pool's threads.
#[cfg(feature = "parallel")]
pub const SMALLEST_CHUNK_PER_THREAD: u64 = 1 << 12;

/// The smallest nonce in the inclusive range matching `valid`, scanned in consecutive
/// chunks of `per_thread` nonces a pool thread, each chunk by `find_first`.
#[cfg(feature = "parallel")]
pub(crate) fn smallest_in_chunks(
    range: core::ops::RangeInclusive<u64>,
    per_thread: u64,
    valid: impl Fn(u64) -> bool + Sync,
) -> Option<u64> {
    let chunk = per_thread
        .max(1)
        .saturating_mul(rayon::current_num_threads().max(1) as u64);
    let (mut start, last) = range.into_inner();
    while start <= last {
        let end = start.saturating_add(chunk - 1).min(last);
        if let Some(n) = (start..=end).into_par_iter().find_first(|&n| valid(n)) {
            return Some(n);
        }
        if end == last {
            break;
        }
        start = end + 1;
    }
    None
}

/// [`generate_nonce_smallest`]'s search before the chunks: one `find_first`
/// over the whole range. Test-only: the equality and pace probes compare the
/// two.
#[cfg(all(test, feature = "parallel"))]
pub(crate) fn generate_nonce_smallest_whole_range<D>(
    seed: &[u8; 32],
    grinding_factor: u8,
) -> Option<u64>
where
    D: Digest + OutputSizeUser<OutputSize = U32> + 'static,
{
    let inner_hash = get_inner_hash::<D>(seed, grinding_factor);
    let limit = grinding_limit(grinding_factor);
    (0..u64::MAX)
        .into_par_iter()
        .find_first(|&candidate_nonce| {
            is_valid_nonce_for_inner_hash::<D>(&inner_hash, candidate_nonce, limit)
        })
}

/// Successful KECCAK GPU grind dispatches — one per nonce search that ran on
/// device and produced a nonce the host check accepted (a device miss or an
/// invalid kernel result falls back to the CPU search and is not counted).
#[cfg(feature = "cuda")]
static GPU_GRIND_CALLS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "cuda")]
pub fn gpu_grind_calls() -> u64 {
    GPU_GRIND_CALLS.load(core::sync::atomic::Ordering::Relaxed)
}

/// The same for the 7-round BLAKE3, counted apart: the question an assertion
/// needs to answer is not "did a grind reach the device" but "did the RIGHT
/// kernel run", which one shared counter cannot say.
#[cfg(feature = "cuda")]
static GPU_GRIND_CALLS_B3: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Successful 7-round BLAKE3 device grinds.
#[cfg(feature = "cuda")]
pub fn gpu_grind_calls_b3() -> u64 {
    GPU_GRIND_CALLS_B3.load(core::sync::atomic::Ordering::Relaxed)
}

/// Zeroes every counter — a measuring caller resets once and reads them all, so
/// an arm cannot inherit the previous arm's count.
#[cfg(feature = "cuda")]
pub fn reset_gpu_grind_calls() {
    GPU_GRIND_CALLS.store(0, core::sync::atomic::Ordering::Relaxed);
    GPU_GRIND_CALLS_B3.store(0, core::sync::atomic::Ordering::Relaxed);
}

/// Which device grind kernel a digest takes, if it has one.
///
/// Both arms read the 32-byte inner hash as four LITTLE-endian lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceGrindKey {
    /// `math_cuda::grinding::generate_nonce_gpu`, little-endian lanes.
    Keccak256,
    /// `math_cuda::grinding::generate_nonce_blake3_gpu`, little-endian lanes
    /// (standard 7-round BLAKE3, [`crate::hash::blake3::Blake3Std`]).
    Blake3Std,
}

/// A grinding digest declares its device kernel. The bound on
/// [`TranscriptHash::Digest`](crate::fiat_shamir::transcript_hash::TranscriptHash::Digest)
/// makes downstream configurations declare an arm instead of silently falling
/// back because their type is unknown to this crate. `None` requests host search.
pub trait GrindDigest: Digest + OutputSizeUser<OutputSize = U32> + 'static {
    /// The device arm, or `None` for "the host search is the only one".
    const DEVICE_GRIND: Option<DeviceGrindKey>;
}

impl GrindDigest for crate::hash::platform_keccak::PlatformKeccak256 {
    const DEVICE_GRIND: Option<DeviceGrindKey> = Some(DeviceGrindKey::Keccak256);
}

/// ★ The 7-round BLAKE3 has a nonce search on the card
/// (`math_cuda::grinding::generate_nonce_blake3_gpu`). The build's
/// [`Blake3Chain`](crate::hash::blake3::chain::Blake3Chain) below does not:
/// that kernel is compiled at 7 rounds only.
impl GrindDigest for crate::hash::blake3::chain::Blake3Std {
    /// PoC: under the blake2b-* features the card's WHIR grind arm is BLAKE2b,
    /// so a BLAKE3 grind searches on the host.
    const DEVICE_GRIND: Option<DeviceGrindKey> =
        if cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) {
            None
        } else {
            Some(DeviceGrindKey::Blake3Std)
        };
}

/// PoC: the card's WHIR grind arm runs BLAKE2b under the blake2b-* features
/// (`math_cuda::blake2b_whir`, `b2w_grind_search`): the 256 and the 320 sponge
/// share the first eight digest bytes of their own length's BLAKE2b.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
impl GrindDigest for crate::hash::blake2b::Blake2b256 {
    const DEVICE_GRIND: Option<DeviceGrindKey> = if cfg!(feature = "blake2b-320") {
        None
    } else {
        Some(DeviceGrindKey::Blake3Std)
    };
}

/// PoC: the card's WHIR grind arm runs BLAKE2b under the blake2b-* features
/// (`math_cuda::blake2b_whir`, `b2w_grind_search`): the 256 and the 320 sponge
/// share the first eight digest bytes of their own length's BLAKE2b.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
impl GrindDigest for crate::hash::blake2b::Blake2b320Sponge {
    const DEVICE_GRIND: Option<DeviceGrindKey> = if cfg!(feature = "blake2b-320") {
        Some(DeviceGrindKey::Blake3Std)
    } else {
        None
    };
}

impl GrindDigest for crate::hash::blake3::chain::Blake3Chain {
    /// No BLAKE3 grind kernel exists. `math-cuda` ships BLAKE3 leaf and parent
    /// kernels, but not a nonce search, so this is `None` rather than an
    /// omission.
    const DEVICE_GRIND: Option<DeviceGrindKey> = None;
}

/// Grind on the GPU when a CUDA backend is up, falling back to the CPU search
/// otherwise (or on any device error). Which valid nonce comes back depends on
/// the arm: the device search returns the smallest in the range it scanned,
/// while the CPU's `find_any` returns an arbitrary one. Neither is a contract —
/// the verifier accepts any nonce passing [`is_valid_nonce`], and nothing
/// downstream depends on the choice.
///
/// ★ The dispatch is keyed on [`GrindDigest::DEVICE_GRIND`] — the arm the
/// digest's own configuration names, the host twin of the `DeviceHash` key the
/// commit path carries.
///
/// Both arms take the inner hash as four LITTLE-endian lanes. A hash with no
/// kernel takes the CPU search and is correct there, rather than
/// being handed a nonce another hash's kernel found.
///
/// ⚠ **This guard is load-bearing on the measurement, not only on correctness.**
/// A configuration whose arm is not named here falls to the host search, about
/// 2^20 hashes per grind and thousands of grinds per block proof, with the
/// device idle and nothing failing.
#[cfg(feature = "cuda")]
pub fn generate_nonce_maybe_gpu<D>(seed: &[u8; 32], grinding_factor: u8) -> Option<u64>
where
    D: GrindDigest,
{
    if !grinding_factor_in_range(grinding_factor) {
        return None;
    }
    // `LAMBDA_VM_NO_GPU_GRIND` (a `diagnostics` build only) forces the CPU
    // search: the way to time the grind on its own. Read once.
    #[cfg(any(test, feature = "diagnostics"))]
    {
        static GPU_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *GPU_DISABLED.get_or_init(|| math::env_word::switch_or("LAMBDA_VM_NO_GPU_GRIND", false))
        {
            return generate_nonce::<D>(seed, grinding_factor);
        }
    }
    // The device search returns the smallest nonce in the range IT scanned,
    // which is not the same promise as the smallest that exists. Under the
    // deterministic knob the host search is the only one that makes the
    // promise, so the device steps aside rather than being trusted to keep it.
    if deterministic() {
        return generate_nonce::<D>(seed, grinding_factor);
    }
    // A hash with no device kernel takes the CPU search.
    let Some(key) = D::DEVICE_GRIND else {
        return generate_nonce::<D>(seed, grinding_factor);
    };

    let found = match key {
        DeviceGrindKey::Keccak256 => math_cuda::grinding::generate_nonce_gpu(
            &inner_hash_lanes::<D>(seed, grinding_factor),
            grinding_factor,
        ),
        DeviceGrindKey::Blake3Std => math_cuda::grinding::generate_nonce_blake3_gpu(
            &inner_hash_lanes::<D>(seed, grinding_factor),
            grinding_factor,
        ),
    };

    if let Some(nonce) = found {
        // Validate unconditionally (one host hash against the ~2^grinding_factor
        // device search): a kernel/driver defect must degrade to the CPU search,
        // never append an unverifiable nonce to the transcript.
        if is_valid_nonce::<D>(seed, nonce, grinding_factor) {
            match key {
                DeviceGrindKey::Keccak256 => {
                    GPU_GRIND_CALLS.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
                }
                DeviceGrindKey::Blake3Std => {
                    GPU_GRIND_CALLS_B3.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
                }
            };
            return Some(nonce);
        }
        // eprintln, not log::warn: the CLI initialises env_logger with no
        // default filter, so a warn-level line is invisible unless RUST_LOG is
        // set — and this is the only signal that the kernel has started
        // returning garbage and the feature has silently reverted to the CPU
        // search.
        eprintln!(
            "[gpu] grind returned an invalid nonce ({nonce}); falling back to the CPU search"
        );
    } else if grinding_factor >= math_cuda::grinding::GRIND_MIN_FACTOR {
        // The card searches from that factor up, so an empty answer is a device error.
        say_empty_grind(grinding_factor);
    }
    generate_nonce::<D>(seed, grinding_factor)
}

/// Says that the card returned nothing and the host searches: 2^factor hashes expected. Measured at
/// 27 bits, a 16-core host with 32 threads: 0.5 s for one grind on average and 2.5 s for the five of
/// a design W last level, against 3 ms and 16 ms on an RTX 5090. A block whose card fails grinds
/// many times, so this is one line in ten seconds at most, with the grinds since the last one.
#[cfg(feature = "cuda")]
fn say_empty_grind(grinding_factor: u8) {
    static SAID: std::sync::Mutex<(Option<std::time::Instant>, u64)> =
        std::sync::Mutex::new((None, 0));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    said.1 += 1;
    if said.0.is_some_and(|at| at.elapsed().as_secs() < 10) {
        return;
    }
    eprintln!(
        "[gpu] a grind of {grinding_factor} bits returned nothing; falling back to the CPU search \
         (grinds since the last such line: {})",
        said.1
    );
    *said = (Some(std::time::Instant::now()), 0);
}

#[cfg(not(feature = "cuda"))]
pub fn generate_nonce_maybe_gpu<D>(seed: &[u8; 32], grinding_factor: u8) -> Option<u64>
where
    D: GrindDigest,
{
    generate_nonce::<D>(seed, grinding_factor)
}

/// Checks if the leftmost 8 bytes of `Hash(inner_hash || candidate_nonce)` are less than `limit`
/// when interpreted as `u64`.
#[inline(always)]
fn is_valid_nonce_for_inner_hash<D>(inner_hash: &[u8; 32], candidate_nonce: u64, limit: u64) -> bool
where
    D: Digest + OutputSizeUser<OutputSize = U32> + 'static,
{
    // Tag this finalize as grinding so a verify-hash metric can report it apart
    // (see `crate::hash_metrics`); no-op unless the `hash-metrics` feature is on.
    // The metric is keccak-only by construction, so a non-keccak `D` leaves it
    // at zero rather than reporting another hash's work as keccak's.
    crate::hash_metrics::count_grinding();
    let mut data = [0; 40];
    data[..32].copy_from_slice(inner_hash);
    data[32..].copy_from_slice(&candidate_nonce.to_be_bytes());

    let digest = D::digest(data);

    digest_prefix_below_limit(&digest, limit)
}

/// The bit counts a grind can demand. Outside them `1 << (64 - factor)` wraps
/// (or shifts by 64), so every entry refuses such a factor before it gets here.
#[inline(always)]
fn grinding_factor_in_range(factor: u8) -> bool {
    (1..=64).contains(&factor)
}

#[inline(always)]
fn grinding_limit(factor: u8) -> u64 {
    1 << (64 - factor)
}

#[inline(always)]
fn digest_prefix_below_limit(digest: &[u8], limit: u64) -> bool {
    u64::from_be_bytes(digest[..8].try_into().unwrap()) < limit
}

#[cfg(all(test, any(feature = "blake2b-256", feature = "blake2b-320")))]
#[test]
fn blake2b_grinding_matches_hashlib() {
    use crate::fiat_shamir::transcript_hash::{
        Blake2b256TranscriptHash, Blake2b320TranscriptHash, TranscriptHash,
    };
    use alloc::format;

    fn check<T: TranscriptHash>(expected_inner: &str, expected_nonce: u64) {
        let seed = core::array::from_fn(|i| i as u8);
        let factor = 8;
        let inner: digest::Output<T::Digest> = get_inner_hash::<T::Digest>(&seed, factor).into();
        assert_eq!(format!("{inner:x}"), expected_inner, "{}", T::NAME);
        assert_eq!(
            generate_nonce_smallest::<T::Digest>(&seed, factor),
            Some(expected_nonce)
        );
        assert!(is_valid_nonce::<T::Digest>(&seed, expected_nonce, factor));
        assert!(!is_valid_nonce::<T::Digest>(
            &seed,
            expected_nonce - 1,
            factor
        ));
    }

    // Python hashlib.blake2b(data, digest_size=32 or 40).digest()[:32].
    // Seed bytes 0..31, factor 8, big-endian nonce, first outer byte zero.
    check::<Blake2b256TranscriptHash>(
        "4ec7e6cad1721402b6aa9a622cea502c1ce5aee08a677f3eb089fc4ea3cd564c",
        94,
    );
    check::<Blake2b320TranscriptHash>(
        "8febf6dd7afef7fd4a7330a7a8d93c05a2f33e0b50642d7cd9e41310800fb158",
        647,
    );
}

#[cfg(test)]
#[test]
fn the_hash_prefix_limit_is_strict_at_the_first_and_last_factors() {
    for (factor, boundary) in [(1, 0x8000_0000_0000_0000u64), (64, 1)] {
        let limit = grinding_limit(factor);
        let mut digest = [0xff; 32];
        digest[..8].copy_from_slice(&(boundary - 1).to_be_bytes());
        assert!(digest_prefix_below_limit(&digest, limit), "factor {factor}");
        digest[..8].copy_from_slice(&boundary.to_be_bytes());
        assert!(
            !digest_prefix_below_limit(&digest, limit),
            "factor {factor}"
        );
    }
}

/// A bit count outside `1..=64` validates no nonce and grinds none, in every
/// build profile (a release build used to enforce `factor mod 64`: about half
/// of all nonces passed at 65). The validity check runs first, so a regression
/// fails here before a search at a wrapped factor can start.
#[cfg(test)]
#[test]
fn an_out_of_range_grind_factor_validates_no_nonce() {
    use crate::hash::blake3::chain::Blake3Std;
    let seed = [7u8; 32];
    // 0 last: under a wrapped shift it demands 64 bits, and a search there
    // would not end.
    for factor in [65u8, 70, 82, 128, 255, 0] {
        assert!(
            (0..4096).all(|n| !is_valid_nonce::<Blake3Std>(&seed, n, factor)),
            "factor {factor} validated a nonce"
        );
        assert_eq!(
            generate_nonce::<Blake3Std>(&seed, factor),
            None,
            "factor {factor}"
        );
        assert_eq!(
            generate_nonce_smallest::<Blake3Std>(&seed, factor),
            None,
            "factor {factor}"
        );
        assert_eq!(
            generate_nonce_maybe_gpu::<Blake3Std>(&seed, factor),
            None,
            "factor {factor}"
        );
    }
    // The ends of the range still grind and validate.
    for factor in [1u8, 8] {
        let nonce = generate_nonce::<Blake3Std>(&seed, factor).expect("a nonce");
        assert!(is_valid_nonce::<Blake3Std>(&seed, nonce, factor));
    }
}

/// Returns the bit-string constructed as
/// Hash(prefix || seed || grinding_factor)
/// `prefix` is the bit-string `0x0123456789abcded`
fn get_inner_hash<D>(seed: &[u8; 32], grinding_factor: u8) -> [u8; 32]
where
    D: Digest + OutputSizeUser<OutputSize = U32> + 'static,
{
    // Grinding finalize (see `crate::hash_metrics`); no-op unless enabled.
    crate::hash_metrics::count_grinding();
    let mut inner_data = [0u8; 41];
    inner_data[0..8].copy_from_slice(&PREFIX);
    inner_data[8..40].copy_from_slice(seed);
    inner_data[40] = grinding_factor;

    let digest = D::digest(inner_data);
    digest[..32].try_into().unwrap()
}

/// The inner hash as the four little-endian u64 lanes Keccak absorbs it into —
/// the form the device nonce search takes as input.
///
/// The GPU dispatch and its test both go through here rather than each doing
/// their own byte-to-lane conversion: a second copy would let this one drift
/// (`from_le_bytes` → `from_be_bytes` reads identically at a glance) with every
/// test still green, while at runtime `is_valid_nonce` rejected every device
/// nonce and the search silently sat on the CPU fallback forever.
pub fn inner_hash_lanes<D>(seed: &[u8; 32], grinding_factor: u8) -> [u64; 4]
where
    D: Digest + OutputSizeUser<OutputSize = U32> + 'static,
{
    let inner_hash = get_inner_hash::<D>(seed, grinding_factor);
    core::array::from_fn(|i| u64::from_le_bytes(inner_hash[i * 8..i * 8 + 8].try_into().unwrap()))
}
