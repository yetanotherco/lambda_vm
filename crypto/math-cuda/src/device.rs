//! CUDA device context, stream pool, kernel handles, and twiddle cache.
//!
//! Backends are initialized on demand. Each owns its CUDA objects and
//! stream pools. Backends on the same CUDA ordinal share a VRAM ceiling.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use cudarc::nvrtc::Ptx;
use math::field::goldilocks::GoldilocksField;
use math::field::traits::IsFFTField;

use crate::Result;
use crate::ntt::{twiddles_forward, twiddles_inverse};

// ── The verifier's poison (test builds) ─────────────────────────────────────

/// ⛔ While set, every entry to the card in this process panics: the card set
/// and its count (every backend, of every role, starts there), and every
/// page-locked host allocation or registration. A test sets it around a
/// verification to show that no verifier path reaches the card. Process-wide,
/// so the pool's workers see it too; each hit is also counted, for a caller
/// that catches the panic and falls back. A test build's only (`test-faults`).
#[cfg(feature = "test-faults")]
static DEVICE_POISONED: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "test-faults")]
static DEVICE_POISON_HITS: AtomicU64 = AtomicU64::new(0);

/// Poisons (or clears) every device entry ([`DEVICE_POISONED`]).
#[cfg(feature = "test-faults")]
#[doc(hidden)]
pub fn set_device_poisoned(on: bool) {
    DEVICE_POISONED.store(on, Ordering::SeqCst);
}

/// Device entries reached while poisoned, since the process started.
#[cfg(feature = "test-faults")]
#[doc(hidden)]
pub fn device_poison_hits() -> u64 {
    DEVICE_POISON_HITS.load(Ordering::SeqCst)
}

/// Panics if the device is poisoned: called at each entry to the card.
#[inline]
pub(crate) fn poison_check(_entry: &'static str) {
    #[cfg(feature = "test-faults")]
    if DEVICE_POISONED.load(Ordering::SeqCst) {
        DEVICE_POISON_HITS.fetch_add(1, Ordering::SeqCst);
        panic!(
            "math-cuda: {_entry} reached with the device poisoned (no verifier may reach the card)"
        );
    }
}

/// Host bytes the pinned staging buffers hold ([`PinnedStaging`]), process
/// wide: page-locked, so they count in the process's resident set but in no
/// allocator's statistics.
static PINNED_HOST_BYTES: AtomicUsize = AtomicUsize::new(0);

/// [`PINNED_HOST_BYTES`]: what the pinned staging buffers hold now.
pub fn pinned_host_bytes() -> usize {
    PINNED_HOST_BYTES.load(Ordering::Relaxed)
}

/// Reusable pinned host staging buffer. Shared across all streams via a
/// `Mutex` (see `Backend::pinned_staging`); the LDE call holds the lock
/// across the D2H + memcpy-to-user-Vecs window.
///
/// Allocated with `cuMemHostAlloc(flags=0)` — portable, non-write-combined,
/// so both DMA writes from device and CPU reads into user Vecs run at full
/// speed. Grows power-of-two; never shrinks.
pub struct PinnedStaging {
    ptr: *mut u64,
    capacity_elems: usize,
    /// Reusable completion event for [`async_dtoh_via`] copies through this
    /// slot. Created once on first use and re-recorded per drain — per-call
    /// cuEventCreate/Destroy measurably convoys the driver lock under load.
    /// At most one drain per slot is in flight (the pending holds the slot
    /// mutex), so a single event can never be aliased.
    event: Option<cudarc::driver::CudaEvent>,
}

// SAFETY: the raw pointer aliases host memory allocated via cuMemHostAlloc.
// We guard concurrent access with a Mutex; the pointer is valid for the
// lifetime of this struct and is freed on drop.
unsafe impl Send for PinnedStaging {}
unsafe impl Sync for PinnedStaging {}

impl PinnedStaging {
    fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            capacity_elems: 0,
            event: None,
        }
    }

    pub fn ensure_capacity(&mut self, min_elems: usize, ctx: &CudaContext) -> Result<()> {
        if self.capacity_elems >= min_elems {
            return Ok(());
        }
        // cuMemHostAlloc requires the context to be current on this thread.
        ctx.bind_to_thread()?;
        // Free old (if any) before allocating the new one.
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudarc::driver::sys::cuMemFreeHost(self.ptr as *mut _);
            }
            PINNED_HOST_BYTES.fetch_sub(
                self.capacity_elems * std::mem::size_of::<u64>(),
                Ordering::Relaxed,
            );
            self.ptr = std::ptr::null_mut();
            self.capacity_elems = 0;
        }
        let new_cap = min_elems.next_power_of_two().max(1 << 20); // at least 8 MB
        let bytes = new_cap * std::mem::size_of::<u64>();
        poison_check("pinned staging malloc_host");
        let ptr = unsafe {
            cudarc::driver::result::malloc_host(bytes, 0 /* flags: non-WC */)?
        } as *mut u64;
        PINNED_HOST_BYTES.fetch_add(bytes, Ordering::Relaxed);
        self.ptr = ptr;
        self.capacity_elems = new_cap;
        Ok(())
    }

    /// Record the slot's reusable event on `stream` (creating it on first use;
    /// normally pre-created at backend init so no mid-prove cuEventCreate).
    /// Pairs with [`PinnedStaging::sync_event`]; also re-recorded by
    /// [`async_dtoh_via`] — safe because slot access is serialized by its
    /// mutex, so a recorded event is always synchronized before re-recording.
    pub fn record_event(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        match self.event.as_ref() {
            Some(ev) => ev.record(stream),
            None => {
                self.event = Some(stream.record_event(None)?);
                Ok(())
            }
        }
    }

    /// Block until the last [`PinnedStaging::record_event`] point completes.
    pub fn sync_event(&self) -> Result<()> {
        match self.event.as_ref() {
            Some(ev) => ev.synchronize(),
            None => Ok(()),
        }
    }

    /// View of the first `len` elements. Caller must hold this `PinnedStaging`
    /// locked while using the slice; the slice aliases the internal pointer.
    ///
    /// # Safety
    /// Caller must not outlive the `PinnedStaging` and must not race with
    /// concurrent uses.
    pub unsafe fn as_mut_slice(&mut self, len: usize) -> &mut [u64] {
        assert!(len <= self.capacity_elems);
        if len == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudarc::driver::sys::cuMemFreeHost(self.ptr as *mut _);
            }
            PINNED_HOST_BYTES.fetch_sub(
                self.capacity_elems * std::mem::size_of::<u64>(),
                Ordering::Relaxed,
            );
        }
    }
}

// Kernels are AOT-compiled to native cubin (SASS) by build.rs, embedded here,
// and loaded via `Ptx::from_binary` (cubin bytes -> cuModuleLoadData). This
// avoids the PTX-ISA/driver-version JIT check — see build.rs `compile_kernel`.
// An empty slice (nvcc-less stub build) fails to load at runtime and the caller
// falls back to CPU.
const ARITH_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/arith.cubin"));
const NTT_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ntt.cubin"));
const NTT_CM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ntt_cm.cubin"));
const KECCAK_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/keccak.cubin"));
const BARY_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/barycentric.cubin"));
const DEEP_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/deep.cubin"));
const FRI_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fri.cubin"));
const INVERSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inverse.cubin"));
const BLAKE3_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/blake3.cubin"));
const SUMCHECK_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sumcheck.cubin"));
const WHIR_FOLD_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/whir_fold.cubin"));

/// Number of CUDA streams in the pool. Larger pools let many rayon-parallel
/// callers overlap on the GPU without serializing on stream ownership. The
/// default stream is deliberately excluded because it synchronises with all
/// other streams, defeating the point of the pool.
const STREAM_POOL_SIZE: usize = 32;

/// Logical IDs fit in the existing proof telemetry's card index.
pub const MAX_LOGICAL_CARDS: usize = u8::MAX as usize + 1;

pub struct Backend {
    id: CardId,
    physical: Arc<PhysicalLedger>,
    pub ctx: Arc<CudaContext>,
    /// The stream pool, and the background pool beside it unless
    /// `LAMBDA_VM_STREAM_CLASSES=off` ([`crate::stream_class`]).
    streams: crate::stream_class::StreamPools<Arc<CudaStream>>,
    /// Per-rayon-worker pinned staging buffers. Indexed by
    /// `rayon::current_thread_index()` (0 for non-rayon callers). Each slot
    /// grows lazily on first use, idle slots stay at zero allocation.
    /// Worst-case footprint is `N_workers × max_LDE_size` of pinned host RAM.
    pinned_staging: Vec<Mutex<PinnedStaging>>,
    /// Per-worker pinned staging for Merkle leaf hashes. Same layout as
    /// `pinned_staging`; sized `num_rows * 32` bytes per slot. Lives
    /// alongside the LDE staging so the GPU→host D2H runs at PCIe line-rate.
    pinned_hashes: Vec<Mutex<PinnedStaging>>,
    util_stream: Arc<CudaStream>,
    /// Fixed-size double-buffered pinned pairs, one per concurrent
    /// staged transfer. See [`htod_staged`].
    staging_pairs: StagingPool,
    /// Free-list of pre-created events for [`Backend::take_event`].
    event_pool: Mutex<Vec<cudarc::driver::CudaEvent>>,
    /// VRAM budget (bytes) for admission control. See
    /// [`detect_vram_budget_bytes`]; a caller may move it for a phase of its
    /// own ([`Backend::set_vram_budget_bytes`]).
    vram_budget_bytes: AtomicU64,
    /// Device bytes promised to structures that are still alive. See
    /// [`Backend::reserve`].
    reserved: AtomicU64,
    /// The ledger's whole-run and window peaks, this card's own.
    peaks: LedgerPeaks,

    // arith.cubin
    pub vector_add_u64: CudaFunction,
    pub widen_narrow_row_major: CudaFunction,
    pub widen_narrow_col_major: CudaFunction,
    pub column_max_col_major: CudaFunction,
    pub pack_col_major: CudaFunction,
    pub gl_add: CudaFunction,
    pub gl_sub: CudaFunction,
    pub gl_mul: CudaFunction,
    pub gl_neg: CudaFunction,
    pub ext3_mul: CudaFunction,
    pub extension_square: CudaFunction,
    pub ext3_add: CudaFunction,
    pub ext3_sub: CudaFunction,

    // ntt.cubin
    pub bit_reverse_permute: CudaFunction,
    pub lift_spread: CudaFunction,
    pub mobius_level: CudaFunction,
    pub mobius_low_levels: CudaFunction,
    pub mobius_tile: CudaFunction,
    pub mobius_wide_low: CudaFunction,
    pub mobius_wide_tile: CudaFunction,
    pub ntt_dit_level: CudaFunction,
    pub ntt_dit_8_levels: CudaFunction,
    pub ntt_dit_tile: CudaFunction,
    pub pointwise_mul: CudaFunction,
    pub scalar_mul: CudaFunction,
    pub bit_reverse_permute_batched: CudaFunction,
    pub ntt_dit_level_batched: CudaFunction,
    pub ntt_dit_8_levels_batched: CudaFunction,
    pub pointwise_mul_batched: CudaFunction,
    pub scalar_mul_batched: CudaFunction,
    // row-major NTT kernels
    pub bit_reverse_row_major: CudaFunction,
    pub ntt_dit_level_row_major: CudaFunction,
    pub ntt_dit_8_levels_row_major: CudaFunction,
    pub pointwise_mul_row_major: CudaFunction,
    pub matrix_transpose_strided: CudaFunction,

    // ntt_cm.cubin — the column-major LDE engine's passes, indexed by
    // `k - 4` for a pass of k = 4..=8 levels (`crate::lde_cm`), and the WHIR
    // encoding's wide DIT passes by `k - 9` for k = 9, 10 (`lde_cm::plan_wide`).
    pub ntt_cm_dit: [CudaFunction; 5],
    pub ntt_cm_dif: [CudaFunction; 5],
    pub ntt_cm_dit_wide: [CudaFunction; 2],
    pub ntt_cm_parts: [CudaFunction; 5],
    pub ntt_cm_mobius: [CudaFunction; 5],

    // keccak.cubin
    pub keccak256_leaves_base_row_major_row_pair: CudaFunction,
    pub keccak256_leaves_base_row_major_row_pair_range: CudaFunction,
    /// S2 one-row leaves (`rows_per_leaf = 1`): row `reverse_index(i)`, a column range.
    pub keccak256_leaves_base_row_major_row_range: CudaFunction,
    pub keccak256_leaves_base_batched: CudaFunction,
    pub keccak256_leaves_base_coset: CudaFunction,
    pub keccak256_leaves_ext3_coset: CudaFunction,
    pub keccak256_leaves_base_row_pair_batched: CudaFunction,
    pub keccak256_leaves_ext3_batched: CudaFunction,
    pub grind_search: CudaFunction,
    pub keccak_comp_poly_leaves_ext3: CudaFunction,
    pub keccak_fri_leaves_ext3: CudaFunction,
    /// S3 group-leaf FRI layers: `group` consecutive ext3 values per leaf.
    pub keccak_fri_group_leaves_ext3: CudaFunction,
    pub keccak_merkle_level: CudaFunction,
    pub keccak_merkle_tail: CudaFunction,
    pub merkle_gather_paths: CudaFunction,
    // blake3.cubin — the leaf kernels, the Merkle level/tail compressors, and
    // the parity-harness probes that are the only host-visible handle on the
    // device compression function, byte serialization and chain construction
    // (see `kernels/blake3.cu`). Twin for twin with the keccak set above, and in
    // the same order. `merkle_gather_paths` has no twin: path gathering copies
    // nodes and never hashes, so it is hash-agnostic and both trees share it.
    //
    // The dispatch sites pick between the keccak and blake3 sets by
    // [`crate::DeviceHash`], so the GPU follows the hash the CPU commits with.
    pub blake3_leaves_base_row_major_row_pair: CudaFunction,
    pub blake3_leaves_base_row_major_row_pair_range: CudaFunction,
    /// S2 one-row leaves (`rows_per_leaf = 1`): row `reverse_index(i)`, a column range.
    pub blake3_leaves_base_row_major_row_range: CudaFunction,
    pub blake3_leaves_base_batched: CudaFunction,
    pub blake3_leaves_base_row_pair_batched: CudaFunction,
    pub blake3_leaves_ext3_batched: CudaFunction,
    pub blake3_comp_poly_leaves_ext3: CudaFunction,
    pub blake3_fri_leaves_ext3: CudaFunction,
    /// S3 group-leaf FRI layers: `group` consecutive ext3 values per leaf.
    pub blake3_fri_group_leaves_ext3: CudaFunction,
    pub blake3_merkle_level: CudaFunction,
    pub blake3_merkle_tail: CudaFunction,
    pub blake3_compress_probe: CudaFunction,
    pub blake3_rounds_probe: CudaFunction,
    pub blake3_serialize_felts_probe: CudaFunction,
    pub blake3_blocks_of_felts_probe: CudaFunction,
    pub blake3_chain_probe: CudaFunction,

    // barycentric.cubin
    pub barycentric_base_batched: CudaFunction,
    pub barycentric_ext3_batched: CudaFunction,
    pub barycentric_base_batched_strided: CudaFunction,
    pub barycentric_ext3_batched_strided: CudaFunction,
    pub barycentric_base_strided_multi: CudaFunction,
    pub barycentric_ext3_strided_multi: CudaFunction,
    pub barycentric_combine_partials: CudaFunction,
    pub gather_rows_base: CudaFunction,
    pub gather_rows_ext3: CudaFunction,

    // deep.cubin
    pub deep_composition_ext3_row: CudaFunction,
    pub bit_reverse_ext3_kernel: CudaFunction,
    /// `deep_composition_ext3_hoisted_m{M}` at index `M - 1`, the DEEP row
    /// with its own `M = 1 + num_eval_points` denominators inverted in
    /// registers and its row-independent part hoisted onto the host.
    pub deep_composition_ext3_hoisted: [CudaFunction; 4],

    // fri.cubin
    pub fri_fold_ext3: CudaFunction,
    pub gather_ext3_at: CudaFunction,
    pub fri_update_twiddles: CudaFunction,

    // inverse.cubin
    pub compute_denoms_ext3: CudaFunction,
    pub block_inclusive_scan_fwd_ext3: CudaFunction,
    pub apply_block_offsets_fwd_ext3: CudaFunction,
    pub block_inclusive_scan_rev_ext3: CudaFunction,
    pub apply_block_offsets_rev_ext3: CudaFunction,
    pub batch_inverse_combine_ext3: CudaFunction,
    pub invert_total_ext3: CudaFunction,
    /// `invert_denoms_rowwise_ext3_k{K}` at index `K - 1`.
    pub invert_denoms_rowwise_ext3: [CudaFunction; 8],

    // sumcheck.cubin
    pub sumcheck_round_ext3: CudaFunction,
    /// Sumcheck round with base-field interpolation nodes.
    pub sumcheck_round_ext3_int: CudaFunction,
    pub sum_partials_ext3: CudaFunction,
    // Fused zerocheck kernels used by `crate::argue_fused`.
    pub zc_grid01: CudaFunction,
    pub zc_bus_u: CudaFunction,
    pub zc_bus_u_store: CudaFunction,
    pub zc_fold2: CudaFunction,
    pub zc_bus_column: CudaFunction,
    pub zc_halve: CudaFunction,
    pub zc_round_gruen: CudaFunction,
    // GKR layer rounds used by `crate::gkr::GruenLayer`.
    pub gkr_eq_levels_ext3: CudaFunction,
    pub gkr_round_gruen: CudaFunction,
    pub gkr_gruen_finish: CudaFunction,
    // The same over an input layer kept without its padding
    // (`crate::gkr::DeviceFractionTree::from_truncated_input`).
    pub gkr_round_gruen_real: CudaFunction,
    pub gkr_gruen_finish_real: CudaFunction,
    // The GKR round kernels whose last block reduces the sums into a slot
    // (`crate::round_slot`).
    pub gkr_round_gruen_slot: CudaFunction,
    pub gkr_round_gruen_real_slot: CudaFunction,
    // A GKR step over two tree layers (`crate::gkr::Gruen2Layer`): the round
    // (whole layer, kept input layer, each with and without a slot), its
    // `H(0)` pass and its finish.
    pub gkr2_round: CudaFunction,
    pub gkr2_round_real: CudaFunction,
    pub gkr2_round_slot: CudaFunction,
    pub gkr2_round_real_slot: CudaFunction,
    /// `gkr2_ext3::mul` beside `ext3::mul`, for the raw-limb test.
    pub gkr2_ext3_mul_check: CudaFunction,
    pub gkr2_round_h0: CudaFunction,
    pub gkr2_round_h0_real: CudaFunction,
    pub gkr2_finish: CudaFunction,
    pub gkr2_finish_real: CudaFunction,
    // The input layer from the base columns (`crate::gkr::input_from_columns`).
    pub gkr_input_from_columns: CudaFunction,
    pub sumcheck_fold_ext3: CudaFunction,
    pub mle_fold_base_ext3: CudaFunction,
    pub eq_expand_level_ext3: CudaFunction,
    pub eq_seed_shares_ext3: CudaFunction,
    pub eq_expand_level_shares_ext3: CudaFunction,
    pub program_map_ext3: CudaFunction,
    pub factors_from_columns_ext3: CudaFunction,
    pub mle_lift_base_ext3: CudaFunction,
    pub add_scaled_ext3: CudaFunction,
    pub add_eq_tensor_ext3: CudaFunction,
    pub add_eq_tensor_base_ext3: CudaFunction,
    pub fill_ext3: CudaFunction,
    pub fraction_fold_ext3: CudaFunction,
    pub fraction_fold2_ext3: CudaFunction,
    pub gkr_input_fold2_from_columns: CudaFunction,
    pub fraction_fold_padded_ext3: CudaFunction,
    pub mle_fold_base_ext3_many: CudaFunction,
    pub eq_dot_base_ext3_many: CudaFunction,
    pub batched_column_ext3: CudaFunction,
    pub gather_factor_heads_ext3: CudaFunction,

    // whir_fold.cubin
    pub whir_fold_base_ext3: CudaFunction,
    pub whir_fold_ext3: CudaFunction,
    pub gather_cosets: CudaFunction,
    pub gather_cosets_strided: CudaFunction,
    pub whir_fold_k_base_ext3: CudaFunction,
    pub whir_fold_k_ext3: CudaFunction,
    pub whir_lean_colmap: CudaFunction,
    pub whir_lean_round: CudaFunction,
    pub whir_lean_materialize: CudaFunction,
    /// The lean rounds in tile form (`whir_open::TileSpec`): each column of
    /// tiles' slots and weights, the one pass over the message (a thread a
    /// tile, or a block a tile), a round over the slot tables, their fold,
    /// the bound tables written from them, and that write compared with the
    /// share form's.
    pub whir_tile_plan: CudaFunction,
    pub whir_tile_contract: CudaFunction,
    pub whir_tile_contract_wide: CudaFunction,
    pub whir_tile_round: CudaFunction,
    pub whir_tile_fold: CudaFunction,
    pub whir_tile_materialize: CudaFunction,
    pub whir_tile_materialize_check: CudaFunction,
    /// An interleaved ext3 array's limb as a plane, and back (a successor
    /// encoded from its bound message, `whir::encode_successor`).
    pub ext3_limb_gather: CudaFunction,
    pub ext3_limb_scatter: CudaFunction,

    // Twiddle caches keyed by log_n.
    fwd_twiddles: Mutex<Vec<Option<Arc<CudaSlice<u64>>>>>,
    inv_twiddles: Mutex<Vec<Option<Arc<CudaSlice<u64>>>>>,
}

/// The environment knob for the device default memory pool's release
/// threshold, in MiB: the bytes of freed stream-ordered memory the pool keeps
/// before handing memory back to the OS at the next sync. Unset means
/// [`DEFAULT_MEMPOOL_RELEASE_THRESHOLD_BYTES`]. The VRAM sampler runs set it
/// to `0`, so `total - free` reads the live working set and not the retained
/// pool.
pub const MEMPOOL_RELEASE_ENV: &str = "LAMBDA_VM_MEMPOOL_RELEASE_MB";

/// Retain every freed block (`u64::MAX`): a same-shape allocation skips the
/// driver and reuses the block, which is what the per-table pipeline's
/// repeated LDE/FRI buffers want.
///
/// Measured, not guessed (RTX 5090, 2^21 × 316 @ blowup 2, five commits,
/// in-process 1 kHz peak): retain-all
/// 1176.9 / 1057.9 / 1055.3 / 1056.2 / 1055.6 ms against release-0
/// 1178.5 / 1057.2 / 1077.5 / 1081.2 / 1079.3 ms — retention ≈2% faster once
/// the first commit has populated the pool — and a peak of 15.67 GiB under
/// both: a same-shape allocation reuses the retained block, so retention adds
/// nothing to the peak. For unequal shapes the stream-ordered allocator serves
/// a new request from the physical chunks it retains, and the release threshold
/// governs only what a sync hands back to the OS. The explicit release for a moment reuse cannot
/// serve is [`Backend::trim_mempool_to`]; the sampler runs set the knob to `0`
/// so `total - free` reads the live set rather than the pool.
pub const DEFAULT_MEMPOOL_RELEASE_THRESHOLD_BYTES: u64 = u64::MAX;

/// The effective release threshold in bytes: the knob when set and parseable,
/// the default otherwise. Read once per process; the prover's diagnostics
/// print it so every box log states the posture its run had.
pub fn mempool_release_threshold_bytes() -> u64 {
    static CACHED: OnceLock<u64> = OnceLock::new();
    *CACHED.get_or_init(|| {
        math::env_word::number::<u64>(MEMPOOL_RELEASE_ENV)
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(DEFAULT_MEMPOOL_RELEASE_THRESHOLD_BYTES)
    })
}

/// The device default memory pool, or `None` on a device/driver without
/// stream-ordered allocator support.
///
/// # Safety
///
/// `ctx` must be a live context; its device is queried directly.
unsafe fn default_mempool(ctx: &CudaContext) -> Option<cudarc::driver::sys::CUmemoryPool> {
    use cudarc::driver::sys;
    let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
    // SAFETY: the out-pointer is a valid stack slot; the device is the
    // context's own.
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool as *mut _, ctx.cu_device())
            .result()
            .ok()
            .map(|()| pool)
    }
}

/// Set the device default memory pool's release threshold
/// ([`mempool_release_threshold_bytes`]) so freed stream-ordered allocations
/// are kept for reuse instead of returned to the OS at each sync. Best-effort:
/// any failure leaves the driver default (release everything) untouched, and
/// the one-line report says so.
fn retain_default_mempool(ctx: &CudaContext) {
    use cudarc::driver::sys;
    let threshold = mempool_release_threshold_bytes();
    // SAFETY: raw CUDA driver calls on the just-created context's device; the
    // threshold is read as a u64 by the driver. Errors are swallowed.
    let set = unsafe {
        default_mempool(ctx).is_some_and(|pool| {
            sys::cuMemPoolSetAttribute(
                pool,
                sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                &threshold as *const u64 as *mut core::ffi::c_void,
            )
            .result()
            .is_ok()
        })
    };
    // One line per process, so the box log states the posture the run had.
    eprintln!(
        "[gpu] mempool release threshold: {}{}",
        match threshold {
            u64::MAX => "retain all freed blocks".to_string(),
            t => format!("{} MiB", t >> 20),
        },
        if set {
            ""
        } else {
            " (driver refused; the release-on-sync default stays)"
        }
    );
}

/// Device bytes held for as long as this lives. See [`Backend::reserve`].
///
/// ★ The count is atomic and the reservation is GROWABLE, because a chain
/// promises its room once and then discovers more of it: the tree a commitment
/// caches is not known when the codeword reserves, and it is shared through an
/// `Arc` by the time it is. Growing this rather than taking a second
/// reservation is what keeps ONE number answering "what does this chain hold" —
/// two accountings for one working set is a shape this codebase has paid for
/// before.
#[derive(Debug)]
pub struct DeviceReservation {
    bytes: AtomicU64,
    /// The backend whose ledger holds the bytes ([`CardId`]): a
    /// reservation grows, shrinks and is released there, whichever thread
    /// (in whichever role) does it.
    slot: CardId,
}

impl DeviceReservation {
    /// The backend slot whose ledger holds these bytes ([`CardId::index`]).
    pub fn slot_index(&self) -> usize {
        self.slot.index()
    }

    /// Bytes this reservation currently accounts for.
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    /// Promise `extra` more against the same budget, under this reservation.
    ///
    /// Returns false and changes nothing if the budget will not take it — the
    /// caller then does without whatever it wanted the bytes for, rather than
    /// holding memory the accounting cannot see.
    pub fn grow(&self, extra: u64) -> bool {
        let Ok(be) = self.slot.backend() else {
            return false;
        };
        if be.take_room(extra).is_err() {
            return false;
        }
        self.bytes.fetch_add(extra, Ordering::Relaxed);
        true
    }

    /// Give `given` of them back, when what they were promised for is dropped
    /// before the reservation is.
    pub fn shrink(&self, given: u64) {
        let held = self
            .bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                Some(held.saturating_sub(given))
            })
            .expect("update always succeeds");
        if let Ok(be) = self.slot.backend() {
            be.give_room(given.min(held));
        }
    }
}

impl Drop for DeviceReservation {
    fn drop(&mut self) {
        if let Ok(be) = self.slot.backend() {
            be.give_room(*self.bytes.get_mut());
        }
    }
}

/// Hands the device default memory pool's retained blocks back to the OS.
///
/// The pool keeps freed stream-ordered allocations forever by design (see
/// [`retain_default_mempool`]), which is what makes repeated allocations cheap
/// — and also what makes a *new* shape of allocation fail while the pool sits
/// on memory it is not using. Best-effort: a failure leaves things as they are.
fn trim_default_mempool() {
    let Ok(be) = backend() else { return };
    trim_mempool_of(be);
}

/// [`trim_default_mempool`] on `be`'s device.
fn trim_mempool_of(be: &Backend) {
    use cudarc::driver::sys;
    // SAFETY: raw driver calls. The device is the backend's, the out-pointer a
    // stack slot, and the target size is read as a u64. Errors are swallowed.
    unsafe {
        let dev = be.ctx.cu_device();
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        if sys::cuDeviceGetDefaultMemPool(&mut pool as *mut _, dev)
            .result()
            .is_err()
        {
            return;
        }
        let _ = sys::cuMemPoolTrimTo(pool, 0).result();
    }
}

/// Lands every stream's pending frees and hands the pool's retained blocks
/// back.
///
/// The frees are stream-ordered, so a buffer dropped on another stream is not
/// free until that stream reaches the drop — and the pool cannot return what
/// it has not been given yet. Draining the whole context first is what makes
/// the trim worth doing.
///
/// Public because a test that asks the driver how much memory this process has
/// taken needs the pool empty first, or it is measuring the pool's retention
/// instead of the caller's — see `a_group_holds_only_its_codewords_before_any_open`.
pub fn drain_and_trim() -> Result<()> {
    drain()?;
    trim_default_mempool();
    Ok(())
}

/// [`drain_and_trim`] without the trim: every stream of the context waited
/// for, so the pool's counts are settled, while the pool keeps the pages it
/// holds for the next allocations. Counted with the trims ([`trims`]) as a
/// context-wide wait.
pub fn drain_untrimmed() -> Result<()> {
    drain()
}

fn drain() -> Result<()> {
    TRIMS.fetch_add(1, Ordering::Relaxed);
    let be = backend()?;
    be.ctx.synchronize()?;
    Ok(())
}

/// [`drain_and_trim`] on an owner the caller already holds (a session's), not
/// on the thread's current role.
pub fn drain_and_trim_on(be: &Backend) -> Result<()> {
    TRIMS.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    owner_probe::note(be);
    be.ctx.synchronize()?;
    trim_mempool_of(be);
    Ok(())
}

/// Tests only: the owners this thread's owner-taking helpers worked on
/// ([`drain_and_trim_on`], `sumcheck::eq_expand_into_on`).
#[cfg(test)]
pub(crate) mod owner_probe {
    use std::cell::RefCell;

    thread_local! {
        static SEEN: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn note(be: &super::Backend) {
        SEEN.with(|s| s.borrow_mut().push(be.id.index()));
    }

    /// The owners noted since the last call, and clears them.
    pub(crate) fn take() -> Vec<usize> {
        SEEN.with(|s| std::mem::take(&mut *s.borrow_mut()))
    }
}

/// Calls to [`drain_and_trim`] this process has made. Each one waits for every
/// stream of the context, so work running on two threads at once stalls
/// together on it. Monotone: a reader brackets the span it cares about.
static TRIMS: AtomicU64 = AtomicU64::new(0);

/// [`TRIMS`]: the [`drain_and_trim`] calls so far.
pub fn trims() -> u64 {
    TRIMS.load(Ordering::Relaxed)
}

/// ★ Bytes the default memory pool has handed out and not taken back: `(now,
/// the most at any instant since the last [`reset_pool_high_water`])`.
///
/// Every allocation this crate makes is stream-ordered and comes from that
/// pool — cudarc allocates with `cuMemAllocAsync` whenever the device has
/// pools, which every card this runs on does — so the second number is the
/// PEAK of what the process held. That is what a working-set claim is tested
/// against: a reservation says what was promised, and `cuMemGetInfo` only what
/// is free at the instant it is asked. Drain first ([`drain_and_trim`]): a free
/// counts when its stream reaches it.
pub fn pool_used_bytes() -> Result<(u64, u64)> {
    use cudarc::driver::sys;
    let be = backend()?;
    let read = |attribute| -> Result<u64> {
        let mut value = 0u64;
        // SAFETY: raw driver calls on the backend's own device; the value is a
        // u64 stack slot, the type both attributes are documented to write.
        unsafe {
            let pool = default_mempool(&be.ctx).ok_or(cudarc::driver::DriverError(
                sys::CUresult::CUDA_ERROR_NOT_SUPPORTED,
            ))?;
            sys::cuMemPoolGetAttribute(
                pool,
                attribute,
                &mut value as *mut u64 as *mut core::ffi::c_void,
            )
            .result()?;
        }
        Ok(value)
    };
    Ok((
        read(sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
        read(sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
    ))
}

/// The default pool's bytes reserved from the device, `(now, high-water)`:
/// what the pool holds of the card, used or not.
pub fn pool_reserved_bytes() -> Result<(u64, u64)> {
    use cudarc::driver::sys;
    let be = backend()?;
    let read = |attribute| -> Result<u64> {
        let mut value = 0u64;
        // SAFETY: as in `pool_used_bytes`.
        unsafe {
            let pool = default_mempool(&be.ctx).ok_or(cudarc::driver::DriverError(
                sys::CUresult::CUDA_ERROR_NOT_SUPPORTED,
            ))?;
            sys::cuMemPoolGetAttribute(
                pool,
                attribute,
                &mut value as *mut u64 as *mut core::ffi::c_void,
            )
            .result()?;
        }
        Ok(value)
    };
    Ok((
        read(sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
        read(sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?,
    ))
}

/// Restarts [`pool_reserved_bytes`]'s high-water mark (as
/// [`reset_pool_high_water`] does the used one's).
pub fn reset_pool_reserved_high_water() -> Result<()> {
    use cudarc::driver::sys;
    let be = backend()?;
    let zero = 0u64;
    // SAFETY: as in `reset_pool_high_water`.
    unsafe {
        let pool = default_mempool(&be.ctx).ok_or(cudarc::driver::DriverError(
            sys::CUresult::CUDA_ERROR_NOT_SUPPORTED,
        ))?;
        sys::cuMemPoolSetAttribute(
            pool,
            sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
            &zero as *const u64 as *mut core::ffi::c_void,
        )
        .result()?;
    }
    Ok(())
}

/// Restarts [`pool_used_bytes`]'s high-water mark. The driver only resets it
/// to zero, and the next allocation raises it to what is then in use — so a
/// reader takes the larger of it and the `now` it read before the reset.
pub fn reset_pool_high_water() -> Result<()> {
    use cudarc::driver::sys;
    let be = backend()?;
    let zero = 0u64;
    // SAFETY: as in `pool_used_bytes`; zero is the one value the driver takes
    // for this attribute.
    unsafe {
        let pool = default_mempool(&be.ctx).ok_or(cudarc::driver::DriverError(
            sys::CUresult::CUDA_ERROR_NOT_SUPPORTED,
        ))?;
        sys::cuMemPoolSetAttribute(
            pool,
            sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
            &zero as *const u64 as *mut core::ffi::c_void,
        )
        .result()?;
    }
    Ok(())
}

/// Promises `bytes` against the budget for a caller whose structure outlives
/// the type that spends them.
pub fn reserve(bytes: u64) -> Option<DeviceReservation> {
    backend().ok()?.reserve(bytes)
}

/// [`reserve`] that never asks the retention for its spare bytes: a caller
/// beside another proof's work, whose cache it must not take, waits instead.
pub fn reserve_without_eviction(bytes: u64) -> Option<DeviceReservation> {
    backend().ok()?.reserve_with(bytes, false).ok()
}

/// Argue-surface device fallbacks: the reservation refusals in math-cuda's
/// `sumcheck`, `gkr` and `columns` (and the group upload's declined fill), and
/// the GKR tree's whole-tree promise in `multilinear::gpu`, counted where each
/// one's work moves to the host.
///
/// ⛔ WHY THIS EXISTS. Without this counter the only fallback number is
/// `multilinear::gpu::host_fallbacks()`, which has ONE caller — the COMMIT path
/// (`multilinear/src/whir_chain.rs`) — so every `host fallbacks 0` certifies
/// that no COMMITMENT fell back and says NOTHING about the per-table ARGUMENT.
/// That blind spot hides a retention that grows `be.reserved`: argue's
/// `reserve` then refuses and moves to the host UNCOUNTED, and the slot-level
/// reading looks like a clean win.
/// Read beside `host_fallbacks()`, this makes "the device did the work"
/// distinguishable from "it quietly did not" on the argue surface.
///
/// SCOPE, stated precisely, by function (line numbers go stale). TWELVE sites
/// count here, each where its work moves to the host:
/// - the ELEVEN in `crypto/math-cuda/src`: `sumcheck.rs` (×3), `gkr.rs` (×1),
///   `columns.rs` (×4), `card_rows.rs` (×2), `fill.rs` (×1): `DeviceColumns::upload`'s room, and
///   `DeviceColumns::upload_tables`' room, its staging promise for a packed or
///   records table, and its fill checks (a records table whose log the card
///   refused: the card declines the group and its readers take the host's
///   columns); the card-rows upload's table-store room, and its decline of a
///   group whose kernels or checks failed; `CardDecode::resident`'s room;
/// - the GKR tree's whole-tree promise in `multilinear::gpu`'s
///   `input_layer_tree_impl`, on the consume path only: the host then builds
///   the table's factors and fraction tree. `multilinear::gpu::gkr_tree_refusals`
///   counts it apart as well.
///
/// The other argue-side `reserve` calls in `multilinear::gpu` are NOT
/// fallbacks, and must never be counted here:
/// - `input_layer_tree_impl`'s carry (`reserve(eager)`) is SPECULATIVE: its
///   `None` picks the lazy tree, still on the device;
/// - a prefetch's (`input_layer_tree_deferred`) refusal only means no prefetch;
/// - `DeviceColumns::gather`'s room (a public-reading tree's small store) is
///   speculative too: its `None` takes the old path, which counts its own
///   refusal where its work moves to the host;
/// - `DeviceColumns::upload_store`'s room (a retired prepared stack's store)
///   moves nothing to the host: the reader copies twice on the card;
/// - a kept input layer's tree (`truncated_tree`, `LAMBDA_VM_ARGUE_INPUT_REAL`)
///   is also speculative: its `None` builds today's tree instead;
/// - `reserve_room`'s two callers keep the work on the device. `take_turn` opens
///   unpromised and counts its own refusals (`room_turn_refusals`); the group
///   commit's retention room makes the commit transient, so its leaf pass is
///   redone.
///
/// This is NOT the whole device surface: the commit path has its own counters
/// (`multilinear::gpu::host_fallbacks`, `commit_errors`). Putting a wrong site
/// into the very counter meant to end false numbers is the one thing to avoid.
static DEVICE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Argue-surface device fallbacks this process has taken — see
/// [`DEVICE_FALLBACKS`] for the enumerated sites and the scope it does not
/// cover. Read alongside `multilinear::gpu::host_fallbacks()` (the commit-side
/// count) for both surfaces.
pub fn device_fallbacks() -> u64 {
    DEVICE_FALLBACKS.load(Ordering::Relaxed)
}

/// Zero the process-wide counter. For a test that wants to assert a delta, and
/// for a harness that reads one prove's worth from a reused process.
pub fn reset_device_fallbacks() {
    DEVICE_FALLBACKS.store(0, Ordering::Relaxed);
}

/// Record one argue-side device fallback — bumped at each of the twelve sites
/// [`DEVICE_FALLBACKS`] enumerates, and nowhere else.
pub fn note_device_fallback() {
    DEVICE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// ★ The high-water mark of `be.reserved` — the PEAK simultaneous device
/// reservation this process reached, updated wherever the total rises
/// ([`Backend::reserve`] and [`DeviceReservation::grow`]).
///
/// This is the reservation quantity argue's `reserve` is checked against, which
/// the raw device trace cannot report: the raw peak includes the never-purge
/// pool's retained blocks and sits above the reservation budget, while THIS is
/// exactly what the budget gates. A control run reads argue's peak reservation
/// demand here; and while the evictable retention holds only spare bytes, this
/// stays below the budget by construction.
///
/// ★ The same peak over a WINDOW a caller opens and closes — one phase of one
/// proof — beside the whole-run one, which it never touches.
///
/// The whole-run number says how close the process came to the budget; it
/// cannot say WHEN. A change that moves one phase's reservations — giving a
/// group's room back across the argument, say — is tested by that phase's peak,
/// and a run's single maximum hides every phase but the largest.
///
/// Both peaks are a backend's own ([`LedgerPeaks`]): each card's ledger keeps
/// its own, and the functions below read this thread's backend's.
#[derive(Debug, Default)]
pub struct LedgerPeaks {
    /// The whole-run peak.
    reserved: AtomicU64,
    /// The peak since the window opened.
    window: AtomicU64,
}

impl LedgerPeaks {
    /// The ledger just rose to `now`: both peaks keep the larger.
    fn note(&self, now: u64) {
        self.reserved.fetch_max(now, Ordering::Relaxed);
        self.window.fetch_max(now, Ordering::Relaxed);
    }
}

/// The peak simultaneous device reservation this thread's backend reached
/// (0 without one) — see [`LedgerPeaks`].
pub fn reserved_high_water() -> u64 {
    backend().map_or(0, |be| be.peaks.reserved.load(Ordering::Relaxed))
}

/// Zero this thread's backend's reservation high-water. For a test asserting
/// a delta.
pub fn reset_reserved_high_water() {
    if let Ok(be) = backend() {
        be.peaks.reserved.store(0, Ordering::Relaxed);
    }
}

/// Opens a window on this thread's backend ([`LedgerPeaks`]): its peak starts at what is promised
/// NOW, not at zero, because the total only reports when it RISES — a phase
/// that reserved nothing peaked at whatever it inherited, and a window started
/// at zero would read that as nothing held at all.
///
/// One card's, like the whole-run peak: a window is one phase's only while
/// nothing else on that card reserves during it. A caller that overlaps other
/// work on the card must mark what it reads.
pub fn reset_window_high_water() {
    if let Ok(be) = backend() {
        be.peaks
            .window
            .store(be.reserved_bytes(), Ordering::Relaxed);
    }
}

/// The peak promised on this thread's backend since the last
/// [`reset_window_high_water`].
pub fn window_high_water() -> u64 {
    backend().map_or(0, |be| be.peaks.window.load(Ordering::Relaxed))
}

/// ★ THE RETENTION EVICTOR — the callback the WHIR leaf-layer retention installs
/// so the allocator can reclaim spare retained bytes UNDER PRESSURE, on a real
/// caller's behalf, without `device.rs` depending on `whir.rs`.
///
/// This is what makes the retention a PRIORITY scheme, not a byte race: it
/// holds only genuinely-spare bytes, and the instant a real caller (argue)
/// cannot get its reservation, the layers are given back. A plain `fn` pointer — Send + Sync, no allocation — installed once
/// via `OnceLock`; it takes a byte TARGET and returns how many it actually freed.
///
/// ⛔ CONTRACT the evictor MUST honour (see `whir::evict_retained_layers`): it
/// frees by dropping retained layers and calling `DeviceReservation::shrink`, and
/// it MUST NOT call `reserve` or `grow` — those would re-enter the allocator that
/// called it and deadlock.
///
/// The predicate selects which reservation owners can cover the deficit.
type RetentionEvictor = fn(u64, &dyn Fn(usize) -> bool) -> u64;
static EVICTOR: OnceLock<RetentionEvictor> = OnceLock::new();

/// Install the retention evictor. Idempotent — only the first install sticks.
pub fn set_retention_evictor(evictor: RetentionEvictor) {
    let _ = EVICTOR.set(evictor);
}

/// Ask the retention to give back at least `target` bytes from eligible owners;
/// returns how many it freed (0 if none is installed or nothing was
/// reclaimable).
fn try_evict_retained(target: u64, eligible: impl Fn(usize) -> bool) -> u64 {
    match EVICTOR.get() {
        Some(evict) => evict(target, &eligible),
        None => 0,
    }
}

/// Allocates on `stream`, and if the device says no, gives the pool's retained
/// blocks back and asks once more.
///
/// "Out of memory" from the stream-ordered allocator usually means the pool is
/// holding blocks of the wrong shape, not that the device is full — a second
/// prover on the same card is enough. It is worth one retry: a prove whose
/// tables are already on the device has nowhere to fall back to, so a failure
/// here is a failed proof.
///
/// # Safety
/// The caller must write every element before reading it, as with
/// `CudaStream::alloc`.
pub unsafe fn alloc_or_trim<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>> {
    // SAFETY: the caller's, forwarded.
    match unsafe { stream.alloc::<T>(len) } {
        Ok(slice) => Ok(slice),
        Err(_) => {
            drain_and_trim()?;
            // SAFETY: the caller's, forwarded.
            unsafe { stream.alloc::<T>(len) }
        }
    }
}

/// Uploads on `stream`, with the same one retry as [`alloc_or_trim`]: a copy
/// to the device allocates too, and the small ones are no less fatal for being
/// small.
pub fn htod_or_trim<T: cudarc::driver::DeviceRepr + Unpin>(
    stream: &Arc<CudaStream>,
    src: &[T],
) -> Result<CudaSlice<T>> {
    match stream.clone_htod(src) {
        Ok(slice) => Ok(slice),
        Err(_) => {
            drain_and_trim()?;
            stream.clone_htod(src)
        }
    }
}

/// The same, zeroed.
pub fn alloc_zeros_or_trim<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>> {
    match stream.alloc_zeros::<T>(len) {
        Ok(slice) => Ok(slice),
        Err(_) => {
            drain_and_trim()?;
            stream.alloc_zeros::<T>(len)
        }
    }
}

/// [`alloc_or_trim`] whose retry drains and trims `be`, the stream's owner,
/// whatever the thread's role.
///
/// # Safety
/// As [`alloc_or_trim`].
pub unsafe fn alloc_or_trim_on<T: cudarc::driver::DeviceRepr>(
    be: &Backend,
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>> {
    // SAFETY: the caller's, forwarded.
    match unsafe { stream.alloc::<T>(len) } {
        Ok(slice) => Ok(slice),
        Err(_) => {
            drain_and_trim_on(be)?;
            // SAFETY: the caller's, forwarded.
            unsafe { stream.alloc::<T>(len) }
        }
    }
}

/// [`htod_or_trim`] whose retry drains and trims `be`, the stream's owner.
pub fn htod_or_trim_on<T: cudarc::driver::DeviceRepr + Unpin>(
    be: &Backend,
    stream: &Arc<CudaStream>,
    src: &[T],
) -> Result<CudaSlice<T>> {
    match stream.clone_htod(src) {
        Ok(slice) => Ok(slice),
        Err(_) => {
            drain_and_trim_on(be)?;
            stream.clone_htod(src)
        }
    }
}

/// [`alloc_zeros_or_trim`] whose retry drains and trims `be`, the stream's
/// owner.
pub fn alloc_zeros_or_trim_on<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    be: &Backend,
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>> {
    match stream.alloc_zeros::<T>(len) {
        Ok(slice) => Ok(slice),
        Err(_) => {
            drain_and_trim_on(be)?;
            stream.alloc_zeros::<T>(len)
        }
    }
}

/// Device VRAM budget in bytes for table session admission control.
///
/// LAMBDA_VM_VRAM_BUDGET_MB overrides it (used to force the throttle in tests).
/// Otherwise it is 80% of total device memory, leaving headroom for the
/// context, module code, and retained pool blocks. Returns u64::MAX on any
/// query failure, which disables budgeting (chunks fall back to the core bound
/// size alone).
fn detect_vram_budget_bytes(ctx: &CudaContext) -> u64 {
    if let Some(mb) = math::env_word::number::<u64>("LAMBDA_VM_VRAM_BUDGET_MB") {
        return mb.saturating_mul(1024 * 1024);
    }
    use cudarc::driver::sys;
    // SAFETY: raw driver query writing into two stack slots. The caller's
    // context is already current (it was just created in `init`). Any error
    // falls through to the budgeting-disabled sentinel.
    unsafe {
        let _ = ctx;
        let mut free: usize = 0;
        let mut total: usize = 0;
        if sys::cuMemGetInfo_v2(&mut free as *mut usize, &mut total as *mut usize)
            .result()
            .is_err()
        {
            return u64::MAX;
        }
        // 80% of total, computed to avoid intermediate overflow.
        (total as u64) / 5 * 4
    }
}

fn charge(
    held: &AtomicU64,
    limit: &AtomicU64,
    bytes: u64,
) -> std::result::Result<u64, AdmissionMiss> {
    let mut current = held.load(Ordering::Relaxed);
    loop {
        let max = limit.load(Ordering::Relaxed);
        let free = max.saturating_sub(current);
        let next = current.checked_add(bytes).ok_or(AdmissionMiss {
            missing: u64::MAX,
            free,
        })?;
        if next > max {
            return Err(AdmissionMiss {
                missing: next - max,
                free,
            });
        }
        match held.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(next),
            Err(seen) => current = seen,
        }
    }
}

#[derive(Clone, Copy)]
struct AdmissionMiss {
    missing: u64,
    free: u64,
}

enum RoomDeficit {
    Backend(AdmissionMiss),
    Physical(AdmissionMiss),
}

impl Backend {
    /// The backend of the card at `ordinal`: its own context (the device's
    /// primary one), stream pools, staging, event pool, twiddle cache and
    /// ledger.
    fn init_on(id: CardId, ordinal: usize, physical: Arc<PhysicalLedger>) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)?;
        // cudarc's default per-slice CudaEvent tracking adds two driver calls
        // per alloc and serialises under the context lock. Cross-stream
        // read-after-write on shared handles is ordered explicitly instead:
        // producers either host-synchronise before the handle escapes (trace
        // snapshot, resident LogUp aux) or attach a `ready` PooledEvent that
        // every consumer awaits via `wait_ready_on` (the R1 LDE handles).
        // Any new cross-stream consumer MUST follow one of those two
        // patterns; with that upheld the tracking is pure overhead.
        unsafe { ctx.disable_event_tracking() };

        // Retain freed device memory in the stream ordered pool for reuse.
        //
        // cudarc routes CudaStream::alloc* through cuMemAllocAsync, drawing from
        // the device default memory pool. Its release threshold defaults to 0,
        // so every freed buffer goes back to the OS at the next sync and the
        // prover's large LDE/FRI buffers are rebuilt from scratch each op.
        // Raising the threshold keeps freed blocks in the pool so a same size
        // allocation skips a real driver allocation. Best effort: on any error
        // we keep the current behaviour.
        retain_default_mempool(&ctx);

        let arith = ctx.load_module(Ptx::from_binary(ARITH_CUBIN.to_vec()))?;
        let ntt = ctx.load_module(Ptx::from_binary(NTT_CUBIN.to_vec()))?;
        let ntt_cm = ctx.load_module(Ptx::from_binary(NTT_CM_CUBIN.to_vec()))?;
        let keccak = ctx.load_module(Ptx::from_binary(KECCAK_CUBIN.to_vec()))?;
        let bary = ctx.load_module(Ptx::from_binary(BARY_CUBIN.to_vec()))?;
        let deep = ctx.load_module(Ptx::from_binary(DEEP_CUBIN.to_vec()))?;
        let fri = ctx.load_module(Ptx::from_binary(FRI_CUBIN.to_vec()))?;
        let inverse = ctx.load_module(Ptx::from_binary(INVERSE_CUBIN.to_vec()))?;
        let blake3 = ctx.load_module(Ptx::from_binary(BLAKE3_CUBIN.to_vec()))?;
        let sumcheck = ctx.load_module(Ptx::from_binary(SUMCHECK_CUBIN.to_vec()))?;
        let whir_fold = ctx.load_module(Ptx::from_binary(WHIR_FOLD_CUBIN.to_vec()))?;

        // The stream classes (`LAMBDA_VM_STREAM_CLASSES`): off, every stream as
        // it always was; `priority` (the default), a background pool beside
        // the pool, the pool at the device's greatest priority and the
        // background at its least.
        let classes = crate::stream_class::setting();
        let (foreground_priority, background_priority) = match classes {
            crate::stream_class::StreamClasses::Priority => {
                ctx.bind_to_thread()?;
                let (least, greatest) = cudarc::driver::result::stream::get_priority_range()?;
                (Some(greatest), Some(least))
            }
            crate::stream_class::StreamClasses::Off => (None, None),
        };
        let make_stream = |priority: Option<i32>| match priority {
            Some(p) => ctx.new_stream_with_priority(p),
            None => ctx.new_stream(),
        };
        let mut streams = Vec::with_capacity(STREAM_POOL_SIZE);
        for _ in 0..STREAM_POOL_SIZE {
            streams.push(make_stream(foreground_priority)?);
        }
        let mut background = Vec::new();
        if classes.split() {
            for _ in 0..crate::stream_class::BACKGROUND_STREAMS {
                background.push(make_stream(background_priority)?);
            }
            eprintln!(
                "[gpu] stream classes: {classes:?} · {STREAM_POOL_SIZE} streams at priority {} · {} background streams at priority {}",
                foreground_priority.unwrap_or(0),
                background.len(),
                background_priority.unwrap_or(0),
            );
        }
        // One slot per rayon worker. `current_thread_index()` returns
        // `0..current_num_threads()`, and non-rayon callers (None) map to slot 0,
        // so this many slots covers every caller.
        //
        // `current_num_threads()` returns the default-pool size (the cpu count)
        // when no custom pool is in use. Stable across the backend's lifetime
        // since rayon's pool is fixed at first use.
        let n_slots = rayon::current_num_threads().max(1);
        // Pre-create each slot's reusable event here, off the prove's critical
        // path — a mid-prove cuEventCreate convoys the driver lock (~30 ms
        // measured under load vs ~µs at init).
        let make_pool = || -> Result<Vec<Mutex<PinnedStaging>>> {
            let mut pool = Vec::with_capacity(n_slots);
            for _ in 0..n_slots {
                let mut slot = PinnedStaging::empty();
                slot.event = Some(ctx.new_event(None)?);
                pool.push(Mutex::new(slot));
            }
            Ok(pool)
        };
        let pinned_staging = make_pool()?;
        let pinned_hashes = make_pool()?;
        // Pre-create the handle-readiness event pool (see `take_event`): one
        // event per device-resident handle a prove can have alive; creation
        // here is ~µs each, mid-prove it convoys the driver lock.
        let event_pool = {
            let mut pool = Vec::with_capacity(512);
            for _ in 0..512 {
                pool.push(ctx.new_event(None)?);
            }
            Mutex::new(pool)
        };
        // Separate "utility" stream for twiddle uploads and other bookkeeping;
        // not part of the pool that callers rotate through.
        let util_stream = make_stream(foreground_priority)?;

        // Cache is indexed by log_n. Valid range is [0, TWO_ADICITY] since
        // Goldilocks has roots of unity for orders 2^0..=2^TWO_ADICITY only.
        // Length = TWO_ADICITY + 1 to allow indexing at log_n = TWO_ADICITY.
        let max_log = GoldilocksField::TWO_ADICITY as usize + 1;

        let vram_budget_bytes = detect_vram_budget_bytes(&ctx);

        Ok(Self {
            vector_add_u64: arith.load_function("vector_add_u64")?,
            widen_narrow_row_major: arith.load_function("widen_narrow_row_major")?,
            widen_narrow_col_major: arith.load_function("widen_narrow_col_major")?,
            column_max_col_major: arith.load_function("column_max_col_major")?,
            pack_col_major: arith.load_function("pack_col_major")?,
            gl_add: arith.load_function("gl_add_kernel")?,
            gl_sub: arith.load_function("gl_sub_kernel")?,
            gl_mul: arith.load_function("gl_mul_kernel")?,
            gl_neg: arith.load_function("gl_neg_kernel")?,
            ext3_mul: arith.load_function("ext3_mul_kernel")?,
            extension_square: arith.load_function("extension_square_kernel")?,
            ext3_add: arith.load_function("ext3_add_kernel")?,
            ext3_sub: arith.load_function("ext3_sub_kernel")?,
            bit_reverse_permute: ntt.load_function("bit_reverse_permute")?,
            lift_spread: ntt.load_function("lift_spread")?,
            mobius_level: ntt.load_function("mobius_level")?,
            mobius_low_levels: ntt.load_function("mobius_low_levels")?,
            mobius_tile: ntt.load_function("mobius_tile")?,
            mobius_wide_low: ntt.load_function("mobius_wide_low")?,
            mobius_wide_tile: ntt.load_function("mobius_wide_tile")?,
            ntt_dit_level: ntt.load_function("ntt_dit_level")?,
            ntt_dit_8_levels: ntt.load_function("ntt_dit_8_levels")?,
            ntt_dit_tile: ntt.load_function("ntt_dit_tile")?,
            pointwise_mul: ntt.load_function("pointwise_mul")?,
            scalar_mul: ntt.load_function("scalar_mul")?,
            bit_reverse_permute_batched: ntt.load_function("bit_reverse_permute_batched")?,
            ntt_dit_level_batched: ntt.load_function("ntt_dit_level_batched")?,
            ntt_dit_8_levels_batched: ntt.load_function("ntt_dit_8_levels_batched")?,
            pointwise_mul_batched: ntt.load_function("pointwise_mul_batched")?,
            scalar_mul_batched: ntt.load_function("scalar_mul_batched")?,
            bit_reverse_row_major: ntt.load_function("bit_reverse_row_major")?,
            ntt_dit_level_row_major: ntt.load_function("ntt_dit_level_row_major")?,
            ntt_dit_8_levels_row_major: ntt.load_function("ntt_dit_8_levels_row_major")?,
            pointwise_mul_row_major: ntt.load_function("pointwise_mul_row_major")?,
            matrix_transpose_strided: ntt.load_function("matrix_transpose_strided")?,
            ntt_cm_dit: [
                ntt_cm.load_function("ntt_cm_dit_k4")?,
                ntt_cm.load_function("ntt_cm_dit_k5")?,
                ntt_cm.load_function("ntt_cm_dit_k6")?,
                ntt_cm.load_function("ntt_cm_dit_k7")?,
                ntt_cm.load_function("ntt_cm_dit_k8")?,
            ],
            ntt_cm_dif: [
                ntt_cm.load_function("ntt_cm_dif_k4")?,
                ntt_cm.load_function("ntt_cm_dif_k5")?,
                ntt_cm.load_function("ntt_cm_dif_k6")?,
                ntt_cm.load_function("ntt_cm_dif_k7")?,
                ntt_cm.load_function("ntt_cm_dif_k8")?,
            ],
            ntt_cm_dit_wide: [
                ntt_cm.load_function("ntt_cm_dit_k9")?,
                ntt_cm.load_function("ntt_cm_dit_k10")?,
            ],
            ntt_cm_parts: [
                ntt_cm.load_function("ntt_cm_parts_k6")?,
                ntt_cm.load_function("ntt_cm_parts_k7")?,
                ntt_cm.load_function("ntt_cm_parts_k8")?,
                ntt_cm.load_function("ntt_cm_parts_k9")?,
                ntt_cm.load_function("ntt_cm_parts_k10")?,
            ],
            ntt_cm_mobius: [
                ntt_cm.load_function("ntt_cm_mobius_k6")?,
                ntt_cm.load_function("ntt_cm_mobius_k7")?,
                ntt_cm.load_function("ntt_cm_mobius_k8")?,
                ntt_cm.load_function("ntt_cm_mobius_k9")?,
                ntt_cm.load_function("ntt_cm_mobius_k10")?,
            ],
            keccak256_leaves_base_row_major_row_pair: keccak
                .load_function("keccak256_leaves_base_row_major_row_pair")?,
            keccak256_leaves_base_row_major_row_pair_range: keccak
                .load_function("keccak256_leaves_base_row_major_row_pair_range")?,
            keccak256_leaves_base_row_major_row_range: keccak
                .load_function("keccak256_leaves_base_row_major_row_range")?,
            keccak256_leaves_base_batched: keccak.load_function("keccak256_leaves_base_batched")?,
            keccak256_leaves_base_coset: keccak.load_function("keccak256_leaves_base_coset")?,
            keccak256_leaves_ext3_coset: keccak.load_function("keccak256_leaves_ext3_coset")?,
            keccak256_leaves_base_row_pair_batched: keccak
                .load_function("keccak256_leaves_base_row_pair_batched")?,
            keccak256_leaves_ext3_batched: keccak.load_function("keccak256_leaves_ext3_batched")?,
            grind_search: keccak.load_function("grind_search")?,
            keccak_comp_poly_leaves_ext3: keccak.load_function("keccak_comp_poly_leaves_ext3")?,
            keccak_fri_leaves_ext3: keccak.load_function("keccak_fri_leaves_ext3")?,
            keccak_fri_group_leaves_ext3: keccak.load_function("keccak_fri_group_leaves_ext3")?,
            keccak_merkle_level: keccak.load_function("keccak_merkle_level")?,
            keccak_merkle_tail: keccak.load_function("keccak_merkle_tail")?,
            merkle_gather_paths: keccak.load_function("merkle_gather_paths")?,
            blake3_leaves_base_row_major_row_pair: blake3
                .load_function("blake3_leaves_base_row_major_row_pair")?,
            blake3_leaves_base_row_major_row_pair_range: blake3
                .load_function("blake3_leaves_base_row_major_row_pair_range")?,
            blake3_leaves_base_row_major_row_range: blake3
                .load_function("blake3_leaves_base_row_major_row_range")?,
            blake3_leaves_base_batched: blake3.load_function("blake3_leaves_base_batched")?,
            blake3_leaves_base_row_pair_batched: blake3
                .load_function("blake3_leaves_base_row_pair_batched")?,
            blake3_leaves_ext3_batched: blake3.load_function("blake3_leaves_ext3_batched")?,
            blake3_comp_poly_leaves_ext3: blake3.load_function("blake3_comp_poly_leaves_ext3")?,
            blake3_fri_leaves_ext3: blake3.load_function("blake3_fri_leaves_ext3")?,
            blake3_fri_group_leaves_ext3: blake3.load_function("blake3_fri_group_leaves_ext3")?,
            blake3_merkle_level: blake3.load_function("blake3_merkle_level")?,
            blake3_merkle_tail: blake3.load_function("blake3_merkle_tail")?,
            blake3_compress_probe: blake3.load_function("blake3_compress_probe")?,
            blake3_rounds_probe: blake3.load_function("blake3_rounds_probe")?,
            blake3_serialize_felts_probe: blake3.load_function("blake3_serialize_felts_probe")?,
            blake3_blocks_of_felts_probe: blake3.load_function("blake3_blocks_of_felts_probe")?,
            blake3_chain_probe: blake3.load_function("blake3_chain_probe")?,

            barycentric_base_batched: bary.load_function("barycentric_base_batched")?,
            barycentric_ext3_batched: bary.load_function("barycentric_ext3_batched")?,
            barycentric_base_batched_strided: bary
                .load_function("barycentric_base_batched_strided")?,
            barycentric_ext3_batched_strided: bary
                .load_function("barycentric_ext3_batched_strided")?,
            barycentric_base_strided_multi: bary.load_function("barycentric_base_strided_multi")?,
            barycentric_ext3_strided_multi: bary.load_function("barycentric_ext3_strided_multi")?,
            barycentric_combine_partials: bary.load_function("barycentric_combine_partials")?,
            gather_rows_base: bary.load_function("gather_rows_base")?,
            gather_rows_ext3: bary.load_function("gather_rows_ext3")?,
            deep_composition_ext3_row: deep.load_function("deep_composition_ext3_row")?,
            bit_reverse_ext3_kernel: deep.load_function("bit_reverse_ext3_interleaved")?,
            deep_composition_ext3_hoisted: [
                deep.load_function("deep_composition_ext3_hoisted_m1")?,
                deep.load_function("deep_composition_ext3_hoisted_m2")?,
                deep.load_function("deep_composition_ext3_hoisted_m3")?,
                deep.load_function("deep_composition_ext3_hoisted_m4")?,
            ],
            fri_fold_ext3: fri.load_function("fri_fold_ext3")?,
            gather_ext3_at: fri.load_function("gather_ext3_at")?,
            fri_update_twiddles: fri.load_function("fri_update_twiddles")?,
            compute_denoms_ext3: inverse.load_function("compute_denoms_ext3")?,
            block_inclusive_scan_fwd_ext3: inverse
                .load_function("block_inclusive_scan_fwd_ext3")?,
            apply_block_offsets_fwd_ext3: inverse.load_function("apply_block_offsets_fwd_ext3")?,
            block_inclusive_scan_rev_ext3: inverse
                .load_function("block_inclusive_scan_rev_ext3")?,
            apply_block_offsets_rev_ext3: inverse.load_function("apply_block_offsets_rev_ext3")?,
            batch_inverse_combine_ext3: inverse.load_function("batch_inverse_combine_ext3")?,
            invert_total_ext3: inverse.load_function("invert_total_ext3")?,
            invert_denoms_rowwise_ext3: [
                inverse.load_function("invert_denoms_rowwise_ext3_k1")?,
                inverse.load_function("invert_denoms_rowwise_ext3_k2")?,
                inverse.load_function("invert_denoms_rowwise_ext3_k3")?,
                inverse.load_function("invert_denoms_rowwise_ext3_k4")?,
                inverse.load_function("invert_denoms_rowwise_ext3_k5")?,
                inverse.load_function("invert_denoms_rowwise_ext3_k6")?,
                inverse.load_function("invert_denoms_rowwise_ext3_k7")?,
                inverse.load_function("invert_denoms_rowwise_ext3_k8")?,
            ],
            whir_fold_base_ext3: whir_fold.load_function("whir_fold_base_ext3")?,
            whir_fold_ext3: whir_fold.load_function("whir_fold_ext3")?,
            gather_cosets: whir_fold.load_function("gather_cosets")?,
            gather_cosets_strided: whir_fold.load_function("gather_cosets_strided")?,
            whir_fold_k_base_ext3: whir_fold.load_function("whir_fold_k_base_ext3")?,
            whir_fold_k_ext3: whir_fold.load_function("whir_fold_k_ext3")?,
            whir_lean_colmap: whir_fold.load_function("whir_lean_colmap")?,
            whir_lean_round: whir_fold.load_function("whir_lean_round")?,
            whir_lean_materialize: whir_fold.load_function("whir_lean_materialize")?,
            whir_tile_plan: whir_fold.load_function("whir_tile_plan")?,
            whir_tile_contract: whir_fold.load_function("whir_tile_contract")?,
            whir_tile_contract_wide: whir_fold.load_function("whir_tile_contract_wide")?,
            whir_tile_round: whir_fold.load_function("whir_tile_round")?,
            whir_tile_fold: whir_fold.load_function("whir_tile_fold")?,
            whir_tile_materialize: whir_fold.load_function("whir_tile_materialize")?,
            whir_tile_materialize_check: whir_fold.load_function("whir_tile_materialize_check")?,
            ext3_limb_gather: whir_fold.load_function("ext3_limb_gather")?,
            ext3_limb_scatter: whir_fold.load_function("ext3_limb_scatter")?,
            sumcheck_round_ext3: sumcheck.load_function("sumcheck_round_ext3")?,
            sumcheck_round_ext3_int: sumcheck.load_function("sumcheck_round_ext3_int")?,
            sum_partials_ext3: sumcheck.load_function("sum_partials_ext3")?,
            zc_grid01: sumcheck.load_function("zc_grid01")?,
            zc_bus_u: sumcheck.load_function("zc_bus_u")?,
            zc_bus_u_store: sumcheck.load_function("zc_bus_u_store")?,
            zc_fold2: sumcheck.load_function("zc_fold2")?,
            zc_bus_column: sumcheck.load_function("zc_bus_column")?,
            zc_halve: sumcheck.load_function("zc_halve")?,
            zc_round_gruen: sumcheck.load_function("zc_round_gruen")?,
            gkr_eq_levels_ext3: sumcheck.load_function("gkr_eq_levels_ext3")?,
            gkr_round_gruen: sumcheck.load_function("gkr_round_gruen")?,
            gkr_gruen_finish: sumcheck.load_function("gkr_gruen_finish")?,
            gkr_round_gruen_real: sumcheck.load_function("gkr_round_gruen_real")?,
            gkr_gruen_finish_real: sumcheck.load_function("gkr_gruen_finish_real")?,
            gkr_round_gruen_slot: sumcheck.load_function("gkr_round_gruen_slot")?,
            gkr_round_gruen_real_slot: sumcheck.load_function("gkr_round_gruen_real_slot")?,
            gkr2_round: sumcheck.load_function("gkr2_round")?,
            gkr2_round_real: sumcheck.load_function("gkr2_round_real")?,
            gkr2_round_slot: sumcheck.load_function("gkr2_round_slot")?,
            gkr2_round_real_slot: sumcheck.load_function("gkr2_round_real_slot")?,
            gkr2_ext3_mul_check: sumcheck.load_function("gkr2_ext3_mul_check")?,
            gkr2_round_h0: sumcheck.load_function("gkr2_round_h0")?,
            gkr2_round_h0_real: sumcheck.load_function("gkr2_round_h0_real")?,
            gkr2_finish: sumcheck.load_function("gkr2_finish")?,
            gkr2_finish_real: sumcheck.load_function("gkr2_finish_real")?,
            gkr_input_from_columns: sumcheck.load_function("gkr_input_from_columns")?,
            sumcheck_fold_ext3: sumcheck.load_function("sumcheck_fold_ext3")?,
            mle_fold_base_ext3: sumcheck.load_function("mle_fold_base_ext3")?,
            eq_expand_level_ext3: sumcheck.load_function("eq_expand_level_ext3")?,
            eq_seed_shares_ext3: sumcheck.load_function("eq_seed_shares_ext3")?,
            eq_expand_level_shares_ext3: sumcheck.load_function("eq_expand_level_shares_ext3")?,
            program_map_ext3: sumcheck.load_function("program_map_ext3")?,
            factors_from_columns_ext3: sumcheck.load_function("factors_from_columns_ext3")?,
            mle_lift_base_ext3: sumcheck.load_function("mle_lift_base_ext3")?,
            add_scaled_ext3: sumcheck.load_function("add_scaled_ext3")?,
            add_eq_tensor_ext3: sumcheck.load_function("add_eq_tensor_ext3")?,
            add_eq_tensor_base_ext3: sumcheck.load_function("add_eq_tensor_base_ext3")?,
            fill_ext3: sumcheck.load_function("fill_ext3")?,
            fraction_fold_ext3: sumcheck.load_function("fraction_fold_ext3")?,
            fraction_fold2_ext3: sumcheck.load_function("fraction_fold2_ext3")?,
            gkr_input_fold2_from_columns: sumcheck.load_function("gkr_input_fold2_from_columns")?,
            fraction_fold_padded_ext3: sumcheck.load_function("fraction_fold_padded_ext3")?,
            mle_fold_base_ext3_many: sumcheck.load_function("mle_fold_base_ext3_many")?,
            eq_dot_base_ext3_many: sumcheck.load_function("eq_dot_base_ext3_many")?,
            batched_column_ext3: sumcheck.load_function("batched_column_ext3")?,
            gather_factor_heads_ext3: sumcheck.load_function("gather_factor_heads_ext3")?,
            fwd_twiddles: Mutex::new(vec![None; max_log]),
            inv_twiddles: Mutex::new(vec![None; max_log]),
            ctx,
            id,
            physical,
            streams: crate::stream_class::StreamPools::new(streams, background),
            pinned_staging,
            pinned_hashes,
            staging_pairs: StagingPool::default(),
            event_pool,
            util_stream,
            vram_budget_bytes: AtomicU64::new(vram_budget_bytes),
            reserved: AtomicU64::new(0),
            peaks: LedgerPeaks::default(),
        })
        .and_then(|be: Self| {
            // Set up once per function, so once per card: the wide Möbius
            // tile's dynamic shared memory above the 48 KiB default. A failure
            // fails this backend's start (for the second card: no second
            // backend, its work stays on card 0).
            be.ctx.bind_to_thread()?;
            be.mobius_wide_tile.set_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                crate::whir::MOBIUS_WIDE_TILE_BYTES as i32,
            )?;
            Ok(be)
        })
    }

    /// VRAM budget in bytes for admission control. `u64::MAX`
    /// when budgeting is disabled (query failed). See the field docs.
    pub fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes.load(Ordering::Relaxed)
    }

    /// Moves the budget to `bytes` and returns the one it replaces. Promises
    /// already made stay made; only later ones are checked against the new
    /// budget. For a phase that knows its own card room better than the
    /// detected default (the recursion levels after the base), which puts the
    /// old budget back when it ends.
    pub fn set_vram_budget_bytes(&self, bytes: u64) -> u64 {
        self.vram_budget_bytes.swap(bytes, Ordering::Relaxed)
    }

    /// Temporarily move a shared physical ceiling. A unique backend is
    /// governed by its own budget. Returns the previous shared ceiling.
    pub fn set_alias_budget(&self, bytes: u64) -> Option<u64> {
        let old = self.physical.limit.load(Ordering::Relaxed);
        (old != u64::MAX).then(|| self.physical.limit.swap(bytes, Ordering::Relaxed))
    }

    /// Live `(free, total)` device memory in bytes, for diagnostics — the
    /// admission gates never read it (they must answer the same at R1 and at
    /// R4). `None` when the query fails.
    pub fn device_mem_info(&self) -> Option<(u64, u64)> {
        self.ctx
            .mem_get_info()
            .ok()
            .map(|(free, total)| (free as u64, total as u64))
    }

    /// Hand the default memory pool's unused reserved memory back to the OS,
    /// keeping at most `keep_bytes` (`cuMemPoolTrimTo`). Under the retained
    /// posture ([`mempool_release_threshold_bytes`]) a sync never releases;
    /// this is the explicit release for the moments reuse cannot serve — a
    /// differently-shaped table after a large one, or a sampler that must read
    /// the live working set. Best effort: `false` when the pool cannot be
    /// queried or the trim fails.
    pub fn trim_mempool_to(&self, keep_bytes: u64) -> bool {
        use cudarc::driver::sys;
        // SAFETY: raw driver calls on this backend's live context; the trim
        // takes a plain byte count.
        unsafe {
            default_mempool(&self.ctx).is_some_and(|pool| {
                sys::cuMemPoolTrimTo(pool, keep_bytes as usize)
                    .result()
                    .is_ok()
            })
        }
    }

    /// Bytes the device reports free, right now.
    ///
    /// The driver's own accounting rather than this module's: [`reserve`]
    /// counts what callers PROMISED, which is silent about anything allocated
    /// without a reservation. A test that wants to know whether a structure is
    /// holding device memory it never declared has to ask the device, and this
    /// is how — see `a_group_holds_only_its_codewords_before_any_open`.
    ///
    /// ⚠ The stream-ordered pool retains freed blocks, so this falls as memory
    /// is used and does not always rise as it is released. It answers "how
    /// much has this process taken from the device", not "how much is live",
    /// which is the question a retention test is asking.
    pub fn free_vram_bytes(&self) -> Result<u64> {
        use cudarc::driver::sys;
        self.ctx.bind_to_thread()?;
        // SAFETY: a raw driver query writing into two stack slots, with the
        // context bound to this thread on the line above.
        unsafe {
            let mut free: usize = 0;
            let mut total: usize = 0;
            sys::cuMemGetInfo_v2(&mut free as *mut usize, &mut total as *mut usize).result()?;
            Ok(free as u64)
        }
    }

    /// Promises `bytes` of the device to something about to be built there, or
    /// refuses.
    ///
    /// Asking the driver how much is free does not answer this: two callers
    /// can both be told yes and both be right at the moment they ask. What a
    /// structure needs is that the room stays its own until it is done — a
    /// codeword that is admitted and then cannot fold has nowhere to go, since
    /// there is no copy on the host by then.
    ///
    /// Refusing is cheap wherever it is asked, because everything that asks
    /// has a host path. The budget binds only when several proofs share a
    /// card: one of them is enough to fill it.
    pub fn reserve(&self, bytes: u64) -> Option<DeviceReservation> {
        self.try_reserve(bytes).ok()
    }

    /// Like [`Self::reserve`], with the ledger bytes free at the refusal.
    pub fn try_reserve(&self, bytes: u64) -> std::result::Result<DeviceReservation, u64> {
        self.reserve_with(bytes, true)
    }

    /// [`Self::reserve`], asking the retention for spare bytes on a miss only
    /// when `evict`.
    fn reserve_with(&self, bytes: u64, evict: bool) -> std::result::Result<DeviceReservation, u64> {
        let mut room = self.take_room(bytes);
        if evict
            && let Err(RoomDeficit::Backend(blocked)) = room
            && try_evict_retained(blocked.missing, |owner| owner == self.id.index()) != 0
        {
            room = self.take_room(bytes);
        }
        if evict
            && let Err(RoomDeficit::Physical(blocked)) = room
            && try_evict_retained(blocked.missing, |owner| {
                card_set()
                    .started(owner)
                    .is_some_and(|backend| Arc::ptr_eq(&backend.physical, &self.physical))
            }) != 0
        {
            room = self.take_room(bytes);
        }
        room.map_err(|miss| match miss {
            RoomDeficit::Backend(blocked) | RoomDeficit::Physical(blocked) => blocked.free,
        })?;
        Ok(DeviceReservation {
            bytes: AtomicU64::new(bytes),
            slot: self.id,
        })
    }

    fn take_room(&self, bytes: u64) -> std::result::Result<(), RoomDeficit> {
        // Check both the backend's share and the physical GPU's ceiling.
        let total =
            charge(&self.reserved, &self.vram_budget_bytes, bytes).map_err(RoomDeficit::Backend)?;
        if self.physical.shared
            && let Err(deficit) = charge(&self.physical.reserved, &self.physical.limit, bytes)
        {
            self.reserved.fetch_sub(bytes, Ordering::Relaxed);
            return Err(RoomDeficit::Physical(deficit));
        }
        self.peaks.note(total);
        Ok(())
    }

    fn give_room(&self, bytes: u64) {
        if self.physical.shared {
            self.physical.reserved.fetch_sub(bytes, Ordering::Relaxed);
        }
        self.reserved.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Bytes promised across every live reservation — what `reserve` checks
    /// the budget against. Exposed so a test can assert the number rather than
    /// assert that nothing crashed.
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved.load(Ordering::Relaxed)
    }

    /// Round-robin over the stream pool. Concurrent callers get different
    /// streams so their kernel launches overlap on the GPU. A thread marked
    /// background draws from the background pool when one exists
    /// ([`crate::stream_class`]).
    pub fn next_stream(&self) -> Arc<CudaStream> {
        self.streams.next()
    }

    /// Per-rayon-worker pinned staging buffer. Returns the slot for the
    /// current worker (or slot 0 outside a rayon context). Grows lazily to
    /// the largest LDE the worker has seen. See [`Backend`]'s
    /// `pinned_staging` field for the rationale behind the per-worker
    /// split.
    pub fn pinned_staging(&self) -> &Mutex<PinnedStaging> {
        &self.pinned_staging[self.worker_slot(self.pinned_staging.len())]
    }

    /// Per-worker pinned staging for Merkle leaf hash output. Sized in u64
    /// units. Caller should reserve `(num_rows * 32 + 7) / 8` u64s.
    pub fn pinned_hashes(&self) -> &Mutex<PinnedStaging> {
        &self.pinned_hashes[self.worker_slot(self.pinned_hashes.len())]
    }

    /// Map `rayon::current_thread_index()` to a slot index, with a defensive
    /// clamp in case the rayon pool grew past the Vec we sized at init.
    ///
    /// The per-table scheduler's driver threads are not rayon workers: they
    /// all resolve to slot 0 and deliberately share one slab. Spreading them
    /// over per-driver slots costs more in repeated pinned allocation than
    /// the shared mutex does — the staged transfers are already hidden by
    /// cross-table overlap.
    fn worker_slot(&self, len: usize) -> usize {
        let idx = rayon::current_thread_index().unwrap_or(0);
        // Should be unreachable with rayon's fixed default pool, but if a
        // larger custom pool sneaks in we still want safety: Fall back to
        // slot 0 (correctness preserved, just contention).
        debug_assert!(idx < len, "rayon worker {idx} >= staging slots {len}");
        idx.min(len.saturating_sub(1))
    }

    pub fn fwd_twiddles_for(&self, log_n: u64) -> Result<Arc<CudaSlice<u64>>> {
        self.cached_twiddles(log_n, true)
    }

    pub fn inv_twiddles_for(&self, log_n: u64) -> Result<Arc<CudaSlice<u64>>> {
        self.cached_twiddles(log_n, false)
    }

    fn cached_twiddles(&self, log_n: u64, forward: bool) -> Result<Arc<CudaSlice<u64>>> {
        let idx = log_n as usize;
        let cache = if forward {
            &self.fwd_twiddles
        } else {
            &self.inv_twiddles
        };
        // Cache is sized TWO_ADICITY + 1 in `Backend::init`. Callers derive
        // log_n from `trailing_zeros` of valid Goldilocks domain sizes so it
        // must stay in range; assert in debug to catch regressions.
        debug_assert!(
            log_n <= GoldilocksField::TWO_ADICITY,
            "log_n {log_n} exceeds Goldilocks TWO_ADICITY ({})",
            GoldilocksField::TWO_ADICITY,
        );
        {
            let guard = cache.lock().unwrap();
            if let Some(t) = &guard[idx] {
                return Ok(t.clone());
            }
        }
        // Compute on host, upload on the utility stream. Another thread may
        // have populated the cache in the meantime; prefer that entry.
        let host = if forward {
            twiddles_forward(log_n)
        } else {
            twiddles_inverse(log_n)
        };
        let dev = Arc::new(self.util_stream.clone_htod(&host)?);
        self.util_stream.synchronize()?;
        let mut guard = cache.lock().unwrap();
        if let Some(t) = &guard[idx] {
            Ok(t.clone())
        } else {
            guard[idx] = Some(dev.clone());
            Ok(dev)
        }
    }
}

/// Returns the CUDA backend of this thread's device role, initialising it on
/// first call: card 0's ([`DeviceRole::Main`], every thread unless it says
/// otherwise), or under [`DeviceRole::Openings`] the openings' backend
/// ([`openings_placement`]), which is card 0's own unless the two-card
/// openings are on.
///
/// Returns `Err` when CUDA initialisation fails (no driver, no GPU, PTX load
/// failure). Initialisation is retried on the next call until one succeeds —
/// only a successful `Backend` is cached. One initialisation runs at a time:
/// a caller that finds another initialising waits for it rather than
/// building a second context.
pub fn backend() -> Result<&'static Backend> {
    match DEVICE_ROLE.with(std::cell::Cell::get) {
        DeviceRole::Main => backend_once(),
        DeviceRole::Openings => openings_backend(),
        DeviceRole::Second => split_backend(),
        DeviceRole::Card(id) => id.backend(),
    }
}

// ── Device roles: the openings on a second card ─────────────────────────────

/// What a thread's device work is for, which picks the card [`backend`]
/// returns. Every thread is [`DeviceRole::Main`] unless it entered another
/// role ([`enter_role`], [`set_thread_role`]); a rayon worker of the global
/// pool is never marked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRole {
    /// Everything but phase B's openings: card 0.
    Main,
    /// Phase B's openings: card 1 under the two-card openings
    /// ([`openings_placement`]), card 0 otherwise.
    Openings,
    /// Phase B's second driver under the two-card split, every device call of
    /// its groups: card 1 ([`split_placement`]), card 0 otherwise.
    Second,
    /// A worker bound to a specific initialized backend.
    Card(CardId),
}

thread_local! {
    static DEVICE_ROLE: std::cell::Cell<DeviceRole> = const { std::cell::Cell::new(DeviceRole::Main) };
}

/// This thread's device role.
pub fn current_role() -> DeviceRole {
    DEVICE_ROLE.with(std::cell::Cell::get)
}

/// Restores the thread's previous role when dropped ([`enter_role`]).
#[must_use = "the role lasts while the guard lives"]
pub struct RoleGuard(DeviceRole);

impl Drop for RoleGuard {
    fn drop(&mut self) {
        DEVICE_ROLE.with(|c| c.set(self.0));
    }
}

/// This thread works in `role` until the guard drops.
pub fn enter_role(role: DeviceRole) -> RoleGuard {
    RoleGuard(DEVICE_ROLE.with(|c| c.replace(role)))
}

/// This thread works in `role` for the rest of its life: for a pool's worker
/// threads, set once as each starts.
pub fn set_thread_role(role: DeviceRole) {
    DEVICE_ROLE.with(|c| c.set(role));
}

/// `LAMBDA_VM_TWO_CARD_OPENINGS`: phase B's openings on a second card.
pub const TWO_CARD_OPENINGS_ENV: &str = "LAMBDA_VM_TWO_CARD_OPENINGS";

/// The two-card openings' setting ([`TWO_CARD_OPENINGS_ENV`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoCardOpenings {
    /// `auto`: on when the process sees two cards or more. Not the default
    /// until a two-card box has measured it (bytes and time).
    Auto,
    /// Unset or `0`: off, every role on card 0 (today's). The default.
    Off,
    /// `1`: on. With one card, the openings get a backend of their own on
    /// card 0 (its own streams, staging and ledger, the same context): the
    /// two-card bookkeeping on a one-card box, for tests.
    Forced,
}

impl TwoCardOpenings {
    /// The knob's reading: unset or `0` off (the default), `auto`
    /// [`Self::Auto`], `1` forced; anything else is refused.
    pub fn parse(word: Option<&str>) -> std::result::Result<Self, String> {
        match word.map(str::trim) {
            None | Some("0") => Ok(Self::Off),
            Some("auto") => Ok(Self::Auto),
            Some("1") => Ok(Self::Forced),
            Some(other) => Err(format!("{TWO_CARD_OPENINGS_ENV}={other}: auto, 0 or 1")),
        }
    }
}

/// Where a role's device work runs: the backend slot (0 card 0's, 1 the
/// openings' own) and the card's ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RolePlacement {
    pub slot: usize,
    pub ordinal: usize,
}

/// Card 0's backend, every role's without the two-card openings.
pub const MAIN_PLACEMENT: RolePlacement = RolePlacement {
    slot: 0,
    ordinal: 0,
};

/// The placement of `role` under `setting` with `cards` cards visible. Only
/// the openings ever leave slot 0: on card 1 when there are two cards or more
/// (auto or forced), on a second backend of card 0 when forced with one card.
pub fn placement_for(role: DeviceRole, setting: TwoCardOpenings, cards: usize) -> RolePlacement {
    match (role, setting, cards) {
        // The split's role is placed by its own knob ([`split_placement`]).
        (DeviceRole::Main | DeviceRole::Second | DeviceRole::Card(_), _, _)
        | (_, TwoCardOpenings::Off, _)
        | (_, _, 0) => MAIN_PLACEMENT,
        (DeviceRole::Openings, TwoCardOpenings::Auto, 1) => MAIN_PLACEMENT,
        (DeviceRole::Openings, TwoCardOpenings::Forced, 1) => RolePlacement {
            slot: 1,
            ordinal: 0,
        },
        (DeviceRole::Openings, _, _) => RolePlacement {
            slot: 1,
            ordinal: 1,
        },
    }
}

/// Test only: the setting in place of the environment's, process-wide
/// (0 none, 1 auto, 2 off, 3 forced). Set before the openings' backend is made.
static TWO_CARD_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test only, not for production callers: the two-card setting in place of
/// [`TWO_CARD_OPENINGS_ENV`] (`None`: the environment's). Process-wide, read
/// by [`openings_placement`] on every call; a backend already made for the
/// openings stays made.
#[doc(hidden)]
pub fn set_two_card_openings_for_test(setting: Option<TwoCardOpenings>) {
    let v = match setting {
        None => 0,
        Some(TwoCardOpenings::Auto) => 1,
        Some(TwoCardOpenings::Off) => 2,
        Some(TwoCardOpenings::Forced) => 3,
    };
    TWO_CARD_FORCED.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The process's two-card setting: a test's, else the environment's, read
/// once (an unrecognised word is said once and read as off).
pub fn two_card_openings_setting() -> TwoCardOpenings {
    match TWO_CARD_FORCED.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return TwoCardOpenings::Auto,
        2 => return TwoCardOpenings::Off,
        3 => return TwoCardOpenings::Forced,
        _ => {}
    }
    static SETTING: OnceLock<TwoCardOpenings> = OnceLock::new();
    *SETTING.get_or_init(|| {
        TwoCardOpenings::parse(std::env::var(TWO_CARD_OPENINGS_ENV).ok().as_deref()).unwrap_or_else(
            |e| {
                eprintln!("{e} — read as off");
                TwoCardOpenings::Off
            },
        )
    })
}

/// The cards the driver sees, counted once; 0 without a driver (cudarc panics
/// when it cannot load the driver library: caught here and read as none).
pub fn card_count() -> usize {
    poison_check("card_count");
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        std::panic::catch_unwind(CudaContext::device_count)
            .ok()
            .and_then(|n| n.ok())
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0)
    })
}

fn placement_card_count() -> usize {
    match &card_set().configured {
        Ok(Some(cards)) => cards.len(),
        Ok(None) => card_count(),
        Err(_) => 0,
    }
}

fn configured_placement(mut placement: RolePlacement) -> RolePlacement {
    if let Ok(Some(cards)) = &card_set().configured {
        placement.ordinal = cards.get(placement.slot).copied().unwrap_or(cards[0]);
    }
    placement
}

/// Where the openings' device work runs in this process. Off, the driver is
/// not asked for its cards.
pub fn openings_placement() -> RolePlacement {
    configured_placement(match two_card_openings_setting() {
        TwoCardOpenings::Off => MAIN_PLACEMENT,
        setting => placement_for(DeviceRole::Openings, setting, placement_card_count()),
    })
}

/// Whether the openings run on a backend of their own (card 1, or forced).
pub fn two_card_openings() -> bool {
    openings_placement().slot != 0
}

/// Stable process-local backend identity. Two IDs may refer to one CUDA ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardId(usize);

impl CardId {
    pub const MAIN: Self = Self(0);
    pub const SECOND: Self = Self(1);

    pub fn of(be: &Backend) -> Self {
        be.id
    }

    pub fn index(self) -> usize {
        self.0
    }

    // Owners resolve through the registry even after the backend was quarantined.
    fn backend(self) -> Result<&'static Backend> {
        card_set()
            .started(self.index())
            .ok_or_else(crate::invalid_value)
    }
}

struct PhysicalLedger {
    shared: bool,
    recursion: Mutex<()>,
    limit: AtomicU64,
    reserved: AtomicU64,
}

impl PhysicalLedger {
    fn new(shared: bool) -> Self {
        Self {
            shared,
            recursion: Mutex::new(()),
            limit: AtomicU64::new(u64::MAX),
            reserved: AtomicU64::new(0),
        }
    }
}

#[derive(Default)]
struct CardEntry {
    backend: OnceLock<Backend>,
    failed: AtomicBool,
    argue: OnceLock<Option<rayon::ThreadPool>>,
    openings: OnceLock<Option<rayon::ThreadPool>>,
}

/// Ordered local topology. The index in `LAMBDA_VM_CARDS` is a logical card
/// ID. Values are CUDA-visible ordinals. Repeated ordinals require
/// `LAMBDA_VM_CARD_ALIASES=1` and share one physical ledger.
pub struct CardSet {
    configured: std::result::Result<Option<Vec<usize>>, String>,
    entries: Box<[CardEntry]>,
    physical: Mutex<std::collections::BTreeMap<usize, Arc<PhysicalLedger>>>,
    init: Mutex<()>,
}

fn parse_cards(
    word: Option<&str>,
    aliases: bool,
) -> std::result::Result<Option<Vec<usize>>, String> {
    let Some(word) = word else { return Ok(None) };
    let mut cards = Vec::new();
    for entry in word.split(',') {
        let ordinal = entry
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("LAMBDA_VM_CARDS: invalid CUDA ordinal {entry:?}"))?;
        if cards.contains(&ordinal) && !aliases {
            return Err(
                "LAMBDA_VM_CARDS: repeated ordinals require LAMBDA_VM_CARD_ALIASES=1".into(),
            );
        }
        cards.push(ordinal);
    }
    if cards.len() > MAX_LOGICAL_CARDS {
        return Err("LAMBDA_VM_CARDS: at most 256 logical cards".into());
    }
    Ok(Some(cards))
}

pub fn card_set() -> &'static CardSet {
    poison_check("card_set");
    static CARDS: OnceLock<CardSet> = OnceLock::new();
    CARDS.get_or_init(|| {
        let configured = match std::env::var("LAMBDA_VM_CARDS") {
            Ok(word) => parse_cards(
                Some(&word),
                math::env_word::switch_or("LAMBDA_VM_CARD_ALIASES", false),
            ),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(e) => Err(format!("LAMBDA_VM_CARDS: {e}")),
        };
        if let Err(error) = &configured {
            eprintln!("{error}");
        }
        let count = configured
            .as_ref()
            .ok()
            .and_then(Option::as_ref)
            .map_or(2, |cards| cards.len().max(2));
        CardSet {
            configured,
            entries: (0..count).map(|_| CardEntry::default()).collect(),
            physical: Mutex::new(std::collections::BTreeMap::new()),
            init: Mutex::new(()),
        }
    })
}

impl CardSet {
    fn entry(&self, id: CardId) -> &CardEntry {
        &self.entries[id.index()]
    }

    /// Whether a card list was supplied.
    pub fn has_explicit_cards(&self) -> bool {
        !matches!(self.configured, Ok(None))
    }

    /// Explicit topology for a new phase, excluding quarantined workers.
    pub fn configured_indices(&self) -> std::result::Result<Option<Vec<usize>>, String> {
        let cards = self.configured.as_ref().map_err(Clone::clone)?;
        Ok(cards.as_ref().map(|cards| {
            (0..cards.len())
                .filter(|&i| !self.entry(CardId(i)).failed.load(Ordering::Relaxed))
                .collect()
        }))
    }

    /// Initialized backends, including quarantined owners with pending frees.
    pub fn started_indices(&self) -> Vec<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(i, entry)| entry.backend.get().map(|_| i))
            .collect()
    }

    pub fn started(&self, index: usize) -> Option<&Backend> {
        self.entries.get(index)?.backend.get()
    }

    /// One lease per participating physical GPU, locked by CUDA ordinal.
    pub fn recursion_leases(
        &'static self,
        indices: &[usize],
    ) -> Vec<std::sync::MutexGuard<'static, ()>> {
        let devices: std::collections::BTreeMap<_, _> = indices
            .iter()
            .map(|&index| {
                let backend = self.started(index).expect("recursion backend is ready");
                (backend.ordinal(), &backend.physical.recursion)
            })
            .collect();
        devices
            .into_values()
            .map(|lock| lock.lock().unwrap_or_else(|e| e.into_inner()))
            .collect()
    }

    fn start(&'static self, id: CardId, legacy_ordinal: usize) -> Result<&'static Backend> {
        let entry = self.entry(id);
        if let Some(be) = entry.backend.get() {
            return Ok(be);
        }
        let _init = self.init.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(be) = entry.backend.get() {
            return Ok(be);
        }
        let configured = self
            .configured
            .as_ref()
            .map_err(|_| crate::invalid_value())?;
        let ordinal = configured
            .as_ref()
            .and_then(|cards| cards.get(id.index()).or_else(|| cards.first()))
            .copied()
            .unwrap_or(legacy_ordinal);
        let aliases = configured
            .as_ref()
            .is_some_and(|cards| cards.iter().filter(|&&o| o == ordinal).count() > 1);
        let physical = self
            .physical
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(ordinal)
            .or_insert_with(|| Arc::new(PhysicalLedger::new(aliases)))
            .clone();
        let be = Backend::init_on(id, ordinal, physical)?;
        if aliases {
            // Explicit aliases can use a peer's idle room, up to the same
            // physical ceiling. The legacy forced slot keeps its fixed half.
            be.physical
                .limit
                .fetch_min(be.vram_budget_bytes(), Ordering::Relaxed);
        } else if id == CardId::SECOND
            && let Some(main) = self.entry(CardId::MAIN).backend.get()
            && main.ordinal() == ordinal
        {
            // The legacy forced second lane appears after the main backend.
            let whole = main.vram_budget_bytes();
            main.set_vram_budget_bytes(whole / 2);
            be.set_vram_budget_bytes(be.vram_budget_bytes().min(whole / 2));
            eprintln!(
                "[gpu] two backends on card {ordinal}: each ledger's budget halved to {:.2} GiB",
                (whole / 2) as f64 / (1u64 << 30) as f64
            );
        }
        // The initialization lock serializes writers to this cell.
        Ok(entry.backend.get_or_init(|| be))
    }
}

/// One stable cell per backend, including aliases of the same physical card.
pub(crate) struct PerBackend<T>(OnceLock<Box<[OnceLock<T>]>>);

impl<T> PerBackend<T> {
    pub(crate) const fn new() -> Self {
        Self(OnceLock::new())
    }

    pub(crate) fn cell(&self, index: usize) -> &OnceLock<T> {
        &self.0.get_or_init(|| {
            (0..card_set().entries.len())
                .map(|_| OnceLock::new())
                .collect()
        })[index]
    }

    pub(crate) fn of(&self, be: &Backend) -> &OnceLock<T> {
        self.cell(be.id.index())
    }

    pub(crate) fn current(&self) -> Result<&OnceLock<T>> {
        Ok(self.of(backend()?))
    }
}

/// Number of backend slots, including the legacy secondary slot.
pub(crate) fn backend_slots() -> usize {
    card_set().entries.len()
}

/// The openings' backend: card 0's under [`MAIN_PLACEMENT`], else the second
/// slot's, made on first use. A second backend that fails to start is said
/// once and the openings fall back to card 0's for the call (bytes are the
/// same on either card).
fn openings_backend() -> Result<&'static Backend> {
    let placement = openings_placement();
    if placement.slot == 0 {
        return backend_once();
    }
    second_backend(placement, Asker::Openings)
}

/// Which knob asks for the second backend: it names the lines said when it
/// starts or does not.
#[derive(Clone, Copy)]
enum Asker {
    Openings,
    Split,
    Levels,
}

/// The second slot's backend, on `placement`'s card, made on first use: the
/// one backend of that slot, whichever of the two-card openings or the split
/// asks first (both place it on card 1 with two cards, on card 0 forced with
/// one). A failure to start is said once (in the asker's words) and card 0's
/// backend is returned instead, then and on every later call.
fn second_backend(placement: RolePlacement, asker: Asker) -> Result<&'static Backend> {
    // Card 0's first: the pinned pool and the process's first context are
    // card 0's, as without a second backend.
    let main = backend_once()?;
    // Failed (at its start, or later: `mark_second_failed`): card 0's.
    let cards = card_set();
    let entry = cards.entry(CardId::SECOND);
    if entry.failed.load(Ordering::Relaxed) {
        return Ok(main);
    }
    if let Some(b) = entry.backend.get() {
        return Ok(b);
    }
    static LEGACY_SECOND_INIT: Mutex<()> = Mutex::new(());
    let _init = LEGACY_SECOND_INIT.lock().unwrap_or_else(|e| e.into_inner());
    if entry.failed.load(Ordering::Relaxed) {
        return Ok(main);
    }
    if let Some(b) = entry.backend.get() {
        return Ok(b);
    }
    match cards.start(CardId::SECOND, placement.ordinal) {
        Ok(b) => {
            match asker {
                Asker::Openings => eprintln!(
                    "[gpu] two-card openings: phase B's openings on card {} ({TWO_CARD_OPENINGS_ENV}={:?}, {} card(s) seen)",
                    placement.ordinal,
                    two_card_openings_setting(),
                    card_count()
                ),
                Asker::Split => eprintln!(
                    "[gpu] two-card split: phase B's second driver on card {} ({TWO_CARD_SPLIT_ENV}={:?}, {} card(s) seen)",
                    placement.ordinal,
                    two_card_split_setting(),
                    card_count()
                ),
                Asker::Levels => eprintln!(
                    "[gpu] two-card levels: the levels' second driver on card {} ({TWO_CARD_LEVELS_ENV}={:?}, {} card(s) seen)",
                    placement.ordinal,
                    two_card_levels_setting(),
                    card_count()
                ),
            }
            Ok(b)
        }
        Err(e) => {
            entry.failed.store(true, Ordering::Relaxed);
            match asker {
                Asker::Openings => eprintln!(
                    "[gpu] two-card openings: card {}'s backend did not start ({e}); the openings stay on card 0",
                    placement.ordinal
                ),
                Asker::Split => eprintln!(
                    "[gpu] two-card split: card {}'s backend did not start ({e}); phase B stays on one card",
                    placement.ordinal
                ),
                Asker::Levels => eprintln!(
                    "[gpu] two-card levels: card {}'s backend did not start ({e}); the levels stay on one card",
                    placement.ordinal
                ),
            }
            Ok(main)
        }
    }
}

/// The openings' own rayon pool, once made ([`on_openings_card`]); `None`
/// inside when it could not be built.
static OPENINGS_POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();

/// Whether the openings' device work really runs on a backend of their own:
/// the two-card openings on, their backend started (not fallen back to card
/// 0's) and their pool built. A counter of groups opened there reads it after
/// the openings ran, so a fallback to card 0 is not counted.
pub fn openings_on_own_backend() -> bool {
    !card_set()
        .entry(CardId::SECOND)
        .failed
        .load(Ordering::Relaxed)
        && two_card_openings()
        && card_set().entry(CardId::SECOND).backend.get().is_some()
        && OPENINGS_POOL.get().is_some_and(Option::is_some)
}

/// Runs `f` as the openings' device work. Without the two-card openings (or
/// without a pool for them) it is `f()` on this thread, as before. With them, `f` runs under
/// [`DeviceRole::Openings`] inside a rayon pool of its own whose workers are
/// all openings threads, so a parallel iterator inside `f` draws the openings'
/// card too (a worker of the global pool is [`DeviceRole::Main`]: card 0).
pub fn on_openings_card<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if !two_card_openings() {
        return f();
    }
    let pool = OPENINGS_POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads().max(1))
            .thread_name(|i| format!("openings-card-{i}"))
            .start_handler(|_| {
                set_thread_role(DeviceRole::Openings);
                // Background-class draws, as on the opener's own thread
                // (phase B's openings take the pinned read-backs there), for
                // the worker's life.
                std::mem::forget(crate::stream_class::enter(
                    crate::stream_class::StreamClass::Background,
                ));
            })
            .build()
            .map_err(|e| {
                eprintln!("[gpu] two-card openings: no pool of their own ({e}); on this thread")
            })
            .ok()
    });
    match pool {
        Some(pool) => {
            let _role = enter_role(DeviceRole::Openings);
            pool.install(f)
        }
        // Without a pool of their own the openings stay on card 0 whole: a
        // role on this thread alone would split them over two cards.
        None => f(),
    }
}

// ── The two-card split: phase B's groups over two cards ─────────────────────

/// `LAMBDA_VM_TWO_CARD_SPLIT` lets each device argue and open its own Phase B
/// groups. Unset, empty or `auto` enables it with two cards available.
/// `0` disables it and `1` forces it.
pub const TWO_CARD_SPLIT_ENV: &str = "LAMBDA_VM_TWO_CARD_SPLIT";

/// The two-card split's setting ([`TWO_CARD_SPLIT_ENV`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoCardSplit {
    /// Unset, empty or `auto`: on when the process sees two cards or more;
    /// with one card, one driver on card 0 as with the knob off. The default.
    Auto,
    /// `0`: off, one driver on card 0 whatever the cards.
    Off,
    /// `1`: on. With one card, the second driver gets a backend of its own on
    /// card 0 (its own streams, staging and ledger, the same context): the
    /// split's bookkeeping on a one-card box, for tests.
    Forced,
}

impl TwoCardSplit {
    /// The knob's reading: unset, empty or `auto` [`Self::Auto`] (the
    /// default), `0` off, `1` forced; anything else is refused.
    pub fn parse(word: Option<&str>) -> std::result::Result<Self, String> {
        match word.map(str::trim) {
            None | Some("" | "auto") => Ok(Self::Auto),
            Some("0") => Ok(Self::Off),
            Some("1") => Ok(Self::Forced),
            Some(other) => Err(format!(
                "{TWO_CARD_SPLIT_ENV}={other}: auto (the default), 0 or 1"
            )),
        }
    }
}

/// Test only: the split's setting in place of the environment's (0 none,
/// 1 auto, 2 off, 3 forced).
static TWO_CARD_SPLIT_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test only, not for production callers: the split's setting in place of
/// [`TWO_CARD_SPLIT_ENV`] (`None`: the environment's). Process-wide; a second
/// backend already made stays made.
#[doc(hidden)]
pub fn set_two_card_split_for_test(setting: Option<TwoCardSplit>) {
    let v = match setting {
        None => 0,
        Some(TwoCardSplit::Auto) => 1,
        Some(TwoCardSplit::Off) => 2,
        Some(TwoCardSplit::Forced) => 3,
    };
    TWO_CARD_SPLIT_FORCED.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The process's split setting: a test's, else the environment's, read once
/// (an unrecognised word is said once and read as off).
pub fn two_card_split_setting() -> TwoCardSplit {
    match TWO_CARD_SPLIT_FORCED.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return TwoCardSplit::Auto,
        2 => return TwoCardSplit::Off,
        3 => return TwoCardSplit::Forced,
        _ => {}
    }
    static SETTING: OnceLock<TwoCardSplit> = OnceLock::new();
    *SETTING.get_or_init(|| {
        TwoCardSplit::parse(std::env::var(TWO_CARD_SPLIT_ENV).ok().as_deref()).unwrap_or_else(|e| {
            eprintln!("{e} — read as off");
            TwoCardSplit::Off
        })
    })
}

/// Where the split's second driver runs under `setting` with `cards` cards:
/// the same table as the openings' ([`placement_for`]): card 1 with two cards
/// or more unless off, a second backend of card 0 when forced with one card,
/// card 0's own backend otherwise (no split).
pub fn split_placement_for(setting: TwoCardSplit, cards: usize) -> RolePlacement {
    let as_openings = match setting {
        TwoCardSplit::Auto => TwoCardOpenings::Auto,
        TwoCardSplit::Off => TwoCardOpenings::Off,
        TwoCardSplit::Forced => TwoCardOpenings::Forced,
    };
    placement_for(DeviceRole::Openings, as_openings, cards)
}

/// `LAMBDA_VM_TWO_CARD_LEVELS` wires recursion levels to the same second
/// backend and pools as [`TWO_CARD_SPLIT_ENV`]. Each setting governs its own
/// phase B split. Unset, empty or `auto` enables it with two cards available.
/// `0` disables it and `1` forces it.
pub const TWO_CARD_LEVELS_ENV: &str = "LAMBDA_VM_TWO_CARD_LEVELS";

/// Test only: the levels' setting in place of the environment's (0 none,
/// 1 auto, 2 off, 3 forced).
static TWO_CARD_LEVELS_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test only, not for production callers: the levels' split setting in place
/// of [`TWO_CARD_LEVELS_ENV`] (`None`: the environment's). Process-wide; a
/// second backend already made stays made.
#[doc(hidden)]
pub fn set_two_card_levels_for_test(setting: Option<TwoCardSplit>) {
    let v = match setting {
        None => 0,
        Some(TwoCardSplit::Auto) => 1,
        Some(TwoCardSplit::Off) => 2,
        Some(TwoCardSplit::Forced) => 3,
    };
    TWO_CARD_LEVELS_FORCED.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The process's levels' split setting: a test's, else the environment's,
/// read once (an unrecognised word is said once and read as off).
pub fn two_card_levels_setting() -> TwoCardSplit {
    match TWO_CARD_LEVELS_FORCED.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return TwoCardSplit::Auto,
        2 => return TwoCardSplit::Off,
        3 => return TwoCardSplit::Forced,
        _ => {}
    }
    static SETTING: OnceLock<TwoCardSplit> = OnceLock::new();
    *SETTING.get_or_init(|| {
        TwoCardSplit::parse(std::env::var(TWO_CARD_LEVELS_ENV).ok().as_deref())
            .map_err(|e| e.replace(TWO_CARD_SPLIT_ENV, TWO_CARD_LEVELS_ENV))
            .unwrap_or_else(|e| {
                eprintln!("{e} — read as off");
                TwoCardSplit::Off
            })
    })
}

/// The setting the second driver's backend is placed by, from the base's
/// split and the levels' split: forced when either is, else `auto` when
/// either is, else off. Each knob still decides alone whether its own proves
/// split ([`split_knob_places`]).
pub fn second_driver_setting_for(split: TwoCardSplit, levels: TwoCardSplit) -> TwoCardSplit {
    match (split, levels) {
        (TwoCardSplit::Forced, _) | (_, TwoCardSplit::Forced) => TwoCardSplit::Forced,
        (TwoCardSplit::Auto, _) | (_, TwoCardSplit::Auto) => TwoCardSplit::Auto,
        _ => TwoCardSplit::Off,
    }
}

/// Whether a knob at `setting` splits its proves with `cards` cards: it
/// places a second driver of its own ([`split_placement_for`]). `auto` with
/// one card does not, even when the other knob, forced, made a second
/// backend of card 0.
pub fn split_knob_places(setting: TwoCardSplit, cards: usize) -> bool {
    split_placement_for(setting, cards).slot != 0
}

/// Where the second driver runs in this process, under the base's split and
/// the levels' ([`second_driver_setting_for`]). Both off, the driver is not
/// asked for its cards.
pub fn split_placement() -> RolePlacement {
    configured_placement(
        match second_driver_setting_for(two_card_split_setting(), two_card_levels_setting()) {
            TwoCardSplit::Off => MAIN_PLACEMENT,
            setting => split_placement_for(setting, placement_card_count()),
        },
    )
}

/// Whether the base's split is on in this process (its knob places a second
/// driver). Off, the driver is not asked for its cards.
pub fn two_card_split() -> bool {
    match two_card_split_setting() {
        TwoCardSplit::Off => false,
        setting => split_knob_places(setting, placement_card_count()),
    }
}

/// Whether the levels' split is on in this process ([`TWO_CARD_LEVELS_ENV`]
/// places a second driver). Off, the driver is not asked for its cards.
pub fn two_card_levels() -> bool {
    match two_card_levels_setting() {
        TwoCardSplit::Off => false,
        setting => split_knob_places(setting, placement_card_count()),
    }
}

/// The backend of [`DeviceRole::Second`]: the second slot's under the split.
///
/// Never card 0's by fallback: a group planned on the second card must not be
/// worked on card 0 by accident, so without a second backend this is `Err`.
fn split_backend() -> Result<&'static Backend> {
    let placement = split_placement();
    if placement.slot == 0 {
        return Err(crate::invalid_value());
    }
    // Said in the words of the knob that made it: the base's when it is on.
    let asker = match two_card_split_setting() {
        TwoCardSplit::Off => Asker::Levels,
        _ => Asker::Split,
    };
    let be = second_backend(placement, asker)?;
    if CardId::of(be) == CardId::SECOND {
        Ok(be)
    } else {
        Err(crate::invalid_value())
    }
}

fn lane_pool(id: CardId, opening: bool) -> Option<&'static rayon::ThreadPool> {
    let cards = card_set();
    let entry = cards.entry(id);
    let cell = if opening {
        &entry.openings
    } else {
        &entry.argue
    };
    cell.get_or_init(|| {
        let explicit = cards.configured.as_ref().ok().and_then(Option::as_ref);
        let width = explicit.map_or_else(
            || rayon::current_num_threads().max(2),
            |cards| (rayon::current_num_threads() / cards.len()).max(1),
        );
        let role = if explicit.is_some() {
            DeviceRole::Card(id)
        } else {
            DeviceRole::Second
        };
        rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .thread_name(move |i| {
                format!(
                    "card-{}-{}-{i}",
                    id.index(),
                    if opening { "open" } else { "argue" }
                )
            })
            .start_handler(move |_| {
                set_thread_role(role);
                if opening {
                    std::mem::forget(crate::stream_class::enter(
                        crate::stream_class::StreamClass::Background,
                    ));
                }
            })
            .build()
            .map_err(|e| eprintln!("[gpu] card {}: cannot build worker pool ({e})", id.index()))
            .ok()
    })
    .as_ref()
}

/// Initialize an explicit card and both pools before assigning work to it.
pub fn indexed_card_ready(index: usize) -> bool {
    let id = CardId(index);
    let cards = card_set();
    if cards
        .configured
        .as_ref()
        .ok()
        .and_then(Option::as_ref)
        .is_none_or(|ordinals| index >= ordinals.len())
        || cards.entry(id).failed.load(Ordering::Relaxed)
    {
        return false;
    }
    cards.start(id, index).is_ok()
        && lane_pool(id, false).is_some()
        && lane_pool(id, true).is_some()
}

/// Run bound to an already initialized card. Used by plain upload threads.
pub fn in_indexed_card<R>(index: usize, f: impl FnOnce() -> R) -> R {
    let _role = enter_role(DeviceRole::Card(CardId(index)));
    f()
}

/// Run on the already prepared, card-bound argument or opening pool.
pub fn on_indexed_card<R: Send>(index: usize, opening: bool, f: impl FnOnce() -> R + Send) -> R {
    let entry = card_set().entry(CardId(index));
    let cell = if opening {
        &entry.openings
    } else {
        &entry.argue
    };
    cell.get()
        .and_then(Option::as_ref)
        .expect("indexed card pool initialized before dispatch")
        .install(f)
}

/// Quarantine a failed worker for later placement. Its owners may still drop.
pub fn mark_indexed_card_failed(index: usize, why: &str) {
    if !card_set()
        .entry(CardId(index))
        .failed
        .swap(true, Ordering::Relaxed)
    {
        eprintln!("[gpu] card {index}: marked failed ({why})");
    }
}

/// The second card failed mid-prove (its phase-B driver returned a device
/// failure): said once, and from now on every two-card knob is inert for the
/// process (the second slot resolves to card 0's backend, or to none under
/// [`DeviceRole::Second`]), so later proves use one card.
pub fn mark_second_failed(why: &str) {
    if !card_set()
        .entry(CardId::SECOND)
        .failed
        .swap(true, Ordering::Relaxed)
    {
        eprintln!(
            "[gpu] two-card: the second card is marked failed ({why}); every later prove uses card 0"
        );
    }
}

/// Initialize the second backend and driver pool on demand. After checking
/// [`two_card_split`] or [`two_card_levels`], the caller checks this readiness
/// so a fallback backend on card 0 cannot run half of a two-card split.
pub fn two_card_split_ready() -> bool {
    if split_placement().slot == 0 {
        return false;
    }
    let Ok(be) = split_backend() else {
        return false;
    };
    CardId::of(be) == CardId::SECOND
        && lane_pool(CardId::SECOND, false).is_some()
        && lane_pool(CardId::SECOND, true).is_some()
}

/// The second driver's backend when it was made and started on its own (not
/// fallen back to card 0's, not marked failed): what a caller moves the
/// budget of beside card 0's ([`Backend::set_vram_budget_bytes`]). Never
/// makes it.
pub fn second_backend_started() -> Option<&'static Backend> {
    if card_set()
        .entry(CardId::SECOND)
        .failed
        .load(Ordering::Relaxed)
    {
        return None;
    }
    card_set().entry(CardId::SECOND).backend.get()
}

/// Whether the second driver's backend shares card 0 with the main one
/// (forced with one card): two ledgers on one card, each given half.
pub fn second_backend_on_card_0() -> bool {
    match (
        second_backend_started(),
        card_set()
            .entry(CardId::SECOND)
            .backend
            .get()
            .and(backend_once().ok()),
    ) {
        (Some(second), Some(main)) => second.ordinal() == main.ordinal(),
        _ => false,
    }
}

/// Runs `f` as the split's second driver's work: inside its pool, in
/// [`DeviceRole::Second`] (inline when this thread is already one of its
/// workers). Without the pool (the split not ready) it is `f()` here; callers
/// check [`two_card_split_ready`] first.
pub fn on_second_card<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match card_set()
        .entry(CardId::SECOND)
        .argue
        .get()
        .and_then(Option::as_ref)
    {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Runs `f` as the second driver's openings: inside their own pool, in
/// [`DeviceRole::Second`]; `f()` here without it ([`on_second_card`]).
pub fn on_second_card_openings<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match card_set()
        .entry(CardId::SECOND)
        .openings
        .get()
        .and_then(Option::as_ref)
    {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// The ordinal of the card a backend's context is on.
impl Backend {
    pub fn ordinal(&self) -> usize {
        self.ctx.ordinal()
    }
}

/// Sets the backend up ahead of its first use ([`backend`]), without counting
/// as a device entry: a prove that will reach the card starts it as the
/// prove starts, on a thread of its own, so its first upload does not wait for
/// the context, the modules and the staging pools. A failure is left for the
/// first use to meet.
pub fn set_up_backend() {
    let Ok(main) = backend_once() else { return };
    // Under the two-card openings the second backend is started here too, and
    // the caches its first opening would load (the BLAKE3 WHIR kernels, the
    // root tables), so phase B does not wait for them. Off, the driver is not
    // asked for its cards.
    if two_card_openings() {
        let _role = enter_role(DeviceRole::Openings);
        if let Ok(second) = backend()
            && !std::ptr::eq(second, main)
        {
            let _ = crate::blake3_whir::kernels();
            let _ = crate::lde_cm::root_tables(second);
        }
    }
}

/// The backend if it is already up, without making it or waiting for it: for
/// a caller that must not hold up its thread on the initialisation (the pinned
/// arena, which starts page-locking once the context exists).
pub fn backend_if_ready() -> Option<&'static Backend> {
    card_set().entry(CardId::MAIN).backend.get()
}

/// Card 0's backend by name, whatever this thread's role: for what belongs to
/// the process rather than to a card's work (the pinned pool's page-locking,
/// in-place registrations, the set-up at the prove's start).
pub fn main_backend() -> Result<&'static Backend> {
    backend_once()
}

/// The slot of this thread's backend. The legacy main role and a fallback
/// to the main backend use slot zero.
pub fn current_slot() -> usize {
    match current_role() {
        DeviceRole::Main => 0,
        DeviceRole::Card(id) => id.index(),
        _ => backend().map_or(0, |be| be.id.index()),
    }
}

/// [`backend`] without the entry count.
fn backend_once() -> Result<&'static Backend> {
    card_set().start(CardId::MAIN, 0).inspect_err(|e| {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            eprintln!(
                "math-cuda: GPU backend unavailable ({e}) — running on CPU. \
                 If a GPU is present this is likely a kernel-cubin arch mismatch; \
                 rebuild on the run host or set CUDARC_NVCC_ARCH to its sm_XX."
            );
        });
    })
}

// ── Asynchronous D2H through the pinned staging slabs ────────────────────────

/// A device→host copy enqueued into a per-worker pinned staging slab, not yet
/// awaited. Created by [`async_dtoh_via`]; consumed by one of the `wait_*`
/// methods, which block only until the copy (and everything queued before it
/// on its stream) lands.
///
/// Holding this value keeps the staging slot's mutex locked, which is what
/// makes the whole scheme safe: no other caller (and no capacity growth) can
/// touch the slab while the DMA is in flight. Corollary: never call
/// `htod_via`/`async_dtoh_via` on the same slot from the thread holding a
/// live `PendingD2H` — the non-reentrant slot mutex self-deadlocks.
pub struct PendingD2H<'a> {
    staging: std::sync::MutexGuard<'a, PinnedStaging>,
    n_bytes: usize,
}

// A dropped pending (e.g. a `?` between enqueue and wait) must not release
// the slot while the DMA is still writing the slab: the next holder could
// repack it or `ensure_capacity` could free it mid-copy. Block on the copy's
// event before the guard drops; errors are ignored (the context is already
// failing on these paths, and the wait is best-effort protection).
impl Drop for PendingD2H<'_> {
    fn drop(&mut self) {
        if let Some(event) = self.staging.event.as_ref() {
            wait_whatever_is_stored(
                || event.synchronize(),
                // SAFETY: the slot's own event, alive while the slot is, and its
                // own context.
                || unsafe {
                    let _ = cudarc::driver::sys::cuCtxSetCurrent(event.context().cu_ctx());
                    let _ = cudarc::driver::sys::cuEventSynchronize(event.cu_event());
                },
            );
        }
    }
}

/// Chunk size for [`htod_via`]'s staged upload — the upper bound a single H2D
/// puts on a staging slot's page-locked footprint. 64 MB is large enough to
/// amortize the per-chunk DMA launch + event sync, small enough to keep the
/// pinned slab independent of trace size.
const HTOD_CHUNK_BYTES: usize = 64 << 20; // 64 MB

/// Host→device copy staged through the pinned slot, in fixed-size chunks: each
/// chunk is one host memcpy into pinned memory + one async DMA, instead of the
/// driver's internal pageable staging (small chunks; 2-3x slower for
/// multi-hundred-MB traces and it convoys under multi-thread load). Blocks
/// until the last DMA lands, so the slot and `src_host` are both reusable on
/// return.
///
/// Chunking caps the slot's page-locked footprint at [`HTOD_CHUNK_BYTES`]
/// regardless of trace size. This matters on the device-only path
/// (`retain_host_lde = false`): there is no [`async_dtoh_via`] drain to size
/// the slot, so `htod_via` is its only writer — an uncapped copy would grow
/// the per-worker slab to a whole trace and, being grow-only, never shrink it.
/// The host-retaining path is unaffected: its later `async_dtoh_via` grows the
/// same slot to the full LDE anyway, and we simply reuse the first chunk of it.
pub fn htod_via<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<CudaStream>,
    slot: &Mutex<PinnedStaging>,
    ctx: &CudaContext,
    src_host: &[T],
    dst: &mut cudarc::driver::CudaViewMut<'_, T>,
) -> Result<()> {
    use cudarc::driver::DevicePtrMut;
    assert!(
        dst.len() >= src_host.len(),
        "htod_via: destination shorter than source"
    );
    let n_bytes = std::mem::size_of_val(src_host);
    if n_bytes == 0 {
        return Ok(());
    }
    let elem_size = std::mem::size_of::<T>();
    // Chunk in whole elements so a `T` never straddles a chunk boundary.
    let chunk_elems = (HTOD_CHUNK_BYTES / elem_size.max(1)).max(1);

    let mut staging = slot.lock().unwrap();
    // Only ask for a chunk's worth of pinned memory (or the whole copy when
    // smaller). If another path (`async_dtoh_via` on the host-retaining flow)
    // already grew this slot larger, it stays larger — grow-only — and we just
    // use the first chunk of it.
    let want_u64 = (chunk_elems * elem_size)
        .div_ceil(8)
        .min(n_bytes.div_ceil(8));
    staging.ensure_capacity(want_u64, ctx)?;
    ctx.bind_to_thread()?;

    // SAFETY: `device_ptr_mut` yields the destination base pointer and orders
    // the device writes on `stream`; `dst.len() >= src_host.len()` (asserted),
    // so every chunk's byte range stays within `dst`.
    let (dst_base, _record) = dst.device_ptr_mut(stream);
    // Declared after the slot's MutexGuard so it drops FIRST: once a chunk's
    // DMA is in flight, any `?`-return below must drain the stream before the
    // guard releases the slot, or the next locker's `ensure_capacity` could
    // `cuMemFreeHost` the slab while the device is still reading it. Same
    // hazard `async_dtoh_via` guards against on its record-event failure.
    let mut drain = DrainOnErr {
        stream,
        armed: false,
    };
    let src = src_host.as_ptr() as *const u8;
    let n_elems = src_host.len();
    let mut elem_off = 0usize;
    while elem_off < n_elems {
        let this_elems = (n_elems - elem_off).min(chunk_elems);
        let this_bytes = this_elems * elem_size;
        let byte_off = elem_off * elem_size;
        // SAFETY: the pinned slab holds at least `chunk_elems * elem_size`
        // bytes (or the whole copy when smaller). The previous chunk's DMA is
        // synced below before this memcpy overwrites the slab, so the slab is
        // never read (by an in-flight DMA) and written at the same time.
        unsafe {
            let copy_t0 = std::time::Instant::now();
            std::ptr::copy_nonoverlapping(src.add(byte_off), staging.ptr as *mut u8, this_bytes);
            STAGING_STATS.note_in(false, this_bytes, copy_t0.elapsed());
            let r = cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                dst_base + byte_off as u64,
                staging.ptr as *const core::ffi::c_void,
                this_bytes,
                stream.cu_stream(),
            )
            .result();
            // Armed even on failure: the driver may have enqueued the copy
            // before reporting the error.
            drain.armed = true;
            r?;
        }
        // Single-buffered: wait for this chunk's DMA before the next memcpy
        // reuses the slab. Both calls can fail with the DMA still in flight,
        // which is what `drain` covers.
        staging.record_event(stream)?;
        staging.sync_event()?;
        // This chunk has landed; nothing is reading the slab until the next
        // iteration re-arms.
        drain.armed = false;
        elem_off += this_elems;
    }
    Ok(())
}

/// Enqueue an async D2H of `n_elems` of `src` into the pinned slab of `slot`,
/// without synchronizing the stream. Unlike `stream.memcpy_dtoh` into a plain
/// (pageable) slice — which the driver services synchronously — this returns
/// as soon as the copy is queued; the returned [`PendingD2H`] is awaited at
/// the point the host actually needs the bytes.
///
/// SAFETY contract (upheld by construction for our callers): `src` must stay
/// alive until the copy completes. Dropping a `CudaSlice` frees it
/// stream-ordered on its own stream, so a `src` allocated on `stream` may be
/// dropped after this call — the free queues behind the copy. Do NOT pass a
/// `src` owned by a *different* stream and drop it before waiting.
pub fn async_dtoh_via<'a, T: cudarc::driver::DeviceRepr>(
    stream: &Arc<CudaStream>,
    slot: &'a Mutex<PinnedStaging>,
    ctx: &CudaContext,
    src: &CudaSlice<T>,
    n_elems: usize,
) -> Result<PendingD2H<'a>> {
    use cudarc::driver::DevicePtr;
    assert!(n_elems <= src.len());
    let n_bytes = n_elems * std::mem::size_of::<T>();
    let u64_len = n_bytes.div_ceil(8);
    let mut staging = slot.lock().unwrap();
    staging.ensure_capacity(u64_len, ctx)?;
    ctx.bind_to_thread()?;
    // The copy writes the slab. Until the slot's event covers it, an early return
    // waits for it: the next holder's bytes would be under a late write.
    // Declared after `staging`, so it drops first. Armed before the call: the
    // driver may have queued the copy and still report an error.
    let mut drain = DrainOnErr {
        stream,
        armed: true,
    };
    // SAFETY: dst is this slot's pinned allocation — stable address (only
    // `ensure_capacity` moves it, and we hold the lock), pinned (registered
    // via cuMemHostAlloc, so the driver DMAs directly, asynchronously).
    // `device_ptr` orders the read after prior writes on `stream`.
    unsafe {
        let (src_ptr, _record) = src.device_ptr(stream);
        cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
            staging.ptr as *mut core::ffi::c_void,
            src_ptr,
            n_bytes,
            stream.cu_stream(),
        )
        .result()?;
    }
    // Re-record the slot's reusable event (created once — per-call
    // cuEventCreate/Destroy convoys the driver lock under load).
    staging.record_event(stream)?;
    drain.armed = false;
    Ok(PendingD2H { staging, n_bytes })
}

/// Best-effort stream drain on error paths: while `armed`, dropping this guard
/// synchronizes the stream. Arm after the first enqueue that reads a
/// pinned-staging slab; defuse once the slab is safe to release. Declared
/// AFTER the slot's `MutexGuard`, it drops first, so an `?`-return can never
/// release the slot with a DMA still reading it.
pub(crate) struct DrainOnErr<'a> {
    pub stream: &'a CudaStream,
    pub armed: bool,
}

impl Drop for DrainOnErr<'_> {
    fn drop(&mut self) {
        if self.armed {
            wait_until_idle(self.stream);
        }
    }
}

/// Waits until nothing queued on `stream` is left to run, also when the context
/// holds an error ([`wait_whatever_is_stored`]).
pub(crate) fn wait_until_idle(stream: &CudaStream) {
    wait_whatever_is_stored(
        || stream.synchronize(),
        // SAFETY: the stream's own handles, alive while it is borrowed.
        || unsafe {
            let _ = cudarc::driver::sys::cuCtxSetCurrent(stream.context().cu_ctx());
            let _ = cudarc::driver::sys::cuStreamSynchronize(stream.cu_stream());
        },
    );
}

/// A wait that has to happen. `wait` is cudarc's, which first returns an error
/// some earlier drop left in the context, and then has not waited: `raw` asks the
/// driver itself. Where that fails too the card or the context is gone, and nothing
/// more can be done.
fn wait_whatever_is_stored(wait: impl FnOnce() -> Result<()>, raw: impl FnOnce()) {
    if wait().is_err() {
        raw();
    }
}

#[cfg(test)]
mod copy_wait_tests {
    use super::*;
    use cudarc::driver::DriverError;
    use cudarc::driver::sys::{self, CUresult};

    const ERROR: DriverError = DriverError(CUresult::CUDA_ERROR_UNKNOWN);

    /// The driver itself is asked only when cudarc's wait returned an error.
    #[test]
    fn the_driver_is_asked_when_the_wait_returned_an_error() {
        for (wait, asked) in [(Ok(()), false), (Err(ERROR), true)] {
            let raw = std::cell::Cell::new(false);
            wait_whatever_is_stored(|| wait, || raw.set(true));
            assert_eq!(raw.get(), asked, "{wait:?}");
        }
    }

    /// ★ Card: with an error stored in the context, which cudarc's own wait returns
    /// without waiting, a guard and a pending read-back still wait for the copies
    /// queued before they drop. (A context of the test's own, so that no other
    /// test meets the stored error.)
    #[test]
    fn a_guard_and_a_pending_read_back_wait_past_a_stored_error() {
        const BYTES: usize = 1 << 30;
        let ctx = CudaContext::new(backend().expect("a card").ordinal()).expect("a context");
        let stream = ctx.new_stream().expect("a stream");
        let src = stream.alloc_zeros::<u8>(BYTES).expect("card memory");
        stream.synchronize().expect("idle");
        let slot = Mutex::new(PinnedStaging::empty());
        let queue = || {
            let pending = async_dtoh_via(&stream, &slot, &ctx, &src, BYTES).expect("queued");
            ctx.record_err::<()>(Err(ERROR));
            pending
        };
        // SAFETY: a query of a live stream.
        let idle = || unsafe { sys::cuStreamQuery(stream.cu_stream()) } == CUresult::CUDA_SUCCESS;

        let pending = queue();
        assert!(!idle(), "the copy is still running");
        assert!(stream.synchronize().is_err(), "the stored error");
        assert!(!idle(), "returned without waiting");
        ctx.record_err::<()>(Err(ERROR));
        drop(pending);
        assert!(idle(), "the pending read-back waited");

        let pending = std::mem::ManuallyDrop::new(queue());
        assert!(!idle(), "the copy is still running");
        drop(DrainOnErr {
            stream: &stream,
            armed: true,
        });
        assert!(idle(), "the guard waited");
        drop(std::mem::ManuallyDrop::into_inner(pending));
    }

    /// ★ Card: a read-back into ordinary host memory returns with its bytes there,
    /// also behind a long copy. `readback::clone_dtoh` and `memcpy_dtoh` rest on it.
    #[test]
    fn a_read_back_into_ordinary_memory_returns_when_it_is_done() {
        const LONG: usize = 1 << 30;
        let ctx = CudaContext::new(backend().expect("a card").ordinal()).expect("a context");
        let stream = ctx.new_stream().expect("a stream");
        let long = stream.alloc_zeros::<u8>(LONG).expect("card memory");
        let slot = Mutex::new(PinnedStaging::empty());
        // SAFETY: a query of a live stream.
        let idle = || unsafe { sys::cuStreamQuery(stream.cu_stream()) } == CUresult::CUDA_SUCCESS;
        for bytes in [32, 64 << 10, (64 << 10) + 1, 1 << 20, 256 << 20] {
            let src = stream.clone_htod(&vec![0xa5u8; bytes]).expect("uploaded");
            stream.synchronize().expect("idle");
            let mut dst = vec![0u8; bytes];
            let pending = async_dtoh_via(&stream, &slot, &ctx, &long, LONG).expect("queued");
            assert!(!idle(), "the long copy is still running");
            crate::readback::memcpy_dtoh(&stream, &src, &mut dst).expect("read back");
            assert!(idle(), "{bytes} bytes: returned before the copy was done");
            assert!(dst.iter().all(|&byte| byte == 0xa5), "{bytes} bytes");
            drop(pending);
        }
    }
}

// ── Per-transfer, double-buffered pinned staging ─────────────────────────────

// Per-transfer staging: the row-major commit's trace upload and its
// retained-LDE download each take a staging pair of their own
// ([`htod_staged`], [`dtoh_staged_into`]) rather than the shared per-worker
// slab of [`htod_via`] / [`async_dtoh_via`], which a test's
// [`set_staging_pairs_override`] can still select.
//
// ⛔ WHY PAIRS. The per-table scheduler's driver threads are not rayon workers,
// so [`Backend::worker_slot`] sends every one of them to slot 0. Through the
// shared slab every driver stages through ONE slab, one single-buffered chunk at
// a time, and a driver copying a retained LDE out holds that slab's mutex for
// the whole host copy while the others queue with the card idle. The slab also
// grows to the largest retained LDE's next power of two and never shrinks, which
// is pinned host memory for the rest of the process.
thread_local! {
    /// The calling thread's override of [`staging_pairs_enabled`], so one test
    /// process can run both paths. `None` is the default, pairs.
    static STAGING_PAIRS_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the calling thread stages the row-major commit's transfers through
/// pairs: its override if set, else yes.
pub fn staging_pairs_enabled() -> bool {
    STAGING_PAIRS_OVERRIDE.with(|o| o.get()).unwrap_or(true)
}

/// Force [`staging_pairs_enabled`] on the calling thread; `None` restores the
/// default.
pub fn set_staging_pairs_override(on: Option<bool>) {
    STAGING_PAIRS_OVERRIDE.with(|o| o.set(on));
}

thread_local! {
    /// The calling thread's [`grid_cap`].
    static GRID_CAP: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The most blocks a long kernel launched from the calling thread may take,
/// its work walked by a grid-stride loop: `None` (the default) launches the
/// full grid. Set by [`with_grid_cap`] around work that runs beside
/// latency-bound kernels, so that it holds at most that many blocks resident
/// and the others find SMs free. The values are the same at any grid.
pub fn grid_cap() -> Option<u32> {
    GRID_CAP.with(|c| c.get())
}

/// `full` blocks, cut to the calling thread's [`grid_cap`] (at least one).
pub fn capped_grid(full: u32) -> u32 {
    match grid_cap() {
        Some(cap) => full.min(cap.max(1)),
        None => full,
    }
}

/// Runs `f` with the calling thread's [`grid_cap`] set to `cap`, the previous
/// cap restored after (also on a panic), so calls nest.
pub fn with_grid_cap<R>(cap: Option<u32>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRID_CAP.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(GRID_CAP.with(|c| c.replace(cap)));
    f()
}

/// Bytes in one staging buffer. A pair holds two.
pub const STAGED_CHUNK_BYTES: usize = 32 << 20;

/// The most pairs a process ever allocates, which bounds the pairs' pinned
/// footprint at `MAX_STAGING_PAIRS × 2 × STAGED_CHUNK_BYTES` = 512 MiB and the
/// number of pinned allocations at sixteen. Pairs are made on demand, lent to
/// one transfer at a time and never freed or grown — the bound whose absence
/// made pre-sized per-worker slabs a measured regression (see the note on
/// pinned-staging size hints in `stark::prover::multi_prove`).
pub const MAX_STAGING_PAIRS: usize = 8;

/// Two fixed-size pinned buffers, each carrying the event of the last DMA that
/// read or wrote it.
struct StagingPair {
    bufs: [PinnedStaging; 2],
}

impl StagingPair {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let mut bufs = [PinnedStaging::empty(), PinnedStaging::empty()];
        for buf in &mut bufs {
            buf.ensure_capacity(STAGED_CHUNK_BYTES / 8, ctx)?;
            buf.event = Some(ctx.new_event(None)?);
        }
        Ok(Self { bufs })
    }
}

/// The pairs not on loan, and how many exist.
#[derive(Default)]
struct StagingPool {
    free: Mutex<Vec<StagingPair>>,
    returned: std::sync::Condvar,
    created: AtomicUsize,
}

impl StagingPool {
    /// A pair for one transfer: a free one, else a new one while fewer than
    /// [`MAX_STAGING_PAIRS`] exist, else the next one handed back. Never nested
    /// (a transfer holds one pair and asks for nothing else while it does), so
    /// the wait cannot deadlock.
    fn lend(&self, ctx: &Arc<CudaContext>) -> Result<PairLoan<'_>> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(pair) = free.pop() {
                return Ok(PairLoan {
                    pool: self,
                    pair: Some(pair),
                });
            }
            if self.created.load(Ordering::Relaxed) < MAX_STAGING_PAIRS {
                // Counted under the lock, so the cap cannot be overshot.
                self.created.fetch_add(1, Ordering::Relaxed);
                drop(free);
                return match StagingPair::new(ctx) {
                    Ok(pair) => Ok(PairLoan {
                        pool: self,
                        pair: Some(pair),
                    }),
                    Err(e) => {
                        self.created.fetch_sub(1, Ordering::Relaxed);
                        Err(e)
                    }
                };
            }
            STAGING_STATS.pair_waits.fetch_add(1, Ordering::Relaxed);
            free = self.returned.wait(free).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Makes pairs until `want` exist (at most [`MAX_STAGING_PAIRS`]) and puts
    /// them in the free list; returns how many this call made. One pair at a
    /// time, the lock not held across a pinned allocation, so a transfer that
    /// lends meanwhile is never kept waiting behind this.
    fn prewarm(&self, ctx: &Arc<CudaContext>, want: usize) -> Result<usize> {
        let want = want.min(MAX_STAGING_PAIRS);
        let mut made = 0;
        loop {
            {
                let _free = self.free.lock().unwrap_or_else(|e| e.into_inner());
                if self.created.load(Ordering::Relaxed) >= want {
                    return Ok(made);
                }
                // Counted under the lock, as `lend` counts, so the cap holds.
                self.created.fetch_add(1, Ordering::Relaxed);
            }
            let pair = match StagingPair::new(ctx) {
                Ok(pair) => pair,
                Err(e) => {
                    self.created.fetch_sub(1, Ordering::Relaxed);
                    return Err(e);
                }
            };
            self.free
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(pair);
            self.returned.notify_one();
            made += 1;
        }
    }
}

/// Makes the staging pairs a later transfer would make on first use, until
/// `want` exist (at most [`MAX_STAGING_PAIRS`]); returns how many this call
/// made. Each pair is two pinned allocations, which take the driver's lock for
/// several milliseconds: a caller that runs this before the transfers that
/// need the pairs takes those allocations out of their windows. The pairs are
/// the ones [`htod_staged`] would make, so nothing a transfer moves changes.
pub fn prewarm_staging_pairs(want: usize) -> Result<usize> {
    let be = backend()?;
    be.ctx.bind_to_thread()?;
    be.staging_pairs.prewarm(&be.ctx, want)
}

/// How many staging pairs exist (made on first use or by
/// [`prewarm_staging_pairs`]).
pub fn staging_pairs_created() -> usize {
    backend().map_or(0, |be| be.staging_pairs.created.load(Ordering::Relaxed))
}

/// A pair on loan to one transfer, handed back when dropped. Every exit path of
/// a transfer leaves no DMA in flight on a buffer without that buffer's event
/// recorded after it, so the next borrower's event waits are enough.
struct PairLoan<'a> {
    pool: &'a StagingPool,
    pair: Option<StagingPair>,
}

impl PairLoan<'_> {
    fn buf(&mut self, k: usize) -> &mut PinnedStaging {
        &mut self.pair.as_mut().expect("present until drop").bufs[k & 1]
    }
}

impl Drop for PairLoan<'_> {
    fn drop(&mut self) {
        if let Some(pair) = self.pair.take() {
            self.pool
                .free
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(pair);
            self.pool.returned.notify_one();
        }
    }
}

/// What the staging surface moved and what its host copies cost, by path —
/// counted on BOTH arms so an A/B reads the same quantities on each. `in` is the
/// commit's trace upload (host memcpy into pinned memory); `out` is the retained
/// LDE's download, timed from the DMA's enqueue to the host holding every value.
struct StagingStats {
    /// `[shared slab, staged]`.
    in_bytes: [AtomicU64; 2],
    in_nanos: [AtomicU64; 2],
    out_bytes: [AtomicU64; 2],
    out_nanos: [AtomicU64; 2],
    pair_waits: AtomicU64,
}

static STAGING_STATS: StagingStats = StagingStats {
    in_bytes: [AtomicU64::new(0), AtomicU64::new(0)],
    in_nanos: [AtomicU64::new(0), AtomicU64::new(0)],
    out_bytes: [AtomicU64::new(0), AtomicU64::new(0)],
    out_nanos: [AtomicU64::new(0), AtomicU64::new(0)],
    pair_waits: AtomicU64::new(0),
};

impl StagingStats {
    fn note_in(&self, staged: bool, bytes: usize, took: std::time::Duration) {
        let i = usize::from(staged);
        self.in_bytes[i].fetch_add(bytes as u64, Ordering::Relaxed);
        self.in_nanos[i].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    fn note_out(&self, staged: bool, bytes: usize, took: std::time::Duration) {
        let i = usize::from(staged);
        self.out_bytes[i].fetch_add(bytes as u64, Ordering::Relaxed);
        self.out_nanos[i].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Record one retained-LDE download taken through the shared slab: `bytes`
/// landed in a host `Vec` `took` after the DMA was queued.
pub fn note_shared_slab_download(bytes: usize, took: std::time::Duration) {
    STAGING_STATS.note_out(false, bytes, took);
}

/// The staging counters as numbers, for a test that asserts a path was taken.
#[derive(Clone, Copy, Debug)]
pub struct StagingTotals {
    pub shared_in_bytes: u64,
    pub staged_in_bytes: u64,
    pub shared_out_bytes: u64,
    pub staged_out_bytes: u64,
    /// Staging pairs allocated so far.
    pub pairs: usize,
    /// Times a transfer waited because every pair was on loan.
    pub pair_waits: u64,
}

/// The staging counters since the process started.
pub fn staging_totals() -> StagingTotals {
    let s = &STAGING_STATS;
    StagingTotals {
        shared_in_bytes: s.in_bytes[0].load(Ordering::Relaxed),
        staged_in_bytes: s.in_bytes[1].load(Ordering::Relaxed),
        shared_out_bytes: s.out_bytes[0].load(Ordering::Relaxed),
        staged_out_bytes: s.out_bytes[1].load(Ordering::Relaxed),
        pairs: backend().map_or(0, |be| be.staging_pairs.created.load(Ordering::Relaxed)),
        pair_waits: s.pair_waits.load(Ordering::Relaxed),
    }
}

// How a preprocessed commit brings its precomputed tree's node buffer to the
// host on a tree-cache miss: through a staging pair
// ([`dtoh_staged_uncounted`]) straight into the host tree's node vector, with
// the multiplicity tree queued behind the last chunk. A test's
// [`set_tree_download_override`] can still take the pageable path: one
// pageable copy into a zeroed byte vector, converted to nodes at the end of
// the commit. The nodes are the same bytes either way; only the transfer
// differs; staged is faster (seconds on a median block).
thread_local! {
    /// The calling thread's override of [`tree_download_staged`], so one test
    /// process can run both paths. `None` is the default, staged.
    static TREE_DOWNLOAD_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the calling thread downloads precomputed trees staged: its override
/// if set, else yes.
pub fn tree_download_staged() -> bool {
    TREE_DOWNLOAD_OVERRIDE.with(|o| o.get()).unwrap_or(true)
}

/// Force [`tree_download_staged`] on the calling thread; `None` restores the
/// default.
pub fn set_tree_download_override(on: Option<bool>) {
    TREE_DOWNLOAD_OVERRIDE.with(|o| o.set(on));
}

/// Precomputed-tree downloads by path (`[pageable, staged]`): trees, bytes, and
/// the time from the tree being built to the host holding every node — the
/// pageable path's zero-fill, copy and conversion to nodes included.
static TREE_DOWNLOADS: [[AtomicU64; 3]; 2] = [
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
];

/// Record one precomputed-tree download of `bytes` that took `took`.
pub fn note_tree_download(staged: bool, bytes: usize, took: std::time::Duration) {
    let c = &TREE_DOWNLOADS[usize::from(staged)];
    c[0].fetch_add(1, Ordering::Relaxed);
    c[1].fetch_add(bytes as u64, Ordering::Relaxed);
    c[2].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
}

/// The precomputed-tree download counters, `[pageable, staged]` each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeDownloadTotals {
    pub trees: [u64; 2],
    pub bytes: [u64; 2],
    pub nanos: [u64; 2],
}

impl TreeDownloadTotals {
    /// What moved between `earlier` and `self`.
    pub fn since(&self, earlier: &Self) -> Self {
        let d = |a: [u64; 2], b: [u64; 2]| [a[0] - b[0], a[1] - b[1]];
        Self {
            trees: d(self.trees, earlier.trees),
            bytes: d(self.bytes, earlier.bytes),
            nanos: d(self.nanos, earlier.nanos),
        }
    }

    /// One line: `pageable <n> trees <GB> in <s> (<GB/s>) | staged …`.
    pub fn line(&self) -> String {
        let one = |i: usize| {
            let gb = self.bytes[i] as f64 / 1e9;
            let s = self.nanos[i] as f64 / 1e9;
            format!(
                "{} {} trees {gb:.2} GB in {s:.2} s ({:.2} GB/s)",
                ["pageable", "staged"][i],
                self.trees[i],
                if s > 0.0 { gb / s } else { 0.0 }
            )
        };
        format!("{} | {}", one(0), one(1))
    }
}

/// The precomputed-tree download counters since the process started.
pub fn tree_download_totals() -> TreeDownloadTotals {
    let load = |k: usize| {
        [
            TREE_DOWNLOADS[0][k].load(Ordering::Relaxed),
            TREE_DOWNLOADS[1][k].load(Ordering::Relaxed),
        ]
    };
    TreeDownloadTotals {
        trees: load(0),
        bytes: load(1),
        nanos: load(2),
    }
}

#[cfg(test)]
mod tree_download_tests {
    use super::{TreeDownloadTotals, set_tree_download_override, tree_download_staged};

    /// The staged download is the default; a thread's override takes either
    /// path and `None` restores the default.
    #[test]
    fn staged_is_the_default() {
        assert!(
            tree_download_staged(),
            "the default must be the staged download"
        );
        set_tree_download_override(Some(false));
        assert!(!tree_download_staged());
        set_tree_download_override(None);
        assert!(tree_download_staged());
    }

    #[test]
    fn totals_subtract_and_print_per_path() {
        let earlier = TreeDownloadTotals {
            trees: [1, 2],
            bytes: [1_000_000_000, 0],
            nanos: [500_000_000, 0],
        };
        let now = TreeDownloadTotals {
            trees: [3, 2],
            bytes: [5_000_000_000, 0],
            nanos: [2_500_000_000, 0],
        };
        let d = now.since(&earlier);
        assert_eq!(d.trees, [2, 0]);
        assert_eq!(
            d.line(),
            "pageable 2 trees 4.00 GB in 2.00 s (2.00 GB/s) | staged 0 trees 0.00 GB in 0.00 s (0.00 GB/s)"
        );
    }
}

/// The shared slabs' pinned footprint, LDE staging and Merkle hashes together:
/// `(bytes, slots allocated, slots busy)`. A slab grows to a power of two and
/// never shrinks, so this is its high-water so far. A slot another thread holds
/// right now is counted as busy, not waited for.
fn shared_slab_footprint(be: &Backend) -> (u64, usize, usize) {
    slab_footprint(be.pinned_staging.iter().chain(&be.pinned_hashes))
}

/// [`shared_slab_footprint`] over any set of slots.
fn slab_footprint<'a>(
    slots: impl Iterator<Item = &'a Mutex<PinnedStaging>>,
) -> (u64, usize, usize) {
    let (mut bytes, mut allocated, mut busy) = (0u64, 0usize, 0usize);
    for slot in slots {
        let elems = match slot.try_lock() {
            Ok(s) => s.capacity_elems,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().capacity_elems,
            Err(std::sync::TryLockError::WouldBlock) => {
                busy += 1;
                continue;
            }
        };
        if elems > 0 {
            allocated += 1;
            bytes += (elems * std::mem::size_of::<u64>()) as u64;
        }
    }
    (bytes, allocated, busy)
}

/// One line for the log: the staging surface's traffic and host-copy seconds per
/// path since the process started, the staging pairs' pool size and waits, and the
/// shared slabs' pinned footprint (what the retained-LDE downloads grow while
/// the shared-slab path is taken).
pub fn staging_report() -> String {
    staging_line(
        backend().map_or(0, |be| be.staging_pairs.created.load(Ordering::Relaxed)),
        backend().map_or((0, 0, 0), shared_slab_footprint),
    )
}

/// [`staging_report`]'s line from the counters, the pairs allocated and the
/// shared slabs' `(bytes, slots allocated, slots busy)`.
fn staging_line(pairs: usize, (slab_bytes, slabs, busy): (u64, usize, usize)) -> String {
    let s = &STAGING_STATS;
    let gb = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e9;
    let secs = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e9;
    let rate = |b: &AtomicU64, t: &AtomicU64| {
        let t = secs(t);
        if t > 0.0 { gb(b) / t } else { 0.0 }
    };
    format!(
        "staging: upload shared-slab {:.2} GB in {:.2} s memcpy ({:.1} GB/s) · staged {:.2} GB in \
         {:.2} s ({:.1} GB/s) | retained-LDE download shared-slab {:.2} GB in {:.2} s ({:.1} GB/s) · \
         staged {:.2} GB in {:.2} s ({:.1} GB/s) | staging pairs {} of {MAX_STAGING_PAIRS} · waits {} \
         | shared slabs pinned {:.2} GiB in {} slot(s), {} busy",
        gb(&s.in_bytes[0]),
        secs(&s.in_nanos[0]),
        rate(&s.in_bytes[0], &s.in_nanos[0]),
        gb(&s.in_bytes[1]),
        secs(&s.in_nanos[1]),
        rate(&s.in_bytes[1], &s.in_nanos[1]),
        gb(&s.out_bytes[0]),
        secs(&s.out_nanos[0]),
        rate(&s.out_bytes[0], &s.out_nanos[0]),
        gb(&s.out_bytes[1]),
        secs(&s.out_nanos[1]),
        rate(&s.out_bytes[1], &s.out_nanos[1]),
        pairs,
        s.pair_waits.load(Ordering::Relaxed),
        slab_bytes as f64 / (1u64 << 30) as f64,
        slabs,
        busy,
    )
}

/// Host→device copy through a staging pair of its own, double-buffered: the
/// host fills one buffer while the previous chunk's DMA drains the other.
///
/// Returns once the LAST chunk is queued, without waiting for it: every host
/// read of `src_host` is done by then, so it is reusable on return, and work
/// the caller queues on `stream` next is ordered behind the copy. The buffers
/// stay safe because each carries the event of the DMA that last read it, and
/// whoever refills one — this call two chunks on, or the pair's next borrower on
/// any stream — waits on that event first.
///
/// Under a test's [`set_staging_pairs_override`] the upload takes [`htod_via`] instead.
pub fn htod_staged<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<CudaStream>,
    src_host: &[T],
    dst: &mut cudarc::driver::CudaViewMut<'_, T>,
) -> Result<()> {
    use cudarc::driver::DevicePtrMut;
    assert!(
        dst.len() >= src_host.len(),
        "htod_staged: destination shorter than source"
    );
    let elem_size = std::mem::size_of::<T>();
    assert!(
        elem_size <= STAGED_CHUNK_BYTES,
        "htod_staged: an element larger than a staging buffer"
    );
    let n_elems = src_host.len();
    if std::mem::size_of_val(src_host) == 0 {
        return Ok(());
    }
    // A source page-locked in place ([`crate::registered`]) skips the staging
    // copy: the same bytes to the same offsets, as direct DMAs. With nothing
    // registered (the default) this is one atomic load.
    if crate::registered::any()
        && let Some(plan) = crate::registered::direct_plan(
            src_host.as_ptr() as *const u8,
            std::mem::size_of_val(src_host),
        )
    {
        return htod_direct(stream, src_host, dst, &plan);
    }
    // Whole elements per chunk, so a `T` never straddles two buffers.
    let chunk_elems = STAGED_CHUNK_BYTES / elem_size.max(1);

    let be = backend()?;
    let mut loan = be.staging_pairs.lend(&be.ctx)?;
    be.ctx.bind_to_thread()?;
    // SAFETY: `device_ptr_mut` yields the destination's base address and orders
    // the writes on `stream`; `dst.len() >= src_host.len()` (asserted), so every
    // chunk's range lies inside `dst`.
    let (dst_base, _record) = dst.device_ptr_mut(stream);
    // Declared after `loan`, so it drops FIRST: a DMA queued but not yet covered
    // by its buffer's event is drained before the pair can be lent again.
    let mut drain = DrainOnErr {
        stream,
        armed: false,
    };
    let src = src_host.as_ptr() as *const u8;
    let (mut elem_off, mut k) = (0usize, 0usize);
    while elem_off < n_elems {
        let this_elems = (n_elems - elem_off).min(chunk_elems);
        let this_bytes = this_elems * elem_size;
        let byte_off = elem_off * elem_size;
        let buf = loan.buf(k);
        // The DMA that last read this buffer — two chunks back, or the previous
        // borrower's — lands before the host overwrites it.
        buf.sync_event()?;
        // SAFETY: the buffer holds `STAGED_CHUNK_BYTES >= this_bytes`, and its
        // last reader has landed (above), so nothing reads it while it is filled.
        unsafe {
            let copy_t0 = std::time::Instant::now();
            std::ptr::copy_nonoverlapping(src.add(byte_off), buf.ptr as *mut u8, this_bytes);
            STAGING_STATS.note_in(true, this_bytes, copy_t0.elapsed());
            let r = cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                dst_base + byte_off as u64,
                buf.ptr as *const core::ffi::c_void,
                this_bytes,
                stream.cu_stream(),
            )
            .result();
            // Armed even on failure: the driver may have queued the copy before
            // reporting the error.
            drain.armed = true;
            r?;
        }
        buf.record_event(stream)?;
        // The buffer's event now covers the DMA, for whoever refills it next.
        drain.armed = false;
        elem_off += this_elems;
        k += 1;
    }
    Ok(())
}

/// [`htod_staged`] for a source page-locked in place: each segment of `plan`
/// ([`crate::registered::direct_plan`]) one `cuMemcpyHtoDAsync` straight from
/// the source, then the stream synchronized, so the call returns with every
/// byte landed, as the staged path's caller may free the source on return.
fn htod_direct<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<CudaStream>,
    src_host: &[T],
    dst: &mut cudarc::driver::CudaViewMut<'_, T>,
    plan: &[crate::registered::Segment],
) -> Result<()> {
    use cudarc::driver::DevicePtrMut;
    let be = backend()?;
    be.ctx.bind_to_thread()?;
    // SAFETY: as in `htod_staged`: `dst.len() >= src_host.len()` (asserted by
    // the caller), and every segment lies inside the source's byte range.
    let (dst_base, _record) = dst.device_ptr_mut(stream);
    let mut drain = DrainOnErr {
        stream,
        armed: false,
    };
    let src = src_host.as_ptr() as *const u8;
    for s in plan {
        // SAFETY: `s.off + s.len <= size_of_val(src_host)` by the plan's
        // construction; the source stays alive until the synchronize below.
        let r = unsafe {
            cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                dst_base + s.off as u64,
                src.add(s.off) as *const core::ffi::c_void,
                s.len,
                stream.cu_stream(),
            )
            .result()
        };
        drain.armed = true;
        r?;
    }
    stream.synchronize()?;
    drain.armed = false;
    crate::registered::note_direct(std::mem::size_of_val(src_host));
    Ok(())
}

/// Device→host copy of `n` `u64`s from device address `src` into `dst`, through
/// a staging pair of its own: two chunks in flight while the host copies each
/// landed one straight into `dst`'s spare capacity, with no zero-fill pass. `dst`
/// must be empty; on `Ok` it holds exactly the `n` values, and every DMA of this
/// call has landed.
///
/// `after_last_enqueue` runs exactly once, as soon as the LAST chunk's DMA is
/// queued on `stream` — the first moment the caller may queue work that
/// overwrites the source, such as the retained LDE's in-place transpose — and
/// its value is returned. It does not run if an earlier step fails.
///
/// # Safety
/// `src` must address at least `n` `u64`s of one live device allocation whose
/// writers are all ordered before this call on `stream`. Nothing may write them
/// before `after_last_enqueue` runs; work queued on `stream` from then on is
/// ordered behind the reads, and the allocation must outlive them (a
/// stream-ordered free on `stream` does).
pub unsafe fn dtoh_staged_into<R>(
    stream: &Arc<CudaStream>,
    src: cudarc::driver::sys::CUdeviceptr,
    n: usize,
    dst: &mut Vec<u64>,
    after_last_enqueue: impl FnOnce() -> Result<R>,
) -> Result<R> {
    if n == 0 {
        assert!(dst.is_empty(), "dtoh_staged_into: dst must start empty");
        return after_last_enqueue();
    }
    let started = std::time::Instant::now();
    // SAFETY: the caller's contract is `dtoh_staged_uncounted`'s, for `u64`s.
    let result = unsafe { dtoh_staged_uncounted(stream, src, n, dst, after_last_enqueue) }?;
    STAGING_STATS.note_out(true, n * 8, started.elapsed());
    Ok(result)
}

/// [`dtoh_staged_into`] for any plain element type, and counted by its caller
/// instead of in the retained-LDE download's counters: the same pair, chunks and
/// ordering, with `n` counting `T`s. `T`'s size must divide
/// [`STAGED_CHUNK_BYTES`], so no element straddles two chunks.
///
/// # Safety
/// As [`dtoh_staged_into`], with `src` addressing at least `n` `T`s, and every
/// bit pattern the device wrote there a valid `T` (plain data).
pub unsafe fn dtoh_staged_uncounted<T: Copy, R>(
    stream: &Arc<CudaStream>,
    src: cudarc::driver::sys::CUdeviceptr,
    n: usize,
    dst: &mut Vec<T>,
    after_last_enqueue: impl FnOnce() -> Result<R>,
) -> Result<R> {
    assert!(dst.is_empty(), "dtoh_staged_into: dst must start empty");
    let size = std::mem::size_of::<T>();
    assert!(
        size > 0 && STAGED_CHUNK_BYTES.is_multiple_of(size),
        "dtoh_staged_into: the element size must divide the chunk"
    );
    if n == 0 {
        return after_last_enqueue();
    }
    dst.reserve_exact(n);
    let chunk = STAGED_CHUNK_BYTES / size;
    let n_chunks = n.div_ceil(chunk);
    let chunk_len = |k: usize| (n - k * chunk).min(chunk);

    let be = backend()?;
    let mut loan = be.staging_pairs.lend(&be.ctx)?;
    be.ctx.bind_to_thread()?;
    // ⛔ Declared after `loan`, so it drops FIRST, and armed from the first
    // enqueue to the last landing: a DMA WRITES the pinned buffer, and a pair
    // handed back with one in flight would let it land in the next borrower's
    // data. Every early return drains the stream before the pair is lent again.
    let mut drain = DrainOnErr {
        stream,
        armed: false,
    };
    let mut after = Some(after_last_enqueue);
    let mut result = None;
    let mut next = 0usize;
    for k in 0..n_chunks {
        // Keep two chunks in flight: queue up to chunk `k + 1`.
        while next < n_chunks && next < k + 2 {
            let buf = loan.buf(next);
            // Whatever last touched this buffer — this call's chunk `next - 2`,
            // already copied out, or the previous borrower's DMA — is done.
            buf.sync_event()?;
            // SAFETY: the buffer holds `STAGED_CHUNK_BYTES >= chunk_len(next) *
            // size`, nothing reads or writes it (above), and the source range
            // lies inside the caller's `n` values.
            unsafe {
                let r = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    buf.ptr as *mut core::ffi::c_void,
                    src + (next * chunk * size) as u64,
                    chunk_len(next) * size,
                    stream.cu_stream(),
                )
                .result();
                drain.armed = true;
                r?;
            }
            buf.record_event(stream)?;
            next += 1;
            if next == n_chunks {
                let queue_behind = after.take().expect("the last chunk is queued once");
                result = Some(queue_behind()?);
            }
        }
        let buf = loan.buf(k);
        buf.sync_event()?;
        // SAFETY: the event orders this chunk's DMA before the read; `dst` has
        // capacity for `n` values (reserved above) and chunk `k` covers
        // `[k * chunk, k * chunk + chunk_len(k))`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.ptr as *const T,
                dst.as_mut_ptr().add(k * chunk),
                chunk_len(k),
            );
        }
    }
    // Every chunk landed and was copied: nothing of this call is in flight.
    drain.armed = false;
    // SAFETY: the loop wrote all `n` values.
    unsafe { dst.set_len(n) };
    Ok(result.expect("the closure ran at the last enqueue"))
}

impl PendingD2H<'_> {
    /// Number of bytes the copy deposits.
    pub fn len_bytes(&self) -> usize {
        self.n_bytes
    }

    /// Block until the copy lands, then read the pinned bytes through `f`.
    /// Consumes the pending (releasing the staging slot when `f` returns).
    pub fn wait_and_read<R>(self, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        self.staging
            .event
            .as_ref()
            .expect("recorded by async_dtoh_via")
            .synchronize()?;
        // SAFETY: event completion orders the DMA before this read; the slab
        // is exclusively ours while the guard lives.
        let bytes =
            unsafe { std::slice::from_raw_parts(self.staging.ptr as *const u8, self.n_bytes) };
        Ok(f(bytes))
    }

    /// Wait and copy the bytes out into `dst` (pageable is fine — this is a
    /// plain host memcpy at RAM speed, not a DMA target).
    pub fn wait_into_bytes(self, dst: &mut [u8]) -> Result<()> {
        assert_eq!(dst.len(), self.n_bytes);
        self.wait_and_read(|src| dst.copy_from_slice(src))
    }

    /// Wait and copy out as u64s. `dst.len() * 8` must equal the copied bytes.
    pub fn wait_into_u64(self, dst: &mut [u64]) -> Result<()> {
        assert_eq!(dst.len() * 8, self.n_bytes);
        self.staging
            .event
            .as_ref()
            .expect("recorded by async_dtoh_via")
            .synchronize()?;
        // SAFETY: as in `wait_and_read`; the slab is u64-aligned by
        // construction.
        let src = unsafe { std::slice::from_raw_parts(self.staging.ptr as *const u64, dst.len()) };
        dst.copy_from_slice(src);
        Ok(())
    }
}

// ── Pooled events for handle-readiness tracking ──────────────────────────────

/// A pre-created CUDA event borrowed from the backend's free-list; returns
/// itself to the list on drop. Used as the `ready` marker on device-resident
/// handles (`GpuLdeBase`/`GpuLdeExt3`) so consumers on other streams can wait
/// device-side (`stream.wait`) instead of the producer host-blocking in a
/// final synchronize. Pooled because a mid-prove cuEventCreate convoys the
/// driver lock (see `PinnedStaging::record_event`).
pub struct PooledEvent {
    event: Option<cudarc::driver::CudaEvent>,
    /// The backend whose pool (and context) the event belongs to.
    slot: CardId,
}

impl PooledEvent {
    pub fn event(&self) -> &cudarc::driver::CudaEvent {
        self.event.as_ref().expect("present until drop")
    }
}

impl Drop for PooledEvent {
    fn drop(&mut self) {
        if let (Some(ev), Ok(be)) = (self.event.take(), self.slot.backend()) {
            be.event_pool.lock().unwrap().push(ev);
        }
    }
}

impl Backend {
    /// Take a pre-created event from the pool (creating one only if the pool
    /// ran dry, which should not happen in a normal prove).
    pub fn take_event(&self) -> Result<PooledEvent> {
        let ev = match self.event_pool.lock().unwrap().pop() {
            Some(ev) => ev,
            None => self.ctx.new_event(None)?,
        };
        Ok(PooledEvent {
            event: Some(ev),
            slot: CardId::of(self),
        })
    }
}

#[cfg(test)]
mod device_fallback_counter_tests {
    use super::{device_fallbacks, note_device_fallback, reset_device_fallbacks};
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    /// The counter is process-wide, so a test asserting an absolute value
    /// serialises against anything else in this binary that might move it.
    static COUNTER: Mutex<()> = Mutex::new(());

    /// The plumbing, card-free: a bump reads as one, bumps accumulate, and a
    /// reset reads as zero. This is the CONTROL for the box test — if
    /// `note`/`device_fallbacks`/`reset` did not agree here, no site test could
    /// be trusted.
    #[test]
    fn note_bumps_read_and_reset_zeroes() {
        let _g = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
        reset_device_fallbacks();
        assert_eq!(device_fallbacks(), 0, "reset must zero the counter");
        note_device_fallback();
        assert_eq!(device_fallbacks(), 1, "one note reads one");
        note_device_fallback();
        assert_eq!(device_fallbacks(), 2, "notes accumulate");
        reset_device_fallbacks();
        assert_eq!(device_fallbacks(), 0, "reset must zero it again");
    }

    /// ⛔ THE UNDRIVEN SITES' FALSIFIER. The box test drives ONE site
    /// (`DeviceColumns::upload`); this arm is what lets the others fail without
    /// a card fixture each. `note_device_fallback` must be CALLED at exactly the
    /// eight sumcheck, gkr and columns sites the counter's doc enumerates —
    /// three in `sumcheck.rs`, one in `gkr.rs`, four in `columns.rs`. Removing
    /// the call at ANY of them changes the tuple and reddens this test by name,
    /// which localises the loss to the file it happened in. The sites in
    /// `card_rows.rs` (two) and `fill.rs` (one) are not counted by this census,
    /// and `multilinear::gpu`'s GKR tree has its own census there.
    ///
    /// The pattern carries the `crate::device::` prefix so it counts CALLS and
    /// never the definition (`pub fn note_device_fallback`).
    #[test]
    fn note_device_fallback_is_called_at_exactly_the_eight_argue_sites() {
        const PATTERN: &str = "crate::device::note_device_fallback()";
        let sumcheck = include_str!("sumcheck.rs").matches(PATTERN).count();
        let gkr = include_str!("gkr.rs").matches(PATTERN).count();
        let columns = include_str!("columns.rs").matches(PATTERN).count();
        assert_eq!(
            (sumcheck, gkr, columns),
            (3, 1, 4),
            "the argue-surface device-fallback counter must be bumped at exactly \
             the eight sites the counter's doc names: sumcheck ×3, gkr ×1, \
             columns ×4 (found sumcheck {sumcheck}, gkr {gkr}, columns {columns})"
        );
    }

    /// The reservation high-water is a MONOTONE peak: it takes the max, so a
    /// smaller rise never lowers it and a larger one raises it. Card-free — it
    /// exercises `note_reserved` directly (the same call `reserve`/`grow` make on
    /// every successful rise of `be.reserved`), so a peak that failed to track
    /// would show here before any card run relied on the number.
    #[test]
    fn reserved_high_water_keeps_the_max() {
        let peaks = super::LedgerPeaks::default();
        let peak = |p: &super::LedgerPeaks| p.reserved.load(Ordering::Relaxed);
        assert_eq!(peak(&peaks), 0, "a new ledger's peak is zero");
        peaks.note(100);
        assert_eq!(peak(&peaks), 100, "the first rise sets the peak");
        peaks.note(50);
        assert_eq!(peak(&peaks), 100, "a smaller rise must not lower it");
        peaks.note(200);
        assert_eq!(peak(&peaks), 200, "a larger rise raises it");
        assert_eq!(
            peaks.window.load(Ordering::Relaxed),
            200,
            "the window keeps the same peak"
        );
    }
}

#[cfg(test)]
mod staging_report_tests {
    use super::{PinnedStaging, slab_footprint, staging_line};
    use std::sync::Mutex;

    /// A slot claiming `elems` of capacity with no allocation behind it: the
    /// null pointer keeps `Drop` from freeing anything.
    fn slot(elems: usize) -> Mutex<PinnedStaging> {
        let mut s = PinnedStaging::empty();
        s.capacity_elems = elems;
        Mutex::new(s)
    }

    /// Card-free: the footprint sums the allocated slots' bytes and skips empty
    /// ones, counts a slot someone holds as busy instead of waiting for it, and
    /// still reads a poisoned one.
    #[test]
    fn the_slab_footprint_counts_allocated_busy_and_poisoned_slots() {
        let slots = [
            slot(0),
            slot(1 << 20),
            slot(1 << 29),
            slot(1 << 20),
            slot(1 << 22),
        ];
        assert_eq!(slab_footprint(slots[..1].iter()), (0, 0, 0));
        assert_eq!(
            slab_footprint(slots[..3].iter()),
            (((1 << 20) + (1 << 29)) * 8, 2, 0)
        );
        let _held = slots[3].lock().unwrap();
        std::thread::scope(|s| {
            let _ = s
                .spawn(|| {
                    let _g = slots[4].lock().unwrap();
                    panic!("poisoning the slot on purpose");
                })
                .join();
        });
        assert!(slots[4].is_poisoned());
        assert_eq!(
            slab_footprint(slots.iter()),
            (((1 << 20) + (1 << 29) + (1 << 22)) * 8, 3, 1)
        );
    }

    /// The line's shape is a contract with the box scripts that parse it: four
    /// `<x> GB in` figures (upload shared, staged; download shared, staged), then
    /// the slab segment last, in GiB.
    #[test]
    fn the_staging_line_ends_with_the_shared_slab_footprint() {
        let line = staging_line(6, (4 << 30, 2, 1));
        assert_eq!(line.matches(" GB in ").count(), 4, "{line}");
        assert!(line.contains("| staging pairs 6 of 8 · waits "), "{line}");
        assert!(
            line.ends_with(" | shared slabs pinned 4.00 GiB in 2 slot(s), 1 busy"),
            "{line}"
        );
    }
}

#[cfg(test)]
mod grid_cap_tests {
    use super::{capped_grid, grid_cap, with_grid_cap};

    /// No cap: the full grid. A cap cuts it, never below one block, nests,
    /// and is restored after its closure, a panic included.
    #[test]
    fn a_grid_cap_cuts_the_grid_nests_and_is_restored() {
        assert_eq!((grid_cap(), capped_grid(65_536)), (None, 65_536));
        with_grid_cap(Some(85), || {
            assert_eq!(capped_grid(65_536), 85);
            assert_eq!(capped_grid(12), 12, "a grid under the cap keeps its size");
            with_grid_cap(Some(0), || {
                assert_eq!(capped_grid(65_536), 1, "at least one block")
            });
            with_grid_cap(None, || assert_eq!(capped_grid(65_536), 65_536));
            assert_eq!(grid_cap(), Some(85), "the outer cap restored");
        });
        assert_eq!(grid_cap(), None);
        let caught = std::panic::catch_unwind(|| with_grid_cap(Some(3), || panic!("inside")));
        assert!(caught.is_err());
        assert_eq!(grid_cap(), None, "restored after a panic");
        std::thread::spawn(|| assert_eq!(grid_cap(), None, "a new thread starts uncapped"))
            .join()
            .expect("thread");
    }
}

#[cfg(test)]
mod two_card_openings_tests {
    use super::{
        DeviceRole, MAIN_PLACEMENT, RolePlacement, TwoCardOpenings, current_role, enter_role,
        on_openings_card, placement_for, set_two_card_openings_for_test, two_card_openings,
    };

    const SETTINGS: [TwoCardOpenings; 3] = [
        TwoCardOpenings::Auto,
        TwoCardOpenings::Off,
        TwoCardOpenings::Forced,
    ];

    /// Every role but the openings is card 0's under every setting and card
    /// count, and without a card nothing moves.
    #[test]
    fn the_main_role_and_a_cardless_process_are_card_0_always() {
        for setting in SETTINGS {
            for cards in 0..4 {
                assert_eq!(
                    placement_for(DeviceRole::Main, setting, cards),
                    MAIN_PLACEMENT
                );
            }
            assert_eq!(
                placement_for(DeviceRole::Openings, setting, 0),
                MAIN_PLACEMENT
            );
        }
    }

    /// The openings' table: one card leaves them on card 0's backend unless
    /// forced (a second backend on card 0); two cards or more put them on card
    /// 1 unless off.
    #[test]
    fn the_openings_go_to_card_1_with_two_cards_unless_off() {
        let card1 = RolePlacement {
            slot: 1,
            ordinal: 1,
        };
        let second_on_card0 = RolePlacement {
            slot: 1,
            ordinal: 0,
        };
        let o = DeviceRole::Openings;
        assert_eq!(placement_for(o, TwoCardOpenings::Auto, 1), MAIN_PLACEMENT);
        assert_eq!(placement_for(o, TwoCardOpenings::Off, 1), MAIN_PLACEMENT);
        assert_eq!(
            placement_for(o, TwoCardOpenings::Forced, 1),
            second_on_card0
        );
        for cards in 2..5 {
            assert_eq!(placement_for(o, TwoCardOpenings::Auto, cards), card1);
            assert_eq!(placement_for(o, TwoCardOpenings::Forced, cards), card1);
            assert_eq!(
                placement_for(o, TwoCardOpenings::Off, cards),
                MAIN_PLACEMENT
            );
        }
    }

    #[test]
    fn the_two_card_knob_reads_its_words_and_refuses_the_rest() {
        assert_eq!(
            TwoCardOpenings::parse(None),
            Ok(TwoCardOpenings::Off),
            "off by default"
        );
        assert_eq!(
            TwoCardOpenings::parse(Some("auto")),
            Ok(TwoCardOpenings::Auto)
        );
        assert_eq!(
            TwoCardOpenings::parse(Some(" 0 ")),
            Ok(TwoCardOpenings::Off)
        );
        assert_eq!(
            TwoCardOpenings::parse(Some("1")),
            Ok(TwoCardOpenings::Forced)
        );
        for bad in ["", "on", "2", "yes"] {
            let err = TwoCardOpenings::parse(Some(bad)).expect_err(bad);
            assert!(err.contains("LAMBDA_VM_TWO_CARD_OPENINGS"), "{err}");
        }
    }

    /// A role lasts while its guard lives, nests, and is the thread's alone.
    #[test]
    fn a_role_is_the_threads_and_its_guard_restores_it() {
        assert_eq!(current_role(), DeviceRole::Main);
        {
            let _outer = enter_role(DeviceRole::Openings);
            assert_eq!(current_role(), DeviceRole::Openings);
            std::thread::spawn(|| {
                assert_eq!(current_role(), DeviceRole::Main, "a new thread is Main")
            })
            .join()
            .expect("thread");
            {
                let _inner = enter_role(DeviceRole::Main);
                assert_eq!(current_role(), DeviceRole::Main);
            }
            assert_eq!(current_role(), DeviceRole::Openings);
        }
        assert_eq!(current_role(), DeviceRole::Main);
    }

    /// ★ Card, run alone. Two backends keep their own per-card state: the
    /// BLAKE3 WHIR kernels and the root tables are each backend's own objects;
    /// a reservation made in the openings' role is the second backend's (its
    /// ledger and its peak, not card 0's) and goes back there when dropped on
    /// a card-0 thread. Forced on one card, or on card 1 with two. On one card
    /// the two backends share the device's primary context, so this shows the
    /// caches are per backend, not that card 1's launches work: only a
    /// two-card run shows that.
    #[test]
    #[ignore = "card: run alone"]
    fn each_backend_keeps_its_own_kernels_tables_and_ledger() {
        use super::{CardId, backend, main_backend, reserve};
        let setting = if super::card_count() >= 2 {
            TwoCardOpenings::Auto
        } else {
            TwoCardOpenings::Forced
        };
        set_two_card_openings_for_test(Some(setting));
        let main = main_backend().expect("card 0");
        let second = {
            let _role = enter_role(DeviceRole::Openings);
            backend().expect("the second backend")
        };
        assert!(!std::ptr::eq(main, second), "two backends");
        assert_eq!(CardId::of(second), CardId::SECOND);
        let k0 = crate::blake3_whir::kernels().expect("card 0's kernels") as *const _;
        let k1 = {
            let _role = enter_role(DeviceRole::Openings);
            crate::blake3_whir::kernels().expect("the second's kernels") as *const _
        };
        assert_ne!(k0, k1, "one set of kernels for two backends");
        let t0 = crate::lde_cm::root_tables(main).expect("card 0's tables") as *const _;
        let t1 = crate::lde_cm::root_tables(second).expect("the second's tables") as *const _;
        assert_ne!(t0, t1, "one set of root tables for two backends");
        const MIB: u64 = 1 << 20;
        let (m0, s0) = (main.reserved_bytes(), second.reserved_bytes());
        let r = std::thread::spawn(|| {
            let _role = enter_role(DeviceRole::Openings);
            super::reset_window_high_water();
            reserve(MIB)
        })
        .join()
        .expect("thread")
        .expect("the second backend has a MiB");
        assert_eq!(
            (main.reserved_bytes(), second.reserved_bytes()),
            (m0, s0 + MIB)
        );
        assert!(
            second
                .peaks
                .window
                .load(std::sync::atomic::Ordering::Relaxed)
                >= s0 + MIB,
            "the second backend's own peak"
        );
        drop(r);
        assert_eq!((main.reserved_bytes(), second.reserved_bytes()), (m0, s0));
        set_two_card_openings_for_test(None);
    }

    /// Off, the openings' work runs as before: on the caller's thread, in its
    /// role, and no rayon pool of their own is made.
    #[test]
    fn off_the_openings_run_on_the_callers_thread_unchanged() {
        set_two_card_openings_for_test(Some(TwoCardOpenings::Off));
        assert!(!two_card_openings());
        let caller = std::thread::current().id();
        let (thread, role) = on_openings_card(|| (std::thread::current().id(), current_role()));
        set_two_card_openings_for_test(None);
        assert_eq!(thread, caller);
        assert_eq!(role, DeviceRole::Main);
    }
}

/// ★ The source scan (the per-card rule): device-bound state
/// lives per backend, never one per process. Host-only: it reads this crate's
/// sources, so a new cache of kernels or device buffers in a plain `static`,
/// a function attribute set outside a backend's start, or a new process-wide
/// `Once` / `OnceLock` fails here before any card run.
#[cfg(test)]
mod device_state_scan_tests {
    /// Every `.rs` under this crate's `src`, nested modules included: (path
    /// relative to `src`, text).
    fn sources() -> Vec<(String, String)> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut out: Vec<(String, String)> = Vec::new();
        let mut dirs = vec![root.clone()];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).expect("the crate's src") {
                let p = entry.expect("a directory entry").path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let name = p
                        .strip_prefix(&root)
                        .expect("under src")
                        .to_string_lossy()
                        .into_owned();
                    out.push((name, std::fs::read_to_string(&p).expect("a source file")));
                }
            }
        }
        out.sort();
        assert!(out.len() >= 30, "found only {} source files", out.len());
        out
    }

    /// Every `static NAME: TYPE` line of `text` outside comments: (name, the
    /// type up to its `=`).
    fn statics(text: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for line in text.lines() {
            let t = line.trim_start();
            if t.starts_with("//") {
                continue;
            }
            let rest = ["pub static ", "pub(crate) static ", "static "]
                .iter()
                .find_map(|p| t.strip_prefix(p));
            let Some(rest) = rest else { continue };
            let Some((name, ty)) = rest.split_once(':') else {
                continue;
            };
            let name = name.trim();
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
            {
                continue;
            }
            let ty = ty.split('=').next().unwrap_or("").trim().to_string();
            out.push((name.to_string(), ty));
        }
        out
    }

    /// Words that name a device-bound object (or a holder of one).
    const DEVICE_TYPES: [&str; 10] = [
        "CudaFunction",
        "CudaModule",
        "CudaSlice",
        "CudaEvent",
        "CUevent",
        "Kernels",
        "Module",
        "RootTables",
        "Staging",
        "Place",
    ];

    fn names_a_word(ty: &str, word: &str) -> bool {
        ty.match_indices(word).any(|(at, _)| {
            let before = ty[..at].chars().next_back();
            let after = ty[at + word.len()..].chars().next();
            !before.is_some_and(|c| c.is_alphanumeric() || c == '_')
                && !after.is_some_and(|c| c.is_alphanumeric() || c == '_')
        })
    }

    /// A process-wide static holding device objects keeps them per backend:
    /// a `PerBackend` cell or (listed here,
    /// with why) a pool whose objects record their own context.
    #[test]
    fn no_device_object_in_a_process_wide_static() {
        // The read-back staging pool: each buffer records the context it was
        // made in, and a thread takes only its stream's context's.
        const RECORD_THEIR_OWNER: [(&str, &str); 1] = [("readback.rs", "POOL")];
        let mut breaches = Vec::new();
        for (file, text) in sources() {
            for (name, ty) in statics(&text) {
                if !DEVICE_TYPES.iter().any(|w| names_a_word(&ty, w)) {
                    continue;
                }
                let per_backend =
                    ty.starts_with("crate::device::PerBackend<") || ty.starts_with("PerBackend<");
                if per_backend || RECORD_THEIR_OWNER.contains(&(file.as_str(), name.as_str())) {
                    continue;
                }
                breaches.push(format!("{file}: static {name}: {ty}"));
            }
        }
        assert!(
            breaches.is_empty(),
            "device objects in a process-wide static (make them per backend): {breaches:?}"
        );
    }

    /// A function attribute is set once per card, as its backend starts: only
    /// in `Backend::init_on`.
    #[test]
    fn a_function_attribute_is_set_only_in_init_on() {
        let needle = [".set_", "attribute("].concat();
        for (file, text) in sources() {
            for (at, _) in text.match_indices(&needle) {
                let line_start = text[..at].rfind('\n').map_or(0, |i| i + 1);
                if text[line_start..at].trim_start().starts_with("//") {
                    continue;
                }
                assert_eq!(
                    file, "device.rs",
                    "an attribute set outside the backend's start"
                );
                let start = text.find("fn init_on(").expect("init_on");
                let end = text[start + 1..]
                    .find("\n    fn ")
                    .into_iter()
                    .chain(text[start + 1..].find("\n    pub fn "))
                    .min()
                    .map_or(text.len(), |e| start + 1 + e);
                assert!(
                    (start..end).contains(&at),
                    "device.rs sets an attribute outside init_on (byte {at})"
                );
            }
        }
    }

    /// Every process-wide `Once`, `OnceLock` and `PerBackend` in the crate, by
    /// file and name: none holds a device object (read when it was added:
    /// knob readings, the card count, the backends themselves, pools of host
    /// threads, host function pointers). A new one fails here until a person
    /// has read it and added it, per the rule.
    const ONCE_CELLS: &[(&str, &str)] = &[
        ("argue_fused.rs", "ON"),
        // The compiled zerocheck's modules: one cell a backend.
        ("argue_fused/compiled.rs", "MODULES"),
        // The BLAKE2b modules, one a digest length: one cell a backend.
        ("blake2b_whir.rs", "K32"),
        ("blake2b_whir.rs", "K40"),
        ("blake3_whir.rs", "KERNELS"),
        ("card_rows.rs", "BYTES"),
        ("card_rows.rs", "CACHE"),
        ("card_rows.rs", "COUNTERS"),
        ("card_rows.rs", "FROM_ENV"),
        ("columns.rs", "ON"),
        ("device.rs", "CACHED"),
        ("device.rs", "CACHE"),
        ("device.rs", "CARDS"),
        ("device.rs", "COUNT"),
        ("device.rs", "EVICTOR"),
        ("device.rs", "OPENINGS_POOL"),
        // The split's two pools of host threads, and its knob's reading.
        ("device.rs", "SETTING"),
        ("device.rs", "SETTING"),
        // The levels' split knob's reading: a process-wide setting like the
        // base split's, not device state.
        ("device.rs", "SETTING"),
        ("device.rs", "WARNED"),
        ("fill.rs", "FROM_ENV"),
        ("fill.rs", "FROM_ENV"),
        ("fill.rs", "MODULE"),
        ("gkr.rs", "ON"),
        ("grinding.rs", "KNOBS"),
        ("lde_cm.rs", "L2"),
        ("lde_cm.rs", "TABLES"),
        ("nvtx.rs", "API"),
        ("nvtx.rs", "API"),
        ("pinned.rs", "ARENAS_MADE"),
        ("pinned.rs", "ONCE"),
        ("pinned.rs", "POOL_GIB"),
        ("pinned.rs", "POOL_PREFAULT"),
        ("round_slot.rs", "FREE"),
        ("round_slot.rs", "PAGES"),
        ("stream_class.rs", "SETTING"),
        // The deferred Möbius and last-pass hash settings cache process-wide bools.
        ("whir.rs", "DEFER_MOBIUS_ENABLED"),
        ("whir.rs", "ENABLED"),
        ("whir.rs", "INSTALLED"),
        ("whir.rs", "LAST_PASS_HASHES_ENABLED"),
        ("whir_coset.rs", "MODULE"),
    ];

    #[test]
    fn every_once_cell_is_on_the_pinned_list() {
        let mut found: Vec<(String, String)> = Vec::new();
        for (file, text) in sources() {
            for (name, ty) in statics(&text) {
                if names_a_word(&ty, "Once")
                    || ty.contains("OnceLock<")
                    || ty.contains("PerBackend<")
                {
                    found.push((file.clone(), name));
                }
            }
        }
        found.sort();
        let mut pinned: Vec<(String, String)> = ONCE_CELLS
            .iter()
            .map(|&(f, n)| (f.to_string(), n.to_string()))
            .collect();
        pinned.sort();
        assert_eq!(
            found, pinned,
            "the crate's process-wide Once / OnceLock / PerBackend cells changed: read the new \
             one against the per-card rule, then pin it"
        );
    }
}

#[cfg(test)]
mod two_card_levels_tests {
    use super::{
        MAIN_PLACEMENT, RolePlacement, TwoCardSplit, second_driver_setting_for,
        set_two_card_levels_for_test, set_two_card_split_for_test, split_knob_places,
        split_placement_for, two_card_levels, two_card_levels_setting, two_card_split,
    };

    const SETTINGS: [TwoCardSplit; 3] =
        [TwoCardSplit::Off, TwoCardSplit::Auto, TwoCardSplit::Forced];

    /// The levels' knob has its own name, reads the split's words and is
    /// `auto` by default (one card as before with one card); a test's setting
    /// is read back.
    #[test]
    fn the_levels_knob_is_named_and_auto_by_default() {
        assert_eq!(super::TWO_CARD_LEVELS_ENV, "LAMBDA_VM_TWO_CARD_LEVELS");
        set_two_card_levels_for_test(None);
        if std::env::var_os(super::TWO_CARD_LEVELS_ENV).is_none() {
            assert_eq!(
                two_card_levels_setting(),
                TwoCardSplit::Auto,
                "auto by default"
            );
        }
        for setting in SETTINGS {
            set_two_card_levels_for_test(Some(setting));
            assert_eq!(two_card_levels_setting(), setting);
        }
        set_two_card_levels_for_test(None);
    }

    /// The second backend is placed by the stronger of the two knobs: forced
    /// when either is, `auto` when either is, off only when both are.
    #[test]
    fn the_second_driver_is_placed_by_the_stronger_knob() {
        for split in SETTINGS {
            for levels in SETTINGS {
                let want = if split == TwoCardSplit::Forced || levels == TwoCardSplit::Forced {
                    TwoCardSplit::Forced
                } else if split == TwoCardSplit::Auto || levels == TwoCardSplit::Auto {
                    TwoCardSplit::Auto
                } else {
                    TwoCardSplit::Off
                };
                assert_eq!(
                    second_driver_setting_for(split, levels),
                    want,
                    "{split:?} {levels:?}"
                );
                assert_eq!(second_driver_setting_for(levels, split), want, "symmetric");
            }
        }
    }

    /// Each knob splits its own proves only where it would place a second
    /// driver itself: `auto` with one card does not, although the other knob,
    /// forced, made a second backend of card 0; off never does; nothing
    /// without a card.
    #[test]
    fn each_knob_splits_only_where_it_places_a_driver_itself() {
        for cards in 0..5 {
            for setting in SETTINGS {
                assert_eq!(
                    split_knob_places(setting, cards),
                    split_placement_for(setting, cards).slot != 0,
                    "{setting:?} with {cards} card(s)"
                );
            }
        }
        assert!(!split_knob_places(TwoCardSplit::Auto, 1));
        assert!(split_knob_places(TwoCardSplit::Forced, 1));
        assert!(!split_knob_places(TwoCardSplit::Off, 2));
        assert!(split_knob_places(TwoCardSplit::Auto, 2));
        for setting in SETTINGS {
            assert!(!split_knob_places(setting, 0), "nothing without a card");
        }
        // Forced + auto with one card: the backend is card 0's second; only the
        // forced knob's proves split.
        let placed = split_placement_for(
            second_driver_setting_for(TwoCardSplit::Forced, TwoCardSplit::Auto),
            1,
        );
        assert_eq!(
            placed,
            RolePlacement {
                slot: 1,
                ordinal: 0
            }
        );
        assert_ne!(placed, MAIN_PLACEMENT);
    }

    /// The levels' knob alone never turns the base's split on, nor the base's
    /// the levels'; both off, neither is on (and the driver is not asked).
    #[test]
    fn the_levels_knob_does_not_split_the_base() {
        set_two_card_split_for_test(Some(TwoCardSplit::Off));
        set_two_card_levels_for_test(Some(TwoCardSplit::Off));
        assert!(!two_card_split() && !two_card_levels());
        set_two_card_levels_for_test(Some(TwoCardSplit::Forced));
        assert!(!two_card_split(), "the levels' knob split the base");
        set_two_card_levels_for_test(Some(TwoCardSplit::Off));
        set_two_card_split_for_test(Some(TwoCardSplit::Forced));
        assert!(!two_card_levels(), "the base's knob split the levels");
        set_two_card_split_for_test(None);
        set_two_card_levels_for_test(None);
    }
}

#[cfg(test)]
mod two_card_split_tests {
    use super::{
        DeviceRole, MAIN_PLACEMENT, RolePlacement, TwoCardOpenings, TwoCardSplit, current_role,
        on_second_card, on_second_card_openings, placement_for, set_two_card_levels_for_test,
        set_two_card_split_for_test, split_placement_for, two_card_split, two_card_split_ready,
    };

    #[test]
    fn the_split_knob_reads_its_words_and_refuses_the_rest() {
        for default in [None, Some(""), Some("  ")] {
            assert_eq!(
                TwoCardSplit::parse(default),
                Ok(TwoCardSplit::Auto),
                "{default:?}: auto by default"
            );
        }
        assert_eq!(TwoCardSplit::parse(Some("0")), Ok(TwoCardSplit::Off));
        assert_eq!(TwoCardSplit::parse(Some(" 0 ")), Ok(TwoCardSplit::Off));
        assert_eq!(TwoCardSplit::parse(Some(" auto ")), Ok(TwoCardSplit::Auto));
        assert_eq!(TwoCardSplit::parse(Some("1")), Ok(TwoCardSplit::Forced));
        // The default places no second driver with one card or none: one card
        // proves as with the knob off.
        for cards in [0, 1] {
            assert!(!super::split_knob_places(TwoCardSplit::Auto, cards));
        }
        for bad in ["on", "off", "2", "base", "none"] {
            let err = TwoCardSplit::parse(Some(bad)).expect_err(bad);
            assert!(err.contains("LAMBDA_VM_TWO_CARD_SPLIT"), "{err}");
        }
    }

    /// The second driver's placement: card 1 with two cards or more unless
    /// off, a second backend of card 0 forced with one card, card 0's own
    /// backend otherwise (no split); nothing without a card.
    #[test]
    fn the_second_driver_goes_to_card_1_with_two_cards_unless_off() {
        let card1 = RolePlacement {
            slot: 1,
            ordinal: 1,
        };
        let second_on_card0 = RolePlacement {
            slot: 1,
            ordinal: 0,
        };
        for setting in [TwoCardSplit::Auto, TwoCardSplit::Off, TwoCardSplit::Forced] {
            assert_eq!(split_placement_for(setting, 0), MAIN_PLACEMENT);
        }
        assert_eq!(split_placement_for(TwoCardSplit::Auto, 1), MAIN_PLACEMENT);
        assert_eq!(split_placement_for(TwoCardSplit::Off, 1), MAIN_PLACEMENT);
        assert_eq!(
            split_placement_for(TwoCardSplit::Forced, 1),
            second_on_card0
        );
        for cards in 2..5 {
            assert_eq!(split_placement_for(TwoCardSplit::Auto, cards), card1);
            assert_eq!(split_placement_for(TwoCardSplit::Forced, cards), card1);
            assert_eq!(
                split_placement_for(TwoCardSplit::Off, cards),
                MAIN_PLACEMENT
            );
        }
    }

    /// The openings' knob never moves the split's role: under every openings
    /// setting and card count, `Second` is placed by the split's knob alone.
    #[test]
    fn the_openings_knob_does_not_place_the_second_driver() {
        for setting in [
            TwoCardOpenings::Auto,
            TwoCardOpenings::Off,
            TwoCardOpenings::Forced,
        ] {
            for cards in 0..4 {
                assert_eq!(
                    placement_for(DeviceRole::Second, setting, cards),
                    MAIN_PLACEMENT
                );
            }
        }
    }

    /// Off, or without a card (forced on a host with none): no split is ready,
    /// and the second driver's work runs on the caller's thread in its role.
    /// Off is both knobs at `0`: the levels' knob, `auto` when unset, places
    /// the same second driver on a box with two cards.
    #[test]
    fn off_or_without_a_card_the_split_is_not_ready() {
        set_two_card_split_for_test(Some(TwoCardSplit::Off));
        set_two_card_levels_for_test(Some(TwoCardSplit::Off));
        assert!(!two_card_split());
        assert!(!two_card_split_ready());
        set_two_card_levels_for_test(None);
        if super::card_count() == 0 {
            set_two_card_split_for_test(Some(TwoCardSplit::Forced));
            assert!(!two_card_split(), "forced without a card places nothing");
            assert!(!two_card_split_ready());
        }
        set_two_card_split_for_test(None);
        let caller = std::thread::current().id();
        let (thread, role) = on_second_card(|| (std::thread::current().id(), current_role()));
        assert_eq!((thread, role), (caller, DeviceRole::Main));
        let (thread, role) =
            on_second_card_openings(|| (std::thread::current().id(), current_role()));
        assert_eq!((thread, role), (caller, DeviceRole::Main));
    }

    /// ★ Card, run alone. Each card keeps its own ledger: a reservation made
    /// in the second driver's role (on a thread of its own, or inside its
    /// pools) is the second backend's and not card 0's, and goes back there
    /// when it drops on a card-0 thread. Forced on one card, or on card 1 with
    /// two.
    #[test]
    #[ignore = "card: run alone"]
    fn a_reservation_in_the_second_role_is_the_second_backends() {
        use super::{CardId, backend, backend_once, card_set, enter_role, reserve};
        let setting = if super::card_count() >= 2 {
            TwoCardSplit::Auto
        } else {
            TwoCardSplit::Forced
        };
        set_two_card_split_for_test(Some(setting));
        assert!(two_card_split_ready(), "the split is ready on this box");
        let main = backend_once().expect("card 0");
        let second = card_set()
            .entry(CardId::SECOND)
            .backend
            .get()
            .expect("the second backend");
        assert!(!std::ptr::eq(main, second), "two backends");
        let held = |be: &super::Backend| be.reserved_bytes();
        let (m0, s0) = (held(main), held(second));
        const MIB: u64 = 1 << 20;
        let r = std::thread::spawn(|| {
            let _role = enter_role(DeviceRole::Second);
            assert_eq!(CardId::of(backend().expect("backend")), CardId::SECOND);
            reserve(MIB)
        })
        .join()
        .expect("thread")
        .expect("the second card has a MiB");
        assert_eq!(
            (held(main), held(second)),
            (m0, s0 + MIB),
            "a thread in the role"
        );
        drop(r);
        assert_eq!(
            (held(main), held(second)),
            (m0, s0),
            "dropped on card 0's thread"
        );
        let r = on_second_card(|| {
            assert_eq!(current_role(), DeviceRole::Second, "the pool's worker");
            reserve(MIB)
        })
        .expect("a MiB in the driver's pool");
        let o = on_second_card_openings(|| {
            assert_eq!(current_role(), DeviceRole::Second, "the openings' worker");
            reserve(MIB)
        })
        .expect("a MiB in the openings' pool");
        assert_eq!(
            (held(main), held(second)),
            (m0, s0 + 2 * MIB),
            "inside both pools"
        );
        drop((r, o));
        assert_eq!((held(main), held(second)), (m0, s0));
        set_two_card_split_for_test(None);
    }
}

#[cfg(test)]
mod indexed_card_tests {
    use super::*;

    #[test]
    fn card_list_preserves_order_and_requires_alias_opt_in() {
        assert_eq!(parse_cards(None, false), Ok(None));
        assert_eq!(parse_cards(Some("2, 0,1"), false), Ok(Some(vec![2, 0, 1])));
        assert_eq!(parse_cards(Some("0,0,0,0"), true), Ok(Some(vec![0; 4])));
        for invalid in ["", "0,", "0,0", "-1", "0,gpu"] {
            assert!(parse_cards(Some(invalid), false).is_err(), "{invalid}");
        }
    }

    #[test]
    #[ignore = "card: four aliases of CUDA ordinal zero, physical budget 4 MiB"]
    fn indexed_alias_owner_and_physical_admission() {
        const MIB: u64 = 1 << 20;
        static CACHE: PerBackend<usize> = PerBackend::new();
        let registry = card_set();
        let ids = registry.configured_indices().unwrap().unwrap();
        assert_eq!(ids, [0, 1, 2, 3]);
        for &id in &ids {
            assert!(indexed_card_ready(id));
        }
        let backends: Vec<_> = ids
            .iter()
            .map(|&id| registry.started(id).unwrap())
            .collect();
        let physical = &backends[0].physical;
        assert_eq!(physical.limit.load(Ordering::Relaxed), 4 * MIB);
        assert_eq!(registry.recursion_leases(&ids).len(), 1);
        for (id, be) in backends.iter().enumerate() {
            assert_eq!(be.ordinal(), 0);
            assert!(Arc::ptr_eq(physical, &be.physical));
            assert_eq!(be.vram_budget_bytes(), 4 * MIB);
            assert!(be.reserve(4 * MIB + 1).is_none());
            on_indexed_card(id, id % 2 == 0, || {
                assert_eq!(CardId::of(backend().unwrap()).index(), id);
                assert_eq!(*CACHE.current().unwrap().get_or_init(|| id), id);
            });
        }
        let owner = backends[3];
        let events = owner.event_pool.lock().unwrap().len();
        let event = owner.take_event().unwrap();
        assert_eq!(owner.event_pool.lock().unwrap().len(), events - 1);
        let promise = owner.reserve(3 * MIB).unwrap();
        let peer = backends[0].reserve(MIB).unwrap();
        assert!(backends[1].reserve(1).is_none());
        assert!(!promise.grow(1));
        on_indexed_card(2, true, move || drop((event, promise)));
        assert_eq!(owner.reserved_bytes(), 0);
        assert_eq!(owner.event_pool.lock().unwrap().len(), events);
        assert_eq!(backends[0].reserved_bytes(), MIB);
        assert!(backends[1].reserve(3 * MIB).is_some());
        drop(peer);
        assert_eq!(physical.reserved.load(Ordering::Relaxed), 0);
    }
}
