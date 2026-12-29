//! Device dispatch for the multilinear path.
//!
//! Every entry point here returns `None` when the device declines — a field
//! the kernels do not cover, a size below the launch threshold, a kill switch,
//! or any CUDA error — and the caller runs the host path. A dispatch that
//! succeeded is counted, so a bench can tell a GPU number from a CPU one
//! wearing its label.
//!
//! The kill switches (`LAMBDA_VM_NO_GPU_SUMCHECK`, `_WHIR_FOLD`, `_MLE_EVAL`,
//! `_GKR`, `_COLUMNS`, `_FACTORS`, `_WHIR_COMMIT`, `_OPEN`) exist only in a
//! `diagnostics` build ([`crate::diagnostic_word`]). Each is read once per process.

pub(crate) const EXT_BYTES: usize = EXT_DEGREE * size_of::<u64>();

#[cfg(not(feature = "ext4"))]
pub(crate) use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as DeviceExtension;
#[cfg(feature = "ext4")]
pub(crate) use math::field::extensions_goldilocks::Degree4GoldilocksExtensionField as DeviceExtension;

pub(crate) const EXT_DEGREE: usize =
    size_of::<math::field::element::FieldElement<DeviceExtension>>() / size_of::<u64>();

#[cfg(feature = "cuda")]
const _: () = assert!(EXT_DEGREE == math_cuda::EXT_DEGREE);

use core::sync::atomic::{AtomicU64, Ordering};

/// A process-wide count kept apart by card: slot 0 for card 0's work, slot 1
/// for the second card's ([`counter_slot`]). Read whole ([`Self::total`]) by
/// every reader that read the one counter it replaces, or by the calling
/// thread's card ([`Self::here`]) by a reader that brackets work on one card
/// while the other card works too (phase A's commit lanes).
pub(crate) struct ByCard([AtomicU64; 2]);

impl ByCard {
    pub(crate) const fn new() -> Self {
        Self([AtomicU64::new(0), AtomicU64::new(0)])
    }

    pub(crate) fn add(&self, n: u64) {
        self.0[counter_slot()].fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn total(&self) -> u64 {
        self.0[0]
            .load(Ordering::Relaxed)
            .saturating_add(self.0[1].load(Ordering::Relaxed))
    }

    pub(crate) fn here(&self) -> u64 {
        self.0[counter_slot()].load(Ordering::Relaxed)
    }

    pub(crate) fn reset(&self) {
        self.0[0].store(0, Ordering::Relaxed);
        self.0[1].store(0, Ordering::Relaxed);
    }
}

thread_local! {
    /// The counter slot a thread counts in when set ([`counted_as_second`], and
    /// [`in_second_role`] without a device build), whatever its device role.
    static LANE_SLOT: core::cell::Cell<Option<usize>> = const { core::cell::Cell::new(None) };
}

/// The slot the calling thread's counts go to ([`ByCard`]): its card's
/// (`math_cuda::device::current_slot`: 1 in the second card's role, else 0),
/// unless a slot was set for the thread ([`counted_as_second`]).
pub(crate) fn counter_slot() -> usize {
    if let Some(slot) = LANE_SLOT.with(core::cell::Cell::get) {
        return slot.min(1);
    }
    #[cfg(feature = "cuda")]
    {
        math_cuda::device::current_slot().min(1)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// Puts a thread's [`LANE_SLOT`] back when dropped.
struct LaneSlotGuard(Option<usize>);

impl Drop for LaneSlotGuard {
    fn drop(&mut self) {
        LANE_SLOT.with(|c| c.set(self.0));
    }
}

fn enter_lane_slot(slot: Option<usize>) -> LaneSlotGuard {
    LaneSlotGuard(LANE_SLOT.with(|c| c.replace(slot)))
}

/// Tests only: runs `f` with this thread's counts kept as the second card's
/// ([`ByCard`]) and its device role unchanged: a second commit lane on the
/// host (no second card), so its counts are told apart from the first's.
#[doc(hidden)]
pub fn counted_as_second<R>(f: impl FnOnce() -> R) -> R {
    let _slot = enter_lane_slot(Some(1));
    f()
}

/// This thread's device role and counter slot, for a thread it starts: the
/// role is per thread and not inherited ([`math_cuda::device::backend`]), so
/// a thread that does device work for this one enters it first
/// ([`Self::enter`]).
#[derive(Clone, Copy, Debug)]
pub struct CardHere {
    #[cfg(feature = "cuda")]
    role: math_cuda::device::DeviceRole,
    slot: Option<usize>,
}

/// The calling thread's [`CardHere`].
pub fn card_here() -> CardHere {
    CardHere {
        #[cfg(feature = "cuda")]
        role: math_cuda::device::current_role(),
        slot: LANE_SLOT.with(core::cell::Cell::get),
    }
}

/// The role and slot of a [`CardHere`] while it lives; the thread's own back
/// when dropped.
#[must_use = "the role lasts while the guard lives"]
pub struct CardGuard {
    #[cfg(feature = "cuda")]
    _role: math_cuda::device::RoleGuard,
    _slot: LaneSlotGuard,
}

impl CardHere {
    /// This thread works in the role (and counts in the slot) until the guard
    /// drops.
    pub fn enter(self) -> CardGuard {
        CardGuard {
            #[cfg(feature = "cuda")]
            _role: math_cuda::device::enter_role(self.role),
            _slot: enter_lane_slot(self.slot),
        }
    }
}

/// Successful device commits of a stacked polynomial.
static COMMIT_CALLS: AtomicU64 = AtomicU64::new(0);
/// ★ Commits that asked the device and got nothing, and encoded on the host.
///
/// The counter H4's arm needed and did not have. A device commit that declines
/// is INVISIBLE in every other number here: `COMMIT_CALLS` simply does not
/// rise, and a count that is merely lower than expected says nothing when the
/// expected count is itself derived. It matters because falling back is not a
/// slower way to do the same thing — `from_codeword` then retains a host
/// codeword and a host node array for the rest of the proof, so a card that
/// fills near the end of an epoch turns into gigabytes of host memory and a
/// utilisation figure that looks like a scheduling problem.
///
/// Kept by card ([`ByCard`]): a commit counts on the card of the thread that
/// made it, and [`host_fallbacks`] is the sum over both.
static HOST_FALLBACKS: ByCard = ByCard::new();
/// ★ Commits the device was ASKED for and answered with an error — the part of
/// [`host_fallbacks`] that is not a policy decline (the size threshold, the
/// kill switch): a refused reservation (`CUDA_ERROR_OUT_OF_MEMORY`), a failed
/// allocation, launch or copy. Each one is also logged with its error. The
/// launch that can never succeed is why this exists: a WHIR base commit at
/// stack 27 launched a tile past CUDA's grid limit, every such commit fell back
/// to the host, and the error — the one thing that named the cause — was
/// dropped.
static COMMIT_ERRORS: AtomicU64 = AtomicU64::new(0);
/// ★ Merkle trees the device was ASKED to build over a HOST codeword (an
/// extension-field fold of a chain whose codeword is on the host, through
/// [`commit_tree_ext3`]) and answered with an error. The host builds that tree
/// instead. Kept apart from [`COMMIT_ERRORS`], which stays the part of
/// [`host_fallbacks`] that failed: such a tree is not a commit fallback. Each
/// one is also logged with its error.
static TREE_COMMIT_ERRORS: AtomicU64 = AtomicU64::new(0);
/// Sumchecks whose rounds ran on device.
static SUMCHECK_CALLS: AtomicU64 = AtomicU64::new(0);
/// Rounds within them, so a declined tail shows up.
static SUMCHECK_ROUNDS: AtomicU64 = AtomicU64::new(0);
/// Multilinear evaluations bound on device.
static EVALUATE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Columns the claim reduce evaluated on the HOST, one at a time: the tables
/// the batched device evaluation did not take, at a height where a single
/// column stays here too ([`evaluates_on_device`]). The count
/// `gpu::argue_device_columns` exists to move: with it off (`=0`) every
/// table under 2^16 rows lands here, however wide.
static HOST_EVALUATE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Columns whose device value `LAMBDA_VM_ARGUE_XCHECK` recomputed on the host
/// and found equal — so a gate run can show the check ran, not only that
/// nothing failed.
static ARGUE_XCHECKS: AtomicU64 = AtomicU64::new(0);
/// Challenge tables the card built for the argument
/// (`gpu::argue_device_tables`): the zerocheck's `eq` weights and the claim
/// reduce's shift tables and batched columns, each of which the host would
/// otherwise have built and uploaded.
static ARGUE_TABLES_ON_CARD: AtomicU64 = AtomicU64::new(0);
/// Of those, the ones `LAMBDA_VM_ARGUE_XCHECK` compared with the host's.
static ARGUE_TABLE_XCHECKS: AtomicU64 = AtomicU64::new(0);
/// Zerocheck sessions whose device rounds walked their program on demand
/// (`gpu::argue_lean_program`).
static LEAN_PROGRAMS: AtomicU64 = AtomicU64::new(0);
/// Of those, the ones `LAMBDA_VM_ARGUE_XCHECK` checked round by round against
/// today's program walking the same factors.
static LEAN_PROGRAM_XCHECKS: AtomicU64 = AtomicU64::new(0);
/// Fraction trees built and kept on device.
static TREE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Tables whose factors were uploaded once and reused.
static FACTOR_CALLS: AtomicU64 = AtomicU64::new(0);
/// Openings whose two factors stayed on device across their groups.
static OPEN_CALLS: AtomicU64 = AtomicU64::new(0);
/// Of those, the ones that began in share form.
static LEAN_OPEN_CALLS: AtomicU64 = AtomicU64::new(0);
/// Of those, the ones whose rounds ran in tile form.
static LEAN_TILE_OPENS: AtomicU64 = AtomicU64::new(0);
/// Device folds that ran every level in one launch.
static FUSED_FOLD_CALLS: AtomicU64 = AtomicU64::new(0);
/// Folds of a codeword the device holds, in one launch or one per level: what
/// [`FUSED_FOLD_CALLS`] is a share of.
static RESIDENT_FOLD_CALLS: AtomicU64 = AtomicU64::new(0);
/// Successors encoded from their bound message instead of folded from the
/// codeword (the default; `gpu::encode_successor_in_effect` off folds). Not in
/// [`RESIDENT_FOLD_CALLS`]: no fold ran.
static ENCODED_SUCCESSORS: AtomicU64 = AtomicU64::new(0);
/// ★ Successors the card was asked to encode — the encode on, the factors and
/// the codeword on the card — and declined: the session would not write its
/// tables, or the encode returned an error. The chain folds instead, which
/// proves the same bytes, so nothing else would name it: [`ENCODED_SUCCESSORS`]
/// only fails to rise.
static ENCODE_DECLINES: AtomicU64 = AtomicU64::new(0);
/// Round-0 openings of a coset-ordered tree served from the stack: each
/// queried coset evaluated from the polynomial, no codeword re-encoded.
static COSET_OPENINGS: AtomicU64 = AtomicU64::new(0);
/// ⚠ Coset-ordered round-0 commitments that re-encoded their codeword after
/// all: a plan the kernels do not take, the card declining, or a fold. Each is
/// today's cost paid where the lever was meant to save it.
static COSET_FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// Coset-ordered round-0 successors encoded on the HOST, from the message the
/// host's factors bound: the card declined the opening (or the stack is under
/// its sumcheck threshold), and a round 0 on the card is never folded under
/// that order. The same bytes as the card's encode; a host NTT's time instead.
static COSET_HOST_ENCODES: AtomicU64 = AtomicU64::new(0);
/// Coset openings that read the stack where it lies in the store's buffer
/// (the default; `gpu::coset_inplace_in_effect` off assembles): no stack
/// assembled, its zero tiles folded unread. Among [`COSET_OPENINGS`].
static COSET_INPLACE_OPENS: AtomicU64 = AtomicU64::new(0);
/// ⚠ Coset openings asked to read the stack in place whose parts the kernels
/// could not place: the stack assembled after all, today's cost.
static COSET_INPLACE_ASSEMBLED: AtomicU64 = AtomicU64::new(0);
/// The in-place openings' tiles no part touches (folded to zero unread), and
/// their mixed tiles (shorter columns, a column's end: read value by value),
/// summed over the openings.
static COSET_ZERO_TILES: AtomicU64 = AtomicU64::new(0);
static COSET_MIXED_TILES: AtomicU64 = AtomicU64::new(0);
/// ★ Stacked openings whose codeword the device holds but whose factors the
/// device did not build from the shares.
///
/// The opening's twin of [`HOST_FALLBACKS`], and until this counter it had no
/// name either: `open_shared` declining sends the chain to `Factors::new`,
/// which assembles the stacked polynomial and its weight table on the host — a
/// base copy of the stack and an extension table three times its size — before
/// trying the device once more with the tables built. Nothing else rises or
/// falls when that happens: [`OPEN_CALLS`] only fails to rise, and an expected
/// count is itself derived. It matters most where the card is fullest, which
/// is where an opening runs without the turn its group asked for (see
/// `stacked_eval::StackedCommitment`).
static OPEN_HOST_FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// ★ Grouped chains (`GroupFold::Indexed`, a run of two or more polynomials)
/// whose round 0 ran on the card: the polynomials' openings in lockstep, the
/// index rounds over their bound tables ([`GroupedFactors`]).
static GROUPED_CARD_CHAINS: AtomicU64 = AtomicU64::new(0);
/// ★ Grouped chains over codewords the card holds whose round-0 factors were
/// built on the HOST — the grouped twin of [`OPEN_HOST_FALLBACKS`], which each
/// of their polynomials also counts. A grouped chain over host codewords is
/// the host path, not a fallback, and counts in neither.
static GROUPED_HOST_CHAINS: AtomicU64 = AtomicU64::new(0);
/// Grouped round-0 successors folded on the card polynomial by polynomial and
/// combined there ([`combine_codewords`]): the path when the successor is not
/// encoded from the bound message.
static GROUPED_COMBINES: AtomicU64 = AtomicU64::new(0);
/// Groups that gave their room back when their commits ended.
static ROOM_PARKS: AtomicU64 = AtomicU64::new(0);
/// Group openings that took their room back.
static ROOM_TURNS: AtomicU64 = AtomicU64::new(0);
/// ★ Group openings whose room the card would not give back — see
/// [`take_turn`] for what the opening does then.
static ROOM_TURN_REFUSALS: AtomicU64 = AtomicU64::new(0);
/// ★ Revived groups whose openings' room the card would not promise: their
/// codewords then promise their own working sets one at a time
/// (`stacked_eval::StackedCommitment::revive`).
static ROOM_REVIVE_REFUSALS: AtomicU64 = AtomicU64::new(0);
/// ★ Groups whose commits' room the card would not promise: each codeword
/// then promises its own working set (`stacked_eval::StackedCommitment`).
static ROOM_COMMIT_REFUSALS: AtomicU64 = AtomicU64::new(0);
/// Rooms a group sized, for its commits or its openings' turn.
static ROOM_SIZINGS: AtomicU64 = AtomicU64::new(0);
/// Of those, the ones sized to the turn they cover rather than to a whole
/// base codeword (`gpu::room_resize`).
static ROOMS_TURN_SIZED: AtomicU64 = AtomicU64::new(0);
/// ★ GKR fraction trees whose whole-tree promise the budget refused on the
/// consume path, after refusing their carry: the host built that table's
/// factors and tree. See [`note_gkr_tree_refusal`]; each one is also a
/// `math_cuda::device::device_fallbacks`.
static GKR_TREE_REFUSALS: AtomicU64 = AtomicU64::new(0);
static GKR_TREE_HOST_BUILDS: AtomicU64 = AtomicU64::new(0);
/// Fraction trees whose input layer was written from the base columns
/// (`gpu::argue_gkr_input`).
static INPUT_COLUMNS_TREES: AtomicU64 = AtomicU64::new(0);

/// Fraction trees whose input layer was written from the base columns.
pub fn input_columns_trees() -> u64 {
    INPUT_COLUMNS_TREES.load(Ordering::Relaxed)
}

/// Tables whose factors were set up as base columns, with no lift
/// (`gpu::argue_no_lift`).
static COLUMN_FACTOR_TABLES: AtomicU64 = AtomicU64::new(0);

pub fn column_factor_tables() -> u64 {
    COLUMN_FACTOR_TABLES.load(Ordering::Relaxed)
}

/// Tables the no-lift path lifted after all: the fused rounds declined and
/// today's rounds need the lifted factors.
static LATE_LIFTS: AtomicU64 = AtomicU64::new(0);

pub fn late_lifts() -> u64 {
    LATE_LIFTS.load(Ordering::Relaxed)
}

pub(crate) fn note_late_lift() {
    LATE_LIFTS.fetch_add(1, Ordering::Relaxed);
    crate::whir_split::bump(&crate::whir_split::LATE_LIFT);
}

pub fn commit_calls() -> u64 {
    COMMIT_CALLS.load(Ordering::Relaxed)
}

pub fn host_fallbacks() -> u64 {
    HOST_FALLBACKS.total()
}

/// [`host_fallbacks`] made on the calling thread's card only
/// ([`counter_slot`]): what a commit lane reads around its own commit while
/// another lane commits on the other card.
pub fn host_fallbacks_here() -> u64 {
    HOST_FALLBACKS.here()
}

pub fn commit_errors() -> u64 {
    COMMIT_ERRORS.load(Ordering::Relaxed)
}

pub fn tree_commit_errors() -> u64 {
    TREE_COMMIT_ERRORS.load(Ordering::Relaxed)
}

/// Device errors printed per counter per process; past it only the counter
/// moves.
const DEVICE_ERRORS_LOGGED: u64 = 16;

/// Count one device error in `counter` and print the first
/// [`DEVICE_ERRORS_LOGGED`] of them. `describe` says what failed and where the
/// work goes instead; `kind` names the errors in the note on the last line
/// printed.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn note_device_error(counter: &AtomicU64, kind: &str, describe: impl FnOnce() -> String) {
    let seen = counter.fetch_add(1, Ordering::Relaxed);
    if seen < DEVICE_ERRORS_LOGGED {
        let last = if seen + 1 == DEVICE_ERRORS_LOGGED {
            format!(" (further {kind} are counted, not printed)")
        } else {
            String::new()
        };
        eprintln!("[whir] {}{last}", describe());
    }
}

/// Count and log a device commit that returned an error, before its caller
/// declines and the chain encodes on the host (where [`note_host_fallback`]
/// counts it too).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn note_commit_error(what: &str, log_evals: usize, log_blowup: usize, err: &dyn core::fmt::Debug) {
    // The ledger's reading beside the error: an encode whose promise the
    // ledger refuses reports the same out-of-memory as a card that is full.
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let (reserved, budget) = (ledger_reserved(), reserve_budget());
    note_device_error(&COMMIT_ERRORS, "commit errors", || {
        format!(
            "device commit ({what}) of 2^{log_evals} evaluations at blowup 2^{log_blowup} \
             failed: {err:?}; encoding on the host (ledger {:.2} of {:.2} GiB promised)",
            gib(reserved),
            gib(budget)
        )
    });
}

/// Count and log a device tree over a host codeword that returned an error,
/// before its caller hashes the tree on the host.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn note_tree_commit_error(log_len: u32, log_folding: usize, err: &dyn core::fmt::Debug) {
    note_device_error(&TREE_COMMIT_ERRORS, "tree commit errors", || {
        format!(
            "device commit (ext3 tree) of 2^{log_len} values in blocks of 2^{log_folding} \
             failed: {err:?}; hashing on the host"
        )
    });
}

/// Grouped commits' encodes waited for one at a time. A grouped round-0 commit
/// waits for each codeword's encode before it starts the next: each encode
/// holds a coefficient buffer of the stack's size (and its transform's
/// scratch) that the card's memory pool frees only when its stream reaches the
/// free, so four encodes queued on four streams would hold four of them at
/// once, beside the four codewords. The group's room promises all four
/// (`room_turns_for`); one at a time holds one, and the rest of the promise is
/// card left free beside the commit. The encodes are bandwidth-bound, so
/// running them one after another costs little.
static SERIAL_ENCODE_WAITS: AtomicU64 = AtomicU64::new(0);

/// How many encodes a grouped commit waited for before the next.
pub fn serial_encode_waits() -> u64 {
    SERIAL_ENCODE_WAITS.load(Ordering::Relaxed)
}

pub(crate) fn note_serial_encode_wait() {
    SERIAL_ENCODE_WAITS.fetch_add(1, Ordering::Relaxed);
}

/// Called where a commit gives up on the device. Counts in non-cuda builds
/// too, where every commit takes that path and the number is the commit count.
pub(crate) fn note_host_fallback() {
    HOST_FALLBACKS.add(1);
    if let Some(counts) = indexed_commit_counts() {
        counts.host.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn sumcheck_calls() -> u64 {
    SUMCHECK_CALLS.load(Ordering::Relaxed)
}

/// A device sumcheck another path ran (`gpu_fused`): counted as one call and
/// its rounds, as this file's own sessions are.
#[cfg(feature = "cuda")]
pub(crate) fn note_device_sumcheck(rounds: u64) {
    SUMCHECK_CALLS.fetch_add(1, Ordering::Relaxed);
    SUMCHECK_ROUNDS.fetch_add(rounds, Ordering::Relaxed);
}

pub fn sumcheck_rounds() -> u64 {
    SUMCHECK_ROUNDS.load(Ordering::Relaxed)
}

pub fn evaluate_calls() -> u64 {
    EVALUATE_CALLS.load(Ordering::Relaxed)
}

pub fn host_evaluate_calls() -> u64 {
    HOST_EVALUATE_CALLS.load(Ordering::Relaxed)
}

pub fn argue_xchecks() -> u64 {
    ARGUE_XCHECKS.load(Ordering::Relaxed)
}

pub fn argue_tables_on_card() -> u64 {
    ARGUE_TABLES_ON_CARD.load(Ordering::Relaxed)
}

pub fn argue_table_xchecks() -> u64 {
    ARGUE_TABLE_XCHECKS.load(Ordering::Relaxed)
}

pub fn lean_programs() -> u64 {
    LEAN_PROGRAMS.load(Ordering::Relaxed)
}

pub fn lean_program_xchecks() -> u64 {
    LEAN_PROGRAM_XCHECKS.load(Ordering::Relaxed)
}

pub fn tree_calls() -> u64 {
    TREE_CALLS.load(Ordering::Relaxed)
}

pub fn factor_calls() -> u64 {
    FACTOR_CALLS.load(Ordering::Relaxed)
}

/// Stacked openings that ran their first rounds over the shares
/// ([`math_cuda::whir_open::LeanRound0`]) rather than materialising up front.
pub fn lean_open_calls() -> u64 {
    LEAN_OPEN_CALLS.load(Ordering::Relaxed)
}

/// Lean openings whose rounds ran in tile form — one pass over the message,
/// then tables a tile's size smaller ([`crate::lean_tiles`],
/// `LAMBDA_VM_WHIR_LEAN_TILES`) — rather than over every stack position.
pub fn lean_tile_opens() -> u64 {
    LEAN_TILE_OPENS.load(Ordering::Relaxed)
}

/// Rounds `LAMBDA_VM_WHIR_LEAN_TILES=check` ran both ways and compared, and
/// how many differed (a round that differed sent the share form's values).
#[cfg(feature = "cuda")]
pub fn lean_tile_checks() -> (u64, u64) {
    math_cuda::whir_open::tile_check_counts()
}

#[cfg(not(feature = "cuda"))]
pub fn lean_tile_checks() -> (u64, u64) {
    (0, 0)
}

/// Lean openings whose bound tables `LAMBDA_VM_WHIR_LEAN_TILES=check` wrote
/// both ways and compared, and the positions that differed (the share form's
/// tables are the ones kept).
#[cfg(feature = "cuda")]
pub fn lean_tile_table_checks() -> (u64, u64) {
    math_cuda::whir_open::tile_table_check_counts()
}

#[cfg(not(feature = "cuda"))]
pub fn lean_tile_table_checks() -> (u64, u64) {
    (0, 0)
}

/// The most one lean opening held on the card at once, by form — share,
/// tile, checking — counted from its own allocations
/// ([`math_cuda::whir_open::lean_peak_bytes`]).
#[cfg(feature = "cuda")]
pub fn lean_open_peaks() -> [u64; 3] {
    math_cuda::whir_open::lean_peak_bytes()
}

#[cfg(not(feature = "cuda"))]
pub fn lean_open_peaks() -> [u64; 3] {
    [0; 3]
}

/// Device folds that ran every level in one launch.
pub fn fused_fold_calls() -> u64 {
    FUSED_FOLD_CALLS.load(Ordering::Relaxed)
}

/// Folds of a codeword the device holds, fused or level by level.
pub fn resident_fold_calls() -> u64 {
    RESIDENT_FOLD_CALLS.load(Ordering::Relaxed)
}

/// Successors encoded from their bound message rather than folded — see
/// [`ENCODED_SUCCESSORS`].
pub fn encoded_successors() -> u64 {
    ENCODED_SUCCESSORS.load(Ordering::Relaxed)
}

/// Successor encodes the card declined, the chain folding instead — see
/// [`ENCODE_DECLINES`]. Zero in a build without a device.
pub fn encode_declines() -> u64 {
    ENCODE_DECLINES.load(Ordering::Relaxed)
}

/// Called where the card declines a successor encode it was asked for:
/// counted, and said.
#[cfg(feature = "cuda")]
fn note_encode_declined(levels: usize) {
    let count = ENCODE_DECLINES.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "[whir] the card DECLINED a successor encode ({levels}-level fold); the chain folds \
         instead; encode declines {count}"
    );
}

/// Whether [`open_on_device`] declines as a card that will not take the
/// opening would, so a test can reach factors built on the host and KEPT there
/// over a device codeword: `force_shared_open_declined` alone sends the
/// opening to the host's tables, which [`open_on_device`] then uploads.
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static DEVICE_OPEN_DECLINED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Makes [`open_on_device`] decline while `on`. Not for production callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_device_open_declined(on: bool) {
    DEVICE_OPEN_DECLINED.store(on, Ordering::Relaxed);
}

/// [`COSET_OPENINGS`].
pub fn coset_openings() -> u64 {
    COSET_OPENINGS.load(Ordering::Relaxed)
}

/// [`COSET_FALLBACKS`].
pub fn coset_fallbacks() -> u64 {
    COSET_FALLBACKS.load(Ordering::Relaxed)
}

#[cfg(feature = "cuda")]
fn note_coset_fallback() {
    COSET_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// [`COSET_HOST_ENCODES`].
pub fn coset_host_encodes() -> u64 {
    COSET_HOST_ENCODES.load(Ordering::Relaxed)
}

/// Called where a coset-ordered round 0's successor is encoded on the host:
/// counted, and said.
/// Round-form successors encoded on the host (`whir_chain::RoundForm::Whir`):
/// every one when no card holds the factors, and a card's decline otherwise.
static ROUND_FORM_HOST_ENCODES: AtomicU64 = AtomicU64::new(0);

/// Round-form shift-claim batches the card added to a weight in one kernel.
static SHIFT_CLAIM_BATCHES: AtomicU64 = AtomicU64::new(0);

/// Counts a round-form successor encoded on the host, and says so when the
/// factors were on a card (a decline: the bound message came back over the
/// bus).
pub(crate) fn note_round_form_host_encode(card_declined: bool, levels: usize) {
    let count = ROUND_FORM_HOST_ENCODES.fetch_add(1, Ordering::Relaxed) + 1;
    if card_declined {
        eprintln!(
            "[whir] a round-form successor encoded on the HOST: the card declined it \
             (domain squared {levels} times); round-form host encodes {count}"
        );
    }
}

/// Shift-claim batches the card added with the row-tiled base-half kernel
/// ([`claims_tiled`]).
static SHIFT_CLAIM_TILED_BATCHES: AtomicU64 = AtomicU64::new(0);

/// [`SHIFT_CLAIM_TILED_BATCHES`] so far.
pub fn shift_claim_tiled_batches() -> u64 {
    SHIFT_CLAIM_TILED_BATCHES.load(Ordering::Relaxed)
}

/// `LAMBDA_VM_CLAIMS_TILED`: the round form's shift claims enter a card's
/// weight through the row-tiled kernel over base-field high halves
/// (`add_eq_tensor_base_ext3`: a base × ext3 product a term, each low value
/// read once for eight outputs). The weight is the same as with the untiled
/// kernel. On unless the word is `0` (trimmed). Unit tests can override it.
pub fn claims_tiled() -> bool {
    #[cfg(test)]
    match CLAIMS_TILED_FORCED.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or("LAMBDA_VM_CLAIMS_TILED", true))
}

#[cfg(test)]
static CLAIMS_TILED_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test only: the row-tiled path hands its kernel one point fewer than it
/// was given (the mutant a card parity test must catch).
#[cfg(test)]
static CLAIMS_TILED_DROPS_A_POINT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Arms `CLAIMS_TILED_DROPS_A_POINT`. Not for production callers.
#[doc(hidden)]
#[cfg(test)]
pub fn force_claims_tiled_drops_a_point(on: bool) {
    CLAIMS_TILED_DROPS_A_POINT.store(on, Ordering::Relaxed);
}

/// Overrides [`claims_tiled`] for the whole process. `None` restores the
/// knob's reading. Not for production callers.
#[doc(hidden)]
#[cfg(test)]
pub fn force_claims_tiled(on: Option<bool>) {
    CLAIMS_TILED_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Waits for every stream of the card to finish (the opening trace's
/// stage boundary, `whir_split::open_trace_lap`); nothing without a card or
/// before the card is up.
pub(crate) fn trace_sync() {
    #[cfg(feature = "cuda")]
    if let Some(be) = math_cuda::device::backend_if_ready() {
        let _ = be.ctx.synchronize();
    }
}

/// [`ROUND_FORM_HOST_ENCODES`] so far.
pub fn round_form_host_encodes() -> u64 {
    ROUND_FORM_HOST_ENCODES.load(Ordering::Relaxed)
}

/// [`SHIFT_CLAIM_BATCHES`] so far.
pub fn shift_claim_batches() -> u64 {
    SHIFT_CLAIM_BATCHES.load(Ordering::Relaxed)
}

pub(crate) fn note_coset_host_encode(levels: usize, num_vars: usize) {
    let count = COSET_HOST_ENCODES.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "[whir] a coset round-0 successor encoded on the HOST from the bound message \
         ({levels}-level fold, message 2^{num_vars}); coset host encodes {count}"
    );
}

/// Whether a coset-ordered round-0 commitment is revived over its stack (its
/// openings evaluated coset by coset) instead of re-encoded: the default under
/// the coset order; a test's override re-encodes. The same bytes either way.
/// `false` in a build without a device.
pub fn coset_openings_in_effect() -> bool {
    match test_setting!(COSET_OPENINGS_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => cfg!(feature = "cuda"),
    }
}

#[cfg(any(test, feature = "test-faults"))]
static COSET_OPENINGS_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides [`coset_openings_in_effect`] for the whole process. `None`
/// restores the default. Not for production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_coset_openings(on: Option<bool>) {
    COSET_OPENINGS_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// [`COSET_INPLACE_OPENS`].
pub fn coset_inplace_opens() -> u64 {
    COSET_INPLACE_OPENS.load(Ordering::Relaxed)
}

/// [`COSET_INPLACE_ASSEMBLED`].
pub fn coset_inplace_assembled() -> u64 {
    COSET_INPLACE_ASSEMBLED.load(Ordering::Relaxed)
}

/// [`COSET_ZERO_TILES`] and [`COSET_MIXED_TILES`].
pub fn coset_inplace_tiles() -> (u64, u64) {
    (
        COSET_ZERO_TILES.load(Ordering::Relaxed),
        COSET_MIXED_TILES.load(Ordering::Relaxed),
    )
}

/// Whether a coset opening reads the stack where it lies instead of
/// assembling it: on; a test's override assembles. The same words either way.
pub fn coset_inplace_in_effect() -> bool {
    test_setting!(COSET_INPLACE_FORCED.load(Ordering::Relaxed), 0) != 2
}

#[cfg(any(test, feature = "test-faults"))]
static COSET_INPLACE_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides [`coset_inplace_in_effect`] for the whole process. `None`
/// restores the default. Not for production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_coset_inplace(on: Option<bool>) {
    COSET_INPLACE_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Whether a chain's first successor is encoded from its bound message (the
/// default; `gpu::encode_successor_in_effect` off or a test's override turns it
/// off). `false` in a build without a device.
pub fn encode_successor_in_effect() -> bool {
    #[cfg(feature = "cuda")]
    {
        encode_successor()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// The lean round count used to reserve opening scratch. Under the default
/// `LAMBDA_VM_WHIR_LEAN_ROUNDS=auto`, the reservation covers three rounds and
/// eligible stacks can take six. Builds without CUDA return `0`.
pub fn lean_rounds_in_effect() -> usize {
    #[cfg(feature = "cuda")]
    {
        lean_rounds()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// Stacked openings over a device codeword whose factors were built on the
/// host — see [`OPEN_HOST_FALLBACKS`]. Zero in a build without a device, where
/// no codeword is on one.
pub fn open_host_fallbacks() -> u64 {
    OPEN_HOST_FALLBACKS.load(Ordering::Relaxed)
}

/// Called where a stacked opening over a device codeword builds its factors on
/// the host: counted, and said, because nothing else would show it.
pub(crate) fn note_open_host_fallback(n_stack: usize) {
    let count = OPEN_HOST_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "[whir] opening factors built on the HOST over a device codeword (stack 2^{n_stack}); \
         open host fallbacks {count}"
    );
}

pub fn open_calls() -> u64 {
    OPEN_CALLS.load(Ordering::Relaxed)
}

/// Grouped chains whose round 0 ran on the card — see [`GROUPED_CARD_CHAINS`].
pub fn grouped_card_chains() -> u64 {
    GROUPED_CARD_CHAINS.load(Ordering::Relaxed)
}

/// Grouped chains over card codewords whose round-0 factors the host built —
/// see [`GROUPED_HOST_CHAINS`]. Zero in a build without a device.
pub fn grouped_host_chains() -> u64 {
    GROUPED_HOST_CHAINS.load(Ordering::Relaxed)
}

/// Grouped round-0 successors folded and combined on the card — see
/// [`GROUPED_COMBINES`].
pub fn grouped_combined_successors() -> u64 {
    GROUPED_COMBINES.load(Ordering::Relaxed)
}

/// Called where a grouped chain over card codewords (held, or served from
/// their stack) builds its round-0 factors on the host: counted once as a
/// chain and once a polynomial
/// ([`note_open_host_fallback`]), and said.
pub(crate) fn note_grouped_host_fallback(polys: usize, n_stack: usize) {
    let count = GROUPED_HOST_CHAINS.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "[whir] a grouped round 0 of {polys} polynomials built on the HOST over device \
         codewords (stack 2^{n_stack}); grouped host chains {count}"
    );
    for _ in 0..polys {
        note_open_host_fallback(n_stack);
    }
}

/// Groups that gave their room back when their commits ended.
pub fn room_parks() -> u64 {
    ROOM_PARKS.load(Ordering::Relaxed)
}

/// Group openings that took their room back.
pub fn room_turns() -> u64 {
    ROOM_TURNS.load(Ordering::Relaxed)
}

/// Group openings whose room the card would not give back.
pub fn room_turn_refusals() -> u64 {
    ROOM_TURN_REFUSALS.load(Ordering::Relaxed)
}

/// Revived groups whose openings' room the card would not promise.
pub fn room_revive_refusals() -> u64 {
    ROOM_REVIVE_REFUSALS.load(Ordering::Relaxed)
}

/// Called where a revive's room is refused.
pub(crate) fn note_revive_room_refused() {
    ROOM_REVIVE_REFUSALS.fetch_add(1, Ordering::Relaxed);
}

/// Groups whose commits' room the card would not promise.
pub fn room_commit_refusals() -> u64 {
    ROOM_COMMIT_REFUSALS.load(Ordering::Relaxed)
}

/// Called where a commit's room is refused.
pub(crate) fn note_commit_room_refused() {
    ROOM_COMMIT_REFUSALS.fetch_add(1, Ordering::Relaxed);
}

/// GKR fraction trees the host built because the card refused their promise.
pub fn gkr_tree_refusals() -> u64 {
    GKR_TREE_REFUSALS.load(Ordering::Relaxed)
}

/// GKR fraction trees a batched argue built on the host because its card
/// path returned none ([`note_gkr_tree_host_built`]).
pub fn gkr_tree_host_builds() -> u64 {
    GKR_TREE_HOST_BUILDS.load(Ordering::Relaxed)
}

/// Reports a batched argue's final fallback, after its card attempts.
pub fn note_gkr_tree_host_built(
    why: &str,
    bin: usize,
    table: usize,
    rows: usize,
    interactions: usize,
    refused: Option<u64>,
) {
    if math_cuda_backend_absent() {
        return;
    }
    #[cfg(feature = "cuda")]
    if refused.is_some() {
        count_gkr_tree_refusal();
    }
    let count = GKR_TREE_HOST_BUILDS.fetch_add(1, Ordering::Relaxed) + 1;
    let cells = rows * interactions.next_power_of_two();
    let held = ledger_reserved();
    let budget = reserve_budget();
    let asked = refused.map_or_else(|| "unavailable".to_string(), |bytes| format!("{bytes} B"));
    eprintln!(
        "BATCHED ARGUE TREE ON THE HOST: {why} · bin {bin} · table {table} · {rows} rows · \
         {interactions} interactions · {cells} padded cells · refused promise {asked} · ledger \
         {held} of {budget} B promised ({} B free) · host-built trees {count}",
        budget.saturating_sub(held),
    );
}

/// Retries after the same-backend opening has freed its room. A tree larger
/// than the whole budget in its smallest layout cannot benefit.
pub fn wait_for_batched_tree_opening(rows: usize, interactions: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        use std::time::{Duration, Instant};

        let cells = rows * interactions.next_power_of_two();
        let asked = math_cuda::gkr::padded_peak_bytes(rows * interactions, cells);
        if asked > reserve_budget() {
            return false;
        }
        let started = Instant::now();
        if let Some(released) =
            crate::gpu_fused::wait_for_opening_release(Some(Duration::from_millis(300)))
        {
            let outcome = if released {
                "opening released"
            } else {
                "timed out"
            };
            eprintln!(
                "BATCHED ARGUE TREE WAIT: {:.3}s · {outcome} · {cells} padded cells · \
                 hand-back promise {asked} B · ledger {} of {} B promised",
                started.elapsed().as_secs_f64(),
                ledger_reserved(),
                reserve_budget(),
            );
            return released;
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (rows, interactions);
    false
}

/// Before a refused batched tree is built on the host: the next group's
/// columns, up beside this argue, leave the card, and the caller tries the
/// card once more. The host tree takes seconds and tens of GiB; the columns go
/// up again at their own group's turn. `false` when nothing was given back.
pub fn give_back_next_upload(rows: usize, interactions: usize) -> bool {
    let started = std::time::Instant::now();
    let before = ledger_reserved();
    if !crate::gpu_fused::take_back_next_upload() {
        return false;
    }
    eprintln!(
        "BATCHED ARGUE TREE ROOM: the next group's columns left the card in {:.3}s and go up at \
         their own turn · {rows} rows · {interactions} interactions · ledger {before} -> {} of {} B \
         promised",
        started.elapsed().as_secs_f64(),
        ledger_reserved(),
        reserve_budget(),
    );
    true
}

#[cfg(feature = "cuda")]
fn math_cuda_backend_absent() -> bool {
    math_cuda::device::backend().is_err()
}

#[cfg(not(feature = "cuda"))]
fn math_cuda_backend_absent() -> bool {
    true
}

/// Rooms a group sized, for its commits or its openings' turn.
pub fn room_sizings() -> u64 {
    ROOM_SIZINGS.load(Ordering::Relaxed)
}

/// Rooms sized to the turn they cover rather than to a whole base codeword.
pub fn rooms_turn_sized() -> u64 {
    ROOMS_TURN_SIZED.load(Ordering::Relaxed)
}

/// Called where a group sizes a room: `turn_sized` unless
/// `gpu::room_resize` has it promise a whole codeword.
pub(crate) fn note_room_sized(turn_sized: bool) {
    ROOM_SIZINGS.fetch_add(1, Ordering::Relaxed);
    if turn_sized {
        ROOMS_TURN_SIZED.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn reset_call_counters() {
    COMMIT_CALLS.store(0, Ordering::Relaxed);
    HOST_FALLBACKS.reset();
    COMMIT_ERRORS.store(0, Ordering::Relaxed);
    TREE_COMMIT_ERRORS.store(0, Ordering::Relaxed);
    SUMCHECK_CALLS.store(0, Ordering::Relaxed);
    SUMCHECK_ROUNDS.store(0, Ordering::Relaxed);
    EVALUATE_CALLS.store(0, Ordering::Relaxed);
    HOST_EVALUATE_CALLS.store(0, Ordering::Relaxed);
    ARGUE_XCHECKS.store(0, Ordering::Relaxed);
    ARGUE_TABLES_ON_CARD.store(0, Ordering::Relaxed);
    ARGUE_TABLE_XCHECKS.store(0, Ordering::Relaxed);
    LEAN_PROGRAMS.store(0, Ordering::Relaxed);
    LEAN_PROGRAM_XCHECKS.store(0, Ordering::Relaxed);
    TREE_CALLS.store(0, Ordering::Relaxed);
    FACTOR_CALLS.store(0, Ordering::Relaxed);
    OPEN_CALLS.store(0, Ordering::Relaxed);
    LEAN_OPEN_CALLS.store(0, Ordering::Relaxed);
    LEAN_TILE_OPENS.store(0, Ordering::Relaxed);
    FUSED_FOLD_CALLS.store(0, Ordering::Relaxed);
    RESIDENT_FOLD_CALLS.store(0, Ordering::Relaxed);
    ENCODED_SUCCESSORS.store(0, Ordering::Relaxed);
    ENCODE_DECLINES.store(0, Ordering::Relaxed);
    COSET_OPENINGS.store(0, Ordering::Relaxed);
    COSET_FALLBACKS.store(0, Ordering::Relaxed);
    COSET_HOST_ENCODES.store(0, Ordering::Relaxed);
    ROUND_FORM_HOST_ENCODES.store(0, Ordering::Relaxed);
    SHIFT_CLAIM_BATCHES.store(0, Ordering::Relaxed);
    SHIFT_CLAIM_TILED_BATCHES.store(0, Ordering::Relaxed);
    COSET_INPLACE_OPENS.store(0, Ordering::Relaxed);
    COSET_INPLACE_ASSEMBLED.store(0, Ordering::Relaxed);
    COSET_ZERO_TILES.store(0, Ordering::Relaxed);
    COSET_MIXED_TILES.store(0, Ordering::Relaxed);
    OPEN_HOST_FALLBACKS.store(0, Ordering::Relaxed);
    GROUPED_CARD_CHAINS.store(0, Ordering::Relaxed);
    GROUPED_HOST_CHAINS.store(0, Ordering::Relaxed);
    GROUPED_COMBINES.store(0, Ordering::Relaxed);
    ROOM_PARKS.store(0, Ordering::Relaxed);
    ROOM_TURNS.store(0, Ordering::Relaxed);
    ROOM_TURN_REFUSALS.store(0, Ordering::Relaxed);
    ROOM_REVIVE_REFUSALS.store(0, Ordering::Relaxed);
    ROOM_COMMIT_REFUSALS.store(0, Ordering::Relaxed);
    ROOM_SIZINGS.store(0, Ordering::Relaxed);
    ROOMS_TURN_SIZED.store(0, Ordering::Relaxed);
    crate::gkr_input_real::reset_counts();
    #[cfg(feature = "cuda")]
    math_cuda::round_slot::reset_counts();
}

/// A sumcheck's round proofs, the challenges they drew, and what every slot
/// was bound to — the factors are folded where they lie, so their values at
/// the sumcheck's point are already there when the rounds end.
/// What a resident sumcheck's rounds on device leave: the rounds, the point
/// they drew, and **every** factor — resident and not — as the last fold left
/// it. One value each when the device ran the cube out, a cube when it stopped
/// at the crossover for the caller to finish.
type ResidentRounds<E> = (
    Vec<crate::sumcheck::RoundProof<E>>,
    Vec<math::field::element::FieldElement<E>>,
    Vec<crate::mle::Mle<E>>,
);

type SumcheckRounds<E> = (
    Vec<crate::sumcheck::RoundProof<E>>,
    Vec<math::field::element::FieldElement<E>>,
    Vec<crate::mle::Mle<E>>,
);

/// What a grouped chain's round 0 hands back ([`GroupedFactors::rounds`]): its
/// messages, its challenges (the data ones, then the index's), and the one
/// opening every later round runs on.
type GroupedRounds<E> = (
    Vec<crate::sumcheck::RoundProof<E>>,
    Vec<math::field::element::FieldElement<E>>,
    OpeningFactors,
);

/// Codeword size below which the host wins: the kernels are a dozen launches
/// and a round trip, and a small NTT finishes in host cache before that.
#[cfg(feature = "cuda")]
const COMMIT_THRESHOLD: usize = 1 << 16;

/// Per query an authentication path, and the tree's Merkle cap.
pub(crate) type PathsAndCap = (
    Vec<Vec<crate::whir_commit::Commitment>>,
    Vec<crate::whir_commit::Commitment>,
);

/// Siblings on a full path of a tree over `leaves` leaves: one per level.
#[cfg(feature = "cuda")]
fn path_len(leaves: usize) -> usize {
    leaves.trailing_zeros() as usize
}

/// A byte buffer of Merkle nodes, relabelled as nodes without copying.
///
/// A tree over a stacked polynomial is hundreds of megabytes; chunking it into
/// arrays would copy all of it to change nothing but the type.
#[cfg(feature = "cuda")]
fn nodes_in_place(bytes: Vec<u8>) -> Option<Vec<crate::whir_commit::Commitment>> {
    const N: usize = crate::whir_hash::WHIR_DIGEST_BYTES;
    if !bytes.len().is_multiple_of(N) {
        return None;
    }
    if !bytes.capacity().is_multiple_of(N) {
        // PoC (40-byte nodes): a capacity that is no whole number of nodes
        // cannot be reinterpreted; copy.
        return bytes
            .chunks_exact(N)
            .map(|node| <crate::whir_commit::Commitment>::try_from(node).ok())
            .collect();
    }
    // SAFETY: `crate::whir_commit::Commitment` has the alignment of `u8` and N times its size, so
    // the allocation describes the same bytes either way.
    let mut bytes = core::mem::ManuallyDrop::new(bytes);
    Some(unsafe {
        Vec::from_raw_parts(
            bytes.as_mut_ptr() as *mut crate::whir_commit::Commitment,
            bytes.len() / N,
            bytes.capacity() / N,
        )
    })
}

/// Op tags the sumcheck kernel reads. MUST stay in sync with
/// `crypto/math-cuda/kernels/sumcheck.cu`.
pub mod op {
    pub const FIXED: u32 = 0;
    pub const VAR: u32 = 1;
    pub const ADD: u32 = 2;
    pub const SUB: u32 = 3;
    pub const MUL: u32 = 4;
    pub const NEG: u32 = 5;
}

/// A program lowered for the device: the nodes (two u64 each, `op | a << 32`
/// then `b | res << 32`), the ext3 constants they read (three u64 each), the
/// slot file's width and the slot the root lands in.
#[derive(Clone, Debug)]
pub struct Lowered {
    pub nodes: Vec<u64>,
    pub consts: Vec<u64>,
    pub num_slots: usize,
    pub root_slot: u32,
}

/// Slots the round kernel will hold per thread before the dispatch declines.
///
/// The slot file is `slots * EXT_BYTES * threads` bytes and the scratch budget is
/// fixed, so a wider program buys fewer threads. This is where that stops
/// being a trade: at 8192 live values a single block of 256 already wants
/// 48 MiB, and a launch of one block is not a launch.
///
/// It is a cliff, not a dial. The real AIRs peak near a thousand — the widest
/// precompile lowers to 1036 — and a cap below that sends the tables with the
/// *most* work per row to the host, which is where they cost the most.
pub const MAX_SLOTS: usize = 8192;

/// Cube size below which the host wins for a table of one or two factors: the
/// rounds are a launch and a round trip each, and a small cube fits in cache.
#[cfg(feature = "cuda")]
const SUMCHECK_THRESHOLD: usize = 1 << 12;

/// Device bytes promised for as long as the returned handle lives.
///
/// The caller is a structure whose parts are allocated and freed one at a time
/// — a group of commitments and the working set its commits and openings take
/// turns with — so what it promises is the turn, not the sum.
#[cfg(feature = "cuda")]
pub fn reserve_room(bytes: u64) -> Option<DeviceRoom> {
    math_cuda::device::reserve(bytes).map(DeviceRoom)
}

#[cfg(not(feature = "cuda"))]
pub fn reserve_room(_bytes: u64) -> Option<DeviceRoom> {
    None
}

/// Whether a group gives its room back between its last commit and its first
/// opening, and takes it again for the openings ([`take_turn`]). `true` unless
/// a test forces it off (`force_room_park`), which holds it from the commit
/// to the last opening as before.
///
/// Between the two runs the whole per-table argument, which reserves against
/// the same budget and never touches the room: the room is a promise for the
/// turns the commits and the openings take, and the argument takes none. Held
/// across it, it is a codeword's worth of budget the argument is refused.
pub(crate) fn room_park() -> bool {
    match test_setting!(ROOM_PARK_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => true,
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ROOM_PARK_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides [`room_park`] for the whole process — for a test that commits and
/// opens both ways in one binary. `None` restores the default. Not for
/// production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_room_park(on: Option<bool>) {
    ROOM_PARK_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Called where a group gives its room back after its commits.
pub(crate) fn note_room_parked() {
    ROOM_PARKS.fetch_add(1, Ordering::Relaxed);
}

/// Takes a parked group's room back for its openings: `bytes` promised until
/// the returned handle drops, or `None`, counted and said.
///
/// ⛔ WHY IT CAN BE REFUSED. Anything that reserves between the group's last
/// commit and this call can have taken the bytes. In the production drivers
/// that is the argument of the same proof, whose reservations are all released
/// by the time its last table is argued — and the leaf layers the commits
/// retained, which `reserve` evicts on a miss, so a retained layer never
/// outranks a turn. A second proof on the same card in the same process is the
/// case that can hold the bytes past this point, and a test binary running in
/// parallel is one.
///
/// ⛔ WHAT A REFUSAL DOES: the opening runs on the device anyway, UNPROMISED.
/// Its codewords are on the card with no host copy (`fold_held` has nowhere to
/// fold a device codeword the device declines) and the transcript has absorbed
/// their roots, so there is no host path to fall back to — declining here would
/// be failing the proof. What runs unpromised is one opening's working set:
/// with the lean opening and the fused fold, about a quarter of a codeword —
/// where before them every opening ran nearly three codewords past the room it
/// had. If the card then really is full, the factors fall to the host and
/// [`open_host_fallbacks`] counts them, or a fold fails with
/// [`crate::Error::DeviceFailed`] — both loud, neither silent.
pub(crate) fn take_turn(bytes: u64, polys: usize, n_stack: usize) -> Option<DeviceRoom> {
    if let Some(room) = reserve_room(bytes) {
        ROOM_TURNS.fetch_add(1, Ordering::Relaxed);
        return Some(room);
    }
    let count = ROOM_TURN_REFUSALS.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "[whir] opening turn REFUSED: {} MiB for a group of {polys} at 2^{n_stack}, {} — \
         opening on the device UNPROMISED; room turn refusals {count}",
        bytes >> 20,
        budget_headroom(),
    );
    None
}

/// The budget left to promise, for a refusal's line.
#[cfg(feature = "cuda")]
fn budget_headroom() -> String {
    match math_cuda::device::backend() {
        Ok(be) => format!(
            "budget headroom {} MiB",
            be.vram_budget_bytes().saturating_sub(be.reserved_bytes()) >> 20
        ),
        Err(_) => "no device".to_string(),
    }
}

#[cfg(not(feature = "cuda"))]
fn budget_headroom() -> String {
    "no device".to_string()
}

/// Host bytes the card's pinned staging buffers hold
/// ([`math_cuda::device::pinned_host_bytes`]); 0 without a device.
#[cfg(feature = "cuda")]
pub fn pinned_host_bytes() -> usize {
    math_cuda::device::pinned_host_bytes()
}

#[cfg(not(feature = "cuda"))]
pub fn pinned_host_bytes() -> usize {
    0
}

/// Opens a window over the device ledger's peak
/// ([`math_cuda::device::reset_window_high_water`]); nothing without a device.
#[cfg(feature = "cuda")]
pub fn reset_reserved_window() {
    math_cuda::device::reset_window_high_water();
}

#[cfg(not(feature = "cuda"))]
pub fn reset_reserved_window() {}

/// The ledger's peak since [`reset_reserved_window`]; 0 without a device.
#[cfg(feature = "cuda")]
pub fn reserved_window_peak() -> u64 {
    math_cuda::device::window_high_water()
}

#[cfg(not(feature = "cuda"))]
pub fn reserved_window_peak() -> u64 {
    0
}

/// What the ledger has promised right now; 0 without a device.
#[cfg(feature = "cuda")]
pub fn ledger_reserved() -> u64 {
    math_cuda::device::backend()
        .map(|be| be.reserved_bytes())
        .unwrap_or(0)
}

#[cfg(not(feature = "cuda"))]
pub fn ledger_reserved() -> u64 {
    0
}

/// Sets the device up ahead of its first use, without counting as a device
/// entry ([`math_cuda::device::set_up_backend`]); nothing without a device.
#[cfg(feature = "cuda")]
pub fn set_up_device() {
    math_cuda::device::set_up_backend();
}

#[cfg(not(feature = "cuda"))]
pub fn set_up_device() {}

/// The card settled: every stream's pending frees landed and the memory
/// pool's unused blocks handed back (`math_cuda::device::drain_and_trim`),
/// then `(pool bytes in use, the pool's peak since the last call, the
/// device's free bytes, its total)`, the peak started again. `None` without
/// a device.
#[cfg(feature = "cuda")]
pub fn settle_card() -> Option<(u64, u64, u64, u64)> {
    settle_card_on(true)
}

/// [`settle_card`] with the pool left holding its pages (no trim): the
/// context drained, the same readings. A caller that allocates again at once
/// reuses those pages instead of mapping them anew.
#[cfg(feature = "cuda")]
pub fn settle_card_untrimmed() -> Option<(u64, u64, u64, u64)> {
    settle_card_on(false)
}

/// [`settle_card_untrimmed`] with the pages the pool holds idle counted as
/// free: `(pool bytes in use, its peak, the device's free bytes plus the
/// pool's idle ones, the device's total)`. For a caller that allocates again at
/// once through the same pool (a range's leaf right after its base openings):
/// it reuses those pages, so it neither waits for their trim nor maps them
/// anew, and its budget still counts them.
///
/// A failed drain or pool reading falls back to [`settle_card`] (drained,
/// trimmed, the device's free bytes alone), said on stderr: the reading is
/// never one the pool's counts did not settle.
#[cfg(feature = "cuda")]
pub fn settle_card_keeping_pool() -> Option<(u64, u64, u64, u64)> {
    let kept = || -> Result<(u64, u64, u64, u64), String> {
        let be = math_cuda::device::backend().map_err(|e| format!("{e:?}"))?;
        math_cuda::device::drain_untrimmed().map_err(|e| format!("drain: {e:?}"))?;
        let (free, total) = be.device_mem_info().ok_or("the device's memory")?;
        // Read after the device's free bytes and together: a block the pool
        // takes in between counts once at most.
        let (used, peak) = math_cuda::device::pool_used_bytes().map_err(|e| format!("{e:?}"))?;
        let (held, _) = math_cuda::device::pool_reserved_bytes().map_err(|e| format!("{e:?}"))?;
        // The same peak bookkeeping as [`settle_card_on`].
        let peak = peak.max(POOL_USED_PEAK_SEEN.swap(0, Ordering::Relaxed));
        let _ = math_cuda::device::reset_pool_high_water();
        let _ = math_cuda::device::reset_pool_reserved_high_water();
        POOL_RESERVED_PEAK_SEEN.store(0, Ordering::Relaxed);
        Ok((
            used,
            peak,
            free.saturating_add(held.saturating_sub(used)),
            total,
        ))
    };
    kept()
        .inspect_err(|why| eprintln!("CARD SETTLE kept pool unread ({why}): drained and trimmed"))
        .ok()
        .or_else(settle_card)
}

#[cfg(feature = "cuda")]
fn settle_card_on(trim: bool) -> Option<(u64, u64, u64, u64)> {
    let be = math_cuda::device::backend().ok()?;
    let _ = if trim {
        math_cuda::device::drain_and_trim()
    } else {
        math_cuda::device::drain_untrimmed()
    };
    let (used, peak) = math_cuda::device::pool_used_bytes().ok()?;
    // A card window ([`card_window_start`]) restarts the high-water mark; what
    // it had seen since this reading's last one is kept and counted here.
    let peak = peak.max(POOL_USED_PEAK_SEEN.swap(0, Ordering::Relaxed));
    let _ = math_cuda::device::reset_pool_high_water();
    let _ = math_cuda::device::reset_pool_reserved_high_water();
    POOL_RESERVED_PEAK_SEEN.store(0, Ordering::Relaxed);
    let (free, total) = be.device_mem_info()?;
    Some((used, peak, free, total))
}

/// The pool's used high-water marks a card window took over since the last
/// [`settle_card`]; folded into its peak.
#[cfg(feature = "cuda")]
static POOL_USED_PEAK_SEEN: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "cuda")]
static POOL_RESERVED_PEAK_SEEN: AtomicU64 = AtomicU64::new(0);

/// The real card through a window of the prover ([`card_window_start`] …
/// [`card_window_end`]), beside the ledger: the default pool's used and
/// reserved high-water marks over the window, what the pool holds and the
/// device has free at its end, and the device's total. The pool's reserved
/// bytes are the card it holds; what else the process holds (the context,
/// modules, allocations outside the pool) is `total − free − reserved_now`,
/// so the card's real peak over the window is that plus `reserved_peak`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardWindow {
    pub used_peak: u64,
    pub reserved_peak: u64,
    pub reserved_now: u64,
    pub free_now: u64,
    pub total: u64,
}

impl CardWindow {
    /// The card's real peak over the window: what the process held outside
    /// the pool at its end, plus the pool's reserved peak.
    pub fn real_peak(&self) -> u64 {
        self.total
            .saturating_sub(self.free_now)
            .saturating_sub(self.reserved_now)
            .saturating_add(self.reserved_peak)
    }
}

/// Starts a card window: the pool's high-water marks restarted (what they
/// held kept for [`settle_card`]). A report: nothing else moves.
#[cfg(feature = "cuda")]
pub fn card_window_start() {
    if math_cuda::device::backend().is_err() {
        return;
    }
    if let Ok((_, used_high)) = math_cuda::device::pool_used_bytes() {
        POOL_USED_PEAK_SEEN.fetch_max(used_high, Ordering::Relaxed);
    }
    if let Ok((_, reserved_high)) = math_cuda::device::pool_reserved_bytes() {
        POOL_RESERVED_PEAK_SEEN.fetch_max(reserved_high, Ordering::Relaxed);
    }
    let _ = math_cuda::device::reset_pool_high_water();
    let _ = math_cuda::device::reset_pool_reserved_high_water();
}

/// Ends a card window ([`card_window_start`]): `None` without a card or when
/// a reading fails.
#[cfg(feature = "cuda")]
pub fn card_window_end() -> Option<CardWindow> {
    let be = math_cuda::device::backend().ok()?;
    let (used_now, used_high) = math_cuda::device::pool_used_bytes().ok()?;
    let (reserved_now, reserved_high) = math_cuda::device::pool_reserved_bytes().ok()?;
    let (free_now, total) = be.device_mem_info()?;
    POOL_USED_PEAK_SEEN.fetch_max(used_high, Ordering::Relaxed);
    POOL_RESERVED_PEAK_SEEN.fetch_max(reserved_high, Ordering::Relaxed);
    Some(CardWindow {
        // The driver's high-water mark restarts at zero and rises with the
        // next allocation: the larger of it and what is used now.
        used_peak: used_high.max(used_now),
        reserved_peak: reserved_high.max(reserved_now),
        reserved_now,
        free_now,
        total,
    })
}

/// The pool's reserved high-water mark since the last [`card_window_start`]
/// (or what it reserves now, if more); 0 without a device. A report.
#[cfg(feature = "cuda")]
pub fn pool_reserved_high() -> u64 {
    math_cuda::device::pool_reserved_bytes()
        .map(|(now, high)| high.max(now))
        .unwrap_or(0)
}

#[cfg(not(feature = "cuda"))]
pub fn pool_reserved_high() -> u64 {
    0
}

/// What the default memory pool holds of the card now; 0 without a device. It
/// moves no high-water mark (unlike [`card_window_start`]), so a reading
/// taken beside another window's leaves it whole. With the pool keeping every
/// freed block, the value only rises, so readings before and after a step
/// show what that step (and whatever ran beside it) made the pool take from
/// the card. A report.
#[cfg(feature = "cuda")]
pub fn pool_reserved_now() -> u64 {
    math_cuda::device::pool_reserved_bytes()
        .map(|(now, _)| now)
        .unwrap_or(0)
}

#[cfg(not(feature = "cuda"))]
pub fn pool_reserved_now() -> u64 {
    0
}

#[cfg(not(feature = "cuda"))]
pub fn card_window_start() {}

#[cfg(not(feature = "cuda"))]
pub fn card_window_end() -> Option<CardWindow> {
    None
}

#[cfg(not(feature = "cuda"))]
pub fn settle_card() -> Option<(u64, u64, u64, u64)> {
    None
}

#[cfg(not(feature = "cuda"))]
pub fn settle_card_untrimmed() -> Option<(u64, u64, u64, u64)> {
    None
}

#[cfg(not(feature = "cuda"))]
pub fn settle_card_keeping_pool() -> Option<(u64, u64, u64, u64)> {
    None
}

/// What the ledger may promise in all; 0 without a device.
#[cfg(feature = "cuda")]
pub fn reserve_budget() -> u64 {
    math_cuda::device::backend()
        .map(|be| be.vram_budget_bytes())
        .unwrap_or(0)
}

#[cfg(not(feature = "cuda"))]
pub fn reserve_budget() -> u64 {
    0
}

/// What a pair owner's admission reads as the card's budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerBudget {
    /// No card in this build (host builds and host tests).
    NoCard,
    /// A card build whose budget is not known: the backend lookup failed, or
    /// the memory query failed and left the unbounded sentinel.
    Unknown,
    /// The ledger's budget; 0 promises nothing.
    Known(u64),
}

/// [`reserve_budget`] as an owner's admission reads it ([`OwnerBudget`]).
#[cfg(feature = "cuda")]
pub fn owner_budget() -> OwnerBudget {
    match math_cuda::device::backend().map(|be| be.vram_budget_bytes()) {
        Err(_) | Ok(u64::MAX) => OwnerBudget::Unknown,
        Ok(bytes) => OwnerBudget::Known(bytes),
    }
}

#[cfg(not(feature = "cuda"))]
pub fn owner_budget() -> OwnerBudget {
    OwnerBudget::NoCard
}

/// Whether the GKR trees a bin builds under `ladder` take the default layout
/// (a two-layer ladder skipping the odd levels below the input, two levels
/// folded a pass), the one an owner's admission prices. Both two-layer
/// ladders build the same trees (`DoubleC2` only draws `c₂` on more steps).
/// Always without a card.
pub fn gkr_tree_layout_is_default(ladder: crate::gkr_lockstep::GkrLadder) -> bool {
    #[cfg(feature = "cuda")]
    {
        ladder.layers() == 2 && skip_middle_word() && math_cuda::gkr::two_level_folds::enabled()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ladder;
        true
    }
}

/// `LAMBDA_VM_GKR_TREE_SKIP_MIDDLE`, read once (on unless `0`).
#[cfg(feature = "cuda")]
fn skip_middle_word() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| {
        crate::logup::knob_on_unless_zero(
            std::env::var("LAMBDA_VM_GKR_TREE_SKIP_MIDDLE")
                .ok()
                .as_deref(),
        )
    })
}

/// Moves the device ledger's budget to `bytes` and returns the one it
/// replaces (`0`, and nothing moved, without a device). Promises already made
/// stay made.
#[cfg(feature = "cuda")]
pub fn set_reserve_budget(bytes: u64) -> u64 {
    math_cuda::device::backend()
        .map(|be| be.set_vram_budget_bytes(bytes))
        .unwrap_or(0)
}

#[cfg(not(feature = "cuda"))]
pub fn set_reserve_budget(_bytes: u64) -> u64 {
    0
}

/// Moves the second driver's ledger budget to `bytes` (the two-card split's
/// second backend, when it was made and started), and returns the one it
/// replaces; `None`, and nothing moved, without one. Promises already made
/// stay made.
#[cfg(feature = "cuda")]
pub fn set_second_reserve_budget(bytes: u64) -> Option<u64> {
    math_cuda::device::second_backend_started().map(|be| be.set_vram_budget_bytes(bytes))
}

#[cfg(not(feature = "cuda"))]
pub fn set_second_reserve_budget(_bytes: u64) -> Option<u64> {
    None
}

/// Whether the second driver's backend shares card 0 (forced with one card):
/// two ledgers on one card ([`math_cuda::device::second_backend_on_card_0`]);
/// `false` without a device build.
#[cfg(feature = "cuda")]
pub fn second_shares_card_0() -> bool {
    math_cuda::device::second_backend_on_card_0()
}

#[cfg(not(feature = "cuda"))]
pub fn second_shares_card_0() -> bool {
    false
}

/// While it lives, this thread's device calls draw their streams from the
/// background pool ([`math_cuda::stream_class`]), when one exists; nothing
/// without a device. It belongs to the thread that took it.
#[cfg(feature = "cuda")]
pub struct BackgroundStreams(#[allow(dead_code)] math_cuda::stream_class::ClassGuard);

#[cfg(not(feature = "cuda"))]
pub struct BackgroundStreams;

/// Whether phase B's openings run on a backend of their own, card 1's when
/// the process sees two cards ([`math_cuda::device::two_card_openings`],
/// `LAMBDA_VM_TWO_CARD_OPENINGS`); `false` without a device build.
#[cfg(feature = "cuda")]
pub fn two_card_openings() -> bool {
    math_cuda::device::two_card_openings()
}

#[cfg(not(feature = "cuda"))]
pub fn two_card_openings() -> bool {
    false
}

/// Whether phase B's openings really ran on a backend of their own, not
/// fallen back to card 0's ([`math_cuda::device::openings_on_own_backend`]);
/// `false` without a device build.
#[cfg(feature = "cuda")]
pub fn openings_on_own_backend() -> bool {
    math_cuda::device::openings_on_own_backend()
}

#[cfg(not(feature = "cuda"))]
pub fn openings_on_own_backend() -> bool {
    false
}

/// Runs `f` as phase B's openings' device work: on the openings' card, its
/// parallel iterators too, under the two-card openings; `f()` here otherwise
/// ([`math_cuda::device::on_openings_card`]).
#[cfg(feature = "cuda")]
pub fn on_openings_card<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    math_cuda::device::on_openings_card(f)
}

#[cfg(not(feature = "cuda"))]
pub fn on_openings_card<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    f()
}

/// The second card failed mid-prove: every two-card knob inert from now on
/// ([`math_cuda::device::mark_second_failed`]); nothing without a device build.
#[cfg(feature = "cuda")]
pub fn mark_second_failed(why: &str) {
    math_cuda::device::mark_second_failed(why);
}

#[cfg(not(feature = "cuda"))]
pub fn mark_second_failed(_why: &str) {}

/// Whether the two-card split's knob is on in this process
/// ([`math_cuda::device::two_card_split`], `LAMBDA_VM_TWO_CARD_SPLIT`), ready
/// or not; `false` without a device build.
#[cfg(feature = "cuda")]
pub fn two_card_split_on() -> bool {
    math_cuda::device::two_card_split()
}

#[cfg(not(feature = "cuda"))]
pub fn two_card_split_on() -> bool {
    false
}

/// Whether the recursion levels' split is on in this process
/// ([`math_cuda::device::two_card_levels`], `LAMBDA_VM_TWO_CARD_LEVELS`),
/// ready or not; `false` without a device build.
#[cfg(feature = "cuda")]
pub fn two_card_levels_on() -> bool {
    math_cuda::device::two_card_levels()
}

#[cfg(not(feature = "cuda"))]
pub fn two_card_levels_on() -> bool {
    false
}

/// Whether phase B may split its groups over two cards
/// ([`math_cuda::device::two_card_split_ready`], `LAMBDA_VM_TWO_CARD_SPLIT`):
/// the split on, its second backend and pool started; `false` without a
/// device build.
#[cfg(feature = "cuda")]
pub fn two_card_split_ready() -> bool {
    math_cuda::device::two_card_split_ready()
}

#[cfg(not(feature = "cuda"))]
pub fn two_card_split_ready() -> bool {
    false
}

/// Runs `f` as the split's second driver's work: in its own pool, every
/// device call on the second card ([`math_cuda::device::on_second_card`]);
/// `f()` here without a device build.
#[cfg(feature = "cuda")]
pub fn on_second_card<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    math_cuda::device::on_second_card(f)
}

#[cfg(not(feature = "cuda"))]
pub fn on_second_card<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    f()
}

/// Runs `f` as the split's second driver's openings, in their own pool on the
/// second card ([`math_cuda::device::on_second_card_openings`]); `f()` here
/// without a device build.
#[cfg(feature = "cuda")]
pub fn on_second_card_openings<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    math_cuda::device::on_second_card_openings(f)
}

#[cfg(not(feature = "cuda"))]
pub fn on_second_card_openings<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    f()
}

/// Runs `f` on this thread in the split's second role: every device call on
/// the second card; for work with no parallel iterator of its own (an
/// upload). `f()` without a device build.
#[cfg(feature = "cuda")]
pub fn in_second_role<R>(f: impl FnOnce() -> R) -> R {
    let _role = math_cuda::device::enter_role(math_cuda::device::DeviceRole::Second);
    f()
}

/// Without a device build the role is the host's; the counts go to the second
/// card's slot ([`ByCard`]), so a second commit lane's are its own.
#[cfg(not(feature = "cuda"))]
pub fn in_second_role<R>(f: impl FnOnce() -> R) -> R {
    let _slot = enter_lane_slot(Some(1));
    f()
}

/// Whether the process opted in to indexed placement.
pub fn has_indexed_cards() -> bool {
    #[cfg(feature = "cuda")]
    {
        math_cuda::device::card_set().has_explicit_cards()
    }
    #[cfg(not(feature = "cuda"))]
    false
}

/// Snapshot the explicit topology and prepare every eligible worker.
pub fn indexed_cards() -> Result<Option<Vec<usize>>, String> {
    #[cfg(feature = "cuda")]
    if let Some(cards) = math_cuda::device::card_set().configured_indices()? {
        if cards.is_empty() {
            return Err("no configured CUDA card is available".into());
        }
        for &card in &cards {
            if !math_cuda::device::indexed_card_ready(card) {
                return Err(format!("configured CUDA card {card} did not initialize"));
            }
        }
        return Ok(Some(cards));
    }
    Ok(None)
}

/// An ordered lease across the physical GPUs used by an indexed recursion phase.
pub fn indexed_recursion_leases(cards: &[usize]) -> Vec<std::sync::MutexGuard<'static, ()>> {
    #[cfg(feature = "cuda")]
    {
        math_cuda::device::card_set().recursion_leases(cards)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cards;
        Vec::new()
    }
}

/// Land work from every started peer before the primary card's reading.
pub fn settle_peer_cards(trim: bool) {
    #[cfg(feature = "cuda")]
    {
        let cards = math_cuda::device::card_set();
        if !cards.has_explicit_cards() {
            return;
        }
        let mut seen = std::collections::BTreeSet::new();
        if let Some(main) = cards.started(0) {
            seen.insert(main.ordinal());
        }
        for index in cards
            .started_indices()
            .into_iter()
            .filter(|&index| index != 0)
        {
            let backend = cards.started(index).expect("card started");
            let trim = trim && seen.insert(backend.ordinal());
            in_indexed_card(index, || {
                let _ = if trim {
                    math_cuda::device::drain_and_trim()
                } else {
                    math_cuda::device::drain_untrimmed()
                };
            });
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = trim;
}

/// The owner ordinal and total physical VRAM of an initialized backend.
pub fn card_memory(card: usize) -> Option<(usize, u64)> {
    #[cfg(feature = "cuda")]
    {
        let backend = math_cuda::device::card_set().started(card)?;
        let (_, total) = backend.device_mem_info()?;
        Some((backend.ordinal(), total))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = card;
        None
    }
}

/// The previous budget follows its backend even if that backend is quarantined.
pub struct CardBudget {
    #[cfg(feature = "cuda")]
    backend: &'static math_cuda::device::Backend,
    pub previous: u64,
    #[cfg(feature = "cuda")]
    previous_physical: Option<u64>,
}

pub fn override_card_budget(card: usize, bytes: u64, physical: Option<u64>) -> Option<CardBudget> {
    #[cfg(feature = "cuda")]
    {
        let backend = math_cuda::device::card_set().started(card)?;
        Some(CardBudget {
            backend,
            previous: backend.set_vram_budget_bytes(bytes),
            previous_physical: physical.and_then(|bytes| backend.set_alias_budget(bytes)),
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (card, bytes, physical);
        None
    }
}

impl Drop for CardBudget {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.backend.set_vram_budget_bytes(self.previous);
            if let Some(bytes) = self.previous_physical {
                self.backend.set_alias_budget(bytes);
            }
        }
    }
}

/// Run on a card's host pool. Openings have an independent pool.
pub fn on_indexed_card<R: Send>(card: usize, opening: bool, f: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "cuda")]
    {
        math_cuda::device::on_indexed_card(card, opening, f)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (card, opening);
        f()
    }
}

/// Bind a plain worker that does not submit tasks to Rayon.
pub fn in_indexed_card<R>(card: usize, f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "cuda")]
    {
        math_cuda::device::in_indexed_card(card, f)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = card;
        f()
    }
}

/// Capture the calling worker's binding for a new plain thread.
pub fn inherit_card<R>(f: impl FnOnce() -> R + Send) -> impl FnOnce() -> R + Send {
    #[cfg(feature = "cuda")]
    let role = math_cuda::device::current_role();
    move || {
        #[cfg(feature = "cuda")]
        let _role = math_cuda::device::enter_role(role);
        f()
    }
}

pub fn mark_indexed_card_failed(card: usize, why: &str) {
    #[cfg(feature = "cuda")]
    math_cuda::device::mark_indexed_card_failed(card, why);
    #[cfg(not(feature = "cuda"))]
    let _ = (card, why);
}

/// Marks this thread's stream draws as background work until the guard drops.
#[cfg(feature = "cuda")]
pub fn background_streams() -> BackgroundStreams {
    BackgroundStreams(math_cuda::stream_class::enter(
        math_cuda::stream_class::StreamClass::Background,
    ))
}

#[cfg(not(feature = "cuda"))]
pub fn background_streams() -> BackgroundStreams {
    BackgroundStreams
}

/// While it lives, every background-class thread ([`background_streams`])
/// reads back from the card through a pinned buffer with a blocking-sync event
/// wait ([`math_cuda::readback`]); nothing without a device.
#[cfg(feature = "cuda")]
pub struct PinnedReadbacks(#[allow(dead_code)] math_cuda::readback::PinnedReadbacks);

#[cfg(not(feature = "cuda"))]
pub struct PinnedReadbacks;

/// Turns pinned read-backs on until the guard drops.
#[cfg(feature = "cuda")]
pub fn pinned_readbacks() -> PinnedReadbacks {
    PinnedReadbacks(math_cuda::readback::pinned())
}

#[cfg(not(feature = "cuda"))]
pub fn pinned_readbacks() -> PinnedReadbacks {
    PinnedReadbacks
}

/// Background-class read-backs so far, `(pinned, pageable)`, and the bytes
/// the pinned buffers hold now ([`math_cuda::readback`]); zeros without a
/// device.
#[cfg(feature = "cuda")]
pub fn background_readbacks() -> (u64, u64, u64) {
    let (pinned, pageable) = math_cuda::readback::background_copies();
    (pinned, pageable, math_cuda::readback::pinned_bytes())
}

#[cfg(not(feature = "cuda"))]
pub fn background_readbacks() -> (u64, u64, u64) {
    (0, 0, 0)
}

/// Stream draws so far, `(foreground pool, background pool)`
/// ([`math_cuda::stream_class::draws`]); `(0, 0)` without a device.
#[cfg(feature = "cuda")]
pub fn stream_draws() -> (u64, u64) {
    math_cuda::stream_class::draws()
}

#[cfg(not(feature = "cuda"))]
pub fn stream_draws() -> (u64, u64) {
    (0, 0)
}

/// The argument's device fallbacks so far
/// ([`math_cuda::device::device_fallbacks`]); 0 without a device.
#[cfg(feature = "cuda")]
pub fn argue_device_fallbacks() -> u64 {
    math_cuda::device::device_fallbacks()
}

#[cfg(not(feature = "cuda"))]
pub fn argue_device_fallbacks() -> u64 {
    0
}

/// The card's drain-and-trims so far ([`math_cuda::device::trims`]): each
/// waits for every stream; 0 without a device.
#[cfg(feature = "cuda")]
pub fn device_trims() -> u64 {
    math_cuda::device::trims()
}

#[cfg(not(feature = "cuda"))]
pub fn device_trims() -> u64 {
    0
}

/// Group uploads whose aggregate staging the ledger refused (the uploader
/// then retries one table at a time); 0 without a device.
#[cfg(feature = "cuda")]
pub fn upload_staging_refusals() -> u64 {
    math_cuda::card_rows::stats().order_refused
}

#[cfg(not(feature = "cuda"))]
pub fn upload_staging_refusals() -> u64 {
    0
}

/// Whether a group's room is sized to the turns it covers — its commits', two
/// in flight, and one chain's opening, as the kernels that run them allocate —
/// rather than one base codeword. `true` unless a test forces it off
/// (`force_room_resize`), which promises the codeword as before.
///
/// One codeword was the right number once: two commits in flight at a fold of
/// four hold (half a codeword, less a node) each. At the production first fold
/// of six a commit holds a quarter, and an opening under the lean rounds and
/// the fused fold `23/64` at the default three rounds (about a fifth at six) —
/// where before them an opening held nearly four codewords against the one it
/// had promised.
pub(crate) fn room_resize() -> bool {
    match test_setting!(ROOM_RESIZE_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => true,
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ROOM_RESIZE_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides [`room_resize`] for the whole process. `None` restores the
/// default. Not for production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_room_resize(on: Option<bool>) {
    ROOM_RESIZE_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// The two turns a stacked group's room covers, in bytes beside the codewords.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomTurns {
    /// The commits', two in flight ([`math_cuda::whir::commit_transient_bytes`]).
    pub commit: u64,
    /// One chain's opening at a time, from the kernels that will run it
    /// ([`math_cuda::whir_open::opening_transient_bytes`]) — a grouped
    /// chain's whole run at once under `GroupFold::Indexed`
    /// ([`math_cuda::whir_open::grouped_opening_transient_bytes`]).
    pub open: u64,
}

/// [`RoomTurns`] for a group laid out as `layout`, opened from resident
/// columns or not. Every stacked polynomial of a group has the same variable
/// count, so the widest share list and the most `eq` values over them bound
/// every chain's opening.
#[cfg(feature = "cuda")]
pub fn room_turns_for(
    layout: &crate::stacking::StackedLayout,
    config: &crate::whir_chain::ChainConfig,
    staged: bool,
) -> RoomTurns {
    let n = layout.n_stack();
    let schedule = config.schedule(n);
    let first_fold = schedule.first().copied().unwrap_or(0);
    let next_fold = schedule.get(1).copied().unwrap_or(0);
    // Two commits in flight, or under one tree a run the widest joint run's
    // codewords at once (its leaves read all of them).
    let joint = match config.format.round0 {
        crate::whir_chain::Round0Trees::Each => 0,
        crate::whir_chain::Round0Trees::One => {
            crate::stacked_eval::round0_trees(layout.num_polys(), config)
                .iter()
                .map(|run| run.len())
                .filter(|&len| len >= 2)
                .max()
                .unwrap_or(0)
        }
    };
    let in_flight = layout.num_polys().min(2).max(joint) as u64;
    let commit =
        in_flight * math_cuda::whir::commit_transient_bytes(n, config.log_blowup, first_fold);
    // A share's `eq` halves are its point's high and low coordinates' tables,
    // the low half `num_vars / 2` wide — counted per share, with no credit for
    // the neighbours that share a point.
    let mut shares = vec![0usize; layout.num_polys()];
    let mut eq_values = vec![0usize; layout.num_polys()];
    for place in layout.placements() {
        shares[place.poly] += 1;
        let lo_bits = place.num_vars / 2;
        eq_values[place.poly] += (1usize << (place.num_vars - lo_bits)) + (1usize << lo_bits);
    }
    let slots = crate::whir_chain::opening_program::<DeviceExtension>()
        .ok()
        .and_then(|program| lower(&program))
        .map_or(0, |lowered| lowered.num_slots);
    let shape = math_cuda::whir_open::OpeningShape {
        num_vars: n,
        log_blowup: config.log_blowup,
        first_fold,
        next_fold,
        lean_rounds: lean_rounds(),
        fused: fused_fold(),
        encoded: encode_successor(),
        staged,
        shares: shares.iter().copied().max().unwrap_or(0),
        eq_values: eq_values.iter().copied().max().unwrap_or(0),
        slots,
    };
    // A grouped chain holds its whole run's openings at once in round 0: the
    // widest run's turn, when it is wider than one.
    let widest = crate::stacked_eval::index_chains(layout.num_polys(), config.format.group)
        .iter()
        .map(|run| run.len())
        .max()
        .unwrap_or(1);
    let open = math_cuda::whir_open::opening_transient_bytes(&shape).max(
        math_cuda::whir_open::grouped_opening_transient_bytes(
            &shape,
            widest,
            crate::whir_chain::index_vars(widest),
        ),
    );
    RoomTurns { commit, open }
}

/// No device: nothing is ever promised, so nothing is sized.
#[cfg(not(feature = "cuda"))]
pub fn room_turns_for(
    _layout: &crate::stacking::StackedLayout,
    _config: &crate::whir_chain::ChainConfig,
    _staged: bool,
) -> RoomTurns {
    RoomTurns { commit: 0, open: 0 }
}

/// What a device sumcheck that runs to the end hands back: the round proofs,
/// and the challenges the rounds were bound at.
///
/// A named type rather than the tuple written out, because the tuple appears in
/// a return position wrapped in a `Result` and reads as punctuation there. The
/// sibling [`ResidentRounds`] carries a third member — the tables left folded
/// at the crossover — for the path that stops early.
#[cfg(feature = "cuda")]
type ClosedRounds<E> = (
    Vec<crate::sumcheck::RoundProof<E>>,
    Vec<math::field::element::FieldElement<E>>,
);

/// A promise held on someone else's behalf. Dropping it gives the room back.
///
/// The field is never read, and that is the design: it is an RAII guard whose
/// `Drop` returns the reservation, so holding it IS the behaviour. Deleting it
/// to satisfy the lint would delete the promise.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct DeviceRoom(#[allow(dead_code)] math_cuda::device::DeviceReservation);

/// A promise no device made. Never constructed.
#[cfg(not(feature = "cuda"))]
#[derive(Debug)]
pub struct DeviceRoom(std::convert::Infallible);

impl DeviceRoom {
    /// Gives the promise back now, rather than when its holder drops.
    pub(crate) fn give_back(self) {}
}

/// How much room handing the input layer back has to save before it is worth
/// doing.
///
/// It cannot fail while it is being carried, and it can fail when it is asked
/// for again — with the transcript already moved and no host path left. A
/// table that saves a few megabytes buys a second chance to fail for nothing;
/// the widest precompiles save gigabytes, and for them it is the difference
/// between a device and the host.
#[cfg(feature = "cuda")]
const WORTH_HANDING_BACK: u64 = 1 << 30;

/// [`WORTH_HANDING_BACK`], unless a test has set its own.
#[cfg(feature = "cuda")]
fn worth_handing_back() -> u64 {
    match test_setting!(HAND_BACK_FOR_TESTS.load(Ordering::Relaxed), u64::MAX) {
        u64::MAX => WORTH_HANDING_BACK,
        bytes => bytes,
    }
}

/// A test's hand-back threshold; `u64::MAX` is none.
#[cfg(any(test, feature = "test-faults"))]
static HAND_BACK_FOR_TESTS: AtomicU64 = AtomicU64::new(u64::MAX);

/// Tests only: the room a tree's carry must save before it is handed back,
/// in place of [`WORTH_HANDING_BACK`]; `None` restores it. At `Some(0)` every
/// refused carry is handed back, which is the only way a table smaller than the
/// widest precompiles reaches the tree's whole-tree promise and its refusal.
/// Process-wide: a test that sets it runs alone.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn set_hand_back_threshold_for_tests(bytes: Option<u64>) {
    HAND_BACK_FOR_TESTS.store(bytes.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// Tests only: every tree built from here on hands its input layer back and
/// writes it again for its last sumcheck, as the widest precompiles do when the
/// card cannot carry it — so a test can reach the rewrite on any table.
/// Process-wide: a test that sets it runs alone.
#[cfg(any(test, feature = "test-faults"))]
static HAND_BACK_FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_hand_back_for_tests(on: bool) {
    HAND_BACK_FORCED.store(on, Ordering::Relaxed);
}

/// A test's switch: every bin hands back, whether or not it fits.
#[cfg(any(test, feature = "test-faults"))]
static BIN_HAND_BACK_FORCED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests only: every batched argue bin hands its trees' input layers back as
/// one the card cannot carry would ([`bin_cannot_carry`]), so a test can
/// reach that path on tables that fit. Process-wide: a test that sets it
/// holds its suite's switch lock.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_bin_hand_back_for_tests(on: bool) {
    BIN_HAND_BACK_FORCED.store(on, Ordering::Relaxed);
}

/// Whether `force_bin_hand_back_for_tests` is on.
pub fn bin_hand_back_forced() -> bool {
    test_setting!(BIN_HAND_BACK_FORCED.load(Ordering::Relaxed), false)
}

/// The bytes a tree over `cells` input cells promises when it carries its
/// input: both sides of the input and each retained level.
pub fn carry_bytes(cells: usize) -> u64 {
    #[cfg(feature = "cuda")]
    return math_cuda::gkr::carried_bytes(cells);
    #[cfg(not(feature = "cuda"))]
    return (4 * cells) as u64 * EXT_BYTES as u64;
}

/// Applies the compact tree layout to bins whose double ladder skips the odd
/// levels below the input. Set `LAMBDA_VM_GKR_TREE_SKIP_MIDDLE=0` to keep every
/// level. The word is read once, with surrounding spaces ignored.
pub fn with_gkr_tree_layout<R>(ladder: crate::gkr_lockstep::GkrLadder, f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "cuda")]
    {
        let skip = ladder.layers() == 2 && skip_middle_word();
        math_cuda::gkr::with_skip_middle(skip, f)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ladder;
        f()
    }
}

/// Whether a bin whose trees carry `carries` bytes each cannot carry them all
/// at once on a ledger that has promised `held` of `budget`: then its trees
/// hand their input layers back ([`prefer_hand_back`]), so each promises
/// `3·cells` where carrying it promises `4·cells` and the bin's every tree
/// fits. The same trees, so the same proof.
pub fn bin_cannot_carry(held: u64, budget: u64, carries: &[u64]) -> bool {
    let need = carries.iter().fold(0u64, |a, &b| a.saturating_add(b));
    held.saturating_add(need) > budget
}

std::thread_local! {
    /// Set while this thread builds a bin's trees under [`prefer_hand_back`].
    static HAND_BACK_PREFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while this thread builds a tree in the layout its bin's plan chose
    /// ([`batched_tree_attempt_as_planned`]), not in a retry after the card
    /// refused or held up the planned one.
    static HAND_BACK_PLANNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Drains a hand-back tree made because its bin's plan chose the hand-back
/// layout up front ([`batched_tree_attempt_as_planned`]): before the tree's
/// build and before its input layer is written again. A retry's drains are
/// not among them. Each such drain is also one of
/// `math_cuda::device::trims`, counted there first.
static PLANNED_HAND_BACK_DRAINS: AtomicU64 = AtomicU64::new(0);

/// See [`PLANNED_HAND_BACK_DRAINS`].
pub fn planned_hand_back_drains() -> u64 {
    PLANNED_HAND_BACK_DRAINS.load(Ordering::Relaxed)
}

/// Whether this thread builds a tree in its bin's planned layout.
#[cfg(feature = "cuda")]
fn hand_back_planned() -> bool {
    HAND_BACK_PLANNED.with(std::cell::Cell::get)
}

/// [`batched_tree_attempt`] in the layout the bin's plan chose: a drain its
/// hand-back makes counts as planned ([`planned_hand_back_drains`]). A retry
/// after a refusal or a wait calls [`batched_tree_attempt`] itself, and its
/// drains stay unplanned.
pub fn batched_tree_attempt_as_planned<R>(
    hand_back: bool,
    build: impl FnOnce() -> R,
) -> (R, Option<u64>) {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HAND_BACK_PLANNED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(HAND_BACK_PLANNED.with(|c| c.replace(hand_back)));
    batched_tree_attempt(hand_back, build)
}

/// Trees that handed their input layer back because their bin preferred it.
static HANDED_BACK_BY_PREFERENCE: AtomicU64 = AtomicU64::new(0);

/// Trees built on this thread inside `f` hand their input layer back and
/// write it again for its last sumcheck when they would otherwise carry it:
/// the whole-tree promise of today's handed-back tree
/// (`math_cuda::gkr::padded_peak_bytes`) in place of the carry. A tree the
/// card would write without its padding still is. The flag is this thread's
/// and is restored when `f` returns or unwinds.
pub fn prefer_hand_back<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HAND_BACK_PREFERRED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(HAND_BACK_PREFERRED.with(|c| c.replace(on)));
    f()
}

#[cfg(feature = "cuda")]
std::thread_local! {
    // None outside a batched build, zero until a promise is refused.
    static BATCHED_TREE_REFUSAL: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Builds with the bin's preferred layout and returns the refused promise
/// (if any). A refusal here can still be recovered before the transcript
/// moves, so the caller counts it only if the tree actually goes to the host.
pub fn batched_tree_attempt<R>(hand_back: bool, build: impl FnOnce() -> R) -> (R, Option<u64>) {
    #[cfg(feature = "cuda")]
    {
        struct Restore(Option<u64>);
        impl Drop for Restore {
            fn drop(&mut self) {
                BATCHED_TREE_REFUSAL.with(|slot| slot.set(self.0));
            }
        }
        let _restore = Restore(BATCHED_TREE_REFUSAL.with(|slot| slot.replace(Some(0))));
        let result = prefer_hand_back(hand_back, build);
        let refused = BATCHED_TREE_REFUSAL.with(|slot| slot.get().filter(|&bytes| bytes != 0));
        (result, refused)
    }
    #[cfg(not(feature = "cuda"))]
    (prefer_hand_back(hand_back, build), None)
}

/// Whether this thread's tree builds prefer to hand their layer back.
#[cfg(feature = "cuda")]
fn hand_back_preferred() -> bool {
    HAND_BACK_PREFERRED.with(std::cell::Cell::get)
}

/// Trees that handed their input layer back under [`prefer_hand_back`].
pub fn handed_back_by_preference() -> u64 {
    HANDED_BACK_BY_PREFERENCE.load(Ordering::Relaxed)
}

/// A test's fault: every input layer a card tree writes again for its last
/// sumcheck (handed back, or kept without its padding) fails to be written,
/// as a card with no room left for it would.
#[cfg(any(test, feature = "test-faults"))]
static INPUT_REWRITE_FAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests only: sets `INPUT_REWRITE_FAULT`. Process-wide: a test that sets
/// it holds its suite's switch lock.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn fault_input_rewrites_for_tests(on: bool) {
    INPUT_REWRITE_FAULT.store(on, Ordering::Relaxed);
}

/// Whether an input layer's rewrite is faulted (`fault_input_rewrites_for_tests`).
#[cfg(feature = "cuda")]
fn input_rewrite_faulted() -> bool {
    test_setting!(INPUT_REWRITE_FAULT.load(Ordering::Relaxed), false)
}

/// Input layers written again after the pool handed its unused blocks back
/// (`DeviceTree::rewrite_input`).
static REWRITE_TRIMS: AtomicU64 = AtomicU64::new(0);

/// Trees built under [`prefer_hand_back`] after the pool handed its unused
/// blocks back (`input_layer_tree_impl`).
static BUILD_TRIMS: AtomicU64 = AtomicU64::new(0);

/// See [`BUILD_TRIMS`].
pub fn build_trims() -> u64 {
    BUILD_TRIMS.load(Ordering::Relaxed)
}

/// See [`REWRITE_TRIMS`].
pub fn rewrite_trims() -> u64 {
    REWRITE_TRIMS.load(Ordering::Relaxed)
}

#[cfg(feature = "cuda")]
impl DeviceTree {
    /// Writes the input layer again for its last sumcheck, the levels above
    /// it already let go. A tree its bin preferred to hand back first lands
    /// every pending free and has the pool hand its unused blocks back: the
    /// pool keeps freed blocks, and the levels just let go are smaller pieces
    /// than the layer, so without it each rewrite grows what the pool holds by
    /// a layer while the live set does not grow at all.
    fn rewrite_input(&self) -> Option<math_cuda::gkr::InputLayer> {
        if self.trim_before_rewrite && math_cuda::device::drain_and_trim().is_ok() {
            REWRITE_TRIMS.fetch_add(1, Ordering::Relaxed);
            if self.rewrite_planned {
                PLANNED_HAND_BACK_DRAINS.fetch_add(1, Ordering::Relaxed);
            }
        }
        (self.rebuild.as_ref()?)()
    }
}

/// Input layers a batched argue wrote on the host because the card could not
/// write them again for their last sumcheck ([`note_input_written_on_host`]).
static INPUT_WRITTEN_ON_HOST: AtomicU64 = AtomicU64::new(0);

/// See [`INPUT_WRITTEN_ON_HOST`].
pub fn inputs_written_on_host() -> u64 {
    INPUT_WRITTEN_ON_HOST.load(Ordering::Relaxed)
}

/// Counts a card tree's input layer written on the host for its last
/// sumcheck, and says so as it happens: `why` the card's step failed.
pub fn note_input_written_on_host(why: &str, table: usize, cells: usize) {
    let count = INPUT_WRITTEN_ON_HOST.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "[gkr] input layer written on the host for its last sumcheck: the card's step failed ({why}) · table \
         {table} · {cells} cells · input layers written on the host {count}"
    );
}

/// Cells — factors times rows — below which the host wins.
///
/// The precompiles are short and very wide: a thousand factors over four
/// thousand rows is four million cells, and a gate that reads the row count
/// alone calls that small. It is not, and it is the shape where the host costs
/// the most, so what the gate has to read is the work.
#[cfg(feature = "cuda")]
const DEVICE_CELLS: usize = 1 << 12;

/// A cube too short to fill a few warps is a round trip for nothing, however
/// wide the table is.
#[cfg(feature = "cuda")]
const MIN_CUBE: usize = 1 << 6;

/// Whether a table of `width` factors over a cube of `len` is worth a device.
#[cfg(feature = "cuda")]
fn worth_the_device(width: usize, len: usize) -> bool {
    len >= MIN_CUBE && width.saturating_mul(len) >= DEVICE_CELLS
}

/// Assigns every step a slot, reusing the slot of a value whose last read has
/// passed.
///
/// This is what makes the kernel possible at all: the precompile tables compile
/// to tens of thousands of steps, and a slot per step would be a megabyte of
/// scratch per thread.
pub fn lower<E>(program: &crate::program::Program<E>) -> Option<Lowered>
where
    E: math::field::traits::IsField + 'static,
{
    use crate::program::Op;

    // The program and the loaded cubins must agree on the field and its layout.
    if std::any::TypeId::of::<E>() != std::any::TypeId::of::<DeviceExtension>() {
        return None;
    }
    let steps = program.steps();
    // Last step that reads each value; the root is read by the caller, so it is
    // never freed.
    let mut last_use: Vec<usize> = vec![0; steps.len()];
    for (i, step) in steps.iter().enumerate() {
        let mut mark = |operand: u32| last_use[operand as usize] = i;
        match *step {
            Op::Fixed(_) | Op::Var(_) => {}
            Op::Neg(a) => mark(a),
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) => {
                mark(a);
                mark(b);
            }
        }
    }
    last_use[program.root() as usize] = usize::MAX;

    let mut slot_of: Vec<u32> = vec![u32::MAX; steps.len()];
    let mut free: Vec<u32> = Vec::new();
    let mut num_slots = 0usize;
    let mut nodes: Vec<u64> = Vec::with_capacity(steps.len() * 2);
    let mut consts: Vec<u64> = Vec::new();

    for (i, step) in steps.iter().enumerate() {
        let (op, a, b, operands) = match *step {
            Op::Fixed(ref value) => {
                let at = consts.len() / EXT_DEGREE;
                consts.extend_from_slice(&extension_raw(value)?);
                (op::FIXED, at as u32, 0, [None, None])
            }
            Op::Var(slot) => (op::VAR, slot, 0, [None, None]),
            Op::Neg(a) => (op::NEG, slot_of[a as usize], 0, [Some(a), None]),
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) => {
                let tag = match *step {
                    Op::Add(..) => op::ADD,
                    Op::Sub(..) => op::SUB,
                    _ => op::MUL,
                };
                (
                    tag,
                    slot_of[a as usize],
                    slot_of[b as usize],
                    [Some(a), Some(b)],
                )
            }
        };
        // Freed before the result is allocated: the kernel loads both operands
        // before it stores, so the result may take a slot this step frees. A
        // value read twice — `x·x`, which is what a squaring compiles to —
        // frees its slot once, or two later values would be handed the same
        // one.
        if let Some(x) = operands[0].filter(|x| last_use[*x as usize] == i) {
            free.push(slot_of[x as usize]);
        }
        if let Some(y) =
            operands[1].filter(|y| last_use[*y as usize] == i && operands[0] != Some(*y))
        {
            free.push(slot_of[y as usize]);
        }
        let res = free.pop().unwrap_or_else(|| {
            let slot = num_slots as u32;
            num_slots += 1;
            slot
        });
        if num_slots > MAX_SLOTS {
            return None;
        }
        slot_of[i] = res;
        nodes.push(u64::from(op) | (u64::from(a) << 32));
        nodes.push(u64::from(b) | (u64::from(res) << 32));
    }

    Some(Lowered {
        nodes,
        consts,
        num_slots,
        root_slot: slot_of[program.root() as usize],
    })
}

/// A Goldilocks limb as the card left it, reduced to `[0, p)`.
///
/// ★ The card's arithmetic leaves values anywhere in `[0, 2^64)`, and a proof
/// serializes the representative it holds: `FieldElement`'s rkyv form is the
/// raw `u64` (`math::field::element`), unlike its hashed and absorbed bytes,
/// which are canonical. Two kernels computing the same value by different
/// operations — the lean rounds and the materialised session, an encoded and
/// a folded successor — can leave different representatives, and the proof's
/// bytes would show which one ran. Every limb read back from the card is
/// reduced here, so they cannot.
#[inline]
pub(crate) fn canonical_limb(limb: u64) -> u64 {
    use math::field::goldilocks::GOLDILOCKS_PRIME;
    if limb >= GOLDILOCKS_PRIME {
        limb - GOLDILOCKS_PRIME
    } else {
        limb
    }
}

macro_rules! extension_conversion {
    ($raw:ident, $from_raw:ident, $field:ty, $degree:literal) => {
        pub fn $raw<E: math::field::traits::IsField + 'static>(
            value: &math::field::element::FieldElement<E>,
        ) -> Option<[u64; $degree]> {
            let typed = (value as &dyn std::any::Any)
                .downcast_ref::<math::field::element::FieldElement<$field>>()?;
            Some(typed.value().map(|limb| limb.to_raw()))
        }

        pub fn $from_raw<E: math::field::traits::IsField + 'static>(
            limbs: &[u64],
        ) -> math::field::element::FieldElement<E> {
            use math::field::element::FieldElement;

            assert_eq!(
                std::any::TypeId::of::<E>(),
                std::any::TypeId::of::<$field>()
            );
            let typed = FieldElement::<$field>::new(std::array::from_fn(|i| {
                FieldElement::from_raw(canonical_limb(limbs[i]))
            }));
            (&typed as &dyn std::any::Any)
                .downcast_ref::<FieldElement<E>>()
                .expect("checked extension type")
                .clone()
        }
    };
}

extension_conversion!(
    ext3_raw,
    ext3_from_raw,
    math::field::extensions_goldilocks::Degree3GoldilocksExtensionField,
    3
);
extension_conversion!(
    ext4_raw,
    ext4_from_raw,
    math::field::extensions_goldilocks::Degree4GoldilocksExtensionField,
    4
);

#[cfg(not(feature = "ext4"))]
pub use {ext3_from_raw as extension_from_raw, ext3_raw as extension_raw};
#[cfg(feature = "ext4")]
pub use {ext4_from_raw as extension_from_raw, ext4_raw as extension_raw};

/// Runs a batched sumcheck's rounds on device.
///
/// `challenge` absorbs a round's evaluations and returns the challenge drawn
/// from them, which is the whole of the host's part: the transcript is
/// sequential by definition and stays where it is.
///
/// The factors are consumed — they are left folded on device and dropped — so
/// this is for a caller that wants the rounds and the point, not the tables.
/// The prover's `g(0) + g(1)` self-check does not run on this path: it costs
/// the extra interpolation node the protocol exists to skip.
///
/// `None` means the device declined **before the transcript moved**, and the
/// host path runs. `Some(Err)` means it failed after: the challenges are drawn,
/// the transcript cannot be rewound, and the proof fails rather than being
/// finished from a state the verifier will not reproduce.
#[cfg(feature = "cuda")]
pub(crate) fn prove_sumcheck<E>(
    polys: &[crate::mle::Mle<E>],
    program: &crate::program::Program<E>,
    degree: usize,
    host_cube: usize,
    challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
) -> Option<Result<SumcheckRounds<E>, crate::Error>>
where
    E: math::field::traits::IsField + 'static,
{
    if std::any::TypeId::of::<E>() != std::any::TypeId::of::<DeviceExtension>() {
        return None;
    }
    let first = polys.first()?;
    let num_vars = first.num_vars();
    if !worth_the_device(polys.len(), first.len()) || num_vars == 0 {
        return None;
    }
    if degree == 0 || degree > math_cuda::sumcheck::MAX_NODES {
        return None;
    }
    if polys.iter().any(|p| p.len() != first.len()) {
        return None;
    }
    // A slot past the factor list would be an out-of-bounds device read, which
    // no kernel can check for itself.
    if program
        .max_slot()
        .is_some_and(|slot| slot as usize >= polys.len())
    {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_SUMCHECK")) {
        return None;
    }
    let lowered = lower(program)?;

    // SAFETY: `E == DeviceExtension` is established above, and its `FieldElement` is a
    // transparent wrapper over three `u64` limbs — the layout the kernel reads.
    let raw: Vec<&[u64]> = polys
        .iter()
        .map(|p| unsafe {
            core::slice::from_raw_parts(p.evals().as_ptr() as *const u64, p.len() * EXT_DEGREE)
        })
        .collect();

    let mut session = math_cuda::sumcheck::SumcheckSession::new(
        &raw,
        &lowered.nodes,
        &lowered.consts,
        lowered.num_slots,
        lowered.root_slot,
    )
    .ok()?;

    // Diagnostic hook: recompute each round on the host from the factors the
    // device holds and stop at the first disagreement, naming the round. A
    // device round that differs otherwise surfaces as a proof that does not
    // verify, minutes and 55 tables later.
    static XCHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let xcheck = *XCHECK.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_GPU_XCHECK"));
    let reference = |session: &math_cuda::sumcheck::SumcheckSession| {
        // A session over factors that were already there has no layout to read
        // back, so there is nothing to rebuild the host round from.
        if !xcheck || !session.can_download() {
            return None;
        }
        let tables = session.download().expect("the device holds its factors");
        let factors: Vec<crate::mle::Mle<E>> = tables
            .iter()
            .map(|table| {
                crate::mle::Mle::new(
                    table
                        .chunks_exact(EXT_DEGREE)
                        .map(extension_from_raw::<E>)
                        .collect(),
                )
            })
            .collect::<Result<_, _>>()
            .expect("the device holds power-of-two tables");
        Some(
            crate::sumcheck::round_evaluations_for_program(&factors, program, degree)
                .expect("the host round"),
        )
    };

    // The rounds stop where the cube reaches the crossover: past it a round is
    // one thread walking the whole program, and a core here walks it far
    // faster. The caller carries on from the factors this leaves folded.
    let there = num_vars.saturating_sub(host_cube.max(1).trailing_zeros() as usize);
    let outcome = run_rounds(&mut session, degree, there, challenge, reference);
    let (rounds, challenges) = match outcome {
        Ok(rounds) => rounds,
        Err(error) => return Some(Err(error)),
    };
    // Each factor as the last fold left it, read where it lies — which is the
    // only thing a session over factors it does not own can say.
    let Ok(values) = session.values() else {
        return Some(Err(crate::Error::DeviceFailed { stage: "download" }));
    };
    let folded: Result<Vec<crate::mle::Mle<E>>, crate::Error> = values
        .iter()
        .map(|factor| {
            crate::mle::Mle::new(
                factor
                    .chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect(),
            )
        })
        .collect();
    let Ok(folded) = folded else {
        return Some(Err(crate::Error::DeviceFailed {
            stage: "folded tables",
        }));
    };
    SUMCHECK_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(Ok((rounds, challenges, folded)))
}

/// The round loop: the device sums over the cube, the host draws the challenge
/// from what it sent, the device binds it.
///
/// Past the first round the transcript has moved, so every failure here is an
/// error — there is no going back to the host path.
#[cfg(feature = "cuda")]
fn run_rounds<E>(
    session: &mut math_cuda::sumcheck::SumcheckSession,
    degree: usize,
    num_vars: usize,
    challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
    reference: impl FnMut(
        &math_cuda::sumcheck::SumcheckSession,
    ) -> Option<Vec<math::field::element::FieldElement<E>>>,
) -> Result<ClosedRounds<E>, crate::Error>
where
    E: math::field::traits::IsField + 'static,
{
    run_rounds_timed(session, degree, num_vars, challenge, reference, None)
}

/// Where a zerocheck's device rounds go on the base split's `ARGUE ZEROCHECK`
/// line: a big batch's split at [`whir_split::LATE_HALF`](crate::whir_split::LATE_HALF)
/// into early and late rounds, every other batch's together.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
enum ZerocheckRounds {
    Big,
    Other,
}

#[cfg(feature = "cuda")]
impl ZerocheckRounds {
    fn note(self, half: usize, start: Option<std::time::Instant>) {
        use crate::whir_split::{self, add_tick, bump};
        match self {
            Self::Big if half >= whir_split::LATE_HALF => {
                add_tick(&whir_split::ZC_BIG_EARLY, start);
                bump(&whir_split::ZC_BIG_EARLY_ROUNDS);
            }
            Self::Big => {
                add_tick(&whir_split::ZC_BIG_LATE, start);
                bump(&whir_split::ZC_BIG_LATE_ROUNDS);
            }
            Self::Other => add_tick(&whir_split::ZC_OTHER, start),
        }
    }
}

/// Today's program walking a zerocheck's factors beside the program on demand
/// (`LAMBDA_VM_ARGUE_XCHECK`): each round, the shadow's sums are taken before
/// the leader's round and compared with its answer before the challenge is
/// drawn. Inert without a shadow.
#[cfg(feature = "cuda")]
struct ShadowRounds {
    shadow: std::cell::RefCell<Option<math_cuda::sumcheck::SumcheckSession>>,
    /// The interpolation nodes, as the round loop sends them.
    t: Vec<u64>,
    /// The shadow's sums for the round under way; empty if its round failed.
    expected: std::cell::RefCell<Option<Vec<u64>>>,
    round: std::cell::Cell<usize>,
    /// The first round the two disagreed at.
    parted: std::cell::Cell<Option<usize>>,
}

#[cfg(feature = "cuda")]
impl ShadowRounds {
    fn new(shadow: Option<math_cuda::sumcheck::SumcheckSession>, degree: usize) -> Option<Self> {
        let mut t = Vec::with_capacity(degree * EXT_DEGREE);
        for node in 1..=degree as u64 {
            t.extend_from_slice(&extension_raw(&math::field::element::FieldElement::<
                DeviceExtension,
            >::from(node))?);
        }
        Some(Self {
            shadow: std::cell::RefCell::new(shadow),
            t,
            expected: std::cell::RefCell::new(None),
            round: std::cell::Cell::new(0),
            parted: std::cell::Cell::new(None),
        })
    }

    /// Before the leader's round: the shadow's, over the cube the leader has
    /// left. Never a reference for the round loop to assert on.
    fn walk<E>(
        &self,
        leader: &math_cuda::sumcheck::SumcheckSession,
    ) -> Option<Vec<math::field::element::FieldElement<E>>>
    where
        E: math::field::traits::IsField + 'static,
    {
        if let Some(shadow) = self.shadow.borrow_mut().as_mut() {
            shadow.follow(leader);
            *self.expected.borrow_mut() = Some(shadow.round(&self.t).unwrap_or_default());
        }
        None
    }

    /// After it: the leader's answer against the shadow's sums.
    fn compare<E>(&self, evaluations: &[math::field::element::FieldElement<E>])
    where
        E: math::field::traits::IsField + 'static,
    {
        let round = self.round.replace(self.round.get() + 1);
        let Some(sums) = self.expected.borrow_mut().take() else {
            return;
        };
        let same = sums.len() == evaluations.len() * EXT_DEGREE
            && sums
                .chunks_exact(EXT_DEGREE)
                .zip(evaluations)
                .all(|(sum, value)| extension_from_raw::<E>(sum) == *value);
        if !same && self.parted.get().is_none() {
            self.parted.set(Some(round));
        }
    }

    fn parted(&self) -> Option<usize> {
        self.parted.get()
    }
}

/// [`run_rounds`], each round — its kernels, its read-back, the challenge drawn
/// and its fold — timed onto the zerocheck's split when `zerocheck` says which.
#[cfg(feature = "cuda")]
fn run_rounds_timed<E>(
    session: &mut math_cuda::sumcheck::SumcheckSession,
    degree: usize,
    num_vars: usize,
    mut challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
    mut reference: impl FnMut(
        &math_cuda::sumcheck::SumcheckSession,
    ) -> Option<Vec<math::field::element::FieldElement<E>>>,
    zerocheck: Option<ZerocheckRounds>,
) -> Result<ClosedRounds<E>, crate::Error>
where
    E: math::field::traits::IsField + 'static,
{
    use math::field::element::FieldElement;

    // The interpolation nodes are `1..=degree`: `g(0)` is not sent, the claim
    // carried into the round fixes it.
    let mut t = Vec::with_capacity(degree * EXT_DEGREE);
    for node in 1..=degree {
        t.extend_from_slice(&extension_raw(&FieldElement::<E>::from(node as u64)).ok_or(
            crate::Error::DeviceFailed {
                stage: "interpolation node",
            },
        )?);
    }

    let failed = |stage| crate::Error::DeviceFailed { stage };
    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for round in 0..num_vars {
        let expected = reference(session);
        let half = session.len() / 2;
        let start = zerocheck.and_then(|_| crate::whir_split::tick());
        let sums = session.round(&t).map_err(|_| failed("round"))?;
        let evaluations: Vec<FieldElement<E>> = sums
            .chunks_exact(EXT_DEGREE)
            .map(extension_from_raw::<E>)
            .collect();
        if let Some(expected) = expected {
            assert_eq!(
                evaluations, expected,
                "the device round {round} differs from the host"
            );
        }
        let r = challenge(&evaluations);
        let raw = extension_raw(&r).ok_or_else(|| failed("challenge"))?;
        session.fold(&raw).map_err(|_| failed("fold"))?;
        if let Some(zerocheck) = zerocheck {
            zerocheck.note(half, start);
        }
        rounds.push(crate::sumcheck::RoundProof { evaluations });
        challenges.push(r);
        SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
    }
    Ok((rounds, challenges))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn prove_sumcheck<E>(
    _polys: &[crate::mle::Mle<E>],
    _program: &crate::program::Program<E>,
    _degree: usize,
    _host_cube: usize,
    _challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
) -> Option<Result<SumcheckRounds<E>, crate::Error>>
where
    E: math::field::traits::IsField + 'static,
{
    None
}

/// The same sumcheck, with the trace's factors already on the device and only
/// the weight tables here.
///
/// The rounds fold the resident factors where they lie, which spends them: a
/// table's argument runs one of these.
///
/// `None` is a decline, and it is always before the first round — so the
/// caller can still build those factors here and run the host path from the
/// same transcript. Once the rounds start, a failure is a failure.
#[cfg(feature = "cuda")]
pub(crate) fn prove_sumcheck_resident<E>(
    resident: &DeviceFactors,
    extra: &[WeightView<'_, E>],
    program: &crate::program::Program<E>,
    degree: usize,
    challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
) -> Option<Result<ResidentRounds<E>, crate::Error>>
where
    E: math::field::traits::IsField + 'static,
{
    if std::any::TypeId::of::<E>() != std::any::TypeId::of::<DeviceExtension>() {
        return None;
    }
    let len = resident.0.len();
    let num_vars = len.trailing_zeros() as usize;
    if !worth_the_device(resident.0.width() + extra.len(), len) || num_vars == 0 {
        return None;
    }
    if degree == 0 || degree > math_cuda::sumcheck::MAX_NODES {
        return None;
    }
    if extra.iter().any(|weight| weight.cells() != len) {
        return None;
    }
    // A slot past the factor list would be an out-of-bounds device read, which
    // no kernel can check for itself.
    let width = resident.0.width() + extra.len();
    if program
        .max_slot()
        .is_some_and(|slot| slot as usize >= width)
    {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_SUMCHECK")) {
        return None;
    }
    // A big batch's program on demand holds few enough values that its slot
    // file is sized for every node from the first round.
    let ZerocheckLowering {
        run: lowered,
        held,
        big,
    } = lower_for_zerocheck(program)?;
    let lean = held.is_some();
    let spread = if lean { degree } else { 1 };

    // A table goes up as it is; an `eq` weight goes up as its point, and the
    // card builds it (`gpu::argue_device_tables`).
    let mut points = Vec::with_capacity(extra.len());
    for weight in extra {
        points.push(match weight {
            WeightView::Eq(point) => raw_point(point)?,
            WeightView::Table(_) => Vec::new(),
        });
    }
    let raw: Vec<math_cuda::sumcheck::Extra<'_>> = extra
        .iter()
        .zip(&points)
        .map(|(weight, point)| match weight {
            // SAFETY: `E == DeviceExtension` is established above, and its `FieldElement`
            // is a transparent wrapper over three `u64` limbs — the layout the
            // kernel reads.
            WeightView::Table(table) => math_cuda::sumcheck::Extra::Table(unsafe {
                core::slice::from_raw_parts(
                    table.evals().as_ptr() as *const u64,
                    table.len() * EXT_DEGREE,
                )
            }),
            WeightView::Eq(_) => math_cuda::sumcheck::Extra::Eq(point),
        })
        .collect();
    let mut session = resident
        .0
        .session_spread(
            &raw,
            &lowered.nodes,
            &lowered.consts,
            lowered.num_slots,
            lowered.root_slot,
            spread,
        )
        .ok()?;
    // Under the cross-check, today's program walks the same factors beside it,
    // a round at a time: the block's identity gate for the schedule, as proof
    // bytes cannot be one. A shadow the card has no room for declines here,
    // before the first round, and is counted as unchecked.
    let shadow = match &held {
        Some(today) if argue_xcheck() => Some(
            session
                .shadow(
                    &today.nodes,
                    &today.consts,
                    today.num_slots,
                    today.root_slot,
                )
                .ok()?,
        ),
        _ => None,
    };
    let checked = shadow.is_some();
    let beside = ShadowRounds::new(shadow, degree)?;
    if big {
        crate::whir_split::bump(&crate::whir_split::ZC_BIG);
    }
    if lean {
        LEAN_PROGRAMS.fetch_add(1, Ordering::Relaxed);
        crate::whir_split::bump(&crate::whir_split::ZC_LEAN);
    }

    // The weights the card built, by their slot in the session.
    let built: Vec<(usize, &[math::field::element::FieldElement<E>])> = extra
        .iter()
        .enumerate()
        .filter_map(|(k, weight)| match weight {
            WeightView::Eq(point) => Some((resident.0.width() + k, *point)),
            WeightView::Table(_) => None,
        })
        .collect();
    if !built.is_empty() {
        note_tables_on_card(built.len());
        #[cfg(any(test, feature = "test-faults"))]
        if table_fault() == Some(TableFault::Eq)
            && let Some(&(slot, _)) = built.first()
        {
            session.set_cell(slot, 0, &FAULT_CELL).ok()?;
        }
    }
    // Nothing is absorbed until the first round, so a check that cannot read
    // the card still declines; one that reads a wrong table fails the proof.
    if argue_xcheck() {
        for &(slot, point) in &built {
            let card = session.factor(slot).ok()?;
            if let Some(cell) = first_difference(&card, &crate::eq::eq_evals(point)) {
                eprintln!(
                    "[argue] XCHECK: the card's eq weight in slot {slot} (2^{num_vars} cells) is not \
                     the host's at cell {cell}"
                );
                return Some(Err(crate::Error::DeviceFailed { stage: "eq weight" }));
            }
            note_tables_xchecked(1);
        }
    }

    // The rounds stop where the cube reaches the crossover: past it a round is
    // one thread walking the whole program, and a core here walks it far
    // faster. The caller finishes from the factors this hands back.
    let there = num_vars.saturating_sub(crate::HOST_CUBE_COMPILED.trailing_zeros() as usize);
    let mut challenge = challenge;
    let outcome = run_rounds_timed(
        &mut session,
        degree,
        there,
        |evaluations| {
            beside.compare(evaluations);
            challenge(evaluations)
        },
        |leader| beside.walk(leader),
        Some(if big {
            ZerocheckRounds::Big
        } else {
            ZerocheckRounds::Other
        }),
    );
    let (rounds, challenges) = match outcome {
        Ok(rounds) => rounds,
        Err(error) => return Some(Err(error)),
    };
    if let Some(round) = beside.parted() {
        eprintln!(
            "[argue] XCHECK: a {num_vars}-variable zerocheck's rounds on demand ({} values a \
             thread) parted from today's program ({} values) at round {round}",
            lowered.num_slots,
            held.as_ref().map_or(0, |today| today.num_slots),
        );
        return Some(Err(crate::Error::DeviceFailed {
            stage: "program on demand",
        }));
    }
    if checked {
        LEAN_PROGRAM_XCHECKS.fetch_add(1, Ordering::Relaxed);
        crate::whir_split::bump(&crate::whir_split::ZC_LEAN_XCHECKED);
    }
    // The rounds folded every factor where it lies, so reading them back is
    // what spares the caller a pass over the trace to compute what the device
    // already has — the values at the point, when the cube ran out here.
    let Ok(values) = session.values() else {
        return Some(Err(crate::Error::DeviceFailed {
            stage: "factor values",
        }));
    };
    let factors: Result<Vec<crate::mle::Mle<E>>, crate::Error> = values
        .iter()
        .map(|factor| {
            crate::mle::Mle::new(
                factor
                    .chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect(),
            )
        })
        .collect();
    let Ok(factors) = factors else {
        return Some(Err(crate::Error::DeviceFailed {
            stage: "factor values",
        }));
    };
    SUMCHECK_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(Ok((rounds, challenges, factors)))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn prove_sumcheck_resident<E>(
    _resident: &DeviceFactors,
    _extra: &[WeightView<'_, E>],
    _program: &crate::program::Program<E>,
    _degree: usize,
    _challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
) -> Option<Result<ResidentRounds<E>, crate::Error>>
where
    E: math::field::traits::IsField + 'static,
{
    None
}

/// The claim reduce's sumcheck with its tables built on the card
/// (`gpu::argue_device_tables`): `eq(alpha)` once, each offset's shift
/// table a rotated copy of it, each offset's batched column out of the
/// epoch's resident columns (`math_cuda::sumcheck::reduce_session`).
///
/// The gates are [`prove_sumcheck`]'s over the same `2 · offsets` tables, so the
/// card takes exactly the reductions it took with the tables uploaded, when
/// the table's columns are a resident run. The rounds are [`prove_sumcheck`]'s
/// too, down to the same crossover, and the tables come back folded to it for
/// the caller to finish.
///
/// `None` is a decline before the transcript moved: the caller builds the
/// tables on the host, as before.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_reduce_resident<F, E, C>(
    columns: &C,
    sources: &[crate::claim_reduce::FactorSource],
    weights: &[math::field::element::FieldElement<E>],
    offsets: &[usize],
    alpha: &[math::field::element::FieldElement<E>],
    resident: Option<(&ResidentColumns, usize)>,
    program: &crate::program::Program<E>,
    challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
) -> Option<Result<SumcheckRounds<E>, crate::Error>>
where
    F: math::field::traits::IsField + math::field::traits::IsSubFieldOf<E> + 'static,
    E: math::field::traits::IsField + 'static,
    C: crate::narrow::HostColumns<F> + ?Sized,
{
    let resident = resident.filter(|(store, _)| store.here().is_some());
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<E>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    let (store, first) = resident?;
    if !store.0.is_run(first, columns.width()) {
        return None;
    }
    let num_vars = alpha.len();
    if num_vars == 0 || num_vars >= usize::BITS as usize {
        return None;
    }
    let len = 1usize << num_vars;
    if columns.rows() != Some(len) {
        return None;
    }
    // The reduce's rule is a sum of kernel-times-column pairs: degree two.
    let degree = 2;
    let width = 2 * offsets.len();
    if offsets.is_empty() || !worth_the_device(width, len) {
        return None;
    }
    if program
        .max_slot()
        .is_some_and(|slot| slot as usize >= width)
    {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_SUMCHECK")) {
        return None;
    }
    let lowered = lower(program)?;
    let raw_alpha = raw_point(alpha)?;
    // Per offset, every source reading at it: its column in the table's run
    // and its batching weight — `claim_reduce::batched_column`'s terms.
    let mut groups = Vec::with_capacity(offsets.len());
    for &offset in offsets {
        let mut members = Vec::new();
        let mut member_weights = Vec::new();
        for (source, weight) in sources.iter().zip(weights) {
            if source.offset == offset {
                members.push(source.column as u64);
                member_weights.extend_from_slice(&extension_raw(weight)?);
            }
        }
        groups.push((offset, members, member_weights));
    }
    let mut session = math_cuda::sumcheck::reduce_session(
        &store.0,
        first,
        columns.width(),
        &raw_alpha,
        &groups,
        &lowered.nodes,
        &lowered.consts,
        lowered.num_slots,
        lowered.root_slot,
    )
    .ok()?;
    note_tables_on_card(width);
    #[cfg(any(test, feature = "test-faults"))]
    match table_fault() {
        Some(TableFault::Eq) => session.set_cell(0, 0, &FAULT_CELL).ok()?,
        Some(TableFault::Batched) => session.set_cell(1, 0, &FAULT_CELL).ok()?,
        None => {}
    }
    // Nothing is absorbed until the first round, so a check that cannot read
    // the card still declines; one that reads a wrong table fails the proof.
    if argue_xcheck() {
        for (i, &offset) in offsets.iter().enumerate() {
            let shift = crate::eq::shift_evals(alpha, offset);
            let batched = match crate::claim_reduce::batched_column(
                columns.host(),
                sources,
                weights,
                offset,
                num_vars,
            ) {
                Ok(batched) => batched,
                Err(error) => return Some(Err(error)),
            };
            for (slot, host, what) in [
                (2 * i, &shift[..], "shift table"),
                (2 * i + 1, batched.evals(), "batched column"),
            ] {
                let card = session.factor(slot).ok()?;
                if let Some(cell) = first_difference(&card, host) {
                    eprintln!(
                        "[argue] XCHECK: the card's {what} for offset {offset} (2^{num_vars} cells) \
                         is not the host's at cell {cell}"
                    );
                    return Some(Err(crate::Error::DeviceFailed {
                        stage: "reduce tables",
                    }));
                }
                note_tables_xchecked(1);
            }
        }
    }

    // The same crossover `prove_sumcheck` stops at for the reduce's
    // polynomial, whose rule the host walks through the program interpreter.
    let there = num_vars.saturating_sub(crate::HOST_CUBE_COMPILED.trailing_zeros() as usize);
    let outcome = run_rounds(&mut session, degree, there, challenge, |_| None);
    let (rounds, challenges) = match outcome {
        Ok(rounds) => rounds,
        Err(error) => return Some(Err(error)),
    };
    let Ok(values) = session.values() else {
        return Some(Err(crate::Error::DeviceFailed { stage: "download" }));
    };
    let folded: Result<Vec<crate::mle::Mle<E>>, crate::Error> = values
        .iter()
        .map(|table| {
            crate::mle::Mle::new(
                table
                    .chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect(),
            )
        })
        .collect();
    let Ok(folded) = folded else {
        return Some(Err(crate::Error::DeviceFailed {
            stage: "folded tables",
        }));
    };
    SUMCHECK_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(Ok((rounds, challenges, folded)))
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_reduce_resident<F, E, C>(
    _columns: &C,
    _sources: &[crate::claim_reduce::FactorSource],
    _weights: &[math::field::element::FieldElement<E>],
    _offsets: &[usize],
    _alpha: &[math::field::element::FieldElement<E>],
    _resident: Option<(&ResidentColumns, usize)>,
    _program: &crate::program::Program<E>,
    _challenge: impl FnMut(
        &[math::field::element::FieldElement<E>],
    ) -> math::field::element::FieldElement<E>,
) -> Option<Result<SumcheckRounds<E>, crate::Error>>
where
    F: math::field::traits::IsField + math::field::traits::IsSubFieldOf<E> + 'static,
    E: math::field::traits::IsField + 'static,
    C: crate::narrow::HostColumns<F> + ?Sized,
{
    None
}

/// Codeword size below which the host fold wins: one launch per level plus the
/// round trip, against a pass a few cores finish in microseconds.
#[cfg(feature = "cuda")]
const FOLD_THRESHOLD: usize = 1 << 16;

/// Folds a codeword `alphas.len()` times on device.
///
/// `generator` is the fold domain's, and the domain squares with every level —
/// the kernel takes each level's inverse generator, which is this one's inverse
/// squared level by level.
#[cfg(feature = "cuda")]
pub(crate) fn fold_codeword_k<F, C, N>(
    codeword: &[math::field::element::FieldElement<C>],
    generator: &math::field::element::FieldElement<F>,
    alphas: &[math::field::element::FieldElement<N>],
) -> Option<Vec<math::field::element::FieldElement<N>>>
where
    F: math::field::traits::IsField + 'static,
    C: math::field::traits::IsField + 'static,
    N: math::field::traits::IsField + 'static,
{
    use math::field::element::FieldElement;
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<N>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    let base = TypeId::of::<C>() == TypeId::of::<Gl>();
    if !base && TypeId::of::<C>() != TypeId::of::<DeviceExtension>() {
        return None;
    }
    if alphas.is_empty() || codeword.len() < FOLD_THRESHOLD {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if test_setting!(HOST_WHIR_COMMIT_FORCED.load(Ordering::Relaxed), false)
        || *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_WHIR_FOLD"))
    {
        return None;
    }

    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    let generator = unsafe { *(generator as *const _ as *const u64) };
    let generator = FieldElement::<Gl>::from_raw(generator);
    let two = FieldElement::<Gl>::from(2u64);
    let two_inv = *two.inv().ok()?.value();
    let mut g_inv = generator.inv().ok()?;
    let mut g_invs = Vec::with_capacity(alphas.len());
    for _ in 0..alphas.len() {
        g_invs.push(*g_inv.value());
        g_inv = g_inv.square();
    }

    let mut raw_alphas = Vec::with_capacity(alphas.len() * EXT_DEGREE);
    for alpha in alphas {
        raw_alphas.extend_from_slice(&extension_raw(alpha)?);
    }

    // SAFETY: `C` is one of the two fields checked above, and both wrap their
    // limbs transparently — one `u64` per base element, three per ext3.
    let limbs = if base { 1 } else { EXT_DEGREE };
    let raw = unsafe {
        core::slice::from_raw_parts(codeword.as_ptr() as *const u64, codeword.len() * limbs)
    };
    let mut folded = if base {
        math_cuda::whir::fold_codeword_base(raw, two_inv, &g_invs, &raw_alphas).ok()?
    } else {
        math_cuda::whir::fold_codeword_ext3(raw, two_inv, &g_invs, &raw_alphas).ok()?
    };

    // Canonical, as every value read back from the card ([`canonical_limb`]).
    for limb in folded.iter_mut() {
        *limb = canonical_limb(*limb);
    }
    // SAFETY: `N == DeviceExtension`, three limbs per element and no drop glue, so the
    // allocation changes type in place instead of being copied.
    let mut folded = core::mem::ManuallyDrop::new(folded);
    Some(unsafe {
        Vec::from_raw_parts(
            folded.as_mut_ptr() as *mut FieldElement<N>,
            folded.len() / EXT_DEGREE,
            folded.capacity() / EXT_DEGREE,
        )
    })
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn fold_codeword_k<F, C, N>(
    _codeword: &[math::field::element::FieldElement<C>],
    _generator: &math::field::element::FieldElement<F>,
    _alphas: &[math::field::element::FieldElement<N>],
) -> Option<Vec<math::field::element::FieldElement<N>>>
where
    F: math::field::traits::IsField + 'static,
    C: math::field::traits::IsField + 'static,
    N: math::field::traits::IsField + 'static,
{
    None
}

/// Merkle-commits an ext3 codeword's fold blocks on device, returning the tree
/// in the host node layout. A device error is logged and counted in
/// [`tree_commit_errors`] before the `None` that sends the caller to the host.
#[cfg(feature = "cuda")]
pub(crate) fn commit_tree_ext3<F>(
    codeword: &[math::field::element::FieldElement<F>],
    log_folding: usize,
) -> Option<Vec<crate::whir_commit::Commitment>>
where
    F: math::field::traits::IsField + 'static,
{
    if std::any::TypeId::of::<F>() != std::any::TypeId::of::<DeviceExtension>() {
        return None;
    }
    if codeword.len() < COMMIT_THRESHOLD || codeword.len() >> log_folding < 2 {
        return None;
    }
    if whir_commit_declined() {
        return None;
    }
    // No device is a decline, not an error (see `commit_parts`).
    math_cuda::device::backend().ok()?;
    // SAFETY: `F == DeviceExtension`, three transparent `u64` limbs per element.
    let raw = unsafe {
        core::slice::from_raw_parts(codeword.as_ptr() as *const u64, codeword.len() * EXT_DEGREE)
    };
    let nodes = match math_cuda::whir::commit_codeword_ext3(
        raw,
        log_folding,
        math_cuda::DeviceHash::Blake3,
    ) {
        Ok(nodes) => nodes,
        Err(err) => {
            note_tree_commit_error(codeword.len().trailing_zeros(), log_folding, &err);
            return None;
        }
    };
    let nodes = nodes_in_place(nodes)?;
    COMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(nodes)
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn commit_tree_ext3<F>(
    _codeword: &[math::field::element::FieldElement<F>],
    _log_folding: usize,
) -> Option<Vec<crate::whir_commit::Commitment>>
where
    F: math::field::traits::IsField + 'static,
{
    None
}

/// Table size below which the host evaluation wins: one launch per variable
/// against a couple of passes a few cores finish in microseconds.
#[cfg(feature = "cuda")]
const EVALUATE_THRESHOLD: usize = 1 << 16;

/// Whether the claim reduce evaluates a resident table's columns on the card
/// once the TABLE holds [`EVALUATE_THRESHOLD`] cells, rather than only once
/// each column is that tall. On; a test's override
/// (`force_argue_device_columns`) takes the old path exactly.
///
/// # Why the height is the wrong measure for a resident table
///
/// The threshold was set for columns that had to be uploaded first, where a
/// short column's upload costs more than the host loop it replaces. Columns
/// the epoch already put on the card cost no upload, and the launches are one
/// per variable for the whole table, so what the host would spend is the
/// table's CELLS: the widest precompile — 1,480 columns of 2^15 rows — is a
/// 48-million-cell walk the host did one column after another, 263–303 ms of a
/// single thread per table, while the card reads it in well under a
/// millisecond.
///
/// The values are the same either way — each is the column's multilinear
/// extension at the point, in exact arithmetic — so the proof is too.
pub fn argue_device_columns() -> bool {
    match test_setting!(ARGUE_DEVICE_COLUMNS_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => true,
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ARGUE_DEVICE_COLUMNS_FORCED: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Overrides [`argue_device_columns`] for the whole process — for a test that
/// proves both ways in one binary. `None` restores the default. Not for
/// production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_argue_device_columns(on: Option<bool>) {
    ARGUE_DEVICE_COLUMNS_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Whether every column value the card computes for the claim reduce is
/// recomputed on the host and compared — `LAMBDA_VM_ARGUE_XCHECK=1`. A
/// diagnostic for an UNTIMED gate run: it puts the host walk back.
///
/// ⛔ It is the block's identity gate, because proof bytes are not one. Two
/// proves of the same block never share their bytes: six table builders lay
/// their rows out in `HashMap` order (`prover/src/tables/eq.rs` and five
/// others), so every root and every challenge after it differs between two
/// processes whatever this file does. What can be compared is each value the
/// card produced against the host's, in the same process, at the moment it is
/// produced — which is this.
pub fn argue_xcheck() -> bool {
    match test_setting!(ARGUE_XCHECK_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_ARGUE_XCHECK"))
        }
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ARGUE_XCHECK_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides `LAMBDA_VM_ARGUE_XCHECK` for the whole process. `None` restores
/// the environment's setting. Not for production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_argue_xcheck(on: Option<bool>) {
    ARGUE_XCHECK_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Whether the argument's challenge tables are built on the card: the
/// zerocheck's weights `eq(r)` and `eq(row)` from their points, and the claim
/// reduce's shift tables and batched columns from `alpha` and the resident
/// columns. On; a test's override (`force_argue_device_tables`) takes the old
/// path exactly.
///
/// # Why
///
/// Off, both are host tables. They are built on the pool, and the ARGUE thread
/// waits in the join — 3.56 s of it on the head's trace, where the producer's
/// prep holds the pool at the same time — and then they cross as pageable
/// uploads, 20 GB a block. On the card
/// they are the same values, made from a few kilobytes: the points, the columns
/// each offset reads, and their weights.
pub fn argue_device_tables() -> bool {
    match test_setting!(ARGUE_DEVICE_TABLES_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => true,
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ARGUE_DEVICE_TABLES_FORCED: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Overrides [`argue_device_tables`] for the whole process — for a test that
/// proves both ways in one binary. `None` restores the default. Not for
/// production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_argue_device_tables(on: Option<bool>) {
    ARGUE_DEVICE_TABLES_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Whether a table's GKR input layer is written straight from its resident
/// base columns: one launch for every interaction, base × ext3,
/// where the old path runs two programs an interaction over the lifted factors.
/// The same cells, so the same tree and proof. On; a test's override
/// (`force_argue_gkr_input`) takes the old path exactly.
///
/// On by default.
pub fn argue_gkr_input() -> bool {
    match test_setting!(ARGUE_GKR_INPUT_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => true,
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ARGUE_GKR_INPUT_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a table's factors stay base columns on the card, with no lift
/// (its second half). The input layer is written from the columns
/// ([`argue_gkr_input`], which this needs) and the fused zerocheck's first pass
/// reads them where they lie, so the `W·rows·24 B` lift is made only when the
/// old rounds need it. The same rounds and proof. On; a test's override
/// (`force_argue_no_lift`) lifts every table's factors as before.
///
/// On by default (when the input layer is written from the columns).
pub fn argue_no_lift() -> bool {
    match test_setting!(ARGUE_NO_LIFT_FORCED.load(Ordering::Relaxed), 0) {
        1 => argue_gkr_input(),
        2 => false,
        _ => argue_gkr_input(),
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ARGUE_NO_LIFT_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides [`argue_no_lift`] for the whole process; `None` restores the
/// default.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_argue_no_lift(on: Option<bool>) {
    ARGUE_NO_LIFT_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Overrides [`argue_gkr_input`] for the whole process — for a test that proves
/// both ways in one binary. `None` restores the default.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_argue_gkr_input(on: Option<bool>) {
    ARGUE_GKR_INPUT_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Whether a big batch's device rounds walk its program on demand
/// ([`Program::on_demand`](crate::program::Program::on_demand)), with the slot
/// file sized for every interpolation node from the first round. The same
/// round values either way. On; a test's override
/// (`force_argue_lean_program`) takes the old path exactly.
///
/// A batch is big when the values its lowered program holds a thread, more
/// than [`LEAN_ABOVE_SLOTS`], leave a round fewer than 64 k threads: the head's
/// widest ran its first rounds on 8,096 threads, at 94 ms a launch. What fills
/// that slot file is the order the batch was written in — every read held from
/// its first use to its last, every root and every interaction's side held
/// until the sum at the end. On demand the widest holds 207 values instead of
/// 2,763, and the four big batches 14 to 207.
pub fn argue_lean_program() -> bool {
    match test_setting!(ARGUE_LEAN_PROGRAM_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => true,
    }
}

#[cfg(any(test, feature = "test-faults"))]
static ARGUE_LEAN_PROGRAM_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides [`argue_lean_program`] for the whole process — for a test that
/// proves both ways in one binary. `None` restores the default. Not for
/// production callers.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_argue_lean_program(on: Option<bool>) {
    ARGUE_LEAN_PROGRAM_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// A batch whose lowered program holds more values a thread than this is
/// big: at 342 or more, the round kernel's slot budget leaves fewer than 64 k
/// threads (`math_cuda::sumcheck::thread_ceiling`; pinned by a test). The VM's
/// four big batches hold 859 to 2,763; the next widest, 117.
pub const LEAN_ABOVE_SLOTS: usize = 341;

/// A test's own gate in place of [`LEAN_ABOVE_SLOTS`] (`u64::MAX` = none),
/// so a fixture whose batches are small can still take the lean path.
#[cfg(any(test, feature = "test-faults"))]
static LEAN_GATE_FORCED: AtomicU64 = AtomicU64::new(u64::MAX);

#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_lean_program_gate(above_slots: Option<usize>) {
    LEAN_GATE_FORCED.store(
        above_slots.map_or(u64::MAX, |slots| slots as u64),
        Ordering::Relaxed,
    );
}

/// Whether a program holding `num_slots` values a thread is a big batch.
pub fn is_big_batch(num_slots: usize) -> bool {
    match test_setting!(LEAN_GATE_FORCED.load(Ordering::Relaxed), u64::MAX) {
        u64::MAX => num_slots > LEAN_ABOVE_SLOTS,
        forced => num_slots as u64 > forced,
    }
}

/// ⛔ A FAULT: while armed, every constant of a program run on demand is off by
/// one in its first limb — what a schedule that read wrong values would do — so
/// the checks after it can be shown to see it. Never armed outside a test.
#[cfg(any(test, feature = "test-faults"))]
static LEAN_PROGRAM_FAULT: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_lean_program_fault(on: bool) {
    LEAN_PROGRAM_FAULT.store(on, Ordering::Relaxed);
}

/// What a zerocheck's device rounds walk.
#[cfg(feature = "cuda")]
struct ZerocheckLowering {
    /// The program the rounds run, lowered.
    run: Lowered,
    /// Today's lowering, when `run` is the same program on demand in its place.
    held: Option<Lowered>,
    /// Whether the batch is big ([`is_big_batch`]).
    big: bool,
}

/// `program` lowered — or, under `gpu::argue_lean_program` for a big batch,
/// the same program on demand, when that holds fewer values.
#[cfg(feature = "cuda")]
fn lower_for_zerocheck<E>(program: &crate::program::Program<E>) -> Option<ZerocheckLowering>
where
    E: math::field::traits::IsField + 'static,
{
    let today = lower(program)?;
    let big = is_big_batch(today.num_slots);
    let as_today = |today| ZerocheckLowering {
        run: today,
        held: None,
        big,
    };
    if !big || !argue_lean_program() {
        return Some(as_today(today));
    }
    let Some(demand) = lower(&program.on_demand()) else {
        return Some(as_today(today));
    };
    if demand.num_slots >= today.num_slots {
        return Some(as_today(today));
    }
    #[cfg(any(test, feature = "test-faults"))]
    let demand = {
        let mut demand = demand;
        if LEAN_PROGRAM_FAULT.load(Ordering::Relaxed) {
            for constant in demand.consts.chunks_exact_mut(EXT_DEGREE) {
                constant[0] = constant[0].wrapping_add(1);
            }
        }
        demand
    };
    Some(ZerocheckLowering {
        run: demand,
        held: Some(today),
        big,
    })
}

/// Which table the card built a fault corrupts (`force_table_fault`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(test, feature = "test-faults"))]
pub enum TableFault {
    /// The first table built from `eq`: the zerocheck's `eq(r)`, or the claim
    /// reduce's first shift table.
    Eq,
    /// The claim reduce's first batched column.
    Batched,
}

/// ⛔ A FAULT: while armed, the first cell of the chosen table the card builds
/// is overwritten before the rounds read it — what a kernel that wrote one
/// wrong cell would leave. So the checks on the tables can be shown to fail.
/// Never armed outside a test.
#[cfg(any(test, feature = "test-faults"))]
static TABLE_FAULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// What [`TABLE_FAULT`] writes: a value no table here holds in its first cell
/// but by a coincidence of one in 2^64.
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
const FAULT_CELL: [u64; EXT_DEGREE] = {
    let mut limbs = [0; EXT_DEGREE];
    limbs[0] = 12345;
    limbs
};

#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_table_fault(fault: Option<TableFault>) {
    TABLE_FAULT.store(
        match fault {
            None => 0,
            Some(TableFault::Eq) => 1,
            Some(TableFault::Batched) => 2,
        },
        Ordering::Relaxed,
    );
}

#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
fn table_fault() -> Option<TableFault> {
    match TABLE_FAULT.load(Ordering::Relaxed) {
        1 => Some(TableFault::Eq),
        2 => Some(TableFault::Batched),
        _ => None,
    }
}

/// Called where the card built `tables` of the argument's challenge tables.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn note_tables_on_card(tables: usize) {
    ARGUE_TABLES_ON_CARD.fetch_add(tables as u64, Ordering::Relaxed);
    crate::whir_split::bump_by(&crate::whir_split::TABLES_ON_CARD, tables as u64);
}

/// Called where `LAMBDA_VM_ARGUE_XCHECK` found `tables` the card built equal to
/// the host's, cell for cell.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn note_tables_xchecked(tables: usize) {
    ARGUE_TABLE_XCHECKS.fetch_add(tables as u64, Ordering::Relaxed);
    crate::whir_split::bump_by(&crate::whir_split::TABLES_XCHECKED, tables as u64);
}

/// A batch weight as the device is handed it: a table the host built, or the
/// point of an `eq` table the card builds (`gpu::argue_device_tables`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum WeightView<'a, E: math::field::traits::IsField> {
    Table(&'a crate::mle::Mle<E>),
    Eq(&'a [math::field::element::FieldElement<E>]),
}

impl<E: math::field::traits::IsField + 'static> WeightView<'_, E> {
    /// Cells the weight spans.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn cells(&self) -> usize {
        match self {
            Self::Table(table) => table.len(),
            Self::Eq(point) => 1usize << point.len(),
        }
    }
}

/// The first cell at which a table the card built is not the host's.
#[cfg(feature = "cuda")]
fn first_difference<E>(
    card: &[u64],
    host: &[math::field::element::FieldElement<E>],
) -> Option<usize>
where
    E: math::field::traits::IsField + 'static,
{
    if card.len() != host.len() * EXT_DEGREE {
        return Some(card.len().min(host.len() * EXT_DEGREE) / EXT_DEGREE);
    }
    card.chunks_exact(EXT_DEGREE)
        .zip(host)
        .position(|(cell, value)| extension_from_raw::<E>(cell) != *value)
}

/// ⛔ A FAULT: while armed, the batched device evaluation hands back its first
/// column's value plus one — what a kernel that read one wrong cell would do.
///
/// It exists so the checks that compare the card against the host can be shown
/// to fail: an identity test that passes whatever the card returns certifies
/// nothing. Never armed outside a test. Not for production callers.
#[cfg(any(test, feature = "test-faults"))]
static COLUMN_VALUE_FAULT: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_column_value_fault(on: bool) {
    COLUMN_VALUE_FAULT.store(on, Ordering::Relaxed);
}

/// Whether [`evaluate_mle`] sends a table of `len` evaluations to the device —
/// so a caller evaluating many one at a time can tell a host loop, which it may
/// spread over the pool, from device calls, which it must not.
#[cfg(feature = "cuda")]
pub(crate) fn evaluates_on_device(len: usize) -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    len >= EVALUATE_THRESHOLD
        && !*DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_MLE_EVAL"))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn evaluates_on_device(_len: usize) -> bool {
    false
}

/// Called where the claim reduce walks `columns` on the host, one at a time.
pub(crate) fn note_host_evaluations(columns: usize) {
    HOST_EVALUATE_CALLS.fetch_add(columns as u64, Ordering::Relaxed);
    crate::whir_split::bump_by(&crate::whir_split::COLUMNS_ON_HOST, columns as u64);
}

/// Called where `LAMBDA_VM_ARGUE_XCHECK` found `columns` device values equal to
/// the host's.
pub(crate) fn note_xchecked(columns: usize) {
    ARGUE_XCHECKS.fetch_add(columns as u64, Ordering::Relaxed);
    crate::whir_split::bump_by(&crate::whir_split::COLUMNS_XCHECKED, columns as u64);
}

/// Every base-field column's value at one point, folded together.
///
/// The columns of a table are evaluated at the same point and one at a time
/// that is an upload and a launch per level each. Together it is one upload
/// and one launch per level for all of them.
#[cfg(feature = "cuda")]
pub(crate) fn evaluate_many_base<F, E, C>(
    columns: &C,
    point: &[math::field::element::FieldElement<E>],
    resident: Option<(&ResidentColumns, usize)>,
) -> Option<Vec<math::field::element::FieldElement<E>>>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
    C: crate::narrow::HostColumns<F> + ?Sized,
{
    let resident = resident.filter(|(store, _)| store.here().is_some());
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<E>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    let (Some(rows), width) = (columns.rows(), columns.width()) else {
        return None;
    };
    if width == 0 || point.is_empty() || rows != 1 << point.len() {
        return None;
    }
    // Columns already on the card cost no upload, so under the knob a resident
    // table is worth the launches once it has the cells; any other table still
    // has to pay its upload, and is worth it only once each column is tall.
    let resident_run = argue_device_columns()
        && resident.is_some_and(|(store, first)| store.0.is_run(first, width));
    let size = if resident_run {
        rows.saturating_mul(width)
    } else {
        rows
    };
    if size < EVALUATE_THRESHOLD {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_MLE_EVAL")) {
        return None;
    }

    let mut raw_point = Vec::with_capacity(point.len() * EXT_DEGREE);
    for coordinate in point {
        raw_point.extend_from_slice(&extension_raw(coordinate)?);
    }
    let values = with_columns_at(resident, columns, |at| {
        math_cuda::sumcheck::evaluate_many_base(at, &raw_point).ok()
    })
    .flatten()?;
    EVALUATE_CALLS.fetch_add(values.len() as u64, Ordering::Relaxed);
    crate::whir_split::bump_by(&crate::whir_split::COLUMNS_ON_CARD, values.len() as u64);
    let values: Vec<math::field::element::FieldElement<E>> =
        values.iter().map(|v| extension_from_raw::<E>(v)).collect();
    #[cfg(any(test, feature = "test-faults"))]
    let mut values = values;
    #[cfg(any(test, feature = "test-faults"))]
    if COLUMN_VALUE_FAULT.load(Ordering::Relaxed)
        && let Some(first) = values.first_mut()
    {
        *first += math::field::element::FieldElement::<E>::one();
    }
    Some(values)
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn evaluate_many_base<F, E, C>(
    _columns: &C,
    _point: &[math::field::element::FieldElement<E>],
    _resident: Option<(&ResidentColumns, usize)>,
) -> Option<Vec<math::field::element::FieldElement<E>>>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
    C: crate::narrow::HostColumns<F> + ?Sized,
{
    None
}

/// Store columns `first..first + width`, each at `point` (base columns, an
/// ext3 point), evaluated where they lie: a commit-time out-of-domain claim's
/// column values (`stacked_eval::ood_claims`). `None` when the store does not
/// hold them as one run spanning `point`, when the run has fewer than
/// `min_cells` cells, or when the card refuses: the caller evaluates them on
/// the host.
#[cfg(feature = "cuda")]
pub(crate) fn evaluate_resident_run<E>(
    store: &ResidentColumns,
    first: usize,
    width: usize,
    point: &[math::field::element::FieldElement<E>],
    min_cells: usize,
) -> Option<Vec<math::field::element::FieldElement<E>>>
where
    E: math::field::traits::IsField + 'static,
{
    store.here()?;
    use std::any::TypeId;

    if TypeId::of::<E>() != TypeId::of::<DeviceExtension>() || point.is_empty() || width == 0 {
        return None;
    }
    let rows = 1usize << point.len();
    if !store.0.is_run(first, width)
        || store.0.span(first).1 != rows
        || rows.saturating_mul(width) < min_cells
    {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_MLE_EVAL")) {
        return None;
    }
    // The point's `eq` table in two halves, a few KiB each: each column is then
    // read once, at the bandwidth of its base words.
    let lo_bits = point.len().min(EQ_DOT_LO_BITS);
    let (high, low) = point.split_at(point.len() - lo_bits);
    let raw_table = |coordinates: &[math::field::element::FieldElement<E>]| -> Option<Vec<u64>> {
        let mut raw = Vec::with_capacity(EXT_DEGREE << coordinates.len());
        for value in crate::eq::eq_evals(coordinates) {
            raw.extend_from_slice(&extension_raw(&value)?);
        }
        Some(raw)
    };
    let values = math_cuda::sumcheck::eq_dot_many_base(
        &store.0,
        first,
        width,
        &raw_table(high)?,
        &raw_table(low)?,
        lo_bits as u32,
    )
    .ok()?;
    EVALUATE_CALLS.fetch_add(values.len() as u64, Ordering::Relaxed);
    Some(values.iter().map(|v| extension_from_raw::<E>(v)).collect())
}

/// The low half of [`evaluate_resident_run`]'s `eq` table, in variables: 2^10
/// extension values, 24 KiB, read by every row of a column.
#[cfg(feature = "cuda")]
const EQ_DOT_LO_BITS: usize = 10;

#[cfg(not(feature = "cuda"))]
pub(crate) fn evaluate_resident_run<E>(
    _store: &ResidentColumns,
    _first: usize,
    _width: usize,
    _point: &[math::field::element::FieldElement<E>],
    _min_cells: usize,
) -> Option<Vec<math::field::element::FieldElement<E>>>
where
    E: math::field::traits::IsField + 'static,
{
    None
}

/// A multilinear's value at `point`, bound variable by variable on device.
///
/// `evals` may be base-field or ext3; the point is always ext3, which is what
/// a challenge is.
#[cfg(feature = "cuda")]
pub(crate) fn evaluate_mle<C, E>(
    evals: &[math::field::element::FieldElement<C>],
    point: &[math::field::element::FieldElement<E>],
) -> Option<math::field::element::FieldElement<E>>
where
    C: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<E>() != TypeId::of::<DeviceExtension>() {
        return None;
    }
    let base = TypeId::of::<C>() == TypeId::of::<Gl>();
    if !base && TypeId::of::<C>() != TypeId::of::<DeviceExtension>() {
        return None;
    }
    if point.is_empty() || evals.len() < EVALUATE_THRESHOLD || evals.len() != 1 << point.len() {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_MLE_EVAL")) {
        return None;
    }

    let mut raw_point = Vec::with_capacity(point.len() * EXT_DEGREE);
    for coordinate in point {
        raw_point.extend_from_slice(&extension_raw(coordinate)?);
    }
    // SAFETY: `C` is one of the two fields checked above, and both wrap their
    // limbs transparently — one `u64` per base element, three per ext3.
    let limbs = if base { 1 } else { EXT_DEGREE };
    let raw =
        unsafe { core::slice::from_raw_parts(evals.as_ptr() as *const u64, evals.len() * limbs) };
    let value = if base {
        math_cuda::sumcheck::evaluate_mle_base(raw, &raw_point).ok()?
    } else {
        math_cuda::sumcheck::evaluate_mle_ext3(raw, &raw_point).ok()?
    };
    EVALUATE_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(extension_from_raw::<E>(&value))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn evaluate_mle<C, E>(
    _evals: &[math::field::element::FieldElement<C>],
    _point: &[math::field::element::FieldElement<E>],
) -> Option<math::field::element::FieldElement<E>>
where
    C: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    None
}

/// Input-layer size below which the host tree wins: the levels are a launch
/// each and the fold is a pass a few cores finish in microseconds.
#[cfg(feature = "cuda")]
const TREE_THRESHOLD: usize = 1 << 14;

/// A LogUp fraction tree the device holds.
///
/// The levels are here; the input layer is here only if it was cheap to carry.
/// A tree built from resident factors gives it back after the first fold and
/// writes it again for its own sumcheck — see
/// [`input_layer_tree`](crate::gpu::input_layer_tree).
#[cfg(feature = "cuda")]
pub struct DeviceTree {
    /// Taken when the input layer's sumcheck comes: every level above it is
    /// spent by then, and letting them go is what makes room for it.
    tree: std::sync::Mutex<Option<math_cuda::gkr::DeviceFractionTree>>,
    /// Writes the input layer again, for a tree that did not keep it — or
    /// kept it without its padding, for today's layer session, which reads
    /// every cell.
    #[allow(clippy::type_complexity)]
    rebuild: Option<Box<dyn Fn() -> Option<math_cuda::gkr::InputLayer> + Send + Sync>>,
    /// Whether the tree keeps its input layer without its padding
    /// ([`crate::gkr_input_real`]): its Gruen rounds open the kept layer, and
    /// only today's session writes it again.
    input_truncated: bool,
    /// Whether the pool hands its unused blocks back before the input layer
    /// is written again ([`DeviceTree::rewrite_input`]): set for a tree its
    /// bin preferred to hand back ([`prefer_hand_back`]).
    trim_before_rewrite: bool,
    /// Whether that trim is its bin's plan's ([`hand_back_planned`] at the
    /// build), so it counts in [`planned_hand_back_drains`].
    rewrite_planned: bool,
    num_layers: usize,
    input_num_vars: usize,
    /// The output fraction, read off the top level.
    ///
    /// Populated at build on the eager path (whoever asks may be asking after
    /// the levels are gone). Left empty by the prefetch build so the fold
    /// kernels stay in flight and are not waited on here; [`Self::output`] then
    /// reads it from the retained tree on first access, at the consume site,
    /// which is before any level is spent.
    output: std::sync::OnceLock<([u64; EXT_DEGREE], [u64; EXT_DEGREE])>,
    /// The room the whole thing promised itself, the handed-back layer
    /// included.
    _room: Option<math_cuda::device::DeviceReservation>,
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for DeviceTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceTree")
            .field("layers", &self.num_layers)
            .finish()
    }
}

/// A device tree the build declined to make. Never constructed.
#[cfg(not(feature = "cuda"))]
#[derive(Debug)]
pub struct DeviceTree(std::convert::Infallible);

#[cfg(not(feature = "cuda"))]
impl DeviceTree {
    pub(crate) fn num_layers(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn output<E>(
        &self,
    ) -> Result<
        (
            math::field::element::FieldElement<E>,
            math::field::element::FieldElement<E>,
        ),
        crate::Error,
    >
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn prove_layer<E>(
        &self,
        _layer: usize,
        _point: &[math::field::element::FieldElement<E>],
        _program: &crate::program::Program<E>,
        _degree: usize,
        _tail: usize,
        _challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Option<Result<LayerRounds<E>, crate::Error>>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prove_layer_gruen<E>(
        &self,
        _layer: usize,
        _point: &[math::field::element::FieldElement<E>],
        _lambda: &math::field::element::FieldElement<E>,
        _claim: math::field::element::FieldElement<E>,
        _tail: usize,
        _today: Option<&crate::program::Program<E>>,
        _challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Option<Result<LayerRounds<E>, crate::Error>>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn layer_to_host<E>(
        &self,
        _layer: usize,
    ) -> Option<(crate::mle::Mle<E>, crate::mle::Mle<E>)>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

/// What a layer's rounds on device leave: the rounds themselves, the point
/// they drew, and the five factors as the last fold left them.
///
/// The factors are one value each when the device ran the layer out, and a
/// cube when it stopped at the crossover for the host to finish — the caller
/// carries on from them either way.
pub type LayerRounds<E> = (
    Vec<crate::sumcheck::RoundProof<E>>,
    Vec<math::field::element::FieldElement<E>>,
    Vec<crate::mle::Mle<E>>,
);

/// Builds the tree on device from an input layer, folding every level there.
#[cfg(feature = "cuda")]
pub(crate) fn build_tree<E>(p: &crate::mle::Mle<E>, q: &crate::mle::Mle<E>) -> Option<DeviceTree>
where
    E: math::field::traits::IsField + 'static,
{
    if std::any::TypeId::of::<E>() != std::any::TypeId::of::<DeviceExtension>() {
        return None;
    }
    if p.len() < TREE_THRESHOLD || p.len() != q.len() {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_GKR")) {
        return None;
    }
    // SAFETY: `E == DeviceExtension`, three transparent `u64` limbs per element.
    let raw = |table: &crate::mle::Mle<E>| unsafe {
        core::slice::from_raw_parts(
            table.evals().as_ptr() as *const u64,
            table.len() * EXT_DEGREE,
        )
    };
    let tree = math_cuda::gkr::DeviceFractionTree::build(raw(p), raw(q)).ok()?;
    let output = tree.output().ok()?;
    let num_layers = tree.num_layers();
    let input_num_vars = tree.layer_num_vars(num_layers - 1);
    TREE_CALLS.fetch_add(1, Ordering::Relaxed);
    // This one keeps its input layer: it was uploaded whole, so there is
    // nothing cheaper to hand back. Eager: the output is read at build.
    let output_cell = std::sync::OnceLock::new();
    let _ = output_cell.set(output);
    Some(DeviceTree {
        tree: std::sync::Mutex::new(Some(tree)),
        rebuild: None,
        input_truncated: false,
        trim_before_rewrite: false,
        rewrite_planned: false,
        num_layers,
        input_num_vars,
        output: output_cell,
        _room: None,
    })
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn build_tree<E>(_p: &crate::mle::Mle<E>, _q: &crate::mle::Mle<E>) -> Option<DeviceTree>
where
    E: math::field::traits::IsField + 'static,
{
    None
}

#[cfg(feature = "cuda")]
impl DeviceTree {
    pub(crate) fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// The output fraction, which is what says whether the bus balances.
    ///
    /// On the eager path the value was read at build and is returned straight.
    /// On the prefetch path it was left for here: the top fraction is read off
    /// the retained tree now — the one device sync the prefetch deferred — and
    /// cached. This runs at the consume site, before GKR spends any level, so
    /// the top is still there to read.
    pub(crate) fn output<E>(
        &self,
    ) -> Result<
        (
            math::field::element::FieldElement<E>,
            math::field::element::FieldElement<E>,
        ),
        crate::Error,
    >
    where
        E: math::field::traits::IsField + 'static,
    {
        let (p, q) = self.materialized_output()?;
        Ok((extension_from_raw::<E>(&p), extension_from_raw::<E>(&q)))
    }

    /// The output limbs, reading them off the device on first access for a tree
    /// the prefetch build left unread, then caching. `DeviceFailed` if the
    /// retained tree is gone or the device read fails — the caller falls back
    /// to a host build, and the transcript has not moved yet at this point.
    fn materialized_output(&self) -> Result<([u64; EXT_DEGREE], [u64; EXT_DEGREE]), crate::Error> {
        if let Some(v) = self.output.get() {
            return Ok(*v);
        }
        let read = {
            let held = self.tree.lock().map_err(|_| crate::Error::DeviceFailed {
                stage: "gkr tree output",
            })?;
            let tree = held.as_ref().ok_or(crate::Error::DeviceFailed {
                stage: "gkr tree output",
            })?;
            tree.output().map_err(|_| crate::Error::DeviceFailed {
                stage: "gkr tree output",
            })?
        };
        let _ = self.output.set(read);
        Ok(read)
    }

    /// A level's halves back here, for the levels near the output that GKR
    /// proves on the host.
    pub(crate) fn layer_to_host<E>(
        &self,
        layer: usize,
    ) -> Option<(crate::mle::Mle<E>, crate::mle::Mle<E>)>
    where
        E: math::field::traits::IsField + 'static,
    {
        let held = self.tree.lock().ok()?;
        let (p, q) = held.as_ref()?.layer_to_host(layer).ok()?;
        let table = |raw: Vec<u64>| {
            crate::mle::Mle::new(
                raw.chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect(),
            )
            .ok()
        };
        Some((table(p)?, table(q)?))
    }

    /// One layer's sumcheck, folded in place: the rounds, the point they drew,
    /// and the five factors as the last fold left them.
    ///
    /// The rounds stop once the cube is down to `tail`, which the caller
    /// finishes here — below a few hundred indices a round is a launch and a
    /// wait around a kernel with almost nothing to sum. `tail` of one runs the
    /// layer out there, and the factors come back as one value each.
    ///
    /// The layer is spent afterwards, which is what makes the halves usable as
    /// factors without copying them: GKR reads each layer once.
    pub(crate) fn prove_layer<E>(
        &self,
        layer: usize,
        point: &[math::field::element::FieldElement<E>],
        program: &crate::program::Program<E>,
        degree: usize,
        tail: usize,
        challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Option<Result<LayerRounds<E>, crate::Error>>
    where
        E: math::field::traits::IsField + 'static,
    {
        use crate::whir_split::{self, add_tick, tick};

        let t = tick();
        let lowered = lower(program)?;
        let mut raw_point = Vec::with_capacity(point.len() * EXT_DEGREE);
        for coordinate in point {
            raw_point.extend_from_slice(&extension_raw(coordinate)?);
        }
        add_tick(&whir_split::GKR_LOWER, t);
        let input_layer = layer + 1 == self.num_layers;
        let rebuilds = input_layer && self.rebuild.is_some();
        let t = tick();
        let session = if rebuilds {
            // The one the tree gave back, or kept without its padding, which
            // this session would read. Everything above it has been proved,
            // so the levels go first and the layer is written where they were.
            let num_vars = self.input_num_vars.checked_sub(1)?;
            if num_vars * EXT_DEGREE != raw_point.len() {
                return None;
            }
            drop(self.tree.lock().ok()?.take());
            let rebuilt = self.rewrite_input()?;
            if self.input_truncated {
                crate::gkr_input_real::note_rebuild();
            }
            rebuilt.sumcheck(
                &raw_point,
                &lowered.nodes,
                &lowered.consts,
                lowered.num_slots,
                lowered.root_slot,
            )
        } else {
            let held = self.tree.lock().ok()?;
            let tree = held.as_ref()?;
            if tree.layer_num_vars(layer).checked_sub(1)? * EXT_DEGREE != raw_point.len() {
                return None;
            }
            tree.layer_sumcheck(
                layer,
                &raw_point,
                &lowered.nodes,
                &lowered.consts,
                lowered.num_slots,
                lowered.root_slot,
            )
        };
        if rebuilds {
            add_tick(&whir_split::GKR_REBUILD, t);
            whir_split::bump(&whir_split::GKR_REBUILDS);
        } else {
            add_tick(&whir_split::GKR_SESSION, t);
        }
        let num_vars = if input_layer {
            self.input_num_vars.checked_sub(1)?
        } else {
            self.tree
                .lock()
                .ok()?
                .as_ref()?
                .layer_num_vars(layer)
                .checked_sub(1)?
        };
        let Ok(mut session) = session else {
            return None;
        };
        // What is left for the host: the rounds stop where the cube reaches it.
        let here = tail.max(1).trailing_zeros() as usize;
        let there = num_vars.saturating_sub(here);

        // Past here the transcript moves: the host path is no longer an option.
        let failed = |stage| crate::Error::DeviceFailed { stage };
        let t = tick();
        let outcome = run_rounds(&mut session, degree, there, challenge, |_| None);
        add_tick(&whir_split::GKR_ROUNDS, t);
        let (rounds, challenges) = match outcome {
            Ok(rounds) => rounds,
            Err(error) => return Some(Err(error)),
        };
        let t = tick();
        let Ok(values) = session.values() else {
            return Some(Err(failed("layer values")));
        };
        add_tick(&whir_split::GKR_VALUES, t);
        // Factor 0 is the weight; the four the layer reduces to follow.
        if values.len() != 5 {
            return Some(Err(failed("layer factors")));
        }
        let t = tick();
        let factors: Result<Vec<crate::mle::Mle<E>>, crate::Error> = values
            .iter()
            .map(|factor| {
                crate::mle::Mle::new(
                    factor
                        .chunks_exact(EXT_DEGREE)
                        .map(extension_from_raw::<E>)
                        .collect(),
                )
            })
            .collect();
        let Ok(factors) = factors else {
            return Some(Err(failed("layer factors")));
        };
        add_tick(&whir_split::GKR_FACTORS, t);
        whir_split::bump(&whir_split::GKR_LAYERS);
        SUMCHECK_CALLS.fetch_add(1, Ordering::Relaxed);
        Some(Ok((rounds, challenges, factors)))
    }
}

#[cfg(feature = "cuda")]
impl DeviceTree {
    /// [`prove_layer`](Self::prove_layer) with Gruen's rounds
    /// ([`crate::gkr_gruen`]): the same rounds, challenges and factors, from a
    /// pass that sums `H(1)` and `H(2)` and folds the previous challenge on the
    /// way in. `claim` is `p + λ·q` of the level above, the value round 0's
    /// `s(0) + s(1)` has to meet; `tail` the cube the host finishes from.
    ///
    /// With `today` (`LAMBDA_VM_ARGUE_GKR_GRUEN_XCHECK`), today's program walks
    /// the same folded halves every round beside these, and the prove fails
    /// where the two disagree — rounds or factors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prove_layer_gruen<E>(
        &self,
        layer: usize,
        point: &[math::field::element::FieldElement<E>],
        lambda: &math::field::element::FieldElement<E>,
        claim: math::field::element::FieldElement<E>,
        tail: usize,
        today: Option<&crate::program::Program<E>>,
        mut challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Option<Result<LayerRounds<E>, crate::Error>>
    where
        E: math::field::traits::IsField + 'static,
    {
        use crate::gkr_gruen::{self as gruen, Chain};
        use crate::whir_split::{self, add_tick, tick};
        use math::field::element::FieldElement;

        let t = tick();
        let mut raw_point = Vec::with_capacity(point.len() * EXT_DEGREE);
        for coordinate in point {
            raw_point.extend_from_slice(&extension_raw(coordinate)?);
        }
        let raw_lambda: [u64; EXT_DEGREE] = extension_raw(lambda)?;
        let lowered = match today {
            Some(program) => Some(lower(program)?),
            None => None,
        };
        let low = tail.max(1).trailing_zeros() as usize;
        add_tick(&whir_split::GKR_LOWER, t);
        let input_layer = layer + 1 == self.num_layers;
        // A layer kept without its padding is opened where it lies; the
        // cross-check's shadow declines it (today's session reads every cell).
        let rebuilds = input_layer && self.rebuild.is_some() && !self.input_truncated;
        let t = tick();
        let session = if rebuilds {
            let num_vars = self.input_num_vars.checked_sub(1)?;
            if num_vars * EXT_DEGREE != raw_point.len() {
                return None;
            }
            drop(self.tree.lock().ok()?.take());
            let rebuilt = self.rewrite_input()?;
            rebuilt.gruen(&raw_point, low)
        } else {
            let held = self.tree.lock().ok()?;
            let tree = held.as_ref()?;
            if tree.layer_num_vars(layer).checked_sub(1)? * EXT_DEGREE != raw_point.len() {
                return None;
            }
            tree.layer_gruen(layer, &raw_point, low)
        };
        let Ok(mut session) = session else {
            return None;
        };
        session.use_slot(crate::round_slot::device_setting());
        // Today's session beside it, when the card has room for its `eq` table.
        let shadow = match lowered.as_ref() {
            Some(lowered) => {
                let room = math_cuda::device::reserve(session.shadow_bytes(lowered.num_slots));
                let made = room.as_ref().and_then(|_| {
                    session
                        .shadow(
                            &lowered.nodes,
                            &lowered.consts,
                            lowered.num_slots,
                            lowered.root_slot,
                        )
                        .ok()
                });
                if made.is_none() {
                    gruen::note_xcheck_skipped();
                }
                made.map(|shadow| (shadow, room))
            }
            None => None,
        };
        if rebuilds {
            add_tick(&whir_split::GKR_REBUILD, t);
            whir_split::bump(&whir_split::GKR_REBUILDS);
        } else {
            add_tick(&whir_split::GKR_SESSION, t);
        }
        let rounds_here = session.rounds();
        let lefts = gruen::inverse_lefts(&point[..rounds_here]);
        let chain = Chain::new(claim);
        let mut nodes = Vec::with_capacity(9);
        for node in 1..=3u64 {
            nodes.extend_from_slice(&extension_raw(&FieldElement::<E>::from(node))?);
        }

        // Past here the transcript moves: the host path is no longer an option.
        let failed = |stage| crate::Error::DeviceFailed { stage };
        let mut shadow = shadow;
        let t = tick();
        let outcome = (|| -> Result<_, crate::Error> {
            let mut chain = chain.ok_or(failed("gruen chain"))?;
            let mut rounds = Vec::with_capacity(rounds_here);
            let mut challenges: Vec<FieldElement<E>> = Vec::with_capacity(rounds_here);
            let mut previous: Option<[u64; EXT_DEGREE]> = None;
            for (j, left) in lefts.iter().enumerate() {
                let want_h0 = left.is_none();
                let sums = session
                    .round(previous.as_ref(), &raw_lambda, want_h0)
                    .map_err(|_| failed("gruen round"))?;
                let sum = |k: usize| {
                    extension_from_raw::<E>(&sums[k * EXT_DEGREE..k * EXT_DEGREE + EXT_DEGREE])
                };
                let h0 = want_h0.then(|| sum(2));
                if want_h0 {
                    gruen::note_direct_h0();
                }
                let mut message = chain
                    .message(&point[j], left.as_ref(), &sum(0), &sum(1), h0.as_ref())
                    .ok_or(failed("gruen message"))?;
                if j == 0 && gruen::gkr_gruen_fault() {
                    // `s(0) = claim − s(1)`: what the claim then implies.
                    message.sent[0] += FieldElement::<E>::one();
                    message.s0 = &message.s0 - FieldElement::<E>::one();
                }
                if let Some((shadow, _)) = shadow.as_mut() {
                    if let Some(r) = previous.as_ref() {
                        shadow
                            .fold_first(1, r)
                            .map_err(|_| failed("gruen shadow"))?;
                    }
                    let want: Vec<FieldElement<E>> = shadow
                        .round(&nodes)
                        .map_err(|_| failed("gruen shadow"))?
                        .chunks_exact(EXT_DEGREE)
                        .map(extension_from_raw::<E>)
                        .collect();
                    let parted = want != message.sent; // XCHECK-COMPARE
                    if parted {
                        return Err(failed("gkr gruen xcheck"));
                    }
                }
                let z = challenge(&message.sent);
                chain.advance(&point[j], &message, &z);
                previous = Some(extension_raw(&z).ok_or(failed("challenge"))?);
                rounds.push(crate::sumcheck::RoundProof {
                    evaluations: message.sent,
                });
                challenges.push(z);
                SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
            }
            Ok((rounds, challenges, chain, previous))
        })();
        add_tick(&whir_split::GKR_ROUNDS, t);
        let (rounds, challenges, chain, previous) = match outcome {
            Ok(outcome) => outcome,
            Err(error) => return Some(Err(error)),
        };
        let t = tick();
        let Ok(values) = session.finish(previous.as_ref()) else {
            return Some(Err(failed("layer values")));
        };
        add_tick(&whir_split::GKR_VALUES, t);
        let t = tick();
        let cells = 1usize << session.low();
        if values.len() != 4 * cells * EXT_DEGREE {
            return Some(Err(failed("layer factors")));
        }
        let e_lo = crate::eq::eq_evals(&point[rounds_here..]);
        let mut factors = Vec::with_capacity(5);
        let eq: Vec<FieldElement<E>> = e_lo.iter().map(|v| chain.kappa() * v).collect();
        let Ok(eq) = crate::mle::Mle::new(eq) else {
            return Some(Err(failed("layer factors")));
        };
        factors.push(eq);
        for half in values.chunks_exact(cells * EXT_DEGREE) {
            let Ok(table) = crate::mle::Mle::new(
                half.chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect(),
            ) else {
                return Some(Err(failed("layer factors")));
            };
            factors.push(table);
        }
        add_tick(&whir_split::GKR_FACTORS, t);
        let checked = match shadow.as_mut() {
            Some((shadow, _)) => {
                if let Some(r) = previous.as_ref()
                    && shadow.fold_first(1, r).is_err()
                {
                    return Some(Err(failed("gruen shadow")));
                }
                let Ok(want) = shadow.values_gathered() else {
                    return Some(Err(failed("gruen shadow")));
                };
                let same = want.len() == 5
                    && want.iter().zip(&factors).all(|(raw, table)| {
                        raw.len() == table.len() * EXT_DEGREE
                            && raw
                                .chunks_exact(EXT_DEGREE)
                                .zip(table.evals())
                                .all(|(cell, value)| extension_from_raw::<E>(cell) == *value)
                    });
                if !same {
                    return Some(Err(failed("gkr gruen xcheck")));
                }
                true
            }
            None => false,
        };
        gruen::note_layer(rounds_here as u64, checked);
        whir_split::bump(&whir_split::GKR_LAYERS);
        whir_split::bump(&whir_split::GKR_GRUEN);
        if checked {
            whir_split::bump(&whir_split::GKR_GRUEN_XCHECKED);
        }
        SUMCHECK_CALLS.fetch_add(1, Ordering::Relaxed);
        Some(Ok((rounds, challenges, factors)))
    }
}

/// One layer's sumcheck on the card, stepped a round at a time by its caller:
/// the batched argue's lockstep ladder, where every active tree's
/// round is summed on the host before the one shared challenge is drawn.
///
/// The same session [`DeviceTree::prove_layer`] opens — over the layer where it
/// lies, the input layer written again for a tree that gave it back — with the
/// rounds left to the caller.
#[cfg(feature = "cuda")]
pub struct LayerSession {
    session: math_cuda::sumcheck::SumcheckSession,
    /// The interpolation nodes `1..=degree`, three u64 each.
    nodes: Vec<u64>,
    /// A round queued by [`Self::enqueue`] and not yet read back.
    pending: Option<usize>,
}

/// A layer session the build could not open. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct LayerSession(std::convert::Infallible);

#[cfg(feature = "cuda")]
impl DeviceTree {
    /// Opens layer `layer`'s sumcheck under `program` at `point`, or `None`
    /// before anything moves when the card declines.
    pub(crate) fn layer_session<E>(
        &self,
        layer: usize,
        point: &[math::field::element::FieldElement<E>],
        program: &crate::program::Program<E>,
        degree: usize,
    ) -> Option<LayerSession>
    where
        E: math::field::traits::IsField + 'static,
    {
        let lowered = lower(program)?;
        let mut raw_point = Vec::with_capacity(point.len() * EXT_DEGREE);
        for coordinate in point {
            raw_point.extend_from_slice(&extension_raw(coordinate)?);
        }
        let mut nodes = Vec::with_capacity(degree * EXT_DEGREE);
        for node in 1..=degree as u64 {
            nodes.extend_from_slice(&extension_raw(
                &math::field::element::FieldElement::<E>::from(node),
            )?);
        }
        let input_layer = layer + 1 == self.num_layers;
        // A layer kept without its padding is written whole again too: this
        // session reads every cell.
        let session = if input_layer && self.rebuild.is_some() {
            let num_vars = self.input_num_vars.checked_sub(1)?;
            if num_vars * EXT_DEGREE != raw_point.len() {
                return None;
            }
            drop(self.tree.lock().ok()?.take());
            let rebuilt = self.rewrite_input()?;
            whir_split_bump_rebuild();
            if self.input_truncated {
                crate::gkr_input_real::note_rebuild();
            }
            rebuilt.sumcheck(
                &raw_point,
                &lowered.nodes,
                &lowered.consts,
                lowered.num_slots,
                lowered.root_slot,
            )
        } else {
            let held = self.tree.lock().ok()?;
            let tree = held.as_ref()?;
            if tree.layer_num_vars(layer).checked_sub(1)? * EXT_DEGREE != raw_point.len() {
                return None;
            }
            tree.layer_sumcheck(
                layer,
                &raw_point,
                &lowered.nodes,
                &lowered.consts,
                lowered.num_slots,
                lowered.root_slot,
            )
        };
        let session = session.ok()?;
        Some(LayerSession {
            session,
            nodes,
            pending: None,
        })
    }
}

#[cfg(feature = "cuda")]
fn whir_split_bump_rebuild() {
    crate::whir_split::bump(&crate::whir_split::GKR_REBUILDS);
}

#[cfg(not(feature = "cuda"))]
impl DeviceTree {
    pub(crate) fn layer_session<E>(
        &self,
        _layer: usize,
        _point: &[math::field::element::FieldElement<E>],
        _program: &crate::program::Program<E>,
        _degree: usize,
    ) -> Option<LayerSession>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

#[cfg(feature = "cuda")]
impl LayerSession {
    /// Variables left to bind.
    pub(crate) fn num_vars(&self) -> usize {
        self.session.len().trailing_zeros() as usize
    }

    /// Queues this round's launches without waiting for them, so the ladder
    /// can queue every active tree's before it reads any back.
    pub(crate) fn enqueue(&mut self) -> Result<(), crate::Error> {
        if self.pending.is_none() {
            let num_t = self
                .session
                .round_enqueue(&self.nodes)
                .map_err(|_| crate::Error::DeviceFailed { stage: "round" })?;
            self.pending = Some(num_t);
        }
        Ok(())
    }

    /// This round's polynomial at `1..=degree`: the queued round read back,
    /// or queued and read back now.
    pub(crate) fn round<E>(
        &mut self,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        self.enqueue()?;
        let num_t = self.pending.take().unwrap_or(0);
        let sums = self
            .session
            .round_collect(num_t)
            .map_err(|_| crate::Error::DeviceFailed { stage: "round" })?;
        SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
        Ok(sums
            .chunks_exact(EXT_DEGREE)
            .map(extension_from_raw::<E>)
            .collect())
    }

    /// Binds the round's variable to `r` in every factor.
    pub(crate) fn fold<E>(
        &mut self,
        r: &math::field::element::FieldElement<E>,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        let raw = extension_raw(r).ok_or(crate::Error::DeviceFailed { stage: "challenge" })?;
        self.session
            .fold(&raw)
            .map_err(|_| crate::Error::DeviceFailed { stage: "fold" })
    }

    /// Every factor as the folds left it — the weight, then the four halves.
    pub(crate) fn factors<E>(&self) -> Result<Vec<crate::mle::Mle<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        let values = self
            .session
            .values()
            .map_err(|_| crate::Error::DeviceFailed {
                stage: "layer values",
            })?;
        values
            .iter()
            .map(|factor| {
                crate::mle::Mle::new(
                    factor
                        .chunks_exact(EXT_DEGREE)
                        .map(extension_from_raw::<E>)
                        .collect(),
                )
            })
            .collect()
    }
}

#[cfg(not(feature = "cuda"))]
impl LayerSession {
    pub(crate) fn num_vars(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn enqueue(&mut self) -> Result<(), crate::Error> {
        match self.0 {}
    }

    pub(crate) fn round<E>(
        &mut self,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn fold<E>(
        &mut self,
        _r: &math::field::element::FieldElement<E>,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn factors<E>(&self) -> Result<Vec<crate::mle::Mle<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

/// One layer's Gruen rounds ([`crate::gkr_gruen`]) on the card, stepped a
/// round at a time by the batched argue's ladder: the card sums `H(1)`, `H(2)`
/// (and `H(0)` where asked) of `p_lo·q_hi + p_hi·q_lo + λ·q_lo·q_hi`, folding
/// the previous challenge on the way in, and the caller's chain makes the
/// messages. The session [`DeviceTree::prove_layer_gruen`] opens, with the
/// rounds left to the caller.
#[cfg(feature = "cuda")]
pub struct GruenSession {
    layer: math_cuda::gkr::GruenLayer,
    lambda: [u64; EXT_DEGREE],
    /// A round queued by [`Self::enqueue`] and not yet read back: its rows.
    pending: Option<u32>,
    /// Under `LAMBDA_VM_ARGUE_INPUT_REAL=check`, for an input layer kept
    /// without its padding: the whole layer, written again, whose rounds run
    /// in step and are compared with the kept one's.
    whole: Option<WholeLayer>,
    /// The whole layer's room, once a kept layer that differed finishes on it.
    _held: Option<math_cuda::device::DeviceReservation>,
}

/// The whole input layer beside a kept one, and the room it was promised.
#[cfg(feature = "cuda")]
struct WholeLayer {
    layer: math_cuda::gkr::GruenLayer,
    _room: math_cuda::device::DeviceReservation,
}

/// A Gruen session the build could not open. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct GruenSession(std::convert::Infallible);

#[cfg(feature = "cuda")]
impl DeviceTree {
    /// Opens layer `layer`'s Gruen rounds at `point` under `lambda`, at most
    /// `log2(tail)` variables left to the host, or `None` before anything
    /// moves when the card declines.
    pub(crate) fn gruen_session<E>(
        &self,
        layer: usize,
        point: &[math::field::element::FieldElement<E>],
        lambda: &math::field::element::FieldElement<E>,
        tail: usize,
    ) -> Option<GruenSession>
    where
        E: math::field::traits::IsField + 'static,
    {
        let mut raw_point = Vec::with_capacity(point.len() * EXT_DEGREE);
        for coordinate in point {
            raw_point.extend_from_slice(&extension_raw(coordinate)?);
        }
        let lambda = extension_raw(lambda)?;
        let low = tail.max(1).trailing_zeros() as usize;
        let input_layer = layer + 1 == self.num_layers;
        // A layer kept without its padding is opened where it lies.
        let session = if input_layer && self.rebuild.is_some() && !self.input_truncated {
            let num_vars = self.input_num_vars.checked_sub(1)?;
            if num_vars * EXT_DEGREE != raw_point.len() {
                return None;
            }
            drop(self.tree.lock().ok()?.take());
            let rebuilt = self.rewrite_input()?;
            whir_split_bump_rebuild();
            rebuilt.gruen(&raw_point, low)
        } else {
            let held = self.tree.lock().ok()?;
            let tree = held.as_ref()?;
            if tree.layer_num_vars(layer).checked_sub(1)? * EXT_DEGREE != raw_point.len() {
                return None;
            }
            tree.layer_gruen(layer, &raw_point, low)
        };
        let mut layer = session.ok()?;
        layer.use_slot(crate::round_slot::device_setting());
        let whole = (layer.truncated()
            && crate::gkr_input_real::argue_input_real()
                == crate::gkr_input_real::InputReal::Check)
            .then(|| self.whole_beside(&raw_point, low))
            .flatten();
        Some(GruenSession {
            layer,
            lambda,
            pending: None,
            whole,
            _held: None,
        })
    }

    /// Under `check`: the input layer written whole again beside the kept one
    /// and opened for today's Gruen rounds — or `None`, counted, when the card
    /// has no room for it or the write fails, and the kept layer proves alone.
    fn whole_beside(&self, raw_point: &[u64], low: usize) -> Option<WholeLayer> {
        let skipped = || {
            crate::gkr_input_real::note_check_skipped();
            None
        };
        let Some(rebuild) = self.rebuild.as_ref() else {
            return skipped();
        };
        // The layer, and the session's `eq` levels and partials beside it.
        let m = self.input_num_vars.saturating_sub(1);
        let (low, rounds) = (low.min(m), m - low.min(m));
        let bytes = (2u64 << self.input_num_vars) * EXT_BYTES as u64
            + ((1u64 << low) + (1u64 << rounds) + 3 * 2048 + 3) * EXT_BYTES as u64;
        let Some(room) = math_cuda::device::reserve(bytes) else {
            return skipped();
        };
        let Some(layer) = rebuild().and_then(|whole| whole.gruen(raw_point, low).ok()) else {
            return skipped();
        };
        Some(WholeLayer { layer, _room: room })
    }
}

#[cfg(not(feature = "cuda"))]
impl DeviceTree {
    pub(crate) fn gruen_session<E>(
        &self,
        _layer: usize,
        _point: &[math::field::element::FieldElement<E>],
        _lambda: &math::field::element::FieldElement<E>,
        _tail: usize,
    ) -> Option<GruenSession>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

#[cfg(feature = "cuda")]
impl GruenSession {
    /// The rounds the card runs, `J`.
    pub(crate) fn rounds(&self) -> usize {
        self.layer.rounds()
    }

    /// Queues the next round — folding by `previous`, the last round's
    /// challenge — without waiting for it.
    pub(crate) fn enqueue<E>(
        &mut self,
        previous: Option<&math::field::element::FieldElement<E>>,
        want_h0: bool,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        if self.pending.is_none() {
            let failed = || crate::Error::DeviceFailed {
                stage: "gruen round",
            };
            let fold_by = match previous {
                Some(r) => Some(extension_raw(r).ok_or_else(failed)?),
                None => None,
            };
            let rows = self
                .layer
                .round_enqueue(fold_by.as_ref(), &self.lambda, want_h0)
                .map_err(|_| failed())?;
            if let Some(whole) = self.whole.as_mut() {
                whole
                    .layer
                    .round_enqueue(fold_by.as_ref(), &self.lambda, want_h0)
                    .map_err(|_| failed())?;
            }
            self.pending = Some(rows);
        }
        Ok(())
    }

    /// The round's sums — `H(1)`, `H(2)`, then `H(0)` when asked — the queued
    /// round read back, or queued and read back now.
    pub(crate) fn sums<E>(
        &mut self,
        previous: Option<&math::field::element::FieldElement<E>>,
        want_h0: bool,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        self.enqueue(previous, want_h0)?;
        let rows = self.pending.take().unwrap_or(0);
        let failed = || crate::Error::DeviceFailed {
            stage: "gruen round",
        };
        let mut sums = self.layer.round_collect(rows).map_err(|_| failed())?;
        if let Some(whole) = self.whole.take() {
            let want = whole.layer.round_collect(rows).map_err(|_| failed())?;
            if crate::gkr_input_real::check_fault()
                && let Some(limb) = sums.first_mut()
            {
                *limb = limb.wrapping_add(1);
            }
            if sums == want {
                self.whole = Some(whole);
            } else {
                // Counted, and the layer finished on the whole one: the
                // proof is today's either way.
                crate::gkr_input_real::note_checked(true);
                let WholeLayer { layer, _room } = whole;
                self.layer = layer;
                self._held = Some(_room);
                sums = want;
            }
        }
        SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
        Ok(sums
            .chunks_exact(EXT_DEGREE)
            .map(extension_from_raw::<E>)
            .collect())
    }

    /// After the card's last round (challenge `previous`, `None` if it ran
    /// none): the four halves `p_lo, p_hi, q_lo, q_hi` over `2^L` cells.
    pub(crate) fn finish<E>(
        &mut self,
        previous: Option<&math::field::element::FieldElement<E>>,
    ) -> Result<Vec<crate::mle::Mle<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        let failed = || crate::Error::DeviceFailed {
            stage: "layer values",
        };
        let fold_by = match previous {
            Some(r) => Some(extension_raw(r).ok_or_else(failed)?),
            None => None,
        };
        let mut values = self.layer.finish(fold_by.as_ref()).map_err(|_| failed())?;
        if let Some(mut whole) = self.whole.take() {
            let want = whole.layer.finish(fold_by.as_ref()).map_err(|_| failed())?;
            let differed = values != want;
            crate::gkr_input_real::note_checked(differed);
            if differed {
                values = want;
            }
        }
        let cells = 1usize << self.layer.low();
        if values.len() != 4 * cells * EXT_DEGREE {
            return Err(failed());
        }
        values
            .chunks_exact(cells * EXT_DEGREE)
            .map(|half| {
                crate::mle::Mle::new(
                    half.chunks_exact(EXT_DEGREE)
                        .map(extension_from_raw::<E>)
                        .collect(),
                )
            })
            .collect()
    }
}

#[cfg(not(feature = "cuda"))]
impl GruenSession {
    pub(crate) fn rounds(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn enqueue<E>(
        &mut self,
        _previous: Option<&math::field::element::FieldElement<E>>,
        _want_h0: bool,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn sums<E>(
        &mut self,
        _previous: Option<&math::field::element::FieldElement<E>>,
        _want_h0: bool,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn finish<E>(
        &mut self,
        _previous: Option<&math::field::element::FieldElement<E>>,
    ) -> Result<Vec<crate::mle::Mle<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

/// One two-layer step's Gruen rounds on the card (`gkr_lockstep`'s two-layer
/// ladder): the card sums `H(1)..H(4)` (and `H(0)` where asked) of `N + λQ`
/// over the four quarters of the step's grandchild layer, folding the
/// previous challenge on the way in, and the caller's chain makes the
/// messages ([`math_cuda::gkr::Gruen2Layer`]).
#[cfg(feature = "cuda")]
pub struct Gruen2Session {
    layer: math_cuda::gkr::Gruen2Layer,
    lambda: [u64; EXT_DEGREE],
    /// `λ/2`, which the round kernel takes.
    half_lambda: [u64; EXT_DEGREE],
    /// A round queued by [`Self::enqueue`] and not yet read back: its rows.
    pending: Option<u32>,
}

/// A two-layer session the build could not open. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct Gruen2Session(std::convert::Infallible);

#[cfg(feature = "cuda")]
impl DeviceTree {
    /// Opens the two-layer step over layer `layer`'s quarters at `point`
    /// (`layer − 2` coordinates) under `lambda`, at most `log2(tail)`
    /// variables left to the host, or `None` before anything moves when the
    /// card declines. An input layer the tree did not keep is written again
    /// first, as [`Self::gruen_session`] writes it; one kept without its
    /// padding is opened where it lies.
    pub(crate) fn gruen2_session<E>(
        &self,
        layer: usize,
        point: &[math::field::element::FieldElement<E>],
        lambda: &math::field::element::FieldElement<E>,
        tail: usize,
    ) -> Option<Gruen2Session>
    where
        E: math::field::traits::IsField + 'static,
    {
        let mut raw_point = Vec::with_capacity(point.len() * EXT_DEGREE);
        for coordinate in point {
            raw_point.extend_from_slice(&extension_raw(coordinate)?);
        }
        let two = math::field::element::FieldElement::<E>::from(2u64);
        let half_lambda = extension_raw(&(lambda * two.inv().ok()?))?;
        let lambda = extension_raw(lambda)?;
        let low = tail.max(1).trailing_zeros() as usize;
        let input_layer = layer + 1 == self.num_layers;
        let session = if input_layer && self.rebuild.is_some() && !self.input_truncated {
            let num_vars = self.input_num_vars.checked_sub(2)?;
            if num_vars * EXT_DEGREE != raw_point.len() {
                return None;
            }
            drop(self.tree.lock().ok()?.take());
            let rebuilt = self.rewrite_input()?;
            whir_split_bump_rebuild();
            rebuilt.gruen2(&raw_point, low)
        } else {
            let held = self.tree.lock().ok()?;
            let tree = held.as_ref()?;
            if tree.layer_num_vars(layer).checked_sub(2)? * EXT_DEGREE != raw_point.len() {
                return None;
            }
            tree.layer_gruen2(layer, &raw_point, low)
        };
        let mut layer = session.ok()?;
        layer.use_slot(crate::round_slot::device_setting());
        Some(Gruen2Session {
            layer,
            lambda,
            half_lambda,
            pending: None,
        })
    }
}

#[cfg(not(feature = "cuda"))]
impl DeviceTree {
    pub(crate) fn gruen2_session<E>(
        &self,
        _layer: usize,
        _point: &[math::field::element::FieldElement<E>],
        _lambda: &math::field::element::FieldElement<E>,
        _tail: usize,
    ) -> Option<Gruen2Session>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

#[cfg(feature = "cuda")]
impl Gruen2Session {
    /// The rounds the card runs, `J`.
    pub(crate) fn rounds(&self) -> usize {
        self.layer.rounds()
    }

    /// Queues the next round — folding by `previous`, the last round's
    /// challenge — without waiting for it.
    pub(crate) fn enqueue<E>(
        &mut self,
        previous: Option<&math::field::element::FieldElement<E>>,
        want_h0: bool,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        if self.pending.is_none() {
            let failed = || crate::Error::DeviceFailed {
                stage: "two-layer round",
            };
            let fold_by = match previous {
                Some(r) => Some(extension_raw(r).ok_or_else(failed)?),
                None => None,
            };
            let rows = self
                .layer
                .round_enqueue(fold_by.as_ref(), &self.lambda, &self.half_lambda, want_h0)
                .map_err(|_| failed())?;
            self.pending = Some(rows);
        }
        Ok(())
    }

    /// The round's sums — `H(1)..H(4)`, then `H(0)` when asked — the queued
    /// round read back, or queued and read back now.
    pub(crate) fn sums<E>(
        &mut self,
        previous: Option<&math::field::element::FieldElement<E>>,
        want_h0: bool,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        self.enqueue(previous, want_h0)?;
        let rows = self.pending.take().unwrap_or(0);
        let sums = self
            .layer
            .round_collect(rows)
            .map_err(|_| crate::Error::DeviceFailed {
                stage: "two-layer round",
            })?;
        SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
        Ok(sums
            .chunks_exact(EXT_DEGREE)
            .map(extension_from_raw::<E>)
            .collect())
    }

    /// After the card's last round (challenge `previous`, `None` if it ran
    /// none): the eight factors over `2^L` cells, `h₀`'s `p_lo, p_hi, q_lo,
    /// q_hi` then `h₁`'s.
    pub(crate) fn finish<E>(
        &mut self,
        previous: Option<&math::field::element::FieldElement<E>>,
    ) -> Result<Vec<crate::mle::Mle<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        let failed = || crate::Error::DeviceFailed {
            stage: "two-layer values",
        };
        let fold_by = match previous {
            Some(r) => Some(extension_raw(r).ok_or_else(failed)?),
            None => None,
        };
        let values = self.layer.finish(fold_by.as_ref()).map_err(|_| failed())?;
        let cells = 1usize << self.layer.low();
        if values.len() != 8 * cells * EXT_DEGREE {
            return Err(failed());
        }
        values
            .chunks_exact(cells * EXT_DEGREE)
            .map(|factor| {
                crate::mle::Mle::new(
                    factor
                        .chunks_exact(EXT_DEGREE)
                        .map(extension_from_raw::<E>)
                        .collect(),
                )
            })
            .collect()
    }
}

#[cfg(not(feature = "cuda"))]
impl Gruen2Session {
    pub(crate) fn rounds(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn enqueue<E>(
        &mut self,
        _previous: Option<&math::field::element::FieldElement<E>>,
        _want_h0: bool,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn sums<E>(
        &mut self,
        _previous: Option<&math::field::element::FieldElement<E>>,
        _want_h0: bool,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn finish<E>(
        &mut self,
        _previous: Option<&math::field::element::FieldElement<E>>,
    ) -> Result<Vec<crate::mle::Mle<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

/// The epoch's columns on the card, read by everything that would otherwise
/// upload its own copy of them.
#[cfg(feature = "cuda")]
pub struct ResidentColumns(math_cuda::columns::DeviceColumns);

/// One that could not be made. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct ResidentColumns(std::convert::Infallible);

#[cfg(feature = "cuda")]
impl ResidentColumns {
    /// Every column back on the host, in upload order: a test's view of what
    /// the card holds.
    #[doc(hidden)]
    pub fn download(&self) -> Option<Vec<Vec<u64>>> {
        self.0.download().ok()
    }

    /// The store, when this thread works for the backend it was uploaded on;
    /// otherwise `None` and one more [`cross_card_declines`]: the caller then
    /// takes the path a card refusal takes (the host's columns, the same
    /// bytes). Every function handed a store asks here first.
    pub fn here(&self) -> Option<&math_cuda::columns::DeviceColumns> {
        if self.0.on_this_backend() {
            Some(&self.0)
        } else {
            CROSS_CARD_DECLINES.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// ★ Card, run alone. A store uploaded on card 0 and read from a thread in
/// the openings' role (a second backend: forced on one card, card 1 with two)
/// is declined and counted; read from card 0 it is served.
#[cfg(all(test, feature = "cuda"))]
mod cross_card_store_tests {
    use math_cuda::device::{
        DeviceRole, TwoCardOpenings, card_count, enter_role, set_two_card_openings_for_test,
    };

    #[test]
    #[ignore = "card: run alone"]
    fn a_store_read_from_the_other_backend_is_declined_and_counted() {
        use math::field::{element::FieldElement, goldilocks::GoldilocksField as Fp};
        set_two_card_openings_for_test(Some(if card_count() >= 2 {
            TwoCardOpenings::Auto
        } else {
            TwoCardOpenings::Forced
        }));
        let column = crate::mle::Mle::new(
            (0..1u64 << 12)
                .map(FieldElement::<Fp>::from)
                .collect::<Vec<_>>(),
        )
        .expect("a column");
        let store = super::upload_columns(&[&column]).expect("a store on card 0");
        let before = super::cross_card_declines();
        assert!(store.here().is_some(), "card 0 reads its own store");
        assert_eq!(super::cross_card_declines(), before);
        {
            let _role = enter_role(DeviceRole::Openings);
            assert!(
                store.here().is_none(),
                "the other backend reads card 0's store"
            );
        }
        assert_eq!(
            super::cross_card_declines(),
            before + 1,
            "and it is counted"
        );
        set_two_card_openings_for_test(None);
    }
}

/// Stores declined because the thread asking works for another backend than
/// the store's ([`ResidentColumns::here`]): 0 in every run that is right.
#[cfg(feature = "cuda")]
static CROSS_CARD_DECLINES: AtomicU64 = AtomicU64::new(0);

/// See [`ResidentColumns::here`]; 0 without a device build.
#[cfg(feature = "cuda")]
pub fn cross_card_declines() -> u64 {
    CROSS_CARD_DECLINES.load(Ordering::Relaxed)
}

#[cfg(not(feature = "cuda"))]
pub fn cross_card_declines() -> u64 {
    0
}

impl std::fmt::Debug for ResidentColumns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ResidentColumns")
    }
}

/// Puts every column of an epoch on the card, in the order given.
///
/// `None` when there is no device or it will not promise the room, and then
/// each caller uploads what it needs as before.
#[cfg(feature = "cuda")]
pub fn upload_columns<F>(columns: &[&crate::mle::Mle<F>]) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    upload_columns_on(columns, true, None)
}

/// [`upload_columns`] for a retired prepared stack's store, read by its revive
/// and its opening: a refusal is not counted as an argue device fallback
/// (`math_cuda::columns::DeviceColumns::upload_store`).
#[cfg(feature = "cuda")]
pub fn upload_store_columns<F>(columns: &[&crate::mle::Mle<F>]) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    upload_columns_on(columns, false, None)
}

/// [`upload_store_columns`] into a promise taken before (`room`, the
/// columns' bytes at least): the ledger cannot refuse it here. `None` (the
/// promise given back) when the room is short or the card fails the copy.
#[cfg(feature = "cuda")]
pub fn upload_store_columns_in<F>(
    columns: &[&crate::mle::Mle<F>],
    room: DeviceRoom,
) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    upload_columns_on(columns, false, Some(room))
}

#[cfg(not(feature = "cuda"))]
pub fn upload_store_columns_in<F>(
    _columns: &[&crate::mle::Mle<F>],
    _room: DeviceRoom,
) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    None
}

/// What [`upload_store_columns_narrow`]'s store cost on the host: the packed
/// bytes that crossed the bus, the seconds packing them took and the seconds
/// their upload and widen took.
#[derive(Clone, Copy, Debug, Default)]
pub struct NarrowStore {
    pub packed_bytes: u64,
    pub pack_secs: f64,
    pub upload_secs: f64,
}

/// A store's columns packed narrow on the host, a run of one height at a time
/// ([`pack_store`]): what [`upload_packed_store`] sends. A caller that sends
/// the same columns more than once (a retired prepared stack's commit, then
/// its opening) keeps it and packs once.
#[derive(Clone, Debug)]
pub struct PackedStore {
    runs: std::sync::Arc<Vec<crate::narrow::NarrowColumns>>,
    lens: Vec<usize>,
    pack_secs: f64,
}

impl PackedStore {
    /// The packed bytes that cross the bus.
    pub fn packed_bytes(&self) -> u64 {
        self.runs.iter().map(|p| p.data().len() as u64).sum()
    }

    /// The largest run's packed bytes, held on the card while it widens.
    pub fn staging_bytes(&self) -> u64 {
        self.runs
            .iter()
            .map(|p| p.data().len() as u64)
            .max()
            .unwrap_or(0)
    }

    /// The seconds the pack took.
    pub fn pack_secs(&self) -> f64 {
        self.pack_secs
    }

    /// Whether it packs columns of these heights, in this order: what a caller
    /// checks before sending it for them.
    pub fn fits<F: math::field::traits::IsField + 'static>(
        &self,
        columns: &[&crate::mle::Mle<F>],
    ) -> bool {
        self.lens.len() == columns.len()
            && self.lens.iter().zip(columns).all(|(&n, c)| n == c.len())
    }
}

/// `columns` packed for [`upload_packed_store`]: cut into runs of one height
/// ([`crate::narrow::store_runs`]), each packed on the host
/// ([`crate::narrow::NarrowColumns::pack_par`]). `None` unless `F` is
/// Goldilocks, or for no columns.
pub fn pack_store<F>(columns: &[&crate::mle::Mle<F>]) -> Option<PackedStore>
where
    F: math::field::traits::IsField + 'static,
{
    let evals: Vec<&[math::field::element::FieldElement<F>]> =
        columns.iter().map(|c| c.evals()).collect();
    pack_store_fields(&evals)
}

/// [`pack_store`] of columns held as field elements (a prepared stack's
/// before its commit makes them `Mle`s): the same bytes for the same words.
pub fn pack_store_fields<F>(
    columns: &[&[math::field::element::FieldElement<F>]],
) -> Option<PackedStore>
where
    F: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField;

    if std::any::TypeId::of::<F>() != std::any::TypeId::of::<GoldilocksField>()
        || columns.is_empty()
    {
        return None;
    }
    let t = std::time::Instant::now();
    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    let raw: Vec<&[u64]> = columns
        .iter()
        .map(|column| unsafe {
            core::slice::from_raw_parts(column.as_ptr() as *const u64, column.len())
        })
        .collect();
    let lens: Vec<usize> = raw.iter().map(|c| c.len()).collect();
    let runs = crate::narrow::store_runs(&lens, crate::narrow::STORE_RUN_CELLS)
        .into_iter()
        .map(|run| crate::narrow::NarrowColumns::pack_par(&raw[run]))
        .collect::<Option<_>>()?;
    Some(PackedStore {
        runs: std::sync::Arc::new(runs),
        lens,
        pack_secs: t.elapsed().as_secs_f64(),
    })
}

/// A packed store ([`pack_store`]) sent to the card and widened there into
/// the same words at the same spans, in the same order, as
/// [`upload_store_columns`] of its columns holds. A refusal is not an argue
/// device fallback. `None` without a card, under `LAMBDA_VM_NO_GPU_COLUMNS`,
/// or when the card refuses; the stamp's `pack_secs` is the packed store's.
#[cfg(feature = "cuda")]
pub fn upload_packed_store(packed: &PackedStore) -> Option<(ResidentColumns, NarrowStore)> {
    upload_packed_on(packed, None, false)
}

/// [`upload_packed_store`] with each run's bytes copied through the card's
/// double-buffered pinned staging instead of one pageable copy a run
/// (`math_cuda::columns::DeviceColumns::upload_store_tables_staged`). The
/// same store.
#[cfg(feature = "cuda")]
pub fn upload_packed_store_staged(packed: &PackedStore) -> Option<(ResidentColumns, NarrowStore)> {
    upload_packed_on(packed, None, true)
}

#[cfg(not(feature = "cuda"))]
pub fn upload_packed_store_staged(_packed: &PackedStore) -> Option<(ResidentColumns, NarrowStore)> {
    None
}

/// [`upload_packed_store`] into a promise taken before (`room`: the words and
/// the largest run's packed bytes at least, [`crate::narrow::store_staging_bound`]);
/// the staging's part goes back once the runs are up. `None` (the promise
/// given back) when the room is short or the card fails the upload.
#[cfg(feature = "cuda")]
pub fn upload_packed_store_in(
    packed: &PackedStore,
    room: DeviceRoom,
) -> Option<(ResidentColumns, NarrowStore)> {
    upload_packed_on(packed, Some(room), false)
}

#[cfg(not(feature = "cuda"))]
pub fn upload_packed_store_in(
    _packed: &PackedStore,
    _room: DeviceRoom,
) -> Option<(ResidentColumns, NarrowStore)> {
    None
}

#[cfg(feature = "cuda")]
fn upload_packed_on(
    packed: &PackedStore,
    prepaid: Option<DeviceRoom>,
    staged: bool,
) -> Option<(ResidentColumns, NarrowStore)> {
    use math_cuda::columns::TableUpload;

    if columns_disabled() {
        return None;
    }
    let t = std::time::Instant::now();
    let uploads: Vec<TableUpload<'_>> = packed
        .runs
        .iter()
        .map(|p| {
            TableUpload::Narrow(math_cuda::narrow::NarrowInput::new(
                p.data(),
                p.offsets(),
                p.widths(),
                p.rows(),
                p.cols(),
            ))
        })
        .collect();
    let store = match prepaid {
        None if staged => math_cuda::columns::DeviceColumns::upload_store_tables_staged(&uploads)?,
        None => math_cuda::columns::DeviceColumns::upload_store_tables(&uploads)?,
        Some(DeviceRoom(room)) => {
            math_cuda::columns::DeviceColumns::upload_store_tables_in(&uploads, room)?
        }
    };
    Some((
        ResidentColumns(store),
        NarrowStore {
            packed_bytes: packed.packed_bytes(),
            pack_secs: packed.pack_secs,
            upload_secs: t.elapsed().as_secs_f64(),
        },
    ))
}

#[cfg(not(feature = "cuda"))]
pub fn upload_packed_store(_packed: &PackedStore) -> Option<(ResidentColumns, NarrowStore)> {
    None
}

/// [`upload_store_columns`] across the bus at the bytes the words need:
/// [`pack_store`] then [`upload_packed_store`], so the store holds the same
/// words at the same spans, in the same order. A refusal is not an argue
/// device fallback, as for [`upload_store_columns`]. `None` where that is, or
/// a run does not pack.
pub fn upload_store_columns_narrow<F>(
    columns: &[&crate::mle::Mle<F>],
) -> Option<(ResidentColumns, NarrowStore)>
where
    F: math::field::traits::IsField + 'static,
{
    if !cfg!(feature = "cuda") || columns_disabled() {
        return None;
    }
    upload_packed_store(&pack_store(columns)?)
}

/// [`upload_store_columns_narrow`] into a promise taken before (as
/// [`upload_packed_store_in`]).
pub fn upload_store_columns_narrow_in<F>(
    columns: &[&crate::mle::Mle<F>],
    room: DeviceRoom,
) -> Option<(ResidentColumns, NarrowStore)>
where
    F: math::field::traits::IsField + 'static,
{
    if !cfg!(feature = "cuda") || columns_disabled() {
        return None;
    }
    upload_packed_store_in(&pack_store(columns)?, room)
}

/// Whether `LAMBDA_VM_NO_GPU_COLUMNS` keeps every column store off the card
/// (read once a process).
pub fn columns_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_COLUMNS"))
}

#[cfg(feature = "cuda")]
fn upload_columns_on<F>(
    columns: &[&crate::mle::Mle<F>],
    argue: bool,
    prepaid: Option<DeviceRoom>,
) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField;

    if std::any::TypeId::of::<F>() != std::any::TypeId::of::<GoldilocksField>() {
        return None;
    }
    if columns_disabled() {
        return None;
    }
    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    let raw: Vec<&[u64]> = columns
        .iter()
        .map(|column| unsafe {
            core::slice::from_raw_parts(column.evals().as_ptr() as *const u64, column.len())
        })
        .collect();
    match (argue, prepaid) {
        (true, _) => math_cuda::columns::DeviceColumns::upload(&raw).map(ResidentColumns),
        (false, None) => math_cuda::columns::DeviceColumns::upload_store(&raw).map(ResidentColumns),
        (false, Some(DeviceRoom(room))) => {
            math_cuda::columns::DeviceColumns::upload_store_in(&raw, room).map(ResidentColumns)
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub fn upload_columns<F>(_columns: &[&crate::mle::Mle<F>]) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    None
}

#[cfg(not(feature = "cuda"))]
pub fn upload_store_columns<F>(_columns: &[&crate::mle::Mle<F>]) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    None
}

/// Openings whose message was staged from host columns (no store held them on
/// the card), this process: what a test reads to see that an opening took the
/// store it was handed. Zero without a device.
pub fn openings_staged_from_host() -> u64 {
    OPEN_STAGED_FROM_HOST.load(Ordering::Relaxed)
}

static OPEN_STAGED_FROM_HOST: AtomicU64 = AtomicU64::new(0);

/// A table's columns as they go to the card: field elements, packed narrow
/// ([`crate::narrow::NarrowColumns`]) and widened there, or the records the
/// rows come from ([`crate::records`]) and filled there.
#[derive(Clone, Copy)]
pub enum TableColumns<'a, F: math::field::traits::IsField> {
    Wide(&'a [crate::mle::Mle<F>]),
    Narrow(&'a crate::narrow::NarrowColumns),
    Records(&'a crate::records::Records),
}

/// A table's records as the card's fill reads them, before they go up: the
/// fill, and a CPU table's DECODE rows on the card ([`records_input`] borrows
/// both).
#[cfg(feature = "cuda")]
struct RecordsUp<'a> {
    rows: usize,
    cols: usize,
    fill: crate::records::RecordsFill<'a>,
    decode: Option<std::sync::Arc<math_cuda::fill::CardDecode>>,
    /// A CPU table's records, shared: what the card-rows cache keeps alive
    /// while it holds their logs (`math_cuda::card_rows`).
    hold: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    logs: Vec<&'a [math_cuda::fill::LogC]>,
    /// A CPU table's side records (the in-row register format's), as the
    /// card's struct; empty without them.
    sides: Vec<&'a [math_cuda::fill::CpuSideC]>,
    shifts: Vec<&'a [math_cuda::fill::ShiftOpC]>,
}

#[cfg(feature = "cuda")]
impl<'a> RecordsUp<'a> {
    /// `records`' pieces as the card's structs; `None` when a CPU table's
    /// DECODE rows cannot go up.
    fn of(records: &'a crate::records::Records) -> Option<Self> {
        use crate::records::{CpuLog, CpuSide, RecordsFill, ShiftOp};
        use math_cuda::fill::{CpuSideC, LogC, ShiftOpC};
        const _: () = {
            use std::mem::{align_of, offset_of, size_of};
            assert!(size_of::<CpuSide>() == size_of::<CpuSideC>());
            assert!(align_of::<CpuSide>() == align_of::<CpuSideC>());
            assert!(offset_of!(CpuSide, old_rd) == offset_of!(CpuSideC, old_rd));
            assert!(size_of::<CpuLog>() == size_of::<LogC>());
            assert!(align_of::<CpuLog>() == align_of::<LogC>());
            assert!(offset_of!(CpuLog, src2_val) == offset_of!(LogC, src2_val));
            assert!(offset_of!(CpuLog, dst_val) == offset_of!(LogC, dst_val));
            assert!(size_of::<ShiftOp>() == size_of::<ShiftOpC>());
            assert!(align_of::<ShiftOp>() == align_of::<ShiftOpC>());
            assert!(offset_of!(ShiftOp, in_halves) == offset_of!(ShiftOpC, in_halves));
            assert!(offset_of!(ShiftOp, shift) == offset_of!(ShiftOpC, shift));
            assert!(offset_of!(ShiftOp, signed) == offset_of!(ShiftOpC, is_signed));
            assert!(offset_of!(ShiftOp, word_instr) == offset_of!(ShiftOpC, word_instr));
        };
        /// `pieces` read as the card's struct `C`.
        ///
        /// SAFETY (the callers'): `R` and `C` are `#[repr(C)]` with the same
        /// fields in the same order (asserted above), so the same size,
        /// alignment and offsets.
        unsafe fn cast<'p, R, C>(pieces: &[&'p [R]]) -> Vec<&'p [C]> {
            pieces
                .iter()
                .map(|p| unsafe { core::slice::from_raw_parts(p.as_ptr() as *const C, p.len()) })
                .collect()
        }
        let fill = records.fill();
        let mut up = Self {
            rows: records.rows(),
            cols: records.cols(),
            fill: RecordsFill::KeccakRnd { ops: &[], skip: 0 },
            decode: None,
            hold: None,
            logs: Vec::new(),
            sides: Vec::new(),
            shifts: Vec::new(),
        };
        match &fill {
            RecordsFill::KeccakRnd { .. }
            | RecordsFill::B3lRound { .. }
            | RecordsFill::B2lRound { .. }
            | RecordsFill::B2lSpread { .. }
            | RecordsFill::LfmChip { .. } => {}
            RecordsFill::Cpu {
                logs,
                sides,
                decode,
                ..
            } => {
                up.decode = Some(decode.on_card()?);
                up.hold = Some(std::sync::Arc::new(records.clone()));
                // SAFETY: five `u64`s in the same order (asserted above).
                up.logs = unsafe { cast::<CpuLog, LogC>(logs) };
                // SAFETY: five `u32`s in the same order (asserted above).
                up.sides = unsafe { cast::<CpuSide, CpuSideC>(sides) };
            }
            // SAFETY: the same fields in the same order (asserted above).
            RecordsFill::Shift { ops } => up.shifts = unsafe { cast::<ShiftOp, ShiftOpC>(ops) },
        }
        up.fill = fill;
        Some(up)
    }
}

/// A table's records as the card's fill takes them; `None` where the card
/// fills no table of that shape.
/// `LAMBDA_VM_CARD_ROWS` (the card-built rows): `Some` with the block's report line
/// unless the knob is `off` (unset is `words`); `None` without the card.
pub fn card_rows_report() -> Option<String> {
    #[cfg(feature = "cuda")]
    {
        (math_cuda::card_rows::mode() != math_cuda::card_rows::Mode::Off)
            .then(math_cuda::card_rows::report_line)
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// The most the backend's ledger has promised at once in this process
/// (`math_cuda::device::reserved_high_water`); `None` without the card.
pub fn card_reserved_peak() -> Option<u64> {
    #[cfg(feature = "cuda")]
    {
        Some(math_cuda::device::reserved_high_water())
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// `LAMBDA_VM_CARD_ROWS`'s refusal: an error naming the values it takes for
/// any word it does not take (a stale `derive`, `1` or `registers` among
/// them), for a block prove to refuse on before it uploads. A build without
/// the card does not read the word.
pub fn card_rows_refusal() -> Result<(), String> {
    #[cfg(feature = "cuda")]
    {
        math_cuda::card_rows::setting().map(|_| ())
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(())
    }
}

/// [`card_rows_refusal`] of a given word (`None`: unset), for a test.
#[cfg(feature = "cuda")]
pub fn card_rows_refusal_of(word: Option<&str>) -> Result<(), String> {
    math_cuda::card_rows::Mode::parse(word).map(|_| ())
}

/// A block's prove starts: the card-rows cache emptied, its counters zeroed,
/// and CPU logs kept from here to [`card_rows_end`]. Nothing without the card.
pub fn card_rows_begin() {
    #[cfg(feature = "cuda")]
    math_cuda::card_rows::begin();
}

/// A block's prove ended: nothing more kept, the cache emptied.
pub fn card_rows_end() {
    #[cfg(feature = "cuda")]
    math_cuda::card_rows::end();
}

#[cfg(feature = "cuda")]
fn records_input<'a>(up: &'a RecordsUp<'a>) -> Option<math_cuda::fill::RecordsInput<'a>> {
    use crate::records::{KeccakRndOp, RecordsFill};
    use math_cuda::fill::{KeccakOpInC, RecordsInput};
    const _: () = {
        assert!(std::mem::size_of::<KeccakRndOp>() == std::mem::size_of::<KeccakOpInC>());
        assert!(std::mem::align_of::<KeccakRndOp>() == std::mem::align_of::<KeccakOpInC>());
        assert!(
            std::mem::offset_of!(KeccakRndOp, input) == std::mem::offset_of!(KeccakOpInC, input)
        );
    };
    let input = match &up.fill {
        RecordsFill::KeccakRnd { ops, skip } => RecordsInput::KeccakRnd {
            // SAFETY: both are `#[repr(C)]` with the same fields in the same
            // order (a timestamp, then 25 lanes, all `u64`), so the same size,
            // alignment and offsets (asserted above).
            ops: unsafe {
                core::slice::from_raw_parts(ops.as_ptr() as *const KeccakOpInC, ops.len())
            },
            skip: *skip,
            rows: up.rows,
        },
        // The CPU table writes its own timestamps: the first cycle is the
        // records' (their digest and host fill), not the card's.
        RecordsFill::Cpu { first_cycle, .. } => RecordsInput::Cpu {
            logs: &up.logs,
            sides: &up.sides,
            decode: up.decode.as_ref()?,
            first_cycle: *first_cycle,
            hold: up.hold.as_ref(),
            rows: up.rows,
        },
        RecordsFill::Shift { .. } => RecordsInput::Shift {
            records: &up.shifts,
            rows: up.rows,
        },
        RecordsFill::B3lRound { ops, skip } => {
            use crate::records::B3lRoundOp;
            use math_cuda::fill::B3lOpC;
            const _: () = {
                assert!(std::mem::size_of::<B3lRoundOp>() == std::mem::size_of::<B3lOpC>());
                assert!(std::mem::align_of::<B3lRoundOp>() == std::mem::align_of::<B3lOpC>());
                assert!(std::mem::offset_of!(B3lRoundOp, tag) == std::mem::offset_of!(B3lOpC, tag));
                assert!(
                    std::mem::offset_of!(B3lRoundOp, block_len)
                        == std::mem::offset_of!(B3lOpC, block_len)
                );
            };
            RecordsInput::B3lRound {
                // SAFETY: both are `#[repr(C)]` with the same fields in the
                // same order (asserted above), so the same size, alignment and
                // offsets.
                ops: unsafe {
                    core::slice::from_raw_parts(ops.as_ptr() as *const B3lOpC, ops.len())
                },
                skip: *skip,
                rows: up.rows,
            }
        }
        RecordsFill::B2lRound { ops, skip } => RecordsInput::B2lRound {
            ops: b2l_ops(ops),
            skip: *skip,
            rows: up.rows,
        },
        RecordsFill::B2lSpread { ops } => RecordsInput::B2lSpread {
            ops: b2l_ops(ops),
            rows: up.rows,
        },
        RecordsFill::LfmChip {
            prefix,
            values,
            kind,
            real,
        } => {
            use crate::records::LfmValues;
            use math_cuda::fill::LfmValues as Card;
            const _: () =
                assert!(LfmValues::BITS_COLUMNS == math_cuda::fill::LFM_BITDEC_VALUE_COLUMNS);
            RecordsInput::LfmChip {
                prefix: math_cuda::narrow::NarrowInput::new(
                    prefix.data(),
                    prefix.offsets(),
                    prefix.widths(),
                    prefix.rows(),
                    prefix.cols(),
                ),
                values,
                kind: match kind {
                    LfmValues::Words(n) => Card::Words(*n),
                    LfmValues::Bits => Card::Bits,
                    LfmValues::Zeros(n) => Card::Zeros(*n),
                },
                real: *real,
                rows: up.rows,
            }
        }
    };
    // A KECCAK_RND table's records are ops, 24 rows each, cut at `skip`
    // (the lean rounds' alike); B2L_SPREAD's are every op, its rows 2^17.
    let fits = input.cols() == up.cols
        && match input {
            RecordsInput::B2lSpread { rows, .. } => rows == math_cuda::fill::B2L_SPREAD_ROWS,
            RecordsInput::KeccakRnd { .. }
            | RecordsInput::B3lRound { .. }
            | RecordsInput::B2lRound { .. } => true,
            _ => up.fill.len() <= up.rows,
        };
    fits.then_some(input)
}

/// B2L's ops as the card's fill takes them.
#[cfg(feature = "cuda")]
fn b2l_ops(ops: &[crate::records::B2lRoundOp]) -> &[math_cuda::fill::B2lOpC] {
    use crate::records::B2lRoundOp;
    use math_cuda::fill::B2lOpC;
    const _: () = {
        assert!(std::mem::size_of::<B2lRoundOp>() == std::mem::size_of::<B2lOpC>());
        assert!(std::mem::align_of::<B2lRoundOp>() == std::mem::align_of::<B2lOpC>());
        assert!(std::mem::offset_of!(B2lRoundOp, m) == std::mem::offset_of!(B2lOpC, m));
        assert!(std::mem::offset_of!(B2lRoundOp, t) == std::mem::offset_of!(B2lOpC, t));
        assert!(std::mem::offset_of!(B2lRoundOp, last) == std::mem::offset_of!(B2lOpC, last));
        assert!(std::mem::offset_of!(B2lRoundOp, tag) == std::mem::offset_of!(B2lOpC, tag));
    };
    // SAFETY: both are `#[repr(C)]` with the same fields in the same order
    // (asserted above), so the same size, alignment and offsets.
    unsafe { core::slice::from_raw_parts(ops.as_ptr() as *const B2lOpC, ops.len()) }
}

/// [`upload_columns`] of whole tables, each as it is held: a narrow one crosses
/// the bus at its packed bytes and is widened on the card into the run its
/// columns take, and one held as records crosses it at its records' bytes and
/// is filled there from them, so the store holds the same words at the same
/// places as if its field elements had been uploaded. `None` (the card
/// declines, and every reader takes the host's columns) also when a table's
/// records are not a table the card fills, or its fill refused them.
#[cfg(feature = "cuda")]
pub fn upload_tables<F>(tables: &[TableColumns<'_, F>]) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField;
    use math_cuda::columns::TableUpload;

    if std::any::TypeId::of::<F>() != std::any::TypeId::of::<GoldilocksField>() {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_COLUMNS")) {
        return None;
    }
    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    let wide: Vec<Vec<&[u64]>> = tables
        .iter()
        .map(|table| match table {
            TableColumns::Wide(columns) => columns
                .iter()
                .map(|column| unsafe {
                    core::slice::from_raw_parts(column.evals().as_ptr() as *const u64, column.len())
                })
                .collect(),
            TableColumns::Narrow(_) | TableColumns::Records(_) => Vec::new(),
        })
        .collect();
    let ups: Vec<Option<RecordsUp<'_>>> = tables
        .iter()
        .map(|table| match table {
            TableColumns::Records(records) => RecordsUp::of(records).map(Some),
            TableColumns::Wide(_) | TableColumns::Narrow(_) => Some(None),
        })
        .collect::<Option<_>>()?;
    let uploads: Vec<TableUpload<'_>> = tables
        .iter()
        .zip(&wide)
        .zip(&ups)
        .map(|((table, raw), up)| {
            Some(match (table, up) {
                (TableColumns::Wide(_), _) => TableUpload::Wide(raw),
                (TableColumns::Narrow(packed), _) => {
                    TableUpload::Narrow(math_cuda::narrow::NarrowInput::new(
                        packed.data(),
                        packed.offsets(),
                        packed.widths(),
                        packed.rows(),
                        packed.cols(),
                    ))
                }
                (TableColumns::Records(_), up) => {
                    TableUpload::Records(records_input(up.as_ref()?)?)
                }
            })
        })
        .collect::<Option<_>>()?;
    let store = math_cuda::columns::DeviceColumns::upload_tables(&uploads)?;
    crate::records::note_card_fills(
        tables
            .iter()
            .filter(|t| matches!(t, TableColumns::Records(_)))
            .count(),
    );
    Some(ResidentColumns(store))
}

/// A small store of `columns` of `store` (copied on the card) followed by
/// `extra` columns from the host ([`math_cuda::columns::DeviceColumns::gather`]).
/// `None` when the card will not promise it.
#[cfg(feature = "cuda")]
pub fn gather_resident(
    store: &ResidentColumns,
    columns: &[usize],
    extra: &[&[u64]],
) -> Option<ResidentColumns> {
    store.here()?;
    math_cuda::device::backend().ok()?;
    math_cuda::columns::DeviceColumns::gather(&store.0, columns, extra).map(ResidentColumns)
}

#[cfg(not(feature = "cuda"))]
pub fn gather_resident(
    _store: &ResidentColumns,
    _columns: &[usize],
    _extra: &[&[u64]],
) -> Option<ResidentColumns> {
    None
}

#[cfg(not(feature = "cuda"))]
pub fn upload_tables<F>(_tables: &[TableColumns<'_, F>]) -> Option<ResidentColumns>
where
    F: math::field::traits::IsField + 'static,
{
    None
}

/// What the default upload of `tables` stages on the card beside their
/// store: every packed table's bytes and every table's records, summed (the
/// words / order path holds them all at once; a records cache hit stages
/// less). Wide columns stage nothing.
pub fn upload_staging<F: math::field::traits::IsField>(tables: &[TableColumns<'_, F>]) -> u64 {
    tables
        .iter()
        .map(|table| match table {
            TableColumns::Wide(_) => 0,
            TableColumns::Narrow(packed) => packed.data().len() as u64,
            TableColumns::Records(records) => records.bytes() as u64,
        })
        .fold(0u64, u64::saturating_add)
}

/// The run of `width` columns from `first` in `store`, packed narrow on the
/// card ([`crate::narrow::NarrowColumns`]); only the packed bytes come back.
/// `None` when the card cannot (they are not a run, too many words for one
/// launch, or a device error) — the table then stays as it is held.
#[cfg(feature = "cuda")]
pub fn pack_resident(
    store: &ResidentColumns,
    first: usize,
    width: usize,
) -> Option<crate::narrow::NarrowColumns> {
    store.here()?;
    if width == 0 || first >= store.0.num_columns() {
        return None;
    }
    let rows = store.0.span(first).1;
    let (widths, data) = store.0.pack_run(first, width).ok()??;
    crate::narrow::NarrowColumns::from_parts(rows, widths, data)
}

#[cfg(not(feature = "cuda"))]
pub fn pack_resident(
    store: &ResidentColumns,
    _first: usize,
    _width: usize,
) -> Option<crate::narrow::NarrowColumns> {
    match store.0 {}
}

/// `f` over where a table's columns are, for the entry points that take
/// either: the card's run when it holds one, or else the host's columns —
/// widened for this if they are held narrow, which only a table the card does
/// not hold pays. `None` when the host's are not one height. `F` must be
/// Goldilocks (the callers check).
#[cfg(feature = "cuda")]
fn with_columns_at<F, C, R>(
    resident: Option<(&ResidentColumns, usize)>,
    columns: &C,
    f: impl FnOnce(math_cuda::columns::Columns<'_>) -> R,
) -> Option<R>
where
    F: math::field::traits::IsField + 'static,
    C: crate::narrow::HostColumns<F> + ?Sized,
{
    let resident = resident.filter(|(store, _)| store.here().is_some());
    let width = columns.width();
    if let Some((store, first)) = resident
        && store.0.is_run(first, width)
    {
        return Some(f(math_cuda::columns::Columns::Device {
            store: &store.0,
            first,
            width,
        }));
    }
    columns.rows()?;
    let host = columns.host();
    // SAFETY: `F == GoldilocksField` (the callers check), a transparent
    // wrapper over one `u64` per element.
    let raw: Vec<&[u64]> = host
        .iter()
        .map(|column| unsafe {
            core::slice::from_raw_parts(column.evals().as_ptr() as *const u64, column.len())
        })
        .collect();
    Some(f(math_cuda::columns::Columns::Host(&raw)))
}

/// A table's factors, uploaded once for everything that walks them.
#[cfg(feature = "cuda")]
pub struct DeviceFactors(math_cuda::sumcheck::DeviceFactors);

#[cfg(feature = "cuda")]
impl std::fmt::Debug for DeviceFactors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceFactors")
            .field("factors", &self.0.width())
            .field("cells", &self.0.len())
            .finish()
    }
}

#[cfg(feature = "cuda")]
impl DeviceFactors {
    /// The card's handle, for the fused rounds (`gpu_fused`).
    pub(crate) fn inner(&self) -> &math_cuda::sumcheck::DeviceFactors {
        &self.0
    }

    /// The factors held.
    pub fn width(&self) -> usize {
        self.0.width()
    }

    /// The cube they span.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Factors a build declined to upload. Never constructed.
#[cfg(not(feature = "cuda"))]
#[derive(Debug)]
pub struct DeviceFactors(std::convert::Infallible);

/// A table's factors as its base columns on the card, with no lift
/// (`gpu::argue_no_lift`): the fused zerocheck's rounds 0 and 1 read
/// a committed factor where the epoch's columns reside, and a public one from a
/// base copy. Keeps the columns alive for as long as it lives.
#[cfg(feature = "cuda")]
pub struct ColumnFactors {
    inner: math_cuda::sumcheck::ColumnFactors,
    _columns: std::sync::Arc<ResidentColumns>,
}

#[cfg(feature = "cuda")]
impl ColumnFactors {
    pub(crate) fn view(&self) -> math_cuda::sumcheck::FactorView<'_> {
        self.inner.view()
    }
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for ColumnFactors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColumnFactors").finish()
    }
}

/// Column factors a build cannot make. Never constructed.
#[cfg(not(feature = "cuda"))]
#[derive(Debug)]
pub struct ColumnFactors(std::convert::Infallible);

/// The table's factors as [`ColumnFactors`], or `None` — then the caller lifts
/// them as today. `None` unless every committed factor reads its column
/// unshifted from a resident run (a cyclic shift is not an address), every
/// public table is base-valued, and the device would take the lifted factors.
#[cfg(feature = "cuda")]
pub fn column_factors<F, E>(
    width: usize,
    rows: usize,
    kinds: &[crate::constraint_argument::FactorKind],
    public: &[crate::mle::Mle<E>],
    resident: Option<(std::sync::Arc<ResidentColumns>, usize)>,
) -> Option<ColumnFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<E>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    let (store, first) = resident?;
    if width == 0
        || kinds.is_empty()
        || !worth_the_device(kinds.len(), rows)
        || !store.0.is_run(first, width)
    {
        return None;
    }
    // A public table's base values, when nothing sits above them.
    let mut public_base: Vec<Vec<u64>> = Vec::new();
    for table in public {
        let mut base = Vec::with_capacity(rows);
        for value in table.evals() {
            let limbs = extension_raw(value)?;
            let lo = limbs[0];
            let canonical = extension_raw(&math::field::element::FieldElement::<E>::from(lo))?;
            if limbs != canonical {
                return None;
            }
            base.push(lo);
        }
        public_base.push(base);
    }
    let mut slots = Vec::with_capacity(kinds.len());
    let mut next_public = 0usize;
    for kind in kinds {
        match kind.source() {
            Some(source) if source.offset % rows == 0 && source.column < width => {
                slots.push(math_cuda::sumcheck::ColumnSlot::Column(source.column));
            }
            Some(_) => return None,
            None => {
                slots.push(math_cuda::sumcheck::ColumnSlot::Public(
                    public_base.get(next_public)?,
                ));
                next_public += 1;
            }
        }
    }
    let inner = {
        let run = store.0.view(first, width);
        math_cuda::sumcheck::ColumnFactors::new(&run, rows, &slots).ok()?
    };
    COLUMN_FACTOR_TABLES.fetch_add(1, Ordering::Relaxed);
    crate::whir_split::bump(&crate::whir_split::NO_LIFT);
    Some(ColumnFactors {
        inner,
        _columns: store,
    })
}

#[cfg(not(feature = "cuda"))]
pub fn column_factors<F, E>(
    _width: usize,
    _rows: usize,
    _kinds: &[crate::constraint_argument::FactorKind],
    _public: &[crate::mle::Mle<E>],
    _resident: Option<(std::sync::Arc<ResidentColumns>, usize)>,
) -> Option<ColumnFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    None
}

/// A table's factors, built on the device out of its base columns.
///
/// A committed factor is a column read at a frame-step offset and lifted, so
/// the columns are a third of what the factors are and the lift is a gather.
/// Building them there rather than here sends the trace instead of its lift —
/// on a real proof that is most of what crosses the bus — and the host never
/// holds the extension copy at all.
#[cfg(feature = "cuda")]
pub fn upload_factors_from_columns<F, E, C>(
    columns: &C,
    kinds: &[crate::constraint_argument::FactorKind],
    public: &[crate::mle::Mle<E>],
    resident: Option<(&ResidentColumns, usize)>,
) -> Option<DeviceFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
    C: crate::narrow::HostColumns<F> + ?Sized,
{
    let resident = resident.filter(|(store, _)| store.here().is_some());
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<E>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    let (Some(rows), width) = (columns.rows(), columns.width()) else {
        return None;
    };
    if width == 0 || kinds.is_empty() || !worth_the_device(kinds.len(), rows) {
        return None;
    }
    if public.iter().any(|table| table.len() != rows) {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_FACTORS")) {
        return None;
    }
    // Three u64 per committed factor — where its column starts in the
    // concatenated columns, its shift, and the slot it fills — and the public
    // tables paired with theirs.
    let mut plan = Vec::with_capacity(kinds.len() * 3);
    let mut public_slots = Vec::new();
    let mut next_public = 0usize;
    for (slot, kind) in kinds.iter().enumerate() {
        match kind.source() {
            Some(source) => {
                if source.column >= width {
                    return None;
                }
                plan.push((source.column * rows) as u64);
                plan.push((source.offset % rows) as u64);
                plan.push(slot as u64);
            }
            None => {
                public_slots.push((slot, public.get(next_public)?));
                next_public += 1;
            }
        }
    }
    if next_public != public.len() {
        return None;
    }

    // SAFETY: `E == DeviceExtension`, wrapping its limbs transparently — three `u64` per
    // element.
    let raw_public: Vec<(usize, &[u64])> = public_slots
        .iter()
        .map(|(slot, table)| {
            (*slot, unsafe {
                core::slice::from_raw_parts(
                    table.evals().as_ptr() as *const u64,
                    table.len() * EXT_DEGREE,
                )
            })
        })
        .collect();

    let uploaded = with_columns_at(resident, columns, |at| {
        math_cuda::sumcheck::DeviceFactors::from_columns(at, &plan, &raw_public, rows, kinds.len())
            .ok()
    })
    .flatten()?;
    FACTOR_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(DeviceFactors(uploaded))
}

#[cfg(not(feature = "cuda"))]
pub fn upload_factors_from_columns<F, E, C>(
    _columns: &C,
    _kinds: &[crate::constraint_argument::FactorKind],
    _public: &[crate::mle::Mle<E>],
    _resident: Option<(&ResidentColumns, usize)>,
) -> Option<DeviceFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
    C: crate::narrow::HostColumns<F> + ?Sized,
{
    None
}

/// The fraction tree's input layer, written by the device from the factors it
/// already holds.
///
/// Each interaction contributes a `p` and a `q` slab of `rows`, in the order
/// [`logup::input_layer`](crate::logup::input_layer) lays them out.
///
/// `padding` says whether the slots the interaction count is rounded up to are
/// written as the `0/1` they are. They are, for the layer that answers its own
/// sumcheck; they are not for the one that is only folded once, where they are
/// half the memory of the widest precompiles and the fold reads them as
/// constants instead.
#[cfg(feature = "cuda")]
fn write_input_layer<E>(
    factors: &DeviceFactors,
    numerators: &[crate::program::Program<E>],
    denominators: &[crate::program::Program<E>],
    padding: bool,
) -> Option<math_cuda::gkr::Halves>
where
    E: math::field::traits::IsField + 'static,
{
    use math::field::element::FieldElement;

    let rows = factors.0.len();
    let slots = numerators.len().next_power_of_two();
    let cells = if padding {
        slots * rows
    } else {
        numerators.len() * rows
    };
    let stream = factors.0.stream().clone();
    let mut p = math_cuda::device::alloc_zeros_or_trim::<u64>(&stream, cells * EXT_DEGREE).ok()?;
    let mut q = math_cuda::device::alloc_zeros_or_trim::<u64>(&stream, cells * EXT_DEGREE).ok()?;

    for (i, (numerator, denominator)) in numerators.iter().zip(denominators).enumerate() {
        for (program, out) in [(numerator, &mut p), (denominator, &mut q)] {
            let t = crate::whir_split::tick();
            let lowered = lower(program)?;
            crate::whir_split::add_tick(&crate::whir_split::TREE_LOWER, t);
            factors
                .0
                .map_program(
                    &lowered.nodes,
                    &lowered.consts,
                    lowered.num_slots,
                    lowered.root_slot,
                    out,
                    i * rows,
                )
                .ok()?;
        }
    }
    if padding {
        // The padding interactions: numerator zero (already), denominator one.
        let one = extension_raw(&FieldElement::<E>::one())?;
        let tail = (slots - numerators.len()) * rows;
        math_cuda::sumcheck::fill_ext3(&stream, &mut q, numerators.len() * rows, tail, &one)
            .ok()?;
    }
    Some((p, q))
}

/// The tree over that input layer, built without carrying the padding.
///
/// The layer is folded once and let go; when its own sumcheck comes — last,
/// with every level above it spent — it is written again, padding and all.
/// Writing it twice costs one pass of the interactions' programs; carrying it
/// costs the memory that decides whether the widest precompiles get a device
/// at all.
#[cfg(feature = "cuda")]
pub fn input_layer_tree<E>(
    factors: std::sync::Arc<DeviceFactors>,
    numerators: Vec<crate::program::Program<E>>,
    denominators: Vec<crate::program::Program<E>>,
) -> Option<DeviceTree>
where
    E: math::field::traits::IsField + 'static,
{
    let rows = factors.0.len();
    let interactions = numerators.len();
    let stream = factors.0.stream().clone();
    input_layer_tree_impl(
        stream,
        rows,
        interactions,
        lifted_writer(factors, numerators, denominators),
        None,
        Build::Eager,
    )
}

/// Writes a tree's input layer, padded to a power of two or not — the call a
/// tree makes at its build and, when it gave the layer back, for its last
/// sumcheck.
#[cfg(feature = "cuda")]
type InputWriter = std::sync::Arc<dyn Fn(bool) -> Option<math_cuda::gkr::Halves> + Send + Sync>;

/// A writer that also makes the two tree levels above the layer
/// (`math_cuda::gkr::input_fold2_from_columns`), for the tree's first build.
#[cfg(feature = "cuda")]
type TopWriter = std::sync::Arc<
    dyn Fn(bool) -> Option<(math_cuda::gkr::Halves, math_cuda::gkr::TopLevels)> + Send + Sync,
>;

/// The writer that runs each interaction's two programs over the lifted
/// factors (`write_input_layer`).
#[cfg(feature = "cuda")]
fn lifted_writer<E>(
    factors: std::sync::Arc<DeviceFactors>,
    numerators: Vec<crate::program::Program<E>>,
    denominators: Vec<crate::program::Program<E>>,
) -> InputWriter
where
    E: math::field::traits::IsField + 'static,
{
    std::sync::Arc::new(move |padding| {
        write_input_layer(&factors, &numerators, &denominators, padding)
    })
}

/// The tree over a table's input layer written straight from its base
/// columns (`gpu::argue_gkr_input`): one launch writes
/// every interaction's two sides from the epoch's resident columns, where
/// [`input_layer_tree`] runs two programs an interaction over the lifted
/// factors. The same cells, so the same tree, output and GKR proof.
///
/// `plan` is [`crate::logup::input_plan`]'s, over the table's run of `width`
/// columns from `first`. `None` when that run is not resident or the card
/// declines, before anything is written.
#[cfg(feature = "cuda")]
pub fn input_layer_tree_from_columns(
    resident: std::sync::Arc<ResidentColumns>,
    first: usize,
    width: usize,
    rows: usize,
    plan: &crate::logup::InputPlan,
) -> Option<DeviceTree> {
    tree_from_columns(resident, first, width, rows, plan, Build::Eager)
}

/// [`input_layer_tree_from_columns`] with the output fraction left unread, so
/// its kernels stay queued and the next tree's go in behind them
/// (`LAMBDA_VM_ARGUE_ROUND_SLOT`: a bin's trees without a wait each). The
/// output is read at the consume site, [`DeviceTree::output`]. A refusal
/// returns before a tree is queued, so the batched caller can retry it.
#[cfg(feature = "cuda")]
pub fn input_layer_tree_from_columns_deferred(
    resident: std::sync::Arc<ResidentColumns>,
    first: usize,
    width: usize,
    rows: usize,
    plan: &crate::logup::InputPlan,
) -> Option<DeviceTree> {
    tree_from_columns(resident, first, width, rows, plan, Build::Deferred)
}

#[cfg(feature = "cuda")]
fn tree_from_columns(
    resident: std::sync::Arc<ResidentColumns>,
    first: usize,
    width: usize,
    rows: usize,
    plan: &crate::logup::InputPlan,
    build: Build,
) -> Option<DeviceTree> {
    if !resident.0.is_run(first, width) || plan.interactions() == 0 {
        return None;
    }
    let be = math_cuda::device::backend().ok()?;
    let stream = be.next_stream();
    let uploaded = std::sync::Arc::new(
        math_cuda::gkr::InputPlan::upload(
            &stream,
            &plan.side_start,
            &plan.terms,
            &plan.coeffs,
            &plan.constants,
        )
        .ok()?,
    );
    let interactions = plan.interactions();
    let writer_stream = stream.clone();
    let (write_resident, write_plan) = (resident.clone(), uploaded.clone());
    let write: InputWriter = std::sync::Arc::new(move |padding| {
        let view = write_resident.0.view(first, width);
        math_cuda::gkr::input_from_columns(&writer_stream, &view, rows, &write_plan, padding).ok()
    });
    // The first build's writer also makes the two levels above the layer
    // (`math_cuda::gkr::fused_input`); a rebuild writes the layer alone.
    let cube = interactions.next_power_of_two() * rows;
    let write_top: Option<TopWriter> =
        (math_cuda::gkr::fused_input::enabled() && cube >= 4).then(|| {
            let top_stream = stream.clone();
            let top: TopWriter = std::sync::Arc::new(move |padding| {
                let view = resident.0.view(first, width);
                math_cuda::gkr::input_fold2_from_columns(
                    &top_stream,
                    &view,
                    rows,
                    &uploaded,
                    padding,
                )
                .ok()
            });
            top
        });
    let tree = input_layer_tree_impl(stream, rows, interactions, write, write_top, build)?;
    INPUT_COLUMNS_TREES.fetch_add(1, Ordering::Relaxed);
    crate::whir_split::bump(&crate::whir_split::TREE_FROM_COLUMNS);
    Some(tree)
}

/// The prefetch sibling of [`input_layer_tree`]: builds the tree WITHOUT
/// reading its output fraction, so its fold kernels stay in flight and overlap
/// the caller's argue instead of being waited on here. The output is read at
/// the consume site (`DeviceTree::output`), by which time the kernels have run.
///
/// `None` unless a second tree fits WITHOUT evicting the round-2 retained
/// layers: prefetch is subordinate to argue and to retention, never displacing
/// either. The headroom is the budget's free bytes (`vram_budget_bytes` less
/// what is already reserved, which INCLUDES retention), checked against the
/// carry peak so the build's own reservations then never need to evict.
#[cfg(feature = "cuda")]
pub fn input_layer_tree_deferred<E>(
    factors: std::sync::Arc<DeviceFactors>,
    numerators: Vec<crate::program::Program<E>>,
    denominators: Vec<crate::program::Program<E>>,
) -> Option<DeviceTree>
where
    E: math::field::traits::IsField + 'static,
{
    let rows = factors.0.len();
    let slots = numerators.len().next_power_of_two();
    let full = slots * rows;
    // The carry peak — also what `from_device` reserves internally — so a pass
    // here means none of the build's reservations displaces anything.
    let need = carry_bytes(full);
    let be = math_cuda::device::backend().ok()?;
    if be.vram_budget_bytes().saturating_sub(be.reserved_bytes()) < need {
        return None;
    }
    let interactions = numerators.len();
    let stream = factors.0.stream().clone();
    input_layer_tree_impl(
        stream,
        rows,
        interactions,
        lifted_writer(factors, numerators, denominators),
        None,
        Build::Prefetch,
    )
}

/// Report a tree admission refusal. A batched attempt can still retry and
/// defers counting and reporting until its host fallback. Other callers
/// count the refusal here, together with the argue-side device fallbacks.
#[cfg(feature = "cuda")]
fn note_gkr_tree_refusal(bytes: u64, cells: usize) {
    if BATCHED_TREE_REFUSAL.with(|slot| {
        if slot.get().is_none() {
            return false;
        }
        slot.set(Some(bytes));
        true
    }) {
        return;
    }
    let count = count_gkr_tree_refusal();
    eprintln!(
        "[gkr] tree promise REFUSED: {} MiB for {cells} cells, {} — the host builds this \
         table's factors and tree; gkr tree refusals {count}",
        bytes >> 20,
        budget_headroom(),
    );
}

#[cfg(feature = "cuda")]
fn count_gkr_tree_refusal() -> u64 {
    math_cuda::device::note_device_fallback();
    GKR_TREE_REFUSALS.fetch_add(1, Ordering::Relaxed) + 1
}

/// When a tree's output fraction is read, and whether a refusal is a host
/// fallback.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Build {
    /// Read at the build: the eager consume path.
    Eager,
    /// Left for the consume site, so a bin's trees are queued without a wait
    /// each (`LAMBDA_VM_ARGUE_ROUND_SLOT`). Admission happens before queuing.
    Deferred,
    /// Left for the consume site of a tree built ahead of its turn; a refusal
    /// only means no prefetch.
    Prefetch,
}

/// `build` says when the output fraction is read: at once, or at the consume
/// site (the one device sync left to whoever asks first); everything else is
/// identical, so the eager caller is byte-for-byte the path it always was.
///
/// A layer with padding is kept without it under `LAMBDA_VM_ARGUE_INPUT_REAL`
/// ([`crate::gkr_input_real`]) when the card promises that tree, and otherwise
/// built as before.
#[cfg(feature = "cuda")]
fn input_layer_tree_impl(
    stream: std::sync::Arc<math_cuda::CudaStream>,
    rows: usize,
    interactions: usize,
    write: InputWriter,
    write_top: Option<TopWriter>,
    build: Build,
) -> Option<DeviceTree> {
    use crate::gkr_input_real::{self as input_real, InputReal};

    // A bin that hands its trees back builds them one after another on
    // different streams; a tree's freed input layer is not the next one's to
    // reuse until its stream has reached the free, so without a wait the pool
    // reserves a fresh layer a tree while the live set does not grow. Each
    // such tree first lands every pending free and has the pool hand its
    // unused blocks back.
    if hand_back_preferred() && math_cuda::device::drain_and_trim().is_ok() {
        BUILD_TRIMS.fetch_add(1, Ordering::Relaxed);
        if hand_back_planned() {
            PLANNED_HAND_BACK_DRAINS.fetch_add(1, Ordering::Relaxed);
        }
    }
    let full = interactions.next_power_of_two() * rows;
    let real = interactions * rows;
    let padded = real < full;
    let wanted = padded
        && !test_setting!(HAND_BACK_FORCED.load(Ordering::Relaxed), false)
        && input_real::argue_input_real() != InputReal::Off;
    let kept = if wanted {
        truncated_tree(&stream, real, full, &write, write_top.as_ref(), build)
    } else {
        None
    };
    let tree = match kept {
        Some(tree) => Some(tree),
        None => {
            let tree = carried_or_handed_back(stream, rows, interactions, write, write_top, build);
            if wanted && tree.is_some() {
                input_real::note_decline();
            }
            tree
        }
    };
    if padded && tree.is_some() {
        input_real::note_padded_tree();
    }
    tree
}

/// The tree over an input layer kept without its padding
/// ([`math_cuda::gkr::DeviceFractionTree::from_truncated_input`]): the real
/// fractions written, the level above folded from them with the padding read
/// as `0/1`, and kept for the layer's Gruen rounds. Today's layer session
/// writes the whole layer again (`rebuild`), as a tree that handed it back
/// does, inside the same promise.
///
/// `None` before anything is written when the card will not promise it, and
/// whenever the build fails: the caller then builds today's tree.
#[cfg(feature = "cuda")]
fn truncated_tree(
    stream: &std::sync::Arc<math_cuda::CudaStream>,
    real: usize,
    full: usize,
    write: &InputWriter,
    write_top: Option<&TopWriter>,
    build: Build,
) -> Option<DeviceTree> {
    let room = math_cuda::device::reserve(math_cuda::gkr::truncated_peak_bytes(real, full))?;
    let num_vars = full.trailing_zeros() as usize;
    let t = crate::whir_split::tick();
    let ((p, q), top) = match write_top {
        Some(write_top) => {
            let (halves, top) = write_top(false)?;
            (halves, Some(top))
        }
        None => (write(false)?, None),
    };
    crate::whir_split::add_tick(&crate::whir_split::TREE_WRITE, t);
    let t = crate::whir_split::tick();
    let tree = math_cuda::gkr::DeviceFractionTree::from_truncated_input_top(
        stream.clone(),
        p,
        q,
        real,
        num_vars,
        top,
    )
    .ok()?;
    crate::whir_split::add_tick(&crate::whir_split::TREE_FOLD, t);
    let output = std::sync::OnceLock::new();
    if build == Build::Eager {
        let t = crate::whir_split::tick();
        let _ = output.set(tree.output().ok()?);
        crate::whir_split::add_tick(&crate::whir_split::TREE_OUTPUT, t);
    }
    let num_layers = tree.num_layers();
    let (write, stream) = (write.clone(), stream.clone());
    let rebuild = move || {
        if input_rewrite_faulted() {
            return None;
        }
        let (p, q) = write(true)?;
        Some(math_cuda::gkr::InputLayer::new(
            stream.clone(),
            p,
            q,
            num_vars,
        ))
    };
    crate::gkr_input_real::note_kept((full - real) as u64);
    TREE_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(DeviceTree {
        tree: std::sync::Mutex::new(Some(tree)),
        rebuild: Some(Box::new(rebuild)),
        input_truncated: true,
        trim_before_rewrite: false,
        rewrite_planned: false,
        num_layers,
        input_num_vars: num_vars,
        output,
        _room: Some(room),
    })
}

/// Today's tree: the input layer carried with its padding, or handed back and
/// written again for its last sumcheck when the card cannot carry it.
#[cfg(feature = "cuda")]
fn carried_or_handed_back(
    stream: std::sync::Arc<math_cuda::CudaStream>,
    rows: usize,
    interactions: usize,
    write: InputWriter,
    write_top: Option<TopWriter>,
    build: Build,
) -> Option<DeviceTree> {
    let slots = interactions.next_power_of_two();
    let full = slots * rows;
    let real = interactions * rows;

    // Carrying the layer cannot fail late; handing it back can, and by then
    // the transcript has moved and there is no host path left. So it is
    // carried whenever the card has room for it, and handed back only when
    // that is what the card cannot do **and** the difference is worth the
    // second chance to fail — which is the widest precompiles, where it is
    // gigabytes, and nothing else.
    let eager = carry_bytes(full);
    let lazy = math_cuda::gkr::padded_peak_bytes(real, full);
    // A bin that cannot carry all its trees prefers each to hand back
    // (`prefer_hand_back`): no carry is asked for, the promise below is.
    let preferred = hand_back_preferred() && lazy < eager;
    let forced = test_setting!(HAND_BACK_FORCED.load(Ordering::Relaxed), false);
    let carried = if preferred {
        None
    } else {
        math_cuda::device::reserve(eager).filter(|_| !forced)
    };
    let hand_back = forced || preferred;
    if !hand_back && carried.is_none() && BATCHED_TREE_REFUSAL.with(|slot| slot.get().is_some()) {
        // The batched caller can retry with a trim and the smaller layout.
        note_gkr_tree_refusal(eager, full);
        return None;
    }
    if !hand_back && (carried.is_some() || eager - lazy < worth_handing_back()) {
        let t = crate::whir_split::tick();
        let ((p, q), top) = match write_top.as_ref() {
            Some(write_top) => {
                let (halves, top) = write_top(true)?;
                (halves, Some(top))
            }
            None => (write(true)?, None),
        };
        crate::whir_split::add_tick(&crate::whir_split::TREE_WRITE, t);
        let t = crate::whir_split::tick();
        let tree = math_cuda::gkr::DeviceFractionTree::from_device_top_with_room(
            stream.clone(),
            p,
            q,
            top,
            carried,
        )
        .ok()?;
        crate::whir_split::add_tick(&crate::whir_split::TREE_FOLD, t);
        let output = std::sync::OnceLock::new();
        if build == Build::Eager {
            let t = crate::whir_split::tick();
            let _ = output.set(tree.output().ok()?);
            crate::whir_split::add_tick(&crate::whir_split::TREE_OUTPUT, t);
        }
        let num_layers = tree.num_layers();
        let input_num_vars = tree.layer_num_vars(num_layers - 1);
        TREE_CALLS.fetch_add(1, Ordering::Relaxed);
        return Some(DeviceTree {
            tree: std::sync::Mutex::new(Some(tree)),
            rebuild: None,
            input_truncated: false,
            trim_before_rewrite: false,
            rewrite_planned: false,
            num_layers,
            input_num_vars,
            output,
            _room: None,
        });
    }

    // One promise for the whole tree, held past it: the layer handed back for
    // the last sumcheck is part of the same structure.
    //
    // On refusal the batched caller can retry with the opening's room.
    // Other consume paths count this as a host fallback. A refused prefetch
    // leaves the consume path to make its own request.
    let promise = math_cuda::gkr::padded_peak_bytes(real, full);
    let Some(room) = math_cuda::device::reserve(promise) else {
        if build != Build::Prefetch {
            note_gkr_tree_refusal(promise, full);
        }
        return None;
    };
    if preferred {
        HANDED_BACK_BY_PREFERENCE.fetch_add(1, Ordering::Relaxed);
    }

    let t = crate::whir_split::tick();
    let (p, q) = write(false)?;
    crate::whir_split::add_tick(&crate::whir_split::TREE_WRITE, t);
    let num_vars = full.trailing_zeros() as usize;
    let t = crate::whir_split::tick();
    let tree =
        math_cuda::gkr::DeviceFractionTree::from_padded_input(stream.clone(), p, q, real, num_vars)
            .ok()?;
    crate::whir_split::add_tick(&crate::whir_split::TREE_FOLD, t);
    let output = std::sync::OnceLock::new();
    if build == Build::Eager {
        let t = crate::whir_split::tick();
        let _ = output.set(tree.output().ok()?);
        crate::whir_split::add_tick(&crate::whir_split::TREE_OUTPUT, t);
    }
    let num_layers = tree.num_layers();

    let rebuild = move || {
        if input_rewrite_faulted() {
            return None;
        }
        let (p, q) = write(true)?;
        Some(math_cuda::gkr::InputLayer::new(
            stream.clone(),
            p,
            q,
            num_vars,
        ))
    };

    TREE_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(DeviceTree {
        tree: std::sync::Mutex::new(Some(tree)),
        rebuild: Some(Box::new(rebuild)),
        input_truncated: false,
        trim_before_rewrite: preferred,
        rewrite_planned: preferred && hand_back_planned(),
        num_layers,
        input_num_vars: num_vars,
        output,
        _room: Some(room),
    })
}

#[cfg(not(feature = "cuda"))]
pub fn input_layer_tree<E>(
    _factors: std::sync::Arc<DeviceFactors>,
    _numerators: Vec<crate::program::Program<E>>,
    _denominators: Vec<crate::program::Program<E>>,
) -> Option<DeviceTree>
where
    E: math::field::traits::IsField + 'static,
{
    None
}

#[cfg(not(feature = "cuda"))]
pub fn input_layer_tree_from_columns(
    _resident: std::sync::Arc<ResidentColumns>,
    _first: usize,
    _width: usize,
    _rows: usize,
    _plan: &crate::logup::InputPlan,
) -> Option<DeviceTree> {
    None
}

#[cfg(not(feature = "cuda"))]
pub fn input_layer_tree_from_columns_deferred(
    _resident: std::sync::Arc<ResidentColumns>,
    _first: usize,
    _width: usize,
    _rows: usize,
    _plan: &crate::logup::InputPlan,
) -> Option<DeviceTree> {
    None
}

#[cfg(not(feature = "cuda"))]
pub fn input_layer_tree_deferred<E>(
    _factors: std::sync::Arc<DeviceFactors>,
    _numerators: Vec<crate::program::Program<E>>,
    _denominators: Vec<crate::program::Program<E>>,
) -> Option<DeviceTree>
where
    E: math::field::traits::IsField + 'static,
{
    None
}

/// The opening's two factors on a device: the weight the chain carries and the
/// message it is opening, resident across groups of rounds.
#[cfg(feature = "cuda")]
pub struct OpeningFactors {
    state: OpeningState,
    lowered: Lowered,
    /// A commit-time out-of-domain claim not yet in the weight
    /// ([`crate::commit_ood::PendingOverlay`]): its share of each round is
    /// added on the host until its table is spent or the first group of
    /// rounds ends, and then what is left goes into the weight where it lies
    /// ([`OpeningFactors::settle_overlay`]).
    overlay: Option<crate::commit_ood::PendingOverlay<OverlayField>>,
}

/// The field a pending overlay is held in on the card's side: the cubic
/// extension, which is the only one an opening runs on a card.
#[cfg(feature = "cuda")]
type OverlayField = DeviceExtension;

/// `value` read as an element of [`OverlayField`]; `E` must be that field.
#[cfg(feature = "cuda")]
fn to_overlay_field<E>(
    value: &math::field::element::FieldElement<E>,
) -> Option<math::field::element::FieldElement<OverlayField>>
where
    E: math::field::traits::IsField + 'static,
{
    Some(extension_from_raw::<OverlayField>(&extension_raw(value)?))
}

/// An [`crate::commit_ood::Overlay`] in [`OverlayField`], pending: `None`
/// when `E` is not that field.
#[cfg(feature = "cuda")]
fn pending_overlay<E>(
    overlay: &crate::commit_ood::Overlay<'_, E>,
) -> Option<crate::commit_ood::PendingOverlay<OverlayField>>
where
    E: math::field::traits::IsField + 'static,
{
    let point: Vec<_> = overlay
        .point
        .iter()
        .map(to_overlay_field)
        .collect::<Option<_>>()?;
    let partial: Vec<_> = overlay
        .partial
        .iter()
        .map(to_overlay_field)
        .collect::<Option<_>>()?;
    Some(crate::commit_ood::PendingOverlay::new(
        &crate::commit_ood::Overlay {
            point: &point,
            scale: to_overlay_field(&overlay.scale)?,
            partial,
        },
    ))
}

/// The nodes `1..=degree` in [`OverlayField`], which a pending overlay's
/// round is evaluated at.
#[cfg(feature = "cuda")]
fn overlay_nodes(degree: usize) -> Vec<math::field::element::FieldElement<OverlayField>> {
    (1..=degree)
        .map(|node| math::field::element::FieldElement::<OverlayField>::from(node as u64))
        .collect()
}

/// `evaluations += overlay's round at the nodes`, canonical as a card's are
/// ([`canonical_limb`]). No overlay adds nothing.
#[cfg(feature = "cuda")]
fn add_overlay_round<E>(
    overlay: Option<&crate::commit_ood::PendingOverlay<OverlayField>>,
    evaluations: &mut [math::field::element::FieldElement<E>],
) -> Result<(), crate::Error>
where
    E: math::field::traits::IsField + 'static,
{
    let Some(overlay) = overlay else {
        return Ok(());
    };
    let failed = |stage| crate::Error::DeviceFailed { stage };
    let extra = overlay.round(&overlay_nodes(evaluations.len()))?;
    for (value, extra) in evaluations.iter_mut().zip(extra) {
        let sum = to_overlay_field(value).ok_or_else(|| failed("overlay round"))? + extra;
        *value =
            extension_from_raw::<E>(&extension_raw(&sum).ok_or_else(|| failed("overlay round"))?);
    }
    Ok(())
}

/// Binds a pending overlay's next variable at the round's challenge `r`.
#[cfg(feature = "cuda")]
fn bind_overlay<E>(
    overlay: Option<&mut crate::commit_ood::PendingOverlay<OverlayField>>,
    r: &math::field::element::FieldElement<E>,
) -> Result<(), crate::Error>
where
    E: math::field::traits::IsField + 'static,
{
    match overlay {
        Some(overlay) => overlay.bind(&to_overlay_field(r).ok_or(crate::Error::DeviceFailed {
            stage: "overlay challenge",
        })?),
        None => Ok(()),
    }
}

/// Writes what is left of `overlay` into `session`'s weight, which must be
/// bound at the overlay's challenges (`session.num_vars()` its point's
/// remaining variables).
#[cfg(feature = "cuda")]
fn write_overlay(
    session: &math_cuda::whir_open::OpeningSession,
    overlay: &crate::commit_ood::PendingOverlay<OverlayField>,
) -> Result<(), crate::Error> {
    let (point, scale) = overlay.residual();
    if point.len() != session.num_vars() {
        return Err(crate::Error::DeviceFailed {
            stage: "overlay width",
        });
    }
    add_scaled_eq_by_halves(session, point, &scale, "overlay weight")
}

/// `weight += scale · eq(point, ·)` from `eq`'s two half tables
/// ([`crate::eq::eq_halves`], `2·2^(n/2)` values built on the host) in one
/// kernel, not a full `2^n` `eq` table on the card: at a level-1 stack that
/// table is 4 GiB (ext4), allocated outside every reservation while a
/// batched tree may hold the card, and its refusal failed the proof. The
/// same weight, value for value. A failure prints the card's error.
#[cfg(feature = "cuda")]
fn add_scaled_eq_by_halves<E>(
    session: &math_cuda::whir_open::OpeningSession,
    point: &[math::field::element::FieldElement<E>],
    scale: &math::field::element::FieldElement<E>,
    stage: &'static str,
) -> Result<(), crate::Error>
where
    E: math::field::traits::IsField + 'static,
{
    let failed = |stage| crate::Error::DeviceFailed { stage };
    // In the card's extension, whatever `E` names it as.
    let point: Vec<_> = point
        .iter()
        .map(to_overlay_field)
        .collect::<Option<_>>()
        .ok_or_else(|| failed(stage))?;
    let scale = to_overlay_field(scale).ok_or_else(|| failed(stage))?;
    let (lo_bits, his, los) = crate::eq::eq_halves(
        core::slice::from_ref(&point),
        core::slice::from_ref(&scale),
        session.num_vars(),
    )?;
    let flatten = |tables: &[Vec<math::field::element::FieldElement<OverlayField>>]| {
        let mut raw = Vec::with_capacity(tables.iter().map(|t| t.len() * EXT_DEGREE).sum());
        for table in tables {
            for value in table {
                raw.extend_from_slice(&extension_raw(value)?);
            }
        }
        Some(raw)
    };
    let hi = flatten(&his).ok_or_else(|| failed(stage))?;
    let lo = flatten(&los).ok_or_else(|| failed(stage))?;
    session.add_eq_tensor(&hi, &lo, 1, lo_bits).map_err(|e| {
        eprintln!(
            "[whir] {stage}: the card refused the weight update: {e:?} · {} variables · free {:?}",
            session.num_vars(),
            math_cuda::device::backend()
                .ok()
                .and_then(|be| be.device_mem_info()),
        );
        failed(stage)
    })
}

/// Where the factors are: still in share form for the first rounds, or
/// materialised.
#[cfg(feature = "cuda")]
enum OpeningState {
    /// The first `rounds` rounds run over the shares
    /// ([`math_cuda::whir_open::LeanRound0`]); the tables are written only
    /// once they are bound.
    Lean {
        lean: Box<math_cuda::whir_open::LeanRound0>,
        rounds: usize,
    },
    Session(math_cuda::whir_open::OpeningSession),
    /// A materialisation failed, after the transcript had moved.
    Gone,
}

/// Fallback lean round count for `LAMBDA_VM_WHIR_LEAN_ROUNDS=auto`, the
/// default. An eligible tiled stack takes six rounds. A numeric setting
/// pins the count (capped at six), with `0` materialising at full width up
/// front. Every setting proves the same values.
///
/// The factors at full width are the weight and the lifted message, `2·2^n`
/// extension values — 1.5× the committed base codeword, plus the base staging
/// while they are built — and they grow with the stack. Bound first, they are
/// `2^(n − rounds)` wide.
#[cfg(feature = "cuda")]
pub const LEAN_ROUNDS_DEFAULT: usize = math_cuda::whir_open::LEAN_ROUNDS_DEFAULT;

#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static LEAN_ROUNDS_FORCED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
enum LeanRounds {
    Fixed(usize),
    Auto,
}

#[cfg(feature = "cuda")]
const AUTO_LEAN_ROUNDS: usize = 6;
#[cfg(feature = "cuda")]
const FORCE_AUTO_LEAN_ROUNDS: usize = usize::MAX - 1;

#[cfg(feature = "cuda")]
fn lean_rounds() -> usize {
    match lean_rounds_mode() {
        LeanRounds::Fixed(rounds) => rounds,
        // The opening's reservation still has to cover a stack taking three.
        LeanRounds::Auto => LEAN_ROUNDS_DEFAULT,
    }
}

#[cfg(feature = "cuda")]
fn lean_rounds_mode() -> LeanRounds {
    let forced = test_setting!(LEAN_ROUNDS_FORCED.load(Ordering::Relaxed), usize::MAX);
    match forced {
        FORCE_AUTO_LEAN_ROUNDS => return LeanRounds::Auto,
        usize::MAX => {}
        rounds => return LeanRounds::Fixed(rounds),
    }
    static SET: std::sync::OnceLock<LeanRounds> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let value = std::env::var("LAMBDA_VM_WHIR_LEAN_ROUNDS").ok();
        lean_rounds_mode_word(value.as_deref())
    })
}

#[cfg(feature = "cuda")]
fn lean_rounds_mode_word(value: Option<&str>) -> LeanRounds {
    match value.map(str::trim) {
        None | Some("auto") => LeanRounds::Auto,
        value => LeanRounds::Fixed(math_cuda::whir_open::lean_rounds_setting(value)),
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn lean_rounds_default_to_auto_and_zero_materialises_up_front() {
    assert!(matches!(lean_rounds_mode_word(None), LeanRounds::Auto));
    assert!(matches!(
        lean_rounds_mode_word(Some(" auto ")),
        LeanRounds::Auto
    ));
    assert!(matches!(
        lean_rounds_mode_word(Some("0")),
        LeanRounds::Fixed(0)
    ));
    assert!(matches!(
        lean_rounds_mode_word(Some("3")),
        LeanRounds::Fixed(3)
    ));
}

/// Overrides `LAMBDA_VM_WHIR_LEAN_ROUNDS` for the
/// whole process — for a parity test that proves both ways in one binary.
/// `None` restores the environment's setting. Not for production callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_lean_rounds(rounds: Option<usize>) {
    LEAN_ROUNDS_FORCED.store(rounds.unwrap_or(usize::MAX), Ordering::Relaxed);
}

/// Selects the automatic lean round count for a parity test.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_auto_lean_rounds() {
    LEAN_ROUNDS_FORCED.store(FORCE_AUTO_LEAN_ROUNDS, Ordering::Relaxed);
}

/// How a lean opening's rounds are computed (`LAMBDA_VM_WHIR_LEAN_TILES`):
/// unset, from one pass over the message and tables a tile's size smaller
/// ([`crate::lean_tiles`]), the pass one block a tile
/// ([`math_cuda::whir_open::LEAN_TILES_DEFAULT`]); `1`, the same with the pass
/// one thread a tile; `0`, over every stack position in every round, as they
/// were before; `check`, both on every round, compared ([`lean_tile_checks`]).
/// The same values every way; a stack the tile form does not take runs over
/// every position.
#[cfg(feature = "cuda")]
pub use math_cuda::whir_open::LeanTiles;

#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static LEAN_TILES_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(feature = "cuda")]
fn lean_tiles() -> LeanTiles {
    match test_setting!(LEAN_TILES_FORCED.load(Ordering::Relaxed), 0) {
        1 => LeanTiles::Off,
        2 => LeanTiles::On,
        3 => LeanTiles::Wide,
        4 => LeanTiles::Check,
        _ => {
            static SET: std::sync::OnceLock<LeanTiles> = std::sync::OnceLock::new();
            *SET.get_or_init(|| {
                math_cuda::whir_open::lean_tiles_setting(
                    std::env::var("LAMBDA_VM_WHIR_LEAN_TILES").ok().as_deref(),
                )
            })
        }
    }
}

/// Overrides `LAMBDA_VM_WHIR_LEAN_TILES` for the whole process — for a parity
/// test that proves every way in one binary. `None` restores the
/// environment's setting. Not for production callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_lean_tiles(tiles: Option<LeanTiles>) {
    LEAN_TILES_FORCED.store(
        match tiles {
            None => 0,
            Some(LeanTiles::Off) => 1,
            Some(LeanTiles::On) => 2,
            Some(LeanTiles::Wide) => 3,
            Some(LeanTiles::Check) => 4,
        },
        Ordering::Relaxed,
    );
}

/// The setting in effect, for a harness's banner.
#[cfg(feature = "cuda")]
pub fn lean_tiles_in_effect() -> &'static str {
    match lean_tiles() {
        LeanTiles::Off => "off",
        LeanTiles::On => "on",
        LeanTiles::Wide => "wide",
        LeanTiles::Check => "check",
    }
}

#[cfg(not(feature = "cuda"))]
pub fn lean_tiles_in_effect() -> &'static str {
    "off"
}

/// Whether a device fold runs every level in one launch
/// ([`math_cuda::whir::fold_resident_fused`]) or one launch per level. `true`
/// unless a test forces it off (`force_fused_fold`); the two are
/// raw-identical.
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static FUSED_FOLD_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(feature = "cuda")]
fn fused_fold() -> bool {
    match test_setting!(FUSED_FOLD_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => true,
    }
}

/// Whether a chain's first successor is encoded from the message its rounds
/// bound rather than folded from the committed codeword
/// (on, [`math_cuda::whir::ENCODE_SUCCESSOR_DEFAULT`] says why; a test's
/// override folds). The
/// same values either way (`math_cuda::whir::encode_successor`): the fold
/// reads the `2^(n+blowup)` base codeword, the encode a `2^(n−k)` message.
#[cfg(feature = "cuda")]
fn encode_successor() -> bool {
    match test_setting!(ENCODE_SUCCESSOR_FORCED.load(Ordering::Relaxed), 0) {
        1 => true,
        2 => false,
        _ => math_cuda::whir::ENCODE_SUCCESSOR_DEFAULT,
    }
}

#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static ENCODE_SUCCESSOR_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides [`encode_successor`] for the whole process. `None` restores the
/// default. Not for production callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_encode_successor(on: Option<bool>) {
    ENCODE_SUCCESSOR_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// The same override for the fused fold. Not for production callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_fused_fold(on: Option<bool>) {
    FUSED_FOLD_FORCED.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Whether every successor encode declines as a card that cannot would, so a
/// test can reach the path [`note_encode_declined`] counts.
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static ENCODE_DECLINE_FORCED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Makes every successor encode the card is asked for decline while `on` —
/// for the test that the fold it falls to is counted. Not for production
/// callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_encode_decline(on: bool) {
    ENCODE_DECLINE_FORCED.store(on, Ordering::Relaxed);
}

/// Whether [`open_shared`] declines as a full card would make it, so a test can
/// reach the path [`note_open_host_fallback`] counts without filling one.
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static SHARED_OPEN_DECLINED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Makes every stacked opening's device factors decline while `on` — for the
/// test that the host path they fall to is counted. Not for production callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_shared_open_declined(on: bool) {
    SHARED_OPEN_DECLINED.store(on, Ordering::Relaxed);
}

/// Whether the card declines every stacked commit, re-encode and successor
/// tree (`LAMBDA_VM_NO_GPU_WHIR_COMMIT`, or a test's
/// `force_host_whir_commit`): the codewords and their trees are then the
/// host's.
#[cfg(feature = "cuda")]
fn whir_commit_declined() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    test_setting!(HOST_WHIR_COMMIT_FORCED.load(Ordering::Relaxed), false)
        || *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_WHIR_COMMIT"))
}

#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static HOST_WHIR_COMMIT_FORCED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Makes every stacked commit, re-encode and successor tree decline while
/// `on`, as `LAMBDA_VM_NO_GPU_WHIR_COMMIT` does for a whole process, every fold
/// of a host codeword (`LAMBDA_VM_NO_GPU_WHIR_FOLD`), and every opening of
/// host-built factors (`LAMBDA_VM_NO_GPU_OPEN`) — for a parity test whose
/// reference arm proves on the host alone, in the same binary as its card arms;
/// with `force_shared_open_declined` nothing of a WHIR opening reaches the
/// card. Not for production callers.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_host_whir_commit(on: bool) {
    HOST_WHIR_COMMIT_FORCED.store(on, Ordering::Relaxed);
}

/// Factors a build declined to upload. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct OpeningFactors(std::convert::Infallible);

/// Puts the chain's two factors on a device, lifting the message on the way.
///
/// `program` is the rule the rounds evaluate — the product of the two — which
/// the host path runs as a closure.
#[cfg(feature = "cuda")]
pub(crate) fn open_on_device<F, E>(
    message: &crate::mle::Mle<F>,
    weight: &crate::mle::Mle<E>,
    program: &crate::program::Program<E>,
) -> Option<OpeningFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<E>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    if message.len() != weight.len() || message.len() < SUMCHECK_THRESHOLD {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if test_setting!(
        HOST_WHIR_COMMIT_FORCED.load(Ordering::Relaxed)
            || DEVICE_OPEN_DECLINED.load(Ordering::Relaxed),
        false
    ) || *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_OPEN"))
    {
        return None;
    }
    let lowered = lower(program)?;

    // SAFETY: the fields are the two checked above, each wrapping its limbs
    // transparently — one `u64` per base element, three per ext3.
    let raw_weight = unsafe {
        core::slice::from_raw_parts(
            weight.evals().as_ptr() as *const u64,
            weight.len() * EXT_DEGREE,
        )
    };
    let raw_message = unsafe {
        core::slice::from_raw_parts(message.evals().as_ptr() as *const u64, message.len())
    };
    let session = math_cuda::whir_open::OpeningSession::new(raw_weight, raw_message).ok()?;
    OPEN_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(OpeningFactors {
        state: OpeningState::Session(session),
        lowered,
        overlay: None,
    })
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn open_on_device<F, E>(
    _message: &crate::mle::Mle<F>,
    _weight: &crate::mle::Mle<E>,
    _program: &crate::program::Program<E>,
) -> Option<OpeningFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    None
}

#[cfg(feature = "cuda")]
impl OpeningFactors {
    pub(crate) fn num_vars(&self) -> usize {
        match &self.state {
            OpeningState::Lean { lean, .. } => lean.num_vars(),
            OpeningState::Session(session) => session.num_vars(),
            OpeningState::Gone => 0,
        }
    }

    /// Writes the lean factors out, if they are still in share form, with a
    /// pending overlay in the weight: what every reader of the tables after
    /// the rounds takes.
    fn materialize(&mut self) -> Result<&mut math_cuda::whir_open::OpeningSession, crate::Error> {
        self.settle_overlay()?;
        materialize_state(&mut self.state)
    }

    /// ★ A pending overlay written into the weight: the factors materialised
    /// at the variables bound so far — which are the overlay's, since every
    /// round binds both — and what is left of it added there
    /// ([`crate::commit_ood::PendingOverlay::residual`]). Nothing pending is a
    /// no-op.
    fn settle_overlay(&mut self) -> Result<(), crate::Error> {
        if let Some(overlay) = self.overlay.take() {
            write_overlay(materialize_state(&mut self.state)?, &overlay)?;
        }
        Ok(())
    }

    /// One group of rounds, with the host drawing each challenge.
    ///
    /// The factors are folded in place and stay for the next group, which is
    /// the whole point: they are the width of a stacked polynomial. A lean
    /// opening runs its first rounds over the shares and materialises when
    /// they are spent or the group ends — whichever comes first, since what
    /// follows a group (the out-of-domain answer, the weight's update) reads
    /// the tables.
    pub(crate) fn rounds<E>(
        &mut self,
        group: usize,
        degree: usize,
        mut challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Result<SumcheckRounds<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        use math::field::element::FieldElement;

        let failed = |stage| crate::Error::DeviceFailed { stage };
        let mut proofs = Vec::with_capacity(group);
        let mut challenges = Vec::with_capacity(group);
        let mut t = Vec::with_capacity(degree * EXT_DEGREE);
        for node in 1..=degree {
            t.extend_from_slice(
                &extension_raw(&FieldElement::<E>::from(node as u64))
                    .ok_or_else(|| failed("interpolation node"))?,
            );
        }
        if let OpeningState::Lean { lean, rounds } = &mut self.state {
            // The opening's rule is `w·f`, so its rounds are degree two: the
            // lean kernel evaluates that product and nothing else.
            if degree != 2 {
                return Err(failed("lean opening degree"));
            }
            while proofs.len() < group && lean.bound() < *rounds && lean.num_vars() > 0 {
                let sums = lean.round(&t).map_err(|_| failed("lean round"))?;
                let mut evaluations: Vec<FieldElement<E>> = sums
                    .chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect();
                add_overlay_round(self.overlay.as_ref(), &mut evaluations)?;
                let r = challenge(&evaluations);
                let raw = extension_raw(&r).ok_or_else(|| failed("challenge"))?;
                lean.bind(&raw);
                bind_overlay(self.overlay.as_mut(), &r)?;
                proofs.push(crate::sumcheck::RoundProof { evaluations });
                challenges.push(r);
                SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut left = group - proofs.len();
        // The materialised rounds a pending overlay still has a share of: one
        // at a time, its share added before each challenge is drawn.
        let shared = self
            .overlay
            .as_ref()
            .map_or(0, crate::commit_ood::PendingOverlay::rounds_left)
            .min(left);
        if shared > 0 {
            let session = materialize_state(&mut self.state)?;
            let lowered = &self.lowered;
            let mut rounds = session
                .sumcheck(
                    &lowered.nodes,
                    &lowered.consts,
                    lowered.num_slots,
                    lowered.root_slot,
                )
                .map_err(|_| failed("opening session"))?;
            for _ in 0..shared {
                let sums = rounds.round(&t).map_err(|_| failed("round"))?;
                let mut evaluations: Vec<FieldElement<E>> = sums
                    .chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect();
                add_overlay_round(self.overlay.as_ref(), &mut evaluations)?;
                let r = challenge(&evaluations);
                let raw = extension_raw(&r).ok_or_else(|| failed("challenge"))?;
                rounds.fold(&raw).map_err(|_| failed("fold"))?;
                bind_overlay(self.overlay.as_mut(), &r)?;
                proofs.push(crate::sumcheck::RoundProof { evaluations });
                challenges.push(r);
                SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
            }
            drop(rounds);
            session.bound(shared);
            left -= shared;
        }
        // The overlay's table is spent or the group is over: what is left of
        // it goes into the weight before any other round reads it, and before
        // the caller reads the tables.
        self.settle_overlay()?;
        let session = materialize_state(&mut self.state)?;
        let lowered = &self.lowered;
        if left > 0 {
            let mut rounds = session
                .sumcheck(
                    &lowered.nodes,
                    &lowered.consts,
                    lowered.num_slots,
                    lowered.root_slot,
                )
                .map_err(|_| failed("opening session"))?;
            let (more, points) = run_rounds(&mut rounds, degree, left, challenge, |_| None)?;
            session.bound(left);
            proofs.extend(more);
            challenges.extend(points);
        }
        SUMCHECK_CALLS.fetch_add(1, Ordering::Relaxed);
        // The factors stay on device; the caller reads them through this
        // handle, not through the tables it no longer has.
        Ok((proofs, challenges, Vec::new()))
    }

    /// The message's value at `point`, which the out-of-domain answer needs.
    pub(crate) fn evaluate_message<E>(
        &mut self,
        point: &[math::field::element::FieldElement<E>],
    ) -> Result<math::field::element::FieldElement<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        let raw = raw_point(point).ok_or(crate::Error::DeviceFailed { stage: "ood point" })?;
        let value = self
            .materialize()?
            .evaluate_message(&raw)
            .map_err(|_| crate::Error::DeviceFailed { stage: "ood value" })?;
        Ok(extension_from_raw::<E>(&value))
    }

    /// The message the rounds so far have bound, read back in one copy: its
    /// `2^num_vars` values in the cube's index order (the order an
    /// [`crate::mle::Mle`] holds them, and the one [`Self::evaluate_message`]
    /// reads at a hypercube point).
    pub(crate) fn message_to_host<E>(
        &mut self,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        let raw =
            self.materialize()?
                .message_to_host()
                .map_err(|_| crate::Error::DeviceFailed {
                    stage: "the message read back",
                })?;
        Ok(raw
            .chunks_exact(EXT_DEGREE)
            .map(extension_from_raw::<E>)
            .collect())
    }

    /// `weight += gamma · eq(point, ·)`: the weight the next group carries.
    pub(crate) fn add_scaled_eq<E>(
        &mut self,
        point: &[math::field::element::FieldElement<E>],
        gamma: &math::field::element::FieldElement<E>,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        add_scaled_eq_by_halves(self.materialize()?, point, gamma, "weight")
    }

    /// `weight += Σ_j scales[j]·eq(points[j], ·)`: the round form's shift
    /// claims, in ONE kernel over each point's two half tables
    /// ([`crate::eq::eq_halves`], built on the host — `Q·2^(n/2)` values
    /// against the weight's `2^n`) rather than `Q` full `eq` tables.
    pub(crate) fn add_shift_claims<E>(
        &mut self,
        points: &[Vec<math::field::element::FieldElement<E>>],
        scales: &[math::field::element::FieldElement<E>],
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
        math::field::element::FieldElement<E>: Send + Sync,
    {
        let failed = |stage| crate::Error::DeviceFailed { stage };
        let session = self.materialize()?;
        let (lo_bits, his, los) = crate::eq::eq_halves(points, scales, session.num_vars())?;
        let flatten = |tables: &[Vec<math::field::element::FieldElement<E>>]| {
            let mut raw = Vec::with_capacity(tables.iter().map(|t| t.len() * EXT_DEGREE).sum());
            for table in tables {
                for value in table {
                    raw.extend_from_slice(&extension_raw(value)?);
                }
            }
            Some(raw)
        };
        let lo = flatten(&los).ok_or_else(|| failed("shift claims' low halves"))?;
        // The round form's points are the folded domain's, base-field values
        // lifted: their high halves are base values (no scale is folded into
        // them), which the row-tiled kernel takes as they are. A point off
        // the base field keeps today's kernel.
        let base_hi = || -> Option<Vec<u64>> {
            let mut raw = Vec::with_capacity(his.iter().map(Vec::len).sum());
            for table in &his {
                for value in table {
                    let limbs = extension_raw(value)?;
                    if limbs[1..].iter().any(|&limb| canonical_limb(limb) != 0) {
                        return None;
                    }
                    raw.push(limbs[0]);
                }
            }
            Some(raw)
        };
        match base_hi().filter(|_| claims_tiled()) {
            Some(hi) => {
                let (hi, lo, count) = (hi, lo, points.len());
                #[cfg(test)]
                let (hi, lo, count) =
                    if CLAIMS_TILED_DROPS_A_POINT.load(Ordering::Relaxed) && !points.is_empty() {
                        let (h, l) = (hi.len() / count, lo.len() / count);
                        (
                            hi[..hi.len() - h].to_vec(),
                            lo[..lo.len() - l].to_vec(),
                            count - 1,
                        )
                    } else {
                        (hi, lo, count)
                    };
                session
                    .add_eq_tensor_base(&hi, &lo, count, lo_bits, 8)
                    .map_err(|_| failed("shift claims' weight, row-tiled"))?;
                SHIFT_CLAIM_TILED_BATCHES.fetch_add(1, Ordering::Relaxed);
            }
            None => {
                let hi = flatten(&his).ok_or_else(|| failed("shift claims' high halves"))?;
                session
                    .add_eq_tensor(&hi, &lo, points.len(), lo_bits)
                    .map_err(|_| failed("shift claims' weight"))?;
            }
        }
        SHIFT_CLAIM_BATCHES.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// The weight's live cube, read back (canonical): what a card test
    /// compares with the host's weight.
    #[cfg(test)]
    pub(crate) fn weight_to_host<E>(
        &mut self,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        let (weight, _) =
            self.materialize()?
                .tables_to_host()
                .map_err(|_| crate::Error::DeviceFailed {
                    stage: "the weight read back",
                })?;
        Ok(weight
            .chunks_exact(EXT_DEGREE)
            .map(extension_from_raw::<E>)
            .collect())
    }

    /// Device bytes the factors hold right now — the share-form working set
    /// before the lean rounds are spent, the tables after.
    pub fn device_bytes(&self) -> u64 {
        match &self.state {
            OpeningState::Lean { lean, .. } => lean.device_bytes(),
            OpeningState::Session(session) => session.device_bytes(),
            OpeningState::Gone => 0,
        }
    }

    /// Whether the factors are still in share form.
    pub fn is_lean(&self) -> bool {
        matches!(self.state, OpeningState::Lean { .. })
    }

    /// ★ The successor a `levels`-level fold of `codeword` would make, encoded
    /// from the message these factors' rounds bound
    /// ([`math_cuda::whir_open::OpeningSession::encode_successor`]), unless
    /// `gpu::encode_successor_in_effect` off. `None` sends the caller to the
    /// fold: the knob off, or the card declining.
    pub(crate) fn encode_successor(
        &mut self,
        codeword: &DeviceCodeword,
        levels: usize,
    ) -> Option<DeviceCodeword> {
        if !encode_successor() {
            return None;
        }
        self.encode_successor_always(codeword, levels)
    }

    /// [`Self::encode_successor`] whatever `gpu::encode_successor_in_effect`
    /// says: the round form's successor (`whir_chain::RoundForm::Whir`), which
    /// no fold can stand in for. `None` is the card declining.
    pub(crate) fn encode_successor_always(
        &mut self,
        codeword: &DeviceCodeword,
        levels: usize,
    ) -> Option<DeviceCodeword> {
        let encoded = if test_setting!(ENCODE_DECLINE_FORCED.load(Ordering::Relaxed), false) {
            None
        } else {
            self.materialize()
                .ok()
                .and_then(|session| session.encode_successor(&codeword.0, levels).ok())
        };
        match encoded {
            Some(successor) => {
                ENCODED_SUCCESSORS.fetch_add(1, Ordering::Relaxed);
                Some(DeviceCodeword(successor))
            }
            None => {
                note_encode_declined(levels);
                None
            }
        }
    }

    /// [`Self::encode_successor`] of a round-0 codeword held as its stack
    /// ([`CosetSource`]): the size and the room are the stack's.
    pub(crate) fn encode_successor_from(
        &mut self,
        source: &CosetSource,
        levels: usize,
    ) -> Option<DeviceCodeword> {
        if !encode_successor() {
            return None;
        }
        self.encode_successor_from_always(source, levels)
    }

    /// [`Self::encode_successor_from`] whatever the knob says (see
    /// [`Self::encode_successor_always`]).
    pub(crate) fn encode_successor_from_always(
        &mut self,
        source: &CosetSource,
        levels: usize,
    ) -> Option<DeviceCodeword> {
        let encoded = if test_setting!(ENCODE_DECLINE_FORCED.load(Ordering::Relaxed), false) {
            None
        } else {
            self.materialize().ok().and_then(|session| {
                session
                    .encode_successor_sized(source.0.elements(), source.0.room(), levels)
                    .ok()
            })
        };
        match encoded {
            Some(successor) => {
                ENCODED_SUCCESSORS.fetch_add(1, Ordering::Relaxed);
                Some(DeviceCodeword(successor))
            }
            None => {
                note_encode_declined(levels);
                None
            }
        }
    }
}

/// A point as the limbs the kernels read.
#[cfg(feature = "cuda")]
fn raw_point<E>(point: &[math::field::element::FieldElement<E>]) -> Option<Vec<u64>>
where
    E: math::field::traits::IsField + 'static,
{
    let mut raw = Vec::with_capacity(point.len() * EXT_DEGREE);
    for coordinate in point {
        raw.extend_from_slice(&extension_raw(coordinate)?);
    }
    Some(raw)
}

#[cfg(not(feature = "cuda"))]
impl OpeningFactors {
    pub(crate) fn num_vars(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn rounds<E>(
        &mut self,
        _group: usize,
        _degree: usize,
        _challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Result<SumcheckRounds<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn evaluate_message<E>(
        &mut self,
        _point: &[math::field::element::FieldElement<E>],
    ) -> Result<math::field::element::FieldElement<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn message_to_host<E>(
        &mut self,
    ) -> Result<Vec<math::field::element::FieldElement<E>>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn add_scaled_eq<E>(
        &mut self,
        _point: &[math::field::element::FieldElement<E>],
        _gamma: &math::field::element::FieldElement<E>,
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn encode_successor(
        &mut self,
        _codeword: &DeviceCodeword,
        _levels: usize,
    ) -> Option<DeviceCodeword> {
        match self.0 {}
    }

    pub(crate) fn encode_successor_from(
        &mut self,
        _source: &CosetSource,
        _levels: usize,
    ) -> Option<DeviceCodeword> {
        match self.0 {}
    }

    pub(crate) fn encode_successor_always(
        &mut self,
        _codeword: &DeviceCodeword,
        _levels: usize,
    ) -> Option<DeviceCodeword> {
        match self.0 {}
    }

    pub(crate) fn encode_successor_from_always(
        &mut self,
        _source: &CosetSource,
        _levels: usize,
    ) -> Option<DeviceCodeword> {
        match self.0 {}
    }

    pub(crate) fn add_shift_claims<E>(
        &mut self,
        _points: &[Vec<math::field::element::FieldElement<E>>],
        _scales: &[math::field::element::FieldElement<E>],
    ) -> Result<(), crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

/// ★ A grouped chain's round 0 on a card (`GroupFold::Indexed`): one opening per
/// polynomial of the run, in slot order, each in share or tile form for its
/// lean rounds and materialised after them as a per-polynomial chain's is
/// ([`open_shared`]).
///
/// [`rounds`](Self::rounds) runs them in LOCKSTEP — each round's message the
/// sum of theirs, one challenge binding every one — then the index rounds over
/// their bound tables laid slot by slot
/// ([`math_cuda::whir_open::OpeningSession::gather_slots`]), and hands back
/// the one opening the chain carries on. The host's grouped round 0
/// (`whir_chain::lockstep_rounds`) step for step: the same messages, the same
/// challenges, the same tables, so the same proof.
#[cfg(feature = "cuda")]
pub struct GroupedFactors {
    parts: Vec<OpeningFactors>,
}

/// A grouped round 0 a build declined to put on a card. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct GroupedFactors(std::convert::Infallible);

/// The openings of a grouped chain's polynomials on the card, or `None` when
/// the card declines any one of them — before any challenge is drawn, so the
/// caller builds the run's factors on the host instead (counted by
/// [`note_grouped_host_fallback`] when the codewords are on the card).
///
/// `overlays[p]`, when given, is slot `p`'s commit-time overlay
/// ([`open_shared`]).
#[cfg(feature = "cuda")]
pub(crate) fn open_grouped<F, E>(
    messages: &[crate::whir_chain::Stacked<'_, F>],
    shares: &[Vec<crate::stacked_eval::WeightShare<'_, E>>],
    overlays: Option<&[crate::commit_ood::Overlay<'_, E>]>,
    n_stack: usize,
    program: &crate::program::Program<E>,
) -> Option<GroupedFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    if messages.is_empty()
        || messages.len() != shares.len()
        || overlays.is_some_and(|overlays| overlays.len() != messages.len())
    {
        return None;
    }
    let parts = messages
        .iter()
        .zip(shares)
        .enumerate()
        .map(|(p, (message, shares))| {
            open_stack(
                message,
                shares,
                overlays.map(|overlays| &overlays[p]),
                n_stack,
                program,
            )
        })
        .collect::<Option<Vec<_>>>()?;
    log_auto_lean_rounds(&parts);
    Some(GroupedFactors { parts })
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn open_grouped<F, E>(
    _messages: &[crate::whir_chain::Stacked<'_, F>],
    _shares: &[Vec<crate::stacked_eval::WeightShare<'_, E>>],
    _overlays: Option<&[crate::commit_ood::Overlay<'_, E>]>,
    _n_stack: usize,
    _program: &crate::program::Program<E>,
) -> Option<GroupedFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    None
}

#[cfg(feature = "cuda")]
impl GroupedFactors {
    /// Round 0 of the grouped chain: `data_rounds` rounds over the
    /// polynomials in lockstep, then `index_vars` index rounds. Returns the
    /// `data_rounds + index_vars` messages, the challenges (the data ones,
    /// then `ρ`), and the opening every later round runs on — the run's
    /// tables combined at `ρ`, `Σ_p eq(ρ, p)·(w_p, f_p)`, `2^(n − data_rounds)`
    /// wide.
    ///
    /// A part runs its lean rounds while it has them and then its
    /// materialised session's, each round one launch a part and one wait,
    /// the message summed here. Past the first round the transcript has
    /// moved, so every failure is an error.
    pub(crate) fn rounds<E>(
        self,
        data_rounds: usize,
        index_vars: usize,
        challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Result<GroupedRounds<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        self.rounds_with_prefix(data_rounds, index_vars, None, challenge)
    }

    pub(crate) fn rounds_with_prefix<E>(
        self,
        data_rounds: usize,
        index_vars: usize,
        mut prefix: Option<crate::whir_chain::DeferredSlot<'_, E, OpeningFactors>>,
        mut challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Result<GroupedRounds<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        use math::field::element::FieldElement;

        let failed = |stage| crate::Error::DeviceFailed { stage };
        let Self { mut parts } = self;
        let lowered = parts
            .first()
            .map(|part| part.lowered.clone())
            .ok_or_else(|| failed("grouped round 0 without a polynomial"))?;
        // The opening's rule is `w·f`: its rounds are degree two, sent at the
        // nodes 1 and 2, as every opening's are.
        let degree = 2;
        let mut t = Vec::with_capacity(degree * EXT_DEGREE);
        for node in 1..=degree {
            t.extend_from_slice(
                &extension_raw(&FieldElement::<E>::from(node as u64))
                    .ok_or_else(|| failed("interpolation node"))?,
            );
        }
        let mut sessions: Vec<Option<math_cuda::sumcheck::SumcheckSession>> =
            parts.iter().map(|_| None).collect();
        let mut folded = vec![0usize; parts.len()];
        let mut proofs = Vec::with_capacity(data_rounds + index_vars);
        let mut challenges = Vec::with_capacity(data_rounds + index_vars);
        for round in 0..=data_rounds {
            if prefix.as_ref().is_some_and(|slot| slot.delay == round) {
                parts.push(
                    prefix
                        .take()
                        .ok_or_else(|| failed("missing fixed slot"))?
                        .start()?,
                );
                sessions.push(None);
                folded.push(0);
            }
            if round == data_rounds {
                break;
            }
            let mut sums = vec![FieldElement::<E>::zero(); degree];
            if let Some(slot) = &prefix {
                sums[1] = FieldElement::<E>::zero() - &slot.claim;
            }
            for ((part, session), folds) in parts
                .iter_mut()
                .zip(sessions.iter_mut())
                .zip(folded.iter_mut())
            {
                // A part's commit-time overlay whose table is spent goes into
                // its weight before its next round: its session is let go,
                // its tables told how far the rounds got, and a fresh session
                // takes them from there.
                if let Some(overlay) = part.overlay.take_if(|o| o.rounds_left() == 0) {
                    *session = None;
                    let tables = materialize_state(&mut part.state)?;
                    tables.bound(core::mem::take(folds));
                    write_overlay(tables, &overlay)?;
                }
                let lean = match &mut part.state {
                    OpeningState::Lean { lean, rounds }
                        if lean.bound() < *rounds && lean.num_vars() > 0 =>
                    {
                        Some(lean.round(&t).map_err(|_| failed("grouped lean round"))?)
                    }
                    _ => None,
                };
                let raw = match lean {
                    Some(raw) => raw,
                    None => {
                        if session.is_none() {
                            let tables = materialize_state(&mut part.state)?;
                            *session = Some(
                                tables
                                    .sumcheck(
                                        &lowered.nodes,
                                        &lowered.consts,
                                        lowered.num_slots,
                                        lowered.root_slot,
                                    )
                                    .map_err(|_| failed("grouped opening session"))?,
                            );
                        }
                        session
                            .as_mut()
                            .ok_or_else(|| failed("grouped opening session"))?
                            .round(&t)
                            .map_err(|_| failed("grouped round"))?
                    }
                };
                let mut part_sums: Vec<FieldElement<E>> = raw
                    .chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<E>)
                    .collect();
                add_overlay_round(part.overlay.as_ref(), &mut part_sums)?;
                for (sum, value) in sums.iter_mut().zip(part_sums) {
                    *sum += value;
                }
            }
            let r = challenge(&sums);
            if let Some(slot) = &mut prefix {
                slot.bind(&r);
            }
            let raw = extension_raw(&r).ok_or_else(|| failed("challenge"))?;
            for ((part, session), folds) in parts
                .iter_mut()
                .zip(sessions.iter_mut())
                .zip(folded.iter_mut())
            {
                match (session.as_mut(), &mut part.state) {
                    (Some(session), _) => {
                        session.fold(&raw).map_err(|_| failed("grouped fold"))?;
                        *folds += 1;
                    }
                    (None, OpeningState::Lean { lean, .. }) => lean.bind(&raw),
                    (None, _) => return Err(failed("grouped factors")),
                }
                bind_overlay(part.overlay.as_mut(), &r)?;
            }
            proofs.push(crate::sumcheck::RoundProof { evaluations: sums });
            challenges.push(r);
            SUMCHECK_ROUNDS.fetch_add(1, Ordering::Relaxed);
        }
        // The sessions' clones of the tables go first, so the gather can
        // write into the first part's own allocation.
        drop(sessions);
        let mut tables = Vec::with_capacity(parts.len());
        for (part, folds) in parts.into_iter().zip(folded) {
            let mut state = part.state;
            let session = materialize_state(&mut state)?;
            session.bound(folds);
            // What is left of a part's overlay, into its weight before the
            // slots are gathered: the index rounds read the weights whole.
            if let Some(overlay) = &part.overlay {
                write_overlay(session, overlay)?;
            }
            match state {
                OpeningState::Session(session) => tables.push(session),
                _ => return Err(failed("grouped factors")),
            }
        }
        let gathered = math_cuda::whir_open::OpeningSession::gather_slots(tables, index_vars)
            .map_err(|_| failed("grouped slots"))?;
        let mut combined = OpeningFactors {
            state: OpeningState::Session(gathered),
            lowered,
            overlay: None,
        };
        let (more, rho, _) = combined.rounds(index_vars, degree, &mut challenge)?;
        proofs.extend(more);
        challenges.extend(rho);
        GROUPED_CARD_CHAINS.fetch_add(1, Ordering::Relaxed);
        Ok((proofs, challenges, combined))
    }
}

#[cfg(not(feature = "cuda"))]
impl GroupedFactors {
    pub(crate) fn rounds<E>(
        self,
        _data_rounds: usize,
        _index_vars: usize,
        _challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Result<GroupedRounds<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
    pub(crate) fn rounds_with_prefix<E>(
        self,
        _data_rounds: usize,
        _index_vars: usize,
        _prefix: Option<crate::whir_chain::DeferredSlot<'_, E, OpeningFactors>>,
        _challenge: impl FnMut(
            &[math::field::element::FieldElement<E>],
        ) -> math::field::element::FieldElement<E>,
    ) -> Result<GroupedRounds<E>, crate::Error>
    where
        E: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

/// `Σ_p scales[p]·parts[p]` on the card: a grouped round-0 successor from its
/// polynomials' folds ([`math_cuda::whir::combine_codewords`]). `None` when
/// the card declines, before anything is drawn from it.
#[cfg(feature = "cuda")]
pub(crate) fn combine_codewords<E>(
    parts: &[&DeviceCodeword],
    scales: &[math::field::element::FieldElement<E>],
) -> Option<DeviceCodeword>
where
    E: math::field::traits::IsField + 'static,
{
    let raw: Vec<[u64; EXT_DEGREE]> = scales.iter().map(extension_raw).collect::<Option<_>>()?;
    let inner: Vec<&math_cuda::whir::DeviceCodeword> = parts.iter().map(|part| &part.0).collect();
    let combined = math_cuda::whir::combine_codewords(&inner, &raw).ok()?;
    GROUPED_COMBINES.fetch_add(1, Ordering::Relaxed);
    Some(DeviceCodeword(combined))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn combine_codewords<E>(
    parts: &[&DeviceCodeword],
    _scales: &[math::field::element::FieldElement<E>],
) -> Option<DeviceCodeword>
where
    E: math::field::traits::IsField + 'static,
{
    match parts.first() {
        Some(part) => match part.0 {},
        None => None,
    }
}

/// The same with the weight written on device from its shares: a stacked
/// polynomial's weight is as wide as the polynomial, and sending it would cost
/// more than the rounds that read it.
///
/// `overlay`, a commit-time out-of-domain claim
/// ([`crate::commit_ood::Overlay`]), is never written at the stack's width:
/// its share of each of the first rounds is added on the host, from its
/// partial table, and what is left goes into the weight once the table is
/// spent or the first group of rounds ends, at `2^(n − bound)`
/// ([`OpeningFactors::settle_overlay`]). The lean rounds stop where its table
/// does. A table of no variables (a column filling the stack) is written at
/// once, here, before any challenge is drawn.
#[cfg(feature = "cuda")]
pub(crate) fn open_shared<F, E>(
    message: &crate::whir_chain::Stacked<'_, F>,
    shares: &[crate::stacked_eval::WeightShare<'_, E>],
    overlay: Option<&crate::commit_ood::Overlay<'_, E>>,
    n_stack: usize,
    program: &crate::program::Program<E>,
) -> Option<OpeningFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    let factors = open_stack(message, shares, overlay, n_stack, program)?;
    log_auto_lean_rounds(core::slice::from_ref(&factors));
    Some(factors)
}

#[cfg(feature = "cuda")]
fn log_auto_lean_rounds(parts: &[OpeningFactors]) {
    if matches!(lean_rounds_mode(), LeanRounds::Auto) {
        let six = parts
            .iter()
            .filter(|part| {
                matches!(
                    part.state,
                    OpeningState::Lean {
                        rounds: AUTO_LEAN_ROUNDS,
                        ..
                    }
                )
            })
            .count();
        eprintln!(
            "WHIR LEAN ROUNDS: {six}/{} stacks selected six",
            parts.len()
        );
    }
}

/// Prepares one stack of a single or grouped opening.
#[cfg(feature = "cuda")]
fn open_stack<F, E>(
    message: &crate::whir_chain::Stacked<'_, F>,
    shares: &[crate::stacked_eval::WeightShare<'_, E>],
    overlay: Option<&crate::commit_ood::Overlay<'_, E>>,
    n_stack: usize,
    program: &crate::program::Program<E>,
) -> Option<OpeningFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<E>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    let len = 1usize << message.num_vars();
    if message.num_vars() != n_stack || len < SUMCHECK_THRESHOLD {
        return None;
    }
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| crate::diagnostic_word("LAMBDA_VM_NO_GPU_OPEN"))
        || test_setting!(SHARED_OPEN_DECLINED.load(Ordering::Relaxed), false)
    {
        return None;
    }
    let lowered = lower(program)?;
    let shares: Vec<(usize, Vec<u64>, [u64; EXT_DEGREE])> = shares
        .iter()
        .map(|share| {
            Some((
                share.offset,
                raw_point(share.point)?,
                extension_raw(&share.scale)?,
            ))
        })
        .collect::<Option<_>>()?;

    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    let raw = |table: &crate::mle::Mle<F>| unsafe {
        core::slice::from_raw_parts(table.evals().as_ptr() as *const u64, table.len())
    };
    // The columns go straight into the device buffer: what the host would
    // assemble first is a copy of the bytes about to be sent.
    if message
        .parts
        .iter()
        .any(|(column, offset)| offset + column.rows() > len)
    {
        return None;
    }
    // Read on the host only when the card does not hold the columns: a
    // narrow table's are widened there otherwise.
    let host_parts: Vec<(&[u64], usize)> = match message.resident {
        Some(_) => Vec::new(),
        None => {
            OPEN_STAGED_FROM_HOST.fetch_add(1, Ordering::Relaxed);
            message
                .parts
                .iter()
                .map(|(column, offset)| (raw(column.host()), *offset))
                .collect()
        }
    };
    let overlay = match overlay {
        Some(overlay) if overlay.point.len() == n_stack && !overlay.partial.is_empty() => {
            Some(pending_overlay(overlay)?)
        }
        Some(_) => return None,
        None => None,
    };
    // ★ The first rounds over the shares, when the device takes them: the
    // factors are then written at `2^(n − rounds)` instead of `2^n`. The same
    // values either way; a stack the lean path cannot read materialises as
    // before, before any challenge is drawn.
    let max_rounds = n_stack.min(overlay.as_ref().map_or(usize::MAX, |o| o.rounds_left()));
    if let Some((lean, rounds)) = lean_opening(&shares, n_stack, message, &host_parts, max_rounds) {
        OPEN_CALLS.fetch_add(1, Ordering::Relaxed);
        LEAN_OPEN_CALLS.fetch_add(1, Ordering::Relaxed);
        return Some(OpeningFactors {
            state: OpeningState::Lean {
                lean: Box::new(lean),
                rounds,
            },
            lowered,
            overlay,
        });
    }
    let session = match &message.resident {
        Some((store, parts)) => math_cuda::whir_open::OpeningSession::from_shares_and_resident(
            &shares, len, &store.0, parts,
        ),
        None => {
            math_cuda::whir_open::OpeningSession::from_shares_and_parts(&shares, len, &host_parts)
        }
    }
    .ok()?;
    // An overlay with no rounds to take a share of goes in now, while a
    // refusal can still send the opening to the host.
    if let Some(overlay) = overlay.as_ref().filter(|o| o.rounds_left() == 0) {
        write_overlay(&session, overlay).ok()?;
    }
    let overlay = overlay.filter(|o| o.rounds_left() > 0);
    OPEN_CALLS.fetch_add(1, Ordering::Relaxed);
    Some(OpeningFactors {
        state: OpeningState::Session(session),
        lowered,
        overlay,
    })
}

/// The factors as tables: written out of share form if they still are. Past
/// the first round the transcript has moved, so a failure here is final.
#[cfg(feature = "cuda")]
fn materialize_state(
    state: &mut OpeningState,
) -> Result<&mut math_cuda::whir_open::OpeningSession, crate::Error> {
    if let OpeningState::Lean { .. } = state {
        let OpeningState::Lean { lean, .. } = core::mem::replace(state, OpeningState::Gone) else {
            unreachable!("matched above")
        };
        let session = (*lean)
            .materialize()
            .map_err(|_| crate::Error::DeviceFailed {
                stage: "lean materialize",
            })?;
        *state = OpeningState::Session(session);
    }
    match state {
        OpeningState::Session(session) => Ok(session),
        _ => Err(crate::Error::DeviceFailed {
            stage: "opening factors",
        }),
    }
}

/// The lean opening of a stacked polynomial: its shares with their points'
/// `eq` tables in halves (computed here, a few kilobytes each), and the
/// message where it already is. `None` when the stack is not one it can read.
///
/// Its `rounds` rounds run in tile form when the stack takes it
/// ([`crate::lean_tiles::plan`]), which is the default; in share form under
/// `LAMBDA_VM_WHIR_LEAN_TILES=0` and for a stack the tile form does not take.
#[cfg(feature = "cuda")]
fn lean_opening<F>(
    shares: &[(usize, Vec<u64>, [u64; EXT_DEGREE])],
    n_stack: usize,
    message: &crate::whir_chain::Stacked<'_, F>,
    host_parts: &[(&[u64], usize)],
    max_rounds: usize,
) -> Option<(math_cuda::whir_open::LeanRound0, usize)>
where
    F: math::field::traits::IsField + 'static,
{
    use math::field::element::FieldElement;

    let source = || match &message.resident {
        Some((store, parts)) => math_cuda::whir_open::LeanMessage::Resident {
            store: &store.0,
            parts,
        },
        None => math_cuda::whir_open::LeanMessage::Parts(host_parts),
    };
    let tiles = lean_tiles();
    let tiled = |rounds| {
        if tiles == LeanTiles::Off {
            return None;
        }
        let plan = crate::lean_tiles::plan(shares, n_stack, rounds)?;
        let tile_shares: Vec<math_cuda::whir_open::LeanShare> = plan
            .shares
            .iter()
            .map(|share| math_cuda::whir_open::LeanShare {
                stack_offset: share.stack_offset,
                num_vars: share.num_vars,
                lo_bits: plan.tile_bits,
                hi_at: share.hi_at,
                lo_at: share.lo_at,
                scale: share.scale,
            })
            .collect();
        let spec = math_cuda::whir_open::TileSpec {
            tile_bits: plan.tile_bits,
            lean_rounds: rounds,
            slots: plan.slots,
            wide: tiles == LeanTiles::Wide,
            check: tiles == LeanTiles::Check,
        };
        // A decline here — the device's own reading of the stack, or a card
        // that will not hold the form — opens in share form: no challenge
        // has been drawn.
        if let Ok(Some(lean)) = math_cuda::whir_open::LeanRound0::with_tiles(
            &tile_shares,
            &plan.eq,
            n_stack,
            source(),
            Some(spec),
        ) {
            LEAN_TILE_OPENS.fetch_add(1, Ordering::Relaxed);
            Some((lean, rounds))
        } else {
            None
        }
    };
    let rounds = match lean_rounds_mode() {
        LeanRounds::Auto => {
            // Six is worthwhile only in tile form. If either the plan or
            // the device declines it, retry with the usual three rounds.
            if max_rounds >= AUTO_LEAN_ROUNDS
                && let Some(opening) = tiled(AUTO_LEAN_ROUNDS)
            {
                return Some(opening);
            }
            LEAN_ROUNDS_DEFAULT
        }
        LeanRounds::Fixed(rounds) => rounds,
    }
    .min(max_rounds);
    if rounds == 0 {
        return None;
    }
    if let Some(opening) = tiled(rounds) {
        return Some(opening);
    }

    // Sorted by offset: the map from a stack position to its column is a
    // binary search over them.
    let mut order: Vec<usize> = (0..shares.len()).collect();
    order.sort_by_key(|i| shares[*i].0);
    let mut lean_shares = Vec::with_capacity(shares.len());
    let mut eq: Vec<u64> = Vec::new();
    // A table's columns share its point and sit next to each other: one pair
    // of half tables per run of equal points.
    let mut last: Option<(&[u64], usize, usize, usize)> = None;
    for &i in &order {
        let (offset, point, scale) = &shares[i];
        let num_vars = point.len() / EXT_DEGREE;
        let lo_bits = num_vars / 2;
        let (hi_at, lo_at) = match last {
            Some((p, lo, hi_at, lo_at)) if p == point.as_slice() && lo == lo_bits => (hi_at, lo_at),
            _ => {
                let coordinates: Vec<FieldElement<DeviceExtension>> = point
                    .chunks_exact(EXT_DEGREE)
                    .map(extension_from_raw::<DeviceExtension>)
                    .collect();
                let (hi, lo) = coordinates.split_at(num_vars - lo_bits);
                let hi_at = eq.len() / EXT_DEGREE;
                for value in crate::eq::eq_evals(hi) {
                    eq.extend_from_slice(&extension_raw(&value)?);
                }
                let lo_at = eq.len() / EXT_DEGREE;
                for value in crate::eq::eq_evals(lo) {
                    eq.extend_from_slice(&extension_raw(&value)?);
                }
                (hi_at, lo_at)
            }
        };
        last = Some((point.as_slice(), lo_bits, hi_at, lo_at));
        lean_shares.push(math_cuda::whir_open::LeanShare {
            stack_offset: *offset,
            num_vars,
            lo_bits,
            hi_at,
            lo_at,
            scale: *scale,
        });
    }
    math_cuda::whir_open::LeanRound0::new(&lean_shares, &eq, n_stack, source())
        .ok()
        .flatten()
        .map(|lean| (lean, rounds))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn open_shared<F, E>(
    _message: &crate::whir_chain::Stacked<'_, F>,
    _shares: &[crate::stacked_eval::WeightShare<'_, E>],
    _overlay: Option<&crate::commit_ood::Overlay<'_, E>>,
    _n_stack: usize,
    _program: &crate::program::Program<E>,
) -> Option<OpeningFactors>
where
    F: math::field::traits::IsField + 'static,
    E: math::field::traits::IsField + 'static,
{
    None
}

/// A round-0 stack the card holds, which a revived coset-ordered commitment
/// opens from: each queried coset evaluated from the polynomial instead of a
/// re-encoded codeword (`math_cuda::whir_coset`).
#[cfg(feature = "cuda")]
pub struct CosetSource(math_cuda::whir_coset::StackSlices);

/// A stack a build without a device never holds. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct CosetSource(std::convert::Infallible);

/// A coset source's openings: one tree over its gathered blocks (block `k` =
/// the leaves `[k·2^kept, (k+1)·2^kept)`, `leaves` in all with the padding),
/// each block's node's position among the kept nodes, and per query its block,
/// its slot in it and its raw values.
pub(crate) struct SourceOpenings<F: math::field::traits::IsField> {
    pub nodes: Vec<crate::whir_commit::Commitment>,
    pub leaves: usize,
    pub positions: Vec<usize>,
    pub slots: Vec<(usize, usize)>,
    pub values: Vec<Vec<math::field::element::FieldElement<F>>>,
}

#[cfg(feature = "cuda")]
impl CosetSource {
    /// The stack `parts` (`(column, offset)` into `store`) make. `None` when
    /// the card declines.
    pub(crate) fn from_resident(
        store: &ResidentColumns,
        parts: &[(usize, usize)],
        num_vars: usize,
        log_blowup: usize,
    ) -> Option<Self> {
        store.here()?;
        math_cuda::whir_coset::StackSlices::from_resident(&store.0, parts, num_vars, log_blowup)
            .ok()
            .map(Self)
    }

    /// Values the codeword would have.
    pub(crate) fn elements(&self) -> usize {
        self.0.elements()
    }

    /// The openings of `leaves` (leaf indices) under kept nodes of `2^kept`
    /// leaves. `None` when the plan is not one the kernels take or the card
    /// declines: the caller re-encodes ([`Self::encode`]).
    pub(crate) fn openings<F>(
        &self,
        log_folding: usize,
        kept: usize,
        leaves: &[usize],
    ) -> Option<SourceOpenings<F>>
    where
        F: math::field::traits::IsField + 'static,
    {
        if coset_decline() != CosetDecline::Off {
            return None;
        }
        let raw: Vec<u64> = leaves.iter().map(|&leaf| leaf as u64).collect();
        let plan = math_cuda::whir_coset::CosetPlan::new(
            self.0.num_vars(),
            self.0.log_blowup(),
            log_folding,
            kept,
            &raw,
        )?;
        let in_place = coset_inplace_in_effect();
        let opened = math_cuda::whir_coset::coset_openings(
            &self.0,
            &plan,
            &raw,
            math_cuda::DeviceHash::Blake3,
            in_place,
        )
        .ok()?;
        match opened.in_place {
            Some(kinds) => {
                COSET_INPLACE_OPENS.fetch_add(1, Ordering::Relaxed);
                COSET_ZERO_TILES.fetch_add(kinds.zero, Ordering::Relaxed);
                COSET_MIXED_TILES.fetch_add(kinds.mixed, Ordering::Relaxed);
            }
            None if in_place => {
                COSET_INPLACE_ASSEMBLED.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
        let slots = raw
            .iter()
            .map(|&leaf| plan.slot_of(leaf))
            .collect::<Option<Vec<_>>>()?;
        let block = 1usize << log_folding;
        let values = values_from_raw::<F>(&opened.values, true)?;
        COSET_OPENINGS.fetch_add(1, Ordering::Relaxed);
        Some(SourceOpenings {
            nodes: nodes_in_place(opened.nodes)?,
            leaves: opened.leaves,
            positions: (0..plan.classes().len())
                .map(|q| plan.block_position(q))
                .collect(),
            slots,
            values: values.chunks_exact(block).map(<[_]>::to_vec).collect(),
        })
    }

    /// The whole codeword, re-encoded: the fallback. Counted. A card that
    /// declines leaves its reason for the host fallback's line
    /// ([`note_open_host_reencode`]).
    pub(crate) fn encode(&self) -> Option<DeviceCodeword> {
        if coset_decline() == CosetDecline::Everything {
            note_card_decline(|| "declined by a test".to_string());
            return None;
        }
        note_coset_fallback();
        match self.0.encode(false) {
            Ok(codeword) => Some(DeviceCodeword(codeword)),
            Err(e) => {
                note_card_decline(|| format!("{e:?}"));
                None
            }
        }
    }
}

/// The codewords of a round-0 tree's stacks encoded on the HOST: the last
/// fallback of an opening, when the card has room neither for the coset
/// openings nor for a re-encode. One encoder a tree: its stacks share a domain,
/// so the twiddles are built once. The transform is the host commit's
/// (`encode(lift_coefficients(·))`, [`crate::whir::LiftEncoder`]), so the
/// values are the committed ones; each stack is read back into a vector the
/// size of its codeword and encoded there, so a stack holds one codeword and
/// the twiddles on the host (≈ 4 GiB at a `2^27` stack, blowup 2), and the
/// caller keeps only the blocks it opens before the next stack.
#[cfg(feature = "cuda")]
pub(crate) struct HostReencoder {
    encoder: crate::whir::LiftEncoder<math::field::goldilocks::GoldilocksField>,
    num_vars: usize,
    log_blowup: usize,
}

#[cfg(feature = "cuda")]
impl HostReencoder {
    /// An encoder for `stacks`, which must share one shape.
    pub(crate) fn for_stacks(stacks: &[&CosetSource]) -> Result<Self, crate::Error> {
        let first = stacks.first().ok_or(crate::Error::DeviceFailed {
            stage: "a round-0 host re-encode of no stacks",
        })?;
        let (num_vars, log_blowup) = (first.0.num_vars(), first.0.log_blowup());
        if stacks
            .iter()
            .any(|s| s.0.num_vars() != num_vars || s.0.log_blowup() != log_blowup)
        {
            return Err(crate::Error::DeviceFailed {
                stage: "a round-0 host re-encode over stacks of different shapes",
            });
        }
        Ok(Self {
            encoder: crate::whir::LiftEncoder::new(num_vars + log_blowup)?,
            num_vars,
            log_blowup,
        })
    }

    /// The stack's codeword, canonical, in `F` (Goldilocks only).
    pub(crate) fn reencode<F>(
        &self,
        stack: &CosetSource,
    ) -> Result<Vec<math::field::element::FieldElement<F>>, crate::Error>
    where
        F: math::field::traits::IsField + 'static,
    {
        use math::field::element::FieldElement;
        use math::field::goldilocks::GoldilocksField as Gl;
        if std::any::TypeId::of::<F>() != std::any::TypeId::of::<Gl>() {
            return Err(crate::Error::DeviceFailed {
                stage: "a round-0 host re-encode of a field other than Goldilocks",
            });
        }
        let raw = stack
            .0
            .to_host_with_capacity(self.encoder.size())
            .map_err(|_| crate::Error::DeviceFailed {
                stage: "reading a round-0 stack back to the host",
            })?;
        // In place: the limbs become field elements in the same allocation.
        let evals: Vec<FieldElement<Gl>> = raw
            .into_iter()
            .map(|limb| FieldElement::<Gl>::from_raw(canonical_limb(limb)))
            .collect();
        let mut codeword = self.encoder.encode(evals)?;
        for value in codeword.iter_mut() {
            *value = FieldElement::<Gl>::from_raw(canonical_limb(*value.value()));
        }
        let any: Box<dyn std::any::Any> = Box::new(codeword);
        any.downcast::<Vec<FieldElement<F>>>()
            .map(|codeword| *codeword)
            .map_err(|_| crate::Error::DeviceFailed {
                stage: "a round-0 host re-encode of a field other than Goldilocks",
            })
    }

    /// The stacks' `2^num_vars` and blowup, for the fallback's line.
    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.num_vars, self.log_blowup)
    }
}

/// Which round-0 rungs the card declines for a test (`force_coset_decline`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CosetDecline {
    /// None: the card serves what it can (production).
    Off,
    /// The coset openings: a retired tree's opening re-encodes on the card.
    Openings,
    /// The coset openings and the card re-encode: the host does it.
    Everything,
    /// The coset openings and the card's re-encode of every stack at once: the card re-encodes
    /// one stack at a time (a card with room for one codeword, not all).
    AllAtOnce,
}

/// Test only: [`CosetDecline`] as a `u8` (0 off, 1 openings, 2 everything).
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static DECLINE_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// What a test asked the card to decline (`force_coset_decline`).
#[cfg(feature = "cuda")]
fn coset_decline() -> CosetDecline {
    match test_setting!(DECLINE_FOR_TEST.load(Ordering::Relaxed), 0) {
        1 => CosetDecline::Openings,
        2 => CosetDecline::Everything,
        3 => CosetDecline::AllAtOnce,
        _ => CosetDecline::Off,
    }
}

/// Whether a test asked the card to decline re-encoding every stack of a tree at once
/// ([`CosetDecline::AllAtOnce`]).
#[cfg(feature = "cuda")]
pub(crate) fn declines_all_at_once() -> bool {
    coset_decline() == CosetDecline::AllAtOnce
}

/// No device: nothing to decline.
#[cfg(not(feature = "cuda"))]
pub(crate) fn declines_all_at_once() -> bool {
    false
}

/// Puts the previous [`CosetDecline`] back when dropped, so a test that
/// panics between arming and restoring leaves nothing armed for the next.
#[doc(hidden)]
#[must_use = "the decline lasts while the guard lives"]
#[cfg(any(test, feature = "test-faults"))]
pub struct CosetDeclineGuard {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    previous: CosetDecline,
}

#[cfg(any(test, feature = "test-faults"))]
impl Drop for CosetDeclineGuard {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        store_coset_decline(self.previous);
    }
}

#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
fn store_coset_decline(mode: CosetDecline) {
    let raw = match mode {
        CosetDecline::Off => 0,
        CosetDecline::Openings => 1,
        CosetDecline::Everything => 2,
        CosetDecline::AllAtOnce => 3,
    };
    DECLINE_FOR_TEST.store(raw, Ordering::Relaxed);
}

/// Test only, not for production callers: makes the card decline the round-0
/// rungs `mode` names, as a card with no room does, until the returned guard
/// drops. For a test that runs alone in its process.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_coset_decline(mode: CosetDecline) -> CosetDeclineGuard {
    let previous = coset_decline();
    store_coset_decline(mode);
    CosetDeclineGuard { previous }
}

/// Round-0 openings whose codewords the host re-encoded
/// ([`HostReencoder`]): the trees, the stacks and the seconds they took.
static OPEN_HOST_REENCODE_TREES: AtomicU64 = AtomicU64::new(0);
static OPEN_HOST_REENCODE_STACKS: AtomicU64 = AtomicU64::new(0);
static OPEN_HOST_REENCODE_NANOS: AtomicU64 = AtomicU64::new(0);

/// `(trees, stacks, seconds)` of round-0 openings the host re-encoded.
pub fn open_host_reencodes() -> (u64, u64, f64) {
    (
        OPEN_HOST_REENCODE_TREES.load(Ordering::Relaxed),
        OPEN_HOST_REENCODE_STACKS.load(Ordering::Relaxed),
        OPEN_HOST_REENCODE_NANOS.load(Ordering::Relaxed) as f64 * 1e-9,
    )
}

/// Why the card last declined a round-0 re-encode, for the host fallback's
/// line; taken by it.
#[cfg(feature = "cuda")]
static CARD_DECLINE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

#[cfg(feature = "cuda")]
fn note_card_decline(reason: impl FnOnce() -> String) {
    if let Ok(mut last) = CARD_DECLINE.lock() {
        *last = Some(reason());
    }
}

/// [`OPEN_HOST_REENCODE_NANOS`] so far: the host re-encodes' nanoseconds.
pub(crate) fn open_host_reencode_nanos() -> u64 {
    OPEN_HOST_REENCODE_NANOS.load(Ordering::Relaxed)
}

/// The host fallback line's reason: the card rung that declined, with the
/// card's own error when it left one ([`note_card_decline`]). Never empty.
pub(crate) fn reencode_reason(declined: &str, card: Option<String>) -> String {
    match card {
        Some(error) => format!("{declined}: {error}"),
        None => declined.to_string(),
    }
}

/// Counts a round-0 opening the host re-encoded and prints one line for it:
/// how many stacks of what shape, the seconds, which card rung declined and
/// why, and the ledger beside it — so a card fault does not read as a full
/// card.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn note_open_host_reencode(
    stacks: usize,
    shape: (usize, usize),
    seconds: f64,
    declined: &str,
) {
    let trees = OPEN_HOST_REENCODE_TREES.fetch_add(1, Ordering::Relaxed) + 1;
    OPEN_HOST_REENCODE_STACKS.fetch_add(stacks as u64, Ordering::Relaxed);
    OPEN_HOST_REENCODE_NANOS.fetch_add((seconds * 1e9) as u64, Ordering::Relaxed);
    #[cfg(feature = "cuda")]
    let card = CARD_DECLINE.lock().ok().and_then(|mut last| last.take());
    #[cfg(not(feature = "cuda"))]
    let card = None;
    let reason = reencode_reason(declined, card);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "[whir] a round-0 opening re-encoded {stacks} stack(s) of 2^{} at blowup 2^{} on the HOST in \
         {seconds:.2} s; the card declined: {reason} (ledger {:.2} of {:.2} GiB promised); round-0 \
         openings re-encoded on the host {trees}",
        shape.0,
        shape.1,
        gib(ledger_reserved()),
        gib(reserve_budget()),
    );
}

#[cfg(not(feature = "cuda"))]
impl CosetSource {
    pub(crate) fn from_resident(
        _store: &ResidentColumns,
        _parts: &[(usize, usize)],
        _num_vars: usize,
        _log_blowup: usize,
    ) -> Option<Self> {
        None
    }

    pub(crate) fn elements(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn openings<F>(
        &self,
        _log_folding: usize,
        _kept: usize,
        _leaves: &[usize],
    ) -> Option<SourceOpenings<F>>
    where
        F: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn encode(&self) -> Option<DeviceCodeword> {
        match self.0 {}
    }
}

/// No device: no stack to re-encode ([`CosetSource`] is uninhabited).
#[cfg(not(feature = "cuda"))]
pub(crate) struct HostReencoder(std::convert::Infallible);

#[cfg(not(feature = "cuda"))]
impl HostReencoder {
    pub(crate) fn for_stacks(stacks: &[&CosetSource]) -> Result<Self, crate::Error> {
        match stacks.first() {
            Some(stack) => match stack.0 {},
            None => Err(crate::Error::DeviceFailed {
                stage: "a round-0 host re-encode of no stacks",
            }),
        }
    }

    pub(crate) fn reencode<F>(
        &self,
        _stack: &CosetSource,
    ) -> Result<Vec<math::field::element::FieldElement<F>>, crate::Error>
    where
        F: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn shape(&self) -> (usize, usize) {
        match self.0 {}
    }
}

/// A codeword the device holds: the commit leaves one there and the chain
/// folds it there, so the array itself never crosses the bus.
#[cfg(feature = "cuda")]
pub struct DeviceCodeword(math_cuda::whir::DeviceCodeword);

/// A codeword a commit declined to keep. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct DeviceCodeword(std::convert::Infallible);

#[cfg(feature = "cuda")]
impl std::fmt::Debug for DeviceCodeword {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceCodeword")
            .field("elements", &self.0.elements())
            .field("base", &self.0.is_base())
            .finish()
    }
}

#[cfg(not(feature = "cuda"))]
impl std::fmt::Debug for DeviceCodeword {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {}
    }
}

/// The same, over a stacked polynomial given as the columns it is made of.
///
/// The parts go straight into the device buffer, so what the host would have
/// assembled first — a copy of every byte about to be uploaded — is never
/// built. `parts` is `(column, offset in elements)`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_parts<F>(
    parts: &[(&dyn crate::narrow::HostColumn<F>, usize)],
    log_evals: usize,
    log_blowup: usize,
    log_folding: usize,
    transient: bool,
    leaves: crate::whir_commit::LeafOrder,
) -> Option<(DeviceCodeword, crate::whir_commit::Commitment)>
where
    F: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField;

    if std::any::TypeId::of::<F>() != std::any::TypeId::of::<GoldilocksField>() {
        return None;
    }
    if (1usize << log_evals) << log_blowup < COMMIT_THRESHOLD {
        return None;
    }
    if whir_commit_declined() {
        return None;
    }
    // A part past the end would be an out-of-bounds device write.
    if parts
        .iter()
        .any(|(column, offset)| offset + column.rows() > (1usize << log_evals))
    {
        return None;
    }
    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    let raw: Vec<(&[u64], usize)> = parts
        .iter()
        .map(|(column, offset)| unsafe {
            let column = column.host();
            (
                core::slice::from_raw_parts(column.evals().as_ptr() as *const u64, column.len()),
                *offset,
            )
        })
        .collect();
    // No device is a decline, not an error: the device is asked only once one
    // exists (a GPU-less `cuda` build fails here on every commit).
    math_cuda::device::backend().ok()?;
    let (codeword, root) = match math_cuda::whir::commit_codeword_parts_placed(
        &raw,
        log_evals,
        log_blowup,
        log_folding,
        transient,
        math_cuda::DeviceHash::Blake3,
        placement(leaves),
    ) {
        Ok(committed) => committed,
        Err(err) => {
            note_commit_error("parts", log_evals, log_blowup, &err);
            return None;
        }
    };
    COMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
    Some((DeviceCodeword(codeword), root))
}

/// The tree placement of a round-0 leaf order on the card.
#[cfg(feature = "cuda")]
fn placement(leaves: crate::whir_commit::LeafOrder) -> math_cuda::whir::LeafPlacement {
    match leaves {
        crate::whir_commit::LeafOrder::Natural => math_cuda::whir::LeafPlacement::Natural,
        crate::whir_commit::LeafOrder::Coset => math_cuda::whir::LeafPlacement::Reversed,
    }
}

/// The same for parts the card already holds.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_resident(
    store: &ResidentColumns,
    parts: &[(usize, usize)],
    log_evals: usize,
    log_blowup: usize,
    log_folding: usize,
    transient: bool,
    leaves: crate::whir_commit::LeafOrder,
) -> Option<(DeviceCodeword, crate::whir_commit::Commitment)> {
    store.here()?;
    if (1usize << log_evals) << log_blowup < COMMIT_THRESHOLD {
        return None;
    }
    if whir_commit_declined() {
        return None;
    }
    // No device is a decline, not an error (see `commit_parts`).
    math_cuda::device::backend().ok()?;
    let (codeword, root) = match math_cuda::whir::commit_codeword_resident_placed(
        &store.0,
        parts,
        log_evals,
        log_blowup,
        log_folding,
        transient,
        math_cuda::DeviceHash::Blake3,
        placement(leaves),
    ) {
        Ok(committed) => committed,
        Err(err) => {
            note_commit_error("resident", log_evals, log_blowup, &err);
            return None;
        }
    };
    COMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
    Some((DeviceCodeword(codeword), root))
}

/// The codeword [`commit_resident`] would commit, with no tree built: what
/// the block prover's phase B rebuilds for an opening whose root it already
/// holds. Declines exactly where [`commit_resident`] does, so a stack committed
/// on the card is re-encoded on the card.
#[cfg(feature = "cuda")]
pub(crate) fn encode_resident(
    store: &ResidentColumns,
    parts: &[(usize, usize)],
    log_evals: usize,
    log_blowup: usize,
    transient: bool,
    carried: Option<CarriedRoom>,
) -> Option<DeviceCodeword> {
    store.here()?;
    if (1usize << log_evals) << log_blowup < COMMIT_THRESHOLD {
        return None;
    }
    if whir_commit_declined() {
        return None;
    }
    math_cuda::device::backend().ok()?;
    match math_cuda::whir::encode_codeword_resident_carrying(
        &store.0, parts, log_evals, log_blowup, transient, carried,
    ) {
        Ok(codeword) => Some(DeviceCodeword(codeword)),
        Err(err) => {
            note_commit_error("encode resident", log_evals, log_blowup, &err);
            None
        }
    }
}

/// [`encode_resident`] over columns the host holds, as [`commit_parts`].
#[cfg(feature = "cuda")]
pub(crate) fn encode_parts<F>(
    parts: &[(&dyn crate::narrow::HostColumn<F>, usize)],
    log_evals: usize,
    log_blowup: usize,
    transient: bool,
    carried: Option<CarriedRoom>,
) -> Option<DeviceCodeword>
where
    F: math::field::traits::IsField + 'static,
{
    if (1usize << log_evals) << log_blowup < COMMIT_THRESHOLD || whir_commit_declined() {
        return None;
    }
    let raw = host_stack_parts(parts, log_evals)?;
    math_cuda::device::backend().ok()?;
    match math_cuda::whir::encode_codeword_parts_carrying(
        &raw, log_evals, log_blowup, transient, carried,
    ) {
        Ok(codeword) => Some(DeviceCodeword(codeword)),
        Err(err) => {
            note_commit_error("encode parts", log_evals, log_blowup, &err);
            None
        }
    }
}

#[cfg(feature = "cuda")]
fn host_stack_parts<'a, F>(
    parts: &[(&'a dyn crate::narrow::HostColumn<F>, usize)],
    log_evals: usize,
) -> Option<Vec<(&'a [u64], usize)>>
where
    F: math::field::traits::IsField + 'static,
{
    use math::field::goldilocks::GoldilocksField;

    if std::any::TypeId::of::<F>() != std::any::TypeId::of::<GoldilocksField>() {
        return None;
    }
    if parts
        .iter()
        .any(|(column, offset)| offset + column.rows() > (1usize << log_evals))
    {
        return None;
    }
    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    Some(
        parts
            .iter()
            .map(|(column, offset)| unsafe {
                let column = column.host();
                (
                    core::slice::from_raw_parts(
                        column.evals().as_ptr() as *const u64,
                        column.len(),
                    ),
                    *offset,
                )
            })
            .collect(),
    )
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn encode_resident(
    _store: &ResidentColumns,
    _parts: &[(usize, usize)],
    _log_evals: usize,
    _log_blowup: usize,
    _transient: bool,
    _carried: Option<CarriedRoom>,
) -> Option<DeviceCodeword> {
    None
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn encode_parts<F>(
    _parts: &[(&dyn crate::narrow::HostColumn<F>, usize)],
    _log_evals: usize,
    _log_blowup: usize,
    _transient: bool,
    _carried: Option<CarriedRoom>,
) -> Option<DeviceCodeword>
where
    F: math::field::traits::IsField + 'static,
{
    None
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_resident(
    _store: &ResidentColumns,
    _parts: &[(usize, usize)],
    _log_evals: usize,
    _log_blowup: usize,
    _log_folding: usize,
    _transient: bool,
    _leaves: crate::whir_commit::LeafOrder,
) -> Option<(DeviceCodeword, crate::whir_commit::Commitment)> {
    None
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_parts<F>(
    _parts: &[(&dyn crate::narrow::HostColumn<F>, usize)],
    _log_evals: usize,
    _log_blowup: usize,
    _log_folding: usize,
    _transient: bool,
    _leaves: crate::whir_commit::LeafOrder,
) -> Option<(DeviceCodeword, crate::whir_commit::Commitment)>
where
    F: math::field::traits::IsField + 'static,
{
    None
}

#[cfg(feature = "cuda")]
impl DeviceCodeword {
    pub(crate) fn elements(&self) -> usize {
        self.0.elements()
    }

    /// Folds it `alphas.len()` times, leaving the result on device too.
    pub(crate) fn fold<F, N>(
        &self,
        generator: &math::field::element::FieldElement<F>,
        alphas: &[math::field::element::FieldElement<N>],
    ) -> Option<Self>
    where
        F: math::field::traits::IsField + 'static,
        N: math::field::traits::IsField + 'static,
    {
        let (two_inv, g_invs, raw_alphas) = fold_scalars(generator, alphas)?;
        // ★ Every level in one launch when it fits: the level-by-level fold
        // holds a 2.25× codeword transient beside the committed codeword, the
        // fused one only its output. Raw-identical either way.
        let folded = if fused_fold() && g_invs.len() <= math_cuda::whir::FUSED_MAX_FOLD {
            let folded =
                math_cuda::whir::fold_resident_fused(&self.0, two_inv, &g_invs, &raw_alphas)
                    .ok()?;
            FUSED_FOLD_CALLS.fetch_add(1, Ordering::Relaxed);
            folded
        } else {
            math_cuda::whir::fold_resident(&self.0, two_inv, &g_invs, &raw_alphas).ok()?
        };
        RESIDENT_FOLD_CALLS.fetch_add(1, Ordering::Relaxed);
        Some(Self(folded))
    }

    /// The root of the tree over its fold blocks.
    ///
    /// The tree is kept past this call, inside the codeword's promise and
    /// evictable — whole by default, or its leaf layer under
    /// `whir::whole_trees` off — because the only other thing a proof wants
    /// from it is a path per query, which [`paths`](Self::paths) reads when the
    /// queries are known (see `math_cuda::whir::DeviceCodeword::commit`).
    pub(crate) fn commit(&self, log_folding: usize) -> Option<crate::whir_commit::Commitment> {
        let root = self
            .0
            .commit(log_folding, math_cuda::DeviceHash::Blake3)
            .ok()?;
        COMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
        Some(root)
    }

    /// Waits for this codeword's stream (see
    /// `math_cuda::whir::DeviceCodeword::synchronize`).
    pub(crate) fn synchronize(&self) -> bool {
        self.0.synchronize().is_ok()
    }

    /// The tree's first `nodes` nodes (its top levels, root first), brought
    /// home — what a commitment that lets its codeword go keeps.
    pub(crate) fn top_nodes(
        &self,
        log_folding: usize,
        nodes: usize,
    ) -> Option<Vec<crate::whir_commit::Commitment>> {
        let bytes = self
            .0
            .top_nodes_to_host(log_folding, math_cuda::DeviceHash::Blake3, nodes)
            .ok()?;
        nodes_in_place(bytes)
    }

    /// One authentication path per index, against the same tree.
    pub(crate) fn paths(
        &self,
        log_folding: usize,
        indices: &[usize],
    ) -> Option<Vec<Vec<crate::whir_commit::Commitment>>> {
        let leaves = self.0.elements() >> log_folding;
        if indices.iter().any(|index| *index >= leaves) {
            return None;
        }
        let positions: Vec<u32> = indices.iter().map(|index| *index as u32).collect();
        let bytes = self
            .0
            .paths(log_folding, &positions, math_cuda::DeviceHash::Blake3)
            .ok()?;
        let nodes = nodes_in_place(bytes)?;
        Some(
            nodes
                .chunks_exact(path_len(leaves))
                .map(<[_]>::to_vec)
                .collect(),
        )
    }

    /// [`paths`](Self::paths) and the tree's Merkle cap at `cap_height` (its
    /// `2^cap_height` nodes that height below the root, left to right), both
    /// from ONE rebuild of the tree — so the cap and the paths are of the same
    /// tree, whether its leaf layer was hashed or served from retention.
    pub(crate) fn paths_and_cap(
        &self,
        log_folding: usize,
        indices: &[usize],
        cap_height: usize,
    ) -> Option<PathsAndCap> {
        let leaves = self.0.elements() >> log_folding;
        let depth = leaves.trailing_zeros() as usize;
        if indices.iter().any(|index| *index >= leaves) || cap_height > depth {
            return None;
        }
        let positions: Vec<u32> = indices.iter().map(|index| *index as u32).collect();
        let (bytes, cap_bytes) = self
            .0
            .paths_and_cap(
                log_folding,
                &positions,
                cap_height,
                math_cuda::DeviceHash::Blake3,
            )
            .ok()?;
        let nodes = nodes_in_place(bytes)?;
        // `2^c` nodes: copied rather than reinterpreted in place, because a
        // cap is a few hundred bytes and its allocation's capacity is not ours
        // to vouch for.
        let len = crypto::merkle_tree::cap::cap_len(depth, cap_height)?;
        if cap_bytes.len() != crate::whir_hash::WHIR_DIGEST_BYTES * len {
            return None;
        }
        let cap: Vec<crate::whir_commit::Commitment> = cap_bytes
            .chunks_exact(crate::whir_hash::WHIR_DIGEST_BYTES)
            .map(|node| <crate::whir_commit::Commitment>::try_from(node).ok())
            .collect::<Option<_>>()?;
        if cap.len() != len {
            return None;
        }
        Some((
            nodes
                .chunks_exact(path_len(leaves))
                .map(<[_]>::to_vec)
                .collect(),
            cap,
        ))
    }

    /// The blocks `indices` open, gathered where they lie — one launch and one
    /// copy back for the whole round.
    pub(crate) fn cosets<F>(
        &self,
        indices: &[usize],
        num_leaves: usize,
        block: usize,
    ) -> Option<Vec<Vec<math::field::element::FieldElement<F>>>>
    where
        F: math::field::traits::IsField + 'static,
    {
        let indices: Vec<u64> = indices.iter().map(|index| *index as u64).collect();
        let raw = self.0.cosets(&indices, num_leaves, block).ok()?;
        let values = values_from_raw::<F>(&raw, self.0.is_base())?;
        Some(values.chunks_exact(block).map(<[_]>::to_vec).collect())
    }

    /// The subtrees of `blocks` (each `2^dropped` consecutive leaves), hashed
    /// and built where the codeword lies: one tree over the gathered leaves in
    /// the host node layout, the blocks' roots `dropped` levels above its
    /// leaves (see `math_cuda::whir::DeviceCodeword::block_subtrees`).
    pub(crate) fn block_subtrees(
        &self,
        log_folding: usize,
        blocks: &[usize],
        dropped: usize,
        leaves: crate::whir_commit::LeafOrder,
    ) -> Option<Vec<crate::whir_commit::Commitment>> {
        let blocks: Vec<u64> = blocks.iter().map(|block| *block as u64).collect();
        let bytes = self
            .0
            .block_subtrees_placed(
                log_folding,
                &blocks,
                dropped,
                math_cuda::DeviceHash::Blake3,
                placement(leaves),
            )
            .ok()?;
        nodes_in_place(bytes).map(short_subtrees_for_test)
    }

    /// Whether the tree this codeword builds puts its leaves in `leaves`.
    pub(crate) fn placed_in(&self, leaves: crate::whir_commit::LeafOrder) -> bool {
        self.0.placement() == placement(leaves)
    }

    /// Its first value, which is what the last fold leaves behind.
    pub(crate) fn first<F>(&self) -> Option<math::field::element::FieldElement<F>>
    where
        F: math::field::traits::IsField + 'static,
    {
        let raw = self.0.first().ok()?;
        values_from_raw(&raw, false)?.into_iter().next()
    }

    /// Every value, brought home (canonical): for a grouped round-0 successor
    /// whose polynomials' folds did not all land on the card.
    pub(crate) fn values<F>(&self) -> Option<Vec<math::field::element::FieldElement<F>>>
    where
        F: math::field::traits::IsField + 'static,
    {
        let raw = self.0.to_host().ok()?;
        values_from_raw(&raw, self.0.is_base())
    }
}

/// `two_inv`, each level's inverse generator, and the challenges as limbs.
#[cfg(feature = "cuda")]
fn fold_scalars<F, N>(
    generator: &math::field::element::FieldElement<F>,
    alphas: &[math::field::element::FieldElement<N>],
) -> Option<(u64, Vec<u64>, Vec<u64>)>
where
    F: math::field::traits::IsField + 'static,
    N: math::field::traits::IsField + 'static,
{
    use math::field::element::FieldElement;
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if TypeId::of::<F>() != TypeId::of::<Gl>()
        || TypeId::of::<N>() != TypeId::of::<DeviceExtension>()
    {
        return None;
    }
    if alphas.is_empty() {
        return None;
    }
    // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
    let generator = unsafe { *(generator as *const _ as *const u64) };
    let generator = FieldElement::<Gl>::from_raw(generator);
    let two_inv = *FieldElement::<Gl>::from(2u64).inv().ok()?.value();
    let mut g_inv = generator.inv().ok()?;
    let mut g_invs = Vec::with_capacity(alphas.len());
    for _ in 0..alphas.len() {
        g_invs.push(*g_inv.value());
        g_inv = g_inv.square();
    }
    let mut raw = Vec::with_capacity(alphas.len() * EXT_DEGREE);
    for alpha in alphas {
        raw.extend_from_slice(&extension_raw(alpha)?);
    }
    Some((two_inv, g_invs, raw))
}

/// Limbs as field elements, one `u64` each for a base codeword and three for
/// an extension one, canonical ([`canonical_limb`]).
#[cfg(feature = "cuda")]
fn values_from_raw<F>(raw: &[u64], base: bool) -> Option<Vec<math::field::element::FieldElement<F>>>
where
    F: math::field::traits::IsField + 'static,
{
    use math::field::element::FieldElement;
    use math::field::goldilocks::GoldilocksField as Gl;
    use std::any::TypeId;

    if base {
        if TypeId::of::<F>() != TypeId::of::<Gl>() {
            return None;
        }
        return Some(
            raw.iter()
                .map(|limb| {
                    let value = FieldElement::<Gl>::from_raw(canonical_limb(*limb));
                    // SAFETY: `F == Gl`, checked above; same representation.
                    unsafe {
                        core::mem::transmute_copy::<FieldElement<Gl>, FieldElement<F>>(&value)
                    }
                })
                .collect(),
        );
    }
    if TypeId::of::<F>() != TypeId::of::<DeviceExtension>() {
        return None;
    }
    Some(
        raw.chunks_exact(EXT_DEGREE)
            .map(extension_from_raw::<F>)
            .collect(),
    )
}

#[cfg(not(feature = "cuda"))]
impl DeviceCodeword {
    pub(crate) fn elements(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn top_nodes(
        &self,
        _log_folding: usize,
        _nodes: usize,
    ) -> Option<Vec<crate::whir_commit::Commitment>> {
        match self.0 {}
    }

    pub(crate) fn synchronize(&self) -> bool {
        match self.0 {}
    }

    pub(crate) fn fold<F, N>(
        &self,
        _generator: &math::field::element::FieldElement<F>,
        _alphas: &[math::field::element::FieldElement<N>],
    ) -> Option<Self>
    where
        F: math::field::traits::IsField + 'static,
        N: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn commit(&self, _log_folding: usize) -> Option<crate::whir_commit::Commitment> {
        match self.0 {}
    }

    pub(crate) fn paths(
        &self,
        _log_folding: usize,
        _indices: &[usize],
    ) -> Option<Vec<Vec<crate::whir_commit::Commitment>>> {
        match self.0 {}
    }

    pub(crate) fn paths_and_cap(
        &self,
        _log_folding: usize,
        _indices: &[usize],
        _cap_height: usize,
    ) -> Option<PathsAndCap> {
        match self.0 {}
    }

    pub(crate) fn cosets<F>(
        &self,
        _indices: &[usize],
        _num_leaves: usize,
        _block: usize,
    ) -> Option<Vec<Vec<math::field::element::FieldElement<F>>>>
    where
        F: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn block_subtrees(
        &self,
        _log_folding: usize,
        _blocks: &[usize],
        _dropped: usize,
        _leaves: crate::whir_commit::LeafOrder,
    ) -> Option<Vec<crate::whir_commit::Commitment>> {
        match self.0 {}
    }

    pub(crate) fn placed_in(&self, _leaves: crate::whir_commit::LeafOrder) -> bool {
        match self.0 {}
    }

    pub(crate) fn first<F>(&self) -> Option<math::field::element::FieldElement<F>>
    where
        F: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }

    pub(crate) fn values<F>(&self) -> Option<Vec<math::field::element::FieldElement<F>>>
    where
        F: math::field::traits::IsField + 'static,
    {
        match self.0 {}
    }
}

/// A joint round-0 tree the card built over a grouped run's codewords
/// (`whir_chain::Round0Trees::One`, [`commit_joint`]): its node buffer, held
/// on the card until the commitment is retired or opened.
#[cfg(feature = "cuda")]
pub struct JointTree(math_cuda::whir::JointTree);

/// A joint tree a build without a device never holds. Never constructed.
#[cfg(not(feature = "cuda"))]
pub struct JointTree(std::convert::Infallible);

impl std::fmt::Debug for JointTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JointTree").finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl JointTree {
    /// Siblings a path of the tree holds.
    fn path_len(&self) -> usize {
        path_len(self.0.num_leaves())
    }

    /// The tree's first `nodes` nodes (whole top levels, root first), home.
    pub(crate) fn top_nodes(&self, nodes: usize) -> Option<Vec<crate::whir_commit::Commitment>> {
        nodes_in_place(self.0.top_nodes_to_host(nodes).ok()?)
    }

    /// One authentication path per tree position.
    pub(crate) fn paths(
        &self,
        indices: &[usize],
    ) -> Option<Vec<Vec<crate::whir_commit::Commitment>>> {
        let leaves = self.0.num_leaves();
        if indices.iter().any(|index| *index >= leaves) {
            return None;
        }
        let positions: Vec<u32> = indices.iter().map(|index| *index as u32).collect();
        let nodes = nodes_in_place(self.0.paths(&positions).ok()?)?;
        Some(
            nodes
                .chunks_exact(self.path_len())
                .map(<[_]>::to_vec)
                .collect(),
        )
    }

    /// [`Self::paths`] and the tree's cap at `cap_height`.
    pub(crate) fn paths_and_cap(
        &self,
        indices: &[usize],
        cap_height: usize,
    ) -> Option<PathsAndCap> {
        let leaves = self.0.num_leaves();
        let depth = leaves.trailing_zeros() as usize;
        if indices.iter().any(|index| *index >= leaves) || cap_height > depth {
            return None;
        }
        let positions: Vec<u32> = indices.iter().map(|index| *index as u32).collect();
        let (bytes, cap_bytes) = self.0.paths_and_cap(&positions, cap_height).ok()?;
        let nodes = nodes_in_place(bytes)?;
        let len = crypto::merkle_tree::cap::cap_len(depth, cap_height)?;
        if cap_bytes.len() != crate::whir_hash::WHIR_DIGEST_BYTES * len {
            return None;
        }
        let cap: Vec<crate::whir_commit::Commitment> = cap_bytes
            .chunks_exact(crate::whir_hash::WHIR_DIGEST_BYTES)
            .map(|node| <crate::whir_commit::Commitment>::try_from(node).ok())
            .collect::<Option<_>>()?;
        Some((
            nodes
                .chunks_exact(self.path_len())
                .map(<[_]>::to_vec)
                .collect(),
            cap,
        ))
    }
}

#[cfg(not(feature = "cuda"))]
impl JointTree {
    pub(crate) fn top_nodes(&self, _nodes: usize) -> Option<Vec<crate::whir_commit::Commitment>> {
        match self.0 {}
    }

    pub(crate) fn paths(
        &self,
        _indices: &[usize],
    ) -> Option<Vec<Vec<crate::whir_commit::Commitment>>> {
        match self.0 {}
    }

    pub(crate) fn paths_and_cap(
        &self,
        _indices: &[usize],
        _cap_height: usize,
    ) -> Option<PathsAndCap> {
        match self.0 {}
    }
}

/// ONE round-0 tree over a grouped run's `codewords`, which the card holds
/// (`math_cuda::whir::commit_joint`): the tree, kept there, and its root.
/// `None` when the card declines (the caller commits on the host).
#[cfg(feature = "cuda")]
pub(crate) fn commit_joint(
    codewords: &[DeviceCodeword],
    log_folding: usize,
    leaves: crate::whir_commit::LeafOrder,
) -> Option<(JointTree, crate::whir_commit::Commitment)> {
    let held: Vec<&math_cuda::whir::DeviceCodeword> = codewords.iter().map(|c| &c.0).collect();
    match math_cuda::whir::commit_joint(
        &held,
        log_folding,
        math_cuda::DeviceHash::Blake3,
        placement(leaves),
    ) {
        Ok((tree, root)) => {
            COMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
            Some((JointTree(tree), root))
        }
        Err(err) => {
            let log = codewords
                .first()
                .map_or(0, |c| c.0.elements().trailing_zeros() as usize);
            note_commit_error("joint", log, 0, &err);
            None
        }
    }
}

/// [`commit_joint`] one codeword at a time
/// ([`math_cuda::whir::commit_joint_streamed`]): `encode(k, carried)` gives the
/// run's codeword `k` of `blocks`, each `2^log_elements` values, and each goes
/// before the next is encoded; its promise is `carried` into the next encode
/// ([`encode_resident`], [`encode_parts`]), so the run keeps one codeword's
/// room from its first encode to its last step. `None` when the fold block is
/// under 8 values, or the card declines
/// (an encode, or the tree): the caller commits as before.
#[cfg(feature = "cuda")]
pub(crate) fn commit_joint_streamed(
    blocks: usize,
    log_elements: usize,
    log_folding: usize,
    leaves: crate::whir_commit::LeafOrder,
    mut encode: impl FnMut(usize, Option<CarriedRoom>) -> Option<DeviceCodeword>,
) -> Option<(JointTree, crate::whir_commit::Commitment)> {
    if log_folding < 3 {
        return None;
    }
    // The quiet declines every card commit checks first
    // ([`encode_resident`]): nothing is allocated for a commit that would not
    // run on the card.
    if (1usize << log_elements) < COMMIT_THRESHOLD
        || whir_commit_declined()
        || math_cuda::device::backend().is_err()
    {
        return None;
    }
    let decline_at = test_setting!(STREAMED_DECLINE_AT.load(Ordering::Relaxed), u64::MAX);
    let mut declined = false;
    let built = math_cuda::whir::commit_joint_streamed(
        blocks,
        1usize << log_elements,
        log_folding,
        math_cuda::DeviceHash::Blake3,
        placement(leaves),
        |k, carried| {
            // Test only: another caller asks the ledger between two steps.
            if k > 0 {
                probe_streamed_gap();
            }
            match (k as u64 != decline_at)
                .then(|| encode(k, carried))
                .flatten()
            {
                Some(codeword) => Some(codeword.0),
                None => {
                    declined = true;
                    None
                }
            }
        },
    );
    match built {
        Ok((tree, root)) => {
            COMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
            Some((JointTree(tree), root))
        }
        Err(err) => {
            // An encode that declined was counted where it declined.
            if !declined {
                let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                let (reserved, budget) = (ledger_reserved(), reserve_budget());
                note_device_error(&COMMIT_ERRORS, "commit errors", || {
                    format!(
                        "device streamed joint commit of {blocks} codewords of 2^{log_elements} \
                         failed: {err:?}; the batched commit is next (ledger {:.2} of {:.2} GiB \
                         promised)",
                        gib(reserved),
                        gib(budget)
                    )
                });
            }
            None
        }
    }
}

/// Stream the retired stacks into their joint BLAKE3 tree.
pub(crate) fn commit_joint_streamed_stacks<F>(
    polys: &[crate::whir_chain::Stacked<'_, F>],
    log_evals: usize,
    log_blowup: usize,
    log_folding: usize,
    transient: bool,
    leaves: crate::whir_commit::LeafOrder,
) -> Option<(JointTree, crate::whir_commit::Commitment)>
where
    F: math::field::traits::IsField + 'static,
{
    let log_elements = log_evals + log_blowup;
    #[cfg(feature = "cuda")]
    if math_cuda::whir::ntt_last_pass_hashes(log_elements as u32, log_folding, log_blowup) {
        if (1usize << log_elements) < COMMIT_THRESHOLD || whir_commit_declined() {
            return None;
        }
        math_cuda::device::backend().ok()?;
        let decline_at = test_setting!(STREAMED_DECLINE_AT.load(Ordering::Relaxed), u64::MAX);
        let mut declined = false;
        let built = math_cuda::whir::commit_joint_streamed_encoded(
            polys.len(),
            1usize << log_elements,
            log_folding,
            math_cuda::DeviceHash::Blake3,
            placement(leaves),
            |k, carried, step| {
                if k > 0 {
                    probe_streamed_gap();
                }
                if k as u64 != decline_at {
                    let poly = &polys[k];
                    match &poly.resident {
                        Some((store, parts)) if store.here().is_some() => {
                            return step
                                .encode_resident(&store.0, parts, log_blowup, transient, carried)
                                .map(Some);
                        }
                        None => {
                            if let Some(parts) = host_stack_parts(&poly.parts, log_evals) {
                                return step
                                    .encode_parts(&parts, log_blowup, transient, carried)
                                    .map(Some);
                            }
                        }
                        _ => {}
                    }
                }
                declined = true;
                Ok(None)
            },
        );
        return match built {
            Ok((tree, root)) => {
                COMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
                Some((JointTree(tree), root))
            }
            Err(err) => {
                if !declined {
                    note_commit_error("streamed NTT leaves", log_evals, log_blowup, &err);
                }
                None
            }
        };
    }
    commit_joint_streamed(
        polys.len(),
        log_elements,
        log_folding,
        leaves,
        |k, carried| match &polys[k].resident {
            Some((store, parts)) => {
                encode_resident(store, parts, log_evals, log_blowup, transient, carried)
            }
            None => encode_parts(&polys[k].parts, log_evals, log_blowup, transient, carried),
        },
    )
}

/// Test only: the streamed commit's encode of codeword `k` declines (`u64::MAX`:
/// none) — a card out of room after step 0.
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static STREAMED_DECLINE_AT: AtomicU64 = AtomicU64::new(u64::MAX);

/// Restores the previous `force_streamed_decline_at` when dropped.
#[doc(hidden)]
#[must_use = "the decline lasts while the guard lives"]
#[cfg(any(test, feature = "test-faults"))]
pub struct StreamedDeclineGuard(#[cfg_attr(not(feature = "cuda"), allow(dead_code))] u64);

#[cfg(any(test, feature = "test-faults"))]
impl Drop for StreamedDeclineGuard {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        STREAMED_DECLINE_AT.store(self.0, Ordering::Relaxed);
    }
}

/// Test only, not for production callers: the streamed joint commit's encode
/// of codeword `step` declines (`None`: none does) until the guard drops. For
/// a test that runs alone in its process.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_streamed_decline_at(step: Option<usize>) -> StreamedDeclineGuard {
    let at = step.map_or(u64::MAX, |s| s as u64);
    StreamedDeclineGuard(STREAMED_DECLINE_AT.swap(at, Ordering::Relaxed))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn commit_joint_streamed(
    _blocks: usize,
    _log_elements: usize,
    _log_folding: usize,
    _leaves: crate::whir_commit::LeafOrder,
    _encode: impl FnMut(usize, Option<CarriedRoom>) -> Option<DeviceCodeword>,
) -> Option<(JointTree, crate::whir_commit::Commitment)> {
    None
}

/// A codeword's ledger promise carried from one streamed step to the next
/// ([`commit_joint_streamed`]); none exists without a device.
#[cfg(feature = "cuda")]
pub(crate) type CarriedRoom = math_cuda::device::DeviceReservation;
#[cfg(not(feature = "cuda"))]
pub(crate) type CarriedRoom = std::convert::Infallible;

/// Test only: bytes another caller asks the ledger for between two streamed
/// steps (0: none), and what it got, held until the probe is disarmed.
#[cfg(feature = "cuda")]
static STREAMED_GAP_PROBE: std::sync::Mutex<(u64, Option<DeviceRoom>, u64, u64)> =
    std::sync::Mutex::new((0, None, 0, 0));

#[cfg(feature = "cuda")]
fn probe_streamed_gap() {
    let mut probe = STREAMED_GAP_PROBE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if probe.0 == 0 || probe.1.is_some() {
        return;
    }
    match reserve_room(probe.0) {
        Some(room) => {
            probe.1 = Some(room);
            probe.2 += 1;
        }
        None => probe.3 += 1,
    }
}

/// Disarms [`arm_streamed_gap_probe`] and gives back what the probe took.
#[doc(hidden)]
#[must_use = "the probe is armed while the guard lives"]
pub struct StreamedGapProbe(());

#[cfg(feature = "cuda")]
impl StreamedGapProbe {
    /// `(taken, refused)`: the probe's asks the ledger granted and refused.
    pub fn outcomes(&self) -> (u64, u64) {
        let probe = STREAMED_GAP_PROBE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (probe.2, probe.3)
    }
}

impl Drop for StreamedGapProbe {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        {
            let mut probe = STREAMED_GAP_PROBE
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *probe = (0, None, 0, 0);
        }
    }
}

/// Test only, not for production callers: between two steps of a streamed
/// joint commit, before codeword `k + 1` is encoded, ask the ledger for
/// `bytes` as another thread would, at each such gap until it is granted, and
/// hold what it grants until the guard drops. For a test that runs alone in its process.
#[doc(hidden)]
#[cfg(feature = "cuda")]
pub fn arm_streamed_gap_probe(bytes: u64) -> StreamedGapProbe {
    let mut probe = STREAMED_GAP_PROBE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *probe = (bytes, None, 0, 0);
    StreamedGapProbe(())
}

/// What the streamed joint commits ([`commit_joint_streamed`]) promised the
/// ledger one codeword at a time: every codeword of every streamed run, in
/// bytes as promised ([`streamed_run_bytes`]), how many codewords, and how
/// many runs. A batched commit holds each of them until its group retires; a
/// streamed one holds one at a time. Counted by the caller once the streamed
/// commitment is built ([`note_streamed_not_held`]), so a run whose streamed
/// tree is given up after the card built it (its root not read back: the run
/// commits batched) counts nowhere here.
static STREAMED_BYTES: ByCard = ByCard::new();
static STREAMED_CODEWORDS: ByCard = ByCard::new();
static STREAMED_RUNS: ByCard = ByCard::new();

/// The streamed joint commits' counters ([`STREAMED_BYTES`]): a window's
/// difference ([`Self::since`]) is one group's, and [`Self::add_back`] what
/// that group's commit did not hold beside the batched commit's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamedNotHeld {
    /// Bytes every streamed codeword promised, summed.
    pub bytes: u64,
    /// Streamed codewords.
    pub codewords: u64,
    /// Streamed runs: the joint runs whose commitments hold no codeword.
    pub runs: u64,
}

impl StreamedNotHeld {
    /// What was streamed between `before` and `self`.
    pub fn since(self, before: Self) -> Self {
        Self {
            bytes: self.bytes.saturating_sub(before.bytes),
            codewords: self.codewords.saturating_sub(before.codewords),
            runs: self.runs.saturating_sub(before.runs),
        }
    }

    /// The codeword bytes a group's commit did not hold that the batched commit
    /// would have, for a group of `trees` round-0 trees
    /// (`crate::stacked_eval::round0_trees`) of which [`Self::runs`] were
    /// joint runs streamed into their leaves (counted beside the bytes, so a
    /// run counts as streamed only where its codewords do).
    ///
    /// The batched commit keeps every codeword of the group until it retires.
    /// A streamed run keeps none once its tree is built, so every one of its
    /// codewords counts; and when every tree of the group streamed, one
    /// codeword was alive at the commit's peak, which the batched commit held
    /// too: that one is taken back. Exact when every tree streamed, and when
    /// the streamed runs come before the trees committed batched (a trailing
    /// single polynomial is a tree of its own, never streamed); one codeword
    /// over, the safe side, when a batched tree precedes a streamed run. Every codeword of a group has one length and one promise, so the
    /// codeword taken back is `bytes / codewords`.
    pub fn add_back(self, trees: usize) -> u64 {
        let every_tree_streamed = self.runs > 0 && self.runs == trees as u64;
        match self.bytes.checked_div(self.codewords) {
            Some(one) if every_tree_streamed => self.bytes.saturating_sub(one),
            _ => self.bytes,
        }
    }
}

/// [`StreamedNotHeld`] so far, process-wide.
pub fn streamed_not_held() -> StreamedNotHeld {
    StreamedNotHeld {
        bytes: STREAMED_BYTES.total(),
        codewords: STREAMED_CODEWORDS.total(),
        runs: STREAMED_RUNS.total(),
    }
}

/// [`streamed_not_held`] on the calling thread's card only ([`ByCard::here`]).
pub fn streamed_not_held_here() -> StreamedNotHeld {
    StreamedNotHeld {
        bytes: STREAMED_BYTES.here(),
        codewords: STREAMED_CODEWORDS.here(),
        runs: STREAMED_RUNS.here(),
    }
}

/// The bytes a streamed run of `blocks` codewords of `2^log_elements` base
/// values promised, each `promise` codewords' worth
/// (`math_cuda::whir::codeword_promise`: 2 when its group's room was refused).
pub fn streamed_run_bytes(blocks: usize, log_elements: usize, promise: u64) -> u64 {
    ((blocks as u64) << log_elements)
        .saturating_mul(8)
        .saturating_mul(promise)
}

/// Called once a streamed joint run's commitment is built: its `blocks`
/// codewords of `2^log_elements`, each encoded under `transient`.
pub(crate) fn note_streamed_not_held(blocks: usize, log_elements: usize, transient: bool) {
    #[cfg(feature = "cuda")]
    {
        let promise = math_cuda::whir::codeword_promise(transient);
        let bytes = streamed_run_bytes(blocks, log_elements, promise);
        STREAMED_BYTES.add(bytes);
        if let Some(counts) = indexed_commit_counts() {
            counts.bytes.fetch_add(bytes, Ordering::Relaxed);
            counts.codewords.fetch_add(blocks as u64, Ordering::Relaxed);
            counts.streamed.fetch_add(1, Ordering::Relaxed);
        }
        STREAMED_CODEWORDS.add(blocks as u64);
        STREAMED_RUNS.add(1);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (blocks, log_elements, transient);
}

/// Joint trees built one codeword at a time ([`commit_joint_streamed`]).
#[cfg(feature = "cuda")]
pub fn joint_streamed_builds() -> u64 {
    math_cuda::whir::joint_streamed_builds()
}

#[cfg(not(feature = "cuda"))]
pub fn joint_streamed_builds() -> u64 {
    0
}

/// [`joint_streamed_builds`] on the calling thread's card only.
#[cfg(feature = "cuda")]
pub fn joint_streamed_builds_here() -> u64 {
    math_cuda::whir::joint_streamed_builds_on(counter_slot())
}

#[cfg(not(feature = "cuda"))]
pub fn joint_streamed_builds_here() -> u64 {
    0
}

/// Test override of [`streamed_joint_leaves`]: 0 none, 1 on, 2 off.
#[cfg(any(test, feature = "test-faults"))]
static STREAMED_LEAVES_FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a grouped round-0 run's joint tree is built one codeword at a
/// time ([`commit_joint_streamed`]): each codeword encoded, absorbed into the
/// leaves' chains and let go before the next, so the commit holds one of the
/// run's codewords instead of all of them. The same tree, root and proof;
/// the commitment keeps no codeword ([`crate::whir_commit::Codeword::Streamed`]),
/// so only a group committed to be retired before it is opened streams
/// (`crate::stacked_eval::StackedCommitment::commit_to_retire`, the block
/// prover's phase A). Always, unless a test forces the all-at-once commit
/// (`force_streamed_joint_leaves`).
pub fn streamed_joint_leaves() -> bool {
    test_setting!(STREAMED_LEAVES_FORCED.load(Ordering::Relaxed) != 2, true)
}

/// Joint runs committed: all of them, and those committed to be retired
/// before they are opened (`crate::stacked_eval::StackedCommitment::commit_to_retire`).
static JOINT_RUNS: ByCard = ByCard::new();
static JOINT_RUNS_TO_RETIRE: ByCard = ByCard::new();

pub(crate) fn note_joint_run(retired: bool) {
    JOINT_RUNS.add(1);
    if let Some(counts) = indexed_commit_counts() {
        counts.joint.fetch_add(1, Ordering::Relaxed);
        counts
            .retired
            .fetch_add(u64::from(retired), Ordering::Relaxed);
    }
    if retired {
        JOINT_RUNS_TO_RETIRE.add(1);
    }
}

#[derive(Default)]
struct IndexedCommitCounts {
    host: AtomicU64,
    joint: AtomicU64,
    retired: AtomicU64,
    bytes: AtomicU64,
    codewords: AtomicU64,
    streamed: AtomicU64,
}

fn indexed_commit_counts() -> Option<&'static IndexedCommitCounts> {
    #[cfg(feature = "cuda")]
    if let math_cuda::device::DeviceRole::Card(id) = math_cuda::device::current_role() {
        // The diagnostic stamp uses deltas; entries live for the process.
        use math_cuda::device::MAX_LOGICAL_CARDS;
        static COUNTS: [std::sync::OnceLock<IndexedCommitCounts>; MAX_LOGICAL_CARDS] =
            [const { std::sync::OnceLock::new() }; MAX_LOGICAL_CARDS];
        return Some(COUNTS[id.index()].get_or_init(IndexedCommitCounts::default));
    }
    None
}

/// The current committer's diagnostics, with the legacy process-wide
/// counters for the unindexed commit loop.
pub fn commit_counters() -> ((u64, u64, u64), StreamedNotHeld, u64) {
    if let Some(counts) = indexed_commit_counts() {
        let read = |v: &AtomicU64| v.load(Ordering::Relaxed);
        let streamed = read(&counts.streamed);
        (
            (read(&counts.joint), read(&counts.retired), streamed),
            StreamedNotHeld {
                bytes: read(&counts.bytes),
                codewords: read(&counts.codewords),
                runs: streamed,
            },
            read(&counts.host),
        )
    } else {
        (joint_runs(), streamed_not_held(), host_fallbacks())
    }
}

/// `(joint runs committed, of them committed to be retired, of them streamed
/// into their leaves)`: what the block prints after phase A
/// (`BLOCK COMMIT LEAVES STREAMED`).
pub fn joint_runs() -> (u64, u64, u64) {
    (
        JOINT_RUNS.total(),
        JOINT_RUNS_TO_RETIRE.total(),
        joint_streamed_builds(),
    )
}

/// [`joint_runs`] made on the calling thread's card only ([`ByCard::here`]).
pub fn joint_runs_here() -> (u64, u64, u64) {
    (
        JOINT_RUNS.here(),
        JOINT_RUNS_TO_RETIRE.here(),
        joint_streamed_builds_here(),
    )
}

#[cfg(test)]
mod streamed_add_back_tests {
    use super::{StreamedNotHeld, streamed_run_bytes};
    use crate::stacked_eval::round0_trees;
    use crate::whir_chain::{ChainConfig, ChainFormat, GroupFold, Round0Trees};

    /// One tree a run of up to four, the format a joint run streams under.
    fn config(round0: Round0Trees) -> ChainConfig {
        ChainConfig {
            log_blowup: 2,
            log_folding: 4,
            num_queries: 33,
            grind: Default::default(),
            format: ChainFormat {
                group: GroupFold::Indexed,
                round0,
                ..ChainFormat::DEFAULT
            },
        }
    }

    /// The counters a group of `polys` polynomials leaves when its joint runs
    /// stream (`streamed[i]` for the `i`-th joint run): what
    /// `whir_chain::commit_joint_stacked_for` notes for each streamed run.
    fn group(
        polys: usize,
        cfg: &ChainConfig,
        streamed: &[bool],
        log_elements: usize,
        promise: u64,
    ) -> (StreamedNotHeld, u64, usize) {
        let trees = round0_trees(polys, cfg);
        let mut counted = StreamedNotHeld::default();
        let joint = trees.iter().filter(|t| t.len() >= 2);
        for (run, &on) in joint.zip(streamed.iter().chain(std::iter::repeat(&true))) {
            if on {
                counted.bytes += streamed_run_bytes(run.len(), log_elements, promise);
                counted.codewords += run.len() as u64;
                counted.runs += 1;
            }
        }
        (counted, counted.runs, trees.len())
    }

    /// The stamp's add-back for 2-, 4- and 7-polynomial groups, every joint
    /// run streamed: `(polys − 1)` codewords, what the batched commit held
    /// beyond the streamed one's single codeword. Two and four are one tree;
    /// seven is a run of four and a run of three. Under a refused room each
    /// codeword promised twice its bytes, and so does the add-back.
    #[test]
    fn a_streamed_groups_add_back_is_every_codeword_but_one() {
        let cfg = config(Round0Trees::One);
        let log = 20;
        for promise in [1u64, 2] {
            let codeword = (1u64 << log) * 8 * promise;
            for (polys, trees) in [(2usize, 1usize), (4, 1), (7, 2)] {
                let (counted, runs, n) = group(polys, &cfg, &[], log, promise);
                assert_eq!((runs as usize, n), (trees, trees), "{polys} polynomials");
                assert_eq!(
                    counted.add_back(n),
                    (polys as u64 - 1) * codeword,
                    "{polys} polynomials, promise {promise}"
                );
            }
            // A run of four and a trailing single (a tree of its own, committed
            // as before): the single's codeword is the only one held at the end.
            let (counted, runs, n) = group(5, &cfg, &[], log, promise);
            assert_eq!((runs, n), (1, 2));
            assert_eq!(counted.add_back(n), 4 * codeword, "4 + 1");
            // The run of three declined (committed batched, all three held): the
            // run of four's codewords, none taken back.
            let (counted, _, n) = group(7, &cfg, &[true, false], log, promise);
            assert_eq!(counted.add_back(n), 4 * codeword, "4 streamed + 3 batched");
            // The run of four declined, the three streamed: one codeword over the
            // true two (the safe side).
            let (counted, _, n) = group(7, &cfg, &[false, true], log, promise);
            assert_eq!(counted.add_back(n), 3 * codeword, "4 batched + 3 streamed");
        }
    }

    /// Nothing streamed, nothing added back: under one tree a polynomial, and
    /// with no streamed codeword counted (a host build, or the knob off).
    #[test]
    fn a_group_that_streamed_nothing_adds_nothing_back() {
        for round0 in [Round0Trees::One, Round0Trees::Each] {
            let cfg = config(round0);
            for polys in [1usize, 2, 4, 7] {
                let n = round0_trees(polys, &cfg).len();
                assert_eq!(StreamedNotHeld::default().add_back(n), 0);
            }
        }
        let (counted, _, n) = group(7, &config(Round0Trees::One), &[false, false], 20, 1);
        assert_eq!(counted.add_back(n), 0);
    }

    /// A run the block counted as streamed whose codewords were not counted
    /// (its streamed tree given up after the card built it, the run committed
    /// batched) is not a streamed run here: a group of a run of four streamed
    /// and a run of three committed so adds back the four, none taken back.
    /// Read from a build counter instead, both runs would look streamed and the
    /// add-back one codeword low.
    #[test]
    fn only_a_run_whose_codewords_counted_is_a_streamed_run() {
        let cfg = config(Round0Trees::One);
        let (counted, runs, n) = group(7, &cfg, &[true, false], 20, 1);
        assert_eq!((runs, n), (1, 2));
        assert_eq!(counted.add_back(n), 4 * (1u64 << 20) * 8);
    }

    /// A window's difference is that window's.
    #[test]
    fn a_window_of_the_counters_is_its_own() {
        let before = StreamedNotHeld {
            bytes: 10,
            codewords: 2,
            runs: 1,
        };
        let after = StreamedNotHeld {
            bytes: 34,
            codewords: 5,
            runs: 2,
        };
        assert_eq!(
            after.since(before),
            StreamedNotHeld {
                bytes: 24,
                codewords: 3,
                runs: 1,
            }
        );
    }
}

#[cfg(test)]
mod reencode_reason_tests {
    /// The host fallback's line always names the card rung that declined, and
    /// the card's error beside it when one was left.
    #[test]
    fn the_host_reencode_line_always_names_what_declined() {
        use super::reencode_reason as r;
        assert_eq!(
            r("the card declined the re-encode", None),
            "the card declined the re-encode"
        );
        assert_eq!(
            r(
                "the card declined the re-encode",
                Some("OUT_OF_MEMORY".into())
            ),
            "the card declined the re-encode: OUT_OF_MEMORY"
        );
        assert!(!r("x", None).is_empty());
    }
}

/// The streamed commit's quiet declines come before the card is asked: a run
/// under the commit threshold, the card forced off for commits, and no device
/// each return `None` without an encode, a node buffer or a counted error.
#[cfg(all(test, feature = "cuda"))]
mod streamed_quiet_decline_tests {
    use super::{CarriedRoom, DeviceCodeword, commit_errors, commit_joint_streamed};
    use crate::whir_commit::LeafOrder;

    fn never(_: usize, _: Option<CarriedRoom>) -> Option<DeviceCodeword> {
        panic!("a quiet decline encoded a codeword")
    }

    /// Clears the forced host commit when dropped.
    struct HostCommits;

    impl Drop for HostCommits {
        fn drop(&mut self) {
            super::force_host_whir_commit(false);
        }
    }

    /// Run alone (`--exact`): it forces commits off the card for a moment.
    #[test]
    fn a_streamed_commit_declines_quietly_before_the_card_is_asked() {
        let errors = commit_errors();
        let below = super::COMMIT_THRESHOLD.trailing_zeros() as usize - 1;
        assert!(
            commit_joint_streamed(4, below, 4, LeafOrder::Coset, never).is_none(),
            "under the threshold"
        );
        {
            super::force_host_whir_commit(true);
            let _clear = HostCommits;
            assert!(
                commit_joint_streamed(4, 20, 4, LeafOrder::Coset, never).is_none(),
                "commits forced off the card"
            );
        }
        if math_cuda::device::backend().is_err() {
            assert!(
                commit_joint_streamed(4, 20, 4, LeafOrder::Coset, never).is_none(),
                "no device"
            );
        }
        assert_eq!(commit_errors(), errors, "no counted error");
    }
}

/// Restores [`streamed_joint_leaves`]' previous override when dropped.
#[doc(hidden)]
#[must_use = "the override lasts while the guard lives"]
#[cfg(any(test, feature = "test-faults"))]
pub struct StreamedLeavesGuard(u8);

#[cfg(any(test, feature = "test-faults"))]
impl Drop for StreamedLeavesGuard {
    fn drop(&mut self) {
        STREAMED_LEAVES_FORCED.store(self.0, Ordering::Relaxed);
    }
}

/// Test only, not for production callers: [`streamed_joint_leaves`] forced
/// on or off until the guard drops. For a test that runs alone in its
/// process.
#[doc(hidden)]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_streamed_joint_leaves(on: bool) -> StreamedLeavesGuard {
    let previous = STREAMED_LEAVES_FORCED.swap(if on { 1 } else { 2 }, Ordering::Relaxed);
    StreamedLeavesGuard(previous)
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn commit_joint(
    codewords: &[DeviceCodeword],
    _log_folding: usize,
    _leaves: crate::whir_commit::LeafOrder,
) -> Option<(JointTree, crate::whir_commit::Commitment)> {
    match codewords.first() {
        Some(codeword) => match codeword.0 {},
        None => None,
    }
}

/// The dropped subtrees of a revived joint tree over `devices` (the run's
/// codewords on the card, slot order), hashed where they lie
/// (`math_cuda::whir::joint_block_subtrees`): one tree over the gathered
/// leaves, the blocks' roots `dropped` levels above them.
#[cfg(feature = "cuda")]
pub(crate) fn joint_block_subtrees(
    devices: &[&DeviceCodeword],
    log_folding: usize,
    blocks: &[usize],
    dropped: usize,
    leaves: crate::whir_commit::LeafOrder,
) -> Option<Vec<crate::whir_commit::Commitment>> {
    let held: Vec<&math_cuda::whir::DeviceCodeword> = devices.iter().map(|c| &c.0).collect();
    let blocks: Vec<u64> = blocks.iter().map(|block| *block as u64).collect();
    let bytes = math_cuda::whir::joint_block_subtrees(
        &held,
        log_folding,
        &blocks,
        dropped,
        math_cuda::DeviceHash::Blake3,
        placement(leaves),
    )
    .ok()?;
    nodes_in_place(bytes).map(short_subtrees_for_test)
}

/// Test only: the card's block subtrees come back one node short
/// (`force_short_block_subtrees`), as from a faulty card.
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
static SHORT_SUBTREES_FOR_TEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "cuda")]
fn short_subtrees_for_test(
    mut nodes: Vec<crate::whir_commit::Commitment>,
) -> Vec<crate::whir_commit::Commitment> {
    if test_setting!(SHORT_SUBTREES_FOR_TEST.load(Ordering::Relaxed), false) {
        nodes.pop();
    }
    nodes
}

/// Restores `force_short_block_subtrees`' previous setting when dropped.
#[doc(hidden)]
#[must_use = "the fault lasts while the guard lives"]
#[cfg(any(test, feature = "test-faults"))]
pub struct ShortSubtreesGuard(#[cfg_attr(not(feature = "cuda"), allow(dead_code))] bool);

#[cfg(any(test, feature = "test-faults"))]
impl Drop for ShortSubtreesGuard {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        SHORT_SUBTREES_FOR_TEST.store(self.0, Ordering::Relaxed);
    }
}

/// Test only, not for production callers: the card's block subtrees (a
/// tree's and a joint tree's) come back one node short until the guard
/// drops, as from a card that answered wrongly. For a test that runs alone in
/// its process.
#[doc(hidden)]
#[cfg(feature = "cuda")]
#[cfg(any(test, feature = "test-faults"))]
pub fn force_short_block_subtrees(on: bool) -> ShortSubtreesGuard {
    ShortSubtreesGuard(SHORT_SUBTREES_FOR_TEST.swap(on, Ordering::Relaxed))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn joint_block_subtrees(
    devices: &[&DeviceCodeword],
    _log_folding: usize,
    _blocks: &[usize],
    _dropped: usize,
    _leaves: crate::whir_commit::LeafOrder,
) -> Option<Vec<crate::whir_commit::Commitment>> {
    match devices.first() {
        Some(device) => match device.0 {},
        None => None,
    }
}

#[cfg(feature = "cuda")]
impl CosetSource {
    /// [`Self::openings`] of a joint tree over `sources` (the run's stacks in
    /// slot order): each query's values are every stack's block end to end.
    pub(crate) fn joint_openings<F>(
        sources: &[&Self],
        log_folding: usize,
        kept: usize,
        leaves: &[usize],
    ) -> Option<SourceOpenings<F>>
    where
        F: math::field::traits::IsField + 'static,
    {
        if coset_decline() != CosetDecline::Off {
            return None;
        }
        let first = sources.first()?;
        let raw: Vec<u64> = leaves.iter().map(|&leaf| leaf as u64).collect();
        let plan = math_cuda::whir_coset::CosetPlan::new(
            first.0.num_vars(),
            first.0.log_blowup(),
            log_folding,
            kept,
            &raw,
        )?;
        let in_place = coset_inplace_in_effect();
        let stacks: Vec<&math_cuda::whir_coset::StackSlices> =
            sources.iter().map(|s| &s.0).collect();
        let opened = math_cuda::whir_coset::joint_coset_openings(
            &stacks,
            &plan,
            &raw,
            math_cuda::DeviceHash::Blake3,
            in_place,
        )
        .ok()?;
        match opened.in_place {
            Some(kinds) => {
                COSET_INPLACE_OPENS.fetch_add(1, Ordering::Relaxed);
                COSET_ZERO_TILES.fetch_add(kinds.zero, Ordering::Relaxed);
                COSET_MIXED_TILES.fetch_add(kinds.mixed, Ordering::Relaxed);
            }
            None if in_place => {
                COSET_INPLACE_ASSEMBLED.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
        let slots = raw
            .iter()
            .map(|&leaf| plan.slot_of(leaf))
            .collect::<Option<Vec<_>>>()?;
        let width = sources.len() << log_folding;
        let values = values_from_raw::<F>(&opened.values, true)?;
        COSET_OPENINGS.fetch_add(1, Ordering::Relaxed);
        Some(SourceOpenings {
            nodes: nodes_in_place(opened.nodes)?,
            leaves: opened.leaves,
            positions: (0..plan.classes().len())
                .map(|q| plan.block_position(q))
                .collect(),
            slots,
            values: values.chunks_exact(width).map(<[_]>::to_vec).collect(),
        })
    }
}

#[cfg(not(feature = "cuda"))]
impl CosetSource {
    pub(crate) fn joint_openings<F>(
        sources: &[&Self],
        _log_folding: usize,
        _kept: usize,
        _leaves: &[usize],
    ) -> Option<SourceOpenings<F>>
    where
        F: math::field::traits::IsField + 'static,
    {
        match sources.first() {
            Some(source) => match source.0 {},
            None => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::Builder;
    use math::field::element::FieldElement;
    use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext3;
    use math::field::goldilocks::{GOLDILOCKS_PRIME as P, GoldilocksField as Gl};

    type FE = FieldElement<Ext3>;

    /// A coset opening reads the stack where it lies by default.
    #[test]
    fn a_coset_opening_reads_its_stack_in_place_by_default() {
        force_coset_inplace(None);
        assert!(coset_inplace_in_effect());
    }

    /// ★ A value read back from the card is serialized canonically whatever
    /// representative the card left: a limb `v + p` and the limb `v` give the
    /// same proof bytes, and the bytes are `v`'s. Without the reduction the
    /// rkyv bytes are the raw limb, which this checks first.
    #[test]
    fn a_non_canonical_limb_from_the_card_serializes_canonically() {
        let raw = |value: &FE| {
            rkyv::to_bytes::<rkyv::rancor::Error>(value)
                .unwrap()
                .to_vec()
        };
        let unreduced = FE::new([
            FieldElement::<Gl>::from_raw(P + 5),
            FieldElement::<Gl>::from_raw(P),
            FieldElement::<Gl>::from_raw(7),
        ]);
        let reduced = FE::new([
            FieldElement::<Gl>::from_raw(5),
            FieldElement::<Gl>::from_raw(0),
            FieldElement::<Gl>::from_raw(7),
        ]);
        assert_eq!(unreduced, reduced, "the same value");
        assert_ne!(
            raw(&unreduced),
            raw(&reduced),
            "rkyv writes the representative"
        );

        let read = ext3_from_raw::<Ext3>(&[P + 5, P, 7]);
        assert_eq!(raw(&read), raw(&reduced));
        assert_eq!((*read.value()).map(|limb| *limb.value()), [5, 0, 7]);
        assert_eq!(canonical_limb(u64::MAX), u64::MAX - P);
        assert_eq!(canonical_limb(P - 1), P - 1);
        assert_eq!(canonical_limb(P), 0);
    }

    /// The kernel's walk, in Rust: the same slot file, the same node encoding.
    ///
    /// This is what pins the lowering without a device — a slot freed too early
    /// or an operand read from the wrong class shows up here as a wrong value,
    /// not as a proof that does not verify an hour later.
    fn run_lowered(lowered: &Lowered, values: &[FE]) -> FE {
        let mut slots = vec![FE::zero(); lowered.num_slots];
        for node in lowered.nodes.chunks_exact(2) {
            let op = (node[0] & 0xFFFF_FFFF) as u32;
            let a = (node[0] >> 32) as u32 as usize;
            let b = (node[1] & 0xFFFF_FFFF) as u32 as usize;
            let res = (node[1] >> 32) as u32 as usize;
            slots[res] = match op {
                op::FIXED => ext3_from_raw::<Ext3>(&lowered.consts[a * 3..a * 3 + 3]),
                op::VAR => values[a],
                op::ADD => slots[a] + slots[b],
                op::SUB => slots[a] - slots[b],
                op::MUL => slots[a] * slots[b],
                op::NEG => -slots[a],
                _ => panic!("unknown op {op}"),
            };
        }
        slots[lowered.root_slot as usize]
    }

    fn values(n: usize) -> Vec<FE> {
        (0..n as u64)
            .map(|i| {
                FE::new([
                    FieldElement::<Gl>::from(i * 31 + 7),
                    FieldElement::<Gl>::from(i * 17 + 2),
                    FieldElement::<Gl>::from(i + 5),
                ])
            })
            .collect()
    }

    /// Every op, a constant, and a chain long enough that slots have to be
    /// recycled.
    fn sample_program() -> crate::program::Program<Ext3> {
        let mut b = Builder::<Ext3>::new();
        let mut acc = b.var(0);
        for slot in 1..6 {
            let v = b.var(slot);
            let doubled = b.add(v, v);
            let scaled = b.mul(doubled, acc);
            let shifted = b.sub(scaled, v);
            acc = b.neg(shifted);
        }
        let seven = b.fixed(FE::from(7u64));
        let root = b.add(acc, seven);
        b.finish(root).unwrap()
    }

    /// The argue's device paths are on by default. ⚠ No test in this binary
    /// forces these, which is what makes the reading the default's.
    #[test]
    fn the_argue_device_paths_are_on_by_default() {
        assert!(argue_device_tables());
        assert!(argue_gkr_input());
        assert!(argue_no_lift());
        assert!(argue_lean_program());
    }

    #[test]
    fn the_lowered_program_computes_what_the_program_does() {
        let program = sample_program();
        let lowered = lower(&program).expect("lowers");
        let v = values(6);
        let mut scratch = Vec::new();
        assert_eq!(run_lowered(&lowered, &v), program.eval(&v, &mut scratch));
    }

    /// A value read twice in the step that kills it — `x·x` — must not free its
    /// slot twice, or two later values are handed the same one and the second
    /// clobbers the first. Squarings are everywhere in a real constraint
    /// program, so this is the shape that matters.
    #[test]
    fn a_value_read_twice_frees_its_slot_once() {
        let mut b = Builder::<Ext3>::new();
        let mut acc = b.var(0);
        // Each square kills its operand, and the sums below keep enough values
        // live that a doubly-freed slot gets reused while it is still needed.
        let mut squares = Vec::new();
        for slot in 1..8 {
            let v = b.var(slot);
            let squared = b.mul(v, v);
            let with_acc = b.add(squared, acc);
            squares.push(with_acc);
            acc = b.mul(with_acc, with_acc);
        }
        squares.push(acc);
        let root = b.sum(&squares);
        let program = b.finish(root).unwrap();

        let lowered = lower(&program).expect("lowers");
        let v = values(8);
        let mut scratch = Vec::new();
        assert_eq!(run_lowered(&lowered, &v), program.eval(&v, &mut scratch));
    }

    /// The point of the slot file: a long chain of dead intermediates does not
    /// widen it.
    #[test]
    fn slots_are_reused_once_a_value_is_dead() {
        let lowered = lower(&sample_program()).expect("lowers");
        assert!(
            lowered.num_slots < lowered.nodes.len() / 2,
            "{} slots for {} steps is no reuse at all",
            lowered.num_slots,
            lowered.nodes.len() / 2
        );
    }

    /// A program wider than the slot file declines rather than asking a device
    /// for scratch it cannot have.
    #[test]
    fn a_program_past_the_slot_ceiling_declines() {
        let mut b = Builder::<Ext3>::new();
        // Every value stays live to the end, so the slots cannot be recycled.
        let terms: Vec<u32> = (0..=MAX_SLOTS).map(|slot| b.var(slot)).collect();
        let root = b.sum(&terms);
        let program = b.finish(root).unwrap();
        assert!(lower(&program).is_none());
    }

    /// The lowering of a program on demand — a read a step, the same values
    /// in fewer slots — walks to the program's value, as the kernel walks it.
    #[test]
    fn a_lowered_program_on_demand_computes_what_the_program_does() {
        let mut b = Builder::<Ext3>::new();
        let mut acc = b.var(0);
        let mut squares = Vec::new();
        for slot in 1..8 {
            let v = b.var(slot);
            let squared = b.mul(v, v);
            let with_acc = b.add(squared, acc);
            squares.push(with_acc);
            acc = b.mul(with_acc, with_acc);
        }
        squares.push(acc);
        let root = b.sum(&squares);
        let v = values(8);
        let mut scratch = Vec::new();
        for program in [sample_program(), b.finish(root).unwrap()] {
            let demand = lower(&program.on_demand()).expect("lowers");
            assert_eq!(run_lowered(&demand, &v), program.eval(&v, &mut scratch));
        }
    }

    /// A batch is big past [`LEAN_ABOVE_SLOTS`] values a thread, unless a test
    /// sets its own gate.
    #[test]
    fn the_big_batch_gate_reads_its_override() {
        assert!(!is_big_batch(LEAN_ABOVE_SLOTS));
        assert!(is_big_batch(LEAN_ABOVE_SLOTS + 1));
        force_lean_program_gate(Some(0));
        let forced = (is_big_batch(0), is_big_batch(1));
        force_lean_program_gate(None);
        assert_eq!(forced, (false, true), "a gate of 0 makes every program big");
        assert!(!is_big_batch(LEAN_ABOVE_SLOTS), "and `None` restores it");
    }

    /// ★ The gate is where the slot budget leaves a round fewer than 64 k
    /// threads: 341 values a thread still run 65,600, 342 run 65,408.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_big_batch_gate_is_where_a_round_drops_below_64k_threads() {
        use math_cuda::sumcheck::thread_ceiling;
        assert!(thread_ceiling(LEAN_ABOVE_SLOTS) >= 1 << 16);
        assert!(thread_ceiling(LEAN_ABOVE_SLOTS + 1) < 1 << 16);
    }

    #[test]
    fn a_field_the_kernel_does_not_cover_declines() {
        let mut b = Builder::<Gl>::new();
        let root = b.var(0);
        let program = b.finish(root).unwrap();
        assert!(lower(&program).is_none());
    }

    /// ⛔ THE GKR TREE'S REFUSAL IS COUNTED AT ITS ONE SITE, and only there —
    /// math-cuda's census of its own eight, extended to this file. The argue
    /// surface's device-fallback counter is bumped in one helper. The
    /// whole-tree promise reports at one site. An unsuccessful batched
    /// attempt defers the bump until its host fallback.
    /// The box test (`stark::multilinear_table`'s
    /// `a_refused_gkr_tree_is_counted_and_the_host_builds_the_same_tree`)
    /// drives the site.
    #[test]
    fn the_gkr_tree_refusal_is_counted_at_exactly_its_one_site() {
        let source = include_str!("gpu.rs");
        let bumps = source
            .matches(concat!("math_cuda::device::", "note_device_fallback()"))
            .count();
        let notes = source
            .matches(concat!("note_gkr_tree_refusal(", "promise, full)"))
            .count();
        assert_eq!(
            (bumps, notes),
            (1, 1),
            "the device-fallback counter must be bumped once in this file, in \
             `count_gkr_tree_refusal`, and the whole-tree promise's refusal \
             reported once (found {bumps} bumps, {notes} calls)"
        );
    }

    /// A bin hands back exactly when the ledger cannot promise every tree's
    /// carry on top of what it holds; a bin that fits carries as today.
    #[test]
    fn a_bin_hands_back_only_when_its_carries_do_not_fit() {
        let gib = 1u64 << 30;
        // 2^25 cells carry 3 GiB.
        assert_eq!(carry_bytes(1 << 25), 3 * gib);
        let nine = vec![carry_bytes(1 << 25); 9];
        // A ledger holding 3.25 GiB of a 26.5 GiB budget cannot carry nine.
        assert!(bin_cannot_carry(
            3 * gib + gib / 4,
            26 * gib + gib / 2,
            &nine
        ));
        // Seven fit, as the card built them.
        assert!(!bin_cannot_carry(
            3 * gib + gib / 4,
            26 * gib + gib / 2,
            &nine[..7]
        ));
        // The boundary: exactly the budget fits.
        assert!(!bin_cannot_carry(gib, 4 * gib, &[3 * gib]));
        assert!(bin_cannot_carry(gib + 1, 4 * gib, &[3 * gib]));
        // No overflow on absurd sizes.
        assert!(bin_cannot_carry(
            u64::MAX,
            u64::MAX - 1,
            &[u64::MAX, u64::MAX]
        ));
    }

    /// The argue knobs are on by default: only `0` turns one off.
    #[test]
    fn the_argue_knobs_are_on_unless_zero() {
        use crate::logup::knob_on_unless_zero as on;
        assert!(on(None));
        assert!(on(Some("1")));
        assert!(on(Some("")));
        assert!(on(Some("yes")));
        assert!(!on(Some("0")));
        assert!(!on(Some(" 0 ")));
    }

    /// The preference is this thread's, scoped to the call, and restored even
    /// when the call unwinds.
    #[test]
    fn the_hand_back_preference_is_scoped_to_its_call() {
        let get = || HAND_BACK_PREFERRED.with(std::cell::Cell::get);
        assert!(!get());
        prefer_hand_back(true, || {
            assert!(get());
            prefer_hand_back(false, || assert!(!get()));
            assert!(get());
            std::thread::spawn(move || assert!(!HAND_BACK_PREFERRED.with(std::cell::Cell::get)))
                .join()
                .unwrap();
        });
        assert!(!get());
        let unwound = std::panic::catch_unwind(|| prefer_hand_back(true, || panic!("unwinds")));
        assert!(unwound.is_err());
        assert!(!get());
    }
}

#[cfg(test)]
mod counts_by_card_tests {
    use super::{
        card_here, counted_as_second, host_fallbacks, host_fallbacks_here, joint_runs_here,
        note_host_fallback, note_joint_run,
    };

    /// ★ A commit lane's counts are its own card's: work counted in the
    /// second card's slot reads in that slot's `_here` and in the process's
    /// total, never in the first slot; a thread started from a lane counts in
    /// the lane's slot once it enters the lane's [`card_here`], and in card
    /// 0's without it. (The only test in this crate that counts in the second
    /// slot, so its readings there are exact.)
    #[test]
    fn a_second_lanes_counts_are_its_own() {
        counted_as_second(|| {
            let (fallbacks, runs, total) =
                (host_fallbacks_here(), joint_runs_here(), host_fallbacks());
            note_host_fallback();
            note_host_fallback();
            note_joint_run(true);
            assert_eq!(
                host_fallbacks_here() - fallbacks,
                2,
                "two host commits here"
            );
            assert!(host_fallbacks() - total >= 2, "and in the total");
            let now = joint_runs_here();
            assert_eq!(
                (now.0 - runs.0, now.1 - runs.1),
                (1, 1),
                "one run, to be retired"
            );
            let here = card_here();
            let before = host_fallbacks_here();
            std::thread::spawn(move || {
                let _card = here.enter();
                note_host_fallback();
            })
            .join()
            .expect("the lane's thread");
            assert_eq!(
                host_fallbacks_here() - before,
                1,
                "a started thread in the lane's slot"
            );
            let before = host_fallbacks_here();
            std::thread::spawn(note_host_fallback)
                .join()
                .expect("a plain thread");
            assert_eq!(
                host_fallbacks_here() - before,
                0,
                "a plain thread counts on card 0, not here"
            );
        });
    }
}
