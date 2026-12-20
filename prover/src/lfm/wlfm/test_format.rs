use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use multilinear::whir_chain::{ChainConfig, GrindBits, RoundForm, WhirRounds};

// The ignored card identity runs alone. Its builders run on their own
// threads, so the stack cap must be visible to the whole test process.
#[cfg(all(feature = "cuda", feature = "test-security"))]
static SMALL_CARD_STACK: AtomicBool = AtomicBool::new(false);

#[cfg(all(feature = "cuda", feature = "test-security"))]
pub(crate) struct SmallCardStack(bool);

#[cfg(all(feature = "cuda", feature = "test-security"))]
impl Drop for SmallCardStack {
    fn drop(&mut self) {
        SMALL_CARD_STACK.store(self.0, Ordering::Relaxed);
    }
}

#[cfg(all(feature = "cuda", feature = "test-security"))]
pub(crate) fn use_small_card_stack() -> SmallCardStack {
    SmallCardStack(SMALL_CARD_STACK.swap(true, Ordering::Relaxed))
}

#[cfg(all(feature = "cuda", feature = "test-security"))]
pub(super) fn small_card_stack() -> bool {
    SMALL_CARD_STACK.load(Ordering::Relaxed)
}

thread_local! {
    static UNGROUND: Cell<bool> = const { Cell::new(false) };
    static QUERIES: Cell<Option<usize>> = const { Cell::new(None) };
    static CHUNK_LOG: Cell<Option<u32>> = const { Cell::new(None) };
    static NARROW_CHIPS: Cell<Option<bool>> = const { Cell::new(None) };
    static CHIP_RECORDS: Cell<Option<bool>> = const { Cell::new(None) };
    static LEAN_BESIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static GROUP_POLYS: Cell<Option<usize>> = const { Cell::new(None) };
    static STACK_LOG: Cell<Option<usize>> = const { Cell::new(None) };
    static CHIP_CUTS: Cell<[Option<u32>; crate::lfm::compiler::NUM_CHIPS]> =
        const { Cell::new([None; crate::lfm::compiler::NUM_CHIPS]) };
    static SPLIT_REMAINDERS: Cell<Option<bool>> = const { Cell::new(None) };
    static SPLIT_MIN_SAVING: Cell<Option<usize>> = const { Cell::new(None) };
}

/// The levels driver builds on scoped threads. Tests that use these
/// options run alone, so the base, those threads and the verifier agree.
static DRIVER_OPTIONS: AtomicBool = AtomicBool::new(false);

pub(crate) struct DriverOptions(bool);

impl Drop for DriverOptions {
    fn drop(&mut self) {
        DRIVER_OPTIONS.store(self.0, Ordering::Relaxed);
    }
}

pub(crate) fn set_driver_options() -> DriverOptions {
    DriverOptions(DRIVER_OPTIONS.swap(true, Ordering::Relaxed))
}

pub(crate) fn apply_driver_options(mut config: ChainConfig) -> ChainConfig {
    if DRIVER_OPTIONS.load(Ordering::Relaxed) {
        let options = super::ProofOptions::default_test_options();
        config.num_queries = options.fri_number_of_queries;
        config.grind.folding = config.grind.folding.min(options.grinding_factor);
        config.grind.ood = config.grind.ood.min(options.grinding_factor);
        config.grind.query = config.grind.query.min(options.grinding_factor);
    }
    config
}

pub(crate) struct StackLog(Option<usize>);

impl Drop for StackLog {
    fn drop(&mut self) {
        STACK_LOG.with(|c| c.set(self.0));
    }
}

/// Every W-LFM build and verify on this thread stacks its columns under a
/// cap of `2^log` cells until the guard drops.
pub(crate) fn set_stack_log(log: usize) -> StackLog {
    StackLog(STACK_LOG.with(|c| c.replace(Some(log))))
}

/// Every W-LFM build and verify on this thread groups `polys` stacked
/// polynomials a group until the guard drops.
pub(crate) struct GroupPolysOverride(Option<usize>);

impl Drop for GroupPolysOverride {
    fn drop(&mut self) {
        GROUP_POLYS.with(|c| c.set(self.0));
    }
}

pub(crate) fn set_group_polys(polys: usize) -> GroupPolysOverride {
    GroupPolysOverride(GROUP_POLYS.with(|c| c.replace(Some(polys))))
}

pub(crate) fn group_polys() -> Option<usize> {
    GROUP_POLYS.with(Cell::get)
}

/// Every W-LFM build on this thread cuts its chips at `2^log` rows until
/// the guard drops.
pub(crate) struct ChunkOverride(Option<u32>);

impl Drop for ChunkOverride {
    fn drop(&mut self) {
        CHUNK_LOG.with(|c| c.set(self.0));
    }
}

pub(crate) fn set_chunk_log(log: u32) -> ChunkOverride {
    ChunkOverride(CHUNK_LOG.with(|c| c.replace(Some(log))))
}

pub(super) fn chunk_log() -> Option<u32> {
    CHUNK_LOG.with(Cell::get)
}

/// Every W-LFM build on this thread cuts each named LFM chip at its own
/// `2^log` rows (a keyed per-family cut, route-2 pricing) until the guard
/// drops; the other chips keep the build's cut.
pub(crate) struct ChipCuts([Option<u32>; crate::lfm::compiler::NUM_CHIPS]);

impl Drop for ChipCuts {
    fn drop(&mut self) {
        CHIP_CUTS.with(|c| c.set(self.0));
    }
}

pub(crate) fn set_chip_cuts(cuts: [Option<u32>; crate::lfm::compiler::NUM_CHIPS]) -> ChipCuts {
    ChipCuts(CHIP_CUTS.with(|c| c.replace(cuts)))
}

pub(super) fn chip_cut(chip: usize) -> Option<u32> {
    CHIP_CUTS.with(Cell::get).get(chip).copied().flatten()
}

/// Every W-LFM build on this thread splits (or keeps) its chips' remainders
/// ([`super::chip_chunk_rows_split`]) until the guard drops (route-2 pricing).
pub(crate) struct SplitRemainders(Option<bool>);

impl Drop for SplitRemainders {
    fn drop(&mut self) {
        SPLIT_REMAINDERS.with(|c| c.set(self.0));
    }
}

pub(crate) fn set_split_remainders(split: bool) -> SplitRemainders {
    SplitRemainders(SPLIT_REMAINDERS.with(|c| c.replace(Some(split))))
}

pub(super) fn split_remainders() -> Option<bool> {
    SPLIT_REMAINDERS.with(Cell::get)
}

/// Every split on this thread takes `rows` as its least saving (a fixture's small chips) until
/// the guard drops.
pub(crate) struct SplitMinSaving(Option<usize>);

impl Drop for SplitMinSaving {
    fn drop(&mut self) {
        SPLIT_MIN_SAVING.with(|c| c.set(self.0));
    }
}

pub(crate) fn set_split_min_saving(rows: usize) -> SplitMinSaving {
    SplitMinSaving(SPLIT_MIN_SAVING.with(|c| c.replace(Some(rows))))
}

pub(super) fn split_min_saving() -> Option<usize> {
    SPLIT_MIN_SAVING.with(Cell::get)
}

pub(crate) fn narrow_chips() -> Option<bool> {
    NARROW_CHIPS.with(Cell::get)
}

/// Every W-LFM fill on this thread holds its chips as records
/// (`Some(true)`) or not until the guard drops.
pub(crate) struct ChipRecordsOverride(Option<bool>);

impl Drop for ChipRecordsOverride {
    fn drop(&mut self) {
        CHIP_RECORDS.with(|c| c.set(self.0));
    }
}

pub(crate) fn set_chip_records(on: bool) -> ChipRecordsOverride {
    ChipRecordsOverride(CHIP_RECORDS.with(|c| c.replace(Some(on))))
}

pub(crate) fn chip_records() -> Option<bool> {
    CHIP_RECORDS.with(Cell::get)
}

/// Every level run started on this thread fills level 1's lean round
/// tables beside its execution (`Some(true)`) or not until the guard
/// drops.
pub(crate) struct LeanBesideOverride(Option<bool>);

impl Drop for LeanBesideOverride {
    fn drop(&mut self) {
        LEAN_BESIDE.with(|c| c.set(self.0));
    }
}

pub(crate) fn set_lean_beside(on: bool) -> LeanBesideOverride {
    LeanBesideOverride(LEAN_BESIDE.with(|c| c.replace(Some(on))))
}

pub(crate) fn lean_beside() -> Option<bool> {
    LEAN_BESIDE.with(Cell::get)
}

/// The override, restored when dropped.
pub(crate) struct Override {
    unground: bool,
    queries: Option<usize>,
}

impl Drop for Override {
    fn drop(&mut self) {
        UNGROUND.with(|c| c.set(self.unground));
        QUERIES.with(|c| c.set(self.queries));
    }
}

/// Every W-LFM config on this thread ungrinded, and at `queries` queries
/// when given, until the guard drops.
pub(crate) fn set(queries: Option<usize>) -> Override {
    Override {
        unground: UNGROUND.with(|c| c.replace(true)),
        queries: QUERIES.with(|c| c.replace(queries)),
    }
}

pub(super) fn apply(config: ChainConfig) -> ChainConfig {
    let mut config = apply_driver_options(config);
    let stack_log = STACK_LOG
        .with(Cell::get)
        .or_else(|| DRIVER_OPTIONS.load(Ordering::Relaxed).then_some(15));
    if let Some(log) = stack_log {
        config.format.stack = multilinear::whir_chain::StackVars::new(log).expect("test stack cap");
    }
    let unground = UNGROUND.with(Cell::get);
    if unground {
        config.grind = GrindBits::uniform(0);
    }
    let queries = QUERIES.with(Cell::get);
    match config.format.rounds {
        RoundForm::Unset => {
            if let Some(q) = queries {
                config.num_queries = q;
            }
        }
        // Under the WHIR round form round 0's count is the rule's at the
        // form's target and union bound (`check_round_form`), so an override
        // restamps the form rather than leave a count the prover refuses: the
        // grind dropped keeps the target and charges its bits to the queries;
        // a count asked for takes the smallest target whose count reaches it
        // (two queries are below any target's count, so they get one bit's).
        RoundForm::Whir(w) if unground || queries.is_some() => {
            let count = |bits: u8| {
                multilinear::query_count::num_queries(
                    config.log_blowup,
                    w.union_rounds(),
                    bits,
                    config.grind.query,
                )
            };
            let bits = match queries {
                Some(q) => (1..=w.security_bits())
                    .find(|&b| count(b) >= q)
                    .unwrap_or(w.security_bits()),
                None => w.security_bits(),
            };
            let mut stamped = WhirRounds::new(w.shrink(), bits, w.union_rounds())
                .expect("the form's own shrink and union");
            if let Some(max) = w.max_vars() {
                stamped = stamped.with_max_vars(max).expect("the form's own height");
            }
            if w.caps_by_queries() {
                stamped = stamped.with_caps_by_queries();
            }
            config.num_queries = count(bits);
            config.format.rounds = RoundForm::Whir(stamped);
        }
        RoundForm::Whir(_) => {}
    }
    config
}

/// Design B canon census (tests only): an explicit table plan for the shapes this thread builds
/// from rows equal to `real`: each LFM group's chunk list (in [`super::table_rows`]' order, the
/// fixed range group last), the lean families' chunk lists, and the group sizes for the shape
/// list equal to `sizes.0`. `None` keeps the format's own function.
#[derive(Clone, Debug, Default)]
pub(crate) struct CanonPlan {
    pub(crate) real: Vec<usize>,
    pub(crate) lfm: Vec<Option<Vec<usize>>>,
    pub(crate) rounds: Option<Vec<usize>>,
    pub(crate) heads: Option<Vec<usize>>,
    pub(crate) muxes: Option<Vec<usize>>,
    pub(crate) caps: Option<Vec<usize>>,
    pub(crate) cap_reads: Option<Vec<usize>>,
    /// The `B2L_ROUND` / `B2L_HEAD` chunk lists (applied only under a BLAKE2b hash).
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(dead_code)
    )]
    pub(crate) b2l_rounds: Option<Vec<usize>>,
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(dead_code)
    )]
    pub(crate) b2l_heads: Option<Vec<usize>>,
    pub(crate) sizes: Option<(Vec<(usize, usize)>, Vec<usize>)>,
}

thread_local! {
    static CANON: std::cell::RefCell<Vec<CanonPlan>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Every W-LFM shape on this thread from rows matching one of `plans` takes that plan until the
/// guard drops.
pub(crate) struct CanonOverride(Vec<CanonPlan>);

impl Drop for CanonOverride {
    fn drop(&mut self) {
        CANON.with(|c| *c.borrow_mut() = std::mem::take(&mut self.0));
    }
}

pub(crate) fn set_canon(plans: Vec<CanonPlan>) -> CanonOverride {
    CanonOverride(CANON.with(|c| std::mem::replace(&mut *c.borrow_mut(), plans)))
}

/// The plan for rows `real`, if any.
pub(super) fn canon_for(real: &[usize]) -> Option<CanonPlan> {
    CANON.with(|c| c.borrow().iter().find(|p| p.real == real).cloned())
}

/// The group sizes a plan names for exactly `shapes`, if any.
pub(super) fn canon_sizes(shapes: &[(usize, usize)]) -> Option<Vec<usize>> {
    CANON.with(|c| {
        c.borrow().iter().find_map(|p| {
            p.sizes
                .as_ref()
                .filter(|(s, _)| s.as_slice() == shapes)
                .map(|(_, z)| z.clone())
        })
    })
}
