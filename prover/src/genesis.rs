//! Page layouts shared by block proving and verification.

use stark::multilinear_table::PreparedColumn;

use crate::tables::page::PageConfig;

/// Genesis page height comes from [`crate::tables::page::DEFAULT_PAGE_SIZE`]. The verifier gets the same height
/// from [`crate::tables::page::preprocessed_columns`] independently of the proof.
#[cfg(test)]
pub(crate) const PAGE_NUM_VARS: usize =
    crate::tables::page::DEFAULT_PAGE_SIZE.trailing_zeros() as usize;

/// Stack both preprocessed columns, `[OFFSET, INIT]`. `check_preprocessed` skips only a prefix, so
/// stacking INIT alone would leave an unrepresentable skip set.
pub(crate) const PAGE_PREPROCESSED_COLUMNS: usize = 2;

/// Sparse INIT evaluation hoists `num_vars` complements and spends `num_vars` rows per nonzero
/// entry in the equality-weighted sum. A zero page still pays the fixed term.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn sparse_leg_rows(num_vars: usize, nonzero: usize) -> usize {
    num_vars + num_vars * nonzero
}

/// The shared prepared chain's charge, paid once for the candidate set; page-specific costs belong
/// in [`marginal_stacked_rows`]. A routing threshold, not a soundness bound: priced on the old
/// felt-sponge cost form (a 24-variable chain) and pinned by value.
pub(crate) const PREPARED_LEG_ROWS: usize = 175_066;

/// Charge at the stack height for every genesis page. Prover, verifier and emitter can derive this
/// from page configs before routing. Charging at the selected stack's height would make eligibility
/// depend on its own result. The full count bounds every selected stack.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const fn fixed_stack_vars(num_vars: usize, genesis_pages: usize) -> usize {
    num_vars + (2 * genesis_pages).next_power_of_two().trailing_zeros() as usize
}

/// Reference value of [`fixed_stack_vars`] for the block fixture. Production derives the height
/// from the run's page configs.
pub(crate) const BLOCK_STACK_VARS: usize = 24;

/// Each stacked column pays for absorb/unpack, challenge powers and column indexing outside
/// `weight_at_rows`. Tests pin this constant to the LFM cost model so the modules can remain
/// independent.
pub(crate) const STACKED_ROWS_PER_COLUMN: usize = 3;

/// The extra sponge rows charged per page. A routing threshold, not a soundness bound: priced on the
/// old felt-sponge cost form (a page's six coordinates moved its squeeze by at most three rows) and
/// pinned by value.
pub(crate) const MAX_SPONGE_MARGINAL: usize = 3;

/// Upper bound on one page's added stack rows. Its two columns share one opening point and one
/// equality weight, costing `5 * num_vars` with accumulation. Each column pays for its prefix
/// indicator and [`STACKED_ROWS_PER_COLUMN`]. The shared squeeze adds at most
/// [`MAX_SPONGE_MARGINAL`]. The shared prefix subtraction is charged to the polynomial once.
///
/// Evaluate at [`fixed_stack_vars`] of the genesis count so the charge is independent of earlier
/// decisions. This upper bound makes the total savings conservative.
pub(crate) const fn marginal_stacked_rows(num_vars: usize, n_fixed: usize) -> usize {
    // `max(n_fixed - num_vars, 1)` without `Ord::max`, which is not const: a
    // column filling the whole stack has no indicator and pays only its fold.
    let prefix = if n_fixed > num_vars + 1 {
        n_fixed - num_vars
    } else {
        1
    };
    5 * num_vars
        + PAGE_PREPROCESSED_COLUMNS * prefix
        + PAGE_PREPROCESSED_COLUMNS * STACKED_ROWS_PER_COLUMN
        + MAX_SPONGE_MARGINAL
}
/// A page qualifies when its sparse cost exceeds its marginal stack cost. The charge uses the full
/// genesis-page height, so eligibility is independent of other pages and their order.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn is_candidate(num_vars: usize, n_fixed: usize, nonzero: usize) -> bool {
    nonzero >= candidate_threshold_entries(num_vars, n_fixed)
}

/// The least entry count whose sparse cost strictly exceeds [`marginal_stacked_rows`]. Use floor
/// plus one: ceiling division would admit equality when the division is exact.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn candidate_threshold_entries(num_vars: usize, n_fixed: usize) -> usize {
    if num_vars == 0 {
        // A page of no rows has no sparse leg to save, so nothing qualifies.
        return usize::MAX;
    }
    marginal_stacked_rows(num_vars, n_fixed).saturating_sub(num_vars) / num_vars + 1
}

/// What carrying one candidate SAVES: its sparse leg, less what it adds to the
/// prepared one. Zero for a page that is not a candidate.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn page_savings(num_vars: usize, n_fixed: usize, nonzero: usize) -> usize {
    sparse_leg_rows(num_vars, nonzero).saturating_sub(marginal_stacked_rows(num_vars, n_fixed))
}

/// Stack every candidate only if their combined savings exceed the shared chain cost. Charging the
/// chain per page would reject sets that save rows together.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn chain_is_paid(total_savings: usize) -> bool {
    total_savings > PREPARED_LEG_ROWS
}

/// Upper bound on a sparse page's nonzero entries at the run's stack height. A rejected candidate
/// saves at most the shared chain cost because its savings are at most the set's. A noncandidate
/// saves zero and stays below the same bound.
///
/// ```text
/// num_vars + num_vars * S - MARGINAL <= PREPARED_LEG_ROWS
/// S <= (PREPARED_LEG_ROWS + MARGINAL - num_vars) / num_vars
/// ```
pub(crate) fn densest_sparse_entries(num_vars: usize, n_fixed: usize) -> usize {
    if num_vars == 0 {
        return 0;
    }
    (PREPARED_LEG_ROWS + marginal_stacked_rows(num_vars, n_fixed)).saturating_sub(num_vars)
        / num_vars
}

/// Count only pages with a public genesis INIT column. Prover and verifier see different private
/// bytes, so those pages must stay outside the routing inputs.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn genesis_page_count(configs: &[PageConfig]) -> usize {
    configs.iter().filter(|c| !c.is_private_input).count()
}

/// How many of a page's genesis bytes are nonzero — the only quantity the
/// threshold reads.
///
/// `init_values` is not padded to the page, so every offset at or past its
/// length is zero and costs nothing; a `None` page is zero to the last byte.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn nonzero_entries(config: &PageConfig) -> usize {
    config
        .init_values
        .as_ref()
        .map(|values| values.iter().filter(|&&b| b != 0).count())
        .unwrap_or(0)
}

/// One page as the genesis routing decision sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PageRoute {
    /// Its index among the AIR set's pages — the index a `PreparedColumn`
    /// names.
    pub table: usize,
    pub page_base: u64,
    pub nonzero: usize,
    /// `false` for a private-input page, which presents no INIT column at all.
    pub has_init: bool,
    /// Whether the page clears the marginal cost. Keep this separate from `dense`, which also
    /// requires the whole set to pay for the shared chain.
    pub candidate: bool,
    /// Both parts' answer: the opening carries this page.
    pub dense: bool,
}

/// Which genesis pages the prepared opening carries, and what it costs the pages
/// it leaves behind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GenesisStackPlan {
    /// Every touched page, in the AIR set's own page order.
    pub routes: Vec<PageRoute>,
    /// Settle both columns of each dense page in canonical page-base order. Prepared runs pair
    /// opening claims to tables positionally. Keep `multilinear_table::prepared_runs`'s order check
    /// or an opening could be matched to the wrong page.
    pub at: Vec<PreparedColumn>,
    /// The rows the pages NOT carried still cost by the sparse form.
    pub sparse_rows: usize,
    /// Height used to charge each marginal, computed once from the genesis count via
    /// [`fixed_stack_vars`].
    pub n_fixed: usize,
    /// What the candidate set saves, the quantity part 2 weighs against
    /// [`PREPARED_LEG_ROWS`]. Nonzero even when nothing was carried: that is
    /// the reading that says the chain was refused rather than unwanted.
    pub savings: usize,
}

/// Page-table offsets of the dense genesis pages, in ascending page-base order.
#[cfg(feature = "parallel")]
pub(crate) fn dense_page_tables(
    configs: &[PageConfig],
    tables: &[crate::tables::page_w::PageTable],
) -> Vec<usize> {
    let plan = genesis_stack_plan(configs, crate::tables::page_w::NUM_VARS);
    tables
        .iter()
        .enumerate()
        .filter_map(|(i, table)| plan.routes[table.first].dense.then_some(i))
        .collect()
}

/// Derive the routing from page configs: a page's route `table` is its index in `configs`, the AIR
/// set's own page order. Prepared column indices must follow that order because prover and verifier
/// match them positionally.
///
/// First total the savings of eligible pages, then route every candidate if the total pays for the
/// shared chain. Routing during the first pass would make the plan depend on iteration order.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn genesis_stack_plan(configs: &[PageConfig], num_vars: usize) -> GenesisStackPlan {
    genesis_stack_plan_with_count(configs, num_vars, genesis_page_count(configs))
}

/// Route the supplied pages at the cost for `genesis_pages` public pages.
/// ELF-only key generation uses this to account for zero-init runtime pages.
pub(crate) fn genesis_stack_plan_with_count(
    configs: &[PageConfig],
    num_vars: usize,
    genesis_pages: usize,
) -> GenesisStackPlan {
    let pages: Vec<GenesisPage> = configs
        .iter()
        .map(|config| GenesisPage {
            page_base: config.page_base,
            is_private_input: config.is_private_input,
            nonzero: if config.is_private_input {
                0
            } else {
                nonzero_entries(config)
            },
        })
        .collect();
    genesis_stack_plan_of_pages(&pages, num_vars, genesis_pages)
}

/// What the genesis routing reads of a page: its base, whether it is private, and (when not
/// private) its count of nonzero genesis bytes ([`nonzero_entries`]). Route 2's AIR-free frame
/// gives the count from its key's ELF frame (computed at key build from the ELF's bytes), never by
/// scanning the page per proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GenesisPage {
    pub page_base: u64,
    pub is_private_input: bool,
    pub nonzero: usize,
}

/// [`genesis_stack_plan_with_count`] over the pages as the routing reads them: ONE implementation
/// for the frame (its page configs) and route 2's AIR-free frame (its key's page counts).
pub(crate) fn genesis_stack_plan_of_pages(
    configs: &[GenesisPage],
    num_vars: usize,
    genesis_pages: usize,
) -> GenesisStackPlan {
    // Both passes charge at the height implied by the public genesis count, before any page is
    // selected.
    let n_fixed = fixed_stack_vars(num_vars, genesis_pages);

    // PASS 1 — candidacy, and what the candidates would save between them.
    let mut routes: Vec<PageRoute> = Vec::with_capacity(configs.len());
    let mut savings = 0usize;
    for (page, config) in configs.iter().enumerate() {
        // ⛔ The private filter comes FIRST and is not the threshold's business;
        // see the section header for what a threshold reading those bytes does.
        let has_init = !config.is_private_input;
        let nonzero = if has_init { config.nonzero } else { 0 };
        let candidate = has_init && is_candidate(num_vars, n_fixed, nonzero);
        if candidate {
            savings += page_savings(num_vars, n_fixed, nonzero);
        }
        routes.push(PageRoute {
            table: page,
            page_base: config.page_base,
            nonzero,
            has_init,
            candidate,
            dense: false,
        });
    }

    // PASS 2 — the chain, paid for the whole set or for none of it.
    let paid = chain_is_paid(savings);
    let mut at = Vec::new();
    let mut sparse_rows = 0usize;
    for route in &mut routes {
        route.dense = route.candidate && paid;
        if route.dense {
            // BOTH preprocessed columns, in index order: the prefix
            // `check_preprocessed` skips. See `PAGE_PREPROCESSED_COLUMNS`.
            at.extend(stark::multilinear_table::leading_columns(
                route.table,
                PAGE_PREPROCESSED_COLUMNS,
            ));
        } else if route.has_init {
            sparse_rows += sparse_leg_rows(num_vars, route.nonzero);
        }
    }

    GenesisStackPlan {
        routes,
        at,
        sparse_rows,
        n_fixed,
        savings,
    }
}

#[cfg(all(test, feature = "parallel"))]
#[test]
fn genesis_dense_set_is_stable_across_runtime_page_counts() {
    use crate::tables::{page::DEFAULT_PAGE_SIZE, page_w, trace_builder::Traces};

    let bytes = crate::test_utils::asm_elf_bytes("dense_data_page_touch");
    let elf = executor::elf::Elf::load(&bytes).expect("the dense-page ELF");
    let dense_at = |count| {
        let ranges = [crate::RuntimePageRange {
            base: 0x1_0000_0000,
            count,
        }];
        let configs = Traces::page_configs_from_elf_and_runtime(&elf, &ranges, 0, 16_400)
            .expect("the ELF and runtime pages");
        assert_eq!(
            configs.iter().filter(|c| c.init_values.is_none()).count() as u64,
            count
        );
        assert_eq!(ranges[0].base % DEFAULT_PAGE_SIZE as u64, 0);
        genesis_stack_plan(&configs, page_w::NUM_VARS)
            .routes
            .into_iter()
            .filter_map(|route| route.dense.then_some(route.page_base))
            .collect::<Vec<_>>()
    };
    let dense = dense_at(100);
    assert!(!dense.is_empty());
    for count in [512, 513, 16_384] {
        assert_eq!(dense_at(count), dense, "{count} runtime pages");
    }
}
