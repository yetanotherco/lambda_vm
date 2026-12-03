//! Page layouts shared by block proving and verification.

use stark::multilinear_table::PreparedColumn;

use crate::tables::page::{self, PageConfig};

/// A page table's height in variables.
///
/// ⚠ DERIVED FROM [`page::DEFAULT_PAGE_SIZE`] AND NOT FROM A PROOF. Every
/// GLOBAL_MEMORY table is one page tall and [`page::preprocessed_columns`]
/// builds columns of exactly that many rows, so this is a property of the page
/// and not a claim a bundle gets to make.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const PAGE_NUM_VARS: usize = page::DEFAULT_PAGE_SIZE.trailing_zeros() as usize;

/// How many preprocessed columns a genesis page presents: `[OFFSET, INIT]`.
///
/// ⚠ THE STACK TAKES BOTH, AND THAT IS A PRICE PAID TO A CONTRACT. Only INIT is
/// worth an opening — OFFSET is the identity ramp, whose extension is
/// `sum_k 2^k * r_k` and costs `num_vars - 1` rows to check outright. But
/// `check_preprocessed` skips a PREFIX of a table's preprocessed columns, and
/// `{1}` is not one, so settling INIT alone is inexpressible. Taking `{0, 1}`
/// keeps that contract unchanged at a cost of about 150 rows on the block: 34
/// lost ramps against 188 for two more stacked columns (51 against 282 on the
/// old guest's three dense pages), on a hybrid costing order `10^5`.
pub(crate) const PAGE_PREPROCESSED_COLUMNS: usize = 2;

/// The rows the in-guest verifier spends discharging one page's INIT by the
/// sparse closed form: `MLE(r) = sum_{v_i != 0} v_i * eq(r, i)`, which is
/// `num_vars` complements hoisted plus `num_vars` rows per nonzero entry.
///
/// An all-zero page costs `num_vars` — the interned zero — and not nothing,
/// which is why the block's 26 zero pages are 468 rows and not 0.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn sparse_leg_rows(num_vars: usize, nonzero: usize) -> usize {
    num_vars + num_vars * nonzero
}

/// PART 2's term: the rows the prepared leg costs ONCE, however many pages it
/// carries — the stacked chain itself.
///
/// ⛔⛔ THIS IS AN UPPER BOUND, NOT THE STACK'S COST, and calling it the cost
/// would be a number answering a retired question. It is V1i's card-free sizing
/// of a stacked family polynomial at **24 variables over 35 columns**; the stack
/// this code actually builds is `2 * n_dense` columns at
/// `PAGE_NUM_VARS + ceil(log2(2 * n_dense))` variables — six columns at 21 on
/// the block. Fewer variables means fewer rounds means fewer rows, so the real
/// chain is CHEAPER than this and the rule is conservative in the direction that
/// matters: the carried set must be worth more than the chain could possibly
/// cost before anything joins it.
///
/// ⚠ IT PAYS FOR THE CHAIN AND FOR NOTHING ELSE. What a page adds to the leg by
/// being carried is [`marginal_stacked_rows`], and that is charged to the page
/// in part 1. Charging this constant per page — the rule this replaces — asked
/// each page to pay for a chain all of them share.
///
/// ⚠ CONFIGURATION IS PART OF THE NUMBER. Chain rows move with blowup, folding
/// and the query count. It is a constant here rather than a call because of the
/// layering note above, and `lfm::whir_chain_tests` is where it is PINNED
/// against `chain_shape_rows` at the block's shape — the assertion that keeps
/// the word "bound" honest.
pub(crate) const PREPARED_LEG_ROWS: usize = 175_066;

/// The stack height the rule CHARGES AT, which is deliberately not the height
/// the stack will have: `num_vars + ceil(log2(2 * genesis_pages))`.
///
/// ⛔⛔ WHY A FIXED HEIGHT AT ALL. The real stack stands at
/// `num_vars + ceil(log2(2 * n_dense))`, and `n_dense` is the ANSWER — a
/// marginal evaluated there would be defined in terms of its own output, and
/// prover, verifier and emitter would each have to guess where the recursion
/// settled. Evaluating at every touched genesis page instead is a FIXED
/// quantity all three read off the same page configs, before any routing
/// decision is made. `n_dense <= genesis_pages`, so it is at or above the real
/// height.
///
/// ★ AND THIS IS THE BRACKET THE MARGINAL IS EVALUATED AT, per run.
/// [`marginal_stacked_rows`] reads it, so a run standing taller is charged MORE
/// rather than charged too little — which is the whole gain over the literal
/// this replaces. The block's twenty-eight pages give 24 ([`BLOCK_STACK_VARS`]); a
/// lone page gives 19 and is charged 101 rather than the block's 111.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const fn fixed_stack_vars(num_vars: usize, genesis_pages: usize) -> usize {
    num_vars + (2 * genesis_pages).next_power_of_two().trailing_zeros() as usize
}

/// The bracket the block's twenty-eight genesis pages put the stack at, and the
/// bracket every consequence quoted in these docs is quoted AT.
///
/// ⛔⛔ A MARGINAL HAS NO MEANING WITHOUT ITS BRACKET, which is exactly what
/// the literal this replaces could not carry. [`marginal_stacked_rows`] is 101
/// at a one-page stack, 111 here and 113 one bracket up; `τ` is 5 below 23
/// variables and 6 from there. A number quoted for "the rule" is quoted at this
/// bracket unless it names another, and a run standing elsewhere is charged its
/// own.
///
/// ⚠ IT IS A READING OF [`fixed_stack_vars`], NOT AN INPUT TO ANYTHING. No
/// production path reads it — `genesis_stack_plan` computes the bracket from
/// the configs it was handed — and `the_form_and_the_bracket_it_is_quoted_at`
/// asserts the two agree.
pub(crate) const BLOCK_STACK_VARS: usize = 24;

/// The rows a stacked column costs OUTSIDE `weight_at_rows`: its
/// `absorb_unpack_rows()`, its share of `challenge_powers_rows(columns)` and its
/// entry in `columns_of(..)` — one row each.
///
/// ⚠ A LITERAL RATHER THAN THREE CALLS, for the layering reason
/// [`PREPARED_LEG_ROWS`] gives: this module does not depend on `lfm`'s cost
/// forms, and the pin is what ties this number to them.
pub(crate) const STACKED_ROWS_PER_COLUMN: usize = 3;

/// The most rows one more carried page can add to the THREADED sponge — the one
/// term of the marginal with no closed form, and a PROVEN BOUND rather than a
/// measurement.
///
/// `stacked_verify_cost` absorbs `COORDINATES_PER_EXT` = 3 coordinates per
/// column into ONE buffer and squeezes once, at
/// `squeeze_rows(f) = f.div_ceil(4) + f.div_ceil(8) + 1`. A page is
/// [`PAGE_PREPROCESSED_COLUMNS`] columns, so six more felts, and the `+ 1` is
/// per-squeeze and differences away:
///
/// ```text
/// Δ ceil(f/4)  over  f -> f + 6   ∈ {1, 2}
/// Δ ceil(f/8)  over  f -> f + 6   ∈ {0, 1}
/// ⇒ s ∈ {1, 2, 3}, and the bound is 3
/// ```
///
/// ⚠ THE BOUND IS EXACT AND THE VALUE IS NOT. `s` cycles `2, 3, 1, 3` with
/// period 4 as pages are added, so the marginal at ONE bracket is a spread of
/// three values and the form charges the dearest. Six felts divide neither 4
/// nor 8, which is the whole of why there is a spread to bound.
pub(crate) const MAX_SPONGE_MARGINAL: usize = 3;

/// PART 1's term: the rows ONE MORE carried page adds to the prepared leg, at a
/// stack standing at `n_fixed` variables.
///
/// ⛔⛔ THREE SHAPES WERE TRIED AND THE ARITHMETIC WAS NEVER THE PROBLEM:
///
/// 1. a FORMULA, wrong because it omitted terms — two careful readings of it
///    each found a term the other's lacked, one the three rows per column paid
///    outside `weight_at_rows`, the other a shared `Sub` that differences to
///    ZERO;
/// 2. a LITERAL, wrong because the quantity is not constant — it took three
///    values at one bracket and a different three one bracket up, and a literal
///    carries its bracket only in prose, where prose goes stale;
/// 3. a FORMULA again, whose one irreducible term is a proven BOUND.
///
/// ★ THE LESSON, which is the part worth carrying to the next cost like this:
/// when a cost splits into a deterministic part and a bounded nondeterministic
/// one, WRITE BOTH. A literal hides the split; a form that omits the bound
/// looks complete while being wrong.
///
/// **The terms**, each by its shape (`lfm::whir_stacked::weight_at_rows`,
/// `lfm::whir_stacked::stacked_verify_cost`):
///
/// 1. `5 * num_vars` — one `eq` over the page's own variables plus the `MulAdd`
///    that joins its group: `4n + (n - 1) + 1`. A page's two preprocessed
///    columns settle at ONE point, its own table's, so they are one group and
///    pay one `eq` between them.
/// 2. [`PAGE_PREPROCESSED_COLUMNS`] prefix indicators at
///    `max(n_fixed - num_vars, 1)` rows apiece. ⚠ THIS is the term that makes
///    the marginal a function of the bracket rather than a number: it grows two
///    rows per prefix bit, so the same page costs 101 in a one-page stack, 111
///    in the block's and 113 one bracket above it.
/// 3. [`STACKED_ROWS_PER_COLUMN`] per column, the rows paid outside
///    `weight_at_rows`.
/// 4. [`MAX_SPONGE_MARGINAL`], the threaded sponge's contribution — the term
///    with no closed form, bounded rather than computed.
///
/// ⛔ A FIFTH TERM IS NOT IN THE MARGINAL AT ALL: the shared `Sub`
/// `weight_at_rows` emits once per prefix POSITION any column of the polynomial
/// reads as a zero bit. It is per-POLYNOMIAL, so differenced across one more
/// page it contributes ZERO. It was carried here for a while as "≤ 1,
/// amortised"; differencing is what exposed that as a fudge, and it is why the
/// `+ 6` sits beside a 102 and not a 103.
///
/// ★ SET-INDEPENDENCE SURVIVES THE CHANGE, which is the property the single
/// literal was protecting. `n_fixed` is [`fixed_stack_vars`] of the GENESIS
/// PAGE COUNT, a quantity prover, verifier and emitter each derive from the ELF
/// and the touched page list before any routing decision exists. It is NOT
/// `n_dense`, which is this rule's own output — see [`fixed_stack_vars`].
///
/// ⚠ IT IS AN UPPER BOUND AT EVERY BRACKET, deliberately: part 1 asks a page to
/// beat the dearest position it could occupy, and part 2 understates the set's
/// savings, so both parts are conservative. The block is charged above its own
/// stack twice over — its two dense pages are four columns standing at
/// `n_stack` 20 with a prefix of 2, so its true weight marginal is 94 against
/// the 102 charged here, before `s`.
///
/// The pin
/// `lfm::whir_stacked_tests::the_marginal_the_routing_rule_charges_is_the_one_the_stack_bills`
/// is where this form is read off `stacked_verify_cost` rather than asserted
/// against itself.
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
/// PART 1: whether a page is even a CANDIDATE — whether keeping it sparse costs
/// more than carrying it would add to the leg.
///
/// ★ SET-INDEPENDENT, AND THE `n_fixed` ARGUMENT IS WHY IT STAYS SO. Both
/// sides of the comparison are this page's own nonzero count and a form
/// evaluated at the GENESIS PAGE COUNT's bracket — never at `n_dense`, which is
/// the answer. Nothing here depends on which other pages qualified or on the
/// order they were considered in, and prover, verifier and emitter reach the
/// same bracket from the same page configs.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn is_candidate(num_vars: usize, n_fixed: usize, nonzero: usize) -> bool {
    nonzero >= candidate_threshold_entries(num_vars, n_fixed)
}

/// The fewest nonzero entries that make a page a candidate — `τ`, the number
/// part 1 is quoted by, and the form [`is_candidate`] is decided on.
///
/// The least `S` with
/// `num_vars + num_vars * S > marginal_stacked_rows(num_vars, n_fixed)`,
/// which is floor plus one and NOT `div_ceil`: were the division exact,
/// `div_ceil` would hand back an `S` whose leg EQUALS the marginal rather than
/// exceeding it.
///
/// ⚠ `τ` IS DERIVED FROM THE MARGINAL AND IS NOT ITSELF A RULED QUANTITY. It
/// is 5 at this literal, holding at 5 for a marginal in `[90, 107]`, at 6 on
/// `[108, 125]` and at 7 on `[126, 143]` — so the form's 111 will make it 6.
/// The only page that difference reclassifies is one carrying five nonzero
/// genesis bytes,
/// and neither the block (0, or 61,514 and up) nor any fixture (112, 65,652)
/// sits there; `the_ruled_boundaries_hold_for_every_marginal_in_band` is the
/// reading of that rather than the assurance.
///
/// ⚠ ONE FORM, NOT TWO. Part 1 could as easily be the comparison
/// `sparse_leg_rows(..) > marginal_stacked_rows(..)`, and the two agree for
/// every `S` — `the_threshold_and_its_entry_count_are_one_rule` is the reading
/// of that rather than the algebra taken on trust. Deciding through `τ` keeps
/// the number a reader is quoted and the number the code branches on one
/// object.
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

/// PART 2: whether the candidate set is worth paying the chain for at all.
///
/// ⛔ EVALUATED ONCE, ON THE WHOLE SET, AND THAT IS WHY IT IS A SEPARATE PART.
/// The chain is paid once however many pages ride it, so no per-page rule can
/// see it: a per-page test with a fixed-cost term in it charges every page for
/// the same chain and refuses two pages that would gladly share one. That is
/// the case the single-page rule got wrong — two pages of 5,000 entries apiece
/// were each worth less than the chain and jointly worth more, and both stayed
/// sparse at 180,036 rows.
///
/// If this refuses, EVERY candidate stays sparse. There is no partial answer:
/// carrying a subset still pays the whole chain.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn chain_is_paid(total_savings: usize) -> bool {
    total_savings > PREPARED_LEG_ROWS
}

/// The most nonzero entries a page this rule leaves SPARSE can carry.
///
/// ⛔⛔ THE QUANTITY THE SPARSE-LEG CAP MUST CLEAR, and it is a property of the
/// two-part rule rather than of one page. A page is left sparse only when part
/// 2 refused, so the whole candidate set saved at most [`PREPARED_LEG_ROWS`];
/// the total is at least this page's own savings, so this page saved at most
/// that too. Invert [`page_savings`]:
///
/// ```text
/// num_vars + num_vars * S - MARGINAL <= PREPARED_LEG_ROWS
/// S <= (PREPARED_LEG_ROWS + MARGINAL - num_vars) / num_vars
/// ```
///
/// ⚠ IT BOUNDS A NON-CANDIDATE TOO, and by much more room: a page failing part
/// 1 has a sparse leg no larger than the marginal, which is three orders under
/// this. So the one number covers both ways a page can end up sparse.
///
/// ⛔ AND IT MOVES WITH THE BRACKET — one entry per `num_vars` rows of
/// marginal. At the block's 24 variables it is **9,731**, so the pair is
/// `(9,731 sparse, 9,732 dense)`, holding for a marginal in `[110, 127]`; at a
/// LONE page's 19 the marginal is 101 and the pair is `(9,730, 9,731)`, on
/// `[92, 109]`. ⚠ SO THE PAIR IS A PROPERTY OF THE RUN AND NOT OF THE RULE, and
/// no test hard-codes one: they assert this function and `+ 1` at a named
/// bracket, and the band assertion names the pair when it moves. The
/// cap-overlap conclusion is untouched at any of these values — the margin to
/// `MAX_SPARSE_INIT_ENTRIES` is six-fold.
pub(crate) fn densest_sparse_entries(num_vars: usize, n_fixed: usize) -> usize {
    if num_vars == 0 {
        return 0;
    }
    (PREPARED_LEG_ROWS + marginal_stacked_rows(num_vars, n_fixed)).saturating_sub(num_vars)
        / num_vars
}

/// How many of the pages are GENESIS pages — the count `n_fixed` is taken at.
///
/// ⚠ THE PRIVATE FILTER IS APPLIED HERE TOO, and for the same reason it is
/// applied in the plan: the prover's and the verifier's views of a private page
/// differ in their bytes, and a count that included them would still agree, but
/// a rule that read their bytes would not. Counting only what presents an INIT
/// column keeps every input to the routing decision one both sides derive from
/// the ELF.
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
    /// Its index in the AIR set, bookends included — the index a
    /// `PreparedColumn` names.
    pub table: usize,
    pub page_base: u64,
    pub nonzero: usize,
    /// `false` for a private-input page, which presents no INIT column at all.
    pub has_init: bool,
    /// PART 1's answer: keeping this page sparse costs more than carrying it
    /// would add to the leg.
    ///
    /// ⚠ RECORDED SEPARATELY FROM `dense` ON PURPOSE. A candidate that is not
    /// dense is a page the chain could not be paid for, and that is a different
    /// state from a page nobody wanted — the one the fixtures are actually in.
    /// Without this field a reader meets an absence and has to infer which rule
    /// produced it.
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
    /// Where each stacked column is settled, in stack order: both preprocessed
    /// columns of each dense page, dense pages in canonical page-base order.
    ///
    /// ⚠ THE ORDER IS A CONTRACT AND IS ASSERTED, NOT AGREED. Run `k` of the
    /// commitment settles table `k`'s claims, so a silent reorder would settle
    /// one page's values against another page's commitment while every value
    /// gate stayed green. `multilinear_table::prepared_runs` refuses a list that
    /// does not visit each table once in stack order.
    pub at: Vec<PreparedColumn>,
    /// The rows the pages NOT carried still cost by the sparse form.
    pub sparse_rows: usize,
    /// The height THIS run's stack would stand at, [`fixed_stack_vars`] of the
    /// genesis page count.
    ///
    /// ★ AND IT DECIDES THE MARGINAL. [`marginal_stacked_rows`] is evaluated
    /// here, so this field is the bracket every number in this plan is charged
    /// at — the block's 24, a lone page's 19. It is recorded rather than
    /// recomputed by readers for the reason the order in `at` is asserted: two
    /// spellings of one quantity is how they come to differ.
    pub n_fixed: usize,
    /// What the candidate set saves, the quantity part 2 weighs against
    /// [`PREPARED_LEG_ROWS`]. Nonzero even when nothing was carried: that is
    /// the reading that says the chain was refused rather than unwanted.
    pub savings: usize,
}

/// The routing decision, from the page configs and where the page family starts
/// in the AIR set.
///
/// `num_bookends` is how many local-to-global tables precede the pages — the
/// cross-epoch AIR set is every bookend then every page, and `WhirGlobalAirs`
/// is the one place that order is written. The `PreparedColumn::table` indices
/// this produces are indices into THAT order, because that is the order
/// `multi_prove` and `multi_verify` match positionally.
///
/// ⛔ TWO PASSES, BECAUSE PART 2 IS A PROPERTY OF THE SET. The first decides
/// candidacy and totals the savings; only then can the second know whether the
/// chain is paid for, and therefore whether any candidate is carried. Doing it
/// in one pass would mean deciding a page's fate before the quantity that
/// decides it has been computed — which is the set-dependence this rule is
/// built to avoid, wearing the other hat.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn genesis_stack_plan(
    configs: &[PageConfig],
    num_bookends: usize,
    num_vars: usize,
) -> GenesisStackPlan {
    // ⚠ COMPUTED ONCE AND CONSUMED BY BOTH PASSES. This is the height THIS
    // run's stack would stand at, and [`marginal_stacked_rows`] is evaluated at
    // it, so a run standing taller is charged MORE rather than charged too
    // little. It is derived from the genesis page COUNT — never from how many
    // pages turn out to be dense, which is this function's own output.
    let n_fixed = fixed_stack_vars(num_vars, genesis_page_count(configs));

    // PASS 1 — candidacy, and what the candidates would save between them.
    let mut routes: Vec<PageRoute> = Vec::with_capacity(configs.len());
    let mut savings = 0usize;
    for (page, config) in configs.iter().enumerate() {
        // ⛔ The private filter comes FIRST and is not the threshold's business;
        // see the section header for what a threshold reading those bytes does.
        let has_init = !config.is_private_input;
        let nonzero = if has_init { nonzero_entries(config) } else { 0 };
        let candidate = has_init && is_candidate(num_vars, n_fixed, nonzero);
        if candidate {
            savings += page_savings(num_vars, n_fixed, nonzero);
        }
        routes.push(PageRoute {
            table: num_bookends + page,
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
