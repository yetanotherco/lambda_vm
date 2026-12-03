//! The block format: the constants both sides take, the tree-drop and
//! base settings, [`BlockFormat`] and its statement tag.

use super::*;

/// How many stacked polynomials a group may take. A format constant: both sides
/// derive the groups from it ([`block_groups`]). Three is today's heaviest
/// epoch (three 2^27 polynomials, epochs 3–6 and 13 of block 25368371), so no
/// group asks the card for more than an epoch does.
pub const BLOCK_GROUP_POLYS: usize = 3;

/// The most KECCAK_RND tables a block statement may declare: a bound on what
/// the verifier builds before anything is checked, far above any block.
pub const BLOCK_MAX_KECCAK_RND: usize = 1 << 12;

/// The most COPY tables a block statement may declare: a bound on what the
/// verifier builds before anything is checked, far above any block (a p90
/// mainnet block makes 17 at 2^20 rows).
pub const BLOCK_MAX_COPY: usize = 1 << 12;

/// The most ECREC tables a block statement may declare: one a range, so a
/// run cut into ranges ([`crate::lfm::cluster_levels::MAX_CLUSTER_LEAVES`]
/// at most) states the one table each range that holds a call builds. ECREC
/// is not cut by rows: a range builds one table of its calls or none. Its
/// constraints read one row and every lookup it makes is weighted by a bit
/// column, zero on padding rows, so several tables prove what their rows in
/// one table would; the cap bounds what the verifier builds before anything
/// is checked.
pub const BLOCK_MAX_ECREC: usize = crate::lfm::cluster_levels::MAX_CLUSTER_LEAVES;

/// The rows each COPY table holds at most — a prover's choice, under the
/// format's cap [`BLOCK_COPY_MAX_VARS`]. COPY is one row per eight bytes a
/// copy, memset or `write` moves (a row per byte for the last seven), so a
/// median mainnet block makes millions, which one table would pad to the next
/// power of two. A call's rows may straddle two tables: they chain only
/// through the CopyNext bus, keyed by the call's timestamp and its running
/// `(src, dst, count)`. At 2^20 rows a table is 41 columns of 2^20.
pub const BLOCK_COPY_ROWS_LOG2: usize = 20;

/// The rows each KECCAK_RND table holds at most — a prover's choice, under
/// the format's cap [`BLOCK_KECCAK_RND_MAX_VARS`]: 2^16 is today's tallest, so
/// its argument's tree (the largest a block has) is today's.
pub const BLOCK_KECCAK_RND_ROWS_LOG2: usize = 16;

/// The most ECDAS tables a block statement may declare: a bound on what the
/// verifier builds before anything is checked, far above any block (a p99
/// mainnet block makes ≈ 15 at 2^17 rows).
pub const BLOCK_MAX_ECDAS: usize = 1 << 12;

/// The rows each ECDAS table holds at most — a prover's choice, under the
/// format's cap [`BLOCK_ECDAS_MAX_VARS`]. ECDAS is one row per double/add step
/// (≈ 382 per ECSM call), so a median mainnet block makes ≈ 420 k rows: one
/// table of 2^19 would argue on a 12 GiB tree and a p90 block's 2^20 would
/// stack into five polynomials. A call's steps may straddle two tables: they
/// chain only through the Ecdas bus, keyed by the call's timestamp and the
/// step's `(round, op)`.
pub const BLOCK_ECDAS_ROWS_LOG2: usize = 17;

/// The most KECCAK tables a block statement may declare: a bound on what the
/// verifier builds before anything is checked, far above any block (a
/// keccak-heavy block at the gas limit makes ≈ 16 at 2^17 rows).
pub const BLOCK_MAX_KECCAK: usize = 1 << 12;

/// The rows each KECCAK table holds at most — a prover's choice, under the
/// format's cap [`BLOCK_KECCAK_MAX_VARS`]. KECCAK is one row per permutation,
/// so a cut falls between permutations; the rows of one Keccak-256 call may
/// straddle two tables, chained only through the KeccakSponge bus keyed by the
/// call's timestamp and the block index. A keccak-heavy block at the gas limit
/// makes ≈ 2^21 permutations, whose one table would stack into many
/// polynomials of a 2^27 stack; at 2^17 rows its 907 columns fit one.
pub const BLOCK_KECCAK_ROWS_LOG2: usize = 17;

/// The most ECSM tables a block statement may declare: a bound on what the
/// verifier builds before anything is checked, far above any block.
pub const BLOCK_MAX_ECSM: usize = 1 << 12;

/// The rows each ECSM table holds at most — a prover's choice, under the
/// format's cap [`BLOCK_ECSM_MAX_VARS`]. ECSM is one row per scalar
/// multiplication, so a cut falls between calls (a call's double/add steps are
/// ECDAS rows, reached through the Ecdas bus keyed by the call's timestamp). At
/// 2^17 rows its 667 columns fit one polynomial of a 2^27 stack.
pub const BLOCK_ECSM_ROWS_LOG2: usize = 17;

/// The tallest KECCAK_RND table a block statement may state, in variables: a
/// verifier constant ([`check_chunked_heights`]), so no statement makes the
/// argument's tree taller than a 2^16-row table's.
pub const BLOCK_KECCAK_RND_MAX_VARS: usize = 16;

/// The tallest ECDAS table a block statement may state, in variables: a
/// verifier constant ([`check_chunked_heights`]). At 2^17 rows ECDAS's argument
/// tree is ≈ 3 GiB and its columns fit one polynomial of a 2^27 stack.
pub const BLOCK_ECDAS_MAX_VARS: usize = 17;

/// The tallest KECCAK table a block statement may state, in variables: a
/// verifier constant ([`check_chunked_heights`]), so no statement makes one
/// KECCAK table stack into more than one polynomial of a 2^27 stack.
pub const BLOCK_KECCAK_MAX_VARS: usize = 17;

/// The tallest ECSM table a block statement may state, in variables: a
/// verifier constant ([`check_chunked_heights`]), so no statement makes one
/// ECSM table stack into more than one polynomial of a 2^27 stack.
pub const BLOCK_ECSM_MAX_VARS: usize = 17;

/// The tallest COPY table a block statement may state, in variables: a
/// verifier constant ([`check_chunked_heights`]), the block's chunk height
/// (`BlockOptions::production`'s 2^21).
pub const BLOCK_COPY_MAX_VARS: usize = 21;

/// The tallest CPU table a block statement may state, in variables: a
/// verifier constant ([`block_cpu_heights`]), the block's chunk height
/// (`BlockOptions::production`'s 2^21). The CPU tables' total stays under the
/// clock's bound (`tables::cpu::validate_heights`).
pub const BLOCK_CPU_MAX_VARS: usize = 21;

/// The tallest table a block statement may state, in variables: a verifier
/// constant ([`check_table_heights`]). A group stacks at `want.min(cap).max(tallest)`
/// variables, so one taller table would make its chain taller than the 2^27
/// stack and take its fold phase below the chains' conjectured (Johnson)
/// 130.393 bits — 128.393 under [`GroupFold::Indexed`] — (127.39 at a 2^30
/// table). Honest tables are at most 2^21 rows.
pub const BLOCK_MAX_TABLE_VARS: usize = 27;

const _: () = assert!(BLOCK_KECCAK_RND_ROWS_LOG2 <= BLOCK_KECCAK_RND_MAX_VARS);
const _: () = assert!(BLOCK_ECDAS_ROWS_LOG2 <= BLOCK_ECDAS_MAX_VARS);
const _: () = assert!(BLOCK_KECCAK_ROWS_LOG2 <= BLOCK_KECCAK_MAX_VARS);
// The KECCAK rows a block statement may declare stay under the sponge mode's
// counting bound (`tables::keccak::SPONGE_MAX_ROWS`): raising either cap past it
// fails to compile instead of weakening the argument.
const _: () = assert!(
    (BLOCK_MAX_KECCAK as u128) << BLOCK_KECCAK_MAX_VARS <= crate::tables::keccak::SPONGE_MAX_ROWS
);
const _: () = assert!(BLOCK_ECSM_ROWS_LOG2 <= BLOCK_ECSM_MAX_VARS);
const _: () = assert!(BLOCK_COPY_ROWS_LOG2 <= BLOCK_COPY_MAX_VARS);

/// Tree levels a group keeps OFF the host between its commit and its opening,
/// for a codeword on the host: a query re-hashes `2^4` of its codeword's cosets
/// there to rebuild them. A prover's choice; the proof does not depend on it.
pub const BLOCK_TREE_DROP_LEVELS: usize = 4;

/// The same for a codeword the card holds, whose queried blocks are re-hashed
/// on the card (`DeviceCodeword::block_subtrees`): `2^8` cosets a query, which
/// costs the card ≈ 1 ms a round and takes the kept tops to 1/16 of
/// [`BLOCK_TREE_DROP_LEVELS`]'s — 0.0059 GiB a group, 1.1 GiB at p90 (I-WFULL
/// §5). Should the card's re-hash fail, the host re-hashes them instead, ≈ 16×
/// its cost at 4, and the block reports it as a WARN line.
pub const BLOCK_TREE_DROP_LEVELS_DEVICE: usize = 8;

/// `LAMBDA_VM_BLOCK_TREE_DROP_LEVELS`: `<device>` or `<device>,<host>`, the
/// levels a retired tree drops ([`multilinear::whir_commit::TreeDrop`]);
/// unset or empty, [`BLOCK_TREE_DROP_LEVELS_DEVICE`] and
/// [`BLOCK_TREE_DROP_LEVELS`]. A knob a RAM-adaptive policy can set; the proof
/// does not depend on it. A value it cannot read is the default here and
/// refuses the prove ([`tree_drop_refusal`]), so a mistyped value never runs
/// as the default unnoticed.
pub fn tree_drop_from_env() -> multilinear::whir_commit::TreeDrop {
    let value = std::env::var("LAMBDA_VM_BLOCK_TREE_DROP_LEVELS").ok();
    match value.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
        None => tree_drop_for(ZfFormat::global()),
        Some(v) => parse_tree_drop(Some(v)).unwrap_or(TREE_DROP_DEFAULT),
    }
}

/// Levels below a round-0 coset that the card's coset openings fold from a
/// group's stacks at most (`math_cuda::whir_coset::CosetPlan`: a 256-value
/// tile, then one warp's lanes, 8 + 5). A coset spans `2^(k0 + dropped)`
/// values, so a `2^n` stack needs `k0 + dropped ≥ n − 13`; past that the plan
/// declines and the opening re-encodes every codeword of the run on the card.
pub const CARD_COSET_FOLD_LEVELS: usize = 13;

/// The levels a retired tree drops under `zf` when the knob is unset: the
/// card drops [`BLOCK_TREE_DROP_LEVELS_DEVICE`], or more where the format's
/// first fold is under 6 — enough that a `2^whir_stack` stack's round-0
/// cosets stay within [`CARD_COSET_FOLD_LEVELS`] (first fold 4 at a `2^27`
/// stack: 10). The host drops [`BLOCK_TREE_DROP_LEVELS`]. A prover's choice:
/// the proof does not depend on it, and at the default format (first fold 6)
/// it is today's.
pub fn tree_drop_for(zf: &ZfFormat) -> multilinear::whir_commit::TreeDrop {
    let first_fold = match zf.whir_folds {
        multilinear::whir_chain::WhirFolds::Uniform => {
            crate::zf_format::PRODUCTION_WHIR_LOG_FOLDING
        }
        multilinear::whir_chain::WhirFolds::First(k0) => k0.get(),
    };
    tree_drop_at(zf.whir_stack.get(), first_fold)
}

/// [`tree_drop_for`]'s rule at a `2^stack` stack cap and a first fold of
/// `first_fold`.
fn tree_drop_at(stack: usize, first_fold: usize) -> multilinear::whir_commit::TreeDrop {
    let needed = stack.saturating_sub(CARD_COSET_FOLD_LEVELS + first_fold);
    multilinear::whir_commit::TreeDrop {
        device: BLOCK_TREE_DROP_LEVELS_DEVICE.max(needed),
        host: BLOCK_TREE_DROP_LEVELS,
    }
}

/// The levels a retired tree drops for a chain under `config` (a W-LFM
/// level's own, whose first fold may not be the process format's): the
/// knob's value when set ([`tree_drop_from_env`]), else [`tree_drop_for`]'s
/// rule at the config's own stack cap and first fold. A prover's choice: the
/// proof does not depend on it.
pub fn tree_drop_for_chain(config: &ChainConfig) -> multilinear::whir_commit::TreeDrop {
    let value = std::env::var("LAMBDA_VM_BLOCK_TREE_DROP_LEVELS").ok();
    match value.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
        None => {
            let first_fold = match config.format.folds {
                multilinear::whir_chain::WhirFolds::Uniform => config.log_folding,
                multilinear::whir_chain::WhirFolds::First(k0) => k0.get(),
            };
            tree_drop_at(config.format.stack.get(), first_fold)
        }
        Some(v) => parse_tree_drop(Some(v)).unwrap_or(TREE_DROP_DEFAULT),
    }
}

/// The prove's refusal of a `LAMBDA_VM_BLOCK_TREE_DROP_LEVELS` value
/// [`tree_drop_from_env`] cannot read.
pub(super) fn tree_drop_refusal() -> Result<(), Error> {
    parse_tree_drop(
        std::env::var("LAMBDA_VM_BLOCK_TREE_DROP_LEVELS")
            .ok()
            .as_deref(),
    )
    .map(|_| ())
    .map_err(Error::Prover)
}

/// [`tree_drop_from_env`] unset.
const TREE_DROP_DEFAULT: multilinear::whir_commit::TreeDrop = multilinear::whir_commit::TreeDrop {
    device: BLOCK_TREE_DROP_LEVELS_DEVICE,
    host: BLOCK_TREE_DROP_LEVELS,
};

pub(super) fn parse_tree_drop(
    value: Option<&str>,
) -> Result<multilinear::whir_commit::TreeDrop, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(TREE_DROP_DEFAULT);
    };
    let mut parts = value.split(',').map(|p| p.trim().parse::<usize>().ok());
    match (parts.next().flatten(), parts.next(), parts.next()) {
        (Some(device), None, None) => Ok(multilinear::whir_commit::TreeDrop {
            device,
            host: TREE_DROP_DEFAULT.host,
        }),
        (Some(device), Some(Some(host)), None) => {
            Ok(multilinear::whir_commit::TreeDrop { device, host })
        }
        _ => Err(format!(
            "LAMBDA_VM_BLOCK_TREE_DROP_LEVELS={value}: <card levels> or <card levels>,<host levels>"
        )),
    }
}

/// The verifier-side constants of a block proof. [`BlockFormat::production`]
/// is what the block runs at; the tests shrink the stack so a small program
/// spans several groups.
#[derive(Clone, Copy, Debug)]
pub struct BlockFormat {
    pub zf: ZfFormat,
    /// The most stacked polynomials a group may take: the prover packs to it,
    /// and the verifier refuses a group whose stack needs more.
    pub group_polys: usize,
    /// How the BLAKE3 base's chains check their successors ([`B3Rounds`]):
    /// read by [`Self::chain_config`] and [`block_format_tag`] under the
    /// BLAKE3 base alone. `Fri` in every other format.
    pub b3_rounds: B3Rounds,
    /// The most groups a block statement may declare (the verifier refuses
    /// more, and the prover refuses as its groups close). The proven bits are
    /// quoted at this count (I-NOEPOCH-W.md §8).
    pub max_groups: usize,
    /// Whether DECODE's and the dense genesis pages' columns are settled by
    /// prepared openings ([`prepared_tables`]) — the production format, which
    /// the recursion needs — or evaluated by the host verifier. Off exists to
    /// measure what the openings cost the base.
    pub prepared: bool,
    /// How the recursion's leaf checks each chain's queries.
    pub leaf_query: crate::lfm::whir_chain::LeafQuery,
    /// How each group's tables argue: one per group — a lockstep GKR per bin
    /// of its trees and one constraint sumcheck over its tables
    /// ([`ArgueFormat::Batched`], production: [`ArgueFormat::BATCHED`]) — or
    /// one argument per table ([`ArgueFormat::PerTable`], a format to measure
    /// against). Under the batched format the proof carries each group's argue
    /// in [`BlockWhirProof::argues`].
    pub argue: ArgueFormat,
    /// How each group's stacked polynomials are opened: one chain per run of
    /// at most four ([`GroupFold::Indexed`], production), or
    /// one chain each ([`GroupFold::PerPoly`]). A caller constant like the rest
    /// of the format, bound into the statement through the fold word.
    pub group: GroupFold,
    /// Which byte checks KECCAK_RND sends
    /// ([`KeccakRndForm`](crate::tables::keccak_rnd::KeccakRndForm)): without
    /// the 20 checks its D lookups imply in every preset
    /// ([`Lean`](crate::tables::keccak_rnd::KeccakRndForm::Lean)), or every
    /// check ([`Full`](crate::tables::keccak_rnd::KeccakRndForm::Full), the
    /// variant a caller names). Its interactions, so its bus and its GKR trees,
    /// follow it.
    pub keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm,
    /// How MEMW_A proves each access's old timestamp below its timestamp
    /// ([`MemwAlignedOrder`](crate::tables::memw_aligned::MemwAlignedOrder)):
    /// the step's two 16-bit limbs in the row
    /// ([`Limbs`](crate::tables::memw_aligned::MemwAlignedOrder::Limbs), the
    /// production constant), or one LT lookup a row
    /// ([`Lt`](crate::tables::memw_aligned::MemwAlignedOrder::Lt), the format
    /// before it, a variant a caller names). Its interactions, so its bus, the
    /// LT tables the block holds and the recursion's programs, follow it.
    pub memw_aligned: crate::tables::memw_aligned::MemwAlignedOrder,
    /// How register accesses are checked
    /// ([`RegisterFormat`](crate::tables::register::RegisterFormat)): in the
    /// CPU row on one 64-bit token an access, the residual register table
    /// taking the rest
    /// ([`InRow`](crate::tables::register::RegisterFormat::InRow), the
    /// production constant), or as 32-bit word tokens through MEMW_R
    /// ([`Tokens32`](crate::tables::register::RegisterFormat::Tokens32), the
    /// format before it, a variant a caller names). The CPU, MEMW_R's slot,
    /// REGISTER and HALT, so their buses, the block's tables and the
    /// recursion's programs, follow it.
    pub registers: crate::tables::register::RegisterFormat,
    /// How the CPU's loads and stores are checked
    /// ([`MemoryFormat`](crate::tables::fused_memory::MemoryFormat)): an
    /// access MEMW_A would take as one MEM_LOAD or MEM_STORE row holding its
    /// own memory tokens
    /// ([`Fused`](crate::tables::fused_memory::MemoryFormat::Fused), the
    /// production format's, which the base proves), or each a LOAD or STORE
    /// row and a MEMW message to MEMW_A or MEMW
    /// ([`Split`](crate::tables::fused_memory::MemoryFormat::Split), the
    /// pinned preset's, the recursion's tree's default, and the base's
    /// rollback; the tree also takes the other two, each named to its
    /// verifier). The block's tables, so its buses and the recursion's
    /// programs, follow it.
    pub memory: crate::tables::fused_memory::MemoryFormat,
    /// Which relations ECDAS proves its steps with
    /// ([`EcdasForm`](crate::tables::ecdas::EcdasForm)): at 16-bit limb
    /// positions ([`Halves`](crate::tables::ecdas::EcdasForm::Halves), the
    /// production and pinned constant), or at byte positions
    /// ([`Bytes`](crate::tables::ecdas::EcdasForm::Bytes), the form before
    /// it, a variant a caller names). Its columns, constraints and interactions, so its GKR
    /// trees and the recursion's programs, follow it.
    pub ecdas: crate::tables::ecdas::EcdasForm,
    /// How many pages a page table holds under the word memory format
    /// ([`page_tables`](crate::tables::page_w::page_tables)): `k` in
    /// `1..=`[`MAX_PAGE_RUN_LOG2`](crate::tables::page_w::MAX_PAGE_RUN_LOG2),
    /// each run of contiguous zero pages, or of private-input pages, cut into
    /// blocks of up to `2^k` pages aligned to their span, a table each, a page
    /// of program data still a table of its own ([`BLOCK_PAGE_RUN_LOG2`], runs
    /// of 16 pages, every preset's); `0`, one PAGE_W table a page (the format
    /// before it, a variant a caller names). A constant the prover and the
    /// verifier of one block both take, never read from a proof: the page
    /// tables, so the table count, their heights and the recursion's
    /// programs, follow it. It cuts the word memory format's pages alone: under
    /// the split and the fused formats every page is a PAGE table of its own
    /// whatever it says ([`Self::page_runs`]).
    pub page_run_log2: u8,
}

/// The page runs of every block preset ([`BlockFormat::page_run_log2`]): runs
/// of zero and private-input pages cut into blocks of up to `2^4 = 16` pages
/// under the word memory format.
pub const BLOCK_PAGE_RUN_LOG2: u8 = 4;

/// The most groups a block statement may declare: a verifier constant, never in
/// the transcript. The 1× block has 9 and the median under 100; a 200 Mgas
/// block makes some 600 to 925. The bound caps what a statement can make the
/// verifier build, and the block-wide LogUp support: its worst case at 1024
/// groups is pinned by `block_wide_logup_at_the_group_maximum_is_pinned`.
pub const BLOCK_MAX_GROUPS: usize = 1024;

/// The most tables a block statement may state: a verifier constant, never in
/// the transcript. The large block states under 700 tables at runs off, and a
/// 200 Mgas block, by the estimate behind [`BLOCK_MAX_GROUPS`], some 13
/// thousand. The frame
/// builds an AIR for every stated table before any root is read, so the bound
/// caps what a statement can make the verifier build: [`block_frame`] refuses
/// a statement with more before it loads the program, and the prover refuses
/// an AIR set with more, so a block the verifier would refuse is not proved.
pub const BLOCK_MAX_TABLES: usize = 1 << 16;

/// Refuses `tables` over [`BLOCK_MAX_TABLES`].
pub(crate) fn check_table_count(tables: usize) -> Result<(), Error> {
    if tables > BLOCK_MAX_TABLES {
        return Err(Error::InvalidTableCounts(format!(
            "{tables} tables — a block states at most {BLOCK_MAX_TABLES}"
        )));
    }
    Ok(())
}

/// Refuses `groups` over `max_groups` ([`BlockFormat::max_groups`]). The
/// verifier refuses a statement with more ([`block_frame`]), and the prover
/// refuses as its groups close, so a block the verifier would refuse is not
/// proved.
pub(crate) fn check_group_count(groups: usize, max_groups: usize) -> Result<(), Error> {
    if groups > max_groups {
        return Err(Error::InvalidTableCounts(format!(
            "{groups} groups — a block takes at most {max_groups}"
        )));
    }
    Ok(())
}

/// Refuse a base other than the BLAKE3 block format.
pub fn checked_base(base: &BaseFormat) -> Result<(), Error> {
    if *base != BaseFormat::B3_WHIR {
        return Err(Error::Prover(if base.hash == CommitmentHash::Poseidon1 {
            "the Poseidon1 block base was removed".into()
        } else {
            format!("the block base must use BLAKE3, got {:?}", base.hash)
        }));
    }
    Ok(())
}

pub fn checked_base_only(base: &BaseFormat) -> Result<(), Error> {
    checked_base(base)
}

/// Bind the BLAKE3 base's commitment cap and final polynomial width.
pub fn block_statement_tag(_: &BaseFormat) -> Vec<u8> {
    let mut tag = block_tag_prefix().to_vec();
    tag.extend_from_slice(B3_BASE_TAG_SUFFIX);
    tag.extend_from_slice(format!("/C{}", b3_base_cap()).as_bytes());
    let final_vars = match b3_base_final() {
        FinalPoly::Off => 0,
        FinalPoly::Vars(v) => v,
    };
    tag.extend_from_slice(format!("/F{final_vars}").as_bytes());
    tag
}

/// The block statement tag's leading part: [`MULTILINEAR_BLOCK_TAG`], or the
/// tag before the call tables under the test-only
/// [`STATEMENT_BEFORE_CALL_TABLES`].
fn block_tag_prefix() -> &'static [u8] {
    #[cfg(test)]
    if STATEMENT_BEFORE_CALL_TABLES.with(std::cell::Cell::get) {
        return b"LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V2";
    }
    MULTILINEAR_BLOCK_TAG
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, a block statement is the one before the call
    /// tables: the tag `LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V2` and, under the
    /// word memory format, no call-table words after the word counts. A block
    /// that states no call table then absorbs what a build before them
    /// absorbs, so it proves that build's bytes (the check across builds that
    /// the call tables changed nothing else).
    pub(crate) static STATEMENT_BEFORE_CALL_TABLES: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// The 7-round BLAKE3 base's statement tag after
/// `LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V3` (see [`block_statement_tag`]),
/// before its cap height.
pub const B3_BASE_TAG_SUFFIX: &[u8] = b"/B3R7";

/// The 7-round BLAKE3 base's binary cap height: every tree of its chains is
/// cut to a cap of `2^8` nodes (or to the tree itself, when it is shallower),
/// whatever the process's binary cap knob says. A verifier-side constant,
/// named in the statement tag ([`block_statement_tag`]).
///
/// ★ Why 8 and not the binary default's height (3 at production): a tree a
/// query phase opens `Q = 229` times (round 0) or `2Q` (a successor) pays one
/// parent a walked level an opening, against `2^c − 1` parents for its cap
/// once; past about 8 the cap costs more than the levels it saves. The base's
/// proof carries the cap's nodes (≈ 8 KB a tree).
pub const B3_BASE_CAP: u8 = 8;

/// The knob that proves and verifies the BLAKE3 base at another binary cap
/// height than [`B3_BASE_CAP`] (a measurement: the cap's in-guest mux is
/// `2^c − 1` `Select` rows a digest word an opening, so the recursion's cells
/// and its compressions move in opposite directions with `c`). Both sides of
/// one process read it, and the tag names it: see [`b3_base_cap_setting`].
pub const B3_BASE_CAP_ENV: &str = "LAMBDA_VM_B3_BASE_CAP";

/// [`B3_BASE_CAP_ENV`]'s value: unset is [`B3_BASE_CAP`] (the base's format);
/// a height `3` to `8` is that height. Anything else is refused.
pub fn b3_base_cap_setting(value: Option<&str>) -> Result<u8, String> {
    match value.map(str::trim) {
        None => Ok(B3_BASE_CAP),
        Some(v) => match v.parse::<u8>() {
            Ok(c @ 3..=8) => Ok(c),
            _ => Err(format!(
                "{B3_BASE_CAP_ENV}={v:?}: expected a height from 3 to 8"
            )),
        },
    }
}

/// The BLAKE3 base's binary cap height in this process
/// ([`b3_base_cap_setting`] of [`B3_BASE_CAP_ENV`]), read once; a refused
/// value aborts the process at its first read, as [`b3_base_final`] does.
pub fn b3_base_cap() -> u8 {
    static CAP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let value = match std::env::var(B3_BASE_CAP_ENV) {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(v)) => {
                eprintln!("{B3_BASE_CAP_ENV}={v:?}: expected a height from 3 to 8");
                std::process::abort()
            }
        };
        b3_base_cap_setting(value.as_deref()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::abort()
        })
    })
}

/// The 7-round BLAKE3 base's final polynomial: each chain stops committing at
/// the first round past round 0, short of the last, after which at most `9`
/// variables remain (`ChainConfig::final_round`; round 3 of a `2^27` stack's
/// `[6, 4, 4, 4, 4, 4, 1]`). That round sends the folded polynomial's `2^9`
/// values, checks its queries against their encoding, and the rounds after it
/// are sumchecks alone. A verifier-side constant (the base's
/// [`b3_base_final`] unless [`B3_BASE_FINAL_ENV`] says otherwise), named in the
/// statement tag ([`block_statement_tag`]).
///
/// ★ Why: the recursion's leaf opens no successor at the final round and no
/// tree after it, for `2^9` values absorbed once and their encoding a query
/// (`lfm::whir_chain::emit_final_poly_phase`).
pub const B3_BASE_FINAL_VARS: u8 = 9;

/// The knob that proves and verifies the BLAKE3 base's chains with or without
/// their final polynomial (a measurement of what it costs the base; both sides
/// of one process read it, and the tag names it): see [`b3_base_final_setting`].
pub const B3_BASE_FINAL_ENV: &str = "LAMBDA_VM_B3_BASE_FINAL";

/// [`B3_BASE_FINAL_ENV`]'s value: unset, `on` or `9` is [`FinalPoly::Vars`] at
/// [`B3_BASE_FINAL_VARS`] (the base's format); `0` or `off` is
/// [`FinalPoly::Off`], every round committed. Anything else is refused.
pub fn b3_base_final_setting(value: Option<&str>) -> Result<FinalPoly, String> {
    let on = FinalPoly::Vars(B3_BASE_FINAL_VARS);
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => Ok(on),
        Some(v) => match v.as_str() {
            "on" | "9" => Ok(on),
            "0" | "off" => Ok(FinalPoly::Off),
            other => Err(format!(
                "{B3_BASE_FINAL_ENV}={other:?}: expected on, 9, off or 0"
            )),
        },
    }
}

/// The BLAKE3 base's final polynomial in this process ([`b3_base_final_setting`]
/// of [`B3_BASE_FINAL_ENV`]), read once. A value it refuses aborts the process
/// at its first read, as the process format does (`ZfFormat::global`): a
/// configuration error, before anything is proved or verified.
pub fn b3_base_final() -> FinalPoly {
    static FINAL: std::sync::OnceLock<FinalPoly> = std::sync::OnceLock::new();
    *FINAL.get_or_init(|| {
        let value = match std::env::var(B3_BASE_FINAL_ENV) {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(v)) => {
                eprintln!("{B3_BASE_FINAL_ENV}={v:?}: expected on, 9, off or 0");
                std::process::abort()
            }
        };
        b3_base_final_setting(value.as_deref()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::abort()
        })
    })
}

/// How this process's WHIR final rounds read their message so far,
/// `(host, one copy off a card, per point)`
/// (`multilinear::whir_chain::final_message_reads`): what a base-only run
/// prints, so a final polynomial's arm shows the path its reads took.
pub fn final_message_reads() -> (usize, usize, usize) {
    multilinear::whir_chain::final_message_reads()
}

/// The 7-round BLAKE3 base's group size: at most `4` stacked polynomials a
/// group (Poseidon1's is [`BLOCK_GROUP_POLYS`], three). A quarter fewer
/// groups for the recursion to verify, each a run of four polynomials in one
/// chain: about 10.7 k compressions a polynomial against 13.7 k in a run of
/// three at the binary default cap (by closed form). The production format's
/// ([`BlockFormat::production`] under the BLAKE3 base, the base's
/// [`b3_base_group_polys`] unless [`B3_BASE_GROUP_ENV`] says otherwise); the
/// statement tag names a BLAKE3 format's group size ([`block_format_tag`]).
pub const B3_BASE_GROUP_POLYS: usize = 4;

/// The knob that proves and verifies the BLAKE3 base at three polynomials a
/// group instead of [`B3_BASE_GROUP_POLYS`] (a measurement of what four cost
/// the base; both sides of one process read it, and the tag names it): see
/// [`b3_base_group_setting`].
pub const B3_BASE_GROUP_ENV: &str = "LAMBDA_VM_B3_BASE_GROUP";

/// [`B3_BASE_GROUP_ENV`]'s value: unset or `4` is [`B3_BASE_GROUP_POLYS`]
/// (the base's format); `3` is Poseidon1's group size. Anything else is
/// refused.
pub fn b3_base_group_setting(value: Option<&str>) -> Result<usize, String> {
    match value.map(str::trim) {
        None | Some("4") => Ok(B3_BASE_GROUP_POLYS),
        Some("3") => Ok(3),
        Some(other) => Err(format!("{B3_BASE_GROUP_ENV}={other:?}: expected 4 or 3")),
    }
}

/// The BLAKE3 base's group size in this process ([`b3_base_group_setting`]
/// of [`B3_BASE_GROUP_ENV`]), read once; a refused value aborts the process
/// at its first read, as [`b3_base_final`] does.
pub fn b3_base_group_polys() -> usize {
    static GROUP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GROUP.get_or_init(|| {
        let value = match std::env::var(B3_BASE_GROUP_ENV) {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(v)) => {
                eprintln!("{B3_BASE_GROUP_ENV}={v:?}: expected 4 or 3");
                std::process::abort()
            }
        };
        b3_base_group_setting(value.as_deref()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::abort()
        })
    })
}

/// How the 7-round BLAKE3 base's chains check the successors they commit
/// ([`BlockFormat::b3_rounds`]).
///
/// [`Fri`](Self::Fri) is today's: every query opens the successor too
/// (`multilinear::whir_chain::RoundForm::Fri`). [`Whir`](Self::Whir) is the
/// WHIR paper's round (`RoundForm::Whir`): the successor is the bound message
/// encoded on a domain that shrinks by `shrink` bits a round (the rate rises
/// by `k − shrink` bits a round), it is never opened, and each query's fold
/// value is a claim on it at the folded domain's point; each round queries the
/// count for its own rate under the base's target. Its trees' cap rule is part
/// of it: caps by Q (each tree's cap held to what its own openings pay for,
/// under the base's cap as the ceiling — production) or the base's cap at
/// every tree.
///
/// ★ A FORMAT VALUE. The prover and the verifier of one block take it from
/// their [`BlockFormat`] (production: [`b3_base_rounds`], the base's knob,
/// unset the round form [`B3Rounds::WHIR3`]; the CLI's default block:
/// [`B3Rounds::WHIR3`], a constant; the earlier pinned levels verifier,
/// `verify_block_levels`: `Fri`); it reaches the proof through the chains'
/// config ([`BlockFormat::chain_config`], bound by the fold word) and the
/// statement tag (`/W<shrink>` and the cap rule, `/Cq` for caps by Q, both
/// from [`B3Rounds::tag_word`], [`block_format_tag`]). Never read from a
/// proof. The BLAKE3 base's alone: a Poseidon1 format's chains are `Fri`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum B3Rounds {
    /// Every query opens the successor: the form before the round form, and
    /// its rollback (`LAMBDA_VM_B3_BASE_ROUNDS=fri`).
    #[default]
    Fri,
    /// The WHIR round form at this shrink (1 to 3); each tree's cap by its
    /// own query count when `caps_by_q`, else the base's cap at every tree.
    Whir { shrink: u8, caps_by_q: bool },
}

impl B3Rounds {
    /// The round form the design picked: shrink 3 under four variables a
    /// round, so the rate doubles every round after round 0.
    /// Its trees' caps by Q.
    pub const WHIR3: Self = Self::Whir {
        shrink: 3,
        caps_by_q: true,
    };

    /// The statement tag's word for it, the round form and its cap rule in one
    /// place: nothing for `Fri`; `/W<shrink>/Cq` for the round form with caps
    /// by Q, `/W<shrink>` with the base's cap at every tree (whose height the
    /// tag already names, `/C<h>`).
    pub fn tag_word(self) -> String {
        match self {
            Self::Fri => String::new(),
            Self::Whir {
                shrink,
                caps_by_q: true,
            } => format!("/W{shrink}/Cq"),
            Self::Whir {
                shrink,
                caps_by_q: false,
            } => format!("/W{shrink}"),
        }
    }
}

/// The stack height the BLAKE3 base's round form charges its union bound
/// for ([`BlockFormat::chain_config`]): no chain of a block is taller — a
/// group stacks at its cap ([`multilinear::whir_chain::StackVars::WIDEST`]
/// at most) or at its tallest table ([`BLOCK_MAX_TABLE_VARS`] at most, a
/// verifier constant), whichever is taller. The leaf checks the height too,
/// since a taller chain can have the same round count.
pub const B3_ROUND_FORM_STACK_BOUND: usize = 27;
const _: () = assert!(B3_ROUND_FORM_STACK_BOUND >= BLOCK_MAX_TABLE_VARS);
const _: () = assert!(B3_ROUND_FORM_STACK_BOUND >= multilinear::whir_chain::StackVars::WIDEST);

/// The knob that proves and verifies the BLAKE3 base under the WHIR round
/// form ([`B3Rounds`]); both sides of one process read it, and the tag names
/// it: see [`b3_base_rounds_setting`]. Read here, never by the format module
/// (`zf_format`), whose knobs a pinned verifier refuses.
pub const B3_BASE_ROUNDS_ENV: &str = "LAMBDA_VM_B3_BASE_ROUNDS";

/// [`B3_BASE_ROUNDS_ENV`]'s value: unset, `1` or `w3` is [`B3Rounds::WHIR3`]
/// (shrink 3, caps by Q); `0` or `fri` selects [`B3Rounds::Fri`].
pub fn b3_base_rounds_setting(value: Option<&str>) -> Result<B3Rounds, String> {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => Ok(B3Rounds::WHIR3),
        Some(v) => match v.as_str() {
            "0" | "fri" => Ok(B3Rounds::Fri),
            "1" | "w3" => Ok(B3Rounds::WHIR3),
            other => Err(format!(
                "{B3_BASE_ROUNDS_ENV}={other:?}: expected 0, fri, 1 or w3"
            )),
        },
    }
}

/// The BLAKE3 base's round form in this process ([`b3_base_rounds_setting`]
/// of [`B3_BASE_ROUNDS_ENV`]), read once; a refused value aborts the process
/// at its first read, as [`b3_base_final`] does.
pub fn b3_base_rounds() -> B3Rounds {
    b3_base_rounds_override().unwrap_or(B3Rounds::WHIR3)
}

fn b3_base_rounds_override() -> Option<B3Rounds> {
    static ROUNDS: std::sync::OnceLock<Option<B3Rounds>> = std::sync::OnceLock::new();
    *ROUNDS.get_or_init(|| {
        let value = match std::env::var(B3_BASE_ROUNDS_ENV) {
            Ok(v) => v,
            Err(std::env::VarError::NotPresent) => return None,
            Err(std::env::VarError::NotUnicode(v)) => {
                eprintln!("{B3_BASE_ROUNDS_ENV}={v:?}: expected 0, fri, 1 or w3");
                std::process::abort()
            }
        };
        Some(b3_base_rounds_setting(Some(&value)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::abort()
        }))
    })
}

/// The knob that chooses the GKR ladder of the BLAKE3 base's batched argues:
/// one tree layer a step ([`GkrLadder::Single`]) or two
/// ([`GkrLadder::Double`]: each step proves a tree layer against its
/// grandchildren). Both sides of one process read it, and the tag names a
/// two-layer ladder: see [`b3_base_gkr_setting`]. Read here, never by the
/// format module (`zf_format`), whose knobs a pinned verifier refuses.
pub const B3_BASE_GKR_ENV: &str = "LAMBDA_VM_B3_BASE_GKR";

/// The BLAKE3 base's GKR ladder when [`B3_BASE_GKR_ENV`] is unset: two tree
/// layers a step. Any other base argues one layer a step.
pub const B3_BASE_GKR_DEFAULT: GkrLadder = GkrLadder::Double;

/// [`B3_BASE_GKR_ENV`]'s value: unset is `None` (the base's default,
/// [`B3_BASE_GKR_DEFAULT`] under BLAKE3); `0` or `single` is
/// [`GkrLadder::Single`]; `1` or `double` is [`GkrLadder::Double`]. Only these
/// words are read: anything else is refused.
pub fn b3_base_gkr_setting(value: Option<&str>) -> Result<Option<GkrLadder>, String> {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => Ok(None),
        Some(v) => match v.as_str() {
            "0" | "single" => Ok(Some(GkrLadder::Single)),
            "1" | "double" => Ok(Some(GkrLadder::Double)),
            other => Err(format!(
                "{B3_BASE_GKR_ENV}={other:?}: expected 0, single, 1 or double"
            )),
        },
    }
}

/// The GKR ladder [`B3_BASE_GKR_ENV`] names in this process
/// ([`b3_base_gkr_setting`]), `None` when unset; read once; a refused value
/// aborts the process at its first read, as [`b3_base_rounds`] does.
pub fn b3_base_gkr() -> Option<GkrLadder> {
    static LADDER: std::sync::OnceLock<Option<GkrLadder>> = std::sync::OnceLock::new();
    *LADDER.get_or_init(|| {
        let value = match std::env::var(B3_BASE_GKR_ENV) {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(v)) => {
                eprintln!("{B3_BASE_GKR_ENV}={v:?}: expected 0, single, 1 or double");
                std::process::abort()
            }
        };
        b3_base_gkr_setting(value.as_deref()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::abort()
        })
    })
}

/// The statement tag's word for a batched argue's GKR ladder: nothing for
/// today's one-layer steps, `/L2` for two layers a step.
pub fn gkr_ladder_tag_word(ladder: GkrLadder) -> &'static str {
    match ladder {
        GkrLadder::Single => "",
        GkrLadder::Double => "/L2",
    }
}

/// The knob over the BLAKE3 base's KECCAK_RND byte lookups: argued per group
/// ([`KeccakRndForm::LeanLocal`], the default, [`B3_BASE_LOCAL_DEFAULT`]) or
/// in the global bus (`off`, [`KeccakRndForm::Lean`]); both sides of one
/// process read it, and the tag names local lookups (`/LL1`): see
/// [`b3_base_local_setting`]. The BLAKE3 base's alone: asking for local
/// lookups on another base is a configuration error.
///
/// [`KeccakRndForm::LeanLocal`]: crate::tables::keccak_rnd::KeccakRndForm::LeanLocal
/// [`KeccakRndForm::Lean`]: crate::tables::keccak_rnd::KeccakRndForm::Lean
pub const B3_BASE_LOCAL_ENV: &str = "LAMBDA_VM_B3_BASE_LOCAL";

/// Whether the BLAKE3 base argues KECCAK_RND's byte lookups per group when
/// [`B3_BASE_LOCAL_ENV`] is unset: yes. The levels verifier pins the same
/// value ([`B3_BASE_KECCAK_RND`]).
pub const B3_BASE_LOCAL_DEFAULT: bool = true;

/// KECCAK_RND's form on the BLAKE3 base at the default
/// ([`B3_BASE_LOCAL_DEFAULT`]): the form the levels verifier pins.
pub const B3_BASE_KECCAK_RND: crate::tables::keccak_rnd::KeccakRndForm = if B3_BASE_LOCAL_DEFAULT {
    crate::tables::keccak_rnd::KeccakRndForm::LeanLocal
} else {
    crate::tables::keccak_rnd::KeccakRndForm::Lean
};

/// The knob that, under local lookups ([`B3_BASE_LOCAL_ENV`]), lets phase
/// A's lane run each local group's local argue beside the commits, one bin
/// at a time, the bins left running at the group's turn in phase B
/// (`multilinear_block::LocalPhaseA::lane`). The proof is the same byte for
/// byte either way: see [`local_lane_setting`].
pub const LOCAL_LANE_ENV: &str = "LAMBDA_VM_LOCAL_LANE";

/// Lets a single commit lane retry local argues deferred for memory during
/// gaps between commits. On by default; set to `0` to give the deferred bins
/// to phase B. Inert when the local lane is off or there are two commit lanes.
pub const LOCAL_LANE_RETRY_ENV: &str = "LAMBDA_VM_LOCAL_LANE_RETRY";

/// [`LOCAL_LANE_RETRY_ENV`]'s value: on unless it is `0` after trimming.
pub(crate) fn local_lane_retry_setting(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// [`LOCAL_LANE_ENV`]'s value: unset, empty or `1` is on (the lane runs the
/// local argues); `0` is off (every local argue at its group's turn in phase
/// B). Anything else is refused.
pub fn local_lane_setting(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!(
            "{LOCAL_LANE_ENV}={other:?}: expected 1 (the lane runs the local argues, the \
             default) or 0 (phase B runs them)"
        )),
    }
}

/// [`B3_BASE_LOCAL_ENV`]'s value: unset is `None` (the base's default,
/// [`B3_BASE_LOCAL_DEFAULT`] on the BLAKE3 base, off on any other); `0` or
/// `off` is off (KECCAK_RND's byte lookups in the global bus); `keccak`
/// argues them per group. Anything else is refused.
pub fn b3_base_local_setting(value: Option<&str>) -> Result<Option<bool>, String> {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => Ok(None),
        Some(v) => match v.as_str() {
            "0" | "off" => Ok(Some(false)),
            "keccak" => Ok(Some(true)),
            other => Err(format!(
                "{B3_BASE_LOCAL_ENV}={other:?}: expected 0, off or keccak"
            )),
        },
    }
}

/// The BLAKE3 base's local lookups in this process ([`b3_base_local_setting`]
/// of [`B3_BASE_LOCAL_ENV`]; `None` unset), read once; a refused value aborts
/// the process at its first read, as [`b3_base_rounds`] does.
pub fn b3_base_local() -> Option<bool> {
    static LOCAL: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *LOCAL.get_or_init(|| {
        let value = match std::env::var(B3_BASE_LOCAL_ENV) {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(v)) => {
                eprintln!("{B3_BASE_LOCAL_ENV}={v:?}: expected 0, off or keccak");
                std::process::abort()
            }
        };
        b3_base_local_setting(value.as_deref()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::abort()
        })
    })
}

/// The statement tag's word for local lookups: `/LL1` when the format argues
/// KECCAK_RND's byte lookups per group, nothing otherwise. Domain separation
/// only: the format is each side's own.
pub const LOCAL_LOOKUPS_TAG: &[u8] = b"/LL1";

/// The statement tag of a block proved under `format`: [`block_statement_tag`]
/// of its base, and under the 7-round BLAKE3 base its group size too
/// (`/G<n>`, the format's [`BlockFormat::group_polys`]), so no two BLAKE3
/// group sizes share a tag, then its round form and cap rule (`/W<shrink>/Cq`
/// under the WHIR round form with caps by Q, nothing under today's:
/// [`B3Rounds::tag_word`]); then, under any base, its argue's GKR ladder
/// (`/L2` for two layers a step, nothing under today's:
/// [`gkr_ladder_tag_word`]). Every block statement's prover and verifier
/// (and the recursion's plan) take their tag here.
pub fn block_format_tag(format: &BlockFormat) -> Vec<u8> {
    let mut tag = block_statement_tag(&format.zf.base);
    tag.extend_from_slice(format!("/G{}", format.group_polys).as_bytes());
    tag.extend_from_slice(format.b3_rounds.tag_word().as_bytes());
    #[cfg(test)]
    if LADDER_TAG_OMITTED.with(std::cell::Cell::get) {
        return tag;
    }
    tag.extend_from_slice(gkr_ladder_tag_word(format.argue.ladder()).as_bytes());
    if format.local_lookups() {
        tag.extend_from_slice(LOCAL_LOOKUPS_TAG);
    }
    tag
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, a statement's tag leaves its GKR ladder's
    /// word out (the tag's mutation). Thread-local, so a test that sets it
    /// moves no other test's statement.
    pub(crate) static LADDER_TAG_OMITTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl BlockFormat {
    /// The process's WHIR format (as [`crate::multilinear_prove::chain_config`]
    /// reads it), [`BLOCK_GROUP_POLYS`], [`BLOCK_MAX_GROUPS`], each group's
    /// tables argued together ([`ArgueFormat::BATCHED`]; Mauro 10-02: "batch the
    /// constraints"), and one WHIR chain per run of a group's stacked
    /// polynomials ([`GroupFold::Indexed`]). `ArgueFormat::PerTable` and
    /// [`GroupFold::PerPoly`] stay formats to measure against. The leaves'
    /// query check is the environment's
    /// (`LAMBDA_VM_WHIR_LEAF_QUERY`; unset,
    /// [`LeafQuery::Lean`](crate::lfm::whir_chain::LeafQuery::Lean); `v1`, the
    /// check before it).
    pub fn production() -> Self {
        Self {
            zf: *ZfFormat::global(),
            leaf_query: crate::lfm::whir_block::process_leaf_query(),
            memory: crate::tables::fused_memory::MemoryFormat::Fused,
            ..Self::pinned()
        }
    }

    /// The tunable BLAKE3 format used by the base command and timing harnesses.
    pub(crate) fn base_production() -> Self {
        Self {
            group_polys: b3_base_group_polys(),
            b3_rounds: b3_base_rounds(),
            argue: ArgueFormat::BATCHED.with_ladder(b3_base_gkr().unwrap_or(B3_BASE_GKR_DEFAULT)),
            keccak_rnd: match b3_base_local() {
                None => B3_BASE_KECCAK_RND,
                Some(true) => crate::tables::keccak_rnd::KeccakRndForm::LeanLocal,
                Some(false) => crate::tables::keccak_rnd::KeccakRndForm::Lean,
            },
            ..Self::production()
        }
    }

    /// Whether this format argues local lookups per group: KECCAK_RND's byte
    /// lookups under [`KeccakRndForm::LeanLocal`], each group that holds a
    /// KECCAK_RND table ending with its LOCAL_BYTES table
    /// ([`crate::tables::local_bytes`]).
    ///
    /// [`KeccakRndForm::LeanLocal`]: crate::tables::keccak_rnd::KeccakRndForm::LeanLocal
    pub fn local_lookups(&self) -> bool {
        self.keccak_rnd.byte_lookups_local()
    }

    /// [`production`](Self::production) with each group's stacked polynomials
    /// opened per `group`: the caller's constant, which the prover and the
    /// verifier of one block must share (it is bound into the statement
    /// through the fold word, and never read from a proof).
    pub fn production_with(group: GroupFold) -> Self {
        Self {
            group,
            ..Self::production()
        }
    }

    /// ★ The block VERIFIER's production format, every field a constant:
    /// [`ZfFormat::DEFAULT`] (blowup, folds, stack, grind placement and bits,
    /// the caps, the round-0 leaf order),
    /// [`LeafQuery::Lean`](crate::lfm::whir_chain::LeafQuery::Lean), and
    /// [`production`](Self::production)'s group size, group cap, argue and
    /// group opening. Where [`production`](Self::production) is the process's
    /// format (its environment knobs, for the prover and its experiments),
    /// this reads nothing from the environment: a verifier's environment
    /// cannot choose the format, and with it the security, it checks a proof
    /// against. Its memory format is split.
    pub fn pinned() -> Self {
        Self {
            zf: ZfFormat::DEFAULT,
            group_polys: BLOCK_GROUP_POLYS,
            b3_rounds: B3Rounds::Fri,
            max_groups: BLOCK_MAX_GROUPS,
            prepared: true,

            leaf_query: crate::lfm::whir_chain::LeafQuery::Lean,
            argue: ArgueFormat::BATCHED,
            group: GroupFold::Indexed,
            keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Lean,
            memw_aligned: crate::tables::memw_aligned::MemwAlignedOrder::Limbs,
            registers: crate::tables::register::RegisterFormat::InRow,
            memory: crate::tables::fused_memory::MemoryFormat::Split,
            ecdas: crate::tables::ecdas::EcdasForm::Halves,
            page_run_log2: BLOCK_PAGE_RUN_LOG2,
        }
    }

    /// [`pinned`](Self::pinned) with each group's stacked polynomials opened
    /// per `group`, the verifier's named choice
    /// ([`production_with`](Self::production_with)).
    pub fn pinned_with(group: GroupFold) -> Self {
        Self {
            group,
            ..Self::pinned()
        }
    }

    /// This format with KECCAK_RND's byte checks as `keccak_rnd` sends them:
    /// a named constant the prover and
    /// the verifier of one block both take, never read from a proof.
    pub fn with_keccak_rnd(self, keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm) -> Self {
        Self { keccak_rnd, ..self }
    }

    /// This format with ECDAS's relations in `ecdas`' form: a named constant
    /// the prover and the verifier of one block both take, never read from a
    /// proof.
    pub fn with_ecdas(self, ecdas: crate::tables::ecdas::EcdasForm) -> Self {
        Self { ecdas, ..self }
    }

    /// This format with MEMW_A's timestamp order in `memw_aligned`'s form: a
    /// named constant the prover and the verifier of one block both take,
    /// never read from a proof.
    pub fn with_memw_aligned(
        self,
        memw_aligned: crate::tables::memw_aligned::MemwAlignedOrder,
    ) -> Self {
        Self {
            memw_aligned,
            ..self
        }
    }

    /// This format with the CPU's loads and stores checked as `memory` says: a
    /// named constant the prover and the verifier of one block both take,
    /// never read from a proof.
    pub fn with_memory(self, memory: crate::tables::fused_memory::MemoryFormat) -> Self {
        Self { memory, ..self }
    }

    /// This format with its page tables at runs of up to `2^page_run_log2`
    /// pages ([`Self::page_run_log2`]): a named constant the prover and the
    /// verifier of one block both take, never read from a proof.
    pub fn with_page_run(self, page_run_log2: u8) -> Self {
        Self {
            page_run_log2,
            ..self
        }
    }

    /// The page runs this format cuts its pages at: [`Self::page_run_log2`]
    /// under the word memory format, 0 (one table a page) under any other,
    /// whose pages are PAGE's.
    pub fn page_runs(&self) -> u8 {
        if self.memory == crate::tables::fused_memory::MemoryFormat::Words {
            self.page_run_log2
        } else {
            0
        }
    }

    /// This format with its batched argue's GKR trees laid out per `pack`:
    /// a named constant the prover and the
    /// verifier of one block both take, never read from a proof. Production
    /// is [`GkrPack::PRODUCTION`](multilinear::whir_chain::GkrPack::PRODUCTION);
    /// [`GkrPack::Off`](multilinear::whir_chain::GkrPack::Off) is one tree a
    /// table. A per-table argue has no trees to pack and is returned as it is.
    pub fn with_pack(self, pack: multilinear::whir_chain::GkrPack) -> Self {
        let argue = match self.argue {
            ArgueFormat::Batched {
                bin_log_cells,
                ladder,
                ..
            } => ArgueFormat::Batched {
                bin_log_cells,
                pack,
                ladder,
            },
            ArgueFormat::PerTable => ArgueFormat::PerTable,
        };
        Self { argue, ..self }
    }

    /// The chain's config over `shapes`: the WHIR format's, with this format's
    /// argue, group fold and round-0 leaf order (the block's alone:
    /// `ZfFormat::chain_format` leaves every other chain natural). Every side
    /// of a block builds its config here.
    pub(crate) fn group_chain_config(&self, shapes: &[(usize, usize)]) -> ChainConfig {
        let mut config = chain_config_under(&self.zf, shapes);
        config.format.argue = self.argue;
        config.format.group = self.group;
        config.format.leaves = self.zf.whir_leaves;
        // One tree a run needs runs: one chain a polynomial has none, and its
        // round-0 trees are one a polynomial whatever the knob says.
        config.format.round0 = match self.group {
            GroupFold::Indexed => self.zf.whir_trees,
            GroupFold::PerPoly => multilinear::whir_chain::Round0Trees::Each,
        };
        config
    }

    pub fn chain_config(&self, shapes: &[(usize, usize)]) -> ChainConfig {
        let mut config = self.group_chain_config(shapes);
        if self.zf.base == BaseFormat::B3_WHIR {
            config.format.cap = CapPolicy::Fixed(b3_base_cap());
            config.format.final_poly = b3_base_final();
        }
        // ★ The BLAKE3 base's round form ([`B3Rounds`]): every round's count,
        // round 0's among them, derived for the 128-bit target over ONE union
        // bound that reads no shape — the rounds of a chain over
        // [`B3_ROUND_FORM_STACK_BOUND`] variables. The frame and leaf cap the
        // height, and the chain checks the round count. So the config's format
        // and the fold word
        // every commit-time out-of-domain point absorbs, is the same whether
        // phase A builds it before the block's shapes are known or the
        // verifier builds it from the statement; and the chains'
        // `check_round_form` takes it on both sides. Round 0 queries what
        // today's form queries over a `2^27` stack (229 at the default), never
        // fewer. Then its cap rule.
        if let (true, B3Rounds::Whir { shrink, caps_by_q }) =
            (self.zf.base == BaseFormat::B3_WHIR, self.b3_rounds)
        {
            config = config
                .with_whir_rounds(
                    usize::from(shrink),
                    crate::security_posture::chain_security_bits(),
                    B3_ROUND_FORM_STACK_BOUND,
                )
                .expect("a shrink from 1 to 3 is a round form");
            if let multilinear::whir_chain::RoundForm::Whir(w) = config.format.rounds {
                config.num_queries = multilinear::query_count::num_queries(
                    config.log_blowup,
                    w.union_rounds(),
                    w.security_bits(),
                    config.grind.query,
                );
            }
            if caps_by_q {
                config = config
                    .with_caps_by_queries()
                    .expect("a round-form config takes caps by Q");
            }
        }
        #[cfg(test)]
        let config = crate::lfm::wlfm::test_format::apply_driver_options(config);
        config
    }
}
