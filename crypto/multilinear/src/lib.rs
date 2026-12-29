//! Multilinear machinery for a sumcheck-based proof system: extensions over the
//! Boolean hypercube, batched sumcheck, zerocheck, LogUp-GKR, stacking and
//! WHIR.
//!
//! Not wired into the prover. The codeword domain is a two-adic subgroup of the
//! base field; codeword values live in the extension.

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

/// A performance diagnostic: a forced host path or a cross-check
/// (`LAMBDA_VM_NO_GPU_*`, `*_XCHECK`, `LAMBDA_VM_TOP_PATHS_HOST`,
/// `LAMBDA_VM_DISABLE_*`), a switch ([`math::env_word::switch`]). Read from the
/// environment only in a build with the `diagnostics` feature (which
/// `test-faults` turns on); a release build never reads one and always takes
/// the card paths without cross-checks. The words are listed in
/// `scripts/profiling/README.md`.
pub fn diagnostic_word(name: &str) -> bool {
    math::env_word::switch_word(name, diagnostic_value(name).as_deref())
        .unwrap_or_else(|why| panic!("{why}"))
        .unwrap_or(false)
}

/// A diagnostic probe's value ([`diagnostic_word`]'s build rule): the
/// environment's word in a `diagnostics` build, `None` otherwise.
#[cfg(any(test, feature = "diagnostics"))]
pub fn diagnostic_value(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Release build: no diagnostic word is read.
#[cfg(not(any(test, feature = "diagnostics")))]
pub fn diagnostic_value(_name: &str) -> Option<String> {
    None
}

pub mod batch;
pub mod claim_reduce;
pub mod commit_ood;
pub mod constraint_argument;
pub mod eq;
pub mod front_loaded;
pub mod fused;
pub mod gkr;
pub mod gkr_gruen;
pub mod gkr_input_real;
pub mod gkr_lockstep;
pub mod gpu;
pub mod gpu_fused;
pub mod lean_tiles;
pub mod logup;
pub mod mle;
pub mod narrow;
pub mod pinned;
pub mod poly;
pub mod program;
pub mod query_count;
pub mod records;
pub mod round_slot;
pub mod selector;
pub mod stacked_eval;
pub mod stacking;
pub mod sumcheck;
pub mod uneven;
pub mod uni_skip;
#[cfg(test)]
mod verifier_host_census_tests;
pub mod virtual_poly;
pub mod whir;
pub mod whir_chain;
pub mod whir_commit;
#[cfg(test)]
mod whir_commit_ood_tests;
#[cfg(test)]
mod whir_coset_tests;
#[cfg(test)]
mod whir_group_tests;
pub mod whir_hash;
#[cfg(test)]
mod whir_joint_tree_b3_tests;
pub mod whir_round;
#[cfg(test)]
mod whir_round_form_tests;
pub mod whir_split;
pub mod zerocheck;

use math::field::{element::FieldElement, traits::IsField};
use thiserror::Error;

/// Below this a pass stays on the thread that asked for it: handing a slice to
/// the pool costs tens of microseconds whatever is in it, and a sumcheck's last
/// rounds are over a few hundred values.
#[cfg(feature = "parallel")]
pub(crate) const SERIAL_BELOW: usize = 1 << 12;

/// The cube below which a sumcheck's rounds belong here, for a rule the host
/// evaluates directly: a device round costs the same whatever the cube — one
/// thread walks the whole rule at each index — and a host round is linear in it.
pub(crate) const HOST_CUBE_DIRECT: usize = 1 << 9;

/// The same for a rule the host walks through the program interpreter, which
/// costs about ten times a multiplication written out per step while the device
/// round costs the same either way.
pub(crate) const HOST_CUBE_COMPILED: usize = 1 << 5;

/// `[1, gamma, gamma^2, ..]` — the weights a batching challenge expands into.
///
/// `pub` for the recursion emitter, which reproduces these weights inside the
/// field machine: a leg with no host function on the other side of the equals
/// sign can only be gated against a copy of itself, which is no evidence about
/// either. Every caller inside this crate reaches it through the batching
/// routines below.
pub fn challenge_powers<F: IsField>(gamma: &FieldElement<F>, count: usize) -> Vec<FieldElement<F>> {
    let mut acc = FieldElement::<F>::one();
    (0..count)
        .map(|_| {
            let current = acc.clone();
            acc = &acc * gamma;
            current
        })
        .collect()
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum Error {
    #[error("invalid joint prefix opening: {0}")]
    JointPrefix(&'static str),
    #[error("in-process cluster protocol: {0}")]
    ClusterProtocol(&'static str),
    #[error("expected a power-of-two number of evaluations, got {0}")]
    NotPowerOfTwo(usize),
    #[error("expected {expected} variables, got {got}")]
    VariableCountMismatch { expected: usize, got: usize },
    #[error("polynomial has no variables left to fold")]
    NoVariablesLeft,
    #[error("term references polynomial index {index}, but only {len} are registered")]
    UnknownPolynomial { index: usize, len: usize },
    #[error("virtual polynomial has no terms")]
    EmptyPolynomial,
    #[error("round {round}: expected a degree-{expected} polynomial, got {got} evaluations")]
    RoundDegreeMismatch {
        round: usize,
        expected: usize,
        got: usize,
    },
    #[error("proof has {got} rounds, expected {expected}")]
    RoundCountMismatch { expected: usize, got: usize },
    #[error("final evaluation does not match the oracle: expected {expected}, got {got}")]
    FinalEvaluationMismatch { expected: String, got: String },
    #[error("{exemptions} exempted steps exceed the {size}-step trace")]
    TooManyExemptions { exemptions: usize, size: usize },
    #[error("layer {layer}: the sumcheck residual does not match the fraction-fold relation")]
    LayerRelationMismatch { layer: usize },
    #[error("the GKR proof has {got} layers, the statement's tree {expected}")]
    LayerCountMismatch { expected: usize, got: usize },
    #[error("a column on {column_vars} variables does not fit a {n_stack}-variable stack")]
    ColumnTallerThanStack { column_vars: usize, n_stack: usize },
    #[error("no subgroup of order 2^{l_skip} exists (field two-adicity is {two_adicity})")]
    SkipDomainUnavailable { l_skip: usize, two_adicity: usize },
    #[error("{coefficients} coefficients do not fit a domain of {domain} points")]
    CodewordTooShort { coefficients: usize, domain: usize },
    #[error("query index {index} is outside the {bound} committed leaves")]
    QueryOutOfRange { index: usize, bound: usize },
    #[error("expected {expected} query openings, got {got}")]
    QueryCountMismatch { expected: usize, got: usize },
    /// A chain's domain is not its code's: `2^(num_vars + log_blowup)` points
    /// at the configuration's rate. A smaller one would take more words for
    /// codewords.
    #[error("the domain has 2^{got} points, the code 2^{expected}")]
    DomainRateMismatch { expected: usize, got: usize },
    #[error("query {query}: the Merkle opening does not match the commitment")]
    OpeningRejected { query: usize },
    /// A tree's Merkle cap, carried by its first opening, is the wrong length
    /// or does not hash to the tree's root.
    #[error("a Merkle cap does not authenticate against its root")]
    CapRejected,
    /// The prover could not cut its paths to the cap: a policy asked for a cap
    /// taller than the tree, or a path had the wrong length.
    #[error("could not embed the Merkle cap: {reason}")]
    CapEmbedFailed { reason: &'static str },
    #[error("query {query}: the folded block does not match the committed successor")]
    FoldInconsistent { query: usize },
    #[error("the folded codeword and the sumcheck disagree on the evaluation")]
    EvaluationMismatch,
    /// A table's preprocessed columns the verifier holds and checks, and the
    /// claimed values it read for them, are not one a column.
    #[error("{columns} preprocessed columns to check and {claims} claimed values")]
    PreprocessedClaimCount { columns: usize, claims: usize },
    /// A preprocessed column's claimed value at its table's reduced point is
    /// not the value there of the column the verifier holds: the proof's
    /// column is not the program's.
    #[error("preprocessed column {column} at its table's reduced point is not the verifier's")]
    PreprocessedMismatch { column: usize },
    /// A closing level's instruction prefix left out of its group's stack
    /// (the block path's `outside` counts) is not one the block's shape
    /// admits; the reason names the rule.
    #[error("outside prefix: {0}")]
    OutsidePrefix(&'static str),
    #[error("eq(z, alpha) vanished, leaving the evaluation unconstrained")]
    DegenerateEvaluationPoint,
    #[error("the out-of-domain point landed inside the evaluation domain")]
    OodPointInDomain,
    /// A stack's commit-time out-of-domain answers ([`commit_ood`]) are not one
    /// per committed polynomial: missing or extra answers.
    #[error("expected {expected} commit-time out-of-domain answers, got {got}")]
    CommitOodCount { expected: usize, got: usize },
    #[error("no proof-of-work nonce found for {bits} bits")]
    GrindingFailed { bits: u8 },
    #[error("a proof-of-work nonce does not carry the required {bits} bits")]
    GrindingRejected { bits: u8 },
    #[error("a nonce the proof format does not carry is set")]
    UnspentNonce,
    #[error("the buses do not balance across the proof")]
    BusImbalance,
    /// A group's local lookups (the buses argued under the group's own
    /// challenges) do not sum to zero over the group.
    #[error("group {group}: its local lookups do not balance")]
    LocalImbalance { group: usize },
    /// A table receives on a local bus from something other than its
    /// verifier-fixed (preprocessed) columns: a local receiver must be a fixed
    /// table, or the group's own challenges argue nothing.
    #[error("table {table}: interaction {interaction} receives a local bus from committed columns")]
    LocalReceiverNotFixed { table: usize, interaction: usize },
    #[error("the statements rebuilt from the factor values are not what the batch demands")]
    BatchMismatch,
    #[error("a shifted read is not the shift of the column it claims to shift")]
    ShiftedReadMismatch,
    #[error("column {column}: its claimed value does not match the commitment")]
    ColumnOpeningRejected { column: usize },
    /// A device path that had already drawn a challenge cannot be retried on
    /// the host: the transcript has moved.
    #[error("the device failed mid-{stage}, after the transcript had moved")]
    DeviceFailed { stage: &'static str },
    /// The host's memory target has no room for work the card declined. The
    /// card is not at fault and stays in use.
    #[error("the host's memory target has no room: {reason}")]
    HostMemory { reason: &'static str },
    /// A spilled table's packed columns did not come back whole: the bytes
    /// read are not the ones written, the read failed, or they do not have
    /// the table's shape. The prover refuses rather than prove over other
    /// columns.
    #[error("table {table}: its spilled columns did not come back ({reason})")]
    SpillFailed { table: usize, reason: &'static str },
    /// A commitment rebuilt from a kept tree top and a recomputed codeword:
    /// the codeword's leaves under one kept node do not hash to it, so the
    /// recomputation is not the committed codeword.
    #[error("leaf block {block}: the recomputed codeword does not hash to the kept tree")]
    RecomputedCodewordMismatch { block: usize },
    /// A table's captured constraints are not the dense, once-emitted,
    /// base-first set a layout pairs with its selectors
    /// (`stark::constraints::builder::check_captured_constraints`).
    #[error("malformed constraint program: {0}")]
    MalformedConstraints(String),
    /// A constraint program's constant has an extension part, so the program
    /// cannot run in the base field (`fused`).
    #[error("step {step} of the constraint program is not a base-field constant")]
    NotBaseField { step: usize },
    /// The trace breaks its constraints at a row the stage-1 rounds would have
    /// taken as satisfied (`fused`'s corner check).
    #[error("the trace violates its constraints at row {row}")]
    ConstraintViolated { row: usize },
    /// A proof's argue variant is not the one the configuration names
    /// ([`whir_chain::ArgueFormat`]): the prover and the verifier each refuse
    /// to cross formats, since each reads the variant from its own config.
    #[error("the proof's argue format is not the configured one")]
    ArgueFormatMismatch,
    /// A batched argue's shape (bins, trees, tables, reductions) is not the
    /// one the verifier derives from the statement.
    #[error("the batched argue's {part} does not have the shape the statement implies")]
    ArgueShapeMismatch { part: &'static str },
    /// A grouped opening ([`whir_chain::GroupFold::Indexed`]) is not the shape
    /// the verifier derives from its own layout and config: refused by name
    /// before anything is indexed.
    #[error("the grouped opening's shape is not the derived one: {0:?}")]
    GroupedShape(whir_chain::GroupedShape),
    /// A grouped round 0's block of round-0 tree `tree` at query `query` does
    /// not open against that tree's own root (or cap).
    #[error("query {query}: tree {tree}'s block does not open against its root")]
    GroupedOpeningRejected { query: usize, tree: usize },
    /// One round-0 tree a run (`whir_chain::Round0Trees::One`) under a
    /// format that does not group its polynomials, or a joint leaf whose
    /// values do not split into its blocks. Refused before a tree is built or
    /// a proof is read.
    #[error("one round-0 tree a run needs grouped chains of equal blocks (group {group:?})")]
    JointTreeUnsupported { group: whir_chain::GroupFold },
    /// A joint round-0 tree revived over another number of codewords than
    /// its leaves hold blocks.
    #[error("a joint round-0 tree of {expected} blocks a leaf revived over {got} codewords")]
    JointTreeWidth { expected: usize, got: usize },
    /// A round-0 commitment placed its leaves in another order than the
    /// config it is proved under.
    #[error("a round-0 commitment's leaves are in the {got:?} order, the config's in {expected:?}")]
    LeafOrderMismatch {
        expected: whir_commit::LeafOrder,
        got: whir_commit::LeafOrder,
    },
    /// Under the coset round-0 leaf order, a round-0 codeword on the card (or
    /// held as its stack) whose first successor was not encoded from the
    /// bound message: the prove is refused rather than folded, by cause.
    #[error(
        "the coset round-0 order needs the first successor encoded from the bound message: {cause:?}"
    )]
    CosetSuccessorNotEncoded {
        cause: whir_chain::UnencodedSuccessor,
    },
    /// A [`whir_chain::RoundForm::Whir`] config whose query target gives
    /// another round-0 count than the config's own
    /// ([`whir_chain::check_round_form`]). Refused before a chain is proved or
    /// a proof is read.
    #[error("the round form's query target gives {expected} round-0 queries, the config {got}")]
    RoundFormTarget { expected: usize, got: usize },
    /// A chain under [`whir_chain::RoundForm::Whir`] runs more rounds than
    /// the union bound its counts were charged for
    /// ([`whir_chain::check_round_form_union`]): its counts would answer to a
    /// smaller union. Refused before the chain is proved or its proof read.
    #[error("a chain of {rounds} rounds under a round form charged for {union}")]
    RoundFormUnion { rounds: usize, union: usize },
    /// A chain under [`whir_chain::RoundForm::Whir`] taller than the height
    /// its counts were derived for ([`whir_chain::WhirRounds::max_vars`]),
    /// though within the union bound's round count. Refused before the chain
    /// is proved or its proof read.
    #[error("a chain of {num_vars} variables under a round form derived for at most {max}")]
    RoundFormHeight { num_vars: usize, max: usize },
    /// A WHIR chain over zero variables: it runs no round and opens no tree,
    /// so nothing would bind its value to the root. Refused by the verifier.
    #[error("a WHIR chain over zero variables opens no tree")]
    ChainWithoutVariables,
    /// A config with no round form stamped ([`whir_chain::RoundForm::Unset`],
    /// [`whir_chain::check_round_form`]). Refused before a chain is proved or
    /// a proof is read.
    #[error("the chain config has no round form")]
    RoundFormUnset,
    /// A round opened its successor's tree: the round form checks a successor through its claims, and a
    /// proof carries no successor block there.
    #[error("round {round} opens its successor, which the round form never does")]
    SuccessorOpened { round: usize },
    /// A chain's frontiers ([`whir_chain::PathForm::Frontier`]) are not laid out as the format
    /// puts them, or the chain is not one that takes them.
    #[error("the chain's Merkle frontier: {0}")]
    FrontierShape(&'static str),
    /// A tree's openings and its frontier do not hash up to its root: a leaf, a node or their
    /// order differs, a repeated position carries two leaves, or nodes are missing.
    #[error("a tree of {depth} levels: its openings and frontier do not give its root")]
    FrontierRejected { depth: usize },
    /// The chain carries more frontier nodes than its trees take.
    #[error("{nodes} frontier nodes belong to no tree of the chain")]
    FrontierLeftover { nodes: usize },
}

// PoC: under `cuda` the blake2b-* features run the WHIR trees, joint leaves
// and grind on `math_cuda::blake2b_whir` (the `DeviceHash::Blake3` WHIR arm
// loads it), with `math_cuda::NODE_BYTES` = `WHIR_DIGEST_BYTES`.
#[cfg(feature = "cuda")]
const _: () = assert!(math_cuda::NODE_BYTES == crate::whir_hash::WHIR_DIGEST_BYTES);
