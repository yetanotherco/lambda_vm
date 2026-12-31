//! WHIR with its rounds chained: fold `k` variables at a time, committing the
//! successor codeword each round, so a query opens a block of `2^k` instead of
//! the whole message.
//!
//! The **committed** codeword is base-field, because a trace is. The extension
//! only enters at the first fold, so the largest structure in the proof — the
//! codeword and the Merkle leaves over it, `blowup` times the trace — costs a
//! third of what it would over the extension. That is why the first round's
//! openings have a different value type from every later one, and the type says
//! so rather than leaving it to a reader.
//!
//! In one round (every variable folded at once) a block *is* the message —
//! which would dominate the proof size and the verifier's work. Here the
//! sumcheck runs in groups of `k`: after each group the codeword
//! folds by `2^k`, the successor is committed **before** the queries are drawn,
//! and each query checks that folding a current block really lands on the
//! successor's value there. The last group has no successor — the message is a
//! constant by then, and that constant is sent.
//!
//! Each round also draws an **out-of-domain** point `z0` and takes the
//! successor's value there. Nothing about the domain constrains that value, so
//! answering it is what forces the committed word to be near a *single*
//! codeword rather than merely near the code — the in-domain queries alone
//! leave a prover room to be near several. The claim is folded into the weight
//! the next group carries, batched with a challenge, which is why the whole
//! thing runs on the weighted form:
//!
//! ```text
//! w_{r+1} = w_r(alpha_r, ·) + gamma_r·eq(ood_r, ·)
//! C_{r+1} = C_r'            + gamma_r·y0_r
//! ```
//!
//! Three challenges per round are worth redrawing for a cheating prover — the
//! folding randomness, the out-of-domain batching challenge and the query
//! positions — and [`GrindBits`] can put a [proof of work](crypto::grinding)
//! before each: retrying one costs `2^bits` hashes. Only the query grind raises
//! the proven minimum as placed. It sits right before the positions, which is
//! what lets a query count buy more soundness than its own bits. The folding
//! grind sits before the round's FIRST sumcheck message, so the first folding
//! challenge is redrawn by varying that message without grinding again. The
//! out-of-domain grind comes after the out-of-domain point, so the only
//! challenge it guards is the batching one, which has far more bits than the
//! target without any grind. So [`GrindBits::query_only`] loses no proven
//! bits, and with [`NonceLayout::Spent`] the proof carries one nonce a round.
//!
//! The claim is the weighted one, `Σ_x w(x)·f(x) = y`, so a stacked multi-point
//! claim chains just as an evaluation does.

use crypto::fiat_shamir::is_transcript::IsTranscript;
pub use crypto::merkle_tree::cap::CapPolicy;
use math::{
    field::{
        element::FieldElement,
        traits::{IsFFTField, IsField, IsPrimeField, IsSubFieldOf},
    },
    traits::AsBytes,
};

use crate::{
    Error,
    commit_ood::Overlay,
    eq::{eq_eval, eq_mle},
    mle::Mle,
    narrow::HostColumn,
    poly::Composed,
    sumcheck::{self, RoundProof as SumcheckRoundProof},
    whir::{Domain, encode, fold_codeword_k, lift_coefficients},
    whir_commit::{Codeword, CodewordCommitment, Commitment, fold_coset, verify_opening_capped},
    whir_hash::GrindingDigest,
    whir_round::{self, GroupedRoundProof, RoundCaps, RoundConfig, RoundProof, TreeCheck},
};

pub use crate::whir_commit::LeafOrder;

/// Why a round-0 successor was not encoded from its bound message — what
/// [`Error::CosetSuccessorNotEncoded`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnencodedSuccessor {
    /// `gpu::encode_successor_in_effect` off (or a test's override): the fold
    /// was chosen.
    KnobOff,
    /// The opening's factors were built on the host — the card declined the
    /// opening (`gpu::open_host_fallbacks`). Not returned by a prove: the
    /// successor is then encoded on the host from the message those factors
    /// bound (`gpu::coset_host_encodes`).
    HostFactors,
    /// The card was asked for the encode and declined it
    /// (`gpu::encode_declines`).
    CardDeclined,
}

impl UnencodedSuccessor {
    /// The cause, from whether the encode was on and where the factors were.
    pub fn of(encode_on: bool, factors_on_card: bool) -> Self {
        match (encode_on, factors_on_card) {
            (false, _) => Self::KnobOff,
            (true, false) => Self::HostFactors,
            (true, true) => Self::CardDeclined,
        }
    }
}

/// `w(x)·f(x)`, the shape every group's sumcheck runs over.
fn product<E: IsField>(values: &[FieldElement<E>]) -> FieldElement<E> {
    &values[0] * &values[1]
}

/// The multilinear point where the univariate lift is `z0`.
///
/// [`lift_coefficients`] puts variable `j` on the monomial `X^(2^j)`, so
/// `F(z0) = f(z0, z0^2, z0^4, ..)`.
pub fn ood_point<E: IsField>(z0: &FieldElement<E>, num_vars: usize) -> Vec<FieldElement<E>> {
    let mut power = z0.clone();
    (0..num_vars)
        .map(|_| {
            let current = power.clone();
            power = power.square();
            current
        })
        .collect()
}

/// Rejects a point that landed inside `domain`, where it would constrain
/// nothing beyond the in-domain queries.
///
/// Sampling from the transcript makes this negligible; it is checked rather
/// than assumed.
fn require_out_of_domain<F, E>(z0: &FieldElement<E>, domain: &Domain<F>) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E>,
    E: IsField + Send + Sync + 'static,
{
    require_out_of_domain_of_size(z0, domain.log_size())
}

/// [`require_out_of_domain`] against the subgroup of order `2^log_size`: what
/// a commit-time point is checked against (`crate::commit_ood`), and every
/// smaller subgroup lies inside it.
pub fn require_out_of_domain_of_size<E: IsField>(
    z0: &FieldElement<E>,
    log_size: usize,
) -> Result<(), Error> {
    let mut power = z0.clone();
    for _ in 0..log_size {
        power = power.square();
    }
    if power == FieldElement::<E>::one() {
        return Err(Error::OodPointInDomain);
    }
    Ok(())
}

/// ⛔ A NEGATIVE test's fault: while it holds `bits`, every grind of exactly
/// that many bits skips the work and absorbs the first nonce that FAILS the
/// check, so the rest of the proof is consistent with a nonce the verifier
/// must refuse. 0 (the only value outside such a test) arms nothing. A test
/// arms it at a bit count no other proof of its process uses
/// ([`SpoiledGrind`]).
#[doc(hidden)]
pub static SPOIL_GRIND_AT_BITS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Arms [`SPOIL_GRIND_AT_BITS`] at `bits` while it lives; dropping it (also on
/// a panic) disarms it.
#[doc(hidden)]
pub struct SpoiledGrind;

impl SpoiledGrind {
    pub fn at(bits: u8) -> Self {
        SPOIL_GRIND_AT_BITS.store(bits, std::sync::atomic::Ordering::SeqCst);
        SpoiledGrind
    }
}

impl Drop for SpoiledGrind {
    fn drop(&mut self) {
        SPOIL_GRIND_AT_BITS.store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Proof of work over the transcript state, absorbed before the next challenge.
///
/// Retrying that challenge then costs `2^bits` hashes. Zero bits is a no-op, so
/// a caller that has not chosen its parameters yet pays nothing.
fn grind<E, T>(transcript: &mut T, bits: u8) -> Result<u64, Error>
where
    E: IsField + Send + Sync + 'static,
    T: IsTranscript<E>,
{
    if bits == 0 {
        return Ok(0);
    }
    if SPOIL_GRIND_AT_BITS.load(std::sync::atomic::Ordering::Relaxed) == bits {
        let state = transcript.state();
        let nonce = (0u64..)
            .find(|&n| !crypto::grinding::is_valid_nonce::<GrindingDigest>(&state, n, bits))
            .expect("a failing nonce");
        transcript.append_bytes(&nonce.to_be_bytes());
        return Ok(nonce);
    }
    let nonce =
        crypto::grinding::generate_nonce_maybe_gpu::<GrindingDigest>(&transcript.state(), bits)
            .ok_or(Error::GrindingFailed { bits })?;
    transcript.append_bytes(&nonce.to_be_bytes());
    Ok(nonce)
}

/// [`grind`], or at a round-form round (`spoil`) under the test fault
/// `fault` (one of the `SpoilRoundForm…Nonces`), a nonce that fails the work,
/// absorbed the same way. Outside a test build it is [`grind`].
fn round_grind<E, T>(
    transcript: &mut T,
    bits: u8,
    spoil: bool,
    fault: RoundFormFault,
) -> Result<u64, Error>
where
    E: IsField + Send + Sync + 'static,
    T: IsTranscript<E>,
{
    if bits > 0 && spoil && round_form_fault(fault) {
        let state = transcript.state();
        let nonce = (0u64..)
            .find(|&n| !crypto::grinding::is_valid_nonce::<GrindingDigest>(&state, n, bits))
            .expect("a failing nonce");
        transcript.append_bytes(&nonce.to_be_bytes());
        return Ok(nonce);
    }
    grind::<E, T>(transcript, bits)
}

/// Tests only (feature `test-faults`): the transcript state the last refused grind was checked
/// against, so a test can look for a nonce that meets another bit count there.
#[cfg(feature = "test-faults")]
#[doc(hidden)]
pub static REJECTED_GRIND_STATE: std::sync::Mutex<Option<[u8; 32]>> = std::sync::Mutex::new(None);

/// The verifier's half: the nonce must pass against the same state, and it is
/// absorbed the same way.
fn check_grind<E, T>(transcript: &mut T, bits: u8, nonce: u64) -> Result<(), Error>
where
    E: IsField + Send + Sync + 'static,
    T: IsTranscript<E>,
{
    if bits == 0 {
        return Ok(());
    }
    if !crypto::grinding::is_valid_nonce::<GrindingDigest>(&transcript.state(), nonce, bits) {
        #[cfg(feature = "test-faults")]
        {
            *REJECTED_GRIND_STATE
                .lock()
                .expect("no poisoned grind state") = Some(transcript.state());
        }
        return Err(Error::GrindingRejected { bits });
    }
    transcript.append_bytes(&nonce.to_be_bytes());
    Ok(())
}

/// A nonce slot the round does not spend: a grind of zero bits, or the last
/// round's out-of-domain slot. [`NonceLayout::Three`] carries it and never
/// reads it; [`NonceLayout::Spent`] has no such nonce, so the field standing in
/// for it must be 0. No transcript is touched either way.
fn check_unspent(layout: NonceLayout, nonce: u64) -> Result<(), Error> {
    match layout {
        NonceLayout::Spent if nonce != 0 => Err(Error::UnspentNonce),
        _ => Ok(()),
    }
}

/// One nonce slot, as the layout has it: [`check_grind`] where the grind spends
/// bits, [`check_unspent`] where it does not.
fn check_nonce<E, T>(
    transcript: &mut T,
    bits: u8,
    nonce: u64,
    layout: NonceLayout,
) -> Result<(), Error>
where
    E: IsField + Send + Sync + 'static,
    T: IsTranscript<E>,
{
    if bits == 0 {
        return check_unspent(layout, nonce);
    }
    check_grind::<E, T>(transcript, bits, nonce)
}

/// [`check_nonce`] for a round-form round's slot; under the test fault
/// [`RoundFormFault::RoundFormNonceUnchecked`] the nonce is absorbed with no
/// check of its work (the mutant). Outside a test build it is [`check_nonce`].
fn round_form_nonce<E, T>(
    transcript: &mut T,
    bits: u8,
    nonce: u64,
    layout: NonceLayout,
) -> Result<(), Error>
where
    E: IsField + Send + Sync + 'static,
    T: IsTranscript<E>,
{
    if bits > 0 && round_form_fault(RoundFormFault::RoundFormNonceUnchecked) {
        transcript.append_bytes(&nonce.to_be_bytes());
        return Ok(());
    }
    check_nonce::<E, T>(transcript, bits, nonce, layout)
}

/// `w + gamma·eq`, the weight the next group carries.
fn batch_weight<E: IsField + 'static>(
    w: &Mle<E>,
    eq: &Mle<E>,
    gamma: &FieldElement<E>,
) -> Result<Mle<E>, Error> {
    Mle::new(
        w.evals()
            .iter()
            .zip(eq.evals())
            .map(|(a, b)| a + gamma * b)
            .collect(),
    )
}

/// A stacked polynomial's weight built on the host: its shares' table, plus
/// the commit-time overlay when the opening carries one.
fn host_weight<E: IsField + 'static>(
    shares: &[crate::stacked_eval::WeightShare<'_, E>],
    overlay: Option<&Overlay<'_, E>>,
    n_stack: usize,
) -> Result<Mle<E>, Error>
where
    FieldElement<E>: Send + Sync,
{
    let weight = crate::stacked_eval::weight_table(shares, n_stack)?;
    match overlay {
        Some(overlay) => overlay.add_to(&weight),
        None => Ok(weight),
    }
}

/// Proof-of-work bits, in the three places a prover would want to redraw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GrindBits {
    /// Before a group's folding challenges.
    pub folding: u8,
    /// Before the out-of-domain batching challenge.
    pub ood: u8,
    /// Before the query positions.
    pub query: u8,
}

impl GrindBits {
    /// The same count in all three places.
    pub const fn uniform(bits: u8) -> Self {
        Self {
            folding: bits,
            ood: bits,
            query: bits,
        }
    }

    /// Bits before the query positions only: the one grind that raises the
    /// proven minimum as placed (module header). The query count reads `query`
    /// alone, so it equals [`uniform`](Self::uniform)'s at the same bits.
    pub const fn query_only(bits: u8) -> Self {
        Self {
            folding: 0,
            ood: 0,
            query: bits,
        }
    }
}

/// Blowup, fold factor, query count and proof of work.
///
/// `format` is the proof FORMAT ([`ChainFormat`]: the W1 cap and W2 fold
/// levers); its default is today's format. Like the rest of the config it is
/// a verifier-side constant, never read from a proof. The fold schedule is
/// absorbed into the statement through [`ChainConfig::fold_word`], whose value
/// at the default is `log_folding` itself (today's bytes); the rest of the
/// format is not absorbed (`push_config` binds it as `_`): absorbing it would
/// move every transcript at the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChainConfig {
    /// `log2` of the code's inverse rate.
    pub log_blowup: usize,
    /// Variables folded per round. The last round takes whatever is left.
    pub log_folding: usize,
    /// Positions checked per round.
    pub num_queries: usize,
    /// Proof of work before each redrawable challenge.
    pub grind: GrindBits,
    /// The chain's proof format. [`ChainFormat::DEFAULT`] = today.
    pub format: ChainFormat,
}

/// The proof-format levers of a WHIR chain. Grouped so a literal
/// `ChainConfig` names the format in one line (`format: ChainFormat::DEFAULT`)
/// and a lever added later touches this struct only.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct ChainFormat {
    /// Merkle cap policy for the chain's commitment trees (W1). `Off` = today.
    pub cap: CapPolicy,
    /// Per-round fold schedule (W2). `Uniform` = today (`log_folding` every
    /// round, the remainder last).
    pub folds: WhirFolds,
    /// How wide a stacked polynomial may get (S2). [`StackVars::LEGACY`] =
    /// today (25).
    pub stack: StackVars,
    /// Which nonces a round carries (P2). [`NonceLayout::Three`] = today.
    pub nonces: NonceLayout,
    /// How a proof's tables argue their constraints and buses.
    /// [`ArgueFormat::PerTable`] = today.
    pub argue: ArgueFormat,
    /// How a stack's polynomials are cut into chains.
    /// [`GroupFold::PerPoly`] = today.
    pub group: GroupFold,
    /// Where the round-0 trees put their leaves. [`LeafOrder::Natural`] =
    /// today.
    pub leaves: LeafOrder,
    /// How many round-0 trees a grouped run commits: one a polynomial
    /// ([`Round0Trees::Each`], today) or one for the run ([`Round0Trees::One`]).
    pub round0: Round0Trees,
    /// Where the chain stops committing ([`FinalPoly`]). [`FinalPoly::Off`] =
    /// today: every round commits its successor and the last folds to a
    /// constant.
    pub final_poly: FinalPoly,
    /// The round form's parameters ([`RoundForm`]). [`RoundForm::Unset`] in
    /// [`DEFAULT`](Self::DEFAULT): a chain refuses to prove or verify until a
    /// form is stamped ([`ChainConfig::with_whir_rounds`]).
    pub rounds: RoundForm,
    /// How a chain's openings are authenticated ([`PathForm`]). [`PathForm::Capped`] = today.
    pub paths: PathForm,
}

/// The text a derived `Debug` gives, with `paths` named only when it is not today's: release keys
/// hash a config's text (`lfm::l1_key`), and theirs is the text before the field.
impl std::fmt::Debug for ChainFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            cap,
            folds,
            stack,
            nonces,
            argue,
            group,
            leaves,
            round0,
            final_poly,
            rounds,
            paths,
        } = self;
        let mut out = f.debug_struct("ChainFormat");
        out.field("cap", cap)
            .field("folds", folds)
            .field("stack", stack)
            .field("nonces", nonces)
            .field("argue", argue)
            .field("group", group)
            .field("leaves", leaves)
            .field("round0", round0)
            .field("final_poly", final_poly)
            .field("rounds", rounds);
        if *paths != PathForm::Capped {
            out.field("paths", paths);
        }
        out.finish()
    }
}

/// What a derived `Hash` feeds, with `paths` fed only when it is not today's, after a tag of its
/// own: a verifier key's column digest hashes a config (`lfm::whir_block::stack_digest`), and
/// today's is the one from before the field. The tag's first eight bytes are no field's value and
/// no length, so a format with it feeds no other format's bytes, whatever is hashed next.
impl std::hash::Hash for ChainFormat {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let Self {
            cap,
            folds,
            stack,
            nonces,
            argue,
            group,
            leaves,
            round0,
            final_poly,
            rounds,
            paths,
        } = self;
        cap.hash(state);
        folds.hash(state);
        stack.hash(state);
        nonces.hash(state);
        argue.hash(state);
        group.hash(state);
        leaves.hash(state);
        round0.hash(state);
        final_poly.hash(state);
        rounds.hash(state);
        if *paths != PathForm::Capped {
            state.write(b"ChainFormat.paths");
            paths.hash(state);
        }
    }
}

/// How a chain's openings are authenticated.
///
/// ★ A FORMAT VALUE, NOT A HINT: a verifier-side constant like the rest of [`ChainFormat`], never
/// read from a proof, and not absorbed. It moves no transcript call: the positions are drawn at
/// the same place, and the roots are the same roots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PathForm {
    /// Each opening carries its path up to its tree's cap, the cap on the tree's first opening
    /// ([`crypto::merkle_tree::cap`]). Today's format.
    #[default]
    Capped,
    /// ★ Each tree's canonical frontier in place of its paths
    /// ([`crypto::merkle_tree::frontier`]), up to the root, no cap. The chain's frontiers lie end
    /// to end on its first opening's path, in the order the trees are opened: round 0's, the
    /// carried stack before a fixed prefix ([`JointPrefix`]), then each later round's; every other
    /// path is empty ([`ChainProof::frontier`]). For a proof only a host verifies: the node count
    /// moves with the positions. A run with a round-0 tree a polynomial ([`Round0Trees::Each`])
    /// does not take it.
    Frontier,
}

/// Refuses [`PathForm::Frontier`] on a run whose round 0 opens a tree a polynomial (`each`).
/// Called before a chain is proved or a proof is read.
fn check_path_form(format: &ChainFormat, each: bool) -> Result<(), Error> {
    match format.paths {
        PathForm::Frontier if each => Err(Error::FrontierShape(
            "a run with a tree a polynomial has none",
        )),
        PathForm::Frontier | PathForm::Capped => Ok(()),
    }
}

impl ChainFormat {
    /// Today's format: every lever off.
    pub const DEFAULT: Self = Self {
        cap: CapPolicy::Off,
        folds: WhirFolds::Uniform,
        stack: StackVars::LEGACY,
        nonces: NonceLayout::Three,
        argue: ArgueFormat::PerTable,
        group: GroupFold::PerPoly,
        leaves: LeafOrder::Natural,
        round0: Round0Trees::Each,
        final_poly: FinalPoly::Off,
        rounds: RoundForm::Unset,
        paths: PathForm::Capped,
    };

    /// True when this is today's format (`Fixed(0)` counts as `Off`).
    pub fn is_default(&self) -> bool {
        self.cap.is_off()
            && self.folds == WhirFolds::Uniform
            && self.stack == StackVars::LEGACY
            && self.nonces == NonceLayout::Three
            && self.argue == ArgueFormat::PerTable
            && self.group == GroupFold::PerPoly
            && self.leaves == LeafOrder::Natural
            && self.round0 == Round0Trees::Each
            && self.final_poly == FinalPoly::Off
            && self.rounds == RoundForm::Unset
            && self.paths == PathForm::Capped
    }
}

/// How a proof's tables argue their constraints and buses.
///
/// [`PerTable`](Self::PerTable) is today's: each table runs its own LogUp-GKR,
/// its own constraint sumcheck and its own claim reduction.
/// [`Batched`](Self::Batched) runs one lockstep GKR per bin of tables, one
/// front-loaded constraint sumcheck over every table, and no claim reduction
/// for a table without shifted reads (`stark::multilinear_table::batched`).
///
/// ★ A FORMAT VALUE, NOT A HINT. The two produce different proof types, and a
/// verifier refuses a proof argued under the other variant: it reads the
/// variant from its own config, never from a proof. The bin cap is part of
/// the format because the bins are part of the transcript.
///
/// A verifier-side constant like the rest of [`ChainFormat`], and not absorbed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArgueFormat {
    /// One argument per table. Today's format.
    #[default]
    PerTable,
    /// One argument per proof, the GKR trees in bins of at most
    /// `2^bin_log_cells` input cells each.
    Batched {
        /// `log2` of a bin's cap on `Σ 2^{k_T}`, `k_T` a tree's input
        /// variables. A tree at or over the cap sits alone.
        bin_log_cells: u8,
        /// How a table's interactions are laid into trees: production
        /// [`GkrPack::PRODUCTION`]; [`GkrPack::Off`] is one tree a table, its
        /// interactions padded to a power of two.
        pack: GkrPack,
        /// How many tree layers each step of a bin's ladder proves:
        /// [`GkrLadder::Single`] (one, today's), [`GkrLadder::Double`] or
        /// [`GkrLadder::DoubleC2`].
        ladder: GkrLadder,
    },
}

impl ArgueFormat {
    /// The production cap: `2^26` input cells a bin. Bins of `2^27` overran the card (tree
    /// builds were refused) and bins of `2^26` refused none. Its trees are packed at
    /// [`GkrPack::PRODUCTION`].
    pub const BATCHED: Self = Self::batched(26);

    /// The batched format at `bin_log_cells`, its trees packed at
    /// [`GkrPack::PRODUCTION`].
    pub const fn batched(bin_log_cells: u8) -> Self {
        Self::Batched {
            bin_log_cells,
            pack: GkrPack::PRODUCTION,
            ladder: GkrLadder::Single,
        }
    }

    /// The ladder a batched argue's bins step by; a per-table argue has no
    /// bins, and its trees step one layer at a time.
    pub const fn ladder(&self) -> GkrLadder {
        match self {
            Self::Batched { ladder, .. } => *ladder,
            Self::PerTable => GkrLadder::Single,
        }
    }

    /// This format with its bins' ladders stepped per `ladder`; a per-table
    /// argue is returned as it is.
    pub const fn with_ladder(self, ladder: GkrLadder) -> Self {
        match self {
            Self::Batched {
                bin_log_cells,
                pack,
                ..
            } => Self::Batched {
                bin_log_cells,
                pack,
                ladder,
            },
            Self::PerTable => Self::PerTable,
        }
    }
}

/// How many tree layers one step of a bin's lockstep GKR ladder proves
/// ([`crate::gkr_lockstep`]).
///
/// [`Single`](Self::Single) is today's: each step proves one layer against
/// its children, one degree-3 sumcheck and four values a tree.
/// [`Double`](Self::Double) proves a layer against its grandchildren: one
/// sumcheck of degree 5 over the layer's variables, eight values a tree, and
/// two challenges for the next point, so a ladder takes about half the
/// steps. A tree of odd height takes the one-layer relation inside the step
/// that reaches its input layer. Which trees take which relation, the
/// degrees and the counts are derived by [`crate::gkr_lockstep::ladder_steps`]
/// from the trees' heights and this value alone.
///
/// ★ A FORMAT VALUE: the rounds and the values a step sends are part of the
/// proof, so a verifier steps under its own value, never a proof's. A
/// verifier-side constant like the rest of [`ChainFormat`], and not absorbed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GkrLadder {
    /// One tree layer a step: today's.
    #[default]
    Single,
    /// Two tree layers a step; a step draws `c₂` only when a tree of it
    /// descends two layers.
    Double,
    /// Two tree layers a step, and EVERY step draws `c₂` right after `c₁`
    /// (route 2's rule, D-ROUTE2-PARITY option b): a step uses `c₂` only
    /// when a tree descends two layers, so the proof's values are
    /// [`Double`](Self::Double)'s, but every step exits at one sponge
    /// position whatever the tallest tree's parity. The BLAKE3 base's.
    DoubleC2,
}

impl GkrLadder {
    /// Tree layers one step proves (at most).
    pub const fn layers(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Double | Self::DoubleC2 => 2,
        }
    }

    /// Whether every step draws `c₂`, not only the steps that use it.
    pub const fn c2_every_step(self) -> bool {
        matches!(self, Self::DoubleC2)
    }
}

/// How the batched argue lays a table's interactions into LogUp-GKR trees.
///
/// [`Off`](Self::Off) is one tree a table over its interactions padded to a
/// power of two with `0/1`. [`Chunks`](Self::Chunks) cuts a table
/// whose padding costs more than the trees it would add into `c` trees of
/// `2^b` slots each, the chunks of its interactions in order, all in one bin:
/// they end at one point, and their claims combine at a fresh challenge into
/// the claim today's one tree would leave, so the constraint phase is
/// unchanged. Which tables are cut and how is a function of their shapes and
/// `tree_log_cells` alone.
///
/// ★ A FORMAT VALUE: the trees, their bus outputs and their ladder halves are
/// part of the proof, so a verifier argues under its own value, never a
/// proof's. A verifier-side constant like the rest of [`ChainFormat`], and not
/// absorbed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GkrPack {
    /// One tree a table, the format before packing.
    #[default]
    Off,
    /// A table cut into equal chunks where that saves cells: each extra tree
    /// is priced at `2^tree_log_cells` input cells.
    Chunks {
        /// `log2` of the input cells one more tree is worth.
        tree_log_cells: u8,
    },
}

impl GkrPack {
    /// The production packing: each extra tree priced at `2^22` input cells.
    /// On a block's tables that cuts CPU, MEMW_A and SHIFT in 3 and KECCAK_RND
    /// in 5.
    pub const PRODUCTION: Self = Self::Chunks { tree_log_cells: 22 };
}

/// Which proof-of-work nonces a round's encoding carries (P2's format half).
///
/// A round has three nonce slots, folding, out-of-domain and query, and spends
/// the ones whose grind has bits. At zero bits a grind searches, reads and
/// absorbs nothing, and the last round's out-of-domain slot has no grind at all
/// (there is no successor to batch).
///
/// ★ WHY IT IS A FORMAT FIELD. Under [`Three`](Self::Three) an unspent slot is
/// carried and never read, so any value in it verifies: an unbound field.
/// [`GrindBits::query_only`] leaves two of those a round. [`Spent`](Self::Spent)
/// takes them out of the format. The in-guest encoding
/// (`prover::lfm::whir_chain`'s arena) has no word for an unspent nonce, so
/// there is nothing to set. The host [`RoundNonces`] keeps its three fields, so
/// both layouts share one proof type and `Three` keeps its bytes, and the
/// verifier refuses a nonzero value in a field the layout does not carry
/// ([`Error::UnspentNonce`]).
///
/// A verifier-side constant like the rest of [`ChainFormat`], and not absorbed:
/// the grind bits, which decide which slots are spent, are (the statement's
/// grind trailer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NonceLayout {
    /// Three nonces a round, whatever the bits. Today's format.
    #[default]
    Three,
    /// Only the nonces the round spends: one a round under
    /// [`GrindBits::query_only`].
    Spent,
}

/// How wide one stacked polynomial may get, in variables: the stack cap (S2).
///
/// The knob between proof size and peak memory, a resource tradeoff rather
/// than an optimization. Every extra variable halves the number of stacked
/// polynomials — and so the number of chains, which is most of a WHIR proof
/// and of the work of verifying one in-guest — and doubles the biggest single
/// allocation: a polynomial of `n` variables is encoded over
/// `2^(n + log_blowup)` field elements, 1 GiB in the base field at 25 and
/// blowup 4, 4 GiB at 27.
///
/// ★ A FORMAT VALUE, NOT A HINT. A group's layout is a function of its shapes
/// and this cap, so the prover, the host verifier and the in-guest emitters
/// all build it from the config they are given, and a proof stacked under one
/// cap does not verify under another. Nothing reads it from a proof.
///
/// Constructed only through [`StackVars::new`], so a cap of 0 or wider than
/// [`StackVars::WIDEST`] is not a value a config can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StackVars(u8);

impl StackVars {
    /// Today's cap: one 1 GiB base codeword.
    pub const LEGACY: Self = Self(25);

    /// The widest cap a format may ask for. 27 is the widest measured to fit
    /// a 32 GiB card (block 25368371, three runs: the argument's reserved peak
    /// 24,218 MiB of a 25,688 MiB budget, the device peak at most 30,736 MiB);
    /// at 28 the argument's reservations land 2–2.6 GiB over the budget in the
    /// heaviest epochs. The device commit needs the NTT's grid split past 26.
    pub const WIDEST: usize = 27;

    /// `None` outside `1..=WIDEST`.
    pub const fn new(n: usize) -> Option<Self> {
        if n >= 1 && n <= Self::WIDEST {
            Some(Self(n as u8))
        } else {
            None
        }
    }

    pub const fn get(self) -> usize {
        self.0 as usize
    }
}

impl Default for StackVars {
    fn default() -> Self {
        Self::LEGACY
    }
}

/// See [`WHIR_CAP_IMPLEMENTED`]. S2's stack is in: the layouts the prover, the
/// host verifier and the in-guest emitters build, the device commit of a
/// 2^29-point codeword (the NTT and Möbius grid split) and the argument's
/// ledger (the rooms given back across it).
pub const WHIR_STACK_IMPLEMENTED: bool = true;

/// Which WHIR format levers THIS build implements. A lever that is only
/// parsed must not be selectable (see `stark::proof::options::
/// MERKLE_CAP_IMPLEMENTED`). Each flag is flipped in the commit that
/// makes the lever real.
///
/// W1 (the Merkle cap) is real: host prover and verifier ([`ChainConfig::
/// tree_caps`], the owner-path encoding), the device (`paths_and_cap`), and
/// the in-guest verifier and its cost model (`prover::lfm::whir_chain`).
pub const WHIR_CAP_IMPLEMENTED: bool = true;

/// The widest fold any round of a chain may take.
///
/// The stack is tested up to it and no further: the GPU commit/fold parity
/// (`math-cuda` `whir_commit`/`whir_fold`, k = 6) and the in-guest fold
/// emitter (`lfm::whir_fold_tests`, k = 5 and 6). `k0 = 7` loses on in-guest
/// instructions, so nothing above 6 is opened.
pub const MAX_FOLD: usize = 6;

/// The per-round fold schedule of a chain (W2).
///
/// ★ Why a FIRST fold and not a list. A config serves chains of every height
/// (`chain_config` takes the tallest stack, and each chain folds its own
/// `num_vars`), so a per-round list would have to say what a shorter chain
/// does with it. The lever is the first fold alone —
/// tree 0 is the only base-field tree, opened `Q` times rather than `2Q`, and
/// every variable it takes shortens every later tree — so the schedule is
/// "`k0`, then today's uniform walk", a function of `(k0, log_folding,
/// num_vars)` at every height. There is no DP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WhirFolds {
    /// `log_folding` variables every round, the remainder last. Today's format.
    #[default]
    Uniform,
    /// The first round folds `k0` variables (all of them when the chain has
    /// fewer); every later round is today's walk: `log_folding`, the remainder
    /// last. `first5` / `first6`.
    First(FirstFold),
}

/// Where a chain stops committing.
///
/// [`Off`](Self::Off) is today's format: every round but the last commits its
/// successor, and the last folds to a constant the prover sends.
/// [`Vars(v)`](Self::Vars) stops at the FINAL ROUND [`ChainConfig::final_round`]
/// gives — the first round `r ≥ 1`, short of the last, after which at most `v`
/// variables remain: its successor is not committed; the prover sends the
/// folded polynomial itself, its `2^rem` hypercube values, and the round's
/// queries are checked against that polynomial's encoding at their folded
/// positions. The rounds after it are sumcheck rounds alone (no commitment,
/// no out-of-domain point, no query), and the verifier evaluates the sent
/// polynomial at their challenges for `f(α)`. A chain with no such round is
/// today's chain.
///
/// The in-guest chain verifier (`prover::lfm::whir_chain`) checks a final
/// round under the binary BLAKE3 trees alone (the 7-round BLAKE3 base's
/// format) and refuses to emit one under any other hash; every other config
/// a parent verifies in-guest keeps `Off`. The
/// polynomial rides the final round's successor slot (one block, no path), so
/// the proof's type — and every proof at `Off` — is unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FinalPoly {
    #[default]
    Off,
    Vars(u8),
}

/// The widest final polynomial a [`FinalPoly::Vars`] may send: `2^10`
/// extension values.
pub const MAX_FINAL_VARS: u8 = 10;

impl FinalPoly {
    /// `None` outside `1..=MAX_FINAL_VARS`.
    pub const fn vars(v: u8) -> Option<Self> {
        if v >= 1 && v <= MAX_FINAL_VARS {
            Some(Self::Vars(v))
        } else {
            None
        }
    }
}

/// The bit of [`ChainConfig::fold_word`] that says [`FinalPoly::Vars`], always
/// beside [`FOLD_WORD_TAG`], its `v` in bits 36..=39. No other word sets them:
/// a `First` word's fields sit at bits 52+, 48 and the low nibble,
/// [`FOLD_WORD_INDEXED`] is bit 47, [`FOLD_WORD_COSET`] 46 and
/// [`FOLD_WORD_ONE_TREE`] 45.
pub const FOLD_WORD_FINAL: u64 = 1 << 44;

/// How a round that commits a successor checks it: the round of the WHIR
/// paper (Arnon, Chiesa, Fenzi and Yogev, 2024).
/// - the successor is the bound message encoded on round `r`'s domain squared
///   `s_r = min(shrink, k_r)` times — a bigger domain than the fold's when
///   `shrink < k_r`, so the rate rises by `k_r − s_r` bits a round;
/// - the successor is NOT opened. A query `j`'s fold value `v_j` is a claim
///   `f_{r+1}(pow(y_j)) = v_j`, `y_j` the query's point of the FOLDED domain
///   (round `r`'s domain squared `k_r` times) and `pow(y) = (y, y², y⁴, …)`
///   ([`ood_point`]); after the round's openings one `γ` is drawn and the
///   claims enter the next round's weight as `Σ_j γ^{j+1}·eq(pow(y_j), ·)`,
///   beside the out-of-domain claim, which keeps its own challenge;
/// - each round queries `Q_r` positions, the count for its own rate
///   ([`ChainConfig::round_queries`]).
///
/// Round 0's opening, the out-of-domain point, the final round (a constant or
/// [`FinalPoly`]'s polynomial) and a grouped or joint round 0 keep their
/// meaning.
///
/// ★ A FORMAT VALUE, NOT A HINT. A verifier-side constant like the rest of
/// [`ChainFormat`], bound into the statement through [`ChainConfig::fold_word`]
/// ([`FOLD_WORD_WHIR`]), never read from a proof: a proof under one shrink or
/// one query target is refused under any other. [`Unset`](Self::Unset) names
/// no form: [`check_round_form`] refuses it, so no chain is proved or verified
/// under it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RoundForm {
    /// No round form stamped yet: refused before a chain is proved or read.
    #[default]
    Unset,
    /// Fold values become claims on the successor; see the type's doc.
    Whir(WhirRounds),
}

/// The shrink [`ChainConfig::with_security_folds`] stamps: three, the
/// BLAKE3 base's ([`ChainConfig::with_whir_rounds`] restamps any other).
pub const DEFAULT_SHRINK: usize = 3;

/// The round form's parameters: the shrink and the query target the later
/// rounds' counts are derived for.
///
/// ★ WHY THE TARGET IS HERE. Round 0's count is the config's
/// [`ChainConfig::num_queries`]; a later round's is the same rule at its own
/// rate, `query_count::num_queries(lb_r, union_rounds, security_bits,
/// grind.query)`, and the rule's two inputs besides the rate are not in a
/// [`ChainConfig`]. They are carried here, checked against round 0's count
/// ([`check_round_form`]) and bound into the fold word, so every round's count
/// is a verifier constant of the statement.
///
/// Constructed only through [`WhirRounds::new`] (and
/// [`WhirRounds::with_caps_by_queries`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WhirRounds {
    shrink: u8,
    security_bits: u8,
    union_rounds: u8,
    caps_by_queries: bool,
    /// The tallest chain (variables) the counts were derived for, when the
    /// parameters came from [`ChainConfig::with_whir_rounds`]; see
    /// [`Self::max_vars`].
    max_vars: Option<u8>,
}

impl WhirRounds {
    /// The WHIR round form's bytes in the W-LFM program identity.
    ///
    /// Keep this destructure exhaustive so adding a field requires deciding
    /// how to encode it in the identity.
    pub const fn identity_bytes(self) -> [u8; 4] {
        let Self {
            shrink,
            security_bits,
            union_rounds,
            caps_by_queries,
            // A refusal only ([`check_round_form_union`]): it changes no count,
            // so it is in neither the identity nor the fold word, and the
            // proof bytes and program identities stay what they were.
            max_vars: _,
        } = self;
        [shrink, security_bits, union_rounds, caps_by_queries as u8]
    }

    /// `None` for a shrink outside `1..=MAX_FOLD` or a union outside
    /// `1..=255` rounds.
    pub const fn new(shrink: usize, security_bits: u8, union_rounds: usize) -> Option<Self> {
        if shrink >= 1 && shrink <= MAX_FOLD && union_rounds >= 1 && union_rounds <= 255 {
            Some(Self {
                shrink: shrink as u8,
                security_bits,
                union_rounds: union_rounds as u8,
                caps_by_queries: false,
                max_vars: None,
            })
        } else {
            None
        }
    }

    /// `log2` of how much a round's domain shrinks, at most: a round folding
    /// `k_r < shrink` variables shrinks it by `k_r`.
    pub const fn shrink(self) -> usize {
        self.shrink as usize
    }

    /// The security target the counts are derived for.
    pub const fn security_bits(self) -> u8 {
        self.security_bits
    }

    /// The union bound's round count the counts are charged.
    pub const fn union_rounds(self) -> usize {
        self.union_rounds as usize
    }

    /// These parameters with each tree's cap held to its own query count
    /// ([`Self::caps_by_queries`]).
    pub const fn with_caps_by_queries(self) -> Self {
        Self {
            caps_by_queries: true,
            ..self
        }
    }

    /// ★ CAPS BY Q: whether each tree's cap is at most the height its own
    /// round's openings pay for — `⌈log2 Q_t⌉` levels — below the policy's
    /// height ([`ChainConfig::tree_caps`]). A binary cap of `c` levels costs
    /// `2^c − 1` nodes once and saves one sibling an opening a level, so past
    /// `2^c ≥ Q_t` it costs more than it saves: under the round form the later
    /// trees are opened fewer times than round 0's (114, 76, 57, … against
    /// 229) and want shorter caps. Bound into the fold word
    /// ([`FOLD_WORD_WHIR_CAPS_BY_Q`]).
    pub const fn caps_by_queries(self) -> bool {
        self.caps_by_queries
    }

    /// The tallest chain, in variables, these counts were derived for:
    /// [`ChainConfig::with_whir_rounds`]'s `num_vars`. The union bound alone
    /// is a round count, and several heights share one (at the default
    /// schedule `rounds(27) == rounds(30)`), so a chain taller than this is
    /// refused by [`check_round_form_union`] even where its round count fits.
    /// `None` for parameters built by [`Self::new`] alone: the union bound
    /// is then the only height check.
    pub const fn max_vars(self) -> Option<usize> {
        match self.max_vars {
            Some(v) => Some(v as usize),
            None => None,
        }
    }

    /// These parameters held to chains of at most `num_vars` variables
    /// ([`Self::max_vars`]); `None` past 255.
    pub const fn with_max_vars(self, num_vars: usize) -> Option<Self> {
        if num_vars > u8::MAX as usize {
            return None;
        }
        Some(Self {
            max_vars: Some(num_vars as u8),
            ..self
        })
    }
}

/// The bit of [`ChainConfig::fold_word`] that says
/// [`WhirRounds::caps_by_queries`], beside [`FOLD_WORD_WHIR`]: no other word
/// sets bit 32 (the round form's fields sit at 16..=31 and 40..=43,
/// [`FOLD_WORD_FINAL`]'s `v` at 36..=39).
pub const FOLD_WORD_WHIR_CAPS_BY_Q: u64 = 1 << 32;

/// `⌈log2(openings)⌉`: the tallest cap `openings` openings of one tree pay
/// for ([`WhirRounds::caps_by_queries`]). `0` for one opening or none.
pub fn cap_paid_by(openings: usize) -> usize {
    if openings <= 1 {
        0
    } else {
        (usize::BITS - (openings - 1).leading_zeros()) as usize
    }
}

/// The bit of [`ChainConfig::fold_word`] that says [`RoundForm::Whir`], always
/// beside [`FOLD_WORD_TAG`]: the shrink in bits 40..=42, the security target
/// in 24..=31 and the union's round count in 16..=23. No other word sets
/// them: a `First` word's fields sit at bits 52+, 48 and the low nibble,
/// [`FOLD_WORD_INDEXED`] is bit 47, [`FOLD_WORD_COSET`] 46,
/// [`FOLD_WORD_ONE_TREE`] 45 and [`FOLD_WORD_FINAL`] 44 with its `v` in
/// 36..=39.
pub const FOLD_WORD_WHIR: u64 = 1 << 43;

/// Refuses a config with no round form ([`RoundForm::Unset`]), and a
/// [`RoundForm::Whir`] config whose query target does not give its
/// own round-0 count: the target is then not the one the config was sized
/// for, and the later rounds' counts would answer to another. Called before a
/// chain is proved and before a proof is read.
pub fn check_round_form(config: &ChainConfig) -> Result<(), Error> {
    match config.format.rounds {
        RoundForm::Unset => Err(Error::RoundFormUnset),
        RoundForm::Whir(w) => {
            let derived = crate::query_count::num_queries(
                config.log_blowup,
                w.union_rounds(),
                w.security_bits(),
                config.grind.query,
            );
            if derived == config.num_queries {
                Ok(())
            } else {
                Err(Error::RoundFormTarget {
                    expected: derived,
                    got: config.num_queries,
                })
            }
        }
    }
}

/// Refuses a chain of `num_vars` variables under a [`RoundForm::Whir`] config
/// whose union bound is smaller than the chain's round count: every round's
/// count is charged `union_rounds` rounds, and a chain with more would be
/// charged too few. Then refuses a chain taller than the height the counts
/// were derived for ([`WhirRounds::max_vars`]), which the round count alone
/// does not hold. Called beside [`check_round_form`], with the chain's own
/// variables, before it is proved and before its proof is read.
pub fn check_round_form_union(config: &ChainConfig, num_vars: usize) -> Result<(), Error> {
    match config.format.rounds {
        RoundForm::Unset => Err(Error::RoundFormUnset),
        RoundForm::Whir(w) => {
            let rounds = config.rounds(num_vars);
            if rounds > w.union_rounds() {
                return Err(Error::RoundFormUnion {
                    rounds,
                    union: w.union_rounds(),
                });
            }
            match w.max_vars() {
                Some(max) if num_vars > max => Err(Error::RoundFormHeight { num_vars, max }),
                _ => Ok(()),
            }
        }
    }
}

/// Test only: faults a round-form test switches on, one at a time, to show
/// that each piece of the round form is load-bearing: under a verifier fault
/// an honest proof is refused, and under [`Fault::DropShiftClaims`] (both
/// sides) a forged evaluation is accepted. Thread-local, so a test that sets
/// one moves no other test's prover or verifier.
#[cfg(test)]
pub(crate) mod round_form_faults {
    /// Which piece of the round form is broken.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Fault {
        #[default]
        None,
        /// Prover and verifier both leave the shift claims out: no weight
        /// term, no claim term. The protocol stays complete; only the check
        /// of the successor against the folds is gone.
        DropShiftClaims,
        /// The verifier takes a query's point in the round's own domain
        /// rather than the folded one.
        ShiftPointUnfolded,
        /// The verifier evaluates a shift claim at `pow(y)` with its last
        /// coordinate one squaring short (`y^(2^(n−2))` where
        /// `y^(2^(n−1))` belongs).
        ShiftPointOneSquaringShort,
        /// The verifier weights every shift claim with `γ` itself.
        ReuseGammaPower,
        /// The verifier adds the shift claims to the claim but leaves their
        /// `eq` out of the final weight.
        ShiftClaimsNotInWeight,
        /// The verifier leaves the out-of-domain claims out of the final
        /// weight.
        OodNotInWeight,
        /// The verifier takes a round's query count from the proof's
        /// openings.
        QueriesFromProof,
        /// The prover queries one position fewer than `Q_r` at every round
        /// after round 0 (a cheating prover).
        ProverQueriesShort,
        /// The verifier draws a round's positions before it absorbs the
        /// successor's root.
        PositionsBeforeSuccessor,
        /// The config derives a later round's rate as if its domain had not
        /// shrunk at all (`lb_r = lb + Σ k_i`): the rate overstated, the
        /// later rounds' counts too few.
        RateIgnoresShrink,
        /// The config takes each tree's cap from the policy alone, as if
        /// caps by Q were off.
        CapsIgnoreQueries,
        /// The prover hands a nonce that fails its proof of work at every
        /// out-of-domain grind of a round that commits a successor under the
        /// round form (a cheating prover that skips the work).
        SpoilRoundFormOodNonces,
        /// The same at every query grind of such a round.
        SpoilRoundFormQueryNonces,
        /// The verifier absorbs a round-form round's out-of-domain and query
        /// nonces without checking their proof of work.
        RoundFormNonceUnchecked,
        /// The verifier checks a round's out-of-domain point against the
        /// folded domain instead of the successor's (a smaller subgroup).
        OodAgainstFoldedDomain,
    }

    std::thread_local! {
        static FAULT: std::cell::Cell<Fault> = const { std::cell::Cell::new(Fault::None) };
    }

    pub(crate) fn get() -> Fault {
        FAULT.with(std::cell::Cell::get)
    }

    /// Runs `f` under `fault`, restoring the previous one after.
    pub(crate) fn with<R>(fault: Fault, f: impl FnOnce() -> R) -> R {
        struct Restore(Fault);
        impl Drop for Restore {
            fn drop(&mut self) {
                FAULT.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(FAULT.with(|c| c.replace(fault)));
        f()
    }
}

/// Whether the test-only round-form fault `fault` is on (never outside a
/// test build).
#[inline]
fn round_form_fault(fault: RoundFormFault) -> bool {
    #[cfg(test)]
    {
        round_form_faults::get() == fault
    }
    #[cfg(not(test))]
    {
        let _ = fault;
        false
    }
}

#[cfg(test)]
use round_form_faults::Fault as RoundFormFault;

/// Outside a test build no fault exists: the one value `round_form_fault`
/// takes and never matches.
#[cfg(not(test))]
#[derive(Clone, Copy)]
enum RoundFormFault {
    DropShiftClaims,
    ShiftPointUnfolded,
    ShiftPointOneSquaringShort,
    ReuseGammaPower,
    ShiftClaimsNotInWeight,
    OodNotInWeight,
    QueriesFromProof,
    ProverQueriesShort,
    PositionsBeforeSuccessor,
    RateIgnoresShrink,
    CapsIgnoreQueries,
    SpoilRoundFormOodNonces,
    SpoilRoundFormQueryNonces,
    RoundFormNonceUnchecked,
    OodAgainstFoldedDomain,
}

/// See [`WHIR_CAP_IMPLEMENTED`]. W2 is in: the host chain, the statement word,
/// `agrees_with`, the production config, the GPU parity at k = 6 and the
/// in-guest gates at k = 5 and 6.
pub const WHIR_FOLDS_IMPLEMENTED: bool = true;

/// A first-round fold, `1 ..= MAX_FOLD`. Constructed only through
/// [`FirstFold::new`], so a fold of 0 or wider than the tested stack is not a
/// value a config can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FirstFold(u8);

impl FirstFold {
    /// `None` outside `1..=MAX_FOLD`.
    pub const fn new(k: usize) -> Option<Self> {
        if k >= 1 && k <= MAX_FOLD {
            Some(Self(k as u8))
        } else {
            None
        }
    }

    pub const fn get(self) -> usize {
        self.0 as usize
    }
}

/// The top bit of a non-uniform [`ChainConfig::fold_word`]. A uniform word is
/// `log_folding`, far below it, so no non-default word equals a default one.
pub const FOLD_WORD_TAG: u64 = 1 << 63;

/// The bit of [`ChainConfig::fold_word`] that says [`GroupFold::Indexed`],
/// always beside [`FOLD_WORD_TAG`]. No other word sets it: a `First` word's
/// fields sit at bits 52+, 48 and the low nibble.
pub const FOLD_WORD_INDEXED: u64 = 1 << 47;

/// The bit of [`ChainConfig::fold_word`] that says [`LeafOrder::Coset`],
/// always beside [`FOLD_WORD_TAG`]. No other word sets it: a `First` word's
/// fields sit at bits 52+, 48 and the low nibble, and [`FOLD_WORD_INDEXED`]
/// is bit 47.
pub const FOLD_WORD_COSET: u64 = 1 << 46;

/// The bit of [`ChainConfig::fold_word`] that says [`Round0Trees::One`],
/// always beside [`FOLD_WORD_TAG`] and [`FOLD_WORD_INDEXED`]. No other word
/// sets it: a `First` word's fields sit at bits 52+, 48 and the low nibble,
/// [`FOLD_WORD_INDEXED`] is bit 47 and [`FOLD_WORD_COSET`] bit 46.
pub const FOLD_WORD_ONE_TREE: u64 = 1 << 45;

/// How many round-0 trees a grouped run commits.
///
/// [`Each`](Self::Each) is today's: one tree a stacked polynomial, each opened
/// at the run's one position set. [`One`](Self::One) commits a run of `P' ≥ 2`
/// polynomials as ONE tree whose leaf at block `j` hashes the run's `P'`
/// blocks `j`, laid end to end, under a tag that carries the block count
/// (the prefix of `crypto::merkle_tree::backends::blake3_joint`); a query opens one
/// leaf and one path. A run of one polynomial keeps its own tree either way.
///
/// ★ A FORMAT VALUE, NOT A HINT. A verifier-side constant like the rest of
/// [`ChainFormat`], bound into the statement through
/// [`ChainConfig::fold_word`] ([`FOLD_WORD_ONE_TREE`]), never read from a
/// proof. It needs [`GroupFold::Indexed`] and 7-round BLAKE3
/// trees ([`check_round0_trees`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Round0Trees {
    /// One round-0 tree a polynomial. Today's format.
    #[default]
    Each,
    /// One round-0 tree a run of `P' ≥ 2` polynomials.
    One,
}

/// Refuses a [`Round0Trees::One`] format that has no joint tree to build: one
/// that does not group its polynomials ([`GroupFold::Indexed`]). Called before
/// a round-0 tree is built and before a proof is read.
pub fn check_round0_trees(format: &ChainFormat) -> Result<(), Error> {
    match format.round0 {
        Round0Trees::Each => Ok(()),
        Round0Trees::One if format.group == GroupFold::Indexed => Ok(()),
        Round0Trees::One => Err(Error::JointTreeUnsupported {
            group: format.group,
        }),
    }
}

/// How a stack's polynomials are opened.
///
/// [`PerPoly`](Self::PerPoly) is today's: one chain per stacked polynomial.
/// [`Indexed`](Self::Indexed) cuts them into consecutive runs of at most
/// [`MAX_INDEX_POLYS`] (`stacked_eval::index_chains`) and opens a run of
/// `P' ≥ 2` with ONE chain at `n + m` variables, `m = ⌈log2 P'⌉`
/// ([`index_vars`]):
/// - round 0 runs `k0 + m` sumcheck rounds, the `m` index challenges `ρ` LAST;
/// - it opens the run's `P'` round-0 trees at ONE position set, combines each
///   query's blocks as `Σ_p eq(ρ, p)·block_p` ([`eq_index`]) and folds that as
///   today's `2^k0` block;
/// - rounds ≥ 1 are today's chain on the one successor.
///
/// A run of one polynomial is today's chain exactly. The chain is today's at
/// `n + m` variables restricted to round-0 words whose absent slots are zero
/// (the absent slots add nothing), which needs `m ≤ 2` and `n + m + log_blowup`
/// within the field's two-adicity ([`check_index_domain`]).
///
/// ★ A FORMAT VALUE, NOT A HINT. A verifier-side constant like the rest of
/// [`ChainFormat`], bound into the statement through [`ChainConfig::fold_word`]
/// ([`FOLD_WORD_INDEXED`]), and never read from a proof.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GroupFold {
    /// One chain per stacked polynomial. Today's format.
    #[default]
    PerPoly,
    /// One chain per run of at most [`MAX_INDEX_POLYS`] polynomials.
    Indexed,
}

/// The most index variables a grouped chain binds. The per-round soundness
/// calculation covers up to this width. The virtual domain must also fit the
/// field's two-adicity.
pub const MAX_INDEX_VARS: usize = 2;

/// The most polynomials one grouped chain opens: `2^MAX_INDEX_VARS`.
pub const MAX_INDEX_POLYS: usize = 1 << MAX_INDEX_VARS;

/// `m = ⌈log2 P'⌉`: the index variables a chain over `polys` polynomials
/// binds. 0 for one polynomial, which is today's chain.
pub const fn index_vars(polys: usize) -> usize {
    polys.next_power_of_two().trailing_zeros() as usize
}

/// `eq(ρ, p)`, with `ρ_0` against the MOST significant of `p`'s `ρ.len()`
/// bits: index variable `y_0` is the high bit of the slot, as the index rounds
/// bind it (the run's tables concatenated in slot order, variable 0 the
/// highest).
///
/// ★ THE ONE CONVENTION. The prover's factors after the index rounds, its
/// round-0 successor, the verifier's combine and the verifier's weight all
/// read it, so they cannot disagree.
pub fn eq_index<E: IsField>(rho: &[FieldElement<E>], p: usize) -> FieldElement<E> {
    let m = rho.len();
    rho.iter()
        .enumerate()
        .fold(FieldElement::<E>::one(), |acc, (i, r)| {
            if (p >> (m - 1 - i)) & 1 == 1 {
                acc * r
            } else {
                acc * (FieldElement::<E>::one() - r)
            }
        })
}

/// Refuses an index width whose virtual chain has no domain: the
/// `H_{n+m+lb}` exists only when `n + m + log_blowup ≤` the field's two-adicity.
/// A verifier constant check, run before anything is read.
pub fn check_index_domain(
    num_vars: usize,
    index_vars: usize,
    log_blowup: usize,
    two_adicity: usize,
) -> Result<(), Error> {
    if num_vars + index_vars + log_blowup > two_adicity {
        return Err(Error::GroupedShape(GroupedShape::IndexDomain {
            num_vars,
            index_vars,
            log_blowup,
            two_adicity,
        }));
    }
    Ok(())
}

/// The shape a grouped opening must have, refused by name before any block is
/// indexed or zipped. A lenient count would let a prover
/// choose, after the positions are drawn, whether a slot reads its committed
/// block or nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupedShape {
    /// A stacked proof's chain count is not the derived split's.
    ChainCount { expected: usize, got: usize },
    /// A chain asked to open no polynomial, or more than [`MAX_INDEX_POLYS`].
    RunWidth { polys: usize },
    /// The virtual chain's domain does not exist ([`check_index_domain`]).
    IndexDomain {
        num_vars: usize,
        index_vars: usize,
        log_blowup: usize,
        two_adicity: usize,
    },
    /// Round 0 of a grouped chain carries other than `k0 + m` messages.
    Round0Messages { expected: usize, got: usize },
    /// A round's openings are the grouped variant where they must not be, or
    /// not it where they must be: round 0 of a chain over `P' ≥ 2` and nowhere
    /// else.
    Variant { round: usize },
    /// Other than `Q` queries.
    Queries { expected: usize, got: usize },
    /// A query carries other than one block per round-0 tree.
    BlocksPerQuery {
        query: usize,
        expected: usize,
        got: usize,
    },
    /// A block of other than `2^k0` values.
    BlockWidth {
        query: usize,
        tree: usize,
        expected: usize,
        got: usize,
    },
    /// Other than one successor block a query (none on a final round).
    SuccessorBlocks { expected: usize, got: usize },
}

impl ChainConfig {
    /// Parameters for a security target, in the **Johnson-bound regime**:
    /// `proximity = 1 − √rate − 1/300`, so each query buys `−log2(1 − proximity)` bits. Grinding on the query phase
    /// is subtracted from what the queries have to buy.
    ///
    /// Every round is spot-checked independently, so their errors add: the
    /// target carries `log2(rounds)` of margin on top (a union bound).
    ///
    /// **What this is not.** WHIR's own analysis is per-round and gets to use
    /// the out-of-domain point, which this ignores entirely. So it is a
    /// conservative count — read it as "no weaker than a plain FRI query count at
    /// the same rate and grinding" — and **not** a soundness proof
    /// about this protocol. Doing that analysis is what would let the query
    /// count come down.
    pub fn with_security(
        log_blowup: usize,
        log_folding: usize,
        num_vars: usize,
        security_bits: u8,
        grind: GrindBits,
    ) -> Self {
        Self::with_security_folds(
            log_blowup,
            log_folding,
            WhirFolds::Uniform,
            num_vars,
            security_bits,
            grind,
        )
    }

    /// [`with_security`](Self::with_security) under a fold schedule.
    ///
    /// ★ THE ONE Q RULE. The query count is one number for every chain the
    /// config serves, so the union bound is charged the WORST round count any
    /// chain of at most `num_vars` variables has under `folds`. For `Uniform`
    /// that is `ceil(num_vars / log_folding)` — today's count, exactly — and a
    /// first fold `k0 >= log_folding` never has more rounds than that at any
    /// height, so it never raises Q (`first5`/`first6` keep 112 at 25).
    ///
    /// The rate is `2^-log_blowup` in every round whatever the schedule (the
    /// domain loses `k_r` bits as the message loses `k_r` variables), so the
    /// per-query bits do not move; only `rounds` does. The disclaimer on
    /// [`with_security`](Self::with_security) applies unchanged.
    pub fn with_security_folds(
        log_blowup: usize,
        log_folding: usize,
        folds: WhirFolds,
        num_vars: usize,
        security_bits: u8,
        grind: GrindBits,
    ) -> Self {
        let mut config = Self {
            log_blowup,
            log_folding,
            num_queries: 0,
            grind,
            format: ChainFormat {
                folds,
                ..ChainFormat::DEFAULT
            },
        };
        let rounds = (1..=num_vars)
            .map(|m| config.rounds(m))
            .max()
            .unwrap_or(0)
            .max(1);
        // ★ Integers, not `f64`. The arithmetic and its provenance are in
        // [`crate::query_count`]; what matters here is that the count a
        // verifier has to reproduce no longer needs floating point to
        // reproduce it, and that the answers did not move — the legacy
        // posture's 110 / 112 / 113 and the shipped default's 229 are pinned
        // in `query_count`.
        config.num_queries =
            crate::query_count::num_queries(log_blowup, rounds, security_bits, grind.query);
        // The round form over the same target and union, so `check_round_form`
        // holds by construction; a caller after another shrink restamps it.
        config
            .with_whir_rounds(DEFAULT_SHRINK, security_bits, num_vars)
            .unwrap_or(config)
    }

    /// Rounds a chain of `num_vars` variables runs: `schedule(num_vars).len()`.
    pub fn rounds(&self, num_vars: usize) -> usize {
        self.schedule(num_vars).len()
    }

    /// The statement's fold word: what the three host absorbs and the LFM's
    /// `push_config` write where they wrote `log_folding`.
    ///
    /// - `Uniform` → `log_folding`: `4u64` at the default, today's bytes.
    /// - `First(k0)` → `FOLD_WORD_TAG | log_folding << 52 | 1 << 48 | k0`:
    ///   a prefix encoding with a one-entry prefix (tail
    ///   `log_folding`, length 1, the fold in the low nibble).
    ///
    /// - [`GroupFold::Indexed`] → either word above with [`FOLD_WORD_TAG`] and
    ///   [`FOLD_WORD_INDEXED`] set, so a grouped statement shares no word with
    ///   a per-polynomial one under any fold schedule.
    /// - [`LeafOrder::Coset`] → any word above with [`FOLD_WORD_TAG`] and
    ///   [`FOLD_WORD_COSET`] set: the round-0 trees' roots and paths follow the
    ///   order, so a statement under one order shares no word with the other.
    /// - [`Round0Trees::One`] → any word above with [`FOLD_WORD_TAG`] and
    ///   [`FOLD_WORD_ONE_TREE`] set: a joint run's root and paths are another
    ///   tree's, so a statement with one tree a run shares no word with one
    ///   tree a polynomial.
    /// - [`RoundForm::Whir`] → any word above with [`FOLD_WORD_TAG`] and
    ///   [`FOLD_WORD_WHIR`] set, its shrink, security target and union round
    ///   count beside it: every round's domain and query count follow from
    ///   them, so a statement under one round form shares no word with
    ///   another. [`RoundForm::Unset`] sets none of these bits.
    ///
    /// Every chain's schedule is a function of this word and its own
    /// `num_vars`, which the statement already binds, so binding the word
    /// binds every schedule — including the heights where two policies give
    /// the same schedule (`first6` and `uniform4` at `num_vars <= 4`), where
    /// only the word tells the proofs apart.
    pub fn fold_word(&self) -> u64 {
        let word = match self.format.folds {
            WhirFolds::Uniform => self.log_folding as u64,
            WhirFolds::First(k0) => {
                FOLD_WORD_TAG
                    | ((self.log_folding as u64 & 0x7ff) << 52)
                    | (1 << 48)
                    | k0.get() as u64
            }
        };
        let word = match self.format.group {
            GroupFold::PerPoly => word,
            GroupFold::Indexed => word | FOLD_WORD_TAG | FOLD_WORD_INDEXED,
        };
        let word = match self.format.round0 {
            Round0Trees::Each => word,
            Round0Trees::One => word | FOLD_WORD_TAG | FOLD_WORD_ONE_TREE,
        };
        let word = match self.format.final_poly {
            FinalPoly::Off => word,
            FinalPoly::Vars(v) => {
                word | FOLD_WORD_TAG | FOLD_WORD_FINAL | ((u64::from(v) & 0xf) << 36)
            }
        };
        let word = match self.format.rounds {
            RoundForm::Unset => word,
            RoundForm::Whir(w) => {
                word | FOLD_WORD_TAG
                    | FOLD_WORD_WHIR
                    | ((w.shrink() as u64 & 0x7) << 40)
                    | (u64::from(w.security_bits()) << 24)
                    | ((w.union_rounds() as u64 & 0xff) << 16)
                    | if w.caps_by_queries() {
                        FOLD_WORD_WHIR_CAPS_BY_Q
                    } else {
                        0
                    }
            }
        };
        match self.format.leaves {
            LeafOrder::Natural => word,
            LeafOrder::Coset => word | FOLD_WORD_TAG | FOLD_WORD_COSET,
        }
    }

    /// The sumcheck messages each round of a chain over `num_vars`-variable
    /// polynomials carries when it binds `index_vars` index variables:
    /// [`schedule`](Self::schedule) with round 0 widened by them.
    ///
    /// ★ (k0, m, tail), NEVER `schedule(n + m)`. The blocks
    /// round 0 opens are still `2^k0` wide — the index is folded by combining
    /// the trees' blocks, not by a wider block — so the folds, the trees, their
    /// caps, the round count and with it Q are the per-polynomial chain's.
    /// `schedule(n + m)` would fold index variables in round 1, another
    /// protocol; `First(k0 + m)` would open blocks no tree has.
    pub fn index_schedule(&self, num_vars: usize, index_vars: usize) -> Vec<usize> {
        let mut messages = self.schedule(num_vars);
        if let Some(first) = messages.first_mut() {
            *first += index_vars;
        }
        messages
    }

    /// The Merkle cap height of each of the chain's `R` commitment trees, tree
    /// `t` being the one round `t` opens as its current codeword (W1).
    ///
    /// Tree `t` has depth `D_t − k_t` (its leaves are round `t`'s domain
    /// folded by that round's `k`) and is opened `Q` times when `t = 0` (round
    /// 0's current openings) and `2Q` times after (round `t − 1`'s successor
    /// openings and round `t`'s current ones, the last tree included). The
    /// height is [`CapPolicy::height`] of those two public numbers, so the
    /// prover, the host verifier and the in-guest emitter derive the same
    /// heights from the config alone. All zero at the default.
    pub fn tree_caps(&self, num_vars: usize) -> Vec<usize> {
        let policy = self.format.cap;
        if let RoundForm::Whir(w) = self.format.rounds {
            // Each tree is opened by its own round alone, `Q_t` times, and
            // has depth `D_t − k_t` over its round's own domain; under caps
            // by Q no taller than those openings pay for.
            let by_queries =
                w.caps_by_queries() && !round_form_fault(RoundFormFault::CapsIgnoreQueries);
            let queries = self.round_queries(num_vars);
            return self
                .round_domain_logs(num_vars)
                .iter()
                .zip(self.schedule(num_vars))
                .zip(queries)
                .map(|((&domain_log, k), openings)| {
                    let c = policy.height(openings, domain_log - k);
                    if by_queries {
                        c.min(cap_paid_by(openings))
                    } else {
                        c
                    }
                })
                .collect();
        }
        let mut domain_log = num_vars + self.log_blowup;
        self.schedule(num_vars)
            .iter()
            .enumerate()
            .map(|(t, &k)| {
                domain_log -= k;
                let openings = if t == 0 {
                    self.num_queries
                } else {
                    2 * self.num_queries
                };
                policy.height(openings, domain_log)
            })
            .collect()
    }

    /// `log2` of how much round `r`'s domain shrinks from round `r` to round
    /// `r + 1`, for a round folding `k` variables: `min(shrink, k)` (the
    /// successor is the bound message encoded on a domain at least as big as
    /// the fold's: the rate never falls); `k` with no round form stamped.
    pub fn shrink_of(&self, k: usize) -> usize {
        match self.format.rounds {
            RoundForm::Unset => k,
            RoundForm::Whir(w) => w.shrink().min(k),
        }
    }

    /// `log2` of each round's domain size for a chain over `num_vars`
    /// variables (a polynomial's, without an index): `D_0 = num_vars +
    /// log_blowup`, then `D_{r+1} = D_r − shrink_of(k_r)`.
    pub fn round_domain_logs(&self, num_vars: usize) -> Vec<usize> {
        let mut d = num_vars + self.log_blowup;
        self.schedule(num_vars)
            .iter()
            .map(|&k| {
                let here = d;
                d -= self.shrink_of(k);
                here
            })
            .collect()
    }

    /// `log2` of each round's inverse rate: `lb_r = D_r − n_r`, `n_r` the
    /// variables round `r`'s message has left:
    /// `log_blowup + Σ_{i<r} (k_i − shrink_of(k_i))`.
    pub fn round_log_blowups(&self, num_vars: usize) -> Vec<usize> {
        let mut lb = self.log_blowup;
        self.schedule(num_vars)
            .iter()
            .map(|&k| {
                let here = lb;
                lb += if round_form_fault(RoundFormFault::RateIgnoresShrink) {
                    k
                } else {
                    k - self.shrink_of(k)
                };
                here
            })
            .collect()
    }

    /// ★ THE PER-ROUND Q RULE: how many positions each round of a chain over
    /// `num_vars` variables queries.
    ///
    /// Round 0 queries `num_queries` (which [`check_round_form`] holds to the
    /// target) and round `r ≥ 1` the count for its own rate under the same
    /// target: `query_count::num_queries(lb_r, union_rounds, security_bits,
    /// grind.query)`, `lb_r` from
    /// [`round_log_blowups`](Self::round_log_blowups). A round with no query
    /// (one after a final polynomial) is given a count all the same and opens
    /// nothing.
    pub fn round_queries(&self, num_vars: usize) -> Vec<usize> {
        match self.format.rounds {
            RoundForm::Unset => vec![self.num_queries; self.rounds(num_vars)],
            RoundForm::Whir(w) => self
                .round_log_blowups(num_vars)
                .iter()
                .enumerate()
                .map(|(r, &lb)| {
                    if r == 0 {
                        self.num_queries
                    } else {
                        crate::query_count::num_queries(
                            lb,
                            w.union_rounds(),
                            w.security_bits(),
                            self.grind.query,
                        )
                    }
                })
                .collect(),
        }
    }

    /// This config under the round form at `shrink`, its later rounds'
    /// counts derived for `security_bits` and the union over the rounds any
    /// chain of at most `num_vars` variables runs — the target
    /// [`with_security_folds`](Self::with_security_folds) sized
    /// [`num_queries`](Self::num_queries) for when given the same three. `None`
    /// for a shrink outside `1..=MAX_FOLD`.
    pub fn with_whir_rounds(
        self,
        shrink: usize,
        security_bits: u8,
        num_vars: usize,
    ) -> Option<Self> {
        let union = (1..=num_vars)
            .map(|m| self.rounds(m))
            .max()
            .unwrap_or(0)
            .max(1);
        let rounds = RoundForm::Whir(
            WhirRounds::new(shrink, security_bits, union)?.with_max_vars(num_vars)?,
        );
        Some(Self {
            format: ChainFormat {
                rounds,
                ..self.format
            },
            ..self
        })
    }

    /// Tests only: this config under the WHIR round form at an 8-bit test
    /// target over chains of at most `max_vars` variables, its round-0 count
    /// re-derived so [`check_round_form`] accepts it. Production code never
    /// calls it.
    pub fn with_test_round_form(self, max_vars: usize) -> Self {
        const TEST_BITS: u8 = 8;
        let union = (1..=max_vars)
            .map(|m| self.rounds(m))
            .max()
            .unwrap_or(0)
            .max(1);
        let config = Self {
            num_queries: crate::query_count::num_queries(
                self.log_blowup,
                union,
                TEST_BITS,
                self.grind.query,
            ),
            ..self
        };
        config
            .with_whir_rounds(DEFAULT_SHRINK, TEST_BITS, max_vars)
            .expect("the default shrink is in range")
    }

    /// This round-form config with each tree's cap held to its own query
    /// count ([`WhirRounds::caps_by_queries`]). `None` with no round form
    /// stamped.
    pub fn with_caps_by_queries(self) -> Option<Self> {
        match self.format.rounds {
            RoundForm::Unset => None,
            RoundForm::Whir(w) => Some(Self {
                format: ChainFormat {
                    rounds: RoundForm::Whir(w.with_caps_by_queries()),
                    ..self.format
                },
                ..self
            }),
        }
    }

    /// The final-polynomial round of a chain over `num_vars` variables under
    /// [`FinalPoly::Vars`]: `(r, rem)` for the first round `r ≥ 1`, short of
    /// the last, after which `rem ≤ v` variables remain. `None` under
    /// [`FinalPoly::Off`] and for a chain with no such round (today's chain
    /// then). One derivation for the prover and the verifier.
    pub fn final_round(&self, num_vars: usize) -> Option<(usize, usize)> {
        let FinalPoly::Vars(v) = self.format.final_poly else {
            return None;
        };
        let schedule = self.schedule(num_vars);
        let mut left = num_vars;
        for (r, &k) in schedule.iter().enumerate() {
            left -= k;
            if r >= 1 && r + 1 < schedule.len() && left <= usize::from(v) {
                return Some((r, left));
            }
        }
        None
    }

    /// Variables folded in each round: `log_folding` until the remainder.
    ///
    /// Under [`WhirFolds::First`] the first round takes `k0` (or everything,
    /// when there is less), and the rest is this same walk.
    pub fn schedule(&self, num_vars: usize) -> Vec<usize> {
        let step = self.log_folding.max(1);
        let mut left = num_vars;
        let mut out = Vec::new();
        if let WhirFolds::First(k0) = self.format.folds {
            let take = k0.get().min(left);
            if take > 0 {
                out.push(take);
                left -= take;
            }
        }
        while left > 0 {
            let take = step.min(left);
            out.push(take);
            left -= take;
        }
        out
    }
}

/// A round's proof-of-work nonces.
///
/// Zero where the config asks for no bits, and the out-of-domain one is unused
/// on the last round. Under [`NonceLayout::Spent`] those unspent fields are not
/// part of the format and must stay zero; see there.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[serde(bound = "")]
pub struct RoundNonces {
    pub folding: u64,
    pub ood: u64,
    pub query: u64,
}

/// The blocks one round opens.
///
/// Only the first round's current codeword is base-field; every later one has
/// already been folded with an extension challenge. The successor is always in
/// the extension.
///
/// ⚠ APPEND ONLY. A variant's serde index is its position, and rkyv lays the
/// enum out at its widest variant: [`BaseGrouped`](Self::BaseGrouped) is last
/// and, like the others, two `Vec`s, so neither encoding of a proof that does
/// not use it moves.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(
    not(feature = "blake2b-320"),
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub enum RoundOpenings<F: IsField, E: IsField> {
    Base(RoundProof<F, E>),
    Extension(RoundProof<E, E>),
    /// Round 0 of a [`GroupFold::Indexed`] chain over `P' ≥ 2` polynomials,
    /// and nowhere else: per query one base block per round-0 tree, then the
    /// successor block ([`GroupedRoundProof`]).
    BaseGrouped(GroupedRoundProof<F, E>),
    /// Round 0 of such a chain under [`Round0Trees::One`], and nowhere else:
    /// per query ONE leaf of the run's joint tree — every polynomial's block
    /// end to end — and its path, then the successor block.
    BaseJoint(RoundProof<F, E>),
}

/// One round of the chain.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(
    not(feature = "blake2b-320"),
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub struct ChainRound<F: IsField, E: IsField> {
    /// The sumcheck rounds this group consumed.
    pub sumcheck: Vec<SumcheckRoundProof<E>>,
    /// The successor's root. `None` on the last round, where the folded message
    /// is a constant and is sent instead.
    pub next_root: Option<Commitment>,
    /// The successor's value at the out-of-domain point. `None` on the last
    /// round: there is no successor left to be near a codeword.
    pub ood_value: Option<FieldElement<E>>,
    pub nonces: RoundNonces,
    pub openings: RoundOpenings<F, E>,
}

/// A chained proof that `Σ_x w(x)·f(x) = y`.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(
    not(feature = "blake2b-320"),
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub struct ChainProof<F: IsField, E: IsField> {
    pub rounds: Vec<ChainRound<F, E>>,
    /// The constant the codeword folds to — the prover's claim for `f(α)`.
    pub final_value: FieldElement<E>,
}

impl<F: IsField, E: IsField> ChainProof<F, E> {
    /// Codeword elements the openings carry. What chaining is for.
    pub fn opened_elements(&self) -> usize {
        self.rounds
            .iter()
            .map(|r| match &r.openings {
                RoundOpenings::Base(p) => block_size(&p.current) + block_size::<E>(&p.next),
                RoundOpenings::Extension(p) => {
                    block_size::<E>(&p.current) + block_size::<E>(&p.next)
                }
                RoundOpenings::BaseGrouped(p) => {
                    p.current.iter().map(|q| block_size(q)).sum::<usize>()
                        + block_size::<E>(&p.next)
                }
                RoundOpenings::BaseJoint(p) => block_size(&p.current) + block_size::<E>(&p.next),
            })
            .sum()
    }
}

fn block_size<V: IsField>(openings: &[crate::whir_commit::CosetOpening<V>]) -> usize {
    openings.iter().map(|c| c.values.len()).sum()
}

impl<F: IsField, E: IsField> RoundOpenings<F, E> {
    /// Every opening's path, in proof order.
    fn paths(&self) -> Vec<&Vec<Commitment>> {
        fn of<V: IsField>(
            openings: &[crate::whir_commit::CosetOpening<V>],
        ) -> impl Iterator<Item = &Vec<Commitment>> {
            openings.iter().map(|o| &o.proof.merkle_path)
        }
        match self {
            RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
                of(&p.current).chain(of(&p.next)).collect()
            }
            RoundOpenings::Extension(p) => of(&p.current).chain(of(&p.next)).collect(),
            RoundOpenings::BaseGrouped(p) => {
                (p.current.iter().flat_map(|row| of(row)).chain(of(&p.next))).collect()
            }
        }
    }

    /// [`paths`](Self::paths), to change.
    fn paths_mut(&mut self) -> Vec<&mut Vec<Commitment>> {
        fn of<V: IsField>(
            openings: &mut [crate::whir_commit::CosetOpening<V>],
        ) -> impl Iterator<Item = &mut Vec<Commitment>> {
            openings.iter_mut().map(|o| &mut o.proof.merkle_path)
        }
        match self {
            RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
                of(&mut p.current).chain(of(&mut p.next)).collect()
            }
            RoundOpenings::Extension(p) => of(&mut p.current).chain(of(&mut p.next)).collect(),
            RoundOpenings::BaseGrouped(p) => (p.current.iter_mut().flat_map(|row| of(row)))
                .chain(of(&mut p.next))
                .collect(),
        }
    }
}

impl<F: IsField, E: IsField> ChainProof<F, E> {
    /// The chain's frontiers under [`PathForm::Frontier`], end to end on its first opening's path.
    /// Refused when the chain opens nothing or another opening carries a path: one proof, one form.
    pub fn frontier(&self) -> Result<&[Commitment], Error> {
        let mut paths = self.rounds.iter().flat_map(|round| round.openings.paths());
        let nodes = paths
            .next()
            .ok_or(Error::FrontierShape("the chain opens no tree"))?;
        if paths.any(|path| !path.is_empty()) {
            return Err(Error::FrontierShape("an opening carries its own path"));
        }
        Ok(nodes)
    }

    /// Puts `nodes` where [`frontier`](Self::frontier) reads them, on a chain with no path yet.
    pub fn set_frontier(&mut self, nodes: Vec<Commitment>) -> Result<(), Error> {
        if !self.frontier()?.is_empty() {
            return Err(Error::FrontierShape("the chain has its frontier already"));
        }
        let first = (self.rounds.iter_mut())
            .flat_map(|round| round.openings.paths_mut())
            .next();
        *first.ok_or(Error::FrontierShape("the chain opens no tree"))? = nodes;
        Ok(())
    }

    /// Prover side: each tree's frontier, on its own first opening, moved to the chain's first in
    /// proof order.
    fn gather_frontier(&mut self) -> Result<(), Error> {
        let nodes = (self.rounds.iter_mut())
            .flat_map(|round| round.openings.paths_mut())
            .flat_map(std::mem::take)
            .collect();
        self.set_frontier(nodes)
    }
}

/// Commits `f`, blocked for the first round's fold.
///
/// The codeword stays in the base field: nothing extension-valued has touched
/// the trace yet, and this is the biggest allocation in the proof.
/// Commits one polynomial's codeword.
///
/// `transient` says whether this commitment has to promise the device room its
/// own commit and opening take — true when it stands alone, false when a
/// caller committing several has promised that turn once for all of them.
/// A polynomial to commit and open, which may not exist yet.
///
/// A stacked polynomial is its columns written at their offsets and zeros in
/// between. Assembling it here is a pass over every byte the device is about to
/// read anyway, so the parts are handed over as they are and whoever needs a
/// whole one builds it — which on the device path is nobody.
pub struct Stacked<'a, F: IsField> {
    /// `(column, offset in elements)`; a column's values are read on the host
    /// only by a host path ([`HostColumn`]).
    pub parts: Vec<(&'a dyn HostColumn<F>, usize)>,
    /// The same parts as `(index into the epoch's columns, offset)`, when the
    /// card already holds them — then the scatter is a copy at device
    /// bandwidth instead of the trace crossing the bus again.
    pub resident: Option<(&'a crate::gpu::ResidentColumns, Vec<(usize, usize)>)>,
    pub num_vars: usize,
}

impl<F: IsField + 'static> Stacked<'_, F> {
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// The polynomial itself, assembled here. Only the host paths ask — a
    /// device writes the parts where they go and never sees a whole one.
    pub fn assemble(&self) -> Result<Mle<F>, Error> {
        let mut buffer = vec![FieldElement::<F>::zero(); 1usize << self.num_vars];
        for (column, offset) in &self.parts {
            let column = column.host();
            buffer[*offset..*offset + column.len()].clone_from_slice(column.evals());
        }
        Mle::new(buffer)
    }
}

/// A whole polynomial is a stacked one of a single part at offset zero.
pub fn commit<F>(
    f: &Mle<F>,
    config: &ChainConfig,
    transient: bool,
) -> Result<(CodewordCommitment<F>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    commit_stacked(
        &Stacked {
            parts: vec![(f as &dyn HostColumn<F>, 0)],
            resident: None,
            num_vars: f.num_vars(),
        },
        config,
        transient,
    )
}

pub fn commit_stacked<F>(
    f: &Stacked<'_, F>,
    config: &ChainConfig,
    transient: bool,
) -> Result<(CodewordCommitment<F>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    let num_vars = f.num_vars();
    let schedule = config.schedule(num_vars);
    let first = schedule.first().copied().unwrap_or(0);
    let domain = Domain::<F>::new(num_vars + config.log_blowup)?;
    // On a device the codeword stays there: the chain folds it and opens a
    // handful of its values, and it is the biggest array the proof holds.
    let leaves = config.format.leaves;
    let attempt = match &f.resident {
        Some((store, parts)) => crate::gpu::commit_resident(
            store,
            parts,
            num_vars,
            config.log_blowup,
            first,
            transient,
            leaves,
        ),
        None => crate::gpu::commit_parts(
            &f.parts,
            num_vars,
            config.log_blowup,
            first,
            transient,
            leaves,
        ),
    };
    let commitment = match attempt {
        Some((codeword, nodes)) => {
            CodewordCommitment::from_device_in(codeword, nodes, first, leaves)?
        }
        // ⚠ COUNTED, because this arm is otherwise silent. The device declining
        // is not a slower path to the same place: the codeword is assembled,
        // lifted and encoded here, and the commitment then holds that codeword
        // AND its node array on the host until the proof ends. An epoch that
        // fills the card partway through lands here for every commit after,
        // and the only visible symptoms are host memory and a utilisation
        // figure — neither of which names the cause.
        None => {
            crate::gpu::note_host_fallback();
            let codeword = encode::<F, F>(&lift_coefficients(&f.assemble()?), &domain)?;
            match config.format.leaves {
                LeafOrder::Natural => CodewordCommitment::from_codeword(codeword, first)?,
                leaves => CodewordCommitment::from_codeword_on_host_in(codeword, first, leaves)?,
            }
        }
    };
    Ok((commitment, domain))
}

/// ONE round-0 tree over a grouped run's polynomials ([`Round0Trees::One`]),
/// in slot order: each encoded where [`commit_stacked`] would encode it, then
/// the joint leaves hashed over all of them in one launch on the card. When
/// the card declines any of it, every codeword is encoded and the leaves
/// hashed on the host (counted, as [`commit_stacked`]'s fallback).
pub fn commit_joint_stacked<F>(
    polys: &[Stacked<'_, F>],
    config: &ChainConfig,
    transient: bool,
) -> Result<(CodewordCommitment<F>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    commit_joint_stacked_for(polys, config, transient, false)
}

/// [`commit_joint_stacked`] for a run whose commitment is retired before it
/// is opened (`retired`): then, with [`crate::gpu::streamed_joint_leaves`]
/// on, the run is streamed into its leaves one codeword at a time and the
/// commitment keeps no codeword. A commitment that may be opened whole
/// (`retired` false) is never streamed.
pub(crate) fn commit_joint_stacked_for<F>(
    polys: &[Stacked<'_, F>],
    config: &ChainConfig,
    transient: bool,
    retired: bool,
) -> Result<(CodewordCommitment<F>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    check_round0_trees(&config.format)?;
    let Some(num_vars) = polys.first().map(Stacked::num_vars).filter(|&n| {
        (2..=MAX_INDEX_POLYS).contains(&polys.len()) && polys.iter().all(|f| f.num_vars() == n)
    }) else {
        return Err(Error::GroupedShape(GroupedShape::RunWidth {
            polys: polys.len(),
        }));
    };
    let first = config.schedule(num_vars).first().copied().unwrap_or(0);
    let domain = Domain::<F>::new(num_vars + config.log_blowup)?;
    let leaves = config.format.leaves;
    // `carried`: the promise of the streamed run's codeword before this one
    // (`crate::gpu::commit_joint_streamed`); none for a batched encode.
    let encode_one = |f: &Stacked<'_, F>, carried: Option<crate::gpu::CarriedRoom>| match &f
        .resident
    {
        Some((store, parts)) => crate::gpu::encode_resident(
            store,
            parts,
            num_vars,
            config.log_blowup,
            transient,
            carried,
        ),
        None => crate::gpu::encode_parts(&f.parts, num_vars, config.log_blowup, transient, carried),
    };
    // One codeword at a time into the joint leaves, when asked: the commit
    // holds one of the run's codewords, not all of them. The same tree; the
    // commitment keeps no codeword and is retired before it is opened. A card
    // that declines any of it commits as below.
    crate::gpu::note_joint_run(retired);
    if retired
        && crate::gpu::streamed_joint_leaves()
        && let Some((tree, root)) = crate::gpu::commit_joint_streamed_stacks(
            polys,
            num_vars,
            config.log_blowup,
            first,
            transient,
            leaves,
        )
    {
        let commitment = CodewordCommitment::from_device_joint_streamed(
            polys.len(),
            domain.size(),
            tree,
            root,
            first,
            leaves,
        )?;
        // Every codeword of the run went before its tree was built: what the
        // batched commit would have held until the group retires, as each
        // encode promised it (`transient`: its group's room refused, twice).
        crate::gpu::note_streamed_not_held(polys.len(), num_vars + config.log_blowup, transient);
        return Ok((commitment, domain));
    }
    let mut on_card = Vec::with_capacity(polys.len());
    for f in polys {
        let encoded = encode_one(f, None);
        match encoded {
            // One encode at a time: its coefficient buffer and scratch go
            // back to the pool before the next encode takes its own. A stream
            // that fails to finish is a card that declined.
            Some(codeword) => {
                if !codeword.synchronize() {
                    break;
                }
                crate::gpu::note_serial_encode_wait();
                on_card.push(codeword);
            }
            None => break,
        }
    }
    if on_card.len() == polys.len()
        && let Some((tree, root)) = crate::gpu::commit_joint(&on_card, first, leaves)
    {
        let commitment = CodewordCommitment::from_device_joint(on_card, tree, root, first, leaves)?;
        return Ok((commitment, domain));
    }
    drop(on_card);
    crate::gpu::note_host_fallback();
    let codewords = polys
        .iter()
        .map(|f| encode::<F, F>(&lift_coefficients(&f.assemble()?), &domain))
        .collect::<Result<Vec<_>, Error>>()?;
    let commitment = CodewordCommitment::from_codewords_on_host_joint(codewords, first, leaves)?;
    Ok((commitment, domain))
}

/// [`commit_stacked`] on the host, whatever a card would do: the codeword
/// encoded and every leaf hashed here. The same bytes as the card's commit
/// (the kernels are checked against these host functions); what a VERIFIER
/// derives a commitment of its own with, so no card kernel sits on its path.
pub fn commit_stacked_on_host<F>(
    f: &Stacked<'_, F>,
    config: &ChainConfig,
) -> Result<(CodewordCommitment<F>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    let num_vars = f.num_vars();
    let first = config.schedule(num_vars).first().copied().unwrap_or(0);
    let domain = Domain::<F>::new(num_vars + config.log_blowup)?;
    let codeword = encode::<F, F>(&lift_coefficients(&f.assemble()?), &domain)?;
    let commitment =
        CodewordCommitment::from_codeword_on_host_in(codeword, first, config.format.leaves)?;
    Ok((commitment, domain))
}

/// [`commit_joint_stacked`] on the host, whatever a card would do (see
/// [`commit_stacked_on_host`]).
pub fn commit_joint_stacked_on_host<F>(
    polys: &[Stacked<'_, F>],
    config: &ChainConfig,
) -> Result<(CodewordCommitment<F>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    check_round0_trees(&config.format)?;
    let Some(num_vars) = polys.first().map(Stacked::num_vars).filter(|&n| {
        (2..=MAX_INDEX_POLYS).contains(&polys.len()) && polys.iter().all(|f| f.num_vars() == n)
    }) else {
        return Err(Error::GroupedShape(GroupedShape::RunWidth {
            polys: polys.len(),
        }));
    };
    let first = config.schedule(num_vars).first().copied().unwrap_or(0);
    let domain = Domain::<F>::new(num_vars + config.log_blowup)?;
    let codewords = polys
        .iter()
        .map(|f| encode::<F, F>(&lift_coefficients(&f.assemble()?), &domain))
        .collect::<Result<Vec<_>, Error>>()?;
    let commitment =
        CodewordCommitment::from_codewords_on_host_joint(codewords, first, config.format.leaves)?;
    Ok((commitment, domain))
}

/// The codeword [`commit_stacked`] commits, with no tree: on the card when the
/// card would have committed it, on the host otherwise. What a retired
/// commitment is revived over (`stacked_eval::RetiredStack::revive`); the
/// values are the committed ones because the transform is the same one.
pub fn encode_stacked<F>(
    f: &Stacked<'_, F>,
    config: &ChainConfig,
    transient: bool,
) -> Result<Codeword<F>, Error>
where
    F: IsFFTField + IsPrimeField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    let num_vars = f.num_vars();
    let attempt = match &f.resident {
        Some((store, parts)) => {
            crate::gpu::encode_resident(store, parts, num_vars, config.log_blowup, transient, None)
        }
        None => crate::gpu::encode_parts(&f.parts, num_vars, config.log_blowup, transient, None),
    };
    match attempt {
        Some(codeword) => {
            // The transform is queued on the codeword's stream; the opening
            // needs it done, and a stopwatch around this call should see it.
            if !codeword.synchronize() {
                return Err(Error::DeviceFailed {
                    stage: "re-encoding a retired codeword",
                });
            }
            Ok(Codeword::Device(codeword))
        }
        None => {
            crate::gpu::note_host_fallback();
            let domain = Domain::<F>::new(num_vars + config.log_blowup)?;
            Ok(Codeword::Host(encode::<F, F>(
                &lift_coefficients(&f.assemble()?),
                &domain,
            )?))
        }
    }
}

/// The product of a chain's two tables, which is what its rounds evaluate —
/// and what sizes a device session's slot file.
pub(crate) fn opening_program<E: IsField + 'static>() -> Result<crate::program::Program<E>, Error> {
    let mut builder = crate::program::Builder::<E>::new();
    let weight = builder.var(0);
    let message = builder.var(1);
    let root = builder.mul(weight, message);
    builder.finish(root)
}

/// The two tables a chain's rounds fold: the weight it carries and the message
/// it is opening.
///
/// A group of rounds folds them, the group after that reads what is left, and
/// they are each the width of a stacked polynomial — so on a device they stay
/// there and only the round's few field elements cross the bus. The flow
/// around them is the same either way: this is the only thing that differs.
enum Factors<F: IsField + IsSubFieldOf<E>, E: IsField> {
    Host {
        weight: Mle<E>,
        message: Mle<E>,
        field: core::marker::PhantomData<F>,
    },
    Device(crate::gpu::OpeningFactors),
    /// Round 0 of a grouped chain, before it runs: each polynomial's
    /// `(weight, message)` tables, on the host. Its first [`rounds`]
    /// (Self::rounds) call runs them in lockstep, binds the index, and leaves
    /// one [`Host`](Self::Host) pair behind ([`lockstep_rounds`]).
    Lockstep {
        parts: Vec<(Mle<E>, Mle<E>)>,
        index_vars: usize,
    },
    /// The same on a card: each polynomial's opening there. Its first
    /// [`rounds`](Self::rounds) call runs them in lockstep, binds the index,
    /// and leaves one [`Device`](Self::Device) opening behind
    /// ([`crate::gpu::GroupedFactors::rounds`]) — the host's steps, so the
    /// host's messages and tables.
    DeviceLockstep {
        parts: crate::gpu::GroupedFactors,
        index_vars: usize,
        num_vars: usize,
    },
}

impl<F, E> Factors<F, E>
where
    F: IsField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<E>: Send + Sync,
{
    fn program() -> Result<crate::program::Program<E>, Error> {
        opening_program::<E>()
    }

    fn new(f: &Mle<F>, weight: Mle<E>) -> Result<Self, Error> {
        if let Some(device) = crate::gpu::open_on_device(f, &weight, &Self::program()?) {
            return Ok(Self::Device(device));
        }
        // The sumcheck's factors have to share a field, so the message is
        // lifted here. The codeword is not, which is where the size is.
        let message = Mle::new(
            f.evals()
                .iter()
                .map(|v| v.clone().to_extension::<E>())
                .collect(),
        )?;
        Ok(Self::Host {
            weight,
            message,
            field: core::marker::PhantomData,
        })
    }

    /// The same from a weight given as shares: on a device they are written
    /// straight into its buffer, and the host builds the table only if none
    /// takes them.
    ///
    /// `on_device` says whether the codeword being opened is on one. When it
    /// is, the host building the tables is a fallback and is counted
    /// ([`crate::gpu::open_host_fallbacks`]); when it is not, it is the path.
    ///
    /// `overlay`, a commit-time out-of-domain claim (`crate::commit_ood`), is
    /// added to the weight: by the host as a table, by a card from its rounds
    /// ([`crate::commit_ood::PendingOverlay`]).
    fn from_shares(
        f: &Stacked<'_, F>,
        shares: &[crate::stacked_eval::WeightShare<'_, E>],
        overlay: Option<&Overlay<'_, E>>,
        n_stack: usize,
        on_device: bool,
    ) -> Result<Self, Error> {
        if let Some(device) =
            crate::gpu::open_shared(f, shares, overlay, n_stack, &Self::program()?)
        {
            return Ok(Self::Device(device));
        }
        if on_device {
            crate::gpu::note_open_host_fallback(n_stack);
        }
        // Only here does a stacked polynomial have to exist on the host.
        Self::new(&f.assemble()?, host_weight(shares, overlay, n_stack)?)
    }

    fn num_vars(&self) -> usize {
        match self {
            Self::Host { message, .. } => message.num_vars(),
            Self::Device(device) => device.num_vars(),
            Self::Lockstep { parts, .. } => parts.first().map_or(0, |(_, f)| f.num_vars()),
            Self::DeviceLockstep { num_vars, .. } => *num_vars,
        }
    }

    /// One group of `rounds` rounds, leaving the factors folded on them.
    fn rounds<T: IsTranscript<E>>(
        &mut self,
        rounds: usize,
        transcript: &mut T,
    ) -> Result<sumcheck::RoundGroup<E>, Error> {
        match self {
            Self::Host {
                weight, message, ..
            } => {
                let polys = vec![
                    core::mem::replace(weight, Mle::new(vec![FieldElement::<E>::zero()])?),
                    core::mem::replace(message, Mle::new(vec![FieldElement::<E>::zero()])?),
                ];
                let mut poly = Composed::new(polys, product::<E>, 2)?;
                let out = sumcheck::prove_rounds(&mut poly, rounds, transcript)?;
                let mut parts = poly.into_polys();
                *message = parts.pop().expect("two factors");
                *weight = parts.pop().expect("two factors");
                Ok(out)
            }
            Self::Device(device) => {
                let (proofs, challenges, _) = device.rounds(rounds, 2, |evaluations| {
                    for value in evaluations {
                        transcript.append_field_element(value);
                    }
                    transcript.sample_field_element()
                })?;
                Ok((proofs, challenges))
            }
            Self::Lockstep { parts, index_vars } => {
                let index_vars = *index_vars;
                let (proofs, challenges, weight, message) =
                    lockstep_rounds(core::mem::take(parts), rounds, index_vars, None, transcript)?;
                *self = Self::Host {
                    weight,
                    message,
                    field: core::marker::PhantomData,
                };
                Ok((proofs, challenges))
            }
            Self::DeviceLockstep { .. } => {
                let Self::DeviceLockstep {
                    parts, index_vars, ..
                } = core::mem::replace(
                    self,
                    Self::Lockstep {
                        parts: Vec::new(),
                        index_vars: 0,
                    },
                )
                else {
                    return Err(Error::NoVariablesLeft);
                };
                let (proofs, challenges, combined) =
                    parts.rounds(rounds, index_vars, |evaluations| {
                        for value in evaluations {
                            transcript.append_field_element(value);
                        }
                        transcript.sample_field_element()
                    })?;
                *self = Self::Device(combined);
                Ok((proofs, challenges))
            }
        }
    }

    fn rounds_joint<T: IsTranscript<E>>(
        &mut self,
        rounds: usize,
        prefix: PrefixSlot<'_, F, E>,
        transcript: &mut T,
    ) -> Result<sumcheck::RoundGroup<E>, Error>
    where
        FieldElement<F>: Send + Sync,
    {
        match core::mem::replace(
            self,
            Self::Lockstep {
                parts: Vec::new(),
                index_vars: 0,
            },
        ) {
            Self::Lockstep { parts, index_vars } => {
                let fixed = DeferredSlot::new(prefix.delay, prefix.claim, |scale| {
                    let shares = scaled_prefix_shares(prefix.shares, scale);
                    let message = Mle::new(
                        prefix
                            .source
                            .assemble()?
                            .evals()
                            .iter()
                            .map(|v| v.clone().to_extension::<E>())
                            .collect(),
                    )?;
                    Ok((host_weight(&shares, None, prefix.source.num_vars)?, message))
                });
                let (proofs, challenges, weight, message) =
                    lockstep_rounds(parts, rounds, index_vars, Some(fixed), transcript)?;
                *self = Self::Host {
                    weight,
                    message,
                    field: core::marker::PhantomData,
                };
                Ok((proofs, challenges))
            }
            Self::DeviceLockstep {
                parts, index_vars, ..
            } => {
                let program = Self::program()?;
                let fixed = DeferredSlot::new(prefix.delay, prefix.claim, |scale| {
                    let shares = scaled_prefix_shares(prefix.shares, scale);
                    crate::gpu::open_shared(
                        prefix.source,
                        &shares,
                        None,
                        prefix.source.num_vars,
                        &program,
                    )
                    .ok_or(Error::DeviceFailed {
                        stage: "joint opening fixed slot",
                    })
                });
                let (proofs, challenges, combined) =
                    parts.rounds_with_prefix(rounds, index_vars, Some(fixed), |evaluations| {
                        for value in evaluations {
                            transcript.append_field_element(value);
                        }
                        transcript.sample_field_element()
                    })?;
                *self = Self::Device(combined);
                Ok((proofs, challenges))
            }
            _ => Err(Error::JointPrefix("expected grouped opening factors")),
        }
    }

    fn evaluate_message(&mut self, point: &[FieldElement<E>]) -> Result<FieldElement<E>, Error> {
        match self {
            Self::Host { message, .. } => message.evaluate(point),
            Self::Device(device) => device.evaluate_message(point),
            // Round 0's rounds turn lockstep factors into one pair before any
            // out-of-domain point exists.
            Self::Lockstep { .. } | Self::DeviceLockstep { .. } => Err(Error::NoVariablesLeft),
        }
    }

    /// Whether these factors live on the card (the only ones that encode).
    fn on_card(&self) -> bool {
        matches!(self, Self::Device(_))
    }

    /// The message these rounds bound, when the host holds it.
    fn host_message(&self) -> Option<&Mle<E>> {
        match self {
            Self::Host { message, .. } => Some(message),
            _ => None,
        }
    }

    /// The message these rounds bound, read back from a card in one copy;
    /// `None` when these factors are not on one.
    fn device_message(&mut self) -> Result<Option<Mle<E>>, Error> {
        match self {
            Self::Device(device) => Ok(Some(Mle::new(device.message_to_host::<E>()?)?)),
            _ => Ok(None),
        }
    }

    /// The successor a `levels`-level fold of `codeword` would make, encoded
    /// from the message these rounds bound — on a device, when the factors and
    /// the codeword are both there, unless `gpu::encode_successor_in_effect` off.
    /// `None` is the fold's turn.
    fn encode_successor<C: IsField>(
        &mut self,
        codeword: &Codeword<C>,
        levels: usize,
    ) -> Option<Codeword<E>> {
        match (self, codeword) {
            (Self::Device(device), Codeword::Device(held)) => {
                device.encode_successor(held, levels).map(Codeword::Device)
            }
            (Self::Device(device), Codeword::Source(held)) => device
                .encode_successor_from(held.source(), levels)
                .map(Codeword::Device),
            _ => None,
        }
    }

    /// `weight += gamma·eq(point, ·)`, the weight the next group carries.
    fn add_scaled_eq(
        &mut self,
        point: &[FieldElement<E>],
        gamma: &FieldElement<E>,
    ) -> Result<(), Error> {
        match self {
            Self::Host { weight, .. } => {
                *weight = batch_weight(weight, &eq_mle(point)?, gamma)?;
                Ok(())
            }
            Self::Device(device) => device.add_scaled_eq(point, gamma),
            Self::Lockstep { .. } | Self::DeviceLockstep { .. } => Err(Error::NoVariablesLeft),
        }
    }

    /// The round form's successor ([`RoundForm::Whir`]): the message these
    /// rounds bound, encoded on `codeword`'s domain squared `levels` times —
    /// on the card when the factors and the codeword are both there, whatever
    /// `gpu::encode_successor_in_effect` says (the fold is no alternative: it
    /// lands on another domain). `None` sends the caller to the host encode.
    fn encode_successor_always<C: IsField>(
        &mut self,
        codeword: &Codeword<C>,
        levels: usize,
    ) -> Option<Codeword<E>> {
        match (self, codeword) {
            (Self::Device(device), Codeword::Device(held)) => device
                .encode_successor_always(held, levels)
                .map(Codeword::Device),
            (Self::Device(device), Codeword::Source(held)) => device
                .encode_successor_from_always(held.source(), levels)
                .map(Codeword::Device),
            _ => None,
        }
    }

    /// `weight += Σ_j scales[j]·eq(points[j], ·)`: the round form's shift
    /// claims entering the weight the next group carries, all at once — on
    /// the host one pass over the weight ([`crate::eq::add_eq_sum`]), on a
    /// card one batched kernel over each point's two half tables.
    fn add_shift_claims(
        &mut self,
        points: &[Vec<FieldElement<E>>],
        scales: &[FieldElement<E>],
    ) -> Result<(), Error> {
        match self {
            Self::Host { weight, .. } => {
                let mut table =
                    core::mem::replace(weight, Mle::new(vec![FieldElement::<E>::zero()])?)
                        .evals()
                        .to_vec();
                crate::eq::add_eq_sum(&mut table, points, scales)?;
                *weight = Mle::new(table)?;
                Ok(())
            }
            Self::Device(device) => device.add_shift_claims(points, scales),
            Self::Lockstep { .. } | Self::DeviceLockstep { .. } => Err(Error::NoVariablesLeft),
        }
    }
}

/// ★ The round form's successor ([`RoundForm::Whir`]): the message `factors`
/// bound in round `r`, encoded on `domain` (round `r`'s) squared `levels =
/// shrink_of(k_r)` times. On the card when it takes it; on the host
/// otherwise, from the message the host holds or one read back off the card.
/// Never a fold: a fold lands on the domain squared `k_r` times. Returns the
/// successor and its domain.
fn encode_round_successor<F, E>(
    factors: &mut Factors<F, E>,
    current: &Current<'_, F, E>,
    domain: &Domain<F>,
    levels: usize,
) -> Result<(Codeword<E>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
{
    let mut successor_domain = domain.clone();
    for _ in 0..levels {
        successor_domain = successor_domain.squared()?;
    }
    let on_card = match current {
        Current::Base(held) | Current::Joint(held) => {
            factors.encode_successor_always(held.codeword(), levels)
        }
        Current::Grouped(held) => held
            .first()
            .and_then(|first| factors.encode_successor_always(first.codeword(), levels)),
        Current::JointPrefix(held) => factors.encode_successor_always(held[0].codeword(), levels),
        Current::Extension(held) => factors.encode_successor_always(held.codeword(), levels),
    };
    if let Some(encoded) = on_card {
        return Ok((encoded, successor_domain));
    }
    let card_declined = factors.on_card();
    let values = match factors.host_message() {
        Some(message) => encode::<F, E>(&lift_coefficients(message), &successor_domain)?,
        None => {
            let message = factors.device_message()?.ok_or(Error::DeviceFailed {
                stage: "the round form's successor message",
            })?;
            encode::<F, E>(&lift_coefficients(&message), &successor_domain)?
        }
    };
    crate::gpu::note_round_form_host_encode(card_declined, levels);
    Ok((Codeword::Host(values), successor_domain))
}

/// Round 0 of a grouped chain's sumcheck, on the host.
///
/// - `rounds` data rounds over the run's `P'` pairs IN LOCKSTEP: each round's
///   message is the sum of theirs and one challenge binds them all, since
///   `Σ_y W·F` over the slots is `Σ_p w_p·f_p`.
/// - Then the `m = index_vars` index rounds over the bound tables, laid out
///   slot by slot (`y` the high variables, absent slots zero): `ρ`.
///
/// Returns the `rounds + m` messages and challenges, and the pair the chain
/// carries on: `Σ_p eq(ρ, p)·(w_p, f_p)` at the data challenges, built with
/// [`eq_index`], the convention the verifier's combine and weight read. The
/// index rounds' own folded tables are that same pair when the conventions
/// agree, and are dropped; a disagreement would show as an honest proof that
/// does not verify.
#[allow(clippy::type_complexity)]
fn lockstep_rounds<E, T>(
    parts: Vec<(Mle<E>, Mle<E>)>,
    rounds: usize,
    index_vars: usize,
    mut prefix: Option<DeferredSlot<'_, E, (Mle<E>, Mle<E>)>>,
    transcript: &mut T,
) -> Result<
    (
        Vec<SumcheckRoundProof<E>>,
        Vec<FieldElement<E>>,
        Mle<E>,
        Mle<E>,
    ),
    Error,
>
where
    E: IsField + Send + Sync + 'static,
    FieldElement<E>: Send + Sync,
    T: IsTranscript<E>,
{
    use crate::poly::SumcheckPolynomial;
    let mut polys = parts
        .into_iter()
        .map(|(weight, message)| Composed::new(vec![weight, message], product::<E>, 2))
        .collect::<Result<Vec<_>, Error>>()?;
    let mut proofs = Vec::with_capacity(rounds + index_vars);
    let mut challenges = Vec::with_capacity(rounds + index_vars);
    for round in 0..=rounds {
        if prefix.as_ref().is_some_and(|slot| slot.delay == round) {
            let (weight, message) = prefix
                .take()
                .ok_or(Error::JointPrefix("missing host slot"))?
                .start()?;
            polys.push(Composed::new(vec![weight, message], product::<E>, 2)?);
        }
        if round == rounds {
            break;
        }
        let mut sent = vec![FieldElement::<E>::zero(); 2];
        if let Some(slot) = &prefix {
            sent[1] = FieldElement::<E>::zero() - &slot.claim;
        }
        for poly in &polys {
            for (total, value) in sent
                .iter_mut()
                .zip(sumcheck::round_evaluations(poly, 2, false))
            {
                *total += value;
            }
        }
        for value in &sent {
            transcript.append_field_element(value);
        }
        let r: FieldElement<E> = transcript.sample_field_element();
        if let Some(slot) = &mut prefix {
            slot.bind(&r);
        }
        for poly in &mut polys {
            poly.fix_first_variable(&r)?;
        }
        proofs.push(SumcheckRoundProof { evaluations: sent });
        challenges.push(r);
    }

    let tables: Vec<(Mle<E>, Mle<E>)> = polys
        .into_iter()
        .map(|poly| {
            let mut factors = poly.into_polys();
            match (factors.pop(), factors.pop()) {
                (Some(message), Some(weight)) => Ok((weight, message)),
                _ => Err(Error::EmptyPolynomial),
            }
        })
        .collect::<Result<_, Error>>()?;
    let width = tables.first().map_or(1, |(weight, _)| weight.len());
    let slots = 1usize << index_vars;
    let mut weight = Vec::with_capacity(width * slots);
    let mut message = Vec::with_capacity(width * slots);
    for (w, f) in &tables {
        weight.extend_from_slice(w.evals());
        message.extend_from_slice(f.evals());
    }
    weight.resize(width * slots, FieldElement::<E>::zero());
    message.resize(width * slots, FieldElement::<E>::zero());
    let mut index = Composed::new(vec![Mle::new(weight)?, Mle::new(message)?], product::<E>, 2)?;
    let (index_proofs, rho) = sumcheck::prove_rounds(&mut index, index_vars, transcript)?;
    drop(index);

    let eqs: Vec<FieldElement<E>> = (0..tables.len()).map(|p| eq_index(&rho, p)).collect();
    let combine = |pick: fn(&(Mle<E>, Mle<E>)) -> &Mle<E>| -> Result<Mle<E>, Error> {
        let mut out = vec![FieldElement::<E>::zero(); width];
        for (table, eq) in tables.iter().zip(&eqs) {
            for (acc, value) in out.iter_mut().zip(pick(table).evals()) {
                *acc += eq * value;
            }
        }
        Mle::new(out)
    };
    let weight = combine(|t| &t.0)?;
    let message = combine(|t| &t.1)?;
    proofs.extend(index_proofs);
    challenges.extend(rho);
    Ok((proofs, challenges, weight, message))
}

type SlotBuilder<'a, E, A> = Box<dyn FnOnce(&FieldElement<E>) -> Result<A, Error> + 'a>;

/// The fixed polynomial is constant in the leading lifted variables. Its weight
/// selects their zero corner, so those rounds have a linear contribution.
pub(crate) struct DeferredSlot<'a, E: IsField, A> {
    pub delay: usize,
    pub claim: FieldElement<E>,
    scale: FieldElement<E>,
    build: SlotBuilder<'a, E, A>,
}

impl<'a, E: IsField, A> DeferredSlot<'a, E, A> {
    fn new(
        delay: usize,
        claim: FieldElement<E>,
        build: impl FnOnce(&FieldElement<E>) -> Result<A, Error> + 'a,
    ) -> Self {
        Self {
            delay,
            claim,
            scale: FieldElement::one(),
            build: Box::new(build),
        }
    }

    pub fn bind(&mut self, challenge: &FieldElement<E>) {
        let selector = FieldElement::<E>::one() - challenge;
        self.scale *= &selector;
        self.claim *= &selector;
    }

    pub fn start(self) -> Result<A, Error> {
        (self.build)(&self.scale)
    }
}

struct PrefixSlot<'a, F: IsField, E: IsField> {
    source: &'a Stacked<'a, F>,
    shares: &'a [crate::stacked_eval::WeightShare<'a, E>],
    claim: FieldElement<E>,
    delay: usize,
}

fn scaled_prefix_shares<'a, E: IsField>(
    shares: &[crate::stacked_eval::WeightShare<'a, E>],
    scale: &FieldElement<E>,
) -> Vec<crate::stacked_eval::WeightShare<'a, E>> {
    shares
        .iter()
        .map(|share| crate::stacked_eval::WeightShare {
            offset: share.offset,
            point: share.point,
            scale: &share.scale * scale,
        })
        .collect()
}

/// What a round folds: the codeword and the commitment that answers for it.
///
/// Only the first round's is base-field. Folding it with an extension challenge
/// is what lifts it, so every later round is `Extension`.
// One a chain prove, on its stack: the extension variant holds the round's own
// commitment by value, as it always has, and boxing it would buy nothing.
#[allow(clippy::large_enum_variant)]
enum Current<'a, F: IsField + 'static, E: IsField + 'static>
where
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
{
    Base(&'a CodewordCommitment<F>),
    /// Round 0 of a grouped chain: the run's round-0 commitments, in slot
    /// order.
    Grouped(&'a [&'a CodewordCommitment<F>]),
    /// Round 0 of a grouped chain whose run is ONE joint tree
    /// ([`Round0Trees::One`]): its codewords in slot order.
    Joint(&'a CodewordCommitment<F>),
    JointPrefix(&'a [&'a CodewordCommitment<F>; 2]),
    Extension(CodewordCommitment<E>),
}

/// Proves `f(z) = y`.
pub fn prove<F, E, T>(
    f: &Mle<F>,
    z: &[FieldElement<E>],
    commitment: &CodewordCommitment<F>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    prove_weighted::<F, E, T>(f, eq_mle(z)?, commitment, domain, config, transcript)
}

/// The same for a weight given as the shares of a stacked polynomial's
/// columns, which a device writes into its own buffer and the host
/// materializes only if none does.
#[allow(clippy::too_many_arguments)]
pub fn prove_shared<F, E, T>(
    f: &Stacked<'_, F>,
    shares: &[crate::stacked_eval::WeightShare<'_, E>],
    n_stack: usize,
    commitment: &CodewordCommitment<F>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    prove_shared_ood::<F, E, T>(
        f, shares, None, n_stack, commitment, domain, config, transcript,
    )
}

/// [`prove_shared`] with a commit-time out-of-domain claim on the weight
/// (`crate::commit_ood`): the chain proves its claim plus
/// `overlay.scale·F(overlay.point)` under the weight plus
/// `overlay.scale·eq(overlay.point, ·)`. `None` is [`prove_shared`].
#[allow(clippy::too_many_arguments)]
pub fn prove_shared_ood<F, E, T>(
    f: &Stacked<'_, F>,
    shares: &[crate::stacked_eval::WeightShare<'_, E>],
    overlay: Option<&Overlay<'_, E>>,
    n_stack: usize,
    commitment: &CodewordCommitment<F>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    let factors = Factors::<F, E>::from_shares(
        f,
        shares,
        overlay,
        n_stack,
        commitment.codeword().on_device(),
    )?;
    prove_with_factors::<F, E, T>(
        f.num_vars(),
        factors,
        Current::Base(commitment),
        None,
        domain,
        config,
        transcript,
    )
}

/// One chain over a run of `P'` stacked polynomials ([`GroupFold::Indexed`]):
/// `polys[p]` committed as `commitments[p]`, its weight
/// given as `shares[p]`. The claim is the sum of the polynomials' claims.
///
/// Round 0 runs its data rounds over the `P'` pairs in lockstep and then the
/// `m` index rounds ([`lockstep_rounds`]), folds each round-0 codeword and
/// combines the folds with `eq(ρ, p)` into the one successor, and opens the
/// `P'` trees at one position set ([`whir_round::prove_grouped`]). Every later
/// round is today's.
///
/// `2 ≤ P' ≤ MAX_INDEX_POLYS`; a run of one is [`prove_shared`]. Round 0 runs
/// on a card when it takes every polynomial's opening
/// ([`crate::gpu::open_grouped`]), on the host otherwise — counted as a
/// fallback when the codewords are on a card
/// ([`crate::gpu::note_grouped_host_fallback`]). The successor is encoded from
/// the combined bound message when the factors and codewords are on a card,
/// as a per-polynomial chain's is, and folded and combined otherwise
/// ([`fold_grouped`]).
#[allow(clippy::too_many_arguments)]
pub fn prove_grouped_shared<F, E, T>(
    polys: &[Stacked<'_, F>],
    shares: &[Vec<crate::stacked_eval::WeightShare<'_, E>>],
    n_stack: usize,
    commitments: &[&CodewordCommitment<F>],
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    prove_grouped_shared_ood::<F, E, T>(
        polys,
        shares,
        None,
        n_stack,
        commitments,
        domain,
        config,
        transcript,
    )
}

/// [`prove_grouped_shared`] with a commit-time out-of-domain claim on each
/// polynomial's weight, `overlays[p]` on slot `p` (`crate::commit_ood`): the
/// run's claim gains `Σ_p overlays[p].scale·F_p(point)`. `None` is
/// [`prove_grouped_shared`].
#[allow(clippy::too_many_arguments)]
pub fn prove_grouped_shared_ood<F, E, T>(
    polys: &[Stacked<'_, F>],
    shares: &[Vec<crate::stacked_eval::WeightShare<'_, E>>],
    overlays: Option<&[Overlay<'_, E>]>,
    n_stack: usize,
    commitments: &[&CodewordCommitment<F>],
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    if commitments.iter().any(|c| c.blocks() != 1) {
        return Err(Error::JointTreeWidth {
            expected: 1,
            got: commitments.iter().map(|c| c.blocks()).max().unwrap_or(0),
        });
    }
    prove_run_ood::<F, E, T>(
        polys,
        shares,
        overlays,
        n_stack,
        commitments.len(),
        commitments.iter().any(|c| c.codeword().on_device()),
        Current::Grouped(commitments),
        domain,
        config,
        transcript,
    )
}

/// [`prove_grouped_shared_ood`] of a run committed as ONE joint tree
/// ([`Round0Trees::One`]): `commitment` holds the run's codewords, one block
/// of a leaf each, in slot order.
#[allow(clippy::too_many_arguments)]
pub fn prove_joint_shared_ood<F, E, T>(
    polys: &[Stacked<'_, F>],
    shares: &[Vec<crate::stacked_eval::WeightShare<'_, E>>],
    overlays: Option<&[Overlay<'_, E>]>,
    n_stack: usize,
    commitment: &CodewordCommitment<F>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    if config.format.round0 != Round0Trees::One {
        return Err(Error::JointTreeUnsupported {
            group: config.format.group,
        });
    }
    prove_run_ood::<F, E, T>(
        polys,
        shares,
        overlays,
        n_stack,
        commitment.blocks(),
        commitment.codewords().any(Codeword::on_device),
        Current::Joint(commitment),
        domain,
        config,
        transcript,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_joint_prefix<F, E, T>(
    main: &[Stacked<'_, F>],
    shares: &[Vec<crate::stacked_eval::WeightShare<'_, E>>],
    overlays: Option<&[Overlay<'_, E>]>,
    fixed: &Stacked<'_, F>,
    fixed_shares: &[crate::stacked_eval::WeightShare<'_, E>],
    fixed_claim: FieldElement<E>,
    trees: &[&CodewordCommitment<F>; 2],
    domain: &Domain<F>,
    fixed_domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    let num_vars = main
        .first()
        .ok_or(Error::JointPrefix("empty main stack"))?
        .num_vars;
    let shape = JointPrefix {
        main_width: main.len(),
        fixed_vars: fixed.num_vars,
    };
    let delay = shape.lift(num_vars, domain, fixed_domain, config)?;
    if trees[0].blocks() != main.len()
        || trees[1].blocks() != 1
        || shares.len() != main.len()
        || overlays.is_some_and(|overlays| overlays.len() != main.len())
    {
        return Err(Error::JointPrefix("wrong round-zero tree widths"));
    }
    let index_vars = index_vars(main.len() + 1);
    let factors = if let Some(parts) =
        crate::gpu::open_grouped(main, shares, overlays, num_vars, &opening_program::<E>()?)
    {
        Factors::DeviceLockstep {
            parts,
            index_vars,
            num_vars,
        }
    } else {
        let parts = main
            .iter()
            .zip(shares)
            .enumerate()
            .map(|(p, (f, shares))| {
                let message = Mle::new(
                    f.assemble()?
                        .evals()
                        .iter()
                        .map(|v| v.clone().to_extension::<E>())
                        .collect(),
                )?;
                Ok((
                    host_weight(shares, overlays.map(|values| &values[p]), num_vars)?,
                    message,
                ))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Factors::Lockstep { parts, index_vars }
    };
    let slot = PrefixSlot {
        source: fixed,
        shares: fixed_shares,
        claim: fixed_claim,
        delay,
    };
    prove_with_factors::<F, E, T>(
        num_vars,
        factors,
        Current::JointPrefix(trees),
        Some(slot),
        domain,
        config,
        transcript,
    )
}

/// A grouped run's chain: its factors on the card or the host, then the
/// rounds over `current` (its `width` round-0 trees, or its joint tree).
#[allow(clippy::too_many_arguments)]
fn prove_run_ood<F, E, T>(
    polys: &[Stacked<'_, F>],
    shares: &[Vec<crate::stacked_eval::WeightShare<'_, E>>],
    overlays: Option<&[Overlay<'_, E>]>,
    n_stack: usize,
    width: usize,
    on_device: bool,
    current: Current<'_, F, E>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    if !(2..=MAX_INDEX_POLYS).contains(&width)
        || polys.len() != width
        || shares.len() != width
        || overlays.is_some_and(|overlays| overlays.len() != width)
    {
        return Err(Error::GroupedShape(GroupedShape::RunWidth { polys: width }));
    }
    check_index_domain(
        n_stack,
        index_vars(width),
        config.log_blowup,
        F::TWO_ADICITY as usize,
    )?;
    let overlay = |p: usize| overlays.map(|overlays| &overlays[p]);
    let factors = match crate::gpu::open_grouped(
        polys,
        shares,
        overlays,
        n_stack,
        &opening_program::<E>()?,
    ) {
        Some(parts) => Factors::DeviceLockstep {
            parts,
            index_vars: index_vars(width),
            num_vars: n_stack,
        },
        None => {
            // Counted over codewords the card holds or a stack it serves from:
            // either way the card was meant to build these factors.
            if on_device {
                crate::gpu::note_grouped_host_fallback(width, n_stack);
            }
            // Only here do the run's stacked polynomials and weights exist on
            // the host.
            let parts = polys
                .iter()
                .zip(shares)
                .enumerate()
                .map(|(p, (f, shares))| -> Result<(Mle<E>, Mle<E>), Error> {
                    let message = Mle::new(
                        f.assemble()?
                            .evals()
                            .iter()
                            .map(|v| v.clone().to_extension::<E>())
                            .collect(),
                    )?;
                    Ok((host_weight(shares, overlay(p), n_stack)?, message))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            Factors::Lockstep {
                parts,
                index_vars: index_vars(width),
            }
        }
    };
    prove_with_factors::<F, E, T>(n_stack, factors, current, None, domain, config, transcript)
}

/// Proves `Σ_x w(x)·f(x) = y` for a weight the verifier can evaluate itself.
pub fn prove_weighted<F, E, T>(
    f: &Mle<F>,
    weight: Mle<E>,
    commitment: &CodewordCommitment<F>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    let factors = Factors::<F, E>::new(f, weight)?;
    prove_with_factors::<F, E, T>(
        f.num_vars(),
        factors,
        Current::Base(commitment),
        None,
        domain,
        config,
        transcript,
    )
}

/// The chain itself, over factors that are wherever they are. `current` is
/// round 0's commitment, or a grouped chain's commitments
/// ([`Current::Grouped`]); `num_vars` is a polynomial's, without the index.
fn prove_with_factors<F, E, T>(
    num_vars: usize,
    mut factors: Factors<F, E>,
    mut current: Current<'_, F, E>,
    mut prefix_slot: Option<PrefixSlot<'_, F, E>>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<ChainProof<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    check_round0_trees(&config.format)?;
    check_path_form(&config.format, matches!(current, Current::Grouped(_)))?;
    check_round_form(config)?;
    crate::whir_split::open_trace_begin();
    check_round_form_union(config, num_vars)?;
    let round0: &[&CodewordCommitment<F>] = match &current {
        Current::Base(held) | Current::Joint(held) => std::slice::from_ref(held),
        Current::Grouped(held) => held,
        Current::JointPrefix(held) => &held[..],
        Current::Extension(_) => &[],
    };
    if let Some(held) = round0
        .iter()
        .find(|held| held.leaves() != config.format.leaves)
    {
        return Err(Error::LeafOrderMismatch {
            expected: config.format.leaves,
            got: held.leaves(),
        });
    }
    // One chain, counted — arm F's identity is per chain, and a group can open
    // several (`stacked_eval::prove` runs one per commitment).
    crate::whir_split::bump(&crate::whir_split::CHAIN_COUNT);
    let schedule = config.schedule(num_vars);
    // One cap height per tree; all zero at the default format.
    let caps = config.tree_caps(num_vars);
    // Each round's query count: the count for its own rate.
    let mut queries = config.round_queries(num_vars);
    if round_form_fault(RoundFormFault::ProverQueriesShort) {
        for q in queries.iter_mut().skip(1) {
            *q = q.saturating_sub(1);
        }
    }
    // The codeword comes out of the commitment rather than being encoded
    // again: it is the same array, and the NTT is not cheap.
    let mut current_domain = domain.clone();

    let mut rounds = Vec::with_capacity(schedule.len());
    let mut final_value = FieldElement::<E>::zero();
    // Under `FinalPoly::Vars`: the round that sends the folded polynomial
    // instead of committing it, the polynomial, and the challenges of the
    // sumcheck rounds after it.
    let final_at = config.final_round(num_vars);
    let mut final_poly: Option<Mle<E>> = None;
    let mut tail_alphas: Vec<FieldElement<E>> = Vec::new();

    crate::whir_split::open_trace_lap("setup", 0);
    for (r, &k) in schedule.iter().enumerate() {
        // The loop's OWN wall, so the six are measured against the thing that
        // contains them rather than against `open_groups` two layers up. What
        // sits between this and `open_groups` — `Factors::from_shares`, the
        // weights, the stacked polys, the domain clone, the proof assembled
        // after the last round — is reported as `setup_tail`, named rather
        // than left as a gap for a tolerance to swallow.
        let __wc_round = crate::whir_split::mark();
        // One per iteration, so arm F can derive the `open_many` calls this
        // loop should have made (`2R − 1` per chain) from the run's own count.
        crate::whir_split::bump(&crate::whir_split::ROUND_COUNT);
        // ── the round's six slots, under `LAMBDA_VM_BASE_SPLIT=1` ──
        // They partition the round, so `open_groups - Σ(six)` is loop overhead
        // and nothing else. All three grinds share one slot: they are the same
        // 20-bit search and a lever on one is a lever on all three.
        let __wc_g = crate::whir_split::mark();
        let mut nonces = RoundNonces {
            folding: grind::<E, T>(transcript, config.grind.folding)?,
            ..RoundNonces::default()
        };
        crate::whir_split::add(&crate::whir_split::GRIND, __wc_g);
        crate::whir_split::open_trace_lap("grind", r);

        let __wc_sc = crate::whir_split::mark();
        let (sumcheck_rounds, challenges) = match prefix_slot.take() {
            Some(slot) => factors.rounds_joint(k, slot, transcript)?,
            None => factors.rounds(k, transcript)?,
        };
        crate::whir_split::add(&crate::whir_split::SUMCHECK, __wc_sc);
        crate::whir_split::open_trace_lap("sumcheck", r);
        // A grouped round 0 also bound its index: the challenges past the
        // first `k` are `ρ`, and only the first `k` fold a block.
        let (alphas, rho) = challenges.split_at(k.min(challenges.len()));

        if let Some((final_r, rem)) = final_at {
            // After the final polynomial: a sumcheck round and nothing else.
            if r > final_r {
                tail_alphas.extend_from_slice(alphas);
                rounds.push(ChainRound {
                    sumcheck: sumcheck_rounds,
                    next_root: None,
                    ood_value: None,
                    nonces,
                    openings: RoundOpenings::Extension(RoundProof {
                        current: Vec::new(),
                        next: Vec::new(),
                    }),
                });
                crate::whir_split::add(&crate::whir_split::ROUND, __wc_round);
                continue;
            }
            // The final round: the folded polynomial sent, absorbed before the
            // queries are drawn, and the queries opened against the current
            // codeword alone; the polynomial rides the successor slot.
            if r == final_r {
                let Current::Extension(held) = &current else {
                    return Err(Error::RoundCountMismatch {
                        expected: 1,
                        got: r,
                    });
                };
                let poly = message_values(&mut factors, rem)?;
                for value in poly.evals() {
                    transcript.append_field_element(value);
                }
                let __wc_g3 = crate::whir_split::mark();
                nonces.query = grind::<E, T>(transcript, config.grind.query)?;
                crate::whir_split::add(&crate::whir_split::GRIND, __wc_g3);
                let __wc_q = crate::whir_split::mark();
                let mut proof = final_openings::<E, E, T>(
                    held,
                    &RoundConfig {
                        num_queries: queries[r],
                        log_folding: k,
                    },
                    RoundCaps {
                        current: caps[r],
                        // No successor opening came first: this round's
                        // first opening owns the tree.
                        current_owner: true,
                        next: 0,
                        form: config.format.paths,
                    },
                    transcript,
                )?;
                proof.next = vec![crate::whir_commit::CosetOpening {
                    values: poly.evals().to_vec(),
                    proof: crypto::merkle_tree::proof::Proof {
                        merkle_path: Vec::new(),
                    },
                }];
                crate::whir_split::add(&crate::whir_split::QUERIES, __wc_q);
                crate::whir_split::open_trace_lap("final", r);
                final_poly = Some(poly);
                rounds.push(ChainRound {
                    sumcheck: sumcheck_rounds,
                    next_root: None,
                    ood_value: None,
                    nonces,
                    openings: RoundOpenings::Extension(proof),
                });
                crate::whir_split::add(&crate::whir_split::ROUND, __wc_round);
                continue;
            }
        }

        // The fold lands in the extension whichever field it started in, so
        // the field is the only thing the two cases differ in — and a codeword
        // the device holds is folded where it is. The first one, the widest,
        // is encoded from the message the rounds just bound instead: the same
        // codeword (`gpu::encode_successor_in_effect` off folds it).
        let __wc_fold = crate::whir_split::mark();
        // ★ A round that commits a successor encodes it from the bound
        // message on its domain squared `shrink_of(k)` times; `folded_domain`
        // stays the fold's (its queries' points live there). The last round
        // folds to its constant.
        let round_form_successor = schedule.get(r + 1).is_some();
        let (folded, folded_domain, successor_domain) = if round_form_successor {
            let (successor, successor_domain) = encode_round_successor::<F, E>(
                &mut factors,
                &current,
                &current_domain,
                config.shrink_of(k),
            )?;
            let mut folded_domain = current_domain.clone();
            for _ in 0..k {
                folded_domain = folded_domain.squared()?;
            }
            (successor, folded_domain, successor_domain)
        } else {
            let (folded, folded_domain) = match &current {
                Current::Base(held) => match factors.encode_successor(held.codeword(), k) {
                    Some(encoded) => {
                        let mut folded_domain = current_domain.clone();
                        for _ in 0..k {
                            folded_domain = folded_domain.squared()?;
                        }
                        (encoded, folded_domain)
                    }
                    // ★ Under the coset order a round-0 codeword on the card, or
                    // held as its stack, is never folded: its successor is encoded
                    // from the bound message — on the host when the host built the
                    // factors — or the prove is refused, by cause. A codeword the
                    // host holds (a prover with no card) folds.
                    None if config.format.leaves == LeafOrder::Coset
                        && held.codeword().on_device() =>
                    {
                        match factors.host_message() {
                            Some(message) if crate::gpu::encode_successor_in_effect() => {
                                encode_successor_on_host::<F, E>(message, &current_domain, k)?
                            }
                            _ => {
                                return Err(Error::CosetSuccessorNotEncoded {
                                    cause: UnencodedSuccessor::of(
                                        crate::gpu::encode_successor_in_effect(),
                                        factors.on_card(),
                                    ),
                                });
                            }
                        }
                    }
                    None => fold_held::<F, F, E>(held.codeword(), &current_domain, alphas)?,
                },
                Current::Grouped(held) => match held
                    .first()
                    .and_then(|first| factors.encode_successor(first.codeword(), k))
                {
                    // The run's combined bound message encoded: the successor
                    // `Σ_p eq(ρ, p)·Fold_α(C_p)` is, the fold and the encoding
                    // being linear and equal polynomial by polynomial.
                    Some(encoded) => {
                        let mut folded_domain = current_domain.clone();
                        for _ in 0..k {
                            folded_domain = folded_domain.squared()?;
                        }
                        (encoded, folded_domain)
                    }
                    // ★ The same rule as a polynomial's own round 0: under the
                    // coset order a run whose round-0 codewords are on the card is
                    // never folded — its successor is encoded from the combined
                    // bound message, on the host when the host built the run's
                    // factors, or the prove is refused by cause (the knob off; the
                    // card declining the encode). A run whose codewords the host
                    // holds folds.
                    None if config.format.leaves == LeafOrder::Coset
                        && held.iter().any(|c| c.codeword().on_device()) =>
                    {
                        match factors.host_message() {
                            Some(message) if crate::gpu::encode_successor_in_effect() => {
                                encode_successor_on_host::<F, E>(message, &current_domain, k)?
                            }
                            _ => {
                                return Err(Error::CosetSuccessorNotEncoded {
                                    cause: UnencodedSuccessor::of(
                                        crate::gpu::encode_successor_in_effect(),
                                        factors.on_card(),
                                    ),
                                });
                            }
                        }
                    }
                    None => {
                        let codewords: Vec<&Codeword<F>> =
                            held.iter().map(|c| c.codeword()).collect();
                        fold_grouped::<F, E>(&codewords, &current_domain, alphas, rho)?
                    }
                },
                // A joint tree's run folds as a grouped run's: its successor is
                // the run's combined bound message encoded, by the same rules.
                Current::Joint(held) => match factors.encode_successor(held.codeword(), k) {
                    Some(encoded) => {
                        let mut folded_domain = current_domain.clone();
                        for _ in 0..k {
                            folded_domain = folded_domain.squared()?;
                        }
                        (encoded, folded_domain)
                    }
                    None if config.format.leaves == LeafOrder::Coset
                        && held.codewords().any(Codeword::on_device) =>
                    {
                        match factors.host_message() {
                            Some(message) if crate::gpu::encode_successor_in_effect() => {
                                encode_successor_on_host::<F, E>(message, &current_domain, k)?
                            }
                            _ => {
                                return Err(Error::CosetSuccessorNotEncoded {
                                    cause: UnencodedSuccessor::of(
                                        crate::gpu::encode_successor_in_effect(),
                                        factors.on_card(),
                                    ),
                                });
                            }
                        }
                    }
                    None => {
                        let codewords: Vec<&Codeword<F>> = held.codewords().collect();
                        fold_grouped::<F, E>(&codewords, &current_domain, alphas, rho)?
                    }
                },
                Current::JointPrefix(_) => {
                    return Err(Error::JointPrefix("round zero needs a successor"));
                }
                Current::Extension(held) => {
                    fold_held::<F, E, E>(held.codeword(), &current_domain, alphas)?
                }
            };
            let successor_domain = folded_domain.clone();
            (folded, folded_domain, successor_domain)
        };
        crate::whir_split::add(&crate::whir_split::FOLD, __wc_fold);
        crate::whir_split::open_trace_lap("successor", r);

        // The successor is committed before the queries are drawn, so it cannot
        // be chosen to match them.
        let __wc_cf = crate::whir_split::mark();
        let next = match schedule.get(r + 1) {
            Some(&next_k) => {
                let next = commit_folded::<E>(folded, next_k)?;
                transcript.append_bytes(&next.root());
                Some(next)
            }
            None => {
                final_value = first_value::<E>(&folded)?;
                transcript.append_field_element(&final_value);
                None
            }
        };
        crate::whir_split::add(&crate::whir_split::COMMIT_FOLDED, __wc_cf);
        crate::whir_split::open_trace_lap("tree", r);
        let next_root = next.as_ref().map(|c| c.root());

        // Out of domain: a value the queries cannot vouch for, so answering it
        // pins the successor to one codeword.
        // ⛔ TWO OOD WINDOWS, NOT ONE SPANNING WINDOW. The out-of-domain block
        // contains a grind, and the grind belongs to GRIND — so a single
        // window opened before it and closed after would count that time
        // TWICE, once in each slot, and the six would sum to more than the
        // `open_groups` wall that contains them. Arm E read exactly that on the
        // first two real runs: a NEGATIVE remainder of -3.6s and then -4.0s.
        // Slots that partition must not nest; these two abut the grind instead.
        let ood_value = if next.is_some() {
            let __wc_ood_a = crate::whir_split::mark();
            let z0: FieldElement<E> = transcript.sample_field_element();
            require_out_of_domain::<F, E>(&z0, &successor_domain)?;
            let point = ood_point(&z0, factors.num_vars());
            let y0 = factors.evaluate_message(&point)?;
            transcript.append_field_element(&y0);
            crate::whir_split::add(&crate::whir_split::OOD, __wc_ood_a);

            let __wc_g2 = crate::whir_split::mark();
            nonces.ood = round_grind::<E, T>(
                transcript,
                config.grind.ood,
                round_form_successor,
                RoundFormFault::SpoilRoundFormOodNonces,
            )?;
            crate::whir_split::add(&crate::whir_split::GRIND, __wc_g2);

            let __wc_ood_b = crate::whir_split::mark();
            let gamma: FieldElement<E> = transcript.sample_field_element();
            factors.add_scaled_eq(&point, &gamma)?;
            crate::whir_split::add(&crate::whir_split::OOD, __wc_ood_b);
            crate::whir_split::open_trace_lap("ood", r);
            Some(y0)
        } else {
            None
        };

        let __wc_g3 = crate::whir_split::mark();
        nonces.query = round_grind::<E, T>(
            transcript,
            config.grind.query,
            round_form_successor,
            RoundFormFault::SpoilRoundFormQueryNonces,
        )?;
        crate::whir_split::add(&crate::whir_split::GRIND, __wc_g3);
        crate::whir_split::open_trace_lap("grind", r);
        let round_config = RoundConfig {
            num_queries: queries[r],
            log_folding: k,
        };
        let __wc_q = crate::whir_split::mark();
        // Tree `r` is opened under `caps[r]`, and carries its cap on its first
        // opening in proof order: round `r`'s own first current opening.
        let round_caps = RoundCaps {
            current: caps[r],
            current_owner: true,
            next: caps.get(r + 1).copied().unwrap_or(0),
            form: config.format.paths,
        };
        let openings =
            if round_form_successor {
                round_form_openings::<F, E, T>(
                    &mut factors,
                    &current,
                    &folded_domain,
                    &round_config,
                    round_caps,
                    transcript,
                    r,
                )?
            } else {
                // The last round: no successor, its queries against the constant.
                match &current {
                    Current::Base(held) => RoundOpenings::Base(final_openings::<F, E, T>(
                        held,
                        &round_config,
                        round_caps,
                        transcript,
                    )?),
                    Current::Extension(held) => RoundOpenings::Extension(
                        final_openings::<E, E, T>(held, &round_config, round_caps, transcript)?,
                    ),
                    Current::Grouped(held) => RoundOpenings::BaseGrouped(
                        whir_round::prove_grouped(held, &round_config, round_caps, transcript)?,
                    ),
                    Current::JointPrefix(_) => {
                        return Err(Error::JointPrefix("round zero needs a successor"));
                    }
                    Current::Joint(held) => RoundOpenings::BaseJoint(whir_round::prove_joint(
                        *held,
                        &round_config,
                        round_caps,
                        transcript,
                    )?),
                }
            };
        crate::whir_split::add(&crate::whir_split::QUERIES, __wc_q);
        crate::whir_split::open_trace_lap("openings", r);

        rounds.push(ChainRound {
            sumcheck: sumcheck_rounds,
            next_root,
            ood_value,
            nonces,
            openings,
        });
        crate::whir_split::add(&crate::whir_split::ROUND, __wc_round);
        if let Some(next) = next {
            current = Current::Extension(next);
        }
        current_domain = successor_domain;
    }
    // The sent polynomial at the tail's challenges: `f(α)`, as the verifier
    // computes it.
    if let Some(poly) = &final_poly {
        final_value = poly.evaluate(&tail_alphas)?;
    }
    crate::whir_split::open_trace_end(num_vars, schedule.len(), "round form");

    let mut proof = ChainProof {
        rounds,
        final_value,
    };
    if config.format.paths == PathForm::Frontier {
        proof.gather_frontier()?;
    }
    Ok(proof)
}

/// The round form's openings of a round that commits a successor
/// ([`RoundForm::Whir`]): `Q_r` positions drawn over the current tree's
/// blocks (the folded domain's points), the current tree — or a grouped run's
/// trees, or its joint tree — opened there and NOTHING of the successor; then
/// one `γ` drawn, and each query's claim `f_{r+1}(pow(y_j)) = v_j` added to
/// the weight the next group carries as `γ^{j+1}·eq(pow(y_j), ·)`, `y_j` the
/// folded domain's point at the query's position. The verifier recomputes
/// each `v_j` from the opened block ([`verify_chain`]).
///
/// The order is the protocol's: the successor was committed and its
/// out-of-domain point answered before this draws a position, and `γ` comes
/// after every position.
fn round_form_openings<F, E, T>(
    factors: &mut Factors<F, E>,
    current: &Current<'_, F, E>,
    folded_domain: &Domain<F>,
    config: &RoundConfig,
    caps: RoundCaps,
    transcript: &mut T,
    round: usize,
) -> Result<RoundOpenings<F, E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    let num_leaves = match current {
        Current::Base(held) | Current::Joint(held) => held.num_leaves(),
        Current::Grouped(held) => held
            .first()
            .ok_or(Error::GroupedShape(GroupedShape::RunWidth { polys: 0 }))?
            .num_leaves(),
        Current::JointPrefix(held) => held[0].num_leaves(),
        Current::Extension(held) => held.num_leaves(),
    };
    let __wq_sample = crate::whir_split::mark();
    let positions = whir_round::sample_queries(transcript, config.num_queries, num_leaves);
    crate::whir_split::add(&crate::whir_split::QUERY_SAMPLE, __wq_sample);
    let openings = match current {
        Current::Base(held) => RoundOpenings::Base(RoundProof {
            current: held.open_round(&positions, caps)?,
            next: Vec::new(),
        }),
        Current::Joint(held) => RoundOpenings::BaseJoint(RoundProof {
            current: held.open_round(&positions, caps)?,
            next: Vec::new(),
        }),
        Current::Grouped(held) => {
            RoundOpenings::BaseGrouped(whir_round::prove_grouped_at(held, &positions, caps)?)
        }
        Current::JointPrefix([main, fixed]) => {
            let native_positions: Vec<_> =
                positions.iter().map(|q| q % fixed.num_leaves()).collect();
            let fixed_cap = caps
                .current
                .min(fixed.num_leaves().trailing_zeros() as usize);
            let main = main.open_round(&positions, caps)?;
            let fixed = fixed.open_round(
                &native_positions,
                RoundCaps {
                    current: fixed_cap,
                    ..caps
                },
            )?;
            RoundOpenings::BaseGrouped(GroupedRoundProof {
                current: main
                    .into_iter()
                    .zip(fixed)
                    .map(|(main, fixed)| vec![main, fixed])
                    .collect(),
                next: Vec::new(),
            })
        }
        Current::Extension(held) => RoundOpenings::Extension(RoundProof {
            current: held.open_round(&positions, caps)?,
            next: Vec::new(),
        }),
    };
    crate::whir_split::open_trace_lap("openings", round);
    let gamma: FieldElement<E> = transcript.sample_field_element();
    if !round_form_fault(RoundFormFault::DropShiftClaims) {
        let points = shift_points::<F, E>(folded_domain, &positions, factors.num_vars());
        factors.add_shift_claims(&points, &shift_scales(&gamma, positions.len()))?;
    }
    crate::whir_split::open_trace_lap("claims", round);
    Ok(openings)
}

/// `pow(y_j)` over `num_vars` variables for each queried position `q_j`,
/// `y_j = g^{q_j}` with `g` the folded domain's generator: where the round
/// form's shift claims sit ([`ood_point`]'s map, which puts variable `i` on
/// `X^(2^i)` of the univariate lift).
fn shift_points<F, E>(
    folded_domain: &Domain<F>,
    positions: &[usize],
    num_vars: usize,
) -> Vec<Vec<FieldElement<E>>>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E>,
    E: IsField,
{
    let generator = folded_domain.generator();
    positions
        .iter()
        .map(|&q| ood_point(&generator.pow(q as u64).to_extension::<E>(), num_vars))
        .collect()
}

/// `[γ, γ², …, γ^count]`: query `j`'s shift claim is weighted by `γ^{j+1}`.
fn shift_scales<E: IsField>(gamma: &FieldElement<E>, count: usize) -> Vec<FieldElement<E>> {
    let mut powers = crate::challenge_powers(gamma, count + 1);
    powers.remove(0);
    powers
}

/// The `2^rem` hypercube values of the message `factors` bound, in
/// [`Mle`] index order: the final polynomial a [`FinalPoly::Vars`] round sends.
fn message_values<F, E>(factors: &mut Factors<F, E>, rem: usize) -> Result<Mle<E>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
{
    if factors.num_vars() != rem {
        return Err(Error::VariableCountMismatch {
            expected: rem,
            got: factors.num_vars(),
        });
    }
    if let Some(message) = factors.host_message() {
        note_final_read(0);
        return Ok(message.clone());
    }
    // On a card: one copy of the whole cube, not one folded copy a value.
    if let Some(message) = factors.device_message()? {
        note_final_read(1);
        return Ok(message);
    }
    note_final_read(2);
    let values = (0..1usize << rem)
        .map(|i| factors.evaluate_message(&hypercube_point::<E>(i, rem)))
        .collect::<Result<Vec<_>, _>>()?;
    Mle::new(values)
}

/// How this process's final rounds read their message ([`message_values`]),
/// counted per final round: off the host's own table, off a card in one copy,
/// or one per-point evaluation a value (the fallback). Instrumentation only.
static FINAL_READS: [std::sync::atomic::AtomicUsize; 3] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

thread_local! {
    /// [`FINAL_READS`] counted on the thread whose chain read its message.
    static FINAL_READS_HERE: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
}

fn note_final_read(how: usize) {
    FINAL_READS[how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FINAL_READS_HERE.with(|reads| {
        let mut r = reads.get();
        r[how] += 1;
        reads.set(r);
    });
}

/// [`FINAL_READS`] so far: `(host, one copy, per point)`.
pub fn final_message_reads() -> (usize, usize, usize) {
    let read = |i: usize| FINAL_READS[i].load(std::sync::atomic::Ordering::Relaxed);
    (read(0), read(1), read(2))
}

/// [`final_message_reads`] on this thread only, so chains that other tests
/// prove at the same time in the same process are not counted.
#[doc(hidden)]
pub fn final_message_reads_here() -> (usize, usize, usize) {
    let [host, one_copy, per_point] = FINAL_READS_HERE.with(std::cell::Cell::get);
    (host, one_copy, per_point)
}

/// Hypercube point `i` of `n` variables in [`Mle`] index order: the first
/// variable is the index's top bit (`Mle::evaluate` splits the table in
/// halves first).
pub fn hypercube_point<E: IsField>(i: usize, n: usize) -> Vec<FieldElement<E>> {
    (0..n)
        .map(|j| {
            if (i >> (n - 1 - j)) & 1 == 1 {
                FieldElement::<E>::one()
            } else {
                FieldElement::<E>::zero()
            }
        })
        .collect()
}

/// Folds a codeword wherever it is, leaving the result where it was.
fn fold_held<F, C, N>(
    codeword: &Codeword<C>,
    domain: &Domain<F>,
    alphas: &[FieldElement<N>],
) -> Result<(Codeword<N>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<C> + IsSubFieldOf<N> + 'static,
    C: IsField + IsSubFieldOf<N> + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
{
    // A round-0 codeword held as its stack exists only under the coset
    // order, whose round 0 refuses a fold before reaching here.
    if codeword.source().is_some() {
        return Err(Error::DeviceFailed {
            stage: "folding a round-0 codeword held as its stack",
        });
    }
    if let Some(folded) = codeword
        .device()
        .and_then(|device| device.fold(domain.generator(), alphas))
    {
        let mut folded_domain = domain.clone();
        for _ in alphas {
            folded_domain = folded_domain.squared()?;
        }
        return Ok((Codeword::Device(folded), folded_domain));
    }
    // A codeword the device holds has no copy here: if the device turned the
    // fold down, this round cannot happen anywhere.
    let values = codeword.host().ok_or(Error::DeviceFailed {
        stage: "codeword fold",
    })?;
    let (folded, folded_domain) = fold_codeword_k::<F, C, N>(values, domain, alphas)?;
    Ok((Codeword::Host(folded), folded_domain))
}

/// ★ The successor of a coset-ordered round 0 whose factors the host built (the
/// card declined the opening): the message the rounds bound there, lifted and
/// encoded over the `levels`-times folded domain — the fold's values without
/// reading the codeword, so a round 0 held as its stack takes it too. A run's
/// message is its combined one, `Σ_p eq(ρ, p)·f_p` bound, so this is its
/// successor `Σ_p eq(ρ, p)·Fold_α(C_p)`. Counted and said.
fn encode_successor_on_host<F, E>(
    message: &Mle<E>,
    domain: &Domain<F>,
    levels: usize,
) -> Result<(Codeword<E>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: Send + Sync,
    FieldElement<E>: Send + Sync,
{
    let mut folded_domain = domain.clone();
    for _ in 0..levels {
        folded_domain = folded_domain.squared()?;
    }
    let values = encode::<F, E>(&lift_coefficients(message), &folded_domain)?;
    crate::gpu::note_coset_host_encode(levels, message.num_vars());
    Ok((Codeword::Host(values), folded_domain))
}

/// Round 0's successor in a grouped chain: each round-0 codeword folded by the
/// data challenges where it is, the folds combined with `eq(ρ, p)`
/// ([`eq_index`]) — on the card when every fold landed there
/// ([`crate::gpu::combine_codewords`]), on the host otherwise, a card fold
/// brought home first. Block `j` of it is the fold of `Σ_p eq(ρ, p)·block_p(j)`,
/// which is what the verifier checks.
fn fold_grouped<F, E>(
    held: &[&Codeword<F>],
    domain: &Domain<F>,
    alphas: &[FieldElement<E>],
    rho: &[FieldElement<E>],
) -> Result<(Codeword<E>, Domain<F>), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    let eqs: Vec<FieldElement<E>> = (0..held.len()).map(|p| eq_index(rho, p)).collect();
    let mut folds = Vec::with_capacity(held.len());
    let mut folded_domain = domain.clone();
    for codeword in held {
        let (folded, at) = fold_held::<F, F, E>(codeword, domain, alphas)?;
        folds.push(folded);
        folded_domain = at;
    }
    if let Some(on_card) = folds
        .iter()
        .map(Codeword::device)
        .collect::<Option<Vec<_>>>()
        && let Some(combined) = crate::gpu::combine_codewords(&on_card, &eqs)
    {
        return Ok((Codeword::Device(combined), folded_domain));
    }
    let mut combined: Vec<FieldElement<E>> = Vec::new();
    for (folded, eq) in folds.iter().zip(&eqs) {
        let brought;
        let values: &[FieldElement<E>] = match folded {
            Codeword::Host(values) => values,
            Codeword::Device(device) => {
                brought = device.values::<E>().ok_or(Error::DeviceFailed {
                    stage: "a grouped round-0 fold brought home",
                })?;
                &brought
            }
            // A fold is held somewhere; only a round-0 commitment revived over
            // its stack holds none, and a grouped run is never revived so (nor
            // folded from a streamed joint tree, which is retired first).
            Codeword::Source(_) | Codeword::Streamed { .. } => {
                return Err(Error::DeviceFailed {
                    stage: "a grouped round-0 fold of a codeword not held",
                });
            }
        };
        if combined.is_empty() {
            combined = values.iter().map(|v| eq * v).collect();
        } else {
            for (acc, v) in combined.iter_mut().zip(values) {
                *acc += eq * v;
            }
        }
    }
    Ok((Codeword::Host(combined), folded_domain))
}

/// Commits a folded codeword where it is.
fn commit_folded<N>(
    codeword: Codeword<N>,
    log_folding: usize,
) -> Result<CodewordCommitment<N>, Error>
where
    N: IsField + 'static,
    FieldElement<N>: AsBytes + Sync + Send,
{
    match codeword {
        Codeword::Host(values) => CodewordCommitment::from_codeword(values, log_folding),
        Codeword::Device(device) => {
            let nodes = device
                .commit(log_folding)
                .ok_or(Error::DeviceFailed { stage: "fold tree" })?;
            CodewordCommitment::from_device(device, nodes, log_folding)
        }
        // A successor is always held.
        Codeword::Source(_) | Codeword::Streamed { .. } => Err(Error::DeviceFailed {
            stage: "committing a successor held as a stack",
        }),
    }
}

/// The value the last fold leaves behind.
fn first_value<N>(codeword: &Codeword<N>) -> Result<FieldElement<N>, Error>
where
    N: IsField + 'static,
{
    match codeword {
        Codeword::Host(values) => values.first().cloned().ok_or(Error::EmptyPolynomial),
        Codeword::Device(device) => device.first().ok_or(Error::DeviceFailed {
            stage: "final value",
        }),
        Codeword::Source(_) | Codeword::Streamed { .. } => Err(Error::DeviceFailed {
            stage: "the final value of a codeword held as a stack",
        }),
    }
}

/// The last round's openings: only the current codeword's blocks, since what
/// they fold to is the constant the prover sends.
///
/// Mirrors [`whir_round`]'s query draw, so both sides sample the same
/// positions.
fn final_openings<C, N, T>(
    current: &CodewordCommitment<C>,
    config: &RoundConfig,
    caps: RoundCaps,
    transcript: &mut T,
) -> Result<RoundProof<C, N>, Error>
where
    C: IsField + 'static,
    N: IsField,
    FieldElement<C>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
{
    let __wq_sample = crate::whir_split::mark();
    let queries: Vec<usize> = (0..config.num_queries)
        .map(|_| transcript.sample_u64(current.num_leaves() as u64) as usize)
        .collect();
    crate::whir_split::add(&crate::whir_split::QUERY_SAMPLE, __wq_sample);
    // ⛔ ONE `open_many` here, not two: the final round has no successor to
    // open. That is the `− 1` in arm F's `2R − 1`.
    Ok(RoundProof {
        current: current.open_round(&queries, caps)?,
        next: Vec::new(),
    })
}

/// Verifies `f(z) = y`.
pub fn verify<F, E, T>(
    proof: &ChainProof<F, E>,
    root: &Commitment,
    z: &[FieldElement<E>],
    y: FieldElement<E>,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    verify_weighted::<F, E, T, _>(
        proof,
        root,
        |alphas: &[FieldElement<E>]| eq_eval(z, alphas),
        y,
        z.len(),
        domain,
        config,
        transcript,
    )
}

/// Verifies `Σ_x w(x)·f(x) = y`.
///
/// `weight_at` is the weight's closed form, evaluated at the concatenation of
/// every round's challenges.
#[allow(clippy::too_many_arguments)]
pub fn verify_weighted<'a, F, E, T, W>(
    proof: &'a ChainProof<F, E>,
    root: &'a Commitment,
    weight_at: W,
    y: FieldElement<E>,
    num_vars: usize,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    W: FnOnce(&[FieldElement<E>]) -> Result<FieldElement<E>, Error>,
{
    verify_chain::<F, E, T, W>(
        proof,
        core::slice::from_ref(root),
        1,
        None,
        weight_at,
        y,
        num_vars,
        domain,
        config,
        transcript,
    )
}

/// Verifies ONE chain over a run of `roots.len() = P'` stacked polynomials
/// ([`GroupFold::Indexed`]): `Σ_x Σ_p eq(y, p)·w_p(x)·f_p(x)
/// = y_claim`, round 0 over the `P'` trees at one position set.
///
/// `num_vars` is a polynomial's, without the index. `weight_at` is the
/// weight's closed form at the chain's challenges in binding order, `n + m` of
/// them: round 0's `k0` data challenges, its `m` index challenges `ρ`, then
/// every later round's. A run of one is [`verify_weighted`], byte for byte.
#[allow(clippy::too_many_arguments)]
pub fn verify_grouped<'a, F, E, T, W>(
    proof: &'a ChainProof<F, E>,
    roots: &'a [Commitment],
    weight_at: W,
    y: FieldElement<E>,
    num_vars: usize,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    W: FnOnce(&[FieldElement<E>]) -> Result<FieldElement<E>, Error>,
{
    verify_chain::<F, E, T, W>(
        proof,
        roots,
        roots.len(),
        None,
        weight_at,
        y,
        num_vars,
        domain,
        config,
        transcript,
    )
}

/// [`verify_grouped`] of a run of `polys ≥ 2` polynomials committed as ONE
/// joint tree under `root` ([`Round0Trees::One`]). `polys` is the caller's
/// derivation (`stacked_eval::index_chains`), never the proof's; a config
/// without one tree a run is refused before anything is read.
#[allow(clippy::too_many_arguments)]
pub fn verify_joint<'a, F, E, T, W>(
    proof: &'a ChainProof<F, E>,
    root: &'a Commitment,
    polys: usize,
    weight_at: W,
    y: FieldElement<E>,
    num_vars: usize,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    W: FnOnce(&[FieldElement<E>]) -> Result<FieldElement<E>, Error>,
{
    if config.format.round0 != Round0Trees::One || polys < 2 {
        return Err(Error::JointTreeUnsupported {
            group: config.format.group,
        });
    }
    verify_chain::<F, E, T, W>(
        proof,
        std::slice::from_ref(root),
        polys,
        None,
        weight_at,
        y,
        num_vars,
        domain,
        config,
        transcript,
    )
}

/// Two round-zero trees in role order: the carried stack and the native fixed prefix.
#[derive(Clone, Copy, Debug)]
pub struct JointPrefix {
    pub main_width: usize,
    pub fixed_vars: usize,
}

impl JointPrefix {
    pub fn lift<F: IsFFTField + IsPrimeField>(
        self,
        main_vars: usize,
        main: &Domain<F>,
        fixed: &Domain<F>,
        config: &ChainConfig,
    ) -> Result<usize, Error> {
        let lift = main_vars
            .checked_sub(self.fixed_vars)
            .ok_or(Error::JointPrefix(
                "fixed stack is taller than the main stack",
            ))?;
        let k = config
            .schedule(main_vars)
            .first()
            .copied()
            .ok_or(Error::JointPrefix("empty main stack"))?;
        if !(1..MAX_INDEX_POLYS).contains(&self.main_width)
            || config.format.round0 != Round0Trees::One
            || !matches!(config.format.rounds, RoundForm::Whir(_))
            || config.schedule(main_vars).len() < 2
            || config.final_round(main_vars).is_some_and(|(r, _)| r == 0)
            || lift > k
            || config.schedule(self.fixed_vars).first() != Some(&k)
            || main.log_size() != main_vars + config.log_blowup
            || fixed.log_size() != self.fixed_vars + config.log_blowup
            || main.generator().pow(1u64 << lift) != *fixed.generator()
            || main.log_size() >= usize::BITS as usize
        {
            return Err(Error::JointPrefix("unsupported round-zero geometry"));
        }
        check_index_domain(
            main_vars,
            index_vars(self.main_width + 1),
            config.log_blowup,
            F::TWO_ADICITY as usize,
        )?;
        Ok(lift)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_joint_prefix<'a, F, E, T, W>(
    proof: &'a ChainProof<F, E>,
    roots: &'a [Commitment; 2],
    prefix: JointPrefix,
    weight_at: W,
    y: FieldElement<E>,
    num_vars: usize,
    domain: &Domain<F>,
    fixed_domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    W: FnOnce(&[FieldElement<E>]) -> Result<FieldElement<E>, Error>,
{
    prefix.lift(num_vars, domain, fixed_domain, config)?;
    verify_chain::<F, E, T, W>(
        proof,
        roots,
        prefix.main_width + 1,
        Some(prefix),
        weight_at,
        y,
        num_vars,
        domain,
        config,
        transcript,
    )
}

/// Where a round's openings may be which variant:
/// [`RoundOpenings::BaseGrouped`] exactly at round 0 of a chain over `P' ≥ 2`
/// (final or not), [`RoundOpenings::Base`] exactly at round 0 of a chain over
/// one polynomial, [`RoundOpenings::Extension`] after round 0. A one-polynomial
/// chain's refusals are today's.
///
/// Under one tree a run, [`RoundOpenings::BaseJoint`] takes
/// [`RoundOpenings::BaseGrouped`]'s place exactly: `joint` says the run is
/// committed as one tree, a verifier constant.
fn check_variant<F: IsField, E: IsField>(
    r: usize,
    grouped: bool,
    joint: bool,
    openings: &RoundOpenings<F, E>,
) -> Result<(), Error> {
    match (openings, r == 0, grouped) {
        (RoundOpenings::BaseGrouped(_), true, true) if !joint => Ok(()),
        (RoundOpenings::BaseJoint(_), true, true) if joint => Ok(()),
        (RoundOpenings::BaseGrouped(_) | RoundOpenings::BaseJoint(_), _, _)
        | (RoundOpenings::Base(_), true, true) => {
            Err(Error::GroupedShape(GroupedShape::Variant { round: r }))
        }
        // Only the first round's current codeword is base-field. Said here
        // rather than left to a Merkle check failing on the byte width.
        (RoundOpenings::Base(_), first, _) | (RoundOpenings::Extension(_), first, _)
            if first != matches!(openings, RoundOpenings::Base(_)) =>
        {
            Err(Error::RoundCountMismatch {
                expected: 0,
                got: r,
            })
        }
        _ => Ok(()),
    }
}

/// The opening chains this process has verified ([`verify_chain`] calls): an accounting count
/// (a file's chain inventory is the difference across its verification).
pub static CHAINS_VERIFIED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`verify_weighted`] and [`verify_grouped`]: one chain over `roots.len()`
/// polynomials. At one polynomial every check and every transcript call is
/// [`verify_weighted`]'s as it was.
#[allow(clippy::too_many_arguments)]
fn verify_chain<'a, F, E, T, W>(
    proof: &'a ChainProof<F, E>,
    roots: &'a [Commitment],
    width: usize,
    prefix: Option<JointPrefix>,
    weight_at: W,
    y: FieldElement<E>,
    num_vars: usize,
    domain: &Domain<F>,
    config: &ChainConfig,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
    W: FnOnce(&[FieldElement<E>]) -> Result<FieldElement<E>, Error>,
{
    CHAINS_VERIFIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _phase = math::opcount::phase(math::opcount::p::ROUND_SUMCHECK);
    // A chain over no variable runs no round, so it would open no tree: the
    // closing equation alone would then accept any claimed value against any
    // root. Refused, before anything is read.
    if num_vars == 0 {
        return Err(Error::ChainWithoutVariables);
    }
    check_round0_trees(&config.format)?;
    let each = width >= 2 && prefix.is_none() && config.format.round0 == Round0Trees::Each;
    check_path_form(&config.format, each)?;
    check_round_form(config)?;
    check_round_form_union(config, num_vars)?;
    // The domain is the caller's: held to the configuration's rate here.
    if domain.log_size() != num_vars + config.log_blowup {
        return Err(Error::DomainRateMismatch {
            expected: num_vars + config.log_blowup,
            got: domain.log_size(),
        });
    }
    // The run's width, and with it the index, are the caller's derivation
    // (`stacked_eval::index_chains`) — never the proof's. A run of `P' ≥ 2`
    // under one tree a run has ONE root; every other chain one a polynomial.
    let grouped = width >= 2;
    let joint = grouped && config.format.round0 == Round0Trees::One && prefix.is_none();
    let trees = if prefix.is_some() {
        2
    } else if joint {
        1
    } else {
        width
    };
    let Some(root) = roots
        .first()
        .filter(|_| width <= MAX_INDEX_POLYS && roots.len() == trees)
    else {
        return Err(Error::GroupedShape(GroupedShape::RunWidth { polys: width }));
    };
    let index = index_vars(width);
    if grouped {
        check_index_domain(num_vars, index, config.log_blowup, F::TWO_ADICITY as usize)?;
    }
    // The folds — and so the trees, their caps and the round count — are the
    // per-polynomial chain's; round 0 alone carries `m` more messages.
    let schedule = config.schedule(num_vars);
    let messages = config.index_schedule(num_vars, index);
    if proof.rounds.len() != schedule.len() {
        return Err(Error::RoundCountMismatch {
            expected: schedule.len(),
            got: proof.rounds.len(),
        });
    }

    // Under [`PathForm::Frontier`]: the nodes no tree has taken yet. Each tree takes its own from
    // the front as its positions are drawn, and none may be left at the end.
    let mut nodes: Option<&[Commitment]> = match config.format.paths {
        PathForm::Capped => None,
        PathForm::Frontier => Some(proof.frontier()?),
    };
    let mut claim = y;
    let mut alphas: Vec<FieldElement<E>> = Vec::with_capacity(num_vars + index);
    // Tree 0 is authenticated by the cap round 0's first current opening
    // carries; every later tree by the check the round that committed it
    // returned. A verifier constant per tree, derived from the config alone.
    // A grouped round 0 has `P'` trees 0, each today's tree 0.
    let caps = config.tree_caps(num_vars);
    // Which nonce slots the proof carries: a verifier constant too.
    let layout = config.format.nonces;
    // Round-0 trees put their leaves in the chain's order; every later tree is
    // a successor's, natural.
    let mut current: TreeCheck<'a> = TreeCheck::Owner {
        root,
        cap_height: caps[0],
        leaves: config.format.leaves,
    };
    let round0_trees: Vec<TreeCheck<'a>> = if grouped && !joint {
        roots
            .iter()
            .enumerate()
            .map(|(i, root)| TreeCheck::Owner {
                root,
                cap_height: if let Some(p) = prefix.filter(|_| i == 1) {
                    caps[0].min(p.fixed_vars + config.log_blowup - schedule[0])
                } else {
                    caps[0]
                },
                leaves: config.format.leaves,
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut current_domain = domain.clone();
    // Each round's out-of-domain claim, and how many variables were bound when
    // it entered the weight — the challenges after that are where its `eq`
    // lands.
    let mut ood: Vec<(FieldElement<E>, Vec<FieldElement<E>>, usize)> = Vec::new();
    // Under the round form, each query's shift claim the same way: its
    // `γ^{j+1}`, its point `pow(y_j)` and the variables bound when it entered.
    let mut shift: Vec<(FieldElement<E>, Vec<FieldElement<E>>, usize)> = Vec::new();
    // Each round's query count and, under the round form, its domain's
    // shrink: verifier constants of the config, never the proof's.
    let round_queries = config.round_queries(num_vars);
    // Under `FinalPoly::Vars`, from the config alone: the final round, the
    // polynomial it sent, and the challenges of the sumcheck rounds after it.
    let final_at = config.final_round(num_vars);
    let mut final_poly: Option<Mle<E>> = None;
    let mut tail_alphas: Vec<FieldElement<E>> = Vec::new();

    for (r, (round, (&k, &sent))) in proof
        .rounds
        .iter()
        .zip(schedule.iter().zip(&messages))
        .enumerate()
    {
        if round.sumcheck.len() != sent {
            if grouped && r == 0 {
                return Err(Error::GroupedShape(GroupedShape::Round0Messages {
                    expected: sent,
                    got: round.sumcheck.len(),
                }));
            }
            return Err(Error::RoundCountMismatch {
                expected: k,
                got: round.sumcheck.len(),
            });
        }
        check_variant(r, grouped, joint, &round.openings)?;
        check_nonce::<E, T>(
            transcript,
            config.grind.folding,
            round.nonces.folding,
            layout,
        )?;
        // The weight raises the degree of the plain `f` term to two.
        let group = sumcheck::verify_rounds(&round.sumcheck, claim, 2, transcript)?;
        claim = group.expected_evaluation;
        // Round 0 of a grouped chain bound its index last: `ρ` folds no block.
        let (data, rho) = group.point.split_at(k);

        let mut next_domain = current_domain.clone();
        for _ in 0..k {
            next_domain = next_domain.squared()?;
        }
        // The successor's domain: round `r`'s squared `shrink_of(k)` times.
        let mut successor_domain = current_domain.clone();
        for _ in 0..config.shrink_of(k) {
            successor_domain = successor_domain.squared()?;
        }
        let bound = alphas.len() + group.point.len();

        let round_config = RoundConfig {
            num_queries: if round_form_fault(RoundFormFault::QueriesFromProof) {
                opening_count(&round.openings)
            } else {
                round_queries[r]
            },
            log_folding: k,
        };
        if let Some((final_r, rem)) = final_at
            && r >= final_r
        {
            // No successor and no out-of-domain point from the final round on.
            if round.next_root.is_some() || round.ood_value.is_some() || round.nonces.ood != 0 {
                return Err(Error::RoundCountMismatch {
                    expected: final_r,
                    got: r,
                });
            }
            let RoundOpenings::Extension(openings) = &round.openings else {
                return Err(Error::RoundCountMismatch {
                    expected: 0,
                    got: r,
                });
            };
            if r > final_r {
                // A sumcheck round alone: no query, no block, no nonce.
                if !openings.current.is_empty()
                    || !openings.next.is_empty()
                    || round.nonces.query != 0
                {
                    return Err(Error::QueryCountMismatch {
                        expected: 0,
                        got: openings.current.len() + openings.next.len(),
                    });
                }
                tail_alphas.extend(group.point.iter().cloned());
            } else {
                // The final round: one successor block, the polynomial's
                // `2^rem` values with no path, absorbed before the queries;
                // every queried block folds to the polynomial's encoding at
                // its folded position.
                let [sent_poly] = openings.next.as_slice() else {
                    return Err(Error::QueryCountMismatch {
                        expected: 1,
                        got: openings.next.len(),
                    });
                };
                if !sent_poly.proof.merkle_path.is_empty() || sent_poly.values.len() != 1 << rem {
                    return Err(Error::VariableCountMismatch {
                        expected: rem,
                        got: sent_poly.values.len(),
                    });
                }
                let _phase = math::opcount::phase(math::opcount::p::FINAL_POLY);
                for value in &sent_poly.values {
                    transcript.append_field_element(value);
                }
                check_nonce::<E, T>(transcript, config.grind.query, round.nonces.query, layout)?;
                let poly = Mle::new(sent_poly.values.clone())?;
                let generator = next_domain.generator().clone();
                verify_final_against::<F, E, E, T>(
                    &openings.current,
                    current,
                    &current_domain,
                    data,
                    &round_config,
                    |q| {
                        let _phase = math::opcount::phase(math::opcount::p::Q_FINAL);
                        let y = generator.pow(q as u64).to_extension::<E>();
                        poly.evaluate_on_host(&ood_point(&y, rem))
                    },
                    nodes.as_mut(),
                    transcript,
                )?;
                final_poly = Some(poly);
            }
            alphas.extend(group.point);
            current_domain = next_domain;
            continue;
        }
        match (
            &round.next_root,
            round.ood_value.as_ref(),
            schedule.get(r + 1),
        ) {
            (Some(next_root), Some(y0), Some(_)) => {
                round_form_round::<F, E, T>(
                    RoundFormRound {
                        r,
                        round,
                        next_root,
                        y0,
                        width,
                        current,
                        round0_trees: &round0_trees,
                        prefix: if r == 0 { prefix } else { None },
                        current_domain: &current_domain,
                        folded_domain: &next_domain,
                        successor_domain: &successor_domain,
                        data,
                        rho,
                        n_next: num_vars + index - bound,
                        bound,
                        layout,
                    },
                    config,
                    &round_config,
                    &mut claim,
                    &mut ood,
                    &mut shift,
                    nodes.as_mut(),
                    transcript,
                )?;
                // The successor's tree is opened first by round `r + 1`,
                // which authenticates its cap there.
                current = TreeCheck::Owner {
                    root: next_root,
                    cap_height: caps[r + 1],
                    leaves: LeafOrder::Natural,
                };
            }
            (None, None, None) => {
                // No successor, so no out-of-domain grind: the slot is never
                // spent.
                check_unspent(layout, round.nonces.ood)?;
                transcript.append_field_element(&proof.final_value);
                check_nonce::<E, T>(transcript, config.grind.query, round.nonces.query, layout)?;
                match &round.openings {
                    RoundOpenings::Base(openings) => verify_final::<F, F, E, T>(
                        openings,
                        current,
                        &current_domain,
                        data,
                        &round_config,
                        &proof.final_value,
                        nodes.as_mut(),
                        transcript,
                    )?,
                    RoundOpenings::Extension(openings) => verify_final::<F, E, E, T>(
                        openings,
                        current,
                        &current_domain,
                        data,
                        &round_config,
                        &proof.final_value,
                        nodes.as_mut(),
                        transcript,
                    )?,
                    // A fixed prefix under the frontier whose round 0 is the last: no format has
                    // one, and the check below reads paths.
                    RoundOpenings::BaseGrouped(_) if nodes.is_some() => {
                        return Err(Error::FrontierShape(
                            "a grouped round 0 that ends the chain",
                        ));
                    }
                    RoundOpenings::BaseGrouped(openings) => {
                        whir_round::verify_grouped::<F, E, T>(
                            openings,
                            &round0_trees,
                            whir_round::GroupedEnd::Final(&proof.final_value),
                            &current_domain,
                            data,
                            rho,
                            &round_config,
                            &mut Vec::new(),
                            transcript,
                        )?;
                    }
                    RoundOpenings::BaseJoint(openings) => {
                        whir_round::verify_joint::<F, E, T>(
                            openings,
                            current,
                            width,
                            whir_round::GroupedEnd::Final(&proof.final_value),
                            &current_domain,
                            data,
                            rho,
                            &round_config,
                            &mut Vec::new(),
                            nodes.as_mut(),
                            transcript,
                        )?;
                    }
                }
            }
            // A successor or an out-of-domain value where the schedule ends, or
            // one missing where it does not.
            _ => {
                return Err(Error::RoundCountMismatch {
                    expected: schedule.len(),
                    got: r,
                });
            }
        }

        alphas.extend(group.point);
        current_domain = successor_domain;
    }
    if let Some(left) = nodes.filter(|left| !left.is_empty()) {
        return Err(Error::FrontierLeftover { nodes: left.len() });
    }

    let _weight_phase = math::opcount::phase(math::opcount::p::FINAL_WEIGHT);
    // The accumulated weight at the full challenge point: the caller's own,
    // plus each round's batched `eq` over the challenges that came after it —
    // its out-of-domain claim's and, under the round form, every shift
    // claim's.
    let mut weight = weight_at(&alphas)?;
    if !round_form_fault(RoundFormFault::OodNotInWeight) {
        for (gamma, point, bound) in &ood {
            weight += gamma * eq_eval(point, &alphas[*bound..])?;
        }
    }
    if !round_form_fault(RoundFormFault::ShiftClaimsNotInWeight) {
        let _phase = math::opcount::phase(math::opcount::p::Q_CLAIM);
        for (scale, point, bound) in &shift {
            weight += scale * eq_eval(point, &alphas[*bound..])?;
        }
    }

    // The wire: the sumcheck's residual is w(α)·f(α), and the fully folded
    // codeword is f(α). Both must name the same value.
    let required = weight
        .inv()
        .ok()
        .map(|inv| claim * inv)
        .ok_or(Error::DegenerateEvaluationPoint)?;
    if proof.final_value != required {
        return Err(Error::EvaluationMismatch);
    }
    // Under a final polynomial the value is the polynomial's at the tail's
    // challenges, never the prover's word alone.
    if let Some(poly) = &final_poly
        && poly.evaluate_on_host(&tail_alphas)? != proof.final_value
    {
        return Err(Error::EvaluationMismatch);
    }
    if final_at.is_some() != final_poly.is_some() {
        return Err(Error::RoundCountMismatch {
            expected: schedule.len(),
            got: proof.rounds.len(),
        });
    }

    Ok(())
}

/// What [`round_form_round`] reads of the round it checks.
struct RoundFormRound<'a, 'b, F: IsField + 'static, E: IsField + 'static> {
    r: usize,
    round: &'a ChainRound<F, E>,
    next_root: &'a Commitment,
    y0: &'a FieldElement<E>,
    /// The run's polynomials (the caller's derivation).
    width: usize,
    current: TreeCheck<'a>,
    round0_trees: &'b [TreeCheck<'a>],
    prefix: Option<JointPrefix>,
    current_domain: &'b Domain<F>,
    /// Round `r`'s domain squared `k_r` times: where its queries' points are.
    folded_domain: &'b Domain<F>,
    /// The successor's domain: round `r`'s squared `shrink_of(k_r)` times.
    successor_domain: &'b Domain<F>,
    data: &'b [FieldElement<E>],
    rho: &'b [FieldElement<E>],
    /// Variables round `r + 1`'s polynomial has.
    n_next: usize,
    /// Variables bound when this round's claims enter the weight.
    bound: usize,
    layout: NonceLayout,
}

/// The claims a chain's verifier collects: `(scale, point, bound)`.
type Claims<E> = Vec<(FieldElement<E>, Vec<FieldElement<E>>, usize)>;

/// ★ A round of the round form that commits a successor
/// ([`RoundForm::Whir`]), checked: the successor's root absorbed, its
/// out-of-domain point drawn (outside the SUCCESSOR's domain) and its answer
/// batched into the claim as today; then the round's `Q_r` positions drawn
/// over the current tree's blocks, the current tree — or the run's trees, or
/// its joint tree — opened there and NO successor block (a proof carrying one
/// is refused); each opened block folded at the round's challenges to `v_j`;
/// one `γ` drawn after every position; each `v_j` a claim `f_{r+1}(pow(y_j)) =
/// v_j` with `y_j = g^{q_j}`, `g` the folded domain's generator, weighted by
/// `γ^{j+1}`: `claim += γ^{j+1}·v_j`, and its `eq` joins the final weight.
#[allow(clippy::too_many_arguments)]
fn round_form_round<'a, F, E, T>(
    at: RoundFormRound<'a, '_, F, E>,
    config: &ChainConfig,
    round_config: &RoundConfig,
    claim: &mut FieldElement<E>,
    ood: &mut Claims<E>,
    shift: &mut Claims<E>,
    nodes: Option<&mut &[Commitment]>,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
    T: IsTranscript<E>,
{
    let _phase = math::opcount::phase(math::opcount::p::ROUND_OOD);
    let num_leaves = at.current_domain.size() >> round_config.log_folding;
    if round_form_fault(RoundFormFault::PositionsBeforeSuccessor) {
        let _ = whir_round::sample_queries(transcript, round_config.num_queries, num_leaves);
    }
    transcript.append_bytes(at.next_root);

    let z0: FieldElement<E> = transcript.sample_field_element();
    if round_form_fault(RoundFormFault::OodAgainstFoldedDomain) {
        let mut folded = at.current_domain.clone();
        for _ in 0..round_config.log_folding {
            folded = folded.squared()?;
        }
        require_out_of_domain::<F, E>(&z0, &folded)?;
    } else {
        require_out_of_domain::<F, E>(&z0, at.successor_domain)?;
    }
    let point = ood_point(&z0, at.n_next);
    transcript.append_field_element(at.y0);

    round_form_nonce::<E, T>(transcript, config.grind.ood, at.round.nonces.ood, at.layout)?;
    let gamma: FieldElement<E> = transcript.sample_field_element();
    *claim += &gamma * at.y0;
    ood.push((gamma, point, at.bound));

    round_form_nonce::<E, T>(
        transcript,
        config.grind.query,
        at.round.nonces.query,
        at.layout,
    )?;
    // The current tree alone: each query's fold value comes back as a claim.
    let mut folds: Vec<(usize, FieldElement<E>)> = Vec::new();
    match &at.round.openings {
        RoundOpenings::Base(openings) => {
            if !openings.next.is_empty() {
                return Err(Error::SuccessorOpened { round: at.r });
            }
            folds = round_form_folds::<F, F, E, T>(
                &openings.current,
                at.current,
                at.current_domain,
                at.data,
                round_config,
                nodes,
                transcript,
            )?;
        }
        RoundOpenings::Extension(openings) => {
            if !openings.next.is_empty() {
                return Err(Error::SuccessorOpened { round: at.r });
            }
            folds = round_form_folds::<F, E, E, T>(
                &openings.current,
                at.current,
                at.current_domain,
                at.data,
                round_config,
                nodes,
                transcript,
            )?;
        }
        // A grouped or joint round 0 with no successor block: the shape check
        // inside refuses one (`GroupedShape::SuccessorBlocks`).
        RoundOpenings::BaseGrouped(openings) if at.prefix.is_some() => {
            let prefix = at
                .prefix
                .ok_or(Error::JointPrefix("missing prefix geometry"))?;
            whir_round::verify_joint_prefix::<F, E, T>(
                openings,
                at.round0_trees,
                prefix,
                config.log_blowup,
                at.current_domain,
                at.data,
                at.rho,
                round_config,
                &mut folds,
                nodes,
                transcript,
            )?;
        }
        RoundOpenings::BaseGrouped(openings) => {
            whir_round::verify_grouped::<F, E, T>(
                openings,
                at.round0_trees,
                whir_round::GroupedEnd::Claims,
                at.current_domain,
                at.data,
                at.rho,
                round_config,
                &mut folds,
                transcript,
            )?;
        }
        RoundOpenings::BaseJoint(openings) => {
            whir_round::verify_joint::<F, E, T>(
                openings,
                at.current,
                at.width,
                whir_round::GroupedEnd::Claims,
                at.current_domain,
                at.data,
                at.rho,
                round_config,
                &mut folds,
                nodes,
                transcript,
            )?;
        }
    }

    let gamma: FieldElement<E> = transcript.sample_field_element();
    let _claim_phase = math::opcount::phase(math::opcount::p::Q_CLAIM);
    let mut power = gamma.clone();
    for (q, value) in folds {
        let scale = if round_form_fault(RoundFormFault::ReuseGammaPower) {
            gamma.clone()
        } else {
            power.clone()
        };
        power *= &gamma;
        if round_form_fault(RoundFormFault::DropShiftClaims) {
            continue;
        }
        let place = if round_form_fault(RoundFormFault::ShiftPointUnfolded) {
            at.current_domain
        } else {
            at.folded_domain
        };
        let mut point = shift_points::<F, E>(place, &[q], at.n_next)
            .pop()
            .ok_or(Error::EmptyPolynomial)?;
        if round_form_fault(RoundFormFault::ShiftPointOneSquaringShort) && point.len() >= 2 {
            let short = point[point.len() - 2].clone();
            *point.last_mut().expect("two coordinates") = short;
        }
        *claim += &scale * &value;
        shift.push((scale, point, at.bound));
    }
    Ok(())
}

/// How many current-tree openings a round's proof carries — what a verifier
/// would read as `Q` if it took it from the proof (a test fault only).
fn opening_count<F: IsField, E: IsField>(openings: &RoundOpenings<F, E>) -> usize {
    match openings {
        RoundOpenings::Base(p) => p.current.len(),
        RoundOpenings::Extension(p) => p.current.len(),
        RoundOpenings::BaseGrouped(p) => p.current.len(),
        RoundOpenings::BaseJoint(p) => p.current.len(),
    }
}

/// The round form's current-tree queries of one tree: exactly `Q_r` openings,
/// each authenticated at its position, each block folded at the round's
/// challenges. Returns `(position, fold value)` in query order.
///
/// ⚠ ORDER. The count is checked before any opening is indexed or any cap is
/// read, as [`verify_final_against`] does.
fn round_form_folds<'a, F, C, N, T>(
    current_openings: &'a [crate::whir_commit::CosetOpening<C>],
    current: TreeCheck<'a>,
    current_domain: &Domain<F>,
    alphas: &[FieldElement<N>],
    config: &RoundConfig,
    nodes: Option<&mut &[Commitment]>,
    transcript: &mut T,
) -> Result<Vec<(usize, FieldElement<N>)>, Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<C> + IsSubFieldOf<N>,
    C: IsField + IsSubFieldOf<N> + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
{
    if current_openings.len() != config.num_queries {
        return Err(Error::QueryCountMismatch {
            expected: config.num_queries,
            got: current_openings.len(),
        });
    }
    let num_leaves = current_domain.size() >> config.log_folding;
    let depth = num_leaves.trailing_zeros() as usize;
    let Some(first) = current_openings.first() else {
        return Ok(Vec::new());
    };
    let positions = whir_round::sample_queries(transcript, config.num_queries, num_leaves);
    match nodes {
        Some(nodes) => {
            whir_round::check_frontier(&current, depth, &positions, current_openings, nodes)?;
        }
        None => {
            let (check, first_siblings) = current.open::<C>(depth, first)?;
            for (i, (&q, opening)) in positions.iter().zip(current_openings).enumerate() {
                let siblings = if i == 0 {
                    first_siblings
                } else {
                    opening.proof.merkle_path.as_slice()
                };
                let at = current.position(q, depth);
                if !verify_opening_capped::<C>(&check, at, opening, siblings) {
                    return Err(Error::OpeningRejected { query: i });
                }
            }
        }
    }
    let _phase = math::opcount::phase(math::opcount::p::Q_FOLD);
    positions
        .into_iter()
        .zip(current_openings)
        .map(|(q, opening)| {
            let folded = fold_coset::<F, C, N>(&opening.values, current_domain, q, alphas)?;
            Ok((q, folded))
        })
        .collect()
}

/// The last round: every queried block must fold to the constant that was sent.
#[allow(clippy::too_many_arguments)]
fn verify_final<'a, F, C, N, T>(
    openings: &'a RoundProof<C, N>,
    current: TreeCheck<'a>,
    current_domain: &Domain<F>,
    alphas: &[FieldElement<N>],
    config: &RoundConfig,
    final_value: &FieldElement<N>,
    nodes: Option<&mut &[Commitment]>,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<C> + IsSubFieldOf<N>,
    C: IsField + IsSubFieldOf<N> + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
{
    if !openings.next.is_empty() {
        return Err(Error::QueryCountMismatch {
            expected: config.num_queries,
            got: openings.current.len(),
        });
    }
    verify_final_against::<F, C, N, T>(
        &openings.current,
        current,
        current_domain,
        alphas,
        config,
        |_| Ok(final_value.clone()),
        nodes,
        transcript,
    )
}

/// The final round's queries: every queried block of the current codeword must
/// fold to `expected(q)` — the constant the prover sent, or under
/// [`FinalPoly::Vars`] the sent polynomial's encoding at the folded position.
#[allow(clippy::too_many_arguments)]
fn verify_final_against<'a, F, C, N, T>(
    current_openings: &'a [crate::whir_commit::CosetOpening<C>],
    current: TreeCheck<'a>,
    current_domain: &Domain<F>,
    alphas: &[FieldElement<N>],
    config: &RoundConfig,
    expected: impl Fn(usize) -> Result<FieldElement<N>, Error>,
    nodes: Option<&mut &[Commitment]>,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<C> + IsSubFieldOf<N>,
    C: IsField + IsSubFieldOf<N> + 'static,
    N: IsField + 'static,
    FieldElement<C>: AsBytes + Sync + Send,
    T: IsTranscript<N>,
{
    if current_openings.len() != config.num_queries {
        return Err(Error::QueryCountMismatch {
            expected: config.num_queries,
            got: current_openings.len(),
        });
    }
    let num_leaves = current_domain.size() >> config.log_folding;
    let depth = num_leaves.trailing_zeros() as usize;
    // The tree's check, built once from its first opening, after the count
    // guard above, so indexing it never panics. With no openings there is nothing to check.
    let Some(first) = current_openings.first() else {
        return Ok(());
    };
    // Drawn before any opening is checked: nothing below touches the transcript.
    let positions = whir_round::sample_queries(transcript, config.num_queries, num_leaves);
    let capped = match nodes {
        Some(nodes) => {
            whir_round::check_frontier(&current, depth, &positions, current_openings, nodes)?;
            None
        }
        None => Some(current.open::<C>(depth, first)?),
    };

    for (i, (&q, opening)) in positions.iter().zip(current_openings).enumerate() {
        if let Some((check, first_siblings)) = &capped {
            let siblings = if i == 0 {
                first_siblings
            } else {
                opening.proof.merkle_path.as_slice()
            };
            let at = current.position(q, depth);
            if !verify_opening_capped::<C>(check, at, opening, siblings) {
                return Err(Error::OpeningRejected { query: i });
            }
        }
        let _phase = math::opcount::phase(math::opcount::p::Q_FOLD);
        if fold_coset::<F, C, N>(&opening.values, current_domain, q, alphas)? != expected(q)? {
            return Err(Error::FoldInconsistent { query: i });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whir_hash::WhirTranscriptHash;
    /// The block's BLAKE3 sponge (`whir_hash::WhirTranscriptHash`) beside the
    /// BLAKE3 trees, as production pairs them; the crate default is keccak.
    type DefaultTranscript<E> =
        crypto::fiat_shamir::default_transcript::DefaultTranscript<E, WhirTranscriptHash>;
    use math::field::goldilocks::GoldilocksField as F;

    type FE = FieldElement<F>;

    /// ★ A format under [`PathForm::Capped`] feeds a hasher the bytes it fed before the field, the
    /// derived `Hash` of the ten others (verifier keys are found by them); equal formats feed the
    /// same bytes, and two that differ in `paths` alone do not, nor does one's text begin with the
    /// other's and go on with a length.
    #[test]
    fn a_formats_hash_names_its_paths_only_when_they_are_not_todays() {
        use std::hash::{Hash, Hasher};
        #[derive(Default)]
        struct Fed(Vec<u8>);
        impl Hasher for Fed {
            fn write(&mut self, bytes: &[u8]) {
                self.0.extend_from_slice(bytes);
            }
            fn finish(&self) -> u64 {
                0
            }
        }
        fn fed(value: &impl Hash) -> Vec<u8> {
            let mut out = Fed::default();
            value.hash(&mut out);
            out.0
        }
        let mut other = ChainFormat::DEFAULT;
        other.stack = StackVars::LEGACY;
        other.round0 = Round0Trees::One;
        for capped in [ChainFormat::default(), ChainFormat::DEFAULT, other] {
            let ChainFormat {
                cap,
                folds,
                stack,
                nonces,
                argue,
                group,
                leaves,
                round0,
                final_poly,
                rounds,
                paths: PathForm::Capped,
            } = capped
            else {
                panic!("today's paths");
            };
            // A tuple's `Hash` is its fields' in turn, as the derived one is.
            let before = fed(&(
                (cap, folds, stack, nonces, argue),
                (group, leaves, round0, final_poly, rounds),
            ));
            assert_eq!(fed(&capped), before);
            let mut frontier = capped;
            frontier.paths = PathForm::Frontier;
            assert_ne!(capped, frontier);
            let rest = fed(&frontier);
            let rest = rest.strip_prefix(&before[..]).expect("the same ten first");
            assert!(rest.starts_with(b"ChainFormat.paths"));
            let next = u64::from_ne_bytes(rest[..8].try_into().unwrap());
            assert!(next > u64::from(u32::MAX), "a length could be {next}");
            // Equal formats, built apart.
            let mut again = frontier;
            again.paths = PathForm::Capped;
            assert_eq!((again, fed(&again)), (capped, before));
            again.paths = PathForm::Frontier;
            assert_eq!((again, fed(&again)), (frontier, fed(&frontier)));
        }
    }

    fn transcript() -> DefaultTranscript<F> {
        DefaultTranscript::<F>::new(b"whir-chain-test")
    }

    /// ★ On a card, the message a chain's rounds leave reads back in ONE copy
    /// as exactly the values the per-point evaluation gives, cube index by
    /// cube index, and the final round's message (`message_values`) takes
    /// that copy. Box tier: without a card the opening stays on the host and
    /// the test fails rather than pass there.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a card; box tier"]
    fn a_card_message_reads_back_as_its_per_point_values() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext3;
        type X = FieldElement<Ext3>;
        // The card's opening threshold, folded down to a final round's 2^9.
        let (n, rem) = (12usize, 9usize);
        let word = |i: u64, k: u64| {
            FE::from(
                i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(k.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    >> 1,
            )
        };
        let message = Mle::new((0..1u64 << n).map(|i| word(i, 0)).collect()).expect("message");
        let weight = Mle::new(
            (0..1u64 << n)
                .map(|i| X::new([word(i, 1), word(i, 2), word(i, 3)]))
                .collect(),
        )
        .expect("weight");
        let mut factors = Factors::<F, Ext3>::new(&message, weight).expect("factors");
        assert!(
            matches!(factors, Factors::Device(_)),
            "no card took the opening: this test needs one"
        );
        let mut t = DefaultTranscript::<Ext3>::new(b"card-message-read-back");
        factors.rounds(n - rem, &mut t).expect("rounds");
        let read = factors
            .device_message()
            .expect("reads back")
            .expect("the factors are on the card");
        assert_eq!(read.num_vars(), rem);
        for i in 0..1usize << rem {
            let each = factors
                .evaluate_message(&hypercube_point::<Ext3>(i, rem))
                .expect("evaluates");
            assert_eq!(read.evals()[i], each, "cube index {i}");
        }
        let values = message_values(&mut factors, rem).expect("the final round's values");
        assert_eq!(values.evals(), read.evals());
    }

    /// ★ CARD PARITY OF THE ROUND FORM'S WEIGHT KERNEL: the same factors on
    /// the card and on the host, after the same group of rounds, gain the
    /// same `Q` shift claims (the round form's points, repeats among them):
    /// the card's weight, read back, is the host's value for value, and the
    /// next group's sumcheck messages agree. One batch counted on the card.
    /// Box tier: without a card the factors stay on the host and the test
    /// fails rather than pass there.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a card; box tier"]
    fn the_card_shift_claims_weight_is_the_hosts() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext3;
        type X = FieldElement<Ext3>;
        let word = |i: u64, k: u64| {
            FE::from(
                i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(k.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    >> 1,
            )
        };
        for (n, k, q) in [(14usize, 4usize, 57usize), (15, 6, 114), (13, 4, 3)] {
            let message = Mle::new((0..1u64 << n).map(|i| word(i, 0)).collect()).expect("message");
            let weight = Mle::new(
                (0..1u64 << n)
                    .map(|i| X::new([word(i, 1), word(i, 2), word(i, 3)]))
                    .collect(),
            )
            .expect("weight");
            let mut card = Factors::<F, Ext3>::new(&message, weight.clone()).expect("factors");
            assert!(
                matches!(card, Factors::Device(_)),
                "no card took the opening: this test needs one"
            );
            let mut host = Factors::<F, Ext3>::Host {
                weight,
                message: Mle::new(
                    message
                        .evals()
                        .iter()
                        .map(|v| v.to_extension::<Ext3>())
                        .collect(),
                )
                .expect("lifted"),
                field: core::marker::PhantomData,
            };
            let mut tc = DefaultTranscript::<Ext3>::new(b"card-shift-claims");
            let mut th = DefaultTranscript::<Ext3>::new(b"card-shift-claims");
            let (card_rounds, _) = card.rounds(k, &mut tc).expect("card rounds");
            let (host_rounds, _) = host.rounds(k, &mut th).expect("host rounds");
            let messages = |rounds: &[SumcheckRoundProof<Ext3>]| -> Vec<X> {
                rounds.iter().flat_map(|r| r.evaluations.clone()).collect()
            };
            assert_eq!(
                messages(&card_rounds),
                messages(&host_rounds),
                "n {n}: the first group"
            );
            // The round form's points over the folded domain of a 2^(n+1)
            // codeword, two of them repeated.
            let folded = Domain::<F>::new(n + 1 - k).expect("domain");
            let mut positions: Vec<usize> =
                (0..q).map(|j| (j * 7919 + 13) % folded.size()).collect();
            if q > 3 {
                positions[3] = positions[1];
            }
            let points = shift_points::<F, Ext3>(&folded, &positions, n - k);
            let gamma = X::new([word(5, 9), word(6, 9), word(7, 9)]);
            let scales = shift_scales(&gamma, q);
            let before = crate::gpu::shift_claim_batches();
            card.add_shift_claims(&points, &scales)
                .expect("card claims");
            host.add_shift_claims(&points, &scales)
                .expect("host claims");
            assert_eq!(
                crate::gpu::shift_claim_batches(),
                before + 1,
                "one batch on the card"
            );
            let Factors::Device(device) = &mut card else {
                unreachable!()
            };
            let card_weight = device.weight_to_host::<Ext3>().expect("read back");
            let Factors::Host { weight, .. } = &host else {
                unreachable!()
            };
            assert_eq!(card_weight.len(), weight.len());
            for (i, (c, h)) in card_weight.iter().zip(weight.evals()).enumerate() {
                assert_eq!(c, h, "n {n}, q {q}: weight index {i}");
            }
            let rest = (n - k).min(2);
            let (card_next, _) = card.rounds(rest, &mut tc).expect("card rounds");
            let (host_next, _) = host.rounds(rest, &mut th).expect("host rounds");
            assert_eq!(
                messages(&card_next),
                messages(&host_next),
                "n {n}: the group after the claims"
            );
        }
    }

    /// ★ CARD PARITY OF THE ROW-TILED CLAIM KERNEL (`LAMBDA_VM_CLAIMS_TILED`):
    /// the same factors on the card and on the host, after the same group of
    /// rounds, gain the same shift claims (repeats among them; a weight whose
    /// high half is shorter than a tile among the shapes): the card's weight
    /// through the row-tiled base-half kernel is the host's value for value,
    /// and the next group's sumcheck messages agree. THE MUTANT: the tiled
    /// path handing its kernel one point fewer gives another weight. Box tier.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a card; box tier"]
    fn the_card_tiled_shift_claims_weight_is_the_hosts() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext3;
        type X = FieldElement<Ext3>;
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::gpu::force_claims_tiled(None);
                crate::gpu::force_claims_tiled_drops_a_point(false);
            }
        }
        let _restore = Restore;
        crate::gpu::force_claims_tiled(Some(true));
        let word = |i: u64, k: u64| {
            FE::from(
                i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(k.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    >> 1,
            )
        };
        for mutant in [false, true] {
            crate::gpu::force_claims_tiled_drops_a_point(mutant);
            for (n, k, q) in [
                (14usize, 4usize, 57usize),
                (15, 6, 114),
                (13, 4, 3),
                (17, 4, 229),
                (13, 10, 5),
            ] {
                let message =
                    Mle::new((0..1u64 << n).map(|i| word(i, 0)).collect()).expect("message");
                let weight = Mle::new(
                    (0..1u64 << n)
                        .map(|i| X::new([word(i, 1), word(i, 2), word(i, 3)]))
                        .collect(),
                )
                .expect("weight");
                let mut card = Factors::<F, Ext3>::new(&message, weight.clone()).expect("factors");
                assert!(
                    matches!(card, Factors::Device(_)),
                    "no card took the opening: this test needs one"
                );
                let mut host = Factors::<F, Ext3>::Host {
                    weight,
                    message: Mle::new(
                        message
                            .evals()
                            .iter()
                            .map(|v| v.to_extension::<Ext3>())
                            .collect(),
                    )
                    .expect("lifted"),
                    field: core::marker::PhantomData,
                };
                let mut tc = DefaultTranscript::<Ext3>::new(b"card-tiled-claims");
                let mut th = DefaultTranscript::<Ext3>::new(b"card-tiled-claims");
                card.rounds(k, &mut tc).expect("card rounds");
                host.rounds(k, &mut th).expect("host rounds");
                let folded = Domain::<F>::new(n + 1 - k).expect("domain");
                let mut positions: Vec<usize> =
                    (0..q).map(|j| (j * 7919 + 13) % folded.size()).collect();
                if q > 3 {
                    positions[3] = positions[1];
                }
                let points = shift_points::<F, Ext3>(&folded, &positions, n - k);
                let gamma = X::new([word(5, 9), word(6, 9), word(7, 9)]);
                let scales = shift_scales(&gamma, q);
                let before = crate::gpu::shift_claim_tiled_batches();
                card.add_shift_claims(&points, &scales)
                    .expect("card claims");
                host.add_shift_claims(&points, &scales)
                    .expect("host claims");
                assert_eq!(
                    crate::gpu::shift_claim_tiled_batches(),
                    before + 1,
                    "n {n}: the row-tiled kernel took the batch"
                );
                let Factors::Device(device) = &mut card else {
                    unreachable!()
                };
                let card_weight = device.weight_to_host::<Ext3>().expect("read back");
                let Factors::Host { weight, .. } = &host else {
                    unreachable!()
                };
                let equal = card_weight.len() == weight.len()
                    && card_weight.iter().zip(weight.evals()).all(|(c, h)| c == h);
                if mutant {
                    assert!(!equal, "n {n}, q {q}: the mutant moves the weight");
                    continue;
                }
                assert!(equal, "n {n}, q {q}: the tiled weight is the host's");
                let rest = (n - k).min(2);
                let messages = |rounds: &[SumcheckRoundProof<Ext3>]| -> Vec<X> {
                    rounds.iter().flat_map(|r| r.evaluations.clone()).collect()
                };
                let (card_next, _) = card.rounds(rest, &mut tc).expect("card rounds");
                let (host_next, _) = host.rounds(rest, &mut th).expect("host rounds");
                assert_eq!(
                    messages(&card_next),
                    messages(&host_next),
                    "n {n}: after the claims"
                );
            }
        }
    }

    /// ★ CARD PARITY OF THE ROUND FORM'S BIGGER-DOMAIN ENCODE: a round-0
    /// codeword committed on the card and the factors opened there, after a
    /// group of `k` rounds, encode the bound message on the domain squared
    /// `s < k` times — `2^(k − s)` times the fold's size — as the host
    /// encodes it, value for value; then the same from that successor (an
    /// extension codeword on the card) one round later. Whatever the encode
    /// knob says. Box tier.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a card; box tier"]
    fn the_card_round_form_successor_is_the_host_encode() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext3;
        type X = FieldElement<Ext3>;
        let n = 16;
        let cfg = ChainConfig {
            log_blowup: 1,
            log_folding: 4,
            num_queries: 4,
            grind: GrindBits::default(),
            format: ChainFormat::DEFAULT,
        };
        for knob in [None, Some(false)] {
            crate::gpu::force_encode_successor(knob);
            let f = pseudo_mle(n, 3);
            let (commitment, domain) = commit::<F>(&f, &cfg, true).expect("commit");
            assert!(
                commitment.codeword().on_device(),
                "the card did not take the commit: this test needs one"
            );
            let weight = Mle::new(
                (0..1u64 << n)
                    .map(|i| X::from(i.wrapping_mul(0x9E37_79B9) >> 3))
                    .collect(),
            )
            .expect("weight");
            let mut factors = Factors::<F, Ext3>::new(&f, weight).expect("factors");
            assert!(
                matches!(factors, Factors::Device(_)),
                "the opening is on the card"
            );
            let mut t = DefaultTranscript::<Ext3>::new(b"card-round-form-encode");
            let mut held_domain = domain.clone();
            let mut held: Option<Codeword<Ext3>> = None;
            for (k, s) in [(4usize, 2usize), (4, 3)] {
                factors.rounds(k, &mut t).expect("rounds");
                let card = match &held {
                    None => factors.encode_successor_always(commitment.codeword(), s),
                    Some(codeword) => factors.encode_successor_always(codeword, s),
                }
                .expect("the card encodes the round form's successor");
                let card_values = card
                    .device()
                    .and_then(|d| d.values::<Ext3>())
                    .expect("read back");
                let mut target = held_domain.clone();
                for _ in 0..s {
                    target = target.squared().expect("domain");
                }
                let message = factors.device_message().expect("message").expect("on card");
                let host =
                    encode::<F, Ext3>(&lift_coefficients(&message), &target).expect("encode");
                assert_eq!(
                    card_values.len(),
                    target.size(),
                    "k {k}, s {s}: the bigger domain"
                );
                assert_eq!(card_values, host, "k {k}, s {s}, knob {knob:?}");
                held = Some(card);
                held_domain = target;
            }
        }
        crate::gpu::force_encode_successor(None);
    }

    fn config(log_folding: usize) -> ChainConfig {
        ChainConfig {
            log_blowup: 2,
            log_folding,
            num_queries: 3,
            grind: GrindBits::default(),
            format: ChainFormat::DEFAULT,
        }
    }

    /// Deterministic pseudo-random values; the seed is mixed before the shift so
    /// nearby seeds cannot collapse to the same polynomial.
    fn pseudo_mle(num_vars: usize, seed: u64) -> Mle<F> {
        let vals: Vec<FE> = (0..(1u64 << num_vars))
            .map(|i| {
                let mixed = i
                    .wrapping_add(seed)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                FE::from(mixed >> 13)
            })
            .collect();
        Mle::new(vals).unwrap()
    }

    /// Round 0's commitment made on the host, as [`commit_stacked`] makes it
    /// when no card takes it. The base-field chains below (`E = F`) need it at
    /// `2^16` codeword values or more: a card build commits those on the card
    /// with no host copy, and the card folds Goldilocks only into its cubic
    /// extension (`gpu::fold_scalars`), so round 0 could fold nowhere
    /// (`DeviceFailed { stage: "codeword fold" }`). Production chains fold into
    /// the extension. Its root is `commit`'s
    /// (`the_host_commit_is_the_commit_and_a_base_chain_proves_on_any_build`).
    fn host_commit(f: &Mle<F>, cfg: &ChainConfig) -> (CodewordCommitment<F>, Domain<F>) {
        assert_eq!(cfg.format.leaves, LeafOrder::Natural, "the default leaves");
        let num_vars = f.num_vars();
        let first = cfg.schedule(num_vars).first().copied().unwrap_or(0);
        let domain = Domain::<F>::new(num_vars + cfg.log_blowup).unwrap();
        let codeword = encode::<F, F>(&lift_coefficients(f), &domain).unwrap();
        (
            CodewordCommitment::from_codeword(codeword, first).unwrap(),
            domain,
        )
    }

    /// ★ A chain over zero variables runs no round and opens no tree, so a
    /// verifier that only guarded the cap index would accept any value
    /// against any root through the closing equation alone. It is refused by
    /// name, for any claimed value, any root and both entry points (it used
    /// to panic indexing round 0's cap).
    #[test]
    fn a_chain_over_no_variables_is_refused_and_never_accepted() {
        let cfg = config(2);
        let domain = Domain::<F>::new(cfg.log_blowup).unwrap();
        for (root, y) in [([0u8; 32], FE::zero()), ([7u8; 32], FE::from(5u64))] {
            let proof = ChainProof::<F, F> {
                rounds: Vec::new(),
                final_value: y,
            };
            assert_eq!(
                verify::<F, F, _>(&proof, &root, &[], y, &domain, &cfg, &mut transcript()),
                Err(Error::ChainWithoutVariables)
            );
            assert_eq!(
                verify_weighted::<F, F, _, _>(
                    &proof,
                    &root,
                    |_: &[FE]| Ok(FE::one()),
                    y,
                    0,
                    &domain,
                    &cfg,
                    &mut transcript(),
                ),
                Err(Error::ChainWithoutVariables)
            );
        }
    }

    #[test]
    fn the_query_count_follows_the_johnson_bound() {
        // Blowup 4, 128 bits, 20 bits of query grinding, one round.
        let cfg = ChainConfig::with_security(
            2,
            4,
            4,
            128,
            GrindBits {
                query: 20,
                ..GrindBits::default()
            },
        );
        assert_eq!(cfg.num_queries, 110);

        // A wider blowup buys more per query.
        let wider = ChainConfig::with_security(
            3,
            4,
            4,
            128,
            GrindBits {
                query: 20,
                ..GrindBits::default()
            },
        );
        assert!(wider.num_queries < cfg.num_queries);

        // More rounds cost a union bound, and grinding takes queries off.
        let deeper = ChainConfig::with_security(2, 4, 64, 128, GrindBits::default());
        let ground = ChainConfig::with_security(2, 4, 64, 128, GrindBits::uniform(20));
        assert!(deeper.num_queries > cfg.num_queries);
        assert!(ground.num_queries < deeper.num_queries);
    }

    // ---------------------------------------------------------------
    // W2: the first-fold schedule.
    // ---------------------------------------------------------------

    fn first(k0: usize, log_folding: usize) -> ChainConfig {
        ChainConfig {
            format: ChainFormat {
                folds: WhirFolds::First(FirstFold::new(k0).unwrap()),
                ..ChainFormat::DEFAULT
            },
            ..config(log_folding)
        }
    }

    /// Today's `schedule` body, verbatim, as the reference the default must
    /// reproduce.
    fn uniform_reference(log_folding: usize, num_vars: usize) -> Vec<usize> {
        let step = log_folding.max(1);
        let mut left = num_vars;
        let mut out = Vec::new();
        while left > 0 {
            let take = step.min(left);
            out.push(take);
            left -= take;
        }
        out
    }

    #[test]
    fn the_schedule_is_uniform_by_default() {
        for k in 1..=MAX_FOLD {
            for n in 0..=40 {
                assert_eq!(
                    config(k).schedule(n),
                    uniform_reference(k, n),
                    "k={k} n={n}"
                );
                assert_eq!(config(k).rounds(n), uniform_reference(k, n).len());
            }
        }
        assert_eq!(ChainFormat::DEFAULT.folds, WhirFolds::Uniform);
        assert_eq!(WhirFolds::default(), WhirFolds::Uniform);
    }

    #[test]
    fn the_default_fold_word_is_log_folding() {
        for k in 1..=MAX_FOLD {
            assert_eq!(config(k).fold_word(), k as u64);
        }
        assert_eq!(config(4).fold_word().to_le_bytes(), 4u64.to_le_bytes());
    }

    /// The first-fold schedules, by hand, and the clamp at small heights.
    #[test]
    fn the_first_fold_schedules() {
        let (f5, f6) = (first(5, 4), first(6, 4));
        assert_eq!(f6.schedule(25), vec![6, 4, 4, 4, 4, 3]);
        assert_eq!(f6.schedule(24), vec![6, 4, 4, 4, 4, 2]);
        assert_eq!(f6.schedule(23), vec![6, 4, 4, 4, 4, 1]);
        assert_eq!(f5.schedule(25), vec![5, 4, 4, 4, 4, 4]);
        assert_eq!(f5.schedule(24), vec![5, 4, 4, 4, 4, 3]);
        assert_eq!(f5.schedule(23), vec![5, 4, 4, 4, 4, 2]);
        // The first round takes everything when there is less than k0.
        assert_eq!(f6.schedule(0), Vec::<usize>::new());
        assert_eq!(f6.schedule(3), vec![3]);
        assert_eq!(f6.schedule(6), vec![6]);
        assert_eq!(f6.schedule(7), vec![6, 1]);
        assert_eq!(f5.schedule(9), vec![5, 4]);
        assert_eq!(f5.schedule(11), vec![5, 4, 2]);
        assert_eq!(f6.schedule(9), vec![6, 3]);
        // Every schedule covers exactly `n`, starts at min(k0, n), then walks
        // today's uniform body over the rest; no fold exceeds MAX_FOLD.
        for k0 in 1..=MAX_FOLD {
            for k in 1..=4 {
                let c = first(k0, k);
                for n in 0..=40 {
                    let s = c.schedule(n);
                    assert_eq!(s.iter().sum::<usize>(), n);
                    assert!(s.iter().all(|&x| (1..=MAX_FOLD).contains(&x)));
                    if n > 0 {
                        assert_eq!(s[0], k0.min(n));
                        assert_eq!(s[1..], uniform_reference(k, n - s[0])[..]);
                    }
                }
            }
        }
    }

    #[test]
    fn a_first_fold_outside_the_tested_stack_is_unconstructible() {
        assert!(FirstFold::new(0).is_none());
        assert!(FirstFold::new(MAX_FOLD + 1).is_none());
        assert!(FirstFold::new(64).is_none());
        for k in 1..=MAX_FOLD {
            assert_eq!(FirstFold::new(k).unwrap().get(), k);
        }
    }

    /// S2: a stack cap of 0 or past the widest one measured to fit is not a
    /// value a config can hold, and today's 25 is the default everywhere one is
    /// spelled.
    #[test]
    fn a_stack_cap_outside_the_measured_range_is_unconstructible() {
        assert!(StackVars::new(0).is_none());
        assert!(StackVars::new(StackVars::WIDEST + 1).is_none());
        assert!(StackVars::new(64).is_none());
        for n in 1..=StackVars::WIDEST {
            assert_eq!(StackVars::new(n).unwrap().get(), n);
        }
        assert_eq!(StackVars::LEGACY.get(), 25);
        assert_eq!(StackVars::default(), StackVars::LEGACY);
        assert_eq!(ChainFormat::DEFAULT.stack, StackVars::LEGACY);
        assert_eq!(ChainFormat::default(), ChainFormat::DEFAULT);
        assert!(ChainFormat::DEFAULT.is_default());
        let wide = ChainFormat {
            stack: StackVars::new(27).unwrap(),
            ..ChainFormat::DEFAULT
        };
        assert!(!wide.is_default(), "a wider stack is not today's format");
    }

    #[test]
    fn every_fold_word_is_distinct_and_the_non_default_ones_are_tagged() {
        // {Uniform, First(k0)} × {PerPoly, Indexed}: every
        // word distinct, and every non-default one tagged.
        let indexed = |mut c: ChainConfig| {
            c.format.group = GroupFold::Indexed;
            c
        };
        let mut seen = std::collections::HashSet::new();
        for k in 1..=MAX_FOLD {
            let uniform = config(k).fold_word();
            assert_eq!(uniform & FOLD_WORD_TAG, 0);
            assert!(seen.insert(uniform));
            let w = indexed(config(k)).fold_word();
            assert_ne!(w & FOLD_WORD_TAG, 0, "k={k} uniform, indexed");
            assert_ne!(w & FOLD_WORD_INDEXED, 0, "k={k} uniform, indexed");
            assert!(seen.insert(w), "k={k} uniform, indexed: {w:#x} repeats");
            for k0 in 1..=MAX_FOLD {
                let w = first(k0, k).fold_word();
                assert_ne!(w & FOLD_WORD_TAG, 0, "k={k} k0={k0}");
                assert_eq!(w & FOLD_WORD_INDEXED, 0, "k={k} k0={k0}");
                assert!(seen.insert(w), "k={k} k0={k0}: {w:#x} repeats");
                let w = indexed(first(k0, k)).fold_word();
                assert_ne!(w & FOLD_WORD_TAG, 0, "k={k} k0={k0} indexed");
                assert_ne!(w & FOLD_WORD_INDEXED, 0, "k={k} k0={k0} indexed");
                assert!(seen.insert(w), "k={k} k0={k0} indexed: {w:#x} repeats");
            }
        }
        // The production words, spelled out.
        assert_eq!(first(6, 4).fold_word(), 0x8041_0000_0000_0006);
        assert_eq!(first(5, 4).fold_word(), 0x8041_0000_0000_0005);
        assert_eq!(indexed(first(6, 4)).fold_word(), 0x8041_8000_0000_0006);
        assert_eq!(indexed(config(4)).fold_word(), 0x8000_8000_0000_0004);
    }

    // ---------------------------------------------------------------
    // Out of domain.
    // ---------------------------------------------------------------

    /// The convention the out-of-domain claim rests on: the multilinear point
    /// `(z, z^2, z^4, ..)` is where the univariate lift is `z`. Pinned against
    /// the codeword itself, at every domain point.
    #[test]
    fn the_out_of_domain_point_is_where_the_lift_is_sampled() {
        use crate::whir::{encode, lift_coefficients};

        let num_vars = 4;
        let f = pseudo_mle(num_vars, 53);
        let domain = Domain::<F>::new(num_vars + 2).unwrap();
        let codeword = encode::<F, F>(&lift_coefficients(&f), &domain).unwrap();

        let mut x = FE::one();
        for value in &codeword {
            assert_eq!(*value, f.evaluate(&ood_point(&x, num_vars)).unwrap());
            x *= domain.generator();
        }
    }

    /// ★ The same at the production shape, through the prover's own steps: a
    /// stacked base-field commitment at blowup 4, a first fold of six into the
    /// cubic extension and folds of four after it, the message bound by the
    /// chain's sumcheck on challenges from its transcript, the weight batched
    /// with the out-of-domain term between rounds. Every round's successor —
    /// the fold of the codeword it opens — is the bound message encoded on the
    /// folded domain, byte for byte as the tree hashes it. So a successor can
    /// be encoded from the `2^(n−k)` message instead of folded from the
    /// `2^(n+blowup)` codeword. The domain is the subgroup
    /// itself: there is no coset offset to match.
    ///
    /// Two near misses must differ, so the equality is not one any encoding
    /// would show: the message encoded without the lift's bit reversal, and the
    /// first round's variables bound from the other end.
    #[test]
    fn every_successor_is_the_bound_message_encoded_at_the_production_shape() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as E;
        type EE = FieldElement<E>;
        let bytes =
            |values: &[EE]| -> Vec<u8> { values.iter().flat_map(|v| v.as_bytes()).collect() };
        let lift = |m: &Mle<F>| -> Mle<E> {
            Mle::new(m.evals().iter().map(|v| (*v).to_extension::<E>()).collect()).unwrap()
        };

        let num_vars = 15;
        let cfg = first(6, 4);
        let schedule = cfg.schedule(num_vars);
        assert_eq!(schedule, [6, 4, 4, 1], "the production schedule's shape");

        // Columns of mixed heights where the production layout puts them.
        let heights = [13usize, 13, 12, 11, 10, 8, 6, 3];
        let columns: Vec<Mle<F>> = heights
            .iter()
            .enumerate()
            .map(|(i, &h)| pseudo_mle(h, 71 + 13 * i as u64))
            .collect();
        let layout = crate::stacking::StackedLayout::build(&heights, num_vars).unwrap();
        assert_eq!(layout.num_polys(), 1);
        let stacked = Stacked {
            parts: layout
                .placements()
                .iter()
                .zip(&columns)
                .map(|(place, column)| (column as &dyn HostColumn<F>, place.offset))
                .collect(),
            resident: None,
            num_vars,
        };
        // On the host, as a prover with no card: this test reads the codeword
        // and the bound message, which a card build keeps on the card.
        let message = stacked.assemble().unwrap();
        let (commitment, domain) = host_commit(&message, &cfg);
        let base = commitment
            .codeword()
            .host()
            .expect("the host committed")
            .to_vec();

        let weight = Mle::new(
            (0..1u64 << num_vars)
                .map(|i| EE::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7))
                .collect(),
        )
        .unwrap();
        let mut factors = Factors::<F, E>::Host {
            weight,
            message: lift(&message),
            field: core::marker::PhantomData,
        };
        let mut transcript = DefaultTranscript::<E>::new(b"whir-chain-5a");

        let mut current: Vec<EE> = Vec::new();
        let mut current_domain = domain;
        for (r, &k) in schedule.iter().enumerate() {
            let (_, alphas) = factors.rounds(k, &mut transcript).unwrap();
            let (folded, folded_domain) = if r == 0 {
                crate::whir::fold_codeword_k_on_host::<F, F, E>(&base, &current_domain, &alphas)
            } else {
                crate::whir::fold_codeword_k_on_host::<F, E, E>(&current, &current_domain, &alphas)
            }
            .unwrap();
            let Factors::Host { message: bound, .. } = &factors else {
                panic!("no device: the host bound the message");
            };
            let left: usize = num_vars - schedule[..=r].iter().sum::<usize>();
            assert_eq!(bound.num_vars(), left);
            assert_eq!(folded.len(), 1 << (left + cfg.log_blowup));
            let encoded = encode::<F, E>(&lift_coefficients(bound), &folded_domain).unwrap();
            assert_eq!(
                bytes(&encoded),
                bytes(&folded),
                "round {r} (fold {k}): the encoded message is not the folded codeword"
            );

            if r == 0 {
                let unreversed =
                    encode::<F, E>(&crate::whir::monomial_coefficients(bound), &folded_domain)
                        .unwrap();
                assert_ne!(
                    bytes(&unreversed),
                    bytes(&folded),
                    "the lift's order matters"
                );
                let mut other_end = lift(&message);
                for alpha in &alphas {
                    other_end.fix_last_variable_in_place(alpha).unwrap();
                }
                let wrong = encode::<F, E>(&lift_coefficients(&other_end), &folded_domain).unwrap();
                assert_ne!(bytes(&wrong), bytes(&folded), "the binding order matters");
            }

            if schedule.get(r + 1).is_some() {
                let z0: EE = transcript.sample_field_element();
                let point = ood_point(&z0, factors.num_vars());
                let y0 = factors.evaluate_message(&point).unwrap();
                transcript.append_field_element(&y0);
                let gamma: EE = transcript.sample_field_element();
                factors.add_scaled_eq(&point, &gamma).unwrap();
            }
            current = folded;
            current_domain = folded_domain;
        }
    }

    /// ★ A coset round 0 whose factors the host built encodes its successor
    /// there ([`encode_successor_on_host`]): the bytes of the host's fold, for a
    /// polynomial's chain and for runs of 2, 3 and 4 (the run's combined bound
    /// message), each call counted. The factors are the host's here because the
    /// stack is under the card's sumcheck threshold, as in a test format.
    #[test]
    fn the_host_encoded_successor_is_the_host_fold_for_a_polynomial_and_a_run() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as E;
        type EE = FieldElement<E>;
        let bytes = |c: &Codeword<E>| -> Vec<u8> {
            c.host()
                .expect("on the host")
                .iter()
                .flat_map(|v| v.as_bytes())
                .collect()
        };
        let num_vars = 11;
        let cfg = first(6, 4);
        let k = cfg.schedule(num_vars)[0];
        let weight = |seed: u64| -> Mle<E> {
            Mle::new(
                (0..1u64 << num_vars)
                    .map(|i| EE::from((i + seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7))
                    .collect(),
            )
            .unwrap()
        };
        for width in 1..=MAX_INDEX_POLYS {
            let polys: Vec<Mle<F>> = (0..width)
                .map(|p| pseudo_mle(num_vars, 29 + 17 * p as u64))
                .collect();
            let stacks: Vec<Stacked<'_, F>> = polys
                .iter()
                .map(|f| Stacked {
                    parts: vec![(f as &dyn HostColumn<F>, 0)],
                    resident: None,
                    num_vars,
                })
                .collect();
            let committed: Vec<(CodewordCommitment<F>, Domain<F>)> = stacks
                .iter()
                .map(|s| commit_stacked::<F>(s, &cfg, true).unwrap())
                .collect();
            let domain = committed[0].1.clone();
            let held: Vec<&CodewordCommitment<F>> = committed.iter().map(|(c, _)| c).collect();
            let index = if width == 1 { 0 } else { index_vars(width) };
            let mut factors = if width == 1 {
                Factors::<F, E>::new(&polys[0], weight(1)).unwrap()
            } else {
                Factors::<F, E>::Lockstep {
                    parts: polys
                        .iter()
                        .enumerate()
                        .map(|(p, f)| {
                            let message = Mle::new(
                                f.evals().iter().map(|v| (*v).to_extension::<E>()).collect(),
                            )
                            .unwrap();
                            (weight(1 + p as u64), message)
                        })
                        .collect(),
                    index_vars: index,
                }
            };
            let mut transcript = DefaultTranscript::<E>::new(b"whir-chain-host-encode");
            let (_, challenges) = factors.rounds(k, &mut transcript).unwrap();
            let (alphas, rho) = challenges.split_at(k);
            assert_eq!(rho.len(), index, "width {width}: the index bound last");
            let (folded, folded_domain) = if width == 1 {
                fold_held::<F, F, E>(held[0].codeword(), &domain, alphas).unwrap()
            } else {
                fold_grouped::<F, E>(
                    &held.iter().map(|c| c.codeword()).collect::<Vec<_>>(),
                    &domain,
                    alphas,
                    rho,
                )
                .unwrap()
            };
            let before = crate::gpu::coset_host_encodes();
            let message = factors
                .host_message()
                .expect("under the threshold: the host bound the message");
            let (encoded, at) = encode_successor_on_host::<F, E>(message, &domain, k).unwrap();
            assert!(
                crate::gpu::coset_host_encodes() > before,
                "width {width}: the host encode counted"
            );
            assert_eq!(at.size(), folded_domain.size(), "width {width}: the domain");
            assert_eq!(
                bytes(&encoded),
                bytes(&folded),
                "width {width}: the host encode is the fold"
            );
        }
    }

    /// The grouped round 0's successor — each round-0 codeword folded by the
    /// data challenges, the folds combined with `eq(ρ, p)` ([`fold_grouped`])
    /// — is the encoding of the message the lockstep rounds leave bound
    /// ([`lockstep_rounds`]), for runs of 2, 3 and 4, and so is every later
    /// round's successor. So a card that holds the run's combined factors may
    /// encode the successor from them instead of folding `P'` codewords. A
    /// near miss must differ: `ρ` read from the other end, where two index
    /// variables make the order matter.
    #[test]
    fn a_grouped_successor_is_the_runs_bound_message_encoded() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as E;
        type EE = FieldElement<E>;
        let bytes =
            |values: &[EE]| -> Vec<u8> { values.iter().flat_map(|v| v.as_bytes()).collect() };
        let num_vars = 11;
        let cfg = first(6, 4);
        let schedule = cfg.schedule(num_vars);
        assert_eq!(schedule, [6, 4, 1]);
        for width in 2..=MAX_INDEX_POLYS {
            let polys: Vec<Mle<F>> = (0..width)
                .map(|p| pseudo_mle(num_vars, 71 + 13 * p as u64))
                .collect();
            let stacks: Vec<Stacked<'_, F>> = polys
                .iter()
                .map(|f| Stacked {
                    parts: vec![(f as &dyn HostColumn<F>, 0)],
                    resident: None,
                    num_vars,
                })
                .collect();
            let committed: Vec<(CodewordCommitment<F>, Domain<F>)> = stacks
                .iter()
                .map(|s| commit_stacked::<F>(s, &cfg, true).unwrap())
                .collect();
            let domain = committed[0].1.clone();
            let held: Vec<&CodewordCommitment<F>> = committed.iter().map(|(c, _)| c).collect();
            let parts: Vec<(Mle<E>, Mle<E>)> = polys
                .iter()
                .enumerate()
                .map(|(p, f)| {
                    let weight = Mle::new(
                        (0..1u64 << num_vars)
                            .map(|i| {
                                EE::from(
                                    (i + 1 + p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7,
                                )
                            })
                            .collect(),
                    )
                    .unwrap();
                    let message =
                        Mle::new(f.evals().iter().map(|v| (*v).to_extension::<E>()).collect())
                            .unwrap();
                    (weight, message)
                })
                .collect();
            let m = index_vars(width);
            let mut factors = Factors::<F, E>::Lockstep {
                parts,
                index_vars: m,
            };
            let mut transcript = DefaultTranscript::<E>::new(b"whir-chain-grouped-5a");
            let mut current: Vec<EE> = Vec::new();
            let mut current_domain = domain;
            for (r, &k) in schedule.iter().enumerate() {
                let (_, challenges) = factors.rounds(k, &mut transcript).unwrap();
                let (alphas, rho) = challenges.split_at(k.min(challenges.len()));
                assert_eq!(rho.len(), if r == 0 { m } else { 0 });
                let (folded, folded_domain) = if r == 0 {
                    let (codeword, at) = fold_grouped::<F, E>(
                        &held.iter().map(|c| c.codeword()).collect::<Vec<_>>(),
                        &current_domain,
                        alphas,
                        rho,
                    )
                    .unwrap();
                    (codeword.host().expect("a host fold").to_vec(), at)
                } else {
                    crate::whir::fold_codeword_k_on_host::<F, E, E>(
                        &current,
                        &current_domain,
                        alphas,
                    )
                    .unwrap()
                };
                let Factors::Host { message: bound, .. } = &factors else {
                    panic!("round 0 leaves one host pair");
                };
                let left = num_vars - schedule[..=r].iter().sum::<usize>();
                assert_eq!(bound.num_vars(), left);
                assert_eq!(folded.len(), 1 << (left + cfg.log_blowup));
                let encoded = encode::<F, E>(&lift_coefficients(bound), &folded_domain).unwrap();
                assert_eq!(
                    bytes(&encoded),
                    bytes(&folded),
                    "width {width} round {r}: the encoded message is not the successor"
                );
                if r == 0 && m == 2 {
                    let swapped: Vec<EE> = rho.iter().rev().cloned().collect();
                    let (other, _) = fold_grouped::<F, E>(
                        &held.iter().map(|c| c.codeword()).collect::<Vec<_>>(),
                        &current_domain,
                        alphas,
                        &swapped,
                    )
                    .unwrap();
                    assert_ne!(
                        bytes(other.host().unwrap()),
                        bytes(&folded),
                        "width {width}: the index order matters"
                    );
                }
                if schedule.get(r + 1).is_some() {
                    let z0: EE = transcript.sample_field_element();
                    let point = ood_point(&z0, factors.num_vars());
                    let y0 = factors.evaluate_message(&point).unwrap();
                    transcript.append_field_element(&y0);
                    let gamma: EE = transcript.sample_field_element();
                    factors.add_scaled_eq(&point, &gamma).unwrap();
                }
                current = folded;
                current_domain = folded_domain;
            }
        }
    }

    #[test]
    fn a_point_inside_the_domain_is_refused() {
        // The generator of the folded domain is in it, so it must be rejected;
        // a point outside must not be.
        let domain = Domain::<F>::new(5).unwrap();
        assert_eq!(
            require_out_of_domain::<F, F>(domain.generator(), &domain).err(),
            Some(Error::OodPointInDomain)
        );
        assert!(require_out_of_domain::<F, F>(&FE::from(7), &domain).is_ok());
    }

    // ---------------------------------------------------------------
    // Proof of work.
    // ---------------------------------------------------------------

    // ---------------------------------------------------------------
    // P2: a grind before the queries only, and the nonce layout.
    // ---------------------------------------------------------------

    // ── the final polynomial (`FinalPoly::Vars`) ──

    fn finals(log_folding: usize, v: u8) -> ChainConfig {
        let mut c = first(6, log_folding);
        c.format.final_poly = FinalPoly::vars(v).expect("a final width");
        c
    }

    /// The final round is the first `r ≥ 1`, short of the last, after which
    /// at most `v` variables remain; none at `Off`, and none when only the
    /// last round would qualify.
    #[test]
    fn the_final_round_is_the_first_short_of_the_last_within_v() {
        // first6 then 4s: 26 → [6, 4, 4, 4, 4, 4], left 20 16 12 8 4 0.
        assert_eq!(finals(4, 6).final_round(26), Some((4, 4)));
        assert_eq!(finals(4, 8).final_round(26), Some((3, 8)));
        assert_eq!(finals(4, 4).final_round(26), Some((4, 4)));
        assert_eq!(finals(4, 3).final_round(26), None);
        // 23 → [6, 4, 4, 4, 4, 1], left 17 13 9 5 1 0.
        assert_eq!(finals(4, 6).final_round(23), Some((3, 5)));
        assert_eq!(finals(4, 1).final_round(23), Some((4, 1)));
        // Round 0 never: 9 → [6, 3], left 3 0.
        assert_eq!(finals(4, 6).final_round(9), None);
        assert_eq!(first(6, 4).final_round(26), None);
        assert!(FinalPoly::vars(0).is_none());
        assert!(FinalPoly::vars(MAX_FINAL_VARS + 1).is_none());
        assert!(!finals(4, 6).format.is_default());
    }

    /// The final polynomial and the fold word: every width a distinct tagged
    /// word, none equal to the format without it.
    #[test]
    fn the_final_polynomial_moves_the_fold_word() {
        let base = first(6, 4).fold_word();
        let mut seen = std::collections::HashSet::from([base]);
        for v in 1..=MAX_FINAL_VARS {
            let w = finals(4, v).fold_word();
            assert_ne!(w & FOLD_WORD_FINAL, 0);
            assert_eq!(w & !(FOLD_WORD_FINAL | (0xf << 36)), base);
            assert!(seen.insert(w), "v={v}");
        }
    }

    /// `hypercube_point(i, n)` is the point `Mle::evaluate` reads as `evals[i]`:
    /// the device's message values come out in the host's order.
    #[test]
    fn the_hypercube_point_is_the_mle_index_order() {
        let m = pseudo_mle(5, 3);
        for i in 0..32 {
            assert_eq!(
                m.evaluate(&hypercube_point::<F>(i, 5)).unwrap(),
                m.evals()[i]
            );
        }
    }
}
