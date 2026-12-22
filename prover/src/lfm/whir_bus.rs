//! The bus statements as a machine leg: `logup::claim_statements`, emitted.
//!
//! The mirrors are `multilinear::logup::claim_statements`
//! (`logup.rs:220-275`) and, behind it, `stark::multilinear_logup::interactions`
//! (`multilinear_logup.rs:84-127`). Together they turn a table's GKR
//! input-layer claim into the two rules the main sumcheck batches beside the
//! zerocheck:
//!
//! ```text
//!     numerator   = weight_row · Σ_i w_i · numerator_i(f)
//!     denominator = weight_row · ( Σ_i w_i · denominator_i(f) + padding )
//!     w           = eq_evals(interaction_point)          — 2^ceil_log2(I) of them
//!     padding     = Σ of the weights past the live interactions
//! ```
//!
//! # ⛔ Only ONE of the two affine forms has runtime coefficients
//!
//! `interactions` builds each interaction as a signed multiplicity over
//! `z − fingerprint`. The NUMERATOR is `multiplicity.evaluate_with`, negated
//! for a receiver (`multilinear_logup.rs:117-120`) — it reads neither `z` nor
//! `alpha`, so its coefficients and its constant are emit-time values and this
//! leg interns them. Only the DENOMINATOR's coefficients are wires, and they
//! are wires because the fingerprint rides the powers of `alpha`, a challenge
//! drawn after the commitment.
//!
//! # ★ The regrouping, with its cost, so it is not mistaken for a difference
//!
//! The host FUSES the fingerprint into one affine per interaction whose
//! coefficient for column `c` is `−Σ_p alpha^p·c_{p,c}` — `probe` recovers that
//! sum by evaluating at basis rows. Emitting THAT form means building every
//! column's alpha-polynomial as a wire first: `Σ_c (one MulAdd per power that
//! touches c) + |terms|`, which is `|columns|·(W+1)` when the interaction's
//! columns are spread over its bus elements.
//!
//! This emits the UNFUSED form, straight off `fingerprint_at`'s own loop
//! (`multilinear_logup.rs:24-38`):
//!
//! ```text
//!     denominator_i = z − bus_id − Σ_p alpha^{p+1} · elements[p](f)
//! ```
//!
//! which costs `Σ_p |terms_p| + W`. Identical in value; strictly fewer rows
//! whenever a bus element reads fewer columns than its interaction does, which
//! is every packed value. The structure comes from
//! `multilinear_logup::interaction_shapes`, whose own gate is that recombining
//! it at any `(z, alpha)` lands on what `interactions` fuses — so both
//! groupings are pinned and neither is re-derived here.
//!
//! # ⚠ What `interaction_shapes` already did, and this leg must not undo
//!
//! A column past the main width is PINNED TO ZERO in the recovered affine
//! rather than carried, because `interactions` filters its probe candidates to
//! `column < num_main_columns`. That happens in the accessor; this leg only
//! reads the affines it hands back.
//!
//! # The weights, and the one term that is exponential in anything
//!
//! `eq_evals(interaction_point)` is `2^ceil_log2(I)` values for a table with
//! `I` interactions (`logup.rs:235`). It is the only place a table's verify
//! cost grows as a power of anything, and it is small: over epoch 0's 34 tables
//! (ts1, 2026-09-18) `Σ 2^ceil_log2(I)` is 4,444 against `Σ I` of 2,531, so the
//! whole epoch's weights are ≈9,006 rows.

use multilinear::logup::Affine;
use stark::multilinear_logup::InteractionShape;

use crate::tables::types::{FEE, GoldilocksExtension};

use super::builder::{Ext, LfmBuilder};
use super::word::{LfmWord, ext_word};

type Aff = Affine<GoldilocksExtension>;
type Shape = InteractionShape<GoldilocksExtension>;

/// Track operation rows and distinct constant values. The builder pools constants per program, so
/// summing per-leg counts double-counts shared words.
#[derive(Default, Debug, Clone)]
pub struct Cost {
    operations: usize,
    /// The interned values as WORDS, not field elements: the pool is keyed on
    /// the canonical word (`builder.rs:180-190`), and not every constant a leg
    /// interns is an extension element — the sponge's leaf capacity is a
    /// four-lane digest and shares the same pool.
    constants: Vec<LfmWord>,
}

impl Cost {
    /// One `LFM_XALU` row.
    pub fn op(&mut self) {
        self.operations += 1;
    }

    /// `count` of them.
    pub fn ops(&mut self, count: usize) {
        self.operations += count;
    }

    /// One `LFM_CONST` row, unless this value is already interned.
    pub fn constant(&mut self, value: FEE) {
        self.constant_word(ext_word(&value));
    }

    /// The same for a constant that is a whole word — a digest, or the sponge's
    /// leaf capacity.
    pub fn constant_word(&mut self, word: LfmWord) {
        if !self.constants.contains(&word) {
            self.constants.push(word);
        }
    }

    /// Another leg's cost folded in, with the constant pools UNIONED rather
    /// than added — which is the whole reason this is a type and not a number.
    pub fn merge(&mut self, other: &Cost) {
        self.operations += other.operations;
        for value in &other.constants {
            self.constant_word(*value);
        }
    }

    /// The instructions the leg emits.
    pub fn rows(&self) -> usize {
        self.operations + self.constants.len()
    }

    pub fn operations(&self) -> usize {
        self.operations
    }

    pub fn constants(&self) -> usize {
        self.constants.len()
    }
}

/// The wire a factor slot reads.
fn read(values: &[Ext], slot: usize) -> Ext {
    *values.get(slot).unwrap_or_else(|| {
        panic!(
            "the bus reads factor {slot}, but only {} were supplied",
            values.len()
        )
    })
}

/// The emission branches a bus's interactions take that depend on their values: per interaction
/// its bus id (an interned constant, read at its address in the pool), and per affine (the
/// numerator, then each element) its term count, which coefficients are one ([`emit_affine`]
/// folds a unit coefficient without a constant) and whether a constant after at least one term is
/// zero (skipped). Two buses with one key emit one instruction list over their values (a census
/// and memo key, FNV-1a; not a commitment). A table's per-instance data (a page base, a CPU
/// table's timestamp base) reaches these branches: a first CPU table's zero base skips a constant
/// the others add.
pub(crate) fn affine_branch_key(shapes: &[Shape]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut put = |x: u64| {
        for byte in x.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for shape in shapes {
        put(u64::MAX);
        for lane in ext_word(&shape.bus_id) {
            put(lane.canonical());
        }
        for affine in core::iter::once(&shape.numerator).chain(&shape.elements) {
            put(affine.terms().len() as u64);
            for (_, coefficient) in affine.terms() {
                put(u64::from(*coefficient == FEE::one()));
            }
            put(u64::from(
                !affine.terms().is_empty() && *affine.constant_term() == FEE::zero(),
            ));
        }
    }
    h
}

/// `affine` as the body reads it ([`kc_body::bus::AffineIn`]), each branch decided from the
/// expression alone as the body reads it: a unit coefficient is read directly; a termless
/// affine's constant is its literal, a zero constant after a term is skipped, any other is added.
/// No copy is built: the emitters outside K / C run through it on every block.
/// With a keyed form (`Some`, a K / C body on its decoded key), every branch is the key's and
/// the expression supplies only the values (each coefficient and the constant, as ports).
#[derive(Clone, Copy)]
pub(crate) struct Decided<'a>(pub(crate) &'a Aff, pub(crate) Option<&'a KeyAffine>);

/// An affine's decisions as its K / C key holds them ([`super::kc_shape::put_affine`]): each term's
/// slot and whether its coefficient is one, then its tail (0 a termless literal, 1 skipped, 2
/// added).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeyAffine {
    pub(crate) terms: Vec<(usize, bool)>,
    pub(crate) tail: u8,
}

/// An interaction's decisions as its K / C key holds them ([`super::kc_shape::put_shape`]): its
/// bus id's row (`None` fresh), its numerator's and each element's [`KeyAffine`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeyShape {
    pub(crate) id: Option<u64>,
    pub(crate) numerator: KeyAffine,
    pub(crate) elements: Vec<KeyAffine>,
}

/// A K / C group's buses' decisions as its key holds them (tags 7 and 8): each table's own bus,
/// and each local class bus (global, then local; empty off local lookups).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeyBuses {
    pub(crate) own: Vec<Vec<KeyShape>>,
    pub(crate) global: Vec<Vec<KeyShape>>,
    pub(crate) local: Vec<Vec<KeyShape>>,
}

impl kc_body::bus::AffineIn<FEE> for Decided<'_> {
    fn terms(&self) -> impl Iterator<Item = kc_body::bus::Term<FEE>> {
        use kc_body::bus::Term;
        let keyed = self.1;
        if let Some(k) = keyed {
            assert_eq!(
                k.terms.len(),
                self.0.terms().len(),
                "a keyed affine's terms"
            );
        }
        self.0
            .terms()
            .iter()
            .enumerate()
            .map(move |(i, (slot, c))| match keyed {
                Some(k) => match k.terms[i] {
                    (slot, true) => Term::Unit(slot),
                    (slot, false) => Term::Scaled(slot, *c),
                },
                None if *c == FEE::one() => Term::Unit(*slot),
                None => Term::Scaled(*slot, *c),
            })
    }
    fn tail(&self) -> kc_body::bus::Tail<FEE> {
        use kc_body::bus::Tail;
        let k = *self.0.constant_term();
        match self.1.map(|key| key.tail) {
            Some(0) => Tail::Literal(k),
            Some(1) => Tail::Skip,
            Some(_) => Tail::Add(k),
            None if self.0.terms().is_empty() => Tail::Literal(k),
            None if k == FEE::zero() => Tail::Skip,
            None => Tail::Add(k),
        }
    }
}

/// One class's interactions of a table as the value-blind argue reads them
/// ([`kc_body::argue::BusIn`]): each affine form [`Decided`]; each bus id as its row says (a K /
/// C group's, decided before its body over a closed pool: [`super::whir_block::KcRows`]), or with
/// no rows left to the pool ([`kc_body::ConstUse::Pool`], as [`emit_interaction`] does). No copy
/// is built.
/// With keyed shapes (a K / C body on its decoded key) each interaction's decisions are the key's.
#[derive(Clone, Copy)]
pub(crate) struct BusShapes<'a>(
    pub(crate) &'a [Shape],
    pub(crate) Option<&'a [Option<u64>]>,
    pub(crate) Option<&'a [KeyShape]>,
);

impl kc_body::argue::BusIn<FEE> for BusShapes<'_> {
    type Affine<'s>
        = Decided<'s>
    where
        Self: 's;
    fn interactions(&self) -> usize {
        self.0.len()
    }
    /// Interaction `j`'s numerator; the census of its branches is taken here, where
    /// [`emit_interaction`] takes it (just before the interaction's first instruction).
    fn numerator(&self, j: usize) -> Decided<'_> {
        let shape = &self.0[j];
        #[cfg(test)]
        {
            census_affine(&shape.numerator);
            shape.elements.iter().for_each(census_affine);
        }
        Decided(&shape.numerator, self.2.map(|k| &k[j].numerator))
    }
    fn bus_id(&self, j: usize) -> kc_body::ConstUse<FEE> {
        let id = self.0[j].bus_id;
        match (self.2, self.1) {
            (Some(keyed), _) => super::whir_block::decided(keyed[j].id, id),
            (None, None) => kc_body::ConstUse::Pool(id),
            (None, Some(rows)) => super::whir_block::decided(rows[j], id),
        }
    }
    fn elements(&self, j: usize) -> impl Iterator<Item = Decided<'_>> {
        let keyed = self.2.map(|k| &k[j].elements);
        if let Some(k) = keyed {
            assert_eq!(
                k.len(),
                self.0[j].elements.len(),
                "a keyed interaction's elements"
            );
        }
        self.0[j]
            .elements
            .iter()
            .enumerate()
            .map(move |(e, a)| Decided(a, keyed.map(|k| &k[e])))
    }
}

/// Census (tests only): the branches [`emit_affine`] takes, as the emitter used to record them.
#[cfg(test)]
fn census_affine(affine: &Aff) {
    for (_, coefficient) in affine.terms() {
        super::builder::census_hook::branch("coef1", *coefficient == FEE::one());
    }
    let zero = *affine.constant_term() == FEE::zero();
    super::builder::census_hook::affine_zero(!affine.terms().is_empty() && zero);
    if !affine.terms().is_empty() {
        super::builder::census_hook::branch("const0", zero);
    }
}

/// Fold the affine expression as the host does. Coefficient one needs no constant and its leading
/// term needs no multiply. The value-blind body's ([`kc_body::bus::emit_affine`]) over the decided
/// expression.
pub fn emit_affine(b: &mut LfmBuilder, affine: &Aff, values: &[Ext]) -> Ext {
    #[cfg(test)]
    census_affine(affine);
    kc_body::bus::emit_affine(b, Decided(affine, None), values)
}

/// INSTRUCTIONS [`emit_affine`] emits, added to `cost`.
///
/// One row per term, less the one a leading coefficient of one saves; one more
/// for a nonzero constant. The interned values are every coefficient that is
/// not one, and the constant when it is carried at all.
pub fn affine_cost(affine: &Aff, cost: &mut Cost) {
    for (index, (_, coefficient)) in affine.terms().iter().enumerate() {
        if *coefficient == FEE::one() {
            // The leading term needs no row: the factor's wire IS the running
            // value. Every later one is an add.
            if index > 0 {
                cost.op();
            }
        } else {
            cost.constant(*coefficient);
            cost.op();
        }
    }

    let constant = affine.constant_term();
    if affine.terms().is_empty() {
        // A constant expression is one `LFM_CONST` and no arithmetic — and a
        // zero constant still costs that row, because the wire has to exist.
        cost.constant(*constant);
    } else if *constant != FEE::zero() {
        cost.constant(*constant);
        cost.op();
    }
}

/// Emit the signed multiplicity and `z − fingerprint`. Use `α⁰` for the bus ID and `α^{p+1}` for
/// element `p`. The supplied powers must come from the sampled `α`. The value-blind body's
/// ([`kc_body::bus::emit_interaction`]) over the decided interaction ([`Decided`]).
pub fn emit_interaction(
    b: &mut LfmBuilder,
    shape: &Shape,
    z: Ext,
    alpha_powers: &[Ext],
    values: &[Ext],
) -> (Ext, Ext) {
    #[cfg(test)]
    {
        census_affine(&shape.numerator);
        shape.elements.iter().for_each(census_affine);
    }
    // The bus id is left to the pool ([`kc_body::ConstUse::Pool`]): one lookup, as before.
    kc_body::bus::emit_interaction(
        b,
        Decided(&shape.numerator, None),
        kc_body::ConstUse::Pool(shape.bus_id),
        shape.elements.iter().map(|a| Decided(a, None)),
        z,
        alpha_powers,
        values,
    )
}

/// A bus into a piece key ([`kc_body::piece::PieceKey`]), as [`emit_interaction`] reads it: per
/// interaction its numerator and elements decided as the body decides them (each element after a
/// marker), its bus id left to the pool.
pub(crate) fn put_bus_key(
    shapes: &[Shape],
    words: &mut Vec<u64>,
    elits: &mut Vec<kc_body::ConstUse<FEE>>,
) {
    words.push(shapes.len() as u64);
    for shape in shapes {
        kc_body::bus::put_affine_key(Decided(&shape.numerator, None), words, elits);
        elits.push(kc_body::ConstUse::Pool(shape.bus_id));
        for element in &shape.elements {
            words.push(6);
            kc_body::bus::put_affine_key(Decided(element, None), words, elits);
        }
        words.push(7);
    }
}

/// INSTRUCTIONS [`emit_interaction`] emits, added to `cost`.
pub fn interaction_cost(shape: &Shape, cost: &mut Cost) {
    affine_cost(&shape.numerator, cost);
    // The fingerprint opens at the bus id, one `LFM_CONST`.
    cost.constant(shape.bus_id);
    for element in &shape.elements {
        affine_cost(element, cost);
        // One `MulAdd` folding this element's alpha power in.
        cost.op();
    }
    // `z − fingerprint`.
    cost.op();
}

/// Read powers through exponent `max |elements|`, inclusive. The host allocates one extra power
/// because its width includes the bus ID.
pub fn alpha_powers_read(shapes: &[Shape]) -> usize {
    1 + shapes
        .iter()
        .map(|shape| shape.elements.len())
        .max()
        .unwrap_or(0)
}

/// Match `eq_evals`: extend the table in reverse variable order, assigning each parent to branches
/// weighted by `1 − r_i` and `r_i`. Include padded interaction slots. The value-blind body's
/// ([`kc_body::bus::emit_eq_evals`]).
pub fn emit_eq_evals(b: &mut LfmBuilder, point: &[Ext]) -> Vec<Ext> {
    kc_body::bus::emit_eq_evals(b, point)
}

/// INSTRUCTIONS [`emit_eq_evals`] emits over `n` variables, added to `cost`.
///
/// One `LFM_CONST` for the seed `1`; one `esub` per variable for `1 − r_i`;
/// two multiplies per live entry per level, `Σ_{level<n} 2·2^level`. Standing
/// alone that is
///
/// ```text
///     eq_evals rows = 1 + n + 2·(2^n − 1)
/// ```
///
/// and it is stated as an identity the gate asserts rather than as a second
/// implementation — the seed's row is shared with any other user of `1` in the
/// same program, which is why this adds to a [`Cost`] instead of returning a
/// number.
pub fn eq_evals_cost(n: usize, cost: &mut Cost) {
    cost.constant(FEE::one());
    cost.ops(n);
    cost.ops(2 * ((1usize << n) - 1));
}

/// Shared bus inputs derived from the transcript and the table's factor wires.
#[derive(Clone, Copy)]
pub struct BusInputs<'a> {
    /// The GKR claim's point, interaction half first.
    pub claim_point: &'a [Ext],
    /// The table's row variables — the tail of `claim_point`.
    pub num_row_vars: usize,
    /// The LogUp challenge `z`.
    pub z: Ext,
    /// `alpha_powers[p]` must be `alpha^p`, and there must be at least
    /// [`alpha_powers_read`] of them.
    pub alpha_powers: &'a [Ext],
    /// The woven factor values the rules index
    /// (`constraint_argument.rs:103-136`).
    pub values: &'a [Ext],
    /// The factor slot holding `eq(row_point, ·)`, which the caller registers
    /// as a public factor.
    pub weight: usize,
}

/// The two rule values a table's bus leaves for the main sumcheck.
#[derive(Debug, Clone, Copy)]
pub struct BusValues {
    pub numerator: Ext,
    pub denominator: Ext,
}

/// The variables the claim point spans — the host's own
/// `multilinear::logup::input_layer_vars`, called rather than restated.
pub fn claim_point_vars(interactions: usize, num_row_vars: usize) -> usize {
    multilinear::logup::input_layer_vars(interactions, num_row_vars)
}

/// Evaluate both `logup::claim_statements` rules directly at the supplied factors. Include the
/// padding weights in the denominator rule.
pub fn emit_claim_statements(
    b: &mut LfmBuilder,
    shapes: &[Shape],
    inputs: &BusInputs<'_>,
) -> BusValues {
    emit_claim_statements_with(b, shapes, inputs, None)
}

/// [`emit_claim_statements`]; with `extras` (route 2, D10: one cell an interaction) interaction
/// `j`'s fingerprint gains `extras[j]` (its denominator `z − fingerprint` loses it): an instance
/// constant the shape's canonical form leaves out, supplied as a cell (`θ·Σ_p α^{p+1}` over the
/// elements whose constant moved by `θ`).
pub fn emit_claim_statements_with(
    b: &mut LfmBuilder,
    shapes: &[Shape],
    inputs: &BusInputs<'_>,
    extras: Option<&[Ext]>,
) -> BusValues {
    if let Some(e) = extras {
        assert_eq!(e.len(), shapes.len(), "one extra an interaction");
    }
    let &BusInputs {
        claim_point,
        num_row_vars,
        z,
        alpha_powers,
        values,
        weight,
    } = inputs;
    assert!(
        !shapes.is_empty(),
        "a table with no bus interactions does not lay out"
    );
    let expected = claim_point_vars(shapes.len(), num_row_vars);
    assert_eq!(
        claim_point.len(),
        expected,
        "the claim point spans the interaction bits and the rows"
    );

    let interaction_point = &claim_point[..claim_point.len() - num_row_vars];
    let weights = emit_eq_evals(b, interaction_point);

    // The tail belongs to the 0/1 padding slots, whose denominators are one and
    // whose numerators vanish — so it reaches the denominator as a sum and the
    // numerator not at all.
    let padding = weights[shapes.len()..]
        .iter()
        .copied()
        .reduce(|acc, w| b.eadd(acc, w));

    let mut numerator: Option<Ext> = None;
    let mut denominator: Option<Ext> = None;
    for (j, (shape, w)) in shapes.iter().zip(&weights).enumerate() {
        let (num, den) = emit_interaction(b, shape, z, alpha_powers, values);
        let den = match extras {
            Some(e) => b.esub(den, e[j]),
            None => den,
        };
        numerator = Some(match numerator {
            None => b.emul(*w, num),
            Some(acc) => b.emul_add(*w, num, acc),
        });
        denominator = Some(match denominator {
            None => b.emul(*w, den),
            Some(acc) => b.emul_add(*w, den, acc),
        });
    }

    let mut numerator = numerator.expect("a non-empty bus batches at least one interaction");
    let mut denominator = denominator.expect("a non-empty bus batches at least one interaction");
    if let Some(padding) = padding {
        denominator = b.eadd(denominator, padding);
    }

    let row = read(values, weight);
    numerator = b.emul(row, numerator);
    denominator = b.emul(row, denominator);

    BusValues {
        numerator,
        denominator,
    }
}

/// INSTRUCTIONS [`emit_claim_statements`] emits.
///
/// Every term by the shape it comes from, with `I = shapes.len()` and
/// `n = ceil_log2(I)`:
///
/// - the weights, `eq_evals_cost(n)`;
/// - the padding fold, `2^n − I − 1` adds when there are padding slots at all;
/// - each interaction's two values, `interaction_cost`;
/// - `2I` rows batching them, one `Mul` opening each of the two folds and a
///   `MulAdd` for every later interaction;
/// - one add folding the padding into the denominator, when there is one;
/// - two multiplies by the row weight.
pub fn claim_statements_cost(shapes: &[Shape], num_row_vars: usize) -> Cost {
    let mut cost = Cost::default();
    let interactions = shapes.len();
    let n = claim_point_vars(interactions, num_row_vars) - num_row_vars;
    eq_evals_cost(n, &mut cost);

    let padding = (1usize << n) - interactions;
    if padding > 0 {
        cost.ops(padding - 1);
    }

    for shape in shapes {
        interaction_cost(shape, &mut cost);
    }
    cost.ops(2 * interactions);
    if padding > 0 {
        cost.op();
    }
    cost.ops(2);

    cost
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
/// Fold the affine expression as the host does. Coefficient one needs no constant and its leading
/// term needs no multiply.
fn legacy_emit_affine(b: &mut LfmBuilder, affine: &Aff, values: &[Ext]) -> Ext {
    let mut accumulated: Option<Ext> = None;
    for (slot, coefficient) in affine.terms() {
        let value = read(values, *slot);
        let unit = *coefficient == FEE::one();
        accumulated = Some(match (accumulated, unit) {
            (None, true) => value,
            // A coefficient may carry per-instance data (a page table's base or size): a literal
            // under the uniform form, so whether it is a constant row never depends on its value
            // (an interned value that happens to be a release constant would be absolute).
            (None, false) => {
                let c = b.ext_lit(coefficient);
                b.emul(c, value)
            }
            (Some(acc), true) => b.eadd(value, acc),
            (Some(acc), false) => {
                let c = b.ext_lit(coefficient);
                b.emul_add(c, value, acc)
            }
        });
    }

    let constant = affine.constant_term();
    match accumulated {
        None => b.ext_lit(constant),
        Some(acc) if *constant == FEE::zero() => acc,
        Some(acc) => {
            // A constant term carries per-instance data (a page base, an offset): a fresh row
            // under the uniform literal form.
            let k = b.ext_lit(constant);
            b.eadd(acc, k)
        }
    }
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
/// Emit the signed multiplicity and `z − fingerprint`. Use `α⁰` for the bus ID and `α^{p+1}` for
/// element `p`. The supplied powers must come from the sampled `α`.
fn legacy_emit_interaction(
    b: &mut LfmBuilder,
    shape: &Shape,
    z: Ext,
    alpha_powers: &[Ext],
    values: &[Ext],
) -> (Ext, Ext) {
    let numerator = legacy_emit_affine(b, &shape.numerator, values);

    let mut fingerprint = b.ext_const(&shape.bus_id);
    for (index, element) in shape.elements.iter().enumerate() {
        let value = legacy_emit_affine(b, element, values);
        let power = *alpha_powers.get(index + 1).unwrap_or_else(|| {
            panic!(
                "bus element {index} rides alpha^{}, but only {} powers were supplied",
                index + 1,
                alpha_powers.len()
            )
        });
        fingerprint = b.emul_add(power, value, fingerprint);
    }
    let denominator = b.esub(z, fingerprint);

    (numerator, denominator)
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
/// Match `eq_evals`: extend the table in reverse variable order, assigning each parent to branches
/// weighted by `1 − r_i` and `r_i`. Include padded interaction slots.
fn legacy_emit_eq_evals(b: &mut LfmBuilder, point: &[Ext]) -> Vec<Ext> {
    let one = b.ext_const(&FEE::one());
    let mut table = vec![one; 1usize << point.len()];
    for (level, r) in point.iter().rev().enumerate() {
        let one_minus = b.esub(one, *r);
        let half = 1usize << level;
        for index in 0..half {
            let live = table[index];
            table[half + index] = b.emul(live, *r);
            table[index] = b.emul(live, one_minus);
        }
    }
    table
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;
    use crate::tables::types::FE;

    fn fee(x: u64) -> FEE {
        FE::from(x).to_extension::<GoldilocksExtension>()
    }

    /// The ported emitters are the pre-port ones instruction for instruction, over unit and
    /// scaled coefficients, zero and nonzero constants, termless affines, a pooled and a fresh
    /// bus id, on interned and uniform builders with an open and a closed pool.
    #[test]
    fn ported_bus_emitters_match_the_legacy_ones() {
        let affs = vec![
            Aff::constant(FEE::zero()),
            Aff::constant(fee(7)),
            Aff::factor(0),
            Aff::new(vec![(0, FEE::one()), (1, fee(3))], FEE::zero()),
            Aff::new(vec![(1, fee(3)), (0, FEE::one())], fee(5)),
            Aff::new(vec![(2, fee(2))], FEE::zero()),
            Aff::new(vec![(0, FEE::one()), (2, FEE::one())], fee(1)),
        ];
        let shapes: Vec<Shape> = (0..affs.len())
            .map(|i| Shape {
                numerator: affs[i].clone(),
                bus_id: fee(if i % 2 == 0 { 11 } else { 40 + i as u64 }),
                elements: affs[..=i].to_vec(),
            })
            .collect();
        for (uniform, closed) in [(false, false), (true, false), (true, true)] {
            let run = |legacy: bool| {
                let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                b.intern_release(&[ext_word(&fee(11)), ext_word(&FEE::one())]);
                if closed {
                    b.close_pool();
                }
                let vals: Vec<Ext> = (0..3).map(|i| b.ext_lit(&fee(100 + i))).collect();
                let z = b.ext_lit(&fee(9));
                let pw: Vec<Ext> = (0..9).map(|i| b.ext_lit(&fee(200 + i))).collect();
                for a in &affs {
                    let _ = if legacy {
                        legacy_emit_affine(&mut b, a, &vals)
                    } else {
                        emit_affine(&mut b, a, &vals)
                    };
                }
                for s in &shapes {
                    let _ = if legacy {
                        legacy_emit_interaction(&mut b, s, z, &pw, &vals)
                    } else {
                        emit_interaction(&mut b, s, z, &pw, &vals)
                    };
                }
                let _ = if legacy {
                    legacy_emit_eq_evals(&mut b, &vals)
                } else {
                    emit_eq_evals(&mut b, &vals)
                };
                format!("{:?}", b.instrs())
            };
            assert_eq!(run(true), run(false), "uniform {uniform} closed {closed}");
        }
    }
}
