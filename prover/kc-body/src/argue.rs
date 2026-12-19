//! The batched argue's C phase and its column claims (the prover's `lfm::whir_batch`
//! `emit_argue_rest_xi` and table terms, `lfm::whir_bus::emit_claim_statements_with`,
//! `lfm::whir_table::emit_selector`, `lfm::whir_reduce::emit_claim_reduce_verify` and
//! `lfm::whir_poly::emit_shift_eval`).
//!
//! A table reaches the body as a [`TableIn`] (its kind's constraint DAG, roots, public selectors
//! and factor list) and each bus pair's interactions as a [`BusIn`]: functions of the table's kind
//! and shape, never of instance values.

use alloc::vec;
use alloc::vec::Vec;

use crate::air::{self, Step};
use crate::bus::{self, AffineIn};
use crate::hint::{
    AfterGWords, LadderStepWires, LadderWords, ReduceParts, hint_after_g, hint_ladders,
};
use crate::ladder::{Claim, LadderPlan, emit_ladders, emit_sumcheck_rounds};
use crate::piece::{OutExt, PieceKey, PieceOut, Ports};
use crate::poly::{emit_challenge_powers, emit_eq_eval};
use crate::pre::{Leg, emit_leg};
use crate::tr::Transcript;
use crate::{Code, ConstUse, KcBuild};

/// A committed factor's source: its column, read at a frame-step offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub column: usize,
    pub offset: usize,
}

/// One table as the argue reads it.
pub trait TableIn<L> {
    /// The table's row variables.
    fn num_vars(&self) -> usize;
    /// Its committed columns.
    fn num_columns(&self) -> usize;
    /// The constraint DAG's steps, in order.
    fn steps(&self) -> impl ExactSizeIterator<Item = Step<L>>;
    /// Each batched root: its step and its selector factor.
    fn roots(&self) -> impl ExactSizeIterator<Item = (u32, Option<usize>)>;
    /// Each public selector's exempt tail (rows), in factor order.
    fn selectors(&self) -> impl ExactSizeIterator<Item = usize>;
    /// The factor list in rule order: a committed factor's source, or `None` (public).
    fn kinds(&self) -> impl ExactSizeIterator<Item = Option<Source>> + Clone;
}

/// One class's interactions of a table (the bus with the challenges factored out).
pub trait BusIn<L> {
    /// An affine form of the bus (a numerator or an element).
    type Affine<'s>: AffineIn<L>
    where
        Self: 's;
    /// The interactions.
    fn interactions(&self) -> usize;
    /// Interaction `j`'s numerator.
    fn numerator(&self, j: usize) -> Self::Affine<'_>;
    /// Interaction `j`'s bus id, resolved as the key says.
    fn bus_id(&self, j: usize) -> ConstUse<L>;
    /// Interaction `j`'s elements, in order.
    fn elements(&self, j: usize) -> impl Iterator<Item = Self::Affine<'_>>;
}

/// One bus pair of a table in the C phase: the claim its class's ladders left, its interactions in
/// that class, and the class's challenges.
pub struct Pair<'a, B: KcBuild, U> {
    pub claim: &'a Claim<B::Ext>,
    pub bus: U,
    pub z: B::Ext,
    pub alpha_powers: &'a [B::Ext],
}

impl<B: KcBuild, U: Copy> Clone for Pair<'_, B, U> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: KcBuild, U: Copy> Copy for Pair<'_, B, U> {}

/// A table's bus pairs: the global pair at `λ, λ²` and the local pair at `λ³, λ⁴`, each when the
/// table has an interaction in that class.
pub struct TablePair<'a, B: KcBuild, U> {
    pub global: Option<Pair<'a, B, U>>,
    pub local: Option<Pair<'a, B, U>>,
}

impl<B: KcBuild, U: Copy> Clone for TablePair<'_, B, U> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: KcBuild, U: Copy> Copy for TablePair<'_, B, U> {}

/// The C phase's challenges a table's term reads: the constraint point `r`, `ξ`, the `β` powers,
/// `λ, λ², λ³` and, in a group that argues local lookups, `λ⁴`.
#[derive(Clone, Copy)]
pub struct TermContext<'a, E> {
    pub r: &'a [E],
    pub xi: &'a [E],
    pub betas: &'a [E],
    pub lambdas: [E; 3],
    pub lambda4: Option<E>,
}

/// The places the caller may record at (tests): each returns nothing and reads the builder only,
/// so the emission is the same with or without them.
pub trait ArgueProbe<B: KcBuild, U> {
    /// A batched walk's ladders are verified.
    fn gkr(&mut self, b: &B);
    /// The constraint rounds are folded (`num_vars` of them).
    fn rounds(&mut self, b: &B, num_vars: usize);
    /// Table `t`'s term is built.
    fn term(&mut self, b: &B, t: usize);
    /// Table `t`'s term starts after its public factors (each present pair's interactions).
    fn term_at(
        &mut self,
        t: usize,
        row_vars: usize,
        padded: bool,
        extras: bool,
        global: Option<&U>,
        local: Option<&U>,
    );
    /// Every table's column claims are settled.
    fn reduced(&mut self, b: &B);
}

/// The argue's structure: the constraint sumcheck's rounds and degree, whether the group argues
/// local lookups, and each table's shift (a shifted table's claims are reduced).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArguePlan {
    pub num_vars: usize,
    pub degree: usize,
    pub local: bool,
    pub shifted: Vec<bool>,
}

/// A shifted table's reduction wires: its sumcheck rounds and its column values.
pub type Reduce<'a, E> = (&'a [Vec<E>], &'a [E]);

/// A table's column claims: the point they are claimed at and their values.
pub type ColumnClaims<E> = (Vec<E>, Vec<E>);

/// The proof's C-phase wires: `n_max` rounds of `D_max` evaluations, each table's committed
/// factors' values, and each table's reduction (present exactly for a shifted table).
pub struct ArgueWires<'a, E> {
    pub constraint: &'a [Vec<E>],
    pub factor_values: &'a [Vec<E>],
    pub reduces: &'a [Option<Reduce<'a, E>>],
}

/// The multilinear row selector `s(x) = 1 − geq(x, cutoff)`, `cutoff = 2^n − exempt`, most
/// significant variable first.
pub fn emit_selector<B: KcBuild>(b: &mut B, exempt: usize, point: &[B::Ext]) -> B::Ext {
    b.enter("emit_selector");
    let num_vars = point.len();
    let size = 1usize << num_vars;
    assert!(
        exempt <= size,
        "a selector cannot exempt more rows than the table has: {exempt} of {size}"
    );
    let one = b.ext_code(Code::One);
    if exempt == 0 {
        b.leave("emit_selector");
        return one;
    }
    let cutoff = size - exempt;
    if cutoff == 0 {
        // Every row is exempt: the constraint applies nowhere.
        let zero = b.ext_code(Code::Zero);
        b.leave("emit_selector");
        return zero;
    }
    // `None` is the literal the host starts from: `prefix = 1`, `geq = 0`.
    let mut prefix: Option<B::Ext> = None;
    let mut geq: Option<B::Ext> = None;
    for (i, x) in point.iter().enumerate() {
        let bit = (cutoff >> (num_vars - 1 - i)) & 1;
        if bit == 0 {
            geq = Some(match (prefix, geq) {
                (None, None) => *x,
                (None, Some(running)) => b.eadd(*x, running),
                (Some(above), None) => b.emul(above, *x),
                (Some(above), Some(running)) => b.emul_add(above, *x, running),
            });
            let one_minus = b.esub(one, *x);
            prefix = Some(match prefix {
                None => one_minus,
                Some(above) => b.emul(above, one_minus),
            });
        } else {
            prefix = Some(match prefix {
                None => *x,
                Some(above) => b.emul(above, *x),
            });
        }
    }
    let prefix = prefix.expect("a live selector reads at least one variable");
    let total = match geq {
        None => prefix,
        Some(running) => b.eadd(running, prefix),
    };
    let out = b.esub(one, total);
    b.leave("emit_selector");
    out
}

/// The three kernels a shift step can read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShiftKernel {
    Eq,
    Carry,
    NoCarry,
}

/// `(source state, kernel, target state)`.
type ShiftStep = (usize, ShiftKernel, usize);

/// A step's contributions at shift bit `bit` from the live carry states.
fn shift_contributions(bit: usize, live: [bool; 2]) -> Vec<ShiftStep> {
    let mut out = Vec::new();
    for (c, &alive) in live.iter().enumerate() {
        if !alive {
            continue;
        }
        match bit + c {
            0 => out.push((c, ShiftKernel::Eq, 0)),
            1 => {
                out.push((c, ShiftKernel::NoCarry, 0));
                out.push((c, ShiftKernel::Carry, 1));
            }
            _ => out.push((c, ShiftKernel::Eq, 1)),
        }
    }
    out
}

/// The shift kernel `shift_k(x, y) = [y = x + k]` over `n = len` variables, least significant bit
/// last.
pub fn emit_shift_eval<B: KcBuild>(b: &mut B, x: &[B::Ext], y: &[B::Ext], k: usize) -> B::Ext {
    b.enter("emit_shift_eval");
    assert_eq!(
        x.len(),
        y.len(),
        "a shift's two points must have the same number of variables"
    );
    let one = b.ext_code(Code::One);
    let n = x.len();
    if n == 0 {
        b.leave("emit_shift_eval");
        return one;
    }
    // `None` is the zero weight; `Some(None)` is the literal one; `Some(Some(w))` is a wire.
    let mut state: [Option<Option<B::Ext>>; 2] = [Some(None), None];
    for t in 0..n {
        let j = n - 1 - t;
        let (xj, yj) = (x[j], y[j]);
        let live = [state[0].is_some(), state[1].is_some()];
        let steps = shift_contributions((k >> t) & 1, live);
        let reads = |kernel: ShiftKernel| steps.iter().any(|&(_, used, _)| used == kernel);
        let uses_eq = reads(ShiftKernel::Eq);
        let uses_carry = reads(ShiftKernel::Carry);
        let uses_no_carry = reads(ShiftKernel::NoCarry);
        let not_x = (uses_eq || uses_no_carry).then(|| b.esub(one, xj));
        let not_y = (uses_eq || uses_carry).then(|| b.esub(one, yj));
        let eq = uses_eq.then(|| {
            let xy = b.emul(xj, yj);
            b.emul_add(
                not_x.expect("eq reads 1 − x"),
                not_y.expect("eq reads 1 − y"),
                xy,
            )
        });
        let carry = uses_carry.then(|| b.emul(xj, not_y.expect("carry reads 1 − y")));
        let no_carry = uses_no_carry.then(|| b.emul(not_x.expect("no_carry reads 1 − x"), yj));
        let kernel = |which: ShiftKernel| match which {
            ShiftKernel::Eq => eq.expect("the step reads eq"),
            ShiftKernel::Carry => carry.expect("the step reads carry"),
            ShiftKernel::NoCarry => no_carry.expect("the step reads no_carry"),
        };
        let mut next: [Option<B::Ext>; 2] = [None, None];
        for &(source, which, target) in &steps {
            let value = kernel(which);
            let weight = state[source].expect("a dead state makes no contribution");
            next[target] = Some(match (next[target], weight) {
                (None, None) => value,
                (None, Some(w)) => b.emul(w, value),
                (Some(acc), None) => b.eadd(acc, value),
                (Some(acc), Some(w)) => b.emul_add(w, value, acc),
            });
        }
        state = [next[0].map(Some), next[1].map(Some)];
    }
    let out = match (state[0], state[1]) {
        (Some(a), Some(c)) => {
            let a = a.expect("a state past the first step is a wire");
            let c = c.expect("a state past the first step is a wire");
            b.eadd(a, c)
        }
        (Some(only), None) | (None, Some(only)) => {
            only.expect("a state past the first step is a wire")
        }
        (None, None) => unreachable!("some carry state survives every step"),
    };
    b.leave("emit_shift_eval");
    out
}

/// The variables a bus claim point spans: the interaction bits, then the rows.
pub fn claim_point_vars(interactions: usize, num_row_vars: usize) -> usize {
    num_row_vars + interactions.next_power_of_two().trailing_zeros() as usize
}

/// Both `logup::claim_statements` rules at the woven factors `values` (the denominator's
/// padding weights included), times the row weight at factor `weight`; with `extras` interaction
/// `j`'s denominator loses `extras[j]`. `(numerator, denominator)`.
#[allow(clippy::too_many_arguments)]
pub fn emit_claim_statements<B: KcBuild, U: BusIn<B::LitExt>>(
    b: &mut B,
    bus: &U,
    claim_point: &[B::Ext],
    num_row_vars: usize,
    z: B::Ext,
    alpha_powers: &[B::Ext],
    values: &[B::Ext],
    weight: usize,
    extras: Option<&[B::Ext]>,
) -> (B::Ext, B::Ext) {
    let count = bus.interactions();
    if let Some(e) = extras {
        assert_eq!(e.len(), count, "one extra an interaction");
    }
    assert!(
        count > 0,
        "a table with no bus interactions does not lay out"
    );
    assert_eq!(
        claim_point.len(),
        claim_point_vars(count, num_row_vars),
        "the claim point spans the interaction bits and the rows"
    );
    let interaction_point = &claim_point[..claim_point.len() - num_row_vars];
    let weights = bus::emit_eq_evals(b, interaction_point);
    // The padding slots' denominators are one and their numerators vanish.
    let padding = weights[count..]
        .iter()
        .copied()
        .reduce(|acc, w| b.eadd(acc, w));
    let mut numerator: Option<B::Ext> = None;
    let mut denominator: Option<B::Ext> = None;
    for (j, w) in weights.iter().take(count).enumerate() {
        let (num, den) = bus::emit_interaction(
            b,
            bus.numerator(j),
            bus.bus_id(j),
            bus.elements(j),
            z,
            alpha_powers,
            values,
        );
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
    let numerator = numerator.expect("a non-empty bus batches at least one interaction");
    let mut denominator = denominator.expect("a non-empty bus batches at least one interaction");
    if let Some(padding) = padding {
        denominator = b.eadd(denominator, padding);
    }
    let row = match values.get(weight) {
        Some(v) => *v,
        None => panic!(
            "the bus reads factor {weight}, but only {} were supplied",
            values.len()
        ),
    };
    (b.emul(row, numerator), b.emul(row, denominator))
}

/// Committed and public factors woven in rule order, the weight tables after them.
pub fn weave<E: Copy, K: Iterator<Item = Option<Source>> + Clone>(
    kinds: K,
    committed: &[E],
    public: &[E],
) -> Vec<E> {
    let want_committed = kinds.clone().filter(Option::is_some).count();
    let total = kinds.clone().count();
    assert_eq!(
        committed.len(),
        want_committed,
        "one proof value per committed factor"
    );
    let want_public = total - want_committed;
    assert!(
        public.len() >= want_public,
        "one computed value per public factor, plus the weight tables"
    );
    let (public, weights) = public.split_at(want_public);
    let mut committed = committed.iter();
    let mut public = public.iter();
    let mut values: Vec<E> = Vec::with_capacity(total + weights.len());
    for kind in kinds {
        let v = match kind {
            Some(_) => committed.next(),
            None => public.next(),
        };
        values.push(*v.expect("the counts were checked"));
    }
    values.extend_from_slice(weights);
    values
}

/// One table's term of the C phase's rebuilt sum: its rules with its own equality weights at its
/// row point, plus each bus pair's statements at `λ^j`, times `padding` for a table shorter than
/// the group.
#[allow(clippy::too_many_arguments)]
pub fn emit_table_term<B: KcBuild, I: TableIn<B::LitExt>, U: BusIn<B::LitExt> + Copy>(
    b: &mut B,
    probe: &mut impl ArgueProbe<B, U>,
    t: usize,
    table: &I,
    pair: TablePair<'_, B, U>,
    factor_values: &[B::Ext],
    ctx: &TermContext<'_, B::Ext>,
    padding: Option<B::Ext>,
) -> B::Ext {
    b.enter("emit_table_term");
    let num_vars = table.num_vars();
    let at = &ctx.r[..num_vars];
    let mut public: Vec<B::Ext> = Vec::new();
    for exempt in table.selectors() {
        let s = emit_selector(b, exempt, at);
        public.push(s);
    }
    let e = emit_eq_eval(b, &ctx.xi[..num_vars], at);
    public.push(e);
    // Each pair's `eq` weight at its claim's row point, in pair order.
    for pair in [pair.global, pair.local].into_iter().flatten() {
        let claim_point = &pair.claim.0;
        let row_point = &claim_point[claim_point.len() - num_vars..];
        let e = emit_eq_eval(b, row_point, at);
        public.push(e);
    }
    b.enter("emit_table_term_at");
    let out = emit_table_term_at_with(
        b,
        probe,
        t,
        table,
        pair,
        factor_values,
        ctx,
        &public,
        num_vars,
        padding,
        [None, None],
    );
    b.leave("emit_table_term_at");
    b.leave("emit_table_term");
    out
}

/// [`emit_table_term`] after its public factors (`public`: the selectors at the row point,
/// `eq(ξ, row point)`, each present pair's `eq(claim row point, row point)`), with each class
/// pair's per-interaction fingerprint extras.
#[allow(clippy::too_many_arguments)]
pub fn emit_table_term_at_with<B: KcBuild, I: TableIn<B::LitExt>, U: BusIn<B::LitExt> + Copy>(
    b: &mut B,
    probe: &mut impl ArgueProbe<B, U>,
    t: usize,
    table: &I,
    pair: TablePair<'_, B, U>,
    factor_values: &[B::Ext],
    ctx: &TermContext<'_, B::Ext>,
    public: &[B::Ext],
    row_vars: usize,
    padding: Option<B::Ext>,
    extras: [Option<&[B::Ext]>; 2],
) -> B::Ext {
    b.enter("emit_table_term_at_with");
    probe.term_at(
        t,
        row_vars,
        padding.is_some(),
        extras.iter().any(Option::is_some),
        pair.global.as_ref().map(|p| &p.bus),
        pair.local.as_ref().map(|p| &p.bus),
    );
    let [lambda, lambda2, lambda3] = ctx.lambdas;
    let kinds = table.kinds();
    let factors = kinds.len();
    let (weight_r, weight_z) = (factors, factors + 1);
    let values = weave(kinds, factor_values, public);
    let num_roots = table.roots().len();
    type Powered<'p, B, U, E> = (usize, Pair<'p, B, U>, (E, E));
    let present: Vec<Powered<'_, B, U, B::Ext>> = [(1usize, pair.global), (3, pair.local)]
        .into_iter()
        .filter_map(|(first, pair)| pair.map(|pair| (first, pair)))
        .map(|(first, pair)| {
            let powers = match first {
                1 => (lambda, lambda2),
                _ => (lambda3, ctx.lambda4.expect("a local pair in a local group")),
            };
            (first, pair, powers)
        })
        .collect();
    // A piece: its key the table's constraint program and each present pair's bus (their
    // literals by value), the factor count and the padding and extras flags; its ports the woven
    // factors, the `β` powers, each pair's `λ` powers, `z`, claim point's interaction part (the
    // body reads nothing past it, so the table's row count is not key), `α` powers and extras,
    // and the padding.
    let mut words = vec![factors as u64, u64::from(padding.is_some())];
    let mut elits = Vec::new();
    put_table_key(table, &mut words, &mut elits);
    for (first, pair, _) in &present {
        let extra = extras[usize::from(*first == 3)];
        words.extend([*first as u64, extra.map_or(0, |e| e.len() as u64 + 1)]);
        put_bus_key(&pair.bus, &mut words, &mut elits);
    }
    let key = PieceKey {
        label: "table_term",
        words,
        lits: Vec::new(),
        elits,
    };
    let mut ports = Ports::<B>::new();
    ports.ext_run(&values);
    ports.ext_run(&ctx.betas[..num_roots]);
    for (first, pair, (ln, ld)) in &present {
        let point = &pair.claim.0;
        assert_eq!(
            point.len(),
            claim_point_vars(pair.bus.interactions(), row_vars),
            "the claim point spans the interaction bits and the rows"
        );
        ports.ext_run(&[*ln, *ld, pair.z]);
        ports.ext_run(&point[..point.len() - row_vars]);
        ports.ext_run(pair.alpha_powers);
        if let Some(e) = extras[usize::from(*first == 3)] {
            ports.ext_run(e);
        }
    }
    if let Some(p) = padding {
        ports.ext_run(&[p]);
    }
    let OutExt(out) = b.piece(&key, &ports, |b, _| {
        let combined = air::emit_combine(
            b,
            table.steps(),
            table.roots(),
            &ctx.betas[..num_roots],
            &values,
        );
        let zerocheck = b.emul(values[weight_r], combined);
        let mut value = zerocheck;
        for (k, (first, pair, (ln, ld))) in present.iter().enumerate() {
            let (num, den) = emit_claim_statements(
                b,
                &pair.bus,
                &pair.claim.0,
                row_vars,
                pair.z,
                pair.alpha_powers,
                &values,
                weight_z + k,
                extras[usize::from(*first == 3)],
            );
            value = b.emul_add(*ln, num, value);
            value = b.emul_add(*ld, den, value);
        }
        OutExt(match padding {
            Some(padding) => b.emul(value, padding),
            None => value,
        })
    });
    b.leave("emit_table_term_at_with");
    out
}

/// A table's constraint program into a piece key ([`PieceKey`]): each step's tag and operands (a
/// fixed step's constant, as decided, to the extension literals), then each root and its
/// selector.
pub fn put_table_key<L: Copy, I: TableIn<L>>(
    table: &I,
    words: &mut Vec<u64>,
    elits: &mut Vec<ConstUse<L>>,
) {
    let steps = table.steps();
    words.push(steps.len() as u64);
    for step in steps {
        match step {
            Step::Fixed(c) => {
                words.push(0);
                elits.push(c);
            }
            Step::Var(s) => words.extend([1, u64::from(s)]),
            Step::Add(a, c) => words.extend([2, u64::from(a), u64::from(c)]),
            Step::Sub(a, c) => words.extend([3, u64::from(a), u64::from(c)]),
            Step::Mul(a, c) => words.extend([4, u64::from(a), u64::from(c)]),
            Step::Neg(a) => words.extend([5, u64::from(a)]),
        }
    }
    let roots = table.roots();
    words.push(roots.len() as u64);
    for (root, selector) in roots {
        words.extend([u64::from(root), selector.map_or(0, |s| s as u64 + 1)]);
    }
}

/// A bus into a piece key: per interaction its numerator, its bus id (an extension literal, as
/// decided) and its elements, each element after a marker ([`bus::put_affine_key`]).
pub fn put_bus_key<L: Copy, U: BusIn<L>>(
    bus: &U,
    words: &mut Vec<u64>,
    elits: &mut Vec<ConstUse<L>>,
) {
    let count = bus.interactions();
    words.push(count as u64);
    for j in 0..count {
        bus::put_affine_key(bus.numerator(j), words, elits);
        elits.push(bus.bus_id(j));
        for element in bus.elements(j) {
            words.push(6);
            bus::put_affine_key(element, words, elits);
        }
        words.push(7);
    }
}

/// A table's column claims when every committed factor reads its column unshifted: each column's
/// claim is its factor's value, and a column read twice is claimed the same both times.
pub fn emit_direct_columns<B: KcBuild>(
    b: &mut B,
    sources: &[Source],
    factor_values: &[B::Ext],
    num_columns: usize,
) -> Vec<B::Ext> {
    b.enter("emit_direct_columns");
    assert_eq!(sources.len(), factor_values.len(), "one value per factor");
    let mut columns: Vec<Option<B::Ext>> = vec![None; num_columns];
    for (source, value) in sources.iter().zip(factor_values) {
        assert_eq!(source.offset, 0, "an unshifted table");
        match columns[source.column] {
            Some(claimed) => b.assert_eq_ext(claimed, *value),
            None => columns[source.column] = Some(*value),
        }
    }
    let out = columns
        .into_iter()
        .map(|c| c.expect("every column is read by a factor"))
        .collect();
    b.leave("emit_direct_columns");
    out
}

/// The reduce sumcheck's degree.
pub const REDUCE_DEGREE: usize = 2;

/// `claim_reduce::verify`: a shifted table's factor claims reduced to column claims at a fresh
/// point. `(point, column values)`.
#[allow(clippy::too_many_arguments)]
pub fn emit_claim_reduce<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    sumcheck: &[Vec<B::Ext>],
    column_values: &[B::Ext],
    sources: &[Source],
    factor_values: &[B::Ext],
    alpha: &[B::Ext],
    num_columns: usize,
) -> ColumnClaims<B::Ext> {
    b.enter("emit_claim_reduce_verify");
    assert_eq!(
        sources.len(),
        factor_values.len(),
        "one value per factor — the host's `check_shape`, made emit-time"
    );
    assert!(!sources.is_empty(), "a table has factors");
    assert_eq!(
        column_values.len(),
        num_columns,
        "one value per committed column"
    );
    assert_eq!(
        sumcheck.len(),
        alpha.len(),
        "the reduce sumcheck runs over the table's variables"
    );
    assert!(
        sources.iter().all(|s| s.column < num_columns),
        "every factor reads a column the table committed"
    );
    for &value in factor_values {
        t.absorb_ext(b, value);
    }
    let gamma = t.sample_ext(b);
    let weights = emit_challenge_powers(b, gamma, sources.len());
    // `Σ γ^i · v_i`, with the first weight the literal one.
    let mut claimed = factor_values[0];
    for (weight, &value) in weights.iter().zip(factor_values).skip(1) {
        claimed = b.emul_add(*weight, value, claimed);
    }
    let mut point = Vec::with_capacity(alpha.len());
    for round in sumcheck {
        assert_eq!(
            round.len(),
            REDUCE_DEGREE,
            "the reduce sumcheck is degree two"
        );
        for &evaluation in round {
            t.absorb_ext(b, evaluation);
        }
        point.push(t.sample_ext(b));
    }
    let residual = emit_sumcheck_rounds(b, claimed, sumcheck, &point);
    let mut offsets: Vec<usize> = sources.iter().map(|s| s.offset).collect();
    offsets.sort_unstable();
    offsets.dedup();
    let mut rebuilt: Option<B::Ext> = None;
    for offset in offsets {
        let mut batched: Option<B::Ext> = None;
        for (i, source) in sources.iter().enumerate() {
            if source.offset != offset {
                continue;
            }
            let column = column_values[source.column];
            batched = Some(match batched {
                // `γ^0` is the literal one: the column value IS the term.
                None if i == 0 => column,
                None => b.emul(weights[i], column),
                Some(acc) => b.emul_add(weights[i], column, acc),
            });
        }
        let batched = batched.expect("an offset in the list has a factor reading it");
        let kernel = emit_shift_eval(b, alpha, &point, offset);
        rebuilt = Some(match rebuilt {
            None => b.emul(kernel, batched),
            Some(acc) => b.emul_add(kernel, batched, acc),
        });
    }
    let rebuilt = rebuilt.expect("a table has at least one offset");
    b.assert_eq_ext(rebuilt, residual);
    for &value in column_values {
        t.absorb_ext(b, value);
    }
    b.leave("emit_claim_reduce_verify");
    (point, column_values.to_vec())
}

/// The constraint sumcheck's rounds (each its `degree` evaluations absorbed, its challenge
/// drawn), one piece: its ports are the transcript's state (standing after the draw of `λ`) and
/// every round's evaluations; it hands back the challenges, and the transcript resumes from the
/// state after the last draw.
pub fn emit_xi_rounds<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    constraint: &[Vec<B::Ext>],
    degree: usize,
) -> Vec<B::Ext> {
    let key = PieceKey {
        label: "xi_rounds",
        words: vec![degree as u64, constraint.len() as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let entry = t.squeezed();
    let mut ports = Ports::<B>::new();
    entry.put(&mut ports);
    for evaluations in constraint {
        ports.ext_run(evaluations);
    }
    let (drawn, exit): (Vec<OutExt<B::Ext>>, T::State) = b.piece(&key, &ports, |b, _| {
        let mut t = T::resumed(entry);
        let mut drawn = Vec::with_capacity(constraint.len());
        for evaluations in constraint {
            b.enter("xi_round");
            assert_eq!(evaluations.len(), degree, "D_max evaluations a round");
            for e in evaluations {
                t.absorb_ext(b, *e);
            }
            drawn.push(OutExt(t.sample_ext(b)));
            b.leave("xi_round");
        }
        (drawn, t.squeezed())
    });
    *t = T::resumed(exit);
    drawn.into_iter().map(|OutExt(r)| r).collect()
}

/// The batched argue after its ladders: draw `ξ`, absorb the global and then local claims in table
/// order, draw `λ`, verify the constraint sumcheck, rebuild every table's term at its point
/// (batched with `λ^{st}`, stride 3, or 5 in a group that argues local lookups), absorb the factor
/// values, and settle each table's column claims (reduced for a shifted table). Per table, its
/// column claims' point and values.
#[allow(clippy::too_many_arguments)]
pub fn emit_argue_rest<
    B: KcBuild,
    T: Transcript<B>,
    I: TableIn<B::LitExt>,
    U: BusIn<B::LitExt> + Copy,
    P: ArgueProbe<B, U>,
>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    proof: &ArgueWires<'_, B::Ext>,
    tables: &[I],
    plan: &ArguePlan,
    pairs: &[TablePair<'_, B, U>],
    beta: B::Ext,
) -> Vec<ColumnClaims<B::Ext>> {
    b.enter("emit_argue_rest_xi");
    let n = tables.len();
    let local = plan.local;
    assert_eq!(plan.shifted.len(), n, "the plan is over these tables");
    assert_eq!(pairs.len(), n, "one pair set per table");
    assert!(
        pairs
            .iter()
            .all(|p| p.global.is_some() || p.local.is_some()),
        "every table argues in a class"
    );
    assert!(
        local || pairs.iter().all(|p| p.local.is_none()),
        "a local pair only in a group that argues local lookups"
    );
    assert_eq!(proof.factor_values.len(), n, "factor values per table");
    assert_eq!(proof.reduces.len(), n, "a reduction slot per table");

    // ── C: one front-loaded sumcheck ──
    let mut xi: Vec<B::Ext> = Vec::with_capacity(plan.num_vars);
    for _ in 0..plan.num_vars {
        b.enter("xi_draw");
        xi.push(t.sample_ext(b));
        b.leave("xi_draw");
    }
    for pair in pairs
        .iter()
        .filter_map(|p| p.global)
        .chain(pairs.iter().filter_map(|p| p.local))
    {
        b.enter("xi_pair_absorb");
        t.absorb_ext(b, pair.claim.1);
        t.absorb_ext(b, pair.claim.2);
        b.leave("xi_pair_absorb");
    }
    let lambda = t.sample_ext(b);
    assert_eq!(proof.constraint.len(), plan.num_vars, "n_max rounds");
    let r = emit_xi_rounds(b, t, proof.constraint, plan.degree);
    let lambda2 = b.emul(lambda, lambda);
    let lambda3 = b.emul(lambda2, lambda);
    // A table's share `λ^{st}`: stride 3 (`C, N, D`), or 5 in a group that argues local lookups.
    let (lambda4, stride) = if local {
        let lambda4 = b.emul(lambda3, lambda);
        let lambda5 = b.emul(lambda4, lambda);
        (Some(lambda4), lambda5)
    } else {
        (None, lambda3)
    };
    let weights = emit_challenge_powers(b, stride, n);
    let mut claimed: Option<B::Ext> = None;
    for (ti, pair) in pairs.iter().enumerate() {
        b.enter("xi_claim_table");
        let mut inner: Option<B::Ext> = None;
        for (first, pair) in [(1, pair.global), (3, pair.local)] {
            let Some(pair) = pair else { continue };
            let (lp, lq) = match first {
                1 => (lambda, lambda2),
                _ => (lambda3, lambda4.expect("a local pair in a local group")),
            };
            let with_p = match inner {
                None => b.emul(lp, pair.claim.1),
                Some(acc) => b.emul_add(lp, pair.claim.1, acc),
            };
            inner = Some(b.emul_add(lq, pair.claim.2, with_p));
        }
        let inner = inner.expect("every table argues in a class");
        claimed = Some(match claimed {
            None => inner,
            Some(acc) => b.emul_add(weights[ti], inner, acc),
        });
        b.leave("xi_claim_table");
    }
    let claimed = claimed.expect("a proof argues a table");
    let residual = emit_sumcheck_rounds(b, claimed, proof.constraint, &r);
    probe.rounds(b, plan.num_vars);

    // `Π_{j ≥ m} r_j` for each table's `m = n_T < n_max`, from the end.
    let lowest = tables.iter().map(|s| s.num_vars()).min().unwrap_or(0);
    let mut suffix: Vec<Option<B::Ext>> = vec![None; plan.num_vars + 1];
    for j in (lowest..plan.num_vars).rev() {
        b.enter("xi_suffix");
        suffix[j] = Some(match suffix[j + 1] {
            None => r[j],
            Some(rest) => b.emul(r[j], rest),
        });
        b.leave("xi_suffix");
    }
    let max_roots = tables.iter().map(|s| s.roots().len()).max().unwrap_or(0);
    let betas = emit_challenge_powers(b, beta, max_roots);
    let ctx = TermContext {
        r: &r,
        xi: &xi,
        betas: &betas,
        lambdas: [lambda, lambda2, lambda3],
        lambda4,
    };
    let mut rebuilt: Option<B::Ext> = None;
    for (ti, table) in tables.iter().enumerate() {
        b.enter("xi_rebuild");
        let num_vars = table.num_vars();
        let padding = match suffix[num_vars] {
            Some(padding) if num_vars < plan.num_vars => Some(padding),
            _ => None,
        };
        let term = emit_table_term(
            b,
            probe,
            ti,
            table,
            pairs[ti],
            &proof.factor_values[ti],
            &ctx,
            padding,
        );
        probe.term(b, ti);
        rebuilt = Some(match rebuilt {
            None => term,
            Some(acc) => b.emul_add(weights[ti], term, acc),
        });
        b.leave("xi_rebuild");
    }
    let rebuilt = rebuilt.expect("a proof argues a table");
    // The host's `BatchMismatch`.
    b.assert_eq_ext(rebuilt, residual);
    for values in proof.factor_values {
        for v in values {
            b.enter("xi_factor_absorb");
            t.absorb_ext(b, *v);
            b.leave("xi_factor_absorb");
        }
    }

    // ── Rd ──
    let mut out = Vec::with_capacity(n);
    for (ti, table) in tables.iter().enumerate() {
        b.enter("xi_rd_table");
        let num_vars = table.num_vars();
        let at = &r[..num_vars];
        let sources: Vec<Source> = table.kinds().flatten().collect();
        let factor_values = &proof.factor_values[ti];
        match (plan.shifted[ti], &proof.reduces[ti]) {
            (true, Some((sumcheck, column_values))) => {
                out.push(emit_claim_reduce(
                    b,
                    t,
                    sumcheck,
                    column_values,
                    &sources,
                    factor_values,
                    at,
                    table.num_columns(),
                ));
            }
            (false, None) => {
                let columns = emit_direct_columns(b, &sources, factor_values, table.num_columns());
                out.push((at.to_vec(), columns));
            }
            _ => panic!("table {ti}: a reduction is present exactly for a table with a shift"),
        }
        b.leave("xi_rd_table");
    }
    probe.reduced(b);
    b.leave("emit_argue_rest_xi");
    out
}

/// What a batched walk leaves, per table in order: its bus output, the point its columns are
/// claimed at and their count, and every column value (table order).
pub struct Walk<E> {
    pub outputs: Vec<(E, E)>,
    pub points: Vec<Vec<E>>,
    pub widths: Vec<usize>,
    pub values: Vec<E>,
}

/// A walk's ladders: their plan, each tree's bus output and each bin's step wires.
pub struct WalkLadders<'a, B: KcBuild> {
    pub plan: &'a LadderPlan<B::LitFelt>,
    pub bus_outputs: &'a [(B::Ext, B::Ext)],
    pub gkr: &'a [Vec<LadderStepWires<B>>],
}

/// A walk's argue: its plan, its wires, its tables, `β`, and each table's preprocessed leg.
pub struct WalkArgue<'a, B: KcBuild, I> {
    pub plan: &'a ArguePlan,
    pub proof: &'a ArgueWires<'a, B::Ext>,
    pub tables: &'a [I],
    pub beta: B::Ext,
    pub legs: &'a [Leg],
}

/// A block group's tables batched on one class: the ladders, the argue with each table's whole bus
/// as its global pair (`buses`, under `z` and `α^p`), then each table's preprocessed leg at its
/// column claims.
#[allow(clippy::too_many_arguments)]
pub fn emit_batched_walk<
    B: KcBuild,
    T: Transcript<B>,
    I: TableIn<B::LitExt>,
    U: BusIn<B::LitExt> + Copy,
    P: ArgueProbe<B, U>,
>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    ladders: &WalkLadders<'_, B>,
    buses: &[U],
    z: B::Ext,
    alpha_powers: &[B::Ext],
    argue: &WalkArgue<'_, B, I>,
) -> Walk<B::Ext> {
    b.enter("emit_batched_walk");
    let n = argue.tables.len();
    assert_eq!(argue.legs.len(), n, "one preprocessed leg per table");
    assert_eq!(buses.len(), n, "one bus per table");
    assert!(
        !argue.plan.local,
        "a one-class walk argues no local lookups"
    );
    b.enter("emit_batched_argue");
    let (claims, outputs) = emit_ladders(b, t, ladders.plan, ladders.bus_outputs, ladders.gkr);
    probe.gkr(b);
    let pairs: Vec<TablePair<'_, B, U>> = buses
        .iter()
        .zip(&claims)
        .map(|(bus, claim)| TablePair {
            global: Some(Pair {
                claim,
                bus: *bus,
                z,
                alpha_powers,
            }),
            local: None,
        })
        .collect();
    let tables = emit_argue_rest(
        b,
        t,
        probe,
        argue.proof,
        argue.tables,
        argue.plan,
        &pairs,
        argue.beta,
    );
    b.leave("emit_batched_argue");
    let mut walk = Walk {
        outputs: Vec::with_capacity(n),
        points: Vec::with_capacity(n),
        widths: Vec::with_capacity(n),
        values: Vec::new(),
    };
    for (ti, ((point, columns), output)) in tables.into_iter().zip(outputs).enumerate() {
        b.enter("emit_preprocessed_leg");
        emit_leg(b, &argue.legs[ti], &point, &columns);
        b.leave("emit_preprocessed_leg");
        walk.outputs.push(output);
        walk.widths.push(columns.len());
        walk.values.extend(columns.iter().copied());
        walk.points.push(point);
    }
    b.leave("emit_batched_walk");
    walk
}

/// A group's local class as its walk reads it: per table its local claim (`None` off the class)
/// and its local interactions, and the class's `(z, α^p)`.
pub struct WalkLocal<'a, B: KcBuild, U> {
    pub claims: &'a [Option<Claim<B::Ext>>],
    pub buses: &'a [Option<U>],
    pub z: B::Ext,
    pub alpha_powers: &'a [B::Ext],
}

/// A group's tables batched on two classes: the global ladders, the argue with each table's global
/// pair (`global[t]`: its tree's index among the ladders' claims and its global interactions,
/// under `z` and `α^p`) and its local pair from the group's own ladders, then each table's
/// preprocessed leg at its column claims.
#[allow(clippy::too_many_arguments)]
pub fn emit_batched_walk_classed<
    B: KcBuild,
    T: Transcript<B>,
    I: TableIn<B::LitExt>,
    U: BusIn<B::LitExt> + Copy,
    P: ArgueProbe<B, U>,
>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    ladders: &WalkLadders<'_, B>,
    global: &[Option<(usize, U)>],
    z: B::Ext,
    alpha_powers: &[B::Ext],
    local: &WalkLocal<'_, B, U>,
    argue: &WalkArgue<'_, B, I>,
) -> Walk<B::Ext> {
    b.enter("emit_batched_walk_classed");
    let n = argue.tables.len();
    assert_eq!(argue.legs.len(), n, "one preprocessed leg per table");
    assert_eq!(global.len(), n, "a global slot per table");
    assert_eq!(local.claims.len(), n, "a local claim slot per table");
    assert_eq!(local.buses.len(), n, "a local bus slot per table");
    assert!(argue.plan.local, "a classed walk argues local lookups");
    let (claims, outputs) = emit_ladders(b, t, ladders.plan, ladders.bus_outputs, ladders.gkr);
    let pairs: Vec<TablePair<'_, B, U>> = (0..n)
        .map(|ti| TablePair {
            global: global[ti].map(|(k, bus)| Pair {
                claim: &claims[k],
                bus,
                z,
                alpha_powers,
            }),
            local: local.claims[ti].as_ref().map(|claim| Pair {
                claim,
                bus: local.buses[ti].expect("a table with a local claim is a local member"),
                z: local.z,
                alpha_powers: local.alpha_powers,
            }),
        })
        .collect();
    let tables = emit_argue_rest(
        b,
        t,
        probe,
        argue.proof,
        argue.tables,
        argue.plan,
        &pairs,
        argue.beta,
    );
    let mut walk = Walk {
        outputs,
        points: Vec::with_capacity(n),
        widths: Vec::with_capacity(n),
        values: Vec::new(),
    };
    for (ti, (point, columns)) in tables.into_iter().enumerate() {
        emit_leg(b, &argue.legs[ti], &point, &columns);
        walk.widths.push(columns.len());
        walk.values.extend(columns.iter().copied());
        walk.points.push(point);
    }
    b.leave("emit_batched_walk_classed");
    walk
}

/// A walk segment's arena layout: the ladders' bus outputs (`trees` pairs) and each bin's steps,
/// then the argue's words after phase G. Every count is the plan's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentWords {
    pub trees: usize,
    pub bins: Vec<Vec<LadderWords>>,
    pub after_g: AfterGWords,
}

/// A walk segment's argue without its wires (the segment hints them): the ladders' and the
/// argue's plans, the tables, `β`, and each table's preprocessed leg.
pub struct SegmentArgue<'a, B: KcBuild, I> {
    pub ladders: &'a LadderPlan<B::LitFelt>,
    pub plan: &'a ArguePlan,
    pub tables: &'a [I],
    pub beta: B::Ext,
    pub legs: &'a [Leg],
}

/// A segment's local class: per table its local claim and local interactions, the class's `z`,
/// and `α` with how many of its powers the class's buses read.
pub struct SegmentLocal<'a, B: KcBuild, U> {
    pub claims: &'a [Option<Claim<B::Ext>>],
    pub buses: &'a [Option<U>],
    pub z: B::Ext,
    pub alpha: B::Ext,
    pub powers: usize,
}

/// The reductions as slices, one slot per table.
fn reduce_slices<E>(parts: &[Option<ReduceParts<E>>]) -> Vec<Option<Reduce<'_, E>>> {
    parts
        .iter()
        .map(|r| {
            r.as_ref()
                .map(|(rounds, columns)| (rounds.as_slice(), columns.as_slice()))
        })
        .collect()
}

/// A one-class group's walk segment: its argue's wires hinted at `at` (the ladders, then the words
/// after phase G), then [`emit_batched_walk`] over them.
#[allow(clippy::too_many_arguments)]
pub fn emit_walk_segment<
    B: KcBuild,
    T: Transcript<B>,
    I: TableIn<B::LitExt>,
    U: BusIn<B::LitExt> + Copy,
    P: ArgueProbe<B, U>,
>(
    b: &mut B,
    at: &mut B::Cursor,
    t: &mut T,
    probe: &mut P,
    words: &SegmentWords,
    argue: &SegmentArgue<'_, B, I>,
    buses: &[U],
    z: B::Ext,
    alpha_powers: &[B::Ext],
) -> Walk<B::Ext> {
    let (bus_outputs, gkr) = hint_ladders(b, at, words.trees, &words.bins);
    let w = hint_after_g(b, at, &words.after_g);
    let reduces = reduce_slices(&w.reduce_parts);
    emit_batched_walk(
        b,
        t,
        probe,
        &WalkLadders {
            plan: argue.ladders,
            bus_outputs: &bus_outputs,
            gkr: &gkr,
        },
        buses,
        z,
        alpha_powers,
        &WalkArgue {
            plan: argue.plan,
            proof: &ArgueWires {
                constraint: &w.constraint,
                factor_values: &w.factor_values,
                reduces: &reduces,
            },
            tables: argue.tables,
            beta: argue.beta,
            legs: argue.legs,
        },
    )
}

/// A two-class group's walk segment: its argue's wires hinted at `at`, the local class's `α`
/// powers, then [`emit_batched_walk_classed`] over them.
#[allow(clippy::too_many_arguments)]
pub fn emit_walk_segment_classed<
    B: KcBuild,
    T: Transcript<B>,
    I: TableIn<B::LitExt>,
    U: BusIn<B::LitExt> + Copy,
    P: ArgueProbe<B, U>,
>(
    b: &mut B,
    at: &mut B::Cursor,
    t: &mut T,
    probe: &mut P,
    words: &SegmentWords,
    argue: &SegmentArgue<'_, B, I>,
    global: &[Option<(usize, U)>],
    z: B::Ext,
    alpha_powers: &[B::Ext],
    local: &SegmentLocal<'_, B, U>,
) -> Walk<B::Ext> {
    let (bus_outputs, gkr) = hint_ladders(b, at, words.trees, &words.bins);
    let w = hint_after_g(b, at, &words.after_g);
    let reduces = reduce_slices(&w.reduce_parts);
    let local_powers = emit_challenge_powers(b, local.alpha, local.powers);
    emit_batched_walk_classed(
        b,
        t,
        probe,
        &WalkLadders {
            plan: argue.ladders,
            bus_outputs: &bus_outputs,
            gkr: &gkr,
        },
        global,
        z,
        alpha_powers,
        &WalkLocal {
            claims: local.claims,
            buses: local.buses,
            z: local.z,
            alpha_powers: &local_powers,
        },
        &WalkArgue {
            plan: argue.plan,
            proof: &ArgueWires {
                constraint: &w.constraint,
                factor_values: &w.factor_values,
                reduces: &reduces,
            },
            tables: argue.tables,
            beta: argue.beta,
            legs: argue.legs,
        },
    )
}
