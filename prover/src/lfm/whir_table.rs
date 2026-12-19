//! A table's pieces of the batched argue (`whir_batch.rs`): its row selector, its emit-time
//! shape, the factor weave, its cost record and the constants its sumcheck rounds intern.

use multilinear::claim_reduce::FactorSource;
use multilinear::constraint_argument::FactorKind;
use multilinear::logup::input_layer_vars;
use multilinear::selector::Selector;
use stark::multilinear_air::IrShape;
use stark::multilinear_logup::InteractionShape;

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::builder::{Ext, LfmBuilder};
use super::whir_bus::Cost;
use super::whir_transcript::{SpongeEntry, SpongeSchedule};

/// Evaluate the multilinear row selector so constraints with next-row reads skip their exempt tail:
///
/// ```text
///     s(x) = 1 − geq(x, cutoff),      cutoff = 2^n − end_exemptions
/// ```
///
/// Read the most significant variable first. Track whether the prefix matches the cutoff and add
/// the branch where the index first exceeds it. Keep the initial zero and one implicit to avoid
/// identity operations.
///
/// # Panics
///
/// If exemptions exceed the number of rows, matching the host's shape refusal.
pub fn emit_selector(b: &mut LfmBuilder, selector: Selector, point: &[Ext]) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_selector");
    let num_vars = point.len();
    let size = 1usize << num_vars;
    assert!(
        selector.end_exemptions <= size,
        "a selector cannot exempt more rows than the table has: {} of {size}",
        selector.end_exemptions
    );

    let one = b.ext_const(&FEE::one());
    if selector.is_trivial() {
        return one;
    }
    let cutoff = size - selector.end_exemptions;
    if cutoff == 0 {
        // Every row is exempt: the constraint applies nowhere.
        return b.ext_const(&FEE::zero());
    }

    // `None` is the literal the host starts from: `prefix = 1`, `geq = 0`.
    let mut prefix: Option<Ext> = None;
    let mut geq: Option<Ext> = None;
    for (i, x) in point.iter().enumerate() {
        let bit = (cutoff >> (num_vars - 1 - i)) & 1;
        if bit == 0 {
            // `x` exceeds `cutoff` here when everything above matched and
            // `x_i = 1`.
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

    // Both branches write `prefix`, and a selector that is neither trivial nor
    // all-exempt has at least one variable — `num_vars = 0` leaves `cutoff = 0`
    // for every non-trivial exemption count, which returned above.
    let prefix = prefix.expect("a live selector reads at least one variable");
    // The remaining prefix is the `x == cutoff` case.
    let total = match geq {
        None => prefix,
        Some(running) => b.eadd(running, prefix),
    };
    b.esub(one, total)
}

/// INSTRUCTIONS [`emit_selector`] emits over `num_vars` variables, added to
/// `cost`.
///
/// The same case analysis, counted rather than emitted:
///
/// - a trivial selector is the interned `1` and nothing else;
/// - an all-exempt one is the interned `0` and nothing else;
/// - otherwise, per variable, a `1 − x_i` subtract at every zero bit of the
///   cutoff, plus one row for each of `geq` and `prefix` once that value has
///   stopped being a literal;
/// - then the `geq + prefix` add, which the all-ones cutoff does not need, and
///   the final subtract from one.
pub fn selector_cost(selector: Selector, num_vars: usize, cost: &mut Cost) {
    let size = 1usize << num_vars;
    assert!(selector.end_exemptions <= size, "more exemptions than rows");

    cost.constant(FEE::one());
    if selector.is_trivial() {
        return;
    }
    let cutoff = size - selector.end_exemptions;
    if cutoff == 0 {
        cost.constant(FEE::zero());
        return;
    }

    let mut prefix_live = false;
    let mut geq_live = false;
    for i in 0..num_vars {
        let bit = (cutoff >> (num_vars - 1 - i)) & 1;
        if bit == 0 {
            if prefix_live || geq_live {
                cost.op();
            }
            geq_live = true;
            // `1 − x_i` is a row whatever the running product holds.
            cost.op();
            if prefix_live {
                cost.op();
            }
            prefix_live = true;
        } else {
            if prefix_live {
                cost.op();
            }
            prefix_live = true;
        }
    }

    if geq_live {
        cost.op();
    }
    cost.op();
}

// ---------------------------------------------------------------------------
// A table's shape and what its argue leaves.
// ---------------------------------------------------------------------------

/// The table's emit-time structure: what `TableStatement` carries that is not
/// proof data.
pub struct TableShape<'a> {
    /// The constraint DAG, its roots and their selectors.
    pub ir: &'a IrShape<GoldilocksField, GoldilocksExtension>,
    /// The bus, with the challenges factored out (`interaction_shapes`).
    pub bus: &'a [InteractionShape<GoldilocksExtension>],
    /// The factor list, committed and public interleaved as the rules index it.
    pub kinds: &'a [FactorKind],
    /// The table's committed columns.
    pub num_columns: usize,
    pub num_vars: usize,
}

impl TableShape<'_> {
    /// The GKR ladder's length — `logup::input_layer_vars`, the host's own.
    pub fn gkr_layers(&self) -> usize {
        input_layer_vars(self.bus.len(), self.num_vars)
    }

    /// The main batched sumcheck's degree: `degree_of([zerocheck, numerator,
    /// denominator])` (`batch.rs:264`), where the zerocheck rule is compiled at
    /// `shape.degree() + 1` and both bus rules at 2.
    pub fn sumcheck_degree(&self) -> usize {
        (self.ir.degree() + 1).max(2)
    }

    /// The committed factors' sources — `constraint_argument::sources_of`.
    pub fn sources(&self) -> Vec<FactorSource> {
        self.kinds.iter().filter_map(FactorKind::source).collect()
    }
}

/// The table as the value-blind argue reads it ([`kc_body::argue::TableIn`]): its DAG mapped as it
/// is read (the pool resolves its constants), its roots, its public selectors' exempt tails and its
/// factor list.
impl kc_body::argue::TableIn<FEE> for TableShape<'_> {
    fn num_vars(&self) -> usize {
        self.num_vars
    }
    fn num_columns(&self) -> usize {
        self.num_columns
    }
    fn steps(&self) -> impl ExactSizeIterator<Item = kc_body::air::Step<FEE>> {
        self.ir
            .steps_as_ops()
            .into_iter()
            .map(|op| super::whir_program::step_in(&op))
    }
    fn roots(&self) -> impl ExactSizeIterator<Item = (u32, Option<usize>)> {
        self.ir
            .root_steps()
            .iter()
            .copied()
            .zip(self.ir.selector_of_root().iter().copied())
            .take(self.ir.num_roots())
    }
    fn selectors(&self) -> impl ExactSizeIterator<Item = usize> {
        self.ir
            .public_selectors()
            .iter()
            .map(|selector| selector.end_exemptions)
    }
    fn kinds(&self) -> impl ExactSizeIterator<Item = Option<kc_body::argue::Source>> + Clone {
        self.kinds.iter().map(|kind| {
            kind.source().map(|s| kc_body::argue::Source {
                column: s.column,
                offset: s.offset,
            })
        })
    }
}

/// A K / C group's table as its body reads it: the table's [`kc_body::argue::TableIn`] with each
/// DAG constant as its row says (`rows`, one per constant in step order, decided before the body
/// over a closed pool: [`super::whir_block::KcRows`]); with no rows, as the table reads (the pool
/// resolves each constant).
pub(crate) struct KcTable<'s, 'a> {
    pub(crate) shape: &'s TableShape<'a>,
    pub(crate) rows: Option<&'s [Option<u64>]>,
}

impl kc_body::argue::TableIn<FEE> for KcTable<'_, '_> {
    fn num_vars(&self) -> usize {
        self.shape.num_vars
    }
    fn num_columns(&self) -> usize {
        self.shape.num_columns
    }
    fn steps(&self) -> impl ExactSizeIterator<Item = kc_body::air::Step<FEE>> {
        let rows = self.rows;
        let mut at = 0usize;
        self.shape
            .ir
            .steps_as_ops()
            .into_iter()
            .map(move |op| match (&op, rows) {
                (multilinear::program::Op::Fixed(value), Some(rows)) => {
                    let row = rows[at];
                    at += 1;
                    kc_body::air::Step::Fixed(super::whir_block::decided(row, *value))
                }
                _ => super::whir_program::step_in(&op),
            })
    }
    fn roots(&self) -> impl ExactSizeIterator<Item = (u32, Option<usize>)> {
        kc_body::argue::TableIn::<FEE>::roots(self.shape)
    }
    fn selectors(&self) -> impl ExactSizeIterator<Item = usize> {
        kc_body::argue::TableIn::<FEE>::selectors(self.shape)
    }
    fn kinds(&self) -> impl ExactSizeIterator<Item = Option<kc_body::argue::Source>> + Clone {
        kc_body::argue::TableIn::<FEE>::kinds(self.shape)
    }
}

/// What a table's verify leaves for the caller.
pub struct TableVerdictWires {
    /// The table's share of the bus, for the caller to sum.
    pub bus_output: (Ext, Ext),
    /// The point every COLUMN is now claimed at.
    pub point: Vec<Ext>,
    pub column_values: Vec<Ext>,
}

/// Weave proof-supplied committed factors and computed public factors in rule order. Append any
/// weight tables at the end, as on the host.
pub(crate) fn weave(kinds: &[FactorKind], committed: &[Ext], public: &[Ext]) -> Vec<Ext> {
    let want_committed = kinds.iter().filter(|k| k.source().is_some()).count();
    assert_eq!(
        committed.len(),
        want_committed,
        "one proof value per committed factor"
    );
    let want_public = kinds.len() - want_committed;
    assert!(
        public.len() >= want_public,
        "one computed value per public factor, plus the weight tables"
    );

    let (public, weights) = public.split_at(want_public);
    let mut committed = committed.iter();
    let mut public = public.iter();
    let mut values: Vec<Ext> = kinds
        .iter()
        .map(|kind| match kind {
            FactorKind::Committed(_) => committed.next(),
            FactorKind::Public => public.next(),
        })
        .map(|v| *v.expect("the counts were checked"))
        .collect();
    values.extend(weights);
    values
}

/// Count operation rows from table shape and sponge work from the incoming transcript state.
pub struct TableCost {
    pub leg: Cost,
    pub schedule: SpongeSchedule,
}

impl TableCost {
    pub fn rows(&self) -> usize {
        self.leg.rows() + self.schedule.rows()
    }

    pub fn perms(&self) -> usize {
        self.schedule.perms()
    }

    /// Where the sponge is left, so the next table in the same program
    /// continues from it.
    pub fn entry(&self) -> SpongeEntry {
        self.schedule.entry()
    }
}

/// Collect the Newton pairs by value so rounds of different degrees share their common prefix
/// constants.
pub(crate) fn newton_constants(degree: usize) -> Vec<FEE> {
    let d = degree.max(1);
    let mut values = Vec::with_capacity(2 * d.saturating_sub(1));
    for j in 1..d {
        let inv = FE::from((j + 1) as u64)
            .inv()
            .expect("j + 1 is a small nonzero Goldilocks element");
        values.push(inv.to_extension());
        values.push((FE::zero() - FE::from(j as u64) * inv).to_extension());
    }
    values
}

/// Every constant a table's verify interns, by value.
///
/// The `1` that seeds every `eq` and every challenge ladder; the `0` the
/// refusals divide by and the zerocheck's claim is; the Newton pairs of the
/// three sumcheck degrees a table runs — the ladder's 3, the batch's, and
/// `claim_reduce`'s 2 — which overlap; and the constraint DAG's own `Fixed`
/// values, which the AIR chose.
/// The rows `whir_program::steps_rows` charges for the DAG's CONSTANTS: one per
/// distinct `Fixed` value, and the zero a `Neg` subtracts from.
///
/// Counted the same way it counts them, so that subtracting it from
/// `combine_rows` leaves exactly the operations.
///
/// ⚠ AND THE EMPTY DAG'S ZERO, which is the one case where `combine_rows`'
/// single row is not an operation at all. A shape with NO ROOTS takes
/// `combine_rows`' early return of 1 (`whir_air.rs:74`), and what
/// `emit_combine` emits for it is `b.ext_const(&FEE::zero())`
/// (`whir_air.rs:125`) — an `LFM_CONST`, not an `LFM_XALU`. `combine_rows` is
/// in a rows-INCLUSIVE convention and is right; this function is the conversion
/// to the const-free one, so the zero has to be named HERE or the conversion
/// charges an operation nobody emits.
///
/// Found by the assembled walk's F1 over three tables whose AIRs carry
/// `EmptyConstraints`: it read exactly three rows under its prediction, one per
/// table. No fixture with an empty DAG existed before it.
pub(crate) fn dag_constant_rows(ir: &IrShape<GoldilocksField, GoldilocksExtension>) -> usize {
    if ir.root_steps().is_empty() {
        return 1;
    }
    let mut values: Vec<FEE> = Vec::new();
    let mut negates = false;
    for step in ir.steps_as_ops() {
        match step {
            multilinear::program::Op::Fixed(value) => {
                if !values.contains(&value) {
                    values.push(value);
                }
            }
            multilinear::program::Op::Neg(_) => negates = true,
            _ => {}
        }
    }
    values.len() + usize::from(negates && !values.contains(&FEE::zero()))
}
