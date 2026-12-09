//! PoC ONLY (branch `zf/poc-closedr-sound`, never merged): closed ranges at
//! the protocol level, on the per-table argue (D-NEWSTRUCT-fable §2.2, the
//! rules of reviews/R-CLOSEDRANGES-ADV-fable.md).
//!
//! A block is cut into ranges. Each range commits two things:
//! - its INNER tables: every interaction is on the RANGE bus (lookups, the
//!   memory tokens between two accesses inside the range);
//! - its EDGE tables: one row a page it holds, `(address, initial word, final
//!   word)` in its main trace. A row produces the page's initial token and
//!   consumes its final one on the range bus, and on the BLOCK bus receives
//!   `(address, previous holder, initial word)` and sends `(address, this
//!   holder, final word)`. The holder tags are constants of the edge AIR, so
//!   the verifier's own, never the proof's.
//!
//! Transcripts:
//! - range `r` (R1): `RANGE_LABEL ‖ r ‖ header_r ‖ #edge roots ‖ edge roots ‖
//!   #inner roots ‖ inner roots` → `c_r = (z_r, α_r, β_r)`. Nothing of another
//!   range enters it, so range r argues and opens its inner tables at its own
//!   commit end;
//! - block (R2): `BLOCK_LABEL ‖ statement ‖ #ranges ‖ (r ‖ header_r ‖ roots_r)_r`
//!   → `c = (z, α, β)`, drawn after every range's commitments;
//! - late fork of range r (R6): the block transcript after `c`, then `r` and
//!   range r's transcript's FINAL state (after its inner argue and openings),
//!   then range r's edge tables are argued and opened on it.
//!
//! An edge table is argued on TWO bus pairs (two fraction trees, two GKRs):
//! the block bus under `(z, α)` and the range bus under `(z_r, α_r)`. Both
//! input-layer claims enter the ONE constraint sumcheck (five rules over three
//! weights: the zerocheck's `eq(r)`, each bus's `eq(row point)`), whose point
//! is where every committed column is then opened (R6).
//!
//! The verifier checks two kinds of balance, each by itself:
//! - each range: its inner tables' sum plus its edge tables' range-pair sum is
//!   zero under `c_r` (L3: a leaf can close its range alone);
//! - the block: every edge table's block-pair sum plus the statement residue
//!   (it sends `(a, GENESIS, w)` for the initial image and receives
//!   `(a, last holder, w)` for the claimed final image) is zero under `c`.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::{
    Error as MlError,
    batch::{Rule, Weight},
    constraint_argument,
    eq::{eq_eval, eq_mle},
    gkr::{self, FractionTree, GkrProof},
    logup,
    stacked_eval::StackedProof,
    stacking::StackedLayout,
    whir::Domain,
    whir_chain::ChainConfig,
    whir_commit::Commitment,
    whir_hash::WhirSponge,
};

use crate::lookup::BusInteraction;
use crate::multilinear_air;
use crate::multilinear_logup;
use crate::multilinear_table::{
    self as mt, CommittedTable, CommittedTables, TableProof, TableStatement, absorb_roots,
    contribution, weight_slots,
};

type EE = FieldElement<Ext>;

/// `(z, α, β)`.
pub type Challenges = (EE, EE, EE);

pub const RANGE_LABEL: &[u8] = b"closedr-range";
pub const BLOCK_LABEL: &[u8] = b"closedr-block";

/// A range's two commitments.
pub struct RangeCommitted<'a> {
    pub header: Vec<u8>,
    pub inner: CommittedTables<'a, Fp, Ext>,
    pub edge: CommittedTables<'a, Fp, Ext>,
}

/// One commitment's argue and openings.
#[derive(Clone, Debug)]
pub struct Part {
    pub roots: Vec<Commitment>,
    pub tables: Vec<TableProof<Ext>>,
    /// Each edge table's range pair (empty for an inner part).
    pub seconds: Vec<SecondPair>,
    pub columns: Vec<StackedProof<Fp, Ext>>,
}

/// An edge table's second bus pair: the range bus's output and its GKR. The
/// first pair (the block bus) is the table's [`TableProof`].
#[derive(Clone, Debug)]
pub struct SecondPair {
    pub gkr: GkrProof<Ext>,
    pub bus_output: (EE, EE),
}

#[derive(Clone, Debug)]
pub struct RangeProof {
    pub inner: Part,
    pub edge: Part,
}

#[derive(Clone, Debug)]
pub struct ClosedProof {
    pub ranges: Vec<RangeProof>,
}

/// What the verifier derives itself for one commitment: the statements (from
/// its own AIRs), the group layouts, domains and sizes (from the shapes).
pub struct PartShape<'s> {
    pub statements: Vec<TableStatement<'s, Fp, Ext>>,
    pub layouts: Vec<StackedLayout>,
    pub domains: Vec<Domain<Fp>>,
    pub sizes: Vec<usize>,
}

pub struct RangeShape<'s> {
    pub header: Vec<u8>,
    pub inner: PartShape<'s>,
    pub edge: PartShape<'s>,
}

/// The block bus's statement side.
pub struct BlockStatement {
    pub block_bus: u64,
    pub genesis_tag: u64,
    pub last_tag: u64,
    /// `(address, word)` of the block's initial image.
    pub genesis: Vec<(u64, u64)>,
    /// `(address, word)` of the claimed final image.
    pub final_image: Vec<(u64, u64)>,
    /// MUTANT (both sides): the statement is not absorbed into the block
    /// transcript. Always false outside the mutant test.
    pub unbound: bool,
}

/// Prover faults for the soundness probes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Faults {
    /// `(r, s)`: range r's inner tables argued under range s's challenge.
    pub inner_under: Option<(usize, usize)>,
    /// The late forks skip range r's final state (R6 binding).
    pub late_fork_unbound: bool,
}

/// Verifier mutants for the load-bearing tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mutants {
    /// Skip every range's own balance.
    pub skip_range_balance: bool,
    /// Skip the block bus's balance.
    pub skip_block_balance: bool,
}

/// What a verified proof publishes: each range's range-bus sum (zero, each
/// checked by itself) and the block bus's sum with the residue (zero).
#[derive(Clone, Debug)]
pub struct Verdict {
    pub range_sums: Vec<EE>,
    pub block_sum: EE,
}

/// Every list preceded by its count (R1): the byte transcript concatenates
/// with no lengths.
fn absorb_counted(t: &mut WhirSponge, edge: &[Commitment], inner: &[Commitment]) {
    t.append_bytes(&(edge.len() as u64).to_le_bytes());
    absorb_roots::<Ext, _>(t, edge, &[]);
    t.append_bytes(&(inner.len() as u64).to_le_bytes());
    absorb_roots::<Ext, _>(t, inner, &[]);
}

fn range_transcript(
    index: usize,
    header: &[u8],
    edge: &[Commitment],
    inner: &[Commitment],
) -> WhirSponge {
    let mut t = WhirSponge::new(RANGE_LABEL);
    t.append_bytes(&(index as u64).to_le_bytes());
    t.append_bytes(&(header.len() as u64).to_le_bytes());
    t.append_bytes(header);
    absorb_counted(&mut t, edge, inner);
    t
}

fn draw(t: &mut WhirSponge) -> Challenges {
    (
        t.sample_field_element(),
        t.sample_field_element(),
        t.sample_field_element(),
    )
}

/// The block transcript (R2): the block statement (both images, the tags)
/// BEFORE every range's commitments and before `(z, α)`, so no statement word
/// can be chosen after the block challenge.
fn block_transcript<'h>(
    statement: &BlockStatement,
    ranges: impl ExactSizeIterator<Item = (&'h [u8], &'h [Commitment], &'h [Commitment])>,
) -> WhirSponge {
    let mut t = WhirSponge::new(BLOCK_LABEL);
    if !statement.unbound {
        for word in [
            statement.block_bus,
            statement.genesis_tag,
            statement.last_tag,
        ] {
            t.append_bytes(&word.to_le_bytes());
        }
        for image in [&statement.genesis, &statement.final_image] {
            t.append_bytes(&(image.len() as u64).to_le_bytes());
            for &(a, w) in image.iter() {
                t.append_bytes(&a.to_le_bytes());
                t.append_bytes(&w.to_le_bytes());
            }
        }
    }
    t.append_bytes(&(ranges.len() as u64).to_le_bytes());
    for (index, (header, edge, inner)) in ranges.enumerate() {
        t.append_bytes(&(index as u64).to_le_bytes());
        t.append_bytes(&(header.len() as u64).to_le_bytes());
        t.append_bytes(header);
        absorb_counted(&mut t, edge, inner);
    }
    t
}

/// Range r's late fork (R6): the block transcript after `c`, then `r` and
/// range r's final transcript state.
fn late_fork(block: &WhirSponge, index: usize, range_final: Option<[u8; 32]>) -> WhirSponge {
    let mut t = block.clone();
    t.append_bytes(&(index as u64).to_le_bytes());
    if let Some(state) = range_final {
        t.append_bytes(&state);
    }
    t
}

fn slot(slots: &[usize], column: usize) -> Result<usize, MlError> {
    slots
        .get(column)
        .copied()
        .ok_or(MlError::QueryCountMismatch {
            expected: column + 1,
            got: slots.len(),
        })
}

/// The table's interactions split by bus: `(first, second)`.
fn split_pairs(
    buses: &[BusInteraction],
    block_bus: u64,
) -> (Vec<BusInteraction>, Vec<BusInteraction>) {
    buses.iter().cloned().partition(|b| b.bus_id == block_bus)
}

/// An edge table argued on two bus pairs: the block bus (`first`, under
/// `(z, α)`) and the range bus (`second`, under `(z_r, α_r)`), both claims in
/// one constraint sumcheck. Host path only (PoC).
fn prove_two_pairs(
    table: &CommittedTable<'_, Fp, Ext>,
    block_bus: u64,
    first: &Challenges,
    second: &Challenges,
    t: &mut WhirSponge,
) -> Result<(TableProof<Ext>, SecondPair, Vec<EE>), MlError> {
    let (b1, b2) = split_pairs(table.layout().interactions(), block_bus);
    if b1.is_empty() || b2.is_empty() {
        return Err(MlError::QueryCountMismatch {
            expected: 2,
            got: usize::from(!b1.is_empty()) + usize::from(!b2.is_empty()),
        });
    }
    let n = table.slot_of().len();
    let i1 =
        multilinear_logup::interactions(&b1, n, &first.0, &first.1, |c| slot(table.slot_of(), c))?;
    let i2 = multilinear_logup::interactions(&b2, n, &second.0, &second.1, |c| {
        slot(table.slot_of(), c)
    })?;
    let factors = table.trace().factors()?;
    let tree1 = FractionTree::build(logup::input_layer(&i1, &factors)?)?;
    let tree2 = FractionTree::build(logup::input_layer(&i2, &factors)?)?;
    drop(factors);
    let o1 = tree1.output();
    let o2 = tree2.output();
    for v in [&o1.0, &o1.1, &o2.0, &o2.1] {
        t.append_field_element(v);
    }
    let g1 = gkr::prove(&tree1, t)?;
    let g2 = gkr::prove(&tree2, t)?;

    let num_vars = table.num_vars();
    let r: Vec<EE> = (0..num_vars).map(|_| t.sample_field_element()).collect();
    let (weight_r, weight_z) = weight_slots(table.kinds().len());
    let bus1 = logup::claim_statements(&i1, &g1.claim.point, num_vars, weight_z)?;
    let bus2 = logup::claim_statements(&i2, &g2.claim.point, num_vars, weight_z + 1)?;
    let shape = table.shape();
    let betas = multilinear_air::beta_powers(&first.2, shape.num_roots());
    let zerocheck = Rule::compiled(shape.degree() + 1, shape.program(&betas, weight_r)?);
    let weights = vec![
        Weight::Table(eq_mle(&r)?),
        Weight::Table(eq_mle(&bus1.row_point)?),
        Weight::Table(eq_mle(&bus2.row_point)?),
    ];
    let (constraint, point) = constraint_argument::prove_core_with::<Fp, Ext, _>(
        table.trace(),
        weights,
        vec![
            zerocheck,
            bus1.numerator,
            bus1.denominator,
            bus2.numerator,
            bus2.denominator,
        ],
        &[
            EE::zero(),
            g1.claim.p.clone(),
            g1.claim.q.clone(),
            g2.claim.p.clone(),
            g2.claim.q.clone(),
        ],
        None,
        t,
    )?;
    table.trace().release_device();
    Ok((
        TableProof {
            gkr: g1.proof,
            bus_output: o1,
            constraint,
        },
        SecondPair {
            gkr: g2.proof,
            bus_output: o2,
        },
        point,
    ))
}

/// [`prove_two_pairs`]'s verifier: both outputs and the column claims.
#[allow(clippy::type_complexity)]
fn verify_two_pairs(
    proof: &TableProof<Ext>,
    second_pair: &SecondPair,
    statement: TableStatement<'_, Fp, Ext>,
    block_bus: u64,
    first: &Challenges,
    second: &Challenges,
    t: &mut WhirSponge,
) -> Result<
    (
        (EE, EE),
        (EE, EE),
        multilinear::claim_reduce::ReducedClaim<Ext>,
    ),
    MlError,
> {
    let (b1, b2) = split_pairs(statement.interactions, block_bus);
    if b1.is_empty() || b2.is_empty() {
        return Err(MlError::QueryCountMismatch {
            expected: 2,
            got: usize::from(!b1.is_empty()) + usize::from(!b2.is_empty()),
        });
    }
    let n = statement.slot_of.len();
    let i1 = multilinear_logup::interactions(&b1, n, &first.0, &first.1, |c| {
        slot(statement.slot_of, c)
    })?;
    let i2 = multilinear_logup::interactions(&b2, n, &second.0, &second.1, |c| {
        slot(statement.slot_of, c)
    })?;
    let (o1, o2) = (&proof.bus_output, &second_pair.bus_output);
    for v in [&o1.0, &o1.1, &o2.0, &o2.1] {
        t.append_field_element(v);
    }
    let num_vars = statement.num_vars;
    let c1 = gkr::verify(
        &proof.gkr,
        o1.clone(),
        logup::input_layer_vars(i1.len(), num_vars),
        t,
    )?;
    let c2 = gkr::verify(
        &second_pair.gkr,
        o2.clone(),
        logup::input_layer_vars(i2.len(), num_vars),
        t,
    )?;
    let r: Vec<EE> = (0..num_vars).map(|_| t.sample_field_element()).collect();
    let (weight_r, weight_z) = weight_slots(statement.kinds.len());
    let bus1 = logup::claim_statements(&i1, &c1.point, num_vars, weight_z)?;
    let bus2 = logup::claim_statements(&i2, &c2.point, num_vars, weight_z + 1)?;
    let (p1, p2) = (bus1.row_point.clone(), bus2.row_point.clone());
    let shape = statement.shape;
    let betas = multilinear_air::beta_powers(&first.2, shape.num_roots());
    let zerocheck = Rule::compiled(shape.degree() + 1, shape.program(&betas, weight_r)?);
    let reduced = constraint_argument::verify_core(
        &proof.constraint,
        statement.kinds,
        statement.slot_of.len(),
        num_vars,
        &[
            zerocheck,
            bus1.numerator,
            bus1.denominator,
            bus2.numerator,
            bus2.denominator,
        ],
        &[
            EE::zero(),
            c1.p.clone(),
            c1.q.clone(),
            c2.p.clone(),
            c2.q.clone(),
        ],
        |at: &[EE]| {
            let mut values = shape.public_values(at)?;
            values.push(eq_eval(&r, at)?);
            values.push(eq_eval(&p1, at)?);
            values.push(eq_eval(&p2, at)?);
            Ok(values)
        },
        t,
    )?;
    Ok((o1.clone(), o2.clone(), reduced))
}

/// Argues every table of `committed` on `t` and opens the commitment. With
/// `edge = Some((block_bus, c_r))`, each table is argued on two pairs: the
/// block bus under `chal`, the range bus under `c_r`.
fn argue_and_open(
    committed: &CommittedTables<'_, Fp, Ext>,
    config: &ChainConfig,
    t: &mut WhirSponge,
    chal: &Challenges,
    edge: Option<(u64, &Challenges)>,
) -> Result<Part, MlError> {
    let mut tables = Vec::new();
    let mut seconds = Vec::new();
    let mut points = Vec::new();
    let mut values = Vec::new();
    let mut starts = Vec::new();
    for table in committed.tables() {
        starts.push(points.len());
        let (proof, point) = match edge {
            None => mt::prove_under(table, &chal.0, &chal.1, None, &chal.2, t, None)?,
            Some((block_bus, range)) => {
                let (proof, second, point) = prove_two_pairs(table, block_bus, chal, range, t)?;
                seconds.push(second);
                (proof, point)
            }
        };
        for _ in 0..table.num_committed_columns() {
            points.push(point.clone());
        }
        values.extend(proof.constraint.reduce.column_values.iter().cloned());
        tables.push(proof);
    }
    let (columns, _) = mt::prove_openings(committed, config, t, None, &points, &values, &starts)?;
    Ok(Part {
        roots: committed.roots().to_vec(),
        tables,
        seconds,
        columns,
    })
}

pub fn prove(
    ranges: &[RangeCommitted<'_>],
    config: &ChainConfig,
    statement: &BlockStatement,
    faults: Faults,
) -> Result<ClosedProof, MlError> {
    let block_bus = statement.block_bus;
    let mut range_chals = Vec::with_capacity(ranges.len());
    for (r, range) in ranges.iter().enumerate() {
        let mut t = range_transcript(r, &range.header, range.edge.roots(), range.inner.roots());
        range_chals.push(draw(&mut t));
    }
    // Each range: its own challenge, its inner argue and openings at its own
    // commit end, and its final transcript state for the late fork.
    let mut parts = Vec::with_capacity(ranges.len());
    let mut finals = Vec::with_capacity(ranges.len());
    for (r, range) in ranges.iter().enumerate() {
        let mut t = range_transcript(r, &range.header, range.edge.roots(), range.inner.roots());
        let own = draw(&mut t);
        let chal = match faults.inner_under {
            Some((rr, s)) if rr == r => range_chals[s].clone(),
            _ => own,
        };
        parts.push(argue_and_open(&range.inner, config, &mut t, &chal, None)?);
        finals.push(t.state());
    }

    let mut tb = block_transcript(
        statement,
        ranges
            .iter()
            .map(|r| (r.header.as_slice(), r.edge.roots(), r.inner.roots())),
    );
    let block = draw(&mut tb);
    let mut out = Vec::with_capacity(ranges.len());
    for ((r, range), inner) in ranges.iter().enumerate().zip(parts) {
        let bound = (!faults.late_fork_unbound).then_some(finals[r]);
        let mut fork = late_fork(&tb, r, bound);
        let edge = argue_and_open(
            &range.edge,
            config,
            &mut fork,
            &block,
            Some((block_bus, &range_chals[r])),
        )?;
        out.push(RangeProof { inner, edge });
    }
    Ok(ClosedProof { ranges: out })
}

/// Verifies one commitment's argue and openings; returns its range-bus sum
/// and (edge only) its block-bus sum.
fn verify_part(
    part: &Part,
    shape: &PartShape<'_>,
    config: &ChainConfig,
    t: &mut WhirSponge,
    chal: &Challenges,
    edge: Option<(u64, &Challenges)>,
) -> Result<(EE, EE), MlError> {
    let want_seconds = if edge.is_some() {
        shape.statements.len()
    } else {
        0
    };
    if part.tables.len() != shape.statements.len() || part.seconds.len() != want_seconds {
        return Err(MlError::QueryCountMismatch {
            expected: shape.statements.len(),
            got: part.tables.len(),
        });
    }
    let mut range_sum = EE::zero();
    let mut block_sum = EE::zero();
    let mut points = Vec::new();
    let mut values = Vec::new();
    let mut starts = Vec::new();
    for (i, (proof, statement)) in part.tables.iter().zip(&shape.statements).enumerate() {
        starts.push(points.len());
        let reduced = match edge {
            None => {
                let (output, reduced) =
                    mt::verify_under(proof, *statement, &chal.0, &chal.1, None, &chal.2, t, 0)?;
                range_sum += contribution(&output).ok_or(MlError::BusImbalance)?;
                reduced
            }
            Some((block_bus, range)) => {
                let (o1, o2, reduced) = verify_two_pairs(
                    proof,
                    &part.seconds[i],
                    *statement,
                    block_bus,
                    chal,
                    range,
                    t,
                )?;
                block_sum += contribution(&o1).ok_or(MlError::BusImbalance)?;
                range_sum += contribution(&o2).ok_or(MlError::BusImbalance)?;
                reduced
            }
        };
        mt::check_preprocessed(*statement, &reduced, 0)?;
        for _ in 0..statement.slot_of.len() {
            points.push(reduced.point.clone());
        }
        values.extend(reduced.column_values);
    }
    let settled = vec![0usize; shape.statements.len()];
    mt::verify_openings::<Fp, Ext, _>(
        &part.roots,
        &part.columns,
        None,
        &shape.statements,
        &shape.layouts,
        &shape.domains,
        &shape.sizes,
        config,
        t,
        None,
        false,
        &points,
        &values,
        &starts,
        &settled,
    )?;
    Ok((range_sum, block_sum))
}

/// The block bus's statement residue under `(z, α)`.
fn residue(statement: &BlockStatement, z: &EE, alpha: &EE) -> Result<EE, MlError> {
    let fp = |a: u64, tag: u64, w: u64| -> EE {
        let a2 = alpha * alpha;
        let a3 = &a2 * alpha;
        EE::from(statement.block_bus) + alpha * EE::from(a) + a2 * EE::from(tag) + a3 * EE::from(w)
    };
    let mut sum = EE::zero();
    for &(a, w) in &statement.genesis {
        sum += (z - fp(a, statement.genesis_tag, w))
            .inv()
            .map_err(|_| MlError::BusImbalance)?;
    }
    for &(a, w) in &statement.final_image {
        sum = sum
            - (z - fp(a, statement.last_tag, w))
                .inv()
                .map_err(|_| MlError::BusImbalance)?;
    }
    Ok(sum)
}

/// Why a proof was refused, when it was a balance.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Range r's own bus does not close.
    RangeOpen(usize),
    /// The block bus does not close.
    BlockOpen,
    /// An argue or opening check.
    Check(MlError),
}

impl From<MlError> for Refusal {
    fn from(e: MlError) -> Self {
        Refusal::Check(e)
    }
}

pub fn verify(
    proof: &ClosedProof,
    shapes: &[RangeShape<'_>],
    statement: &BlockStatement,
    config: &ChainConfig,
    mutants: Mutants,
) -> Result<Verdict, Refusal> {
    if proof.ranges.len() != shapes.len() {
        return Err(Refusal::Check(MlError::QueryCountMismatch {
            expected: shapes.len(),
            got: proof.ranges.len(),
        }));
    }
    let mut range_sums = Vec::with_capacity(shapes.len());
    let mut range_chals = Vec::with_capacity(shapes.len());
    let mut finals = Vec::with_capacity(shapes.len());
    for (r, (range, shape)) in proof.ranges.iter().zip(shapes).enumerate() {
        let mut t = range_transcript(r, &shape.header, &range.edge.roots, &range.inner.roots);
        let chal = draw(&mut t);
        let (sum, _) = verify_part(&range.inner, &shape.inner, config, &mut t, &chal, None)?;
        range_sums.push(sum);
        range_chals.push(chal);
        finals.push(t.state());
    }
    let tb = block_transcript(
        statement,
        proof.ranges.iter().zip(shapes).map(|(range, shape)| {
            (
                shape.header.as_slice(),
                range.edge.roots.as_slice(),
                range.inner.roots.as_slice(),
            )
        }),
    );
    let mut tb = tb;
    let block = draw(&mut tb);
    let mut block_sum = residue(statement, &block.0, &block.1)?;
    for (r, (range, shape)) in proof.ranges.iter().zip(shapes).enumerate() {
        let mut fork = late_fork(&tb, r, Some(finals[r]));
        let (range_part, block_part) = verify_part(
            &range.edge,
            &shape.edge,
            config,
            &mut fork,
            &block,
            Some((statement.block_bus, &range_chals[r])),
        )?;
        range_sums[r] += range_part;
        block_sum += block_part;
    }
    // Each range by itself (L3): what a leaf covering range r alone asserts.
    if !mutants.skip_range_balance {
        for (r, sum) in range_sums.iter().enumerate() {
            if *sum != EE::zero() {
                return Err(Refusal::RangeOpen(r));
            }
        }
    }
    if !mutants.skip_block_balance && block_sum != EE::zero() {
        return Err(Refusal::BlockOpen);
    }
    Ok(Verdict {
        range_sums,
        block_sum,
    })
}
