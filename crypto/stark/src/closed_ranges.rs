//! PoC ONLY (branch `zf/poc-closedr-sound`, never merged): closed ranges at
//! the protocol level, on the per-table argue (D-NEWSTRUCT-fable §2.2).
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
//! - range `r`: `RANGE_LABEL ‖ r ‖ header_r ‖ edge roots ‖ inner roots` →
//!   `c_r = (z_r, α_r, β_r)`. Nothing of another range enters it, so range r
//!   argues and opens its inner tables at its own commit end;
//! - block: `BLOCK_LABEL ‖ (r ‖ header_r ‖ edge roots ‖ inner roots)_r` →
//!   `c = (z, α, β)`, drawn after every range's commitments. The edge tables
//!   are argued on it: block-bus interactions under `(z, α)`, range-bus ones
//!   under their range's `(z_r, α_r)`, constraints batched with `β`.
//!
//! The check is ONE sum: `Σ_r T_r(c_r) + B(c) + statement residue = 0`, where
//! `T_r` is range r's whole range-bus sum (inner tables, and the range part of
//! its edge tables) and `B` the block-bus sum. With `c` drawn after every
//! root, `B(c)` as a rational function of `(z, α)` is a sum of simple
//! fractions: it vanishes at infinity, so it is never identically a nonzero
//! constant; Schwartz-Zippel then gives (w.h.p.) B ≡ 0 as a multiset balance
//! and `Σ_r T_r(c_r) = 0`, and since each `c_r` hashes only its own range's
//! roots, a range cannot cancel another's nonzero sum except with probability
//! about (rows / |E|) per attempt. The per-table argue has ONE fraction tree a
//! table, so an edge table's range part and block part leave as one value:
//! a range bus is not closed by itself here (the two-pair argue of the
//! batched format would do that; next piece).
//!
//! The statement residue: the verifier sends `(a, GENESIS, word)` for the
//! block's initial image and receives `(a, last holder, word)` for the
//! claimed final image.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::{
    Error as MlError, stacked_eval::StackedProof, stacking::StackedLayout, whir::Domain,
    whir_chain::ChainConfig, whir_commit::Commitment, whir_hash::WhirSponge,
};

use crate::multilinear_table::{
    self as mt, CommittedTables, TableProof, TableStatement, absorb_roots, contribution,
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
    pub columns: Vec<StackedProof<Fp, Ext>>,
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
}

/// Verifier mutants for the load-bearing tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mutants {
    /// Skip the final balance (`Σ = 0`).
    pub skip_balance: bool,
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

/// Argues every table of `committed` on `t` and opens the commitment.
fn argue_and_open(
    committed: &CommittedTables<'_, Fp, Ext>,
    config: &ChainConfig,
    t: &mut WhirSponge,
    chal: &Challenges,
    mixed: Option<mt::BusChallenge<'_, Ext>>,
) -> Result<Part, MlError> {
    let mut tables = Vec::new();
    let mut points = Vec::new();
    let mut values = Vec::new();
    let mut starts = Vec::new();
    for table in committed.tables() {
        starts.push(points.len());
        let (proof, point) = mt::prove_under(table, &chal.0, &chal.1, mixed, &chal.2, t, None)?;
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
        columns,
    })
}

/// When each range's inner openings could start (its own commit end), and the
/// prove: ranges' inner parts first (each on its own transcript), then the
/// block challenge and the edge parts.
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
    let mut parts = Vec::with_capacity(ranges.len());
    for (r, range) in ranges.iter().enumerate() {
        // Re-derive the transcript (cheap) so each range's argue continues the
        // exact transcript its challenge came from.
        let mut t = range_transcript(r, &range.header, range.edge.roots(), range.inner.roots());
        let own = draw(&mut t);
        let chal = match faults.inner_under {
            Some((rr, s)) if rr == r => range_chals[s].clone(),
            _ => own,
        };
        parts.push(argue_and_open(&range.inner, config, &mut t, &chal, None)?);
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
        let rc = &range_chals[r];
        let mixed = |bus: u64| {
            if bus == block_bus {
                (block.0.clone(), block.1.clone())
            } else {
                (rc.0.clone(), rc.1.clone())
            }
        };
        let edge = argue_and_open(&range.edge, config, &mut tb, &block, Some(&mixed))?;
        out.push(RangeProof { inner, edge });
    }
    Ok(ClosedProof { ranges: out })
}

/// Verifies one commitment's argue and openings; returns its bus sum.
fn verify_part(
    part: &Part,
    shape: &PartShape<'_>,
    config: &ChainConfig,
    t: &mut WhirSponge,
    chal: &Challenges,
    mixed: Option<mt::BusChallenge<'_, Ext>>,
) -> Result<EE, MlError> {
    if part.tables.len() != shape.statements.len() {
        return Err(MlError::QueryCountMismatch {
            expected: shape.statements.len(),
            got: part.tables.len(),
        });
    }
    let mut sum = EE::zero();
    let mut points = Vec::new();
    let mut values = Vec::new();
    let mut starts = Vec::new();
    for (proof, statement) in part.tables.iter().zip(&shape.statements) {
        starts.push(points.len());
        let (output, reduced) =
            mt::verify_under(proof, *statement, &chal.0, &chal.1, mixed, &chal.2, t, 0)?;
        sum += contribution(&output).ok_or(MlError::BusImbalance)?;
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
    Ok(sum)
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

pub fn verify(
    proof: &ClosedProof,
    shapes: &[RangeShape<'_>],
    statement: &BlockStatement,
    config: &ChainConfig,
    mutants: Mutants,
) -> Result<(), MlError> {
    if proof.ranges.len() != shapes.len() {
        return Err(MlError::QueryCountMismatch {
            expected: shapes.len(),
            got: proof.ranges.len(),
        });
    }
    let mut balance = EE::zero();
    let mut range_chals = Vec::with_capacity(shapes.len());
    for (r, (range, shape)) in proof.ranges.iter().zip(shapes).enumerate() {
        let mut t = range_transcript(r, &shape.header, &range.edge.roots, &range.inner.roots);
        let chal = draw(&mut t);
        balance += verify_part(&range.inner, &shape.inner, config, &mut t, &chal, None)?;
        range_chals.push(chal);
    }
    let mut tb = block_transcript(
        statement,
        proof.ranges.iter().zip(shapes).map(|(range, shape)| {
            (
                shape.header.as_slice(),
                range.edge.roots.as_slice(),
                range.inner.roots.as_slice(),
            )
        }),
    );
    let block = draw(&mut tb);
    for ((range, shape), rc) in proof.ranges.iter().zip(shapes).zip(&range_chals) {
        let bus = statement.block_bus;
        let mixed = |b: u64| {
            if b == bus {
                (block.0.clone(), block.1.clone())
            } else {
                (rc.0.clone(), rc.1.clone())
            }
        };
        balance += verify_part(
            &range.edge,
            &shape.edge,
            config,
            &mut tb,
            &block,
            Some(&mixed),
        )?;
    }
    balance += residue(statement, &block.0, &block.1)?;
    if !mutants.skip_balance && balance != EE::zero() {
        return Err(MlError::BusImbalance);
    }
    Ok(())
}
