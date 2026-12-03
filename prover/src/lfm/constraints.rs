//! Lower a captured [`ConstraintArtifact`] into registry-pinned LFM instructions. The verifier's
//! out-of-domain frame supplies extension elements for every [`Op::Var`]. [`Dim`] describes the
//! prover's base-field frame. In verifier lowering, base subtrees are constant and fold away.
//!
//! Reuse pooled constants and omit embeddings because a base word already has the extension layout.
//! Fuse `Mul` into `Add` only for a single consumer of the product. A shared product would be
//! recomputed at each fusion site. `MulBase` pins the unused lanes of its base operand and takes
//! the same row as `Mul`.

use std::collections::HashSet;

use stark::constraint_ir::{ConstraintArtifact, ConstraintProgram, Dim, Op};

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::builder::{Ext, Felt, LfmBuilder};

type Prog = ConstraintProgram<GoldilocksField, GoldilocksExtension>;

/// OOD frame values come from the arena and require DEEP and opening authentication. Derive
/// challenges and alpha powers in the transcript replay so the prover cannot choose them.
pub struct OodOperands {
    /// The verifier indexes each OOD frame step as `[main | aux]`. After step zero, supply pooled
    /// zeros for columns omitted by `next_row_columns`. See [`hint_ood_frame`].
    pub steps: Vec<Vec<Ext>>,
    /// Where the aux columns start inside each step.
    pub main_width: usize,
    /// The LogUp RAP challenges, transcript-derived.
    pub rap_challenges: Vec<Ext>,
    /// Precomputed LogUp alpha powers.
    pub alpha_powers: Vec<Ext>,
    /// When the program also checks bus balance, derive the offset with [`emit_table_offset`] from
    /// the same `L` the closure sums. An independent offset hint could decouple the accumulator
    /// from the bus sum.
    pub table_offset: Ext,
}

/// Derive `L/N` from the same `L` the LogUp closure sums. The circular recurrence and `acc[0] = 0`
/// force the accumulator to wrap only for the table's true contribution. Independent hints could
/// satisfy that recurrence with one value and balance the bus with another.
pub fn emit_table_offset(b: &mut LfmBuilder, contribution: Ext, log2_trace_length: u32) -> Ext {
    let n = FE::from(1u64 << log2_trace_length);
    let n_inv = n
        .inv()
        .expect("a power-of-two trace length is nonzero, so invertible");
    let c = b.felt_const(n_inv);
    b.emul_base(contribution, c)
}

/// Derive each LogUp power from the transcript's `α`. `Op::AlphaPow` uses these to fingerprint
/// tuples, so letting the prover hint them would let it choose which tuples match.
/// `AIR::max_bus_elements()` fixes the length.
pub fn emit_alpha_powers(b: &mut LfmBuilder, alpha: Ext, n: usize) -> Vec<Ext> {
    let mut powers = Vec::with_capacity(n);
    for i in 0..n {
        powers.push(match i {
            0 => b.ext_const(&FEE::one()),
            1 => alpha,
            _ => {
                let prev = powers[i - 1];
                b.emul(prev, alpha)
            }
        });
    }
    powers
}

/// Counts actual lowering costs using the analysis shared by [`analyze`] and
/// [`emit_constraint_evals`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoweringReport {
    /// IR nodes in the artifact.
    pub nodes: usize,
    /// Leaf nodes (frame reads and uniforms) — addresses, never rows.
    pub leaves: usize,
    /// Arithmetic nodes unreachable from any root that would otherwise have
    /// cost a ROW — the rows dead-code elimination actually saves.
    pub dead: usize,
    /// Constant nodes no root reaches — overwhelmingly the INTERIOR of a folded
    /// subtree, whose value is absorbed into the fold rather than read. They
    /// cost no row either way, and the design's census reports them under
    /// `fold`, so a reader comparing the two totals must not add them again.
    pub unreached_const: usize,
    /// Constant-only subtrees folded to a BASE value at build time — the
    /// "verify-time base" set, and the column the design doc calls `fold`.
    pub fold_base: usize,
    /// Constant-only subtrees whose declared dim widens them to the extension.
    /// Folding these too is strictly cheaper and the design's census does not
    /// count them; reported separately so the two remain comparable.
    pub fold_ext: usize,
    /// [`Op::Embed`] nodes lowered to a pure address alias.
    pub aliased: usize,
    /// `Mul`/`Add` pairs collapsed into one `MulAdd`.
    pub fused: usize,
    /// Counts both candidates when an add consumes two eligible products. One `MulAdd` can absorb
    /// only one.
    pub fuse_candidates: usize,
    /// Arithmetic nodes no other node references and no root names — "fanout 0"
    /// measured LOCALLY, which is the measure the design's §4.3 reports.
    pub orphans: usize,
    /// The same count over EVERY node kind, leaves and constants included.
    pub orphans_all_kinds: usize,
    /// Extension ALU rows: `Add`, `Sub`, `Mul`, `Neg` and the fused `MulAdd`s.
    pub ext_alu: usize,
    /// `MulBase`-routed multiplies (one base-valued operand).
    pub mul_base: usize,
    /// Distinct constant WORDS this AIR asks the builder for. The builder
    /// interns program-wide, so a program covering several AIRs emits fewer
    /// `Const` rows than the sum of these.
    pub constants: usize,
}

impl LoweringReport {
    /// ALU rows the pass emits for this AIR: `ext_alu + mul_base`. Constants are
    /// excluded because interning makes them a program-wide, not per-AIR, cost.
    pub fn alu_rows(&self) -> usize {
        self.ext_alu + self.mul_base
    }

    /// ALU rows this AIR would cost with fusion switched off — the design doc's
    /// per-AIR `instr` column, and an upper bound on [`Self::alu_rows`].
    pub fn unfused_alu_rows(&self) -> usize {
        self.alu_rows() + self.fused
    }
}

/// A node's compile-time value, when it has one.
#[derive(Clone, Copy, Debug)]
enum Konst {
    Base(FE),
    Ext(FEE),
}

impl Konst {
    fn to_ext(self) -> FEE {
        match self {
            Konst::Base(x) => x.to_extension::<GoldilocksExtension>(),
            Konst::Ext(x) => x,
        }
    }

    fn is_base(self) -> bool {
        matches!(self, Konst::Base(_))
    }
}

/// Host-side analysis of one artifact: which nodes fold, which are dead, which
/// `Mul`s are absorbed by a consumer `Add`.
///
/// Kept separate from emission so instruction counts can be measured without
/// building a program, and so the numbers reported are by construction the
/// numbers emitted.
pub struct Analysis {
    prog: Prog,
    konst: Vec<Option<Konst>>,
    live: Vec<bool>,
    /// On an `Add` that absorbs a producer `Mul`: that `Mul`'s node id.
    fuse_src: Vec<Option<u32>>,
    /// Set on a `Mul` absorbed by its single consumer.
    fused_away: Vec<bool>,
    report: LoweringReport,
}

impl Analysis {
    /// The measured cost of this lowering.
    pub fn report(&self) -> &LoweringReport {
        &self.report
    }

    /// The lifted program the analysis ran over.
    pub fn program(&self) -> &Prog {
        &self.prog
    }
}

/// Analyse an artifact without emitting instructions.
///
/// # Panics
///
/// If `validate_self` rejects the artifact. A malformed artifact must never produce a registered
/// program.
pub fn analyze(artifact: &ConstraintArtifact) -> Analysis {
    artifact
        .validate_self()
        .expect("constraint artifact failed its own consistency check");
    let prog = artifact.program();
    let n = prog.nodes.len();

    let mut report = LoweringReport {
        nodes: n,
        ..Default::default()
    };

    // Fold using the interpreter's widening rules so folded values match runtime evaluation.
    let mut konst: Vec<Option<Konst>> = vec![None; n];
    for i in 0..n {
        let k = match prog.nodes[i] {
            Op::ConstBase(idx) => Some(Konst::Base(prog.base_consts[idx as usize])),
            Op::ConstExt(idx) => Some(Konst::Ext(prog.ext_consts[idx as usize])),
            Op::Var { row, .. } => {
                assert_eq!(row, 0, "node {i}: the capture path only reads row 0");
                report.leaves += 1;
                None
            }
            Op::RapChallenge { .. } | Op::AlphaPow { .. } | Op::TableOffset => {
                report.leaves += 1;
                None
            }
            Op::Add(a, b) => fold_binop(&konst, a, b, prog.dims[i], |x, y| x + y, |x, y| x + y),
            Op::Sub(a, b) => fold_binop(&konst, a, b, prog.dims[i], |x, y| x - y, |x, y| x - y),
            Op::Mul(a, b) => fold_binop(&konst, a, b, prog.dims[i], |x, y| x * y, |x, y| x * y),
            Op::Neg(a) => match (konst[a as usize], prog.dims[i]) {
                (Some(Konst::Base(x)), Dim::Base) => Some(Konst::Base(-x)),
                (Some(v), _) => Some(Konst::Ext(-v.to_ext())),
                (None, _) => None,
            },
            Op::Embed(a) => konst[a as usize].map(|v| Konst::Ext(v.to_ext())),
        };
        konst[i] = k;
    }

    // Folded nodes do not keep their operands live.
    let mut live = vec![false; n];
    for &r in &prog.roots {
        live[r as usize] = true;
    }
    for i in (0..n).rev() {
        if !live[i] || konst[i].is_some() {
            continue;
        }
        for a in operands(&prog.nodes[i]) {
            live[a as usize] = true;
        }
    }

    // ---- fanout over EMITTED consumers, then fusion selection ----
    let mut fanout = vec![0u32; n];
    for i in 0..n {
        if !live[i] || konst[i].is_some() {
            continue;
        }
        for a in operands(&prog.nodes[i]) {
            if konst[a as usize].is_none() {
                fanout[a as usize] += 1;
            }
        }
    }
    // A root is a consumer: the quotient recombination reads it.
    for &r in &prog.roots {
        if konst[r as usize].is_none() {
            fanout[r as usize] += 1;
        }
    }

    // Local fanout, the design's own measure: every reference from any node,
    // folded or not, plus roots. Distinct from `fanout` above, which counts only
    // the consumers that survive to read a cell.
    {
        let mut refs = vec![0u32; n];
        for i in 0..n {
            for a in operands(&prog.nodes[i]) {
                refs[a as usize] += 1;
            }
        }
        for &r in &prog.roots {
            refs[r as usize] += 1;
        }
        report.orphans = (0..n)
            .filter(|&i| refs[i] == 0 && is_arith(&prog.nodes[i]))
            .count();
        report.orphans_all_kinds = (0..n).filter(|&i| refs[i] == 0).count();
    }

    let mut fuse_src: Vec<Option<u32>> = vec![None; n];
    let mut fused_away = vec![false; n];
    for i in 0..n {
        if !live[i] || konst[i].is_some() {
            continue;
        }
        let Op::Add(a, b) = prog.nodes[i] else {
            continue;
        };
        // `a` first, then `b` — `Add` is commutative and `MulAdd` computes
        // `a·b + c`, so either side may supply the product. Only one can: the
        // instruction carries a single multiply.
        for cand in [a, b] {
            if fusable(&prog, &konst, &fanout, cand) {
                report.fuse_candidates += 1;
                if fuse_src[i].is_none() {
                    fuse_src[i] = Some(cand);
                    fused_away[cand as usize] = true;
                }
            }
        }
    }

    // ---- cost accounting ----
    let mut constants: HashSet<[u64; 4]> = HashSet::new();
    let want_const = |k: Konst, set: &mut HashSet<[u64; 4]>| {
        let w = match k {
            Konst::Base(v) => super::word::base_word(v),
            Konst::Ext(v) => super::word::ext_word(&v),
        };
        set.insert(core::array::from_fn(|l| {
            <GoldilocksField as math::field::traits::IsPrimeField>::canonical(w[l].value())
        }));
    };

    for i in 0..n {
        // Constants are classified BEFORE liveness, because a constant-only
        // subtree costs no row whether or not a root reaches it — and because
        // that is the split the design's census reports, so the two stay
        // comparable. `dead` is then the DCE that actually saves rows.
        if let Some(k) = konst[i] {
            if is_arith(&prog.nodes[i]) {
                if k.is_base() {
                    report.fold_base += 1;
                } else {
                    report.fold_ext += 1;
                }
                if !live[i] {
                    report.unreached_const += 1;
                }
            }
            continue;
        }
        if !live[i] {
            if is_arith(&prog.nodes[i]) {
                report.dead += 1;
            }
            continue;
        }
        if fused_away[i] {
            report.fused += 1;
            continue;
        }
        match prog.nodes[i] {
            Op::Embed(_) => report.aliased += 1,
            Op::Add(_, _) | Op::Sub(_, _) => report.ext_alu += 1,
            Op::Neg(_) => report.ext_alu += 1,
            Op::Mul(a, b) => {
                if is_base_konst(&konst, a) != is_base_konst(&konst, b) {
                    report.mul_base += 1;
                } else {
                    report.ext_alu += 1;
                }
            }
            _ => {}
        }
    }

    // Constants actually referenced by an emitted node or a root, plus the
    // pooled zero every `Neg` subtracts from.
    let mut needs_zero = false;
    for i in 0..n {
        if !live[i] || konst[i].is_some() || fused_away[i] {
            continue;
        }
        if matches!(prog.nodes[i], Op::Neg(_)) {
            needs_zero = true;
        }
        for a in operands(&prog.nodes[i]) {
            if let Some(k) = konst[a as usize] {
                want_const(k, &mut constants);
            }
        }
    }
    for &r in &prog.roots {
        if let Some(k) = konst[r as usize] {
            want_const(k, &mut constants);
        }
    }
    if needs_zero {
        want_const(Konst::Base(FE::zero()), &mut constants);
    }
    report.constants = constants.len();

    Analysis {
        prog,
        konst,
        live,
        fuse_src,
        fused_away,
        report,
    }
}

/// Return OOD transition-constraint evaluations in constraint index order for quotient
/// recombination.
pub fn emit_constraint_evals(
    b: &mut LfmBuilder,
    artifact: &ConstraintArtifact,
    ood: &OodOperands,
) -> (Vec<Ext>, LoweringReport) {
    let analysis = analyze(artifact);
    let evals = emit_analyzed(b, &analysis, ood);
    (evals, analysis.report)
}

/// [`emit_constraint_evals`] over an analysis the caller already has.
pub fn emit_analyzed(b: &mut LfmBuilder, an: &Analysis, ood: &OodOperands) -> Vec<Ext> {
    let prog = &an.prog;
    let n = prog.nodes.len();
    let mut addr: Vec<Option<Ext>> = vec![None; n];

    for i in 0..n {
        if !an.live[i] || an.konst[i].is_some() || an.fused_away[i] {
            continue;
        }
        let out = match prog.nodes[i] {
            Op::Var {
                main, offset, col, ..
            } => {
                let step = ood
                    .steps
                    .get(offset as usize)
                    .unwrap_or_else(|| panic!("node {i}: frame has no offset {offset}"));
                let idx = if main {
                    col as usize
                } else {
                    ood.main_width + col as usize
                };
                *step
                    .get(idx)
                    .unwrap_or_else(|| panic!("node {i}: frame step {offset} has no column {idx}"))
            }
            Op::RapChallenge { idx } => ood.rap_challenges[idx as usize],
            Op::AlphaPow { idx } => ood.alpha_powers[idx as usize],
            Op::TableOffset => ood.table_offset,
            // A base word IS its own extension embedding, so this is an address
            // alias and not an instruction.
            Op::Embed(a) => operand(b, an, &addr, a),
            Op::Add(x, y) => match an.fuse_src[i] {
                Some(m) => {
                    let (p, q) = match prog.nodes[m as usize] {
                        Op::Mul(p, q) => (p, q),
                        _ => unreachable!("fusion source is always a Mul"),
                    };
                    let other = if m == x { y } else { x };
                    let (p, q, c) = (
                        operand(b, an, &addr, p),
                        operand(b, an, &addr, q),
                        operand(b, an, &addr, other),
                    );
                    b.emul_add(p, q, c)
                }
                None => {
                    let (x, y) = (operand(b, an, &addr, x), operand(b, an, &addr, y));
                    b.eadd(x, y)
                }
            },
            Op::Sub(x, y) => {
                let (x, y) = (operand(b, an, &addr, x), operand(b, an, &addr, y));
                b.esub(x, y)
            }
            Op::Mul(x, y) => {
                match (is_base_konst(&an.konst, x), is_base_konst(&an.konst, y)) {
                    (false, true) => {
                        let (a, s) = (operand(b, an, &addr, x), base_operand(b, an, y));
                        b.emul_base(a, s)
                    }
                    (true, false) => {
                        let (a, s) = (operand(b, an, &addr, y), base_operand(b, an, x));
                        b.emul_base(a, s)
                    }
                    // Both extension, or both base — a base word is a legal
                    // extension operand, so the plain product is correct.
                    _ => {
                        let (x, y) = (operand(b, an, &addr, x), operand(b, an, &addr, y));
                        b.emul(x, y)
                    }
                }
            }
            // The ISA has no unary negate: subtract from the pooled zero.
            Op::Neg(x) => {
                let zero = b.felt_const(FE::zero()).as_ext();
                let x = operand(b, an, &addr, x);
                b.esub(zero, x)
            }
            Op::ConstBase(_) | Op::ConstExt(_) => unreachable!("constants fold"),
        };
        addr[i] = Some(out);
    }

    prog.roots
        .iter()
        .map(|&r| operand(b, an, &addr, r))
        .collect()
}

// =============================================================================
// helpers
// =============================================================================

fn operands(op: &Op) -> Vec<u32> {
    match *op {
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) => vec![a, b],
        Op::Neg(a) | Op::Embed(a) => vec![a],
        _ => Vec::new(),
    }
}

fn is_arith(op: &Op) -> bool {
    matches!(
        op,
        Op::Add(_, _) | Op::Sub(_, _) | Op::Mul(_, _) | Op::Neg(_) | Op::Embed(_)
    )
}

fn is_base_konst(konst: &[Option<Konst>], i: u32) -> bool {
    konst[i as usize].is_some_and(Konst::is_base)
}

fn fold_binop(
    konst: &[Option<Konst>],
    a: u32,
    b: u32,
    dim: Dim,
    base_op: impl Fn(FE, FE) -> FE,
    ext_op: impl Fn(FEE, FEE) -> FEE,
) -> Option<Konst> {
    let (ka, kb) = (konst[a as usize]?, konst[b as usize]?);
    Some(match (ka, kb, dim) {
        (Konst::Base(x), Konst::Base(y), Dim::Base) => Konst::Base(base_op(x, y)),
        _ => Konst::Ext(ext_op(ka.to_ext(), kb.to_ext())),
    })
}

/// Fuse a product only for a sole consumer. The hash-consed IR shares products, and fanout counts
/// constraint roots as consumers so a root cannot disappear.
fn fusable(prog: &Prog, konst: &[Option<Konst>], fanout: &[u32], cand: u32) -> bool {
    let i = cand as usize;
    konst[i].is_none() && matches!(prog.nodes[i], Op::Mul(_, _)) && fanout[i] == 1
}

fn operand(b: &mut LfmBuilder, an: &Analysis, addr: &[Option<Ext>], i: u32) -> Ext {
    match an.konst[i as usize] {
        Some(Konst::Base(v)) => b.felt_const(v).as_ext(),
        Some(Konst::Ext(v)) => b.ext_const(&v),
        None => addr[i as usize].unwrap_or_else(|| {
            panic!("node {i} is read before it is emitted; the IR claims topological order")
        }),
    }
}

fn base_operand(b: &mut LfmBuilder, an: &Analysis, i: u32) -> Felt {
    match an.konst[i as usize] {
        Some(Konst::Base(v)) => b.felt_const(v),
        _ => unreachable!("base_operand is only called on a base-valued constant"),
    }
}

// =============================================================================
// frame supply
// =============================================================================

/// Hint only opened OOD columns. For later steps, the verifier reconstructs undeclared
/// `next_row_columns` entries as zero. Use the pooled zero there so a hint cannot change the
/// checked frame. Returns the frame and arena words consumed.
pub fn hint_ood_frame(
    b: &mut LfmBuilder,
    artifact: &ConstraintArtifact,
    arena: super::instr::ArenaId,
    first_index: u32,
) -> (Vec<Vec<Ext>>, u32) {
    let shape = &artifact.shape;
    let width = (shape.main_width + shape.aux_width) as usize;
    let steps = shape.transition_offsets.len().max(1);
    let next_row: HashSet<u32> = shape.next_row_columns.iter().copied().collect();

    let zero = b.felt_const(FE::zero()).as_ext();
    let mut index = first_index;
    let mut out = Vec::with_capacity(steps);
    for offset in 0..steps {
        let mut step = Vec::with_capacity(width);
        for col in 0..width {
            let opened = offset == 0 || next_row.contains(&(col as u32));
            if opened {
                step.push(b.hint_word(arena, index).as_ext());
                index += 1;
            } else {
                step.push(zero);
            }
        }
        out.push(step);
    }
    (out, index - first_index)
}

/// Arena words [`hint_ood_frame`] consumes for this AIR — the frame's opened
/// entries, which is `width + (steps − 1) · |next_row_columns|`, not `steps ·
/// width`.
pub fn ood_frame_words(artifact: &ConstraintArtifact) -> u32 {
    let shape = &artifact.shape;
    let width = shape.main_width + shape.aux_width;
    let steps = shape.transition_offsets.len().max(1) as u32;
    width + (steps - 1) * shape.next_row_columns.len() as u32
}

// =============================================================================
// zerofier and quotient recombination
// =============================================================================

/// Boundary constraints come from `AIR::boundary_constraints` and can depend on public inputs. The
/// VM tables currently use only the framework's `acc[0] = 0` boundary, but the emitter carries each
/// point and value explicitly.
#[derive(Clone, Debug)]
pub struct BoundaryTerm {
    /// Full-width `[main | aux]` column index of the value opened at ζ.
    pub col: usize,
    /// The trace-domain point `g^step` the constraint is anchored at.
    pub point: FE,
    /// The value that column must take there.
    pub value: FEE,
}

/// Everything about the recombination that is compile-time for one sub-proof.
#[derive(Clone, Debug)]
pub struct QuotientShape {
    /// `log2(N)`. The zerofier costs exactly this many squarings, so the trace
    /// length is program SHAPE — a machine that read it from an arena would be
    /// letting the prover pick the domain it is checked against.
    pub log2_trace_length: u32,
    /// `composition_poly_degree_bound(N) / N`, i.e. how many parts the claimed
    /// composition evaluation is split into. Also shape: the verifier rejects a
    /// proof whose part count disagrees with the AIR.
    pub num_composition_parts: usize,
    /// The AIR's boundary constraints.
    pub boundary: Vec<BoundaryTerm>,
}

/// What the recombination computed.
pub struct QuotientEval {
    /// `ζ^N − 1`.
    pub zerofier: Ext,
    /// `Σ_c β^c·C_c / Z  +  Σ_k β^{n+k}·(t_k(ζ) − v_k)/(ζ − p_k)`.
    pub composition: Ext,
    /// `Σ_j part_j·ζ^j`, the claimed value the proof carries.
    pub claimed: Ext,
}

/// Recombine one sub-proof's transition and boundary terms and the claimed composition.
///
/// Production uses `RowDomain::ALL`, so the transition fold shares the zerofier `Z = ζ^N − 1`:
///
/// ```text
///   Σ_c β^c·C_c/Z  =  (Σ_c β^c·C_c)/Z
/// ```
///
/// Prescale each boundary term by `Z` after using its own denominator. Keep the reciprocals against
/// one: the ALU allows `0/0`, whereas `1/0` is unsatisfiable. Honest `ζ` is sampled outside the
/// trace domain, but this emitter checks the denominator independently.
///
/// Evaluations are in constraint index order. Claimed part `j` multiplies `ζ^j`.
pub fn emit_quotient(
    b: &mut LfmBuilder,
    shape: &QuotientShape,
    ood: &OodOperands,
    zeta: Ext,
    beta: Ext,
    constraint_evals: &[Ext],
    claimed_parts: &[Ext],
) -> QuotientEval {
    assert!(
        !constraint_evals.is_empty() || !shape.boundary.is_empty(),
        "a sub-proof with neither transition nor boundary constraints has no \
         composition to check"
    );
    assert!(
        !claimed_parts.is_empty(),
        "the composition is claimed in at least one part"
    );
    assert_eq!(
        claimed_parts.len(),
        shape.num_composition_parts,
        "the supplied parts must match the AIR's part count, which is shape and \
         never read off the proof"
    );

    let one = b.ext_const(&FEE::one());

    // Repeated squaring costs `log2(N)` rows.
    let mut power = zeta;
    for _ in 0..shape.log2_trace_length {
        power = b.emul(power, power);
    }
    let zerofier = b.esub(power, one);
    let z_inv = b.ediv(one, zerofier);

    // Use the verifier's geometric run of `β` powers, with boundary terms after transition terms.
    let mut terms: Vec<Ext> = Vec::with_capacity(constraint_evals.len() + shape.boundary.len());
    for term in shape.boundary.iter().rev() {
        let opened = *ood.steps[0]
            .get(term.col)
            .unwrap_or_else(|| panic!("boundary column {} is outside the frame", term.col));
        let numerator = if term.value == FEE::zero() {
            opened
        } else {
            let v = b.ext_const(&term.value);
            b.esub(opened, v)
        };
        let point = b.felt_const(term.point).as_ext();
        let denominator = b.esub(zeta, point);
        let den_inv = b.ediv(one, denominator);
        let quotient = b.emul(numerator, den_inv);
        terms.push(b.emul(quotient, zerofier));
    }
    terms.extend(constraint_evals.iter().rev().copied());

    let mut acc = terms[0];
    for t in &terms[1..] {
        acc = b.emul_add(acc, beta, *t);
    }
    let composition = b.emul(acc, z_inv);

    let mut iter = claimed_parts.iter().rev();
    let mut claimed = *iter.next().expect("checked non-empty");
    for p in iter {
        claimed = b.emul_add(claimed, zeta, *p);
    }

    QuotientEval {
        zerofier,
        composition,
        claimed,
    }
}
