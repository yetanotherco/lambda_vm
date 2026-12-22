//! Explicit-builder capture front-end.
//!
//! Every transition constraint is captured into a flat [`ConstraintProgram`]
//! through an explicit [`IrBuilder`]: each constraint translates its algebra
//! into builder calls (`main`, `add`, `sub`, `mul`, ...). No fake field, no
//! thread-local arena.
//!
//! The builder hash-conses every node on `(Op, Dim)` and only emits leaves for
//! columns the constraint actually reads, so captured programs are minimal.
//! Field constants live in the [`ConstraintProgram`]'s `base_consts` /
//! `ext_consts` side tables; the builder deduplicates them by value via a linear
//! scan (`FieldElement`'s canonicalizing `PartialEq`) — the tables are tiny and
//! capture runs once at setup, so no hash map is needed there (and none would be
//! sound: `FieldElement`'s derived `Hash` and manual `Eq` disagree on
//! non-canonical representations).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use math::field::element::FieldElement;
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as GoldilocksExtension;
use math::field::goldilocks::GoldilocksField;
use math::field::traits::IsField;

use super::ir::{ConstraintProgram, Dim, Op};

/// A handle to a node in an [`IrBuilder`]: its arena id and result dimension.
///
/// `Copy` so constraint bodies read like ordinary field arithmetic.
#[derive(Clone, Copy, Debug)]
pub struct Expr {
    id: u32,
    dim: Dim,
}

impl Expr {
    /// The node's result dimension.
    pub fn dim(self) -> Dim {
        self.dim
    }
}

/// The hash-consing map's hasher: a folded multiply over the key's small fields. The keys are
/// the AIR's own nodes (never proof data) and the map is only probed, never iterated, so neither
/// DoS resistance nor the order matters; SipHash was most of a node push's cost.
#[derive(Default)]
struct CseHash(u64);

impl CseHash {
    #[inline(always)]
    fn mix(&mut self, v: u64) {
        let p = u128::from(self.0 ^ v) * u128::from(0x9E37_79B9_7F4A_7C15_u64);
        self.0 = (p as u64) ^ ((p >> 64) as u64);
    }
}

impl Hasher for CseHash {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let p = u128::from(self.0) * u128::from(0xA076_1D64_78BD_642F_u64);
        (p as u64) ^ ((p >> 64) as u64)
    }
    #[inline(always)]
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.mix(u64::from(x));
        }
    }
    #[inline(always)]
    fn write_u8(&mut self, v: u8) {
        self.mix(u64::from(v));
    }
    #[inline(always)]
    fn write_u16(&mut self, v: u16) {
        self.mix(u64::from(v));
    }
    #[inline(always)]
    fn write_u32(&mut self, v: u32) {
        self.mix(u64::from(v));
    }
    #[inline(always)]
    fn write_u64(&mut self, v: u64) {
        self.mix(v);
    }
    #[inline(always)]
    fn write_usize(&mut self, v: usize) {
        self.mix(v as u64);
    }
    #[inline(always)]
    fn write_isize(&mut self, v: isize) {
        self.mix(v as u64);
    }
}

/// Builds a [`ConstraintProgram`] from explicit node-construction calls.
///
/// Nodes are appended in topological order (id `i` references only `< i`) and
/// hash-consed on `(Op, Dim)`, so structurally identical subexpressions share a
/// single id. Field constants are deduplicated by value in the `base_consts` /
/// `ext_consts` tables (linear scan). Node id `0` is reserved for the base-field
/// zero (`Op::ConstBase(0)`, `base_consts[0] = 0`), matching the interpreter's
/// convention.
pub struct IrBuilder<F: IsField = GoldilocksField, E: IsField = GoldilocksExtension> {
    nodes: Vec<Op>,
    dims: Vec<Dim>,
    cse: HashMap<(Op, Dim), u32, BuildHasherDefault<CseHash>>,
    base_consts: Vec<FieldElement<F>>,
    ext_consts: Vec<FieldElement<E>>,
    roots: Vec<u32>,
    /// How many times [`Self::emit`] was called for each index.
    emitted: Vec<u8>,
}

impl<F: IsField, E: IsField> Default for IrBuilder<F, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: IsField, E: IsField> IrBuilder<F, E> {
    /// Create a builder with the reserved base-field zero node at id 0.
    pub fn new() -> Self {
        let mut b = IrBuilder {
            nodes: Vec::new(),
            dims: Vec::new(),
            cse: HashMap::default(),
            base_consts: Vec::new(),
            ext_consts: Vec::new(),
            roots: Vec::new(),
            emitted: Vec::new(),
        };
        // Reserve id 0 = ConstBase(0) = base-field zero. `const_base(0)` will
        // dedup to this.
        let zero = b.const_base(0);
        debug_assert_eq!(zero.id, 0);
        b
    }

    /// Append (or reuse) a node with the given op and result dimension.
    fn push(&mut self, op: Op, dim: Dim) -> Expr {
        if let Some(&id) = self.cse.get(&(op, dim)) {
            return Expr { id, dim };
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(op);
        self.dims.push(dim);
        self.cse.insert((op, dim), id);
        Expr { id, dim }
    }

    // ---------------------------------------------------------------------
    // Leaves
    // ---------------------------------------------------------------------

    /// A main-trace column read at the given frame `offset`, row 0.
    pub fn main(&mut self, offset: u8, col: usize) -> Expr {
        assert!(
            u16::try_from(col).is_ok(),
            "column {col} exceeds the IR's u16 index"
        );
        self.push(
            Op::Var {
                main: true,
                offset,
                row: 0,
                col: col as u16,
            },
            Dim::Base,
        )
    }

    /// An aux-trace column read at the given frame `offset`, row 0
    /// ([`Dim::Ext`]).
    pub fn aux(&mut self, offset: u8, col: usize) -> Expr {
        assert!(
            u16::try_from(col).is_ok(),
            "column {col} exceeds the IR's u16 index"
        );
        self.push(
            Op::Var {
                main: false,
                offset,
                row: 0,
                col: col as u16,
            },
            Dim::Ext,
        )
    }

    /// A LogUp RAP challenge, uniform per proof ([`Dim::Ext`]).
    pub fn challenge(&mut self, idx: usize) -> Expr {
        assert!(
            u16::try_from(idx).is_ok(),
            "challenge index {idx} exceeds the IR's u16 index"
        );
        self.push(Op::RapChallenge { idx: idx as u16 }, Dim::Ext)
    }

    /// A precomputed LogUp alpha power, uniform per proof ([`Dim::Ext`]).
    pub fn alpha_power(&mut self, idx: usize) -> Expr {
        assert!(
            u16::try_from(idx).is_ok(),
            "alpha index {idx} exceeds the IR's u16 index"
        );
        self.push(Op::AlphaPow { idx: idx as u16 }, Dim::Ext)
    }

    /// The LogUp table offset `L/N`, uniform per proof ([`Dim::Ext`]).
    pub fn table_offset(&mut self) -> Expr {
        self.push(Op::TableOffset, Dim::Ext)
    }

    // ---------------------------------------------------------------------
    // Constants
    // ---------------------------------------------------------------------

    /// Intern a base-field constant into `base_consts`, deduplicating by value.
    fn intern_base(&mut self, fe: FieldElement<F>) -> Expr {
        let idx = match self.base_consts.iter().position(|c| c == &fe) {
            Some(idx) => idx,
            None => {
                let idx = self.base_consts.len();
                self.base_consts.push(fe);
                idx
            }
        };
        self.push(Op::ConstBase(idx as u32), Dim::Base)
    }

    /// Intern an extension-field constant into `ext_consts`, deduplicating by
    /// value.
    fn intern_ext(&mut self, fe: FieldElement<E>) -> Expr {
        let idx = match self.ext_consts.iter().position(|c| c == &fe) {
            Some(idx) => idx,
            None => {
                let idx = self.ext_consts.len();
                self.ext_consts.push(fe);
                idx
            }
        };
        self.push(Op::ConstExt(idx as u32), Dim::Ext)
    }

    /// A base-field constant from a `u64`, reduced and deduplicated by value.
    pub fn const_base(&mut self, v: u64) -> Expr {
        self.intern_base(FieldElement::<F>::from(v))
    }

    /// A base-field constant from an `i64`; negatives map to `p - |v|`.
    pub fn const_signed(&mut self, v: i64) -> Expr {
        self.intern_base(FieldElement::<F>::from(v))
    }

    /// An extension-field constant, deduplicated by value.
    ///
    /// No production body produces one today (constraints reach the
    /// extension only through trace/challenge leaves); kept for IR
    /// completeness and GPU-side lowering.
    pub fn const_ext(&mut self, v: FieldElement<E>) -> Expr {
        self.intern_ext(v)
    }

    /// The base-field constant `1`.
    pub fn one(&mut self) -> Expr {
        self.const_base(1)
    }

    // ---------------------------------------------------------------------
    // Arithmetic
    // ---------------------------------------------------------------------

    /// `a + b`. Result is [`Dim::Base`] only if both operands are base.
    pub fn add(&mut self, a: Expr, b: Expr) -> Expr {
        let dim = Self::join(a.dim, b.dim);
        self.push(Op::Add(a.id, b.id), dim)
    }

    /// `a - b`. Result is [`Dim::Base`] only if both operands are base.
    pub fn sub(&mut self, a: Expr, b: Expr) -> Expr {
        let dim = Self::join(a.dim, b.dim);
        self.push(Op::Sub(a.id, b.id), dim)
    }

    /// `a * b`. Result is [`Dim::Base`] only if both operands are base.
    pub fn mul(&mut self, a: Expr, b: Expr) -> Expr {
        let dim = Self::join(a.dim, b.dim);
        self.push(Op::Mul(a.id, b.id), dim)
    }

    /// `-a`. Preserves the operand's dimension.
    pub fn neg(&mut self, a: Expr) -> Expr {
        self.push(Op::Neg(a.id), a.dim)
    }

    /// Explicitly embed a base value into the extension ([`Dim::Ext`]).
    ///
    /// Unreachable from the single-body capture path (mixed base×ext ops
    /// embed implicitly); kept for IR completeness and GPU-side lowering.
    pub fn embed(&mut self, a: Expr) -> Expr {
        self.push(Op::Embed(a.id), Dim::Ext)
    }

    /// Typing join: `(Base, Base) -> Base`; any `Ext` operand -> `Ext`.
    fn join(a: Dim, b: Dim) -> Dim {
        match (a, b) {
            (Dim::Base, Dim::Base) => Dim::Base,
            _ => Dim::Ext,
        }
    }

    // ---------------------------------------------------------------------
    // Emit / finish
    // ---------------------------------------------------------------------

    /// Record `e` as the root for constraint `constraint_idx`.
    ///
    /// `roots` is indexed by `constraint_idx` (grown/filled with sentinel `0`
    /// as needed), so constraints can be captured in any order and a full
    /// per-table program ends up with `roots[c]` = constraint `c`'s value.
    ///
    /// A second write to an index is refused: the first expression stays and
    /// the index is recorded in the program's
    /// [`emit_faults`](ConstraintProgram::emit_faults), which a layout refuses
    /// ([`crate::constraints::builder::check_captured_constraints`]).
    /// Overwriting would keep the second and drop the first silently.
    pub fn emit(&mut self, constraint_idx: usize, e: Expr) {
        if self.roots.len() <= constraint_idx {
            self.roots.resize(constraint_idx + 1, 0);
            self.emitted.resize(constraint_idx + 1, 0);
        }
        self.emitted[constraint_idx] = self.emitted[constraint_idx].saturating_add(1);
        if self.emitted[constraint_idx] == 1 {
            self.roots[constraint_idx] = e.id;
        }
    }

    /// Consume the builder and produce the captured program.
    ///
    /// `num_base` is the number of leading (by `constraint_idx`) constraints
    /// that are base-field ([`Dim::Base`]) rooted, matching
    /// `AIR::num_base_transition_constraints()`.
    pub fn finish(self, num_base: usize) -> ConstraintProgram<F, E> {
        let emit_faults = (self.emitted.iter().enumerate())
            .filter(|&(_, &n)| n != 1)
            .map(|(i, _)| i)
            .collect();
        ConstraintProgram {
            nodes: self.nodes,
            dims: self.dims,
            base_consts: self.base_consts,
            ext_consts: self.ext_consts,
            roots: self.roots,
            num_base,
            emit_faults,
        }
    }
}
