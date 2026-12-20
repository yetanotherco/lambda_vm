//! The LFM straight-line compiler.
//!
//! Pass 1 backfills static multiplicities from the builder's read counters,
//! guarded by the two invariant panics (tripwires — the release-mode
//! admission validator is the gate):
//!   - **panic #1**: an address assigned twice (write-once violated in the
//!     builder itself);
//!   - **panic #2**: the read-count map is not drained after backfill (a
//!     read of an address no instruction writes).
//!
//! Pass 2 emits the per-chip **instruction column groups** — the preprocessed
//! matrices the verifier derives from the program (`SOUNDNESS.md` §1). Layouts
//! live in [`super::layout`].

use crate::tables::types::FE;

use super::builder::{ArenaSchema, LfmProgramSource};
use super::instr::{Addr, BaseOp, ExtOp, Instr};
use super::layout::{self, padded_rows};

/// One chip's instruction column group: a row-major matrix, zero-padded to a
/// power-of-two height (min 4).
#[derive(Debug, Clone)]
pub struct ColumnGroup {
    pub width: usize,
    pub real_rows: usize,
    pub padded_rows: usize,
    /// Row-major, `padded_rows × width`.
    pub data: Vec<FE>,
}

/// Accumulate rows directly in the finished [`ColumnGroup`]'s flat row-major buffer, avoiding a
/// second materialization.
pub(crate) struct ColumnGroupBuilder {
    pub(crate) width: usize,
    /// The ordinal of this builder's first row in the whole group: 0, or a
    /// later slice's start when a program's rows are laid out in slices
    /// ([`compile_parallel`]).
    pub(crate) first: usize,
    pub(crate) real_rows: usize,
    pub(crate) data: Vec<FE>,
}

impl ColumnGroupBuilder {
    fn new(width: usize) -> Self {
        Self::starting_at(width, 0)
    }

    /// A builder whose first row is the group's row `first`.
    fn starting_at(width: usize, first: usize) -> Self {
        ColumnGroupBuilder {
            width,
            first,
            real_rows: 0,
            data: Vec::new(),
        }
    }

    /// The ordinal the next row will take in the whole group. The lean head
    /// binds it into the row as a structural tag, so it has to be read before
    /// [`Self::open_row`].
    fn next_row(&self) -> usize {
        self.first + self.real_rows
    }

    /// Append a zero-filled row, returning its base offset for [`Self::set`].
    fn open_row(&mut self) -> usize {
        let base = self.data.len();
        self.data.resize(base + self.width, FE::zero());
        self.real_rows += 1;
        base
    }

    fn set(&mut self, base: usize, col: usize, v: FE) {
        debug_assert!(
            col < self.width,
            "column {col} outside width {}",
            self.width
        );
        self.data[base + col] = v;
    }

    /// The rows as a group of exactly its real rows, unpadded: a part of a
    /// program's, whose padding no one makes.
    #[cfg(feature = "parallel")]
    pub(crate) fn unpadded(self) -> ColumnGroup {
        ColumnGroup {
            width: self.width,
            real_rows: self.real_rows,
            padded_rows: self.real_rows,
            data: self.data,
        }
    }

    fn finish(mut self) -> ColumnGroup {
        let padded = padded_rows(self.real_rows);
        self.data.resize(padded * self.width, FE::zero());
        ColumnGroup {
            width: self.width,
            real_rows: self.real_rows,
            padded_rows: padded,
            data: self.data,
        }
    }
}

impl ColumnGroup {
    pub fn at(&self, row: usize, col: usize) -> &FE {
        &self.data[row * self.width + col]
    }

    pub fn set(&mut self, row: usize, col: usize, v: FE) {
        self.data[row * self.width + col] = v;
    }
}

/// The program-dependent instruction column groups, in the frozen chip order.
/// (`LFM_RANGE`'s group is program-independent and materialized at commitment
/// time.)
#[derive(Debug, Clone)]
pub struct LfmColumnGroups {
    pub const_: ColumnGroup,
    pub balu: ColumnGroup,
    pub xalu: ColumnGroup,
    pub select: ColumnGroup,
    pub bitdec: ColumnGroup,
    pub lanes: ColumnGroup,
    pub hint: ColumnGroup,
    pub public: ColumnGroup,
    /// `B3L_HEAD`'s instruction group: one row an [`Instr::B3l`]
    /// ([`layout::b3l`]). Empty in every program that has no such row, and
    /// outside the fixed STARK chip set: only the block prover proves it.
    pub b3l: ColumnGroup,
    /// `LEAN_MUX`'s instruction group: one row an [`Instr::Mux`]
    /// ([`layout::mux`]), on the same terms as [`Self::b3l`].
    pub mux: ColumnGroup,
    /// `LEAN_CAP`'s instruction group: one row a node of an
    /// [`Instr::CapTable`] ([`layout::cap`]), tables in program order, on the
    /// same terms as [`Self::b3l`].
    pub cap: ColumnGroup,
    /// `LEAN_CAP_READ`'s instruction group: one row an [`Instr::CapRead`]
    /// ([`layout::cap_read`]), on the same terms as [`Self::b3l`].
    pub cap_read: ColumnGroup,
    /// `B2L_HEAD`'s instruction group: one row an [`Instr::B2l`]
    /// ([`super::blake2b_lean::head`]), on the same terms as [`Self::b3l`].
    pub b2l: ColumnGroup,
}

/// The chips with an instruction group, in [`LfmColumnGroups`]' order.
pub(crate) const NUM_CHIPS: usize = 13;

/// Each chip's index in [`LfmColumnGroups`]' order ([`LfmColumnGroups::as_array`]).
pub(crate) mod chip {
    pub(crate) const CONST: usize = 0;
    pub(crate) const BALU: usize = 1;
    pub(crate) const XALU: usize = 2;
    pub(crate) const SELECT: usize = 3;
    pub(crate) const BITDEC: usize = 4;
    pub(crate) const LANES: usize = 5;
    pub(crate) const HINT: usize = 6;
    pub(crate) const PUBLIC: usize = 7;
    pub(crate) const B3L: usize = 8;
    pub(crate) const MUX: usize = 9;
    pub(crate) const CAP: usize = 10;
    pub(crate) const CAP_READ: usize = 11;
    pub(crate) const B2L: usize = 12;
}

impl LfmColumnGroups {
    /// The groups from an array in their declared order ([`Self::as_array`]).
    #[cfg(feature = "parallel")]
    pub(crate) fn from_array(groups: [ColumnGroup; NUM_CHIPS]) -> Self {
        let [
            const_,
            balu,
            xalu,
            select,
            bitdec,
            lanes,
            hint,
            public,
            b3l,
            mux,
            cap,
            cap_read,
            b2l,
        ] = groups;
        Self {
            const_,
            balu,
            xalu,
            select,
            bitdec,
            lanes,
            hint,
            public,
            b3l,
            mux,
            cap,
            cap_read,
            b2l,
        }
    }

    /// The groups, owned, in their declared order ([`Self::from_array`]'s
    /// inverse).
    #[cfg(feature = "parallel")]
    pub(crate) fn into_array_owned(self) -> [ColumnGroup; NUM_CHIPS] {
        let Self {
            const_,
            balu,
            xalu,
            select,
            bitdec,
            lanes,
            hint,
            public,
            b3l,
            mux,
            cap,
            cap_read,
            b2l,
        } = self;
        [
            const_, balu, xalu, select, bitdec, lanes, hint, public, b3l, mux, cap, cap_read, b2l,
        ]
    }

    /// The groups in their declared order ([`chip`]).
    pub(crate) fn as_array(&self) -> [&ColumnGroup; NUM_CHIPS] {
        [
            &self.const_,
            &self.balu,
            &self.xalu,
            &self.select,
            &self.bitdec,
            &self.lanes,
            &self.hint,
            &self.public,
            &self.b3l,
            &self.mux,
            &self.cap,
            &self.cap_read,
            &self.b2l,
        ]
    }
}

/// The chip `instr` takes rows in ([`chip`]) and how many: one, but a cap
/// table's one a node.
#[cfg(feature = "parallel")]
pub(crate) fn chip_rows_of(instr: &Instr) -> (usize, usize) {
    match instr {
        Instr::Const { .. } => (chip::CONST, 1),
        Instr::BaseAlu { .. } => (chip::BALU, 1),
        Instr::ExtAlu { .. } => (chip::XALU, 1),
        Instr::Select { .. } => (chip::SELECT, 1),
        Instr::BitDec { .. } => (chip::BITDEC, 1),
        Instr::Pack { .. } | Instr::Unpack { .. } => (chip::LANES, 1),
        Instr::Hint { .. } => (chip::HINT, 1),
        Instr::Public { .. } => (chip::PUBLIC, 1),
        Instr::B3l(_) => (chip::B3L, 1),
        Instr::B2l(_) => (chip::B2L, 1),
        Instr::Mux { .. } => (chip::MUX, 1),
        Instr::CapTable(t) => (chip::CAP, t.nodes.len()),
        Instr::CapRead { .. } => (chip::CAP_READ, 1),
    }
}

/// Design B: a paged program's page order (`order[chip][row]` = the emission row placed at `row`,
/// a permutation of the chip's real rows) and, when the executor writes each record straight to
/// its paged row, its inverse. Owned by the program it pages and captured with it for a whole
/// execution: no other compile, prove or verify in the process can change it.
#[derive(Debug)]
pub(crate) struct PageOrder {
    pub(crate) order: Vec<Vec<u32>>,
    pub(crate) inv: Option<Vec<Vec<u32>>>,
}

impl PageOrder {
    /// Every chip's order covers exactly its real rows (and so does its inverse): the executor
    /// writes records at `inv[chip][row]` into slots reserved for the chip's real rows.
    pub(crate) fn assert_covers(&self, groups: &LfmColumnGroups) {
        for (c, g) in groups.as_array().iter().enumerate() {
            assert_eq!(
                self.order[c].len(),
                g.real_rows,
                "the page order of chip {c}"
            );
            if let Some(inv) = &self.inv {
                assert_eq!(
                    inv[c].len(),
                    g.real_rows,
                    "the inverse page order of chip {c}"
                );
            }
        }
    }
}

/// A compiled LFM program: multiplicity-backfilled instructions plus the
/// emitted instruction column groups.
#[derive(Debug)]
pub struct LfmProgram {
    pub instrs: Vec<Instr>,
    pub num_addrs: u64,
    pub arena_schema: ArenaSchema,
    pub public_len: u32,
    pub groups: LfmColumnGroups,
    /// The cluster's version 2 and mapless range reference use the original
    /// greedy cuts for lean tables. The entry point fixes this policy.
    pub(crate) greedy_lean_tail: bool,
    /// The lean tables' tail log when not the format's ([`super::b3l_tables::TAIL_LOG`]): route
    /// 2's level 1 ([`super::levels::level_lean_tail`]). The program's maker fixes it, on both
    /// sides; a proof never carries it.
    pub(crate) lean_tail: Option<u32>,
    /// Design B: the page order its rows were placed by, if it is paged ([`PageOrder`]).
    pub(crate) page: Option<std::sync::Arc<PageOrder>>,
}

impl LfmProgram {
    #[cfg(feature = "parallel")]
    pub(crate) fn with_greedy_lean_tail(mut self, greedy: bool) -> Self {
        self.greedy_lean_tail = greedy;
        self
    }

    /// The program's lean tail log ([`Self::lean_tail`]).
    pub(crate) fn with_lean_tail(mut self, tail: Option<u32>) -> Self {
        self.lean_tail = tail;
        self
    }

    /// The hash socket this program is derived under: `default`, the hasher
    /// its caller names (the levels' socket for a W-LFM level).
    pub fn hasher(&self, default: super::hash::HasherKind) -> super::hash::HasherKind {
        default
    }
}

/// Emission backends. Backend 1 (column groups) is the machine; backend 2 is
/// the future circuit specialization, a stub by design so the option stays an
/// edit instead of a rewrite.
pub trait LfmBackend {
    type Artifacts;
    fn emit(&self, program: &LfmProgram) -> Self::Artifacts;
}

pub struct ColumnGroupBackend;
impl LfmBackend for ColumnGroupBackend {
    type Artifacts = LfmColumnGroups;
    fn emit(&self, program: &LfmProgram) -> LfmColumnGroups {
        program.groups.clone()
    }
}

/// The circuit backend does not exist yet; it panics so nothing can silently
/// depend on it.
pub struct CircuitBackend;
impl LfmBackend for CircuitBackend {
    type Artifacts = ();
    fn emit(&self, _program: &LfmProgram) -> () {
        unimplemented!(
            "LFM circuit backend is a v1+ specialization; only the column-group backend exists"
        )
    }
}

/// Pass 1 for one instruction: each written address's multiplicity, as
/// `take` gives it.
pub(crate) fn backfill(instr: &mut Instr, take_mult: &mut impl FnMut(Addr) -> u64) {
    match instr {
        Instr::Const { out, mult, .. }
        | Instr::BaseAlu { out, mult, .. }
        | Instr::ExtAlu { out, mult, .. }
        | Instr::Hint { out, mult, .. }
        | Instr::Pack { out, mult, .. } => {
            *mult = take_mult(*out);
        }
        Instr::Unpack { outs, mults, .. } => {
            for i in 0..4 {
                mults[i] = take_mult(outs[i]);
            }
        }
        Instr::Select {
            out_l,
            out_r,
            mult_l,
            mult_r,
            ..
        } => {
            *mult_l = take_mult(*out_l);
            *mult_r = take_mult(*out_r);
        }
        Instr::Mux { out, mult, .. } | Instr::CapRead { out, mult, .. } => {
            *mult = take_mult(*out);
        }
        Instr::CapTable(t) => {
            t.handle_mult = take_mult(t.handle);
        }
        Instr::BitDec { bits, halves, .. } => {
            for (addr, mult) in bits.iter_mut() {
                *mult = take_mult(*addr);
            }
            if let Some(hs) = halves {
                for (addr, mult) in hs.iter_mut() {
                    *mult = take_mult(*addr);
                }
            }
        }
        Instr::B3l(k) => {
            for i in 0..layout::b3l::DIGEST_WORDS {
                k.mults[i] = take_mult(k.outs[i]);
            }
            if let Some(rev) = &mut k.rev {
                for i in 0..layout::b3l::DIGEST_WORDS {
                    rev.mults[i] = take_mult(rev.outs[i]);
                }
            }
        }
        Instr::B2l(k) => {
            for i in 0..4 {
                k.mults[i] = take_mult(k.outs[i]);
            }
            if let Some((a, m)) = &mut k.tail {
                *m = take_mult(*a);
            }
            if let Some(rev) = &mut k.rev {
                for i in 0..2 {
                    rev.mults[i] = take_mult(rev.outs[i]);
                }
            }
        }
        Instr::Public { .. } => {}
    }
}

pub fn compile(source: LfmProgramSource) -> LfmProgram {
    let LfmProgramSource {
        mut instrs,
        num_addrs,
        mut read_counts,
        arena_schema,
        public_len,
    } = source;

    // Pass 1: occupancy + multiplicity backfill.
    let mut written = vec![false; num_addrs as usize];
    let take = |addr: Addr, written: &mut Vec<bool>, counts: &mut [u64]| -> u64 {
        let slot = written
            .get_mut(addr.0 as usize)
            .unwrap_or_else(|| panic!("LFM compiler invariant: address {} out of range", addr.0));
        if *slot {
            panic!("LFM compiler invariant: address {} written twice", addr.0);
        }
        *slot = true;
        // Taking (not reading) is what drains the counter, so the emptiness
        // check below still means "every read had a writer".
        core::mem::take(&mut counts[addr.0 as usize])
    };
    {
        let mut take_one = |addr: Addr| take(addr, &mut written, &mut read_counts);
        for instr in &mut instrs {
            backfill(instr, &mut take_one);
        }
    }
    assert!(
        read_counts.iter().all(|&c| c == 0),
        "LFM compiler invariant: read-count map not drained after backfill — reads of never-written addresses: {:?}",
        read_counts
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0)
            .map(|(a, _)| Addr(a as u64))
            .collect::<Vec<_>>()
    );

    // Both are dead from here on and together outweigh the groups being built.
    // Dropping them explicitly keeps the emitter's peak off the sum of the two
    // materializations — the scope would otherwise hold them to the end.
    drop(read_counts);
    drop(written);

    let groups = emit_column_groups(&instrs, public_len);

    LfmProgram {
        greedy_lean_tail: false,
        lean_tail: None,
        page: None,
        instrs,
        num_addrs,
        arena_schema,
        public_len,
        groups,
    }
}

/// A level-1 walk's census marks: (instruction position, scope label, enter).
pub(crate) type CensusMarks = Vec<(usize, &'static str, bool)>;

#[cfg(feature = "parallel")]
std::thread_local! {
    /// PoC (design B piece 5): the census marks the next parallel compile on this thread pages
    /// its rows by (the page order derived from them).
    static PAGED_JOIN: std::cell::RefCell<Option<CensusMarks>> =
        const { std::cell::RefCell::new(None) };
}

/// Layout v3's cuts, made beside the emission ([`super::designb_host::with_v3_cuts`]).
#[cfg(feature = "parallel")]
type CutsRx = std::sync::mpsc::Receiver<Result<paging::V3Cuts, String>>;

#[cfg(feature = "parallel")]
std::thread_local! {
    /// Layout v3: where the next parallel compile on this thread receives the cuts it pages level 1
    /// by (beside the census marks; [`super::designb_host::V3Cuts`]).
    static PAGED_CUTS: std::cell::RefCell<Option<CutsRx>> = const { std::cell::RefCell::new(None) };
}

/// Layout v3: the next [`compile_parallel_beside`] on this thread pages level 1 by the cuts `rx`
/// delivers (none: `None`, its old cuts dropped).
#[cfg(all(feature = "parallel", feature = "designb-v3"))]
pub(crate) fn set_paged_cuts(rx: Option<CutsRx>) {
    PAGED_CUTS.with(|p| *p.borrow_mut() = rx);
}

std::thread_local! {
    static SPLIT_NOTE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// PoC: the next [`compile_parallel_beside`] on this thread prints its split (level 1's).
pub(crate) fn note_split() {
    SPLIT_NOTE.with(|n| n.set(true));
}

/// PoC: the next [`compile_parallel_beside`] on this thread pages level 1: the page order derived
/// from these census marks beside its row pass, and its join in that order.
pub(crate) fn set_paged_marks(marks: Vec<(usize, &'static str, bool)>) {
    #[cfg(feature = "parallel")]
    PAGED_JOIN.with(|p| *p.borrow_mut() = Some(marks));
    #[cfg(not(feature = "parallel"))]
    let _ = marks;
}

/// Level 1's paging (design B): the host's schedule, under every build that pages. A BLAKE2b-320
/// build pages nothing (no leaf hands its census marks on), so its stand-in derives no order.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
pub(super) use super::designb_host as paging;
#[cfg(all(feature = "parallel", feature = "blake2b-320"))]
pub(super) mod paging {
    use super::{Instr, NUM_CHIPS};
    pub(super) type V3Cuts = ();
    /// Who pages a program: nobody here.
    pub(in crate::lfm) enum PagedBy {
        Prover,
        Verifier,
    }
    pub(in crate::lfm) fn with_v3_cuts<R>(
        _: &super::super::whir_block::WhirBlockPlan,
        _: PagedBy,
        f: impl FnOnce() -> R,
    ) -> R {
        f()
    }
    type Marks = [(usize, &'static str, bool)];
    pub(super) fn order_fast_full(
        _: &[Instr],
        _: &Marks,
        _: u64,
        _: Option<V3Cuts>,
    ) -> Result<(Vec<Vec<u32>>, Vec<(usize, usize)>, Vec<[u32; NUM_CHIPS]>), String> {
        Err("level-1 paging is off under blake2b-320".into())
    }
    pub(super) fn order_fast(
        _: &[Instr],
        _: &Marks,
        _: u64,
        _: Option<V3Cuts>,
    ) -> Result<Vec<Vec<u32>>, String> {
        Err("level-1 paging is off under blake2b-320".into())
    }
    pub(super) fn inverse(_: &[Vec<u32>]) -> Vec<Vec<u32>> {
        unreachable!("no page order under blake2b-320")
    }
}

/// Lever (a): the rows emitted over slices of whole leaves, each row written straight to its
/// page position (`inv[c][emission row]`): no join. `seg_rows` = each leaf's rows per chip.
#[cfg(feature = "parallel")]
fn rows_paged(
    instrs: &[Instr],
    order: &[Vec<u32>],
    leaves: &[(usize, usize)],
    seg_rows: &[[u32; NUM_CHIPS]],
    inv: &[Vec<u32>],
) -> Vec<ColumnGroup> {
    use rayon::prelude::*;
    const SLICE: usize = 1 << 16;
    let mut cuts: Vec<(usize, usize, [u32; NUM_CHIPS])> = Vec::new();
    let mut at = [0u32; NUM_CHIPS];
    let (mut lo, mut start, mut n) = (0usize, at, 0usize);
    for (i, (&(a, b), r)) in leaves.iter().zip(seg_rows).enumerate() {
        n += b - a;
        for c in 0..NUM_CHIPS {
            at[c] += r[c];
        }
        if n >= SLICE || i + 1 == leaves.len() {
            cuts.push((lo, i + 1, start));
            (lo, start, n) = (i + 1, at, 0);
        }
    }
    for c in 0..NUM_CHIPS {
        assert_eq!(
            at[c] as usize,
            order[c].len(),
            "leaf rows of chip {c} vs the order"
        );
    }
    let widths: Vec<usize> = emit_rows(&[], 0, 0)
        .into_array()
        .iter()
        .map(|g| g.width)
        .collect();
    let mut outs: Vec<Vec<FE>> = (0..NUM_CHIPS)
        .map(|c| vec![FE::zero(); padded_rows(order[c].len()) * widths[c]])
        .collect();
    let ptrs: Vec<usize> = outs.iter_mut().map(|o| o.as_mut_ptr() as usize).collect();
    cuts.par_iter().for_each(|&(l0, l1, st)| {
        let (i0, i1) = (leaves[l0].0, leaves[l1 - 1].1);
        let g = emit_rows(
            &instrs[i0..i1],
            st[chip::B3L] as usize,
            st[chip::B2L] as usize,
        )
        .into_array();
        for c in 0..NUM_CHIPS {
            let (w, r) = (widths[c], g[c].real_rows);
            let want: u32 = seg_rows[l0..l1].iter().map(|x| x[c]).sum();
            assert_eq!(r, want as usize, "slice rows of chip {c}");
            if w == 0 {
                continue;
            }
            let base = st[c] as usize;
            let out = ptrs[c] as *mut FE;
            let src = g[c].data.as_ptr();
            for k in 0..r {
                let dst = inv[c][base + k] as usize;
                // SAFETY: `inv[c]` is a permutation of the chip's real rows, so each slice writes
                // its own rows of `outs[c]`, inside its real part.
                unsafe { std::ptr::copy_nonoverlapping(src.add(k * w), out.add(dst * w), w) };
            }
        }
    });
    outs.into_iter()
        .zip(order)
        .zip(widths)
        .map(|((data, o), width)| ColumnGroup {
            width,
            real_rows: o.len(),
            padded_rows: padded_rows(o.len()),
            data,
        })
        .collect()
}

#[cfg(feature = "parallel")]
/// [`join_slices`] with the real rows placed by `order` (row `i` takes emission row `order[i]`):
/// the same one copy of each cell, read through the order.
fn join_slices_paged(slices: Vec<ColumnGroupBuilder>, order: &[u32]) -> ColumnGroup {
    use rayon::prelude::*;
    let width = slices[0].width;
    let real_rows: usize = slices.iter().map(|b| b.real_rows).sum();
    if width == 0 || order.len() != real_rows {
        return join_slices(slices);
    }
    let padded = padded_rows(real_rows);
    // Row ends of the slices: one lookup a row, then the row copied whole.
    let ends: Vec<usize> = slices
        .iter()
        .scan(0usize, |at, b| {
            *at += b.real_rows;
            Some(*at)
        })
        .collect();
    let mut data = vec![FE::zero(); padded * width];
    data[..real_rows * width]
        .par_chunks_mut(width * 256)
        .enumerate()
        .for_each(|(chunk, out)| {
            for (j, row) in out.chunks_exact_mut(width).enumerate() {
                let src = order[chunk * 256 + j] as usize;
                let k = ends.partition_point(|&end| end <= src);
                let b = &slices[k];
                let local = src + b.real_rows - ends[k];
                row.copy_from_slice(&b.data[local * width..(local + 1) * width]);
            }
        });
    ColumnGroup {
        width,
        real_rows,
        padded_rows: padded,
        data,
    }
}

/// One chip's slices joined into its group, padded: each cell copied once, in
/// parallel, into the group's one buffer.
#[cfg(feature = "parallel")]
fn join_slices(slices: Vec<ColumnGroupBuilder>) -> ColumnGroup {
    use rayon::prelude::*;
    let width = slices[0].width;
    let real_rows: usize = slices.iter().map(|b| b.real_rows).sum();
    let padded = padded_rows(real_rows);
    let ends: Vec<usize> = slices
        .iter()
        .scan(0usize, |at, b| {
            *at += b.data.len();
            Some(*at)
        })
        .collect();
    let mut data = Vec::new();
    (0..padded * width)
        .into_par_iter()
        .with_min_len(1 << 14)
        .map(|i| {
            let k = ends.partition_point(|&end| end <= i);
            match slices.get(k) {
                Some(b) => b.data[i + b.data.len() - ends[k]],
                None => FE::zero(),
            }
        })
        .collect_into_vec(&mut data);
    ColumnGroup {
        width,
        real_rows,
        padded_rows: padded,
        data,
    }
}

/// Compile slices in parallel, preserving serial row order for admitted programs. The admission
/// validator checks writes and reads after assembly.
#[cfg(feature = "parallel")]
pub fn compile_parallel(source: LfmProgramSource) -> LfmProgram {
    compile_parallel_sliced(source, 1 << 20)
}

std::thread_local! {
    /// The last parallel compile's split on this thread ([`take_compile_split`]).
    static LAST_COMPILE_SPLIT: std::cell::Cell<Option<[f64; 3]>> =
        const { std::cell::Cell::new(None) };
}

/// Take and clear the thread's latest parallel compilation timings for backfill, slice emission and
/// join.
pub fn take_compile_split() -> Option<[f64; 3]> {
    LAST_COMPILE_SPLIT.with(std::cell::Cell::take)
}

/// [`compile_parallel`] at `slice` instructions a slice.
#[cfg(feature = "parallel")]
pub(crate) fn compile_parallel_sliced(source: LfmProgramSource, slice: usize) -> LfmProgram {
    compile_parallel_beside(source, slice, None::<fn(&[Instr], u64)>).0
}

/// [`compile_parallel`] with `beside` run on a thread of its own over the instructions and the
/// address count once the first pass has written the multiplicities (the last write to the
/// instructions), beside the rows and the join: the same program, and what `beside` returned.
#[cfg(feature = "parallel")]
pub(crate) fn compile_parallel_beside<T: Send>(
    source: LfmProgramSource,
    slice: usize,
    beside: Option<impl FnOnce(&[Instr], u64) -> T + Send>,
) -> (LfmProgram, Option<T>) {
    use rayon::prelude::*;
    let t = std::time::Instant::now();
    let LfmProgramSource {
        mut instrs,
        num_addrs,
        read_counts,
        arena_schema,
        public_len,
    } = source;
    let slice = slice.max(1);
    // Pass 1: each written address's multiplicity is its read count.
    instrs.par_chunks_mut(slice).for_each(|chunk| {
        let mut count = |addr: Addr| read_counts.get(addr.0 as usize).copied().unwrap_or(0);
        for instr in chunk {
            backfill(instr, &mut count);
        }
    });
    drop(read_counts);
    let multiplicities = t.elapsed().as_secs_f64();
    let paged_marks = PAGED_JOIN.with(|p| p.borrow_mut().take());
    let paged_cuts = PAGED_CUTS.with(|p| p.borrow_mut().take());
    let note = SPLIT_NOTE.with(|n| n.replace(false));
    let (groups, beside, page) = std::thread::scope(|scope| {
        let instrs = &instrs;
        let beside = beside.map(|f| scope.spawn(move || f(instrs, num_addrs)));
        // Lever (a): the schedule first, then the rows written straight to their page positions.
        let (paged_marks, pre) = match paged_marks {
            Some(marks) => {
                let t = std::time::Instant::now();
                // Layout v3: the cuts made beside the emission (waited for here). A page order made
                // without them is not the one the verifier derives: refused, no file written.
                let v3 = paged_cuts.is_some();
                let cuts = paged_cuts.map(|rx| match rx.recv() {
                    Ok(Ok(cuts)) => cuts,
                    Ok(Err(e)) => {
                        panic!("layout v3 (the closed program of a one-card file): no cuts ({e}): refused")
                    }
                    Err(_) => {
                        panic!(
                            "layout v3 (the closed program of a one-card file): the cut thread stopped: refused"
                        )
                    }
                });
                match paging::order_fast_full(instrs, &marks, num_addrs, cuts) {
                    Ok(made) => {
                        eprintln!(
                            "PAGED L1: schedule + order {:.3}s before the row pass",
                            t.elapsed().as_secs_f64()
                        );
                        (None, Some(made))
                    }
                    Err(e) if v3 => {
                        panic!(
                            "layout v3 (the closed program of a one-card file): no page order ({e}): refused"
                        )
                    }
                    Err(e) => {
                        eprintln!("PAGED L1: no order ({e}): emission order kept");
                        (None, None)
                    }
                }
            }
            other => (other, None),
        };
        if let Some((order, leaves, seg_rows)) = pre {
            let t = std::time::Instant::now();
            // Checked: every chip's order is a permutation (the scatter below and the
            // executor's record writes rely on it).
            let inv = paging::inverse(&order);
            let inv_secs = t.elapsed().as_secs_f64();
            let joined = rows_paged(instrs, &order, &leaves, &seg_rows, &inv);
            let rows = t.elapsed().as_secs_f64();
            std::thread::spawn(move || drop((leaves, seg_rows)));
            let page = PageOrder {
                order,
                inv: Some(inv),
            };
            let groups = GroupBuilders::groups_from(joined);
            if note {
                eprintln!(
                    "PAGED L1 SPLIT: pass1 {multiplicities:.3}s inverse {inv_secs:.3}s rows straight to pages {rows:.3}s (lever a)"
                );
            }
            LAST_COMPILE_SPLIT.with(|c| c.set(Some([multiplicities, rows, 0.0])));
            let t_b = std::time::Instant::now();
            let beside = beside.map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            });
            if note {
                eprintln!(
                    "PAGED L1 SPLIT: beside waited {:.3}s after the rows",
                    t_b.elapsed().as_secs_f64()
                );
            }
            return (groups, beside, Some(page));
        }
        let order_job = paged_marks.map(|marks| {
            scope.spawn(move || {
                let t = std::time::Instant::now();
                let order = paging::order_fast(instrs, &marks, num_addrs, None);
                (order, t.elapsed().as_secs_f64())
            })
        });
        let t = std::time::Instant::now();
        // Pass 2: each slice's rows from where its ordinal-bound group starts.
        let counts: Vec<(usize, usize)> = instrs
            .par_chunks(slice)
            .map(|c| {
                let b3 = c.iter().filter(|i| matches!(i, Instr::B3l(_))).count();
                let b2 = c.iter().filter(|i| matches!(i, Instr::B2l(_))).count();
                (b3, b2)
            })
            .collect();
        let mut at = (0usize, 0usize);
        let starts: Vec<(usize, usize)> = counts
            .iter()
            .map(|&(b3, b2)| {
                let start = at;
                at.0 += b3;
                at.1 += b2;
                start
            })
            .collect();
        let mut parts: Vec<[ColumnGroupBuilder; NUM_CHIPS]> = instrs
            .par_chunks(slice)
            .zip(starts.par_iter())
            .map(|(c, &(b3, b2))| emit_rows(c, b3, b2).into_array())
            .collect();
        if parts.is_empty() {
            parts.push(emit_rows(&[], 0, 0).into_array());
        }
        let rows = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        // Chip by chip, the slices' rows in order, padded: each cell copied once,
        // in parallel, into the group's one buffer.
        let mut by_chip: Vec<Vec<ColumnGroupBuilder>> =
            (0..NUM_CHIPS).map(|_| Vec::new()).collect();
        for part in parts {
            for (chip, builder) in part.into_iter().enumerate() {
                by_chip[chip].push(builder);
            }
        }
        let paged = order_job.and_then(|h| {
            let t = std::time::Instant::now();
            let (order, secs) = h
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            eprintln!(
                "PAGED L1: schedule + order {secs:.3}s beside the row pass (waited {:.3}s)",
                t.elapsed().as_secs_f64()
            );
            match order {
                Ok(order) => Some(order),
                Err(e) => {
                    eprintln!("PAGED L1: no order ({e}): emission order kept");
                    None
                }
            }
        });
        let t_join = std::time::Instant::now();
        let join_all = || -> Vec<ColumnGroup> {
            by_chip
                .into_iter()
                .enumerate()
                .map(|(c, slices)| match &paged {
                    Some(order) => join_slices_paged(slices, &order[c]),
                    None => join_slices(slices),
                })
                .collect()
        };
        // Lever (b): the inverse order made beside the join, for the executor's record rows.
        let (joined, inv) = match &paged {
            Some(order) => {
                let (j, inv) = rayon::join(join_all, || paging::inverse(order));
                (j, Some(inv))
            }
            None => (join_all(), None),
        };
        let join_secs = t_join.elapsed().as_secs_f64();
        let page = paged.map(|order| PageOrder { order, inv });
        let groups = GroupBuilders::groups_from(joined);
        if note {
            eprintln!(
                "PAGED L1 SPLIT: pass1 {multiplicities:.3}s rows {rows:.3}s join {join_secs:.3}s ({}) total {:.3}s",
                if page.is_some() { "paged" } else { "emission" },
                t.elapsed().as_secs_f64() + rows
            );
        }
        LAST_COMPILE_SPLIT.with(|c| c.set(Some([multiplicities, rows, t.elapsed().as_secs_f64()])));
        let t_b = std::time::Instant::now();
        let beside = beside.map(|h| {
            h.join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        });
        if note {
            eprintln!(
                "PAGED L1 SPLIT: beside waited {:.3}s after the join",
                t_b.elapsed().as_secs_f64()
            );
        }
        (groups, beside, page)
    });
    if let Some(page) = &page {
        page.assert_covers(&groups);
    }
    (
        LfmProgram {
            greedy_lean_tail: false,
            lean_tail: None,
            page: page.map(std::sync::Arc::new),
            instrs,
            num_addrs,
            arena_schema,
            public_len,
            groups,
        },
        beside,
    )
}

fn fe(v: u64) -> FE {
    FE::from(v)
}

/// Every chip's rows of one slice of a program, unfinished: what pass 2 lays
/// out, slice by slice when [`compile_parallel`] cuts the program.
pub(crate) struct GroupBuilders {
    const_: ColumnGroupBuilder,
    balu: ColumnGroupBuilder,
    xalu: ColumnGroupBuilder,
    select: ColumnGroupBuilder,
    bitdec: ColumnGroupBuilder,
    lanes: ColumnGroupBuilder,
    hint: ColumnGroupBuilder,
    public: ColumnGroupBuilder,
    b3l: ColumnGroupBuilder,
    mux: ColumnGroupBuilder,
    cap: ColumnGroupBuilder,
    cap_read: ColumnGroupBuilder,
    b2l: ColumnGroupBuilder,
}

impl GroupBuilders {
    /// The chips' builders in [`LfmColumnGroups`]' order.
    pub(crate) fn into_array(self) -> [ColumnGroupBuilder; NUM_CHIPS] {
        [
            self.const_,
            self.balu,
            self.xalu,
            self.select,
            self.bitdec,
            self.lanes,
            self.hint,
            self.public,
            self.b3l,
            self.mux,
            self.cap,
            self.cap_read,
            self.b2l,
        ]
    }

    /// The finished groups in [`Self::into_array`]'s order.
    #[cfg(feature = "parallel")]
    fn groups_from(groups: Vec<ColumnGroup>) -> LfmColumnGroups {
        let mut groups = groups.into_iter();
        let mut next = || groups.next().expect("every chip's group");
        LfmColumnGroups {
            const_: next(),
            balu: next(),
            xalu: next(),
            select: next(),
            bitdec: next(),
            lanes: next(),
            hint: next(),
            public: next(),
            b3l: next(),
            mux: next(),
            cap: next(),
            cap_read: next(),
            b2l: next(),
        }
    }

    pub(crate) fn finish(self) -> LfmColumnGroups {
        LfmColumnGroups {
            const_: self.const_.finish(),
            balu: self.balu.finish(),
            xalu: self.xalu.finish(),
            select: self.select.finish(),
            bitdec: self.bitdec.finish(),
            lanes: self.lanes.finish(),
            hint: self.hint.finish(),
            public: self.public.finish(),
            b3l: self.b3l.finish(),
            mux: self.mux.finish(),
            cap: self.cap.finish(),
            cap_read: self.cap_read.finish(),
            b2l: self.b2l.finish(),
        }
    }
}

/// Pass 2: partition instructions per chip (program order preserved) and lay
/// out each chip's instruction fields per [`super::layout`].
fn emit_column_groups(instrs: &[Instr], _public_len: u32) -> LfmColumnGroups {
    emit_rows(instrs, 0, 0).finish()
}

/// Pass 2 over a slice of a program whose lean head rows start at the group's
/// row `b3l_first` and whose `B2L_HEAD` rows start at `b2l_first` (the groups whose rows bind
/// their ordinal).
pub(crate) fn emit_rows(instrs: &[Instr], b3l_first: usize, b2l_first: usize) -> GroupBuilders {
    let mut groups = GroupBuilders::new(b3l_first, b2l_first);
    emit_rows_into(&mut groups, instrs);
    groups
}

impl GroupBuilders {
    /// Every chip's builder, empty, the lean heads' rows from `b3l_first`.
    pub(crate) fn new(b3l_first: usize, b2l_first: usize) -> Self {
        GroupBuilders {
            const_: ColumnGroupBuilder::new(layout::const_::PREP_WIDTH),
            balu: ColumnGroupBuilder::new(layout::balu::PREP_WIDTH),
            xalu: ColumnGroupBuilder::new(layout::xalu::PREP_WIDTH),
            select: ColumnGroupBuilder::new(layout::select::PREP_WIDTH),
            bitdec: ColumnGroupBuilder::new(layout::bitdec::PREP_WIDTH),
            lanes: ColumnGroupBuilder::new(layout::lanes::PREP_WIDTH),
            hint: ColumnGroupBuilder::new(layout::hint::PREP_WIDTH),
            public: ColumnGroupBuilder::new(layout::public::PREP_WIDTH),
            b3l: ColumnGroupBuilder::starting_at(layout::b3l::PREP_WIDTH, b3l_first),
            mux: ColumnGroupBuilder::new(layout::mux::PREP_WIDTH),
            cap: ColumnGroupBuilder::new(layout::cap::PREP_WIDTH),
            cap_read: ColumnGroupBuilder::new(layout::cap_read::PREP_WIDTH),
            b2l: ColumnGroupBuilder::starting_at(super::blake2b_lean::head::PREP_WIDTH, b2l_first),
        }
    }

    fn all_mut(&mut self) -> [&mut ColumnGroupBuilder; NUM_CHIPS] {
        [
            &mut self.const_,
            &mut self.balu,
            &mut self.xalu,
            &mut self.select,
            &mut self.bitdec,
            &mut self.lanes,
            &mut self.hint,
            &mut self.public,
            &mut self.b3l,
            &mut self.mux,
            &mut self.cap,
            &mut self.cap_read,
            &mut self.b2l,
        ]
    }

    /// The rows made so far as unpadded groups, their buffers moved out;
    /// the builders left empty (for [`Self::restore`]).
    #[cfg(feature = "parallel")]
    pub(crate) fn take_groups(&mut self) -> LfmColumnGroups {
        LfmColumnGroups::from_array(self.all_mut().map(|b| {
            let real_rows = std::mem::take(&mut b.real_rows);
            ColumnGroup {
                width: b.width,
                real_rows,
                padded_rows: real_rows,
                data: std::mem::take(&mut b.data),
            }
        }))
    }

    /// The builders made empty again, keeping `groups`' buffers (taken by
    /// [`Self::take_groups`]) for their capacity, the lean heads' rows from
    /// `b3l_first`.
    #[cfg(feature = "parallel")]
    pub(crate) fn restore(&mut self, groups: LfmColumnGroups, b3l_first: usize, b2l_first: usize) {
        let LfmColumnGroups {
            const_,
            balu,
            xalu,
            select,
            bitdec,
            lanes,
            hint,
            public,
            b3l,
            mux,
            cap,
            cap_read,
            b2l,
        } = groups;
        let given = [
            const_, balu, xalu, select, bitdec, lanes, hint, public, b3l, mux, cap, cap_read, b2l,
        ];
        for (b, g) in self.all_mut().into_iter().zip(given) {
            b.data = g.data;
            b.data.clear();
            b.real_rows = 0;
        }
        self.b3l.first = b3l_first;
        self.b2l.first = b2l_first;
    }
}

/// [`emit_rows`] onto `groups`, after the rows they hold.
pub(crate) fn emit_rows_into(groups: &mut GroupBuilders, instrs: &[Instr]) {
    let GroupBuilders {
        const_,
        balu,
        xalu,
        select,
        bitdec,
        lanes,
        hint,
        public,
        b3l,
        mux,
        cap,
        cap_read,
        b2l,
    } = groups;

    for instr in instrs {
        match instr {
            Instr::Const { out, value, mult } => {
                use layout::const_ as c;
                let r = const_.open_row();
                const_.set(r, c::ADDR, fe(out.0));
                for (i, v) in value.iter().enumerate() {
                    const_.set(r, c::V0 + i, *v);
                }
                const_.set(r, c::MULT, fe(*mult));
            }
            Instr::BaseAlu {
                op,
                out,
                a,
                b,
                c,
                mult,
            } => {
                use layout::balu as l;
                let r = balu.open_row();
                balu.set(r, l::A_ADDR, fe(a.0));
                balu.set(r, l::B_ADDR, fe(b.0));
                balu.set(r, l::C_ADDR, fe(c.0));
                balu.set(r, l::OUT_ADDR, fe(out.0));
                let sel = match op {
                    BaseOp::Add => l::SEL_ADD,
                    BaseOp::Sub => l::SEL_SUB,
                    BaseOp::Mul => l::SEL_MUL,
                    BaseOp::Div => l::SEL_DIV,
                    BaseOp::MulAdd => l::SEL_MULADD,
                };
                balu.set(r, sel, FE::one());
                balu.set(r, l::MULT, fe(*mult));
            }
            Instr::ExtAlu {
                op,
                out,
                a,
                b,
                c,
                mult,
            } => {
                use layout::xalu as l;
                let r = xalu.open_row();
                xalu.set(r, l::A_ADDR, fe(a.0));
                xalu.set(r, l::B_ADDR, fe(b.0));
                xalu.set(r, l::C_ADDR, fe(c.0));
                xalu.set(r, l::OUT_ADDR, fe(out.0));
                let sel = match op {
                    ExtOp::Add => l::SEL_ADD,
                    ExtOp::Sub => l::SEL_SUB,
                    ExtOp::Mul => l::SEL_MUL,
                    ExtOp::Div => l::SEL_DIV,
                    ExtOp::MulAdd => l::SEL_MULADD,
                    ExtOp::MulBase => l::SEL_MULBASE,
                };
                xalu.set(r, sel, FE::one());
                xalu.set(r, l::MULT, fe(*mult));
            }
            Instr::Select {
                bit,
                out_l,
                out_r,
                in_l,
                in_r,
                mult_l,
                mult_r,
            } => {
                use layout::select as l;
                let r = select.open_row();
                select.set(r, l::BIT_ADDR, fe(bit.0));
                select.set(r, l::INL_ADDR, fe(in_l.0));
                select.set(r, l::INR_ADDR, fe(in_r.0));
                select.set(r, l::OUTL_ADDR, fe(out_l.0));
                select.set(r, l::OUTR_ADDR, fe(out_r.0));
                select.set(r, l::MULT_L, fe(*mult_l));
                select.set(r, l::MULT_R, fe(*mult_r));
                select.set(r, l::IS_REAL, FE::one());
            }
            Instr::BitDec {
                input,
                bits,
                halves,
            } => {
                use layout::bitdec as l;
                let r = bitdec.open_row();
                bitdec.set(r, l::IN_ADDR, fe(input.0));
                bitdec.set(r, l::IS_REAL, FE::one());
                for (i, (addr, mult)) in bits.iter().enumerate() {
                    bitdec.set(r, l::bit_addr(i), fe(addr.0));
                    bitdec.set(r, l::bit_mult(i), fe(*mult));
                }
                if let Some([h0, h1]) = halves {
                    bitdec.set(r, l::HALF0_ADDR, fe(h0.0.0));
                    bitdec.set(r, l::HALF0_MULT, fe(h0.1));
                    bitdec.set(r, l::HALF1_ADDR, fe(h1.0.0));
                    bitdec.set(r, l::HALF1_MULT, fe(h1.1));
                }
            }
            Instr::Mux {
                bit,
                out,
                in_l,
                in_r,
                mult,
            } => {
                use layout::mux as l;
                let r = mux.open_row();
                mux.set(r, l::BIT_ADDR, fe(bit.0));
                mux.set(r, l::INL_ADDR, fe(in_l.0));
                mux.set(r, l::INR_ADDR, fe(in_r.0));
                mux.set(r, l::OUT_ADDR, fe(out.0));
                mux.set(r, l::MULT, fe(*mult));
                mux.set(r, l::IS_REAL, FE::one());
            }
            Instr::CapTable(t) => {
                use layout::cap as l;
                for (i, node) in t.nodes.iter().enumerate() {
                    let r = cap.open_row();
                    cap.set(r, l::TAG, fe(u64::from(t.tag)));
                    cap.set(r, l::INDEX, fe(i as u64));
                    cap.set(r, l::NODE_ADDR, fe(node.0));
                    if i == 0 {
                        cap.set(r, l::H_ADDR, fe(t.handle.0));
                        cap.set(r, l::H_MULT, fe(t.handle_mult));
                    }
                    cap.set(r, l::IS_REAL, FE::one());
                }
            }
            Instr::CapRead {
                handle,
                index,
                out,
                mult,
            } => {
                use layout::cap_read as l;
                let r = cap_read.open_row();
                cap_read.set(r, l::HANDLE_ADDR, fe(handle.0));
                cap_read.set(r, l::INDEX_ADDR, fe(index.0));
                cap_read.set(r, l::OUT_ADDR, fe(out.0));
                cap_read.set(r, l::MULT, fe(*mult));
                cap_read.set(r, l::IS_REAL, FE::one());
            }
            Instr::B3l(op) => {
                use super::instr::{B3lBlock, B3lCv};
                use layout::b3l as l;
                // The tag is the row ordinal + 1, so uniqueness is structural
                // and the prover has no say (it is preprocessed data).
                let tag = l::tag_for_row(b3l.next_row());
                let r = b3l.open_row();
                b3l.set(r, l::MU, FE::one());
                b3l.set(r, l::TAG, fe(tag));
                match &op.cv {
                    B3lCv::Iv => b3l.set(r, l::IVF, FE::one()),
                    B3lCv::Words(w) => {
                        for (j, a) in w.iter().enumerate() {
                            b3l.set(r, l::haddr(j), fe(a.0));
                        }
                    }
                }
                match &op.block {
                    B3lBlock::Lanes(w) => {
                        b3l.set(r, l::MLANES, FE::one());
                        for (j, a) in w.iter().enumerate() {
                            b3l.set(r, l::maddr(j), fe(a.0));
                        }
                    }
                    B3lBlock::Felts(w) => {
                        b3l.set(r, l::MFELTS, FE::one());
                        for (j, a) in w.iter().enumerate() {
                            b3l.set(r, l::maddr(j), fe(a.0));
                        }
                    }
                }
                b3l.set(r, l::BLEN, fe(u64::from(op.block_len)));
                b3l.set(r, l::FLAGS, fe(u64::from(op.flags)));
                for j in 0..l::DIGEST_WORDS {
                    b3l.set(r, l::oaddr(j), fe(op.outs[j].0));
                    b3l.set(r, l::ocnt(j), fe(op.mults[j]));
                }
                if let Some(rev) = &op.rev {
                    for j in 0..l::DIGEST_WORDS {
                        b3l.set(r, l::raddr(j), fe(rev.outs[j].0));
                        b3l.set(r, l::rcnt(j), fe(rev.mults[j]));
                    }
                }
            }
            Instr::B2l(op) => {
                use super::blake2b_lean::head as l;
                use super::instr::{B2lCv, B2lHalf};
                // The tag is the row ordinal + 1, as B3L's: uniqueness is structural and the
                // round rows' preprocessed cells follow from the row number alone.
                let tag = layout::b3l::tag_for_row(b2l.next_row());
                let r = b2l.open_row();
                b2l.set(r, l::MU, FE::one());
                b2l.set(r, l::TAG, fe(tag));
                match &op.cv {
                    B2lCv::Iv => b2l.set(r, l::IVF, FE::one()),
                    B2lCv::Words(w) => {
                        for (j, a) in w.iter().enumerate() {
                            b2l.set(r, l::HADDR + j, fe(a.0));
                        }
                    }
                }
                for (k, half) in op.halves.iter().enumerate() {
                    let (flag, words): (usize, &[super::instr::Addr]) = match half {
                        B2lHalf::Lanes(w) => (l::LANES + k, w),
                        B2lHalf::Felts(w) => (l::FELTS + k, w),
                    };
                    b2l.set(r, flag, FE::one());
                    for (j, a) in words.iter().enumerate() {
                        b2l.set(r, l::MADDR + 4 * k + j, fe(a.0));
                    }
                }
                match op.ctr {
                    // The immediate mode: `v12 = IV[4] ⊕ t` is the program's.
                    None => {
                        let v12 = executor::blake2::IV[4] ^ op.t;
                        b2l.set(r, l::V12, fe(v12 & 0xFFFF_FFFF));
                        b2l.set(r, l::V12 + 1, fe(v12 >> 32));
                    }
                    // The data-counter mode: the word's count plus the transition `t`;
                    // `V12` stays zero.
                    Some(word) => {
                        b2l.set(r, l::CTR, FE::one());
                        b2l.set(r, l::CADDR, fe(word.0));
                        b2l.set(r, l::DT, fe(op.t));
                    }
                }
                b2l.set(r, l::FINAL, fe(u64::from(op.last)));
                for j in 0..4 {
                    b2l.set(r, l::OADDR + j, fe(op.outs[j].0));
                    b2l.set(r, l::OCNT + j, fe(op.mults[j]));
                }
                if let Some((a, m)) = op.tail {
                    b2l.set(r, l::TADDR, fe(a.0));
                    b2l.set(r, l::TCNT, fe(m));
                }
                if let Some(rev) = &op.rev {
                    for j in 0..2 {
                        b2l.set(r, l::RADDR + j, fe(rev.outs[j].0));
                        b2l.set(r, l::RCNT + j, fe(rev.mults[j]));
                    }
                }
            }
            Instr::Hint { out, mult, .. } => {
                use layout::hint as l;
                let r = hint.open_row();
                hint.set(r, l::OUT_ADDR, fe(out.0));
                hint.set(r, l::MULT, fe(*mult));
            }
            Instr::Pack {
                lanes: ls,
                out,
                mult,
            } => {
                use layout::lanes as l;
                let r = lanes.open_row();
                lanes.set(r, l::WORD_ADDR, fe(out.0));
                for (i, lane) in ls.iter().enumerate() {
                    lanes.set(r, l::LANE_ADDR0 + i, fe(lane.0));
                }
                lanes.set(r, l::MODE_PACK, FE::one());
                lanes.set(r, l::WORD_MULT, fe(*mult));
            }
            Instr::Unpack { input, outs, mults } => {
                use layout::lanes as l;
                let r = lanes.open_row();
                lanes.set(r, l::WORD_ADDR, fe(input.0));
                for i in 0..4 {
                    lanes.set(r, l::LANE_ADDR0 + i, fe(outs[i].0));
                    lanes.set(r, l::LANE_MULT0 + i, fe(mults[i]));
                }
                lanes.set(r, l::MODE_UNPACK, FE::one());
            }
            Instr::Public { addr, index } => {
                use layout::public as l;
                let r = public.open_row();
                public.set(r, l::IN_ADDR, fe(addr.0));
                public.set(r, l::INDEX, fe(*index as u64));
                public.set(r, l::IS_REAL, FE::one());
            }
        }
    }
}
