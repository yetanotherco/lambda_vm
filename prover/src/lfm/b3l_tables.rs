//! Append the lean BLAKE3 tables after the LFM chip tables: seven `B3L_ROUND` rows per compression
//! in round order, one `B3L_HEAD` row per compression, then the fixed `B3L_XOR` table. A program
//! without compressions adds no such tables.
//!
//! [`B3lShape::cut`] fixes chunk heights from program counts. Prepared openings bind each chunk's
//! preprocessing: `MU`, `TAG` and `RND` for rounds, the instruction group for heads and the five
//! fixed byte columns. The round bus binds the head and rounds by tag and round number across chunk
//! boundaries.

use multilinear::records::B3lRoundOp;
use stark::constraints::builder::EmptyConstraints;
use stark::proof::options::ProofOptions;
use stark::trace::TraceTable;

use crate::tables::types::{FE, GoldilocksExtension, GoldilocksField, zeroed_fe_vec};

use super::airs::{DynLfmAir, LfmAir, build_lfm_air};
use super::b3l::B3lValues;
use super::blake3_lean::{
    self as lean, HeadConstraints, RoundConstraints, TableHist, head, round, table,
};
use super::chips::cap::{CapConstraints, cols as cap};
use super::chips::cap_read::cols as cap_read;
use super::chips::mux::{MuxConstraints, cols as mux};
use super::compiler::{ColumnGroup, LfmProgram};
use super::executor::{CapReadRow, MuxRow};
use super::layout::b3l as l;
use super::word::LfmWord;

type F = GoldilocksField;
type E = GoldilocksExtension;

/// The head and round tables' chunk cap, 2^19 rows (`KECCAK_RND`'s chunk cap
/// in the machine): a round chunk is 2^19 × 376 ≈ 197 M main cells, a head
/// chunk 2^19 × 200 ≈ 105 M, so no table outgrows a group.
pub const CHUNK_LOG: u32 = lean::MAX_CHUNK_LOG;

/// The smallest chunk a remainder is padded up to.
pub const MIN_CHUNK_LOG: u32 = lean::MIN_CHUNK_LOG;

/// The `B2L_ROUND` chunk cap, 2^18 rows. A format constant (prover and
/// verifier both cut through [`LeanFamily::chunk_log`]). The round's 482
/// interactions pad to a 512-slot GKR tree whose quartic hand-back promise is
/// 64 * rows * (482 + 256) bytes: 23.06 GiB at 2^19, over one 32 GB card's
/// levels budget, 11.53 GiB at 2^18, so each full chunk fits its own bin.
pub const B2L_ROUND_CHUNK_LOG: u32 = 18;

pub const ROUND_NAME: &str = "B3L_ROUND";
pub const HEAD_NAME: &str = "B3L_HEAD";
pub const TABLE_NAME: &str = "B3L_XOR";
pub const MUX_NAME: &str = "LEAN_MUX";
pub const CAP_NAME: &str = "LEAN_CAP";
pub const CAP_READ_NAME: &str = "LEAN_CAP_READ";
pub const B2L_ROUND_NAME: &str = "B2L_ROUND";
pub const B2L_HEAD_NAME: &str = "B2L_HEAD";
pub const B2L_SPREAD_NAME: &str = "B2L_SPREAD";

/// The largest `LEAN_MUX` chunk, in rows: the LFM chips' cut (`wlfm`'s
/// `WLFM_CHUNK_LOG`).
pub const MUX_CHUNK_LOG: u32 = 22;

/// Format constant for consolidating a lean family's tail into one padded chunk. Multiple tiny
/// tables would each cost a full set of column claims.
pub const TAIL_LOG: u32 = 12;

/// Route 2's level-1 lean tail log ([`super::levels::level_lean_tail`]): each lean family's
/// remainder below 2^16 consolidated in one padded chunk, fewer opening tables at level 1 (the
/// kinds pricing in ROUTE2-PROTO-log).
pub const ROUTE2_L1_TAIL_LOG: u32 = 16;

/// Route 2's fixed chain's lean tail log from level 3 on ([`super::levels::chain_lean_tail`]):
/// level 1's, so the final level's lean families take one padded chunk each below 2^16 (fewer
/// tables, and the final file carries 1 + 24 B a column of each table).
pub const ROUTE2_FIXED_UPPER_TAIL_LOG: u32 = ROUTE2_L1_TAIL_LOG;

// The tail is a chunk under each family's cap, and above the smallest chunk
// (at or under it the rule is the greedy cut).
const _: () =
    assert!(TAIL_LOG > MIN_CHUNK_LOG && TAIL_LOG <= CHUNK_LOG && TAIL_LOG <= MUX_CHUNK_LOG);
const _: () = assert!(
    ROUTE2_L1_TAIL_LOG > MIN_CHUNK_LOG
        && ROUTE2_L1_TAIL_LOG <= CHUNK_LOG
        && ROUTE2_L1_TAIL_LOG <= MUX_CHUNK_LOG
);

/// The tail rule's log a shape is cut with: [`TAIL_LOG`], or in a mutant's
/// prover process another ([`test_tail::set_in_a_mutant_process`]).
fn tail_log() -> u32 {
    #[cfg(test)]
    if let Some(t) = test_tail::get() {
        return t;
    }
    TAIL_LOG
}

/// A family of lean tables: each is cut into chunks from its own row count
/// ([`B3lShape::cut`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LeanFamily {
    /// `B3L_ROUND`: seven rows a compression.
    Rounds,
    /// `B3L_HEAD`: one row a compression.
    Heads,
    /// `LEAN_MUX`: one row a one-output select.
    Muxes,
    /// `LEAN_CAP`: one row a cap table's node.
    Caps,
    /// `LEAN_CAP_READ`: one row a cap read.
    CapReads,
    /// `B2L_ROUND`: twelve rows a BLAKE2b compression.
    B2lRounds,
    /// `B2L_HEAD`: one row a BLAKE2b compression.
    B2lHeads,
}

impl LeanFamily {
    /// Every family, in table order.
    pub const ALL: [LeanFamily; 5] = [
        LeanFamily::Rounds,
        LeanFamily::Heads,
        LeanFamily::Muxes,
        LeanFamily::Caps,
        LeanFamily::CapReads,
    ];

    /// The family's chunk cap, a log: [`CHUNK_LOG`] for the rounds and heads,
    /// [`B2L_ROUND_CHUNK_LOG`] for the BLAKE2b rounds, [`MUX_CHUNK_LOG`] for
    /// the selects and the cap tables and reads.
    pub const fn chunk_log(self) -> u32 {
        match self {
            LeanFamily::Rounds | LeanFamily::Heads | LeanFamily::B2lHeads => CHUNK_LOG,
            LeanFamily::B2lRounds => B2L_ROUND_CHUNK_LOG,
            LeanFamily::Muxes | LeanFamily::Caps | LeanFamily::CapReads => MUX_CHUNK_LOG,
        }
    }
}

/// The lean tables' shape: the padded rows of every round chunk and every
/// head chunk, in table order. Empty for a program with no compression, which
/// then has no lean table at all, not even the byte table.
#[derive(
    Clone, Debug, Default, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct B3lShape {
    pub rounds: Vec<usize>,
    pub heads: Vec<usize>,
    /// The `LEAN_MUX` chunks (one-output selects): only in a program with
    /// compressions, after the byte table.
    pub muxes: Vec<usize>,
    /// The `LEAN_CAP` chunks (cap tables, one row a node), then the
    /// `LEAN_CAP_READ` chunks (one row a read): only in a program with
    /// compressions, after the mux chunks, each cut as the mux's.
    pub caps: Vec<usize>,
    pub cap_reads: Vec<usize>,
    /// The `B2L_ROUND` chunks, then the `B2L_HEAD` chunks (after the BLAKE3
    /// heads, before the byte table). Fields only under a BLAKE2b hash: the
    /// shape is archived, and the default build's bytes stay today's.
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    pub b2l_rounds: Vec<usize>,
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    pub b2l_heads: Vec<usize>,
}

impl B3lShape {
    /// The `B2L_ROUND` chunks: none outside a BLAKE2b hash.
    pub fn b2l_rounds(&self) -> &[usize] {
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        return &self.b2l_rounds;
        #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
        &[]
    }

    /// The `B2L_HEAD` chunks: none outside a BLAKE2b hash.
    pub fn b2l_heads(&self) -> &[usize] {
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        return &self.b2l_heads;
        #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
        &[]
    }

    /// Cut one lean family using the common format rule. Keep [`Self::of`] and [`Self::of_program`]
    /// on this path so proof shape and the actual fill agree.
    pub fn cut(family: LeanFamily, rows: usize) -> Vec<usize> {
        Self::cut_at(family, rows, tail_log())
    }

    fn cut_at(family: LeanFamily, rows: usize, tail: u32) -> Vec<usize> {
        lean::chunk_rows_tail(rows, family.chunk_log(), MIN_CHUNK_LOG, tail)
    }

    /// One table of every family this build has.
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(clippy::needless_update)
    )]
    fn one_of_each() -> Self {
        Self {
            rounds: vec![1],
            heads: vec![1],
            muxes: vec![1],
            caps: vec![1],
            cap_reads: vec![1],
            #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
            b2l_rounds: vec![1],
            #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
            b2l_heads: vec![1],
            ..Self::default()
        }
    }

    /// The shape of `compressions` compressions and no one-output select.
    // The B2L fields exist only under a BLAKE2b hash.
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(clippy::needless_update)
    )]
    pub fn of(compressions: usize) -> Self {
        if compressions == 0 {
            return Self::default();
        }
        Self {
            rounds: Self::cut(LeanFamily::Rounds, l::ROUNDS * compressions),
            heads: Self::cut(LeanFamily::Heads, compressions),
            muxes: Vec::new(),
            caps: Vec::new(),
            cap_reads: Vec::new(),
            ..Self::default()
        }
    }

    /// A program's: its compressions' rounds and heads, then (only with
    /// compressions) its selects, cap rows and cap reads, each family cut
    /// by [`Self::cut`].
    pub fn of_program(program: &LfmProgram) -> Self {
        let g = &program.groups;
        let mut shape = Self::of_rows_with_tail(
            g.b3l.real_rows,
            g.b2l.real_rows,
            g.mux.real_rows,
            g.cap.real_rows,
            g.cap_read.real_rows,
            program.greedy_lean_tail,
            program.lean_tail,
        );
        #[cfg(feature = "parallel")]
        if super::wlfm::canon_tiers::CANON_TIERS {
            super::wlfm::canon_tiers::apply_lean(
                &super::wlfm::ProgramRows::of(program),
                &mut shape,
            );
        }
        shape
    }

    /// A program's, from its `B3L_HEAD`, `LEAN_MUX`, `LEAN_CAP` and
    /// `LEAN_CAP_READ` rows: the only four of its facts the shape reads,
    /// each family cut by [`Self::cut`] and nothing else (a verifier
    /// deriving a level in pieces builds its shape here).
    pub fn of_rows(compressions: usize, muxes: usize, caps: usize, cap_reads: usize) -> Self {
        Self::of_rows_at(compressions, 0, muxes, caps, cap_reads, tail_log())
    }

    pub(super) fn of_rows_with_tail(
        compressions: usize,
        b2l_compressions: usize,
        muxes: usize,
        caps: usize,
        cap_reads: usize,
        greedy: bool,
        lean_tail: Option<u32>,
    ) -> Self {
        let tail = if greedy {
            MIN_CHUNK_LOG
        } else {
            lean_tail.unwrap_or_else(tail_log)
        };
        Self::of_rows_at(compressions, b2l_compressions, muxes, caps, cap_reads, tail)
    }

    fn of_rows_at(
        compressions: usize,
        b2l_compressions: usize,
        muxes: usize,
        caps: usize,
        cap_reads: usize,
        tail: u32,
    ) -> Self {
        #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
        assert_eq!(
            b2l_compressions, 0,
            "BLAKE2b compressions in a build without a BLAKE2b hash"
        );
        if compressions == 0 && b2l_compressions == 0 {
            return Self::default();
        }
        Self {
            rounds: Self::cut_at(LeanFamily::Rounds, l::ROUNDS * compressions, tail),
            heads: Self::cut_at(LeanFamily::Heads, compressions, tail),
            muxes: Self::cut_at(LeanFamily::Muxes, muxes, tail),
            caps: Self::cut_at(LeanFamily::Caps, caps, tail),
            cap_reads: Self::cut_at(LeanFamily::CapReads, cap_reads, tail),
            #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
            b2l_rounds: Self::cut_at(
                LeanFamily::B2lRounds,
                super::blake2b_lean::ROUNDS * b2l_compressions,
                tail,
            ),
            #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
            b2l_heads: Self::cut_at(LeanFamily::B2lHeads, b2l_compressions, tail),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.heads.is_empty() && self.b2l_heads().is_empty()
    }

    /// The `B2L_SPREAD` table, right after the byte table: whenever B2L rows
    /// exist (the B2L rounds' only provider).
    pub fn has_spread(&self) -> bool {
        !self.b2l_heads().is_empty()
    }

    /// The tables this shape adds: the round chunks, the head chunks, the
    /// byte table, the mux chunks and the cap chunks; none when empty.
    pub fn num_tables(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            self.rounds.len()
                + self.heads.len()
                + self.b2l_rounds().len()
                + self.b2l_heads().len()
                + 1
                + usize::from(self.has_spread())
                + self.muxes.len()
                + self.caps.len()
                + self.cap_reads.len()
        }
    }

    /// Each added table's height in variables, in table order.
    pub fn table_num_vars(&self) -> Vec<u8> {
        if self.is_empty() {
            return Vec::new();
        }
        self.rounds
            .iter()
            .chain(&self.heads)
            .chain(self.b2l_rounds())
            .chain(self.b2l_heads())
            .map(|rows| rows.trailing_zeros() as u8)
            .chain([table::ROWS.trailing_zeros() as u8])
            .chain(
                self.has_spread()
                    .then_some(super::blake2b_lean::spread::ROWS.trailing_zeros() as u8),
            )
            .chain(
                self.muxes
                    .iter()
                    .chain(&self.caps)
                    .chain(&self.cap_reads)
                    .map(|rows| rows.trailing_zeros() as u8),
            )
            .collect()
    }
}

/// The lean tables' AIRs for a shape, with NO STARK preprocessed roots: the
/// W-LFM prepared stacks bind every preprocessed column (as
/// `wlfm::whir_lfm_airs` builds the LFM chips'), so this set must never reach
/// a STARK prover or verifier.
pub struct B3lAirs {
    rounds: Vec<LfmAir<RoundConstraints>>,
    heads: Vec<LfmAir<HeadConstraints>>,
    b2l_rounds: Vec<LfmAir<super::blake2b_lean::RoundConstraints>>,
    b2l_heads: Vec<LfmAir<super::blake2b_lean::HeadConstraints>>,
    table: Option<LfmAir<EmptyConstraints>>,
    spread: Option<LfmAir<EmptyConstraints>>,
    muxes: Vec<LfmAir<MuxConstraints>>,
    caps: Vec<LfmAir<CapConstraints>>,
    cap_reads: Vec<LfmAir<EmptyConstraints>>,
}

impl B3lAirs {
    pub fn new(shape: &B3lShape, options: &ProofOptions) -> Self {
        let (rounds, heads) = (RoundConstraints::default(), HeadConstraints::default());
        Self::with_constraints(shape, options, rounds, heads)
    }

    /// [`Self::new`] under [`super::wlfm::air_options`]. An added table's AIR depends on its kind
    /// alone, never on the shape, so one of each kind is made once a process, its constraint
    /// program captured, and cloned for each table (the clones share it).
    pub(crate) fn of_level(shape: &B3lShape) -> Self {
        // A test's mutant of the cap tables is its thread's alone, so never the process's.
        #[cfg(test)]
        if test_cap::get().is_some() {
            return Self::new(shape, &super::wlfm::air_options());
        }
        static ONE: std::sync::OnceLock<B3lAirs> = std::sync::OnceLock::new();
        let one = ONE.get_or_init(|| {
            let airs = Self::new(&B3lShape::one_of_each(), &super::wlfm::air_options());
            for air in airs.refs() {
                let _ = air.constraint_program();
            }
            airs
        });
        fn of<T: Clone>(one: &[T], n: usize) -> Vec<T> {
            (0..n).map(|_| one[0].clone()).collect()
        }
        Self {
            rounds: of(&one.rounds, shape.rounds.len()),
            heads: of(&one.heads, shape.heads.len()),
            b2l_rounds: of(&one.b2l_rounds, shape.b2l_rounds().len()),
            b2l_heads: of(&one.b2l_heads, shape.b2l_heads().len()),
            table: one.table.clone().filter(|_| !shape.is_empty()),
            spread: one.spread.clone().filter(|_| shape.has_spread()),
            muxes: of(&one.muxes, shape.muxes.len()),
            caps: of(&one.caps, shape.caps.len()),
            cap_reads: of(&one.cap_reads, shape.cap_reads.len()),
        }
    }

    /// [`Self::new`] with the round and head constraint sets given: a test's
    /// mutation (a dropped constraint group).
    pub(crate) fn with_constraints(
        shape: &B3lShape,
        options: &ProofOptions,
        rounds: RoundConstraints,
        heads: HeadConstraints,
    ) -> Self {
        let zero = [0u8; 32];
        Self {
            rounds: shape
                .rounds
                .iter()
                .map(|_| {
                    build_lfm_air(
                        round::NUM_COLUMNS,
                        lean::round_interactions(),
                        options,
                        rounds,
                        ROUND_NAME,
                        zero,
                        round::PREP_WIDTH,
                    )
                })
                .collect(),
            heads: shape
                .heads
                .iter()
                .map(|_| {
                    build_lfm_air(
                        head::NUM_COLUMNS,
                        lean::head_interactions(),
                        options,
                        heads,
                        HEAD_NAME,
                        zero,
                        head::PREP_WIDTH,
                    )
                })
                .collect(),
            b2l_rounds: shape
                .b2l_rounds()
                .iter()
                .map(|_| {
                    use super::blake2b_lean as b2;
                    build_lfm_air(
                        b2::round::NUM_COLUMNS,
                        b2::round_interactions(),
                        options,
                        b2::RoundConstraints,
                        B2L_ROUND_NAME,
                        zero,
                        b2::round::PREP_WIDTH,
                    )
                })
                .collect(),
            b2l_heads: shape
                .b2l_heads()
                .iter()
                .map(|_| {
                    use super::blake2b_lean as b2;
                    build_lfm_air(
                        b2::head::NUM_COLUMNS,
                        b2::head_interactions(),
                        options,
                        b2::HeadConstraints::new(b2l_outlen()),
                        B2L_HEAD_NAME,
                        zero,
                        b2::head::PREP_WIDTH,
                    )
                })
                .collect(),
            table: (!shape.is_empty()).then(|| {
                build_lfm_air(
                    table::NUM_COLUMNS,
                    lean::table_interactions(),
                    options,
                    EmptyConstraints,
                    TABLE_NAME,
                    zero,
                    table::PREP_WIDTH,
                )
            }),
            spread: shape.has_spread().then(|| {
                use super::blake2b_lean as b2;
                build_lfm_air(
                    b2::spread::NUM_COLUMNS,
                    b2::spread_interactions(),
                    options,
                    EmptyConstraints,
                    B2L_SPREAD_NAME,
                    zero,
                    b2::spread::PREP_WIDTH,
                )
            }),
            muxes: shape
                .muxes
                .iter()
                .map(|_| {
                    build_lfm_air(
                        mux::NUM_COLUMNS,
                        super::chips::mux::bus_interactions(),
                        options,
                        mux_constraints(),
                        MUX_NAME,
                        zero,
                        mux::PREP_WIDTH,
                    )
                })
                .collect(),
            caps: shape
                .caps
                .iter()
                .map(|_| {
                    let (constraints, drop_node_read) = cap_mutant();
                    build_lfm_air(
                        cap::NUM_COLUMNS,
                        super::chips::cap::bus_interactions_with(drop_node_read),
                        options,
                        constraints,
                        CAP_NAME,
                        zero,
                        cap::PREP_WIDTH,
                    )
                })
                .collect(),
            cap_reads: shape
                .cap_reads
                .iter()
                .map(|_| {
                    build_lfm_air(
                        cap_read::NUM_COLUMNS,
                        super::chips::cap_read::bus_interactions(),
                        options,
                        EmptyConstraints,
                        CAP_READ_NAME,
                        zero,
                        cap_read::PREP_WIDTH,
                    )
                })
                .collect(),
        }
    }

    /// The AIRs in table order.
    pub fn refs(&self) -> Vec<DynLfmAir<'_>> {
        let mut v: Vec<DynLfmAir<'_>> =
            Vec::with_capacity(self.rounds.len() + self.heads.len() + 1);
        v.extend(self.rounds.iter().map(|a| a as DynLfmAir<'_>));
        v.extend(self.heads.iter().map(|a| a as DynLfmAir<'_>));
        v.extend(self.b2l_rounds.iter().map(|a| a as DynLfmAir<'_>));
        v.extend(self.b2l_heads.iter().map(|a| a as DynLfmAir<'_>));
        if let Some(t) = &self.table {
            v.push(t);
        }
        if let Some(t) = &self.spread {
            v.push(t);
        }
        v.extend(self.muxes.iter().map(|a| a as DynLfmAir<'_>));
        v.extend(self.caps.iter().map(|a| a as DynLfmAir<'_>));
        v.extend(self.cap_reads.iter().map(|a| a as DynLfmAir<'_>));
        v
    }

    /// Each AIR with its table, in table order.
    pub fn pairs<'a>(
        &'a self,
        traces: &'a mut B3lTraces,
    ) -> Result<Vec<(DynLfmAir<'a>, &'a mut HeldTable)>, String> {
        if traces.caps.len() != self.caps.len() || traces.cap_reads.len() != self.cap_reads.len() {
            return Err(format!(
                "the lean traces are {} cap and {} cap-read chunks, the AIR set {} and {}",
                traces.caps.len(),
                traces.cap_reads.len(),
                self.caps.len(),
                self.cap_reads.len()
            ));
        }
        if traces.b2l_rounds.len() != self.b2l_rounds.len()
            || traces.b2l_heads.len() != self.b2l_heads.len()
        {
            return Err(format!(
                "the lean traces are {} B2L round and {} B2L head chunks, the AIR set {} and {}",
                traces.b2l_rounds.len(),
                traces.b2l_heads.len(),
                self.b2l_rounds.len(),
                self.b2l_heads.len()
            ));
        }
        if traces.rounds.len() != self.rounds.len()
            || traces.heads.len() != self.heads.len()
            || traces.muxes.len() != self.muxes.len()
        {
            return Err(format!(
                "the lean traces are {} round, {} head and {} mux chunks, the AIR set {}, {} \
                 and {}",
                traces.rounds.len(),
                traces.heads.len(),
                traces.muxes.len(),
                self.rounds.len(),
                self.heads.len(),
                self.muxes.len()
            ));
        }
        let Some(table_air) = &self.table else {
            return Err("lean traces for an AIR set with no lean table".into());
        };
        let mut v: Vec<(DynLfmAir<'a>, &'a mut HeldTable)> = Vec::new();
        for (air, t) in self.rounds.iter().zip(traces.rounds.iter_mut()) {
            v.push((air, t));
        }
        for (air, t) in self.heads.iter().zip(traces.heads.iter_mut()) {
            v.push((air, t));
        }
        for (air, t) in self.b2l_rounds.iter().zip(traces.b2l_rounds.iter_mut()) {
            v.push((air, t));
        }
        for (air, t) in self.b2l_heads.iter().zip(traces.b2l_heads.iter_mut()) {
            v.push((air, t));
        }
        v.push((table_air, &mut traces.table));
        match (&self.spread, traces.spread.as_mut()) {
            (Some(air), Some(t)) => v.push((air, t)),
            (None, None) => {}
            _ => return Err("the lean traces and the AIR set disagree on B2L_SPREAD".into()),
        }
        for (air, t) in self.muxes.iter().zip(traces.muxes.iter_mut()) {
            v.push((air, t));
        }
        for (air, t) in self.caps.iter().zip(traces.caps.iter_mut()) {
            v.push((air, t));
        }
        for (air, t) in self.cap_reads.iter().zip(traces.cap_reads.iter_mut()) {
            v.push((air, t));
        }
        Ok(v)
    }
}

/// How the host holds a lean table until the card takes it: a prover's
/// choice, never the proof's (the block prover commits the same columns
/// either way, `Narrowing`'s rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B3lHold {
    /// As field elements, eight bytes a cell.
    Wide,
    /// Packed chunk by chunk as it is filled, each column at the bytes its
    /// largest value needs ([`multilinear::narrow::NarrowColumns`]); the card
    /// widens it. The production holding: a round chunk is ≈ 1.2 bytes a cell
    /// instead of 8.
    Narrow,
    /// Keep each round chunk as compression records. The card fills rows during upload and the host
    /// uses the narrow fill. Head and byte chunks are held narrow.
    Records,
}

/// `LAMBDA_VM_B3L_RECORDS=1`: the round chunks held as their records and
/// filled on the card ([`B3lHold::Records`]). Off by default; a prover's
/// choice, never the proof's. Read once a process.
pub const RECORDS_ENV: &str = "LAMBDA_VM_B3L_RECORDS";

/// The holding a fill takes: [`B3lHold::Narrow`], [`B3lHold::Records`] under
/// [`RECORDS_ENV`], or a test's override.
pub fn fill_hold() -> B3lHold {
    #[cfg(test)]
    if let Some(hold) = test_hold::get() {
        return hold;
    }
    static RECORDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *RECORDS.get_or_init(|| math::env_word::switch_or(RECORDS_ENV, true)) {
        B3lHold::Records
    } else {
        B3lHold::Narrow
    }
}

/// A lean round chunk held as the compressions that reach into it: rows
/// `[skip, skip + rows)` of the table they make, 7 rows a compression, rows
/// past the last zero. The card fills its columns from them
/// (`math_cuda::fill`, `fill_b3l_round`); a host reader gets
/// [`fill_round_rows`]'s narrow fill of the same rows.
#[derive(Debug)]
pub struct B3lRoundRecords {
    /// The compressions `lo .. hi` of `ops` are this chunk's: a chunk's own
    /// list, or a range of every compression's (the fill beside the
    /// execution, [`LeanFillBeside`], shares one list among the chunks).
    ops: std::sync::Arc<Vec<multilinear::records::B3lRoundOp>>,
    lo: usize,
    hi: usize,
    skip: usize,
    rows: usize,
}

impl B3lRoundRecords {
    fn ops(&self) -> &[multilinear::records::B3lRoundOp] {
        &self.ops[self.lo..self.hi]
    }
}

impl multilinear::records::TableRecords for B3lRoundRecords {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        round::NUM_COLUMNS
    }

    fn fill(&self) -> multilinear::records::RecordsFill<'_> {
        multilinear::records::RecordsFill::B3lRound {
            ops: self.ops(),
            skip: self.skip,
        }
    }

    fn host_fill(&self) -> Option<multilinear::narrow::NarrowColumns> {
        let ops = self.ops();
        let total = l::ROUNDS * ops.len();
        let (packed, _) = fill_narrow(self.rows, &round_widths(), |first, len, scratch, hists| {
            let lo = self.skip + first;
            let hi = (lo + len).min(total);
            fill_round_rows(lo, hi, scratch, hists, |k| {
                let op = &ops[k];
                (op_values(op), op.block_len, op.flags, op.tag)
            });
        })?;
        Some(packed)
    }
}

/// A `B2L_ROUND` chunk held as the compressions that reach into it: rows
/// `[skip, skip + rows)` of the table they make, 12 rows a compression, rows
/// past the last zero. The card fills its columns from them
/// (`math_cuda::fill`, `fill_b2l_round`); a host reader gets the narrow fill
/// of the same rows ([`b2l_fill_narrow`]'s).
#[derive(Debug)]
pub struct B2lRoundRecords {
    /// The compressions `lo .. hi` of `ops` are this chunk's (every chunk
    /// shares one list).
    ops: std::sync::Arc<Vec<multilinear::records::B2lRoundOp>>,
    lo: usize,
    hi: usize,
    skip: usize,
    rows: usize,
}

impl B2lRoundRecords {
    fn ops(&self) -> &[multilinear::records::B2lRoundOp] {
        &self.ops[self.lo..self.hi]
    }
}

impl multilinear::records::TableRecords for B2lRoundRecords {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        super::blake2b_lean::round::NUM_COLUMNS
    }

    fn fill(&self) -> multilinear::records::RecordsFill<'_> {
        multilinear::records::RecordsFill::B2lRound {
            ops: self.ops(),
            skip: self.skip,
        }
    }

    fn host_fill(&self) -> Option<multilinear::narrow::NarrowColumns> {
        use super::blake2b_lean as b2;
        let ops = self.ops();
        let rw = b2::round::NUM_COLUMNS;
        let total = b2::ROUNDS * ops.len();
        let (packed, _) = fill_narrow(self.rows, &b2l_round_widths(), |first, len, scratch, _| {
            let lo = self.skip + first;
            let hi = (lo + len).min(total);
            let written = (hi.saturating_sub(lo) * rw).min(scratch.len());
            scratch[written..].iter_mut().for_each(|v| *v = FE::zero());
            if lo >= hi {
                return;
            }
            let mut rows = zeroed_fe_vec(b2::ROUNDS * rw);
            for (k, op) in ops
                .iter()
                .enumerate()
                .take(hi.div_ceil(b2::ROUNDS))
                .skip(lo / b2::ROUNDS)
            {
                b2::fill_op_rounds(&mut rows, op);
                for (r, row) in rows.chunks(rw).enumerate() {
                    let global = b2::ROUNDS * k + r;
                    if (lo..hi).contains(&global) {
                        let at = (global - lo) * rw;
                        scratch[at..at + rw].copy_from_slice(row);
                    }
                }
            }
        })?;
        Some(packed)
    }
}

/// `B2L_SPREAD` held as every compression's round records: the card writes
/// its preprocessed `K`, `S` and counts every round row's spread lookups into
/// `M`, `M2` (`fill_b2l_spread_prep`, `fill_b2l_spread_count`); a host reader
/// gets [`b2l_spread_table`]'s columns.
#[derive(Debug)]
pub struct B2lSpreadRecords {
    ops: std::sync::Arc<Vec<multilinear::records::B2lRoundOp>>,
}

impl multilinear::records::TableRecords for B2lSpreadRecords {
    fn rows(&self) -> usize {
        super::blake2b_lean::spread::ROWS
    }

    fn cols(&self) -> usize {
        super::blake2b_lean::spread::NUM_COLUMNS
    }

    fn fill(&self) -> multilinear::records::RecordsFill<'_> {
        multilinear::records::RecordsFill::B2lSpread { ops: &self.ops }
    }

    fn host_fill(&self) -> Option<multilinear::narrow::NarrowColumns> {
        use super::blake2b_lean as b2;
        let hist = spread_hist(self.ops.len(), |k, h| b2::count_op_spread(&self.ops[k], h));
        let words: Vec<u64> = b2::spread_rows(&hist).into_iter().flatten().collect();
        multilinear::narrow::NarrowColumns::pack_row_major(&words, b2::spread::NUM_COLUMNS)
    }
}

/// The spread counts of `n` compressions, `count(k, hist)` counting
/// compression `k`'s, in parallel.
fn spread_hist(
    n: usize,
    count: impl Fn(usize, &mut super::blake2b_lean::SpreadHist) + Sync,
) -> super::blake2b_lean::SpreadHist {
    use super::blake2b_lean as b2;
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..n)
            .into_par_iter()
            .with_min_len(1 << 12)
            .fold(b2::SpreadHist::default, |mut h, k| {
                count(k, &mut h);
                h
            })
            .reduce(b2::SpreadHist::default, |a, b| a.merge(&b))
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut h = b2::SpreadHist::default();
        for k in 0..n {
            count(k, &mut h);
        }
        h
    }
}

/// A record's chaining value and block, as the executor's values.
fn op_values(op: &multilinear::records::B3lRoundOp) -> B3lValues {
    let mut block = [0u8; 64];
    for (i, w) in op.m.iter().enumerate() {
        block[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    B3lValues { h: op.h, block }
}

/// Reuse one scratch row set and byte histogram per worker. Count a compression only where its
/// first round lands; later blocks fill their own rows without counting it again.
struct FillHists {
    counted: TableHist,
    skip: TableHist,
    rows: Vec<FE>,
}

impl FillHists {
    fn new() -> Self {
        FillHists {
            counted: TableHist::default(),
            skip: TableHist::default(),
            rows: zeroed_fe_vec(l::ROUNDS * round::NUM_COLUMNS),
        }
    }
}

/// Round rows `[lo, hi)` of the table compressions `op(k)` make (row
/// `7k + r` is round `r` of compression `k`), written into `scratch` from its
/// first row, every column of every row, and the scratch's rows past them
/// (the padding past the last compression) zeroed; each compression's lookups
/// counted into `hists.counted` only by the rows holding its first round.
fn fill_round_rows(
    lo: usize,
    hi: usize,
    scratch: &mut [FE],
    hists: &mut FillHists,
    op: impl Fn(usize) -> (B3lValues, u32, u32, u64),
) {
    let width = round::NUM_COLUMNS;
    let written = (hi.saturating_sub(lo) * width).min(scratch.len());
    scratch[written..].iter_mut().for_each(|v| *v = FE::zero());
    if lo >= hi {
        return;
    }
    let FillHists {
        counted: hist,
        skip,
        rows,
    } = hists;
    for k in lo / l::ROUNDS..hi.div_ceil(l::ROUNDS) {
        let (values, block_len, flags, tag) = op(k);
        rows.iter_mut().for_each(|v| *v = FE::zero());
        let counted = if (lo..hi).contains(&(l::ROUNDS * k)) {
            &mut *hist
        } else {
            &mut *skip
        };
        lean::fill_rounds(
            rows,
            tag,
            &values,
            block_len,
            flags,
            None,
            l::ROUNDS,
            counted,
        );
        for r in 0..l::ROUNDS {
            let global = l::ROUNDS * k + r;
            if (lo..hi).contains(&global) {
                let at = (global - lo) * width;
                scratch[at..at + width].copy_from_slice(&rows[r * width..(r + 1) * width]);
            }
        }
    }
}

/// One lean table as the host holds it.
pub enum HeldTable {
    Wide(Box<TraceTable<F, E>>),
    Narrow(multilinear::narrow::NarrowColumns),
    /// The rows' records ([`B3lRoundRecords`]): the card fills them.
    Records(multilinear::records::Records),
}

impl HeldTable {
    /// `rows` row-major rows of `width` cells, held as `hold` says.
    fn from_rows(data: Vec<FE>, width: usize, hold: B3lHold) -> Self {
        match hold {
            B3lHold::Wide => HeldTable::Wide(Box::new(TraceTable::new_main(data, width, 1))),
            B3lHold::Narrow | B3lHold::Records => {
                use math::field::traits::IsPrimeField;
                let words: Vec<u64> = data
                    .iter()
                    .map(|f| GoldilocksField::canonical(f.value()))
                    .collect();
                drop(data);
                HeldTable::Narrow(
                    multilinear::narrow::NarrowColumns::pack_row_major(&words, width)
                        .expect("whole rows"),
                )
            }
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            HeldTable::Wide(t) => t.num_rows(),
            HeldTable::Narrow(p) => p.rows(),
            HeldTable::Records(r) => r.rows(),
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            HeldTable::Wide(t) => t.main_table.width,
            HeldTable::Narrow(p) => p.cols(),
            HeldTable::Records(r) => r.cols(),
        }
    }

    /// Column `c` as field elements (a records table's from its host fill:
    /// slow, a reader's and a test's).
    pub fn column(&self, c: usize) -> Vec<FE> {
        match self {
            HeldTable::Wide(t) => (0..t.num_rows()).map(|r| *t.main_table.get(r, c)).collect(),
            HeldTable::Narrow(p) => p.column(c).into_iter().map(FE::from).collect(),
            HeldTable::Records(r) => r
                .host_fill()
                .map(|p| p.column(c).into_iter().map(FE::from).collect())
                .unwrap_or_default(),
        }
    }

    /// The cell at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> FE {
        match self {
            HeldTable::Wide(t) => *t.main_table.get(row, col),
            HeldTable::Narrow(p) => FE::from(p.get(row, col)),
            HeldTable::Records(_) => self.column(col)[row],
        }
    }

    /// Whether the table is held as its records.
    pub fn is_records(&self) -> bool {
        matches!(self, HeldTable::Records(_))
    }

    /// The table moved out, an empty one left behind.
    pub fn take(&mut self) -> HeldTable {
        core::mem::replace(
            self,
            HeldTable::Wide(Box::new(TraceTable::new_main(Vec::new(), 1, 1))),
        )
    }

    /// A wide table's cells, for a test that corrupts one: `None` if narrow.
    #[cfg(test)]
    pub fn wide_mut(&mut self) -> Option<&mut TraceTable<F, E>> {
        match self {
            HeldTable::Wide(t) => Some(t.as_mut()),
            HeldTable::Narrow(_) | HeldTable::Records(_) => None,
        }
    }
}

/// A program's lean tables, filled.
pub struct B3lTraces {
    pub rounds: Vec<HeldTable>,
    pub heads: Vec<HeldTable>,
    /// The `B2L_ROUND` and `B2L_HEAD` chunks ([`add_b2l_traces`]): empty
    /// outside a BLAKE2b hash.
    pub b2l_rounds: Vec<HeldTable>,
    pub b2l_heads: Vec<HeldTable>,
    pub table: HeldTable,
    /// The `B2L_SPREAD` table ([`add_b2l_traces`]): whenever B2L rows exist.
    pub spread: Option<HeldTable>,
    /// The `LEAN_MUX` chunks ([`build_mux_tables`]).
    pub muxes: Vec<HeldTable>,
    /// The `LEAN_CAP` and `LEAN_CAP_READ` chunks ([`build_cap_tables`]).
    pub caps: Vec<HeldTable>,
    pub cap_reads: Vec<HeldTable>,
}

impl B3lTraces {
    /// The round chunk holding round-table row `i` (row `7k + r` is round `r`
    /// of compression `k`), and `i`'s row in it.
    pub fn round_at(&self, i: usize) -> Option<(&HeldTable, usize)> {
        let mut start = 0usize;
        for t in &self.rounds {
            let rows = t.rows();
            if i < start + rows {
                return Some((t, i - start));
            }
            start += rows;
        }
        None
    }
}

/// The round rows' instruction columns at round-table row `i` of `n`
/// compressions: `(MU, TAG, RND)`, zero past the last round.
pub(crate) fn round_prep(i: usize, n: usize) -> [u64; 3] {
    if i < l::ROUNDS * n {
        [1, l::tag_for_row(i / l::ROUNDS), (i % l::ROUNDS) as u64]
    } else {
        [0, 0, 0]
    }
}

/// The digest length the B2L head's parameter block names: 40 bytes under
/// BLAKE2b-320, else 32.
pub(crate) fn b2l_outlen() -> usize {
    if cfg!(feature = "blake2b-320") {
        40
    } else {
        32
    }
}

/// The `B2L_ROUND` rows' instruction columns at round-table row `i` of `n`
/// compressions (`MU`, `TAG`, `RND`, the one-hot `E`), zero past the last
/// round: a function of `(i, n)` alone, as [`round_prep`].
pub(crate) fn b2l_round_prep(i: usize, n: usize) -> [u64; super::blake2b_lean::round::PREP_WIDTH] {
    use super::blake2b_lean as b2;
    if i < b2::ROUNDS * n {
        b2::round_prep(l::tag_for_row(i / b2::ROUNDS), i % b2::ROUNDS)
    } else {
        [0; b2::round::PREP_WIDTH]
    }
}

/// A linear form on a row's columns, compiled from a bus value.
struct LinForm {
    terms: Vec<(usize, FE)>,
    constant: FE,
}

impl LinForm {
    fn of(value: &stark::lookup::BusValue) -> Self {
        use stark::lookup::{BusValue, LinearTerm};
        let BusValue::Linear(terms) = value else {
            panic!("a byte-table send's values are linear");
        };
        let mut form = LinForm {
            terms: Vec::new(),
            constant: FE::zero(),
        };
        for t in terms {
            match *t {
                LinearTerm::Column {
                    coefficient,
                    column,
                } => form.terms.push((column, FE::from(coefficient))),
                LinearTerm::ColumnUnsigned {
                    coefficient,
                    column,
                } => form.terms.push((column, FE::from(coefficient))),
                LinearTerm::Constant(c) => form.constant += FE::from(c),
            }
        }
        form
    }

    #[inline]
    fn eval(&self, row: &[FE]) -> FE {
        self.terms
            .iter()
            .fold(self.constant, |acc, &(c, k)| acc + row[c] * k)
    }
}

/// The `B3L_XOR` sends of a table's interactions (the B2L tables' byte-table
/// lookups) compiled once: each send's multiplicity and its `(op, a, b)` as
/// linear forms, so a row's count allocates nothing (`count_xor_sends`'s
/// counts).
pub(crate) struct XorSends(Vec<(stark::lookup::Multiplicity, [LinForm; 3])>);

impl XorSends {
    pub(crate) fn of(interactions: Vec<stark::lookup::BusInteraction>) -> Self {
        XorSends(
            xor_sends(interactions)
                .into_iter()
                .map(|i| {
                    assert!(i.values.len() >= 3, "a byte-table send is (op, a, b, ...)");
                    let vals = core::array::from_fn(|k| LinForm::of(&i.values[k]));
                    (i.multiplicity, vals)
                })
                .collect(),
        )
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Every send's lookup of one filled `row` counted into `hist`.
    pub(crate) fn count(&self, row: &[FE], hist: &mut TableHist) {
        use math::field::traits::IsPrimeField;
        for (mult, [op, a, b]) in &self.0 {
            let m = GoldilocksField::canonical(mult.evaluate_with(|c| row[c]).value());
            if m == 0 {
                continue;
            }
            let at = |f: &LinForm| GoldilocksField::canonical(f.eval(row).value()) as usize;
            let (op, a, b) = (at(op), at(a), at(b));
            debug_assert!(a < 256 && b < 256, "a byte-table operand out of range");
            hist.counts[op][a | (b << 8)] += m;
        }
    }
}

/// Count every `B3L_XOR` lookup `interactions` (the B2L tables' byte-table
/// sends) make from one filled `row` into `hist`: the reference the compiled
/// count ([`XorSends`]) is tested against.
#[cfg(all(test, any(feature = "blake2b-256", feature = "blake2b-320")))]
pub(crate) fn count_xor_sends(
    interactions: &[stark::lookup::BusInteraction],
    row: &[FE],
    hist: &mut TableHist,
) {
    use math::field::traits::IsPrimeField;
    for i in interactions {
        let m = GoldilocksField::canonical(i.multiplicity.evaluate_with(|c| row[c]).value());
        if m == 0 {
            continue;
        }
        let vals: Vec<FE> = i
            .values
            .iter()
            .flat_map(|v| v.combine_from(|c| row[c]))
            .collect();
        let at = |k: usize| GoldilocksField::canonical(vals[k].value()) as usize;
        let (op, a, b) = (at(0), at(1), at(2));
        debug_assert!(a < 256 && b < 256, "a byte-table operand out of range");
        hist.counts[op][a | (b << 8)] += m;
    }
}

/// The byte table's counts as a held table carries them.
fn hist_of(table: &HeldTable) -> TableHist {
    use math::field::traits::IsPrimeField;
    let mut hist = TableHist::default();
    for (op, counts) in hist.counts.iter_mut().enumerate() {
        for (r, c) in table.column(table::M_XOR + op).into_iter().enumerate() {
            counts[r] = GoldilocksField::canonical(c.value());
        }
    }
    hist
}

/// Add a program's `B2L_ROUND` and `B2L_HEAD` chunks to its lean tables
/// (`b3l`, `None` for a program with no BLAKE3 compression) from the
/// executor's B2L records, their byte lookups counted into the byte table.
/// The B2L tables are held as `hold` says: under the records hold in a cuda
/// build, the round chunks and `B2L_SPREAD` as their round records, filled on
/// the card ([`b2l_fill_records`]); otherwise a narrow hold (and the records
/// hold without the card) fills every chunk block by block straight into its
/// narrow columns ([`b2l_fill_narrow`]), falling back to the wide fill
/// ([`b2l_fill_wide`]) if a value outgrows its column (never on an honest fill).
pub fn add_b2l_traces(
    b3l: Option<B3lTraces>,
    program: &LfmProgram,
    records: &[super::blake2b_lean::B2lValues],
    hold: B3lHold,
) -> Option<B3lTraces> {
    let n = program.groups.b2l.real_rows;
    assert_eq!(
        records.len(),
        n,
        "one B2L_HEAD record a compression: the executor and the compiler disagree"
    );
    if n == 0 {
        return b3l;
    }
    let t_all = std::time::Instant::now();
    // The card's path (a cuda build under the records hold): the round chunks
    // and the spread table held as their records, the heads narrow. A build
    // without the card fills them narrow on the host.
    let card = if hold == B3lHold::Records && cfg!(feature = "cuda") {
        b2l_fill_records(program, records)
    } else {
        None
    };
    let (b2l_rounds, b2l_heads, hist, spread) = match card {
        Some((rounds, heads, hist, spread)) => (rounds, heads, hist, Some(spread)),
        None => {
            let narrow = match hold {
                B3lHold::Wide => None,
                B3lHold::Narrow | B3lHold::Records => b2l_fill_narrow(program, records),
            };
            let (rounds, heads, hist) =
                narrow.unwrap_or_else(|| b2l_fill_wide(program, records, hold));
            (rounds, heads, hist, None)
        }
    };
    let rounds_heads_s = t_all.elapsed().as_secs_f64();
    let t_table = std::time::Instant::now();
    let (mut traces, hist) = match b3l {
        Some(t) => {
            let merged = hist_of(&t.table).merge(&hist);
            (t, merged)
        }
        None => (
            B3lTraces {
                rounds: Vec::new(),
                heads: Vec::new(),
                b2l_rounds: Vec::new(),
                b2l_heads: Vec::new(),
                spread: None,
                table: HeldTable::Wide(Box::new(TraceTable::new_main(Vec::new(), 1, 1))),
                muxes: Vec::new(),
                caps: Vec::new(),
                cap_reads: Vec::new(),
            },
            hist,
        ),
    };
    let table = lean::table_trace(&hist);
    traces.table = match hold {
        B3lHold::Wide => HeldTable::Wide(Box::new(table)),
        B3lHold::Narrow | B3lHold::Records => HeldTable::from_rows(
            table.main_table.row_major_data().to_vec(),
            table::NUM_COLUMNS,
            hold,
        ),
    };
    traces.b2l_rounds = b2l_rounds;
    traces.b2l_heads = b2l_heads;
    let table_s = t_table.elapsed().as_secs_f64();
    let t_spread = std::time::Instant::now();
    let card = spread.is_some();
    traces.spread = Some(spread.unwrap_or_else(|| b2l_spread_table(program, records, hold)));
    // `LAMBDA_VM_TRACE=b2lfill`: where a level's B2L fill goes.
    if math::trace::on("b2lfill") {
        eprintln!(
            "B2L FILL: compressions {n} · round chunks {} · {} · rounds+heads {rounds_heads_s:.3} · \
             byte table {table_s:.3} · spread {:.3} · total {:.3}",
            traces.b2l_rounds.len(),
            if card { "card records" } else { "host narrow" },
            t_spread.elapsed().as_secs_f64(),
            t_all.elapsed().as_secs_f64()
        );
    }
    Some(traces)
}

/// [`add_b2l_traces`]' card path: the `B2L_ROUND` chunks and `B2L_SPREAD`
/// held as the compressions' round records (one list every chunk shares), the
/// head chunks filled narrow ([`b2l_heads_narrow`]) with the byte table's
/// counts: the round rows send nothing to the byte table, so the counts are
/// the narrow path's. `None` (the narrow path runs) if a round row ever did,
/// or a head value outgrows its column.
pub(crate) fn b2l_fill_records(
    program: &LfmProgram,
    records: &[super::blake2b_lean::B2lValues],
) -> Option<(Vec<HeldTable>, Vec<HeldTable>, TableHist, HeldTable)> {
    use super::blake2b_lean as b2;
    use multilinear::records::{B2lRoundOp, Records};
    use std::sync::Arc;
    if !xor_sends(b2::round_interactions()).is_empty() {
        return None;
    }
    let g = &program.groups.b2l;
    let n = g.real_rows;
    let shape = B3lShape::of_program(program);
    let op_of = |k: usize| b2::round_op(&g.data[k * g.width..(k + 1) * g.width], &records[k]);
    #[cfg(feature = "parallel")]
    let ops: Vec<B2lRoundOp> = {
        use rayon::prelude::*;
        (0..n)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(op_of)
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let ops: Vec<B2lRoundOp> = (0..n).map(op_of).collect();
    let ops = Arc::new(ops);
    let total = b2::ROUNDS * n;
    let mut rounds = Vec::with_capacity(shape.b2l_rounds().len());
    let mut start = 0usize;
    for &size in shape.b2l_rounds() {
        let end = (start + size).min(total);
        let (lo, hi) = if start < end {
            (start / b2::ROUNDS, end.div_ceil(b2::ROUNDS))
        } else {
            (n, n)
        };
        rounds.push(HeldTable::Records(Records(Arc::new(B2lRoundRecords {
            ops: Arc::clone(&ops),
            lo,
            hi,
            skip: start.saturating_sub(b2::ROUNDS * lo),
            rows: size,
        }))));
        start += size;
    }
    let t_heads = std::time::Instant::now();
    let (heads, hist) = b2l_heads_narrow(program, records)?;
    if math::trace::on("b2lfill") {
        eprintln!(
            "B2L FILL records: heads {:.3}",
            t_heads.elapsed().as_secs_f64()
        );
    }
    let spread = HeldTable::Records(Records(Arc::new(B2lSpreadRecords { ops })));
    Some((rounds, heads, hist, spread))
}

/// The `B3L_XOR` sends of `interactions` (the B2L tables' byte-table lookups).
fn xor_sends(v: Vec<stark::lookup::BusInteraction>) -> Vec<stark::lookup::BusInteraction> {
    v.into_iter()
        .filter(|i| i.bus_id == lean::XOR_BUS)
        .collect()
}

/// The B2L round and head chunks and their byte-table counts, every
/// compression filled wide (all round rows at once), then cut into chunks
/// held as `hold` says (records as narrow). The narrow fill's fallback.
pub(crate) fn b2l_fill_wide(
    program: &LfmProgram,
    records: &[super::blake2b_lean::B2lValues],
    hold: B3lHold,
) -> (Vec<HeldTable>, Vec<HeldTable>, TableHist) {
    use super::blake2b_lean as b2;
    let g = &program.groups.b2l;
    let n = g.real_rows;
    let shape = B3lShape::of_program(program);
    let (rw, hw) = (b2::round::NUM_COLUMNS, b2::head::NUM_COLUMNS);
    let (round_sends, head_sends) = (
        XorSends::of(b2::round_interactions()),
        XorSends::of(b2::head_interactions()),
    );
    let mut rounds_all = zeroed_fe_vec(b2::ROUNDS * n * rw);
    let mut heads_all = zeroed_fe_vec(n * hw);
    let fill = |k: usize, rrows: &mut [FE], hrow: &mut [FE], h: &mut TableHist| {
        let prep = &g.data[k * g.width..(k + 1) * g.width];
        b2::fill_compression(hrow, rrows, prep, &records[k]);
        if !round_sends.is_empty() {
            for r in rrows.chunks(rw) {
                round_sends.count(r, h);
            }
        }
        head_sends.count(hrow, h);
    };
    #[cfg(feature = "parallel")]
    let hist = {
        use rayon::prelude::*;
        rounds_all
            .par_chunks_mut(b2::ROUNDS * rw)
            .zip(heads_all.par_chunks_mut(hw))
            .enumerate()
            .fold(TableHist::default, |mut h, (k, (rrows, hrow))| {
                fill(k, rrows, hrow, &mut h);
                h
            })
            .reduce(TableHist::default, |a, b| a.merge(&b))
    };
    #[cfg(not(feature = "parallel"))]
    let hist = {
        let mut h = TableHist::default();
        for (k, (rrows, hrow)) in rounds_all
            .chunks_mut(b2::ROUNDS * rw)
            .zip(heads_all.chunks_mut(hw))
            .enumerate()
        {
            fill(k, rrows, hrow, &mut h);
        }
        h
    };
    let hold_b2 = if hold == B3lHold::Records {
        B3lHold::Narrow
    } else {
        hold
    };
    let chunked = |all: &[FE], width: usize, real: usize, chunks: &[usize]| -> Vec<HeldTable> {
        let mut start = 0usize;
        chunks
            .iter()
            .map(|&rows| {
                let c = chunk_of(all, width, real, start, rows);
                start += rows;
                HeldTable::from_rows(c.data, width, hold_b2)
            })
            .collect()
    };
    let b2l_rounds = chunked(&rounds_all, rw, b2::ROUNDS * n, shape.b2l_rounds());
    drop(rounds_all);
    let b2l_heads = chunked(&heads_all, hw, n, shape.b2l_heads());
    (b2l_rounds, b2l_heads, hist)
}

/// The bytes each `B2L_ROUND` column's values need: the tag, the halves and
/// the `S16`/`S15`/`S12` plane pieces four, the `S8` pieces two, the rest one
/// (the `S4` pieces, `ZX`'s top bits, carries, `MU`, `RND`, the one-hot `E`).
fn b2l_round_widths() -> Vec<u8> {
    use super::blake2b_lean::round as r;
    let mut w = vec![1u8; r::NUM_COLUMNS];
    w[r::TAG] = 4;
    // The incoming halves and planes and the message: `AI..G0`.
    for c in w.iter_mut().take(r::G0).skip(r::AI) {
        *c = 4;
    }
    for g in 0..8 {
        let base = r::g_base(g);
        for c in w.iter_mut().skip(base).take(20) {
            *c = 4; // A1, C1, A2, C2, D1X
        }
        for h in 0..2 {
            w[base + r::B1X + 4 * h] = 4;
            w[base + r::B1X + 4 * h + 1] = 4;
        }
        for c in w.iter_mut().skip(base + r::D2X).take(8) {
            *c = 2;
        }
        for c in w.iter_mut().skip(base + r::ZX).take(4) {
            *c = 4;
        }
    }
    w
}

/// The bytes each `B2L_HEAD` column's values need: addresses and the
/// canonicity inverses eight, the tag, `v12`'s halves, the read counts and
/// the counter transition four, everything else one (bytes, flags, the
/// counter carry).
fn b2l_head_widths() -> Vec<u8> {
    use super::blake2b_lean::head as h;
    let mut w = vec![1u8; h::NUM_COLUMNS];
    w[h::TAG] = 4;
    w[h::V12] = 4;
    w[h::V12 + 1] = 4;
    // `HADDR`, `MADDR`, `OADDR`: sixteen addresses.
    for c in w.iter_mut().take(h::OCNT).skip(h::HADDR) {
        *c = 8;
    }
    for c in w.iter_mut().skip(h::OCNT).take(4) {
        *c = 4;
    }
    w[h::TADDR] = 8;
    w[h::TCNT] = 4;
    for j in 0..2 {
        w[h::RADDR + j] = 8;
        w[h::RCNT + j] = 4;
    }
    for c in w.iter_mut().skip(h::CG).take(16) {
        *c = 8;
    }
    w[h::CADDR] = 8;
    w[h::DT] = 4;
    w
}

/// The B2L round and head chunks filled block by block straight into their
/// narrow columns ([`fill_narrow`]), blocks in parallel, with their
/// byte-table counts: no wide copy of the table is ever held. A round block
/// fills each compression that reaches into it and keeps (and counts) its
/// rows there; a head block computes each compression's final state natively.
/// `None` when a value does not fit its column's width.
pub(crate) fn b2l_fill_narrow(
    program: &LfmProgram,
    records: &[super::blake2b_lean::B2lValues],
) -> Option<(Vec<HeldTable>, Vec<HeldTable>, TableHist)> {
    use super::blake2b_lean as b2;
    let g = &program.groups.b2l;
    let n = g.real_rows;
    let shape = B3lShape::of_program(program);
    let rw = b2::round::NUM_COLUMNS;
    let round_sends = XorSends::of(b2::round_interactions());
    let prep = |k: usize| &g.data[k * g.width..(k + 1) * g.width];
    let total = b2::ROUNDS * n;
    let mut hist = TableHist::default();
    let widths = b2l_round_widths();
    let mut rounds = Vec::with_capacity(shape.b2l_rounds().len());
    let mut start = 0usize;
    for &size in shape.b2l_rounds() {
        let chunk_start = start;
        let (packed, part) = fill_narrow(size, &widths, |first, len, scratch, hists| {
            let lo = chunk_start + first;
            let hi = (lo + len).min(total);
            let written = (hi.saturating_sub(lo) * rw).min(scratch.len());
            scratch[written..].iter_mut().for_each(|v| *v = FE::zero());
            if lo >= hi {
                return;
            }
            let mut rows = zeroed_fe_vec(b2::ROUNDS * rw);
            let (k_lo, k_hi) = (lo / b2::ROUNDS, hi.div_ceil(b2::ROUNDS));
            for (k, record) in records.iter().enumerate().take(k_hi).skip(k_lo) {
                b2::fill_compression_rounds(&mut rows, prep(k), record);
                for (r, row) in rows.chunks(rw).enumerate() {
                    let global = b2::ROUNDS * k + r;
                    if (lo..hi).contains(&global) {
                        round_sends.count(row, &mut hists.counted);
                        let at = (global - lo) * rw;
                        scratch[at..at + rw].copy_from_slice(row);
                    }
                }
            }
        })?;
        hist = hist.merge(&part);
        rounds.push(HeldTable::Narrow(packed));
        start += size;
    }
    let t_heads = std::time::Instant::now();
    let (heads, part) = b2l_heads_narrow(program, records)?;
    if math::trace::on("b2lfill") {
        eprintln!(
            "B2L FILL narrow: heads {:.3}",
            t_heads.elapsed().as_secs_f64()
        );
    }
    Some((rounds, heads, hist.merge(&part)))
}

/// The B2L head chunks filled block by block straight into their narrow
/// columns, blocks in parallel, each compression's final state computed
/// natively, with their byte-table counts. `None` when a value does not fit
/// its column's width.
fn b2l_heads_narrow(
    program: &LfmProgram,
    records: &[super::blake2b_lean::B2lValues],
) -> Option<(Vec<HeldTable>, TableHist)> {
    use super::blake2b_lean as b2;
    let g = &program.groups.b2l;
    let n = g.real_rows;
    let shape = B3lShape::of_program(program);
    let hw = b2::head::NUM_COLUMNS;
    let head_sends = XorSends::of(b2::head_interactions());
    let prep = |k: usize| &g.data[k * g.width..(k + 1) * g.width];
    let mut hist = TableHist::default();
    let widths = b2l_head_widths();
    let mut heads = Vec::with_capacity(shape.b2l_heads().len());
    let mut start = 0usize;
    for &size in shape.b2l_heads() {
        let chunk_start = start;
        let (packed, part) = fill_narrow_turns(
            size,
            &widths,
            HEAD_BLOCKS_PER_TURN,
            |first, len, scratch, hists| {
                let lo = chunk_start + first;
                let hi = (lo + len).min(n);
                // Every row zeroed before its fill (a head fill leaves one of
                // `CZ`/`CG` unwritten a felt), the padding rows too.
                scratch.iter_mut().for_each(|v| *v = FE::zero());
                for k in lo..hi {
                    let row = &mut scratch[(k - lo) * hw..(k - lo + 1) * hw];
                    b2::fill_compression_head_uninverted(row, prep(k), &records[k]);
                }
                lean::invert_head_witnesses(scratch, hw, b2::head::CG, 16);
                for row in scratch[..hi.saturating_sub(lo) * hw].chunks_exact(hw) {
                    head_sends.count(row, &mut hists.counted);
                }
            },
        )?;
        hist = hist.merge(&part);
        heads.push(HeldTable::Narrow(packed));
        start += size;
    }
    Some((heads, hist))
}

/// The `B2L_SPREAD` table of a program's B2L rounds: every round's spread
/// lookups counted (each compression's rounds refilled natively, in
/// parallel), held as `hold` says (records as narrow).
pub(crate) fn b2l_spread_table(
    program: &LfmProgram,
    records: &[super::blake2b_lean::B2lValues],
    hold: B3lHold,
) -> HeldTable {
    use super::blake2b_lean as b2;
    let g = &program.groups.b2l;
    let hist = spread_hist(records.len(), |k, h| {
        b2::count_compression_spread(&g.data[k * g.width..(k + 1) * g.width], &records[k], h);
    });
    let data: Vec<FE> = b2::spread_rows(&hist)
        .iter()
        .flat_map(|r| r.map(FE::from))
        .collect();
    let hold = if hold == B3lHold::Records {
        B3lHold::Narrow
    } else {
        hold
    };
    HeldTable::from_rows(data, b2::spread::NUM_COLUMNS, hold)
}

/// Rows `[start, start + rows)` of a row-major `width`-wide matrix whose
/// first `real` rows are `data`'s, the rest zero.
fn chunk_of(data: &[FE], width: usize, real: usize, start: usize, rows: usize) -> ColumnGroup {
    let end = (start + rows).min(real.max(start));
    let from = start.min(real);
    let mut out = data[from * width..end.min(real).max(from) * width].to_vec();
    out.resize(rows * width, FE::zero());
    ColumnGroup {
        width,
        real_rows: end - start,
        padded_rows: rows,
        data: out,
    }
}

/// Return the preprocessed prefixes in proof table order. These must equal the prefixes
/// [`build_b3l_traces`] fills, so the prepared opening authenticates those same rows.
pub fn b3l_prep_groups(program: &LfmProgram) -> Vec<ColumnGroup> {
    let shape = B3lShape::of_program(program);
    if shape.is_empty() {
        return Vec::new();
    }
    let n = program.groups.b3l.real_rows;
    let mut out = Vec::with_capacity(shape.num_tables());
    let mut start = 0usize;
    for &rows in &shape.rounds {
        let mut data = Vec::with_capacity(rows * round::PREP_WIDTH);
        for i in start..start + rows {
            data.extend(round_prep(i, n).map(FE::from));
        }
        let real = (l::ROUNDS * n).saturating_sub(start).min(rows);
        out.push(ColumnGroup {
            width: round::PREP_WIDTH,
            real_rows: real,
            padded_rows: rows,
            data,
        });
        start += rows;
    }
    let g = &program.groups.b3l;
    let mut start = 0usize;
    for &rows in &shape.heads {
        out.push(chunk_of(&g.data, g.width, g.real_rows, start, rows));
        start += rows;
    }
    let n2 = program.groups.b2l.real_rows;
    let mut start = 0usize;
    for &rows in shape.b2l_rounds() {
        let width = super::blake2b_lean::round::PREP_WIDTH;
        let mut data = Vec::with_capacity(rows * width);
        for i in start..start + rows {
            data.extend(b2l_round_prep(i, n2).map(FE::from));
        }
        let real = (super::blake2b_lean::ROUNDS * n2)
            .saturating_sub(start)
            .min(rows);
        out.push(ColumnGroup {
            width,
            real_rows: real,
            padded_rows: rows,
            data,
        });
        start += rows;
    }
    let g = &program.groups.b2l;
    let mut start = 0usize;
    for &rows in shape.b2l_heads() {
        out.push(chunk_of(&g.data, g.width, g.real_rows, start, rows));
        start += rows;
    }
    let cols = lean::table_prep_columns();
    let mut data = Vec::with_capacity(table::ROWS * table::PREP_WIDTH);
    for r in 0..table::ROWS {
        data.extend(cols.iter().map(|c| c[r]));
    }
    out.push(ColumnGroup {
        width: table::PREP_WIDTH,
        real_rows: table::ROWS,
        padded_rows: table::ROWS,
        data,
    });
    if shape.has_spread() {
        use super::blake2b_lean::spread;
        out.push(ColumnGroup {
            width: spread::PREP_WIDTH,
            real_rows: spread::ROWS,
            padded_rows: spread::ROWS,
            data: super::blake2b_lean::spread_prep_data(),
        });
    }
    for (g, chunks) in [
        (&program.groups.mux, &shape.muxes),
        (&program.groups.cap, &shape.caps),
        (&program.groups.cap_read, &shape.cap_reads),
    ] {
        let mut start = 0usize;
        for &rows in chunks {
            out.push(chunk_of(&g.data, g.width, g.real_rows, start, rows));
            start += rows;
        }
    }
    out
}

/// The cap tables' constraint set and whether their node read is dropped:
/// today's, or a test's mutant.
fn cap_mutant() -> (CapConstraints, bool) {
    #[cfg(test)]
    if let Some(m) = test_cap::get() {
        return (
            CapConstraints {
                drop_real_gate: m.drop_real_gate,
            },
            m.drop_node_read,
        );
    }
    (CapConstraints::default(), false)
}

/// A program's `LEAN_CAP` and `LEAN_CAP_READ` chunks, in table order, from
/// its cap records: a table row is the program's instruction row, then its
/// node's word and `M`, the number of reads of `(tag, index)` among the read
/// records; a read row is its instruction row, then the tag, the index and
/// the word. Rows past the last instruction zero. Held wide.
///
/// A read record naming no table row counts nowhere (an honest execution
/// has none; a tampered one leaves the lookup unbalanced).
pub fn build_cap_tables(
    program: &LfmProgram,
    nodes: &[LfmWord],
    reads: &[CapReadRow],
) -> (Vec<HeldTable>, Vec<HeldTable>) {
    let shape = B3lShape::of_program(program);
    let (g, gr) = (&program.groups.cap, &program.groups.cap_read);
    assert_eq!(
        (nodes.len(), reads.len()),
        (g.real_rows, gr.real_rows),
        "one LEAN_CAP record a node and one LEAN_CAP_READ record a read: the executor and the \
         compiler disagree"
    );
    // Each table's first row, by tag: tables are tagged 0, 1, … in row order
    // and a table's rows indexed from 0 (the validator's check 11).
    use math::field::traits::IsPrimeField;
    let at = |row: usize, col: usize| GoldilocksField::canonical(g.at(row, col).value());
    let starts: Vec<usize> = (0..g.real_rows)
        .filter(|&row| at(row, super::layout::cap::INDEX) == 0)
        .collect();
    let mut counts = vec![0u64; g.real_rows];
    for r in reads {
        let (tag, index) = (r.tag.canonical(), r.index.canonical());
        let row = usize::try_from(tag)
            .ok()
            .and_then(|t| starts.get(t))
            .and_then(|&s| usize::try_from(index).ok().map(|i| s + i))
            .filter(|&row| {
                row < g.real_rows
                    && at(row, super::layout::cap::TAG) == tag
                    && at(row, super::layout::cap::INDEX) == index
            });
        if let Some(row) = row {
            counts[row] += 1;
        }
    }
    let fill_table = |rows: usize, start: usize| {
        let width = cap::NUM_COLUMNS;
        let mut data = zeroed_fe_vec(rows * width);
        for (r, row) in data.chunks_mut(width).enumerate() {
            let k = start + r;
            if k >= nodes.len() {
                break;
            }
            row[..cap::PREP_WIDTH].copy_from_slice(&g.data[k * g.width..(k + 1) * g.width]);
            row[cap::W0..cap::W0 + 4].copy_from_slice(&nodes[k]);
            row[cap::M] = FE::from(counts[k]);
        }
        HeldTable::from_rows(data, width, B3lHold::Wide)
    };
    let fill_read = |rows: usize, start: usize| {
        let width = cap_read::NUM_COLUMNS;
        let mut data = zeroed_fe_vec(rows * width);
        for (r, row) in data.chunks_mut(width).enumerate() {
            let k = start + r;
            if k >= reads.len() {
                break;
            }
            row[..cap_read::PREP_WIDTH].copy_from_slice(&gr.data[k * gr.width..(k + 1) * gr.width]);
            let rec = &reads[k];
            row[cap_read::TAG] = rec.tag;
            row[cap_read::INDEX] = rec.index;
            row[cap_read::OUT0..cap_read::OUT0 + 4].copy_from_slice(&rec.out);
        }
        HeldTable::from_rows(data, width, B3lHold::Wide)
    };
    let mut start = 0usize;
    let tables = shape
        .caps
        .iter()
        .map(|&rows| {
            let t = fill_table(rows, start);
            start += rows;
            t
        })
        .collect();
    let mut start = 0usize;
    let reads = shape
        .cap_reads
        .iter()
        .map(|&rows| {
            let t = fill_read(rows, start);
            start += rows;
            t
        })
        .collect();
    (tables, reads)
}

/// The mux tables' constraint set: today's, or a test's mutant.
fn mux_constraints() -> MuxConstraints {
    MuxConstraints::default()
}

/// A program's `LEAN_MUX` chunks from its mux records, in table order: each
/// row the program's instruction group, then the bit and the arms' and the
/// chosen word's lanes; the rows past the last instruction zero. Held wide.
pub fn build_mux_tables(program: &LfmProgram, records: &[MuxRow]) -> Vec<HeldTable> {
    let shape = B3lShape::of_program(program);
    let g = &program.groups.mux;
    assert_eq!(
        records.len(),
        g.real_rows,
        "one LEAN_MUX record a mux row: the executor and the compiler disagree"
    );
    let width = mux::NUM_COLUMNS;
    let mut start = 0usize;
    let mut out = Vec::with_capacity(shape.muxes.len());
    for &rows in &shape.muxes {
        let mut data = zeroed_fe_vec(rows * width);
        let fill = |(r, row): (usize, &mut [FE])| {
            let k = start + r;
            if k >= records.len() {
                return;
            }
            row[..mux::PREP_WIDTH].copy_from_slice(&g.data[k * g.width..(k + 1) * g.width]);
            let rec = &records[k];
            row[mux::BIT] = rec.bit;
            row[mux::INL0..mux::INL0 + 4].copy_from_slice(&rec.in_l);
            row[mux::INR0..mux::INR0 + 4].copy_from_slice(&rec.in_r);
            row[mux::OUT0..mux::OUT0 + 4].copy_from_slice(&rec.out);
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            data.par_chunks_mut(width).enumerate().for_each(fill);
        }
        #[cfg(not(feature = "parallel"))]
        data.chunks_mut(width).enumerate().for_each(fill);
        out.push(HeldTable::from_rows(data, width, B3lHold::Wide));
        start += rows;
    }
    out
}

/// Fill lean tables from the executor's compression records. Fill a straddling compression in each
/// affected round chunk and count its lookups only in the chunk containing round zero.
pub fn build_b3l_traces(program: &LfmProgram, records: &[B3lValues]) -> Option<B3lTraces> {
    build_b3l_traces_held(program, records, fill_hold())
}

/// [`build_b3l_traces`] under `hold`.
pub fn build_b3l_traces_held(
    program: &LfmProgram,
    records: &[B3lValues],
    hold: B3lHold,
) -> Option<B3lTraces> {
    let g = &program.groups.b3l;
    let n = g.real_rows;
    assert_eq!(
        records.len(),
        n,
        "one B3L_HEAD record a compression: the executor and the compiler disagree"
    );
    if n == 0 {
        return None;
    }
    let shape = B3lShape::of_program(program);
    let consts = |k: usize| head_consts(g, k);
    // The card's path: the round chunks held as their records (the card fills
    // them), the heads and the byte table narrow.
    if hold == B3lHold::Records
        && let Some(traces) = fill_records(n, &shape, &consts, records)
    {
        return Some(traces);
    }
    // The production path: every chunk filled block by block straight into its
    // narrow columns, blocks in parallel. Falls back to the path below if a
    // value outgrows its column's width (never on an honest fill).
    if hold == B3lHold::Narrow
        && let Some(traces) = fill_narrow_direct(n, &shape, &consts, records)
    {
        return Some(traces);
    }
    let mut hist = TableHist::default();

    // The round chunks.
    let mut rounds = Vec::with_capacity(shape.rounds.len());
    let mut start = 0usize;
    for &size in &shape.rounds {
        let end = (start + size).min(l::ROUNDS * n);
        let mut data = zeroed_fe_vec(size * round::NUM_COLUMNS);
        if start < end {
            let (k_lo, k_hi) = (start / l::ROUNDS, end.div_ceil(l::ROUNDS));
            let fill = |k: usize, rows: &mut [FE], hist: &mut TableHist| {
                let (_, block_len, flags) = consts(k);
                let mut scratch = TableHist::default();
                // Count a compression's lookups in the chunk that holds its
                // first round only.
                let counted = if l::ROUNDS * k >= start {
                    hist
                } else {
                    &mut scratch
                };
                lean::fill_rounds(
                    rows,
                    l::tag_for_row(k),
                    &records[k],
                    block_len,
                    flags,
                    None,
                    l::ROUNDS,
                    counted,
                );
            };
            let mut buf = zeroed_fe_vec((k_hi - k_lo) * l::ROUNDS * round::NUM_COLUMNS);
            #[cfg(feature = "parallel")]
            let part = {
                use rayon::prelude::*;
                buf.par_chunks_mut(l::ROUNDS * round::NUM_COLUMNS)
                    .enumerate()
                    .fold(TableHist::default, |mut h, (i, rows)| {
                        fill(k_lo + i, rows, &mut h);
                        h
                    })
                    .reduce(TableHist::default, |a, b| a.merge(&b))
            };
            #[cfg(not(feature = "parallel"))]
            let part = {
                let mut h = TableHist::default();
                for (i, rows) in buf.chunks_mut(l::ROUNDS * round::NUM_COLUMNS).enumerate() {
                    fill(k_lo + i, rows, &mut h);
                }
                h
            };
            hist = hist.merge(&part);
            let skip = start - l::ROUNDS * k_lo;
            let rows = end - start;
            data[..rows * round::NUM_COLUMNS].copy_from_slice(
                &buf[skip * round::NUM_COLUMNS..(skip + rows) * round::NUM_COLUMNS],
            );
        }
        rounds.push(HeldTable::from_rows(data, round::NUM_COLUMNS, hold));
        start += size;
    }

    // The head chunks: one row a compression. Its final state is the round
    // chain's, recomputed (seven rounds on the host: the rows are not kept).
    let mut heads = Vec::with_capacity(shape.heads.len());
    let mut start = 0usize;
    for &size in &shape.heads {
        // A chunk wholly past the last compression (a padded tier, design B change U) holds
        // padding rows only: no live row, never an underflow.
        let end = (start + size).min(n).max(start);
        let mut data = zeroed_fe_vec(size * head::NUM_COLUMNS);
        let fill = |k: usize, hrow: &mut [FE], hist: &mut TableHist| {
            let (prep, block_len, flags) = consts(k);
            let fs = lean::final_state(&records[k], block_len, flags);
            lean::fill_head(hrow, prep, &records[k], &fs, hist);
        };
        let live = &mut data[..(end - start) * head::NUM_COLUMNS];
        #[cfg(feature = "parallel")]
        let part = {
            use rayon::prelude::*;
            live.par_chunks_mut(head::NUM_COLUMNS)
                .enumerate()
                .fold(TableHist::default, |mut h, (i, row)| {
                    fill(start + i, row, &mut h);
                    h
                })
                .reduce(TableHist::default, |a, b| a.merge(&b))
        };
        #[cfg(not(feature = "parallel"))]
        let part = {
            let mut h = TableHist::default();
            for (i, row) in live.chunks_mut(head::NUM_COLUMNS).enumerate() {
                fill(start + i, row, &mut h);
            }
            h
        };
        hist = hist.merge(&part);
        heads.push(HeldTable::from_rows(data, head::NUM_COLUMNS, hold));
        start += size;
    }

    let table = lean::table_trace(&hist);
    let table = match hold {
        B3lHold::Wide => HeldTable::Wide(Box::new(table)),
        B3lHold::Narrow | B3lHold::Records => {
            let width = table::NUM_COLUMNS;
            HeldTable::from_rows(table.main_table.row_major_data().to_vec(), width, hold)
        }
    };
    Some(B3lTraces {
        rounds,
        heads,
        b2l_rounds: Vec::new(),
        b2l_heads: Vec::new(),
        spread: None,
        table,
        muxes: Vec::new(),
        caps: Vec::new(),
        cap_reads: Vec::new(),
    })
}

/// Rows a narrow fill writes at once: a block's wide scratch stays in cache.
const BLOCK_ROWS: usize = 1 << 9;

/// Rows of a block written to their columns at once (a tile of round rows is
/// 24 KB wide).
const WRITE_TILE: usize = 8;

/// The fewest blocks a worker fills in one turn: each turn starts a fresh
/// count of the byte table (2^16 entries an operation) and ends merging it,
/// so a turn must be many compressions long.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const BLOCKS_PER_WORKER_TURN: usize = 32;

/// [`BLOCKS_PER_WORKER_TURN`] for narrow head chunks: a head row is one
/// compression, so 32 blocks a turn left a 2^18-row chunk 16 turns, the fill
/// on 16 of the pool's threads past the level's execution.
const HEAD_BLOCKS_PER_TURN: usize = 4;

/// The fewest compressions the records path counts in one turn, for the same
/// reason.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const COMPRESSIONS_PER_COUNT_TURN: usize = 1 << 12;

/// The bytes each round column's values need: tags and the word cells
/// (`a`, `c` inputs, the message) four, everything else one (bytes, nibbles,
/// bits, `MU`, `RND`).
fn round_widths() -> Vec<u8> {
    let mut w = vec![1u8; round::NUM_COLUMNS];
    w[round::TAG] = 4;
    for i in 0..4 {
        w[round::IA + i] = 4;
        w[round::IC + i] = 4;
    }
    for k in 0..16 {
        w[round::M + k] = 4;
    }
    w
}

/// The bytes each head column's values need: addresses eight, tags and read
/// counts four, the `h` limbs two, the canonicity inverses eight, the rest
/// one.
fn head_widths() -> Vec<u8> {
    let mut w = vec![1u8; head::NUM_COLUMNS];
    w[l::TAG] = 4;
    for j in 0..l::DIGEST_WORDS {
        w[l::haddr(j)] = 8;
        w[l::oaddr(j)] = 8;
        w[l::raddr(j)] = 8;
        w[l::ocnt(j)] = 4;
        w[l::rcnt(j)] = 4;
    }
    for j in 0..l::LANE_WORDS {
        w[l::maddr(j)] = 8;
    }
    for k in 0..8 {
        w[head::HL + k] = 2;
        w[head::CG + k] = 8;
    }
    w
}

/// `rows` rows of `widths.len()` columns, filled [`BLOCK_ROWS`] at a time by
/// `fill(first_row, rows, scratch, hists)` into a wide scratch and written
/// straight into narrow columns at `widths`, blocks in parallel. The scratch
/// and the counts are a worker's, reused block after block: `fill` must write
/// every cell of the scratch's first `rows` rows. Returns the columns and the
/// counts of every block (`hists.counted`, merged once a worker); `None` when
/// a value does not fit its column's width.
fn fill_narrow<Fill>(
    rows: usize,
    widths: &[u8],
    fill: Fill,
) -> Option<(multilinear::narrow::NarrowColumns, TableHist)>
where
    Fill: Fn(usize, usize, &mut [FE], &mut FillHists) + Sync,
{
    fill_narrow_turns(rows, widths, BLOCKS_PER_WORKER_TURN, fill)
}

/// [`fill_narrow`] with `turn` blocks the fewest a worker fills in one turn.
/// The columns are written by row and the counts summed, so any `turn` gives
/// the same columns and counts.
fn fill_narrow_turns<Fill>(
    rows: usize,
    widths: &[u8],
    #[cfg_attr(not(feature = "parallel"), allow(unused_variables))] turn: usize,
    fill: Fill,
) -> Option<(multilinear::narrow::NarrowColumns, TableHist)>
where
    Fill: Fn(usize, usize, &mut [FE], &mut FillHists) + Sync,
{
    use math::field::traits::IsPrimeField;
    let cols = widths.len();
    let total: usize = widths.iter().map(|&w| rows * w as usize).sum();
    let mut data = vec![0u8; total];
    // Each column's bytes, cut into its blocks' segments; then by block.
    let num_blocks = rows.div_ceil(BLOCK_ROWS);
    let mut by_block: Vec<Vec<&mut [u8]>> =
        (0..num_blocks).map(|_| Vec::with_capacity(cols)).collect();
    let mut rest = data.as_mut_slice();
    for &w in widths {
        let (column, tail) = rest.split_at_mut(rows * w as usize);
        for (b, segment) in column.chunks_mut(BLOCK_ROWS * w as usize).enumerate() {
            by_block[b].push(segment);
        }
        rest = tail;
    }
    // A worker's state: its counts and its scratch, one block's rows wide.
    let fresh = || (FillHists::new(), zeroed_fe_vec(BLOCK_ROWS * cols));
    let one = |(mut hists, mut scratch): (FillHists, Vec<FE>),
               (b, mut segments): (usize, Vec<&mut [u8]>)|
     -> Option<(FillHists, Vec<FE>)> {
        let first = b * BLOCK_ROWS;
        let len = BLOCK_ROWS.min(rows - first);
        let scratch_rows = &mut scratch[..len * cols];
        fill(first, len, scratch_rows, &mut hists);
        // Tile by tile: a tile's rows stay in the first-level cache while
        // every column takes its share of them, each written at its width.
        let canon =
            |r: usize, c: usize| GoldilocksField::canonical(scratch_rows[r * cols + c].value());
        for t0 in (0..len).step_by(WRITE_TILE) {
            let t1 = (t0 + WRITE_TILE).min(len);
            for (c, (segment, &w)) in segments.iter_mut().zip(widths).enumerate() {
                match w {
                    1 => {
                        for r in t0..t1 {
                            let v = canon(r, c);
                            if v > u8::MAX as u64 {
                                return None;
                            }
                            segment[r] = v as u8;
                        }
                    }
                    2 => {
                        for r in t0..t1 {
                            let v = canon(r, c);
                            if v > u16::MAX as u64 {
                                return None;
                            }
                            segment[2 * r..2 * r + 2].copy_from_slice(&(v as u16).to_le_bytes());
                        }
                    }
                    4 => {
                        for r in t0..t1 {
                            let v = canon(r, c);
                            if v > u32::MAX as u64 {
                                return None;
                            }
                            segment[4 * r..4 * r + 4].copy_from_slice(&(v as u32).to_le_bytes());
                        }
                    }
                    8 => {
                        for r in t0..t1 {
                            segment[8 * r..8 * r + 8].copy_from_slice(&canon(r, c).to_le_bytes());
                        }
                    }
                    w => {
                        let w = w as usize;
                        for r in t0..t1 {
                            let v = canon(r, c);
                            if w < 8 && v >> (8 * w) != 0 {
                                return None;
                            }
                            segment[r * w..(r + 1) * w].copy_from_slice(&v.to_le_bytes()[..w]);
                        }
                    }
                }
            }
        }
        Some((hists, scratch))
    };
    #[cfg(feature = "parallel")]
    let hist = {
        use rayon::prelude::*;
        by_block
            .into_par_iter()
            .enumerate()
            .with_min_len(turn)
            .try_fold(fresh, one)
            .map(|state| state.map(|(hists, _)| hists.counted))
            .try_reduce(TableHist::default, |a, b| Some(a.merge(&b)))?
    };
    #[cfg(not(feature = "parallel"))]
    let hist = {
        let mut state = fresh();
        for item in by_block.into_iter().enumerate() {
            state = one(state, item)?;
        }
        state.0.counted
    };
    let packed = multilinear::narrow::NarrowColumns::from_parts(rows, widths.to_vec(), data)
        .expect("whole columns");
    Some((packed, hist))
}

/// [`build_b3l_traces_held`]'s narrow production path: each round and head
/// chunk filled with [`fill_narrow`]. A round block fills each compression
/// that reaches into it and keeps its rows there; a compression's lookups are
/// counted by the block holding its first round, a head row's by its own.
fn fill_narrow_direct<'p>(
    n: usize,
    shape: &B3lShape,
    consts: &(dyn Fn(usize) -> (&'p [FE], u32, u32) + Sync),
    records: &[B3lValues],
) -> Option<B3lTraces> {
    let total = l::ROUNDS * n;
    let widths = round_widths();
    let mut hist = TableHist::default();
    let mut rounds = Vec::with_capacity(shape.rounds.len());
    let mut start = 0usize;
    for &size in &shape.rounds {
        let chunk_start = start;
        let (packed, part) = fill_narrow(size, &widths, |first, len, scratch, hists| {
            let lo = chunk_start + first;
            let hi = (lo + len).min(total);
            fill_round_rows(lo, hi, scratch, hists, |k| {
                let (_, block_len, flags) = consts(k);
                (records[k], block_len, flags, l::tag_for_row(k))
            });
        })?;
        hist = hist.merge(&part);
        rounds.push(HeldTable::Narrow(packed));
        start += size;
    }
    let widths = head_widths();
    let width = head::NUM_COLUMNS;
    let mut heads = Vec::with_capacity(shape.heads.len());
    let mut start = 0usize;
    for &size in &shape.heads {
        let chunk_start = start;
        let (packed, part) = fill_narrow(size, &widths, |first, len, scratch, hists| {
            let lo = chunk_start + first;
            let hi = (lo + len).min(n);
            // The scratch is the worker's last block's: every row zeroed
            // before its fill, the padding rows past the last compression too.
            scratch.iter_mut().for_each(|v| *v = FE::zero());
            for (k, record) in records.iter().enumerate().take(hi).skip(lo) {
                let (prep, block_len, flags) = consts(k);
                let fs = lean::final_state(record, block_len, flags);
                let at = (k - lo) * width;
                lean::fill_head_uninverted(
                    &mut scratch[at..at + width],
                    prep,
                    record,
                    &fs,
                    &mut hists.counted,
                );
            }
            lean::invert_heads(scratch);
        })?;
        hist = hist.merge(&part);
        heads.push(HeldTable::Narrow(packed));
        start += size;
    }
    let table = lean::table_trace(&hist);
    let table = HeldTable::from_rows(
        table.main_table.row_major_data().to_vec(),
        table::NUM_COLUMNS,
        B3lHold::Narrow,
    );
    Some(B3lTraces {
        rounds,
        heads,
        b2l_rounds: Vec::new(),
        b2l_heads: Vec::new(),
        spread: None,
        table,
        muxes: Vec::new(),
        caps: Vec::new(),
        cap_reads: Vec::new(),
    })
}

/// A compression's record as the round table's fill reads it: `values`,
/// its block length and flags (`consts`), and the tag of compression `k`.
fn round_op(k: usize, values: &B3lValues, block_len: u32, flags: u32) -> B3lRoundOp {
    B3lRoundOp {
        h: values.h,
        m: values.message(),
        block_len,
        flags,
        tag: l::tag_for_row(k),
    }
}

/// Compression `k`'s round lookups counted into `hist` (its seven round rows
/// written into `rows`, a scratch of seven rows, and dropped).
fn count_rounds(
    k: usize,
    values: &B3lValues,
    block_len: u32,
    flags: u32,
    rows: &mut [FE],
    hist: &mut TableHist,
) {
    lean::fill_rounds(
        rows,
        l::tag_for_row(k),
        values,
        block_len,
        flags,
        None,
        l::ROUNDS,
        hist,
    );
}

/// The round chunks of `shape` held as the compressions that reach into
/// each, `ops(k_lo, k_hi)` giving a chunk's compressions `k_lo .. k_hi`.
fn round_chunks_as_records(
    n: usize,
    shape: &B3lShape,
    mut ops: impl FnMut(usize, usize) -> (std::sync::Arc<Vec<B3lRoundOp>>, usize, usize),
) -> Vec<HeldTable> {
    let total = l::ROUNDS * n;
    let mut rounds = Vec::with_capacity(shape.rounds.len());
    let mut start = 0usize;
    for &size in &shape.rounds {
        let end = (start + size).min(total);
        let (k_lo, k_hi) = if start < end {
            (start / l::ROUNDS, end.div_ceil(l::ROUNDS))
        } else {
            (n, n)
        };
        let (ops, lo, hi) = ops(k_lo, k_hi);
        let skip = start.saturating_sub(l::ROUNDS * k_lo);
        rounds.push(HeldTable::Records(multilinear::records::Records(
            std::sync::Arc::new(B3lRoundRecords {
                ops,
                lo,
                hi,
                skip,
                rows: size,
            }),
        )));
        start += size;
    }
    rounds
}

/// The head chunks of `shape` filled narrow from `records`, with the counts
/// of their lookups; `None` when a value does not fit its column's width.
fn fill_heads_narrow<'p>(
    n: usize,
    shape: &B3lShape,
    consts: &(dyn Fn(usize) -> (&'p [FE], u32, u32) + Sync),
    records: &[B3lValues],
) -> Option<(Vec<HeldTable>, TableHist)> {
    let widths = head_widths();
    let width = head::NUM_COLUMNS;
    let mut hist = TableHist::default();
    let mut heads = Vec::with_capacity(shape.heads.len());
    let mut start = 0usize;
    for &size in &shape.heads {
        let chunk_start = start;
        let (packed, part) = fill_narrow_turns(
            size,
            &widths,
            HEAD_BLOCKS_PER_TURN,
            |first, len, scratch, hists| {
                let lo = chunk_start + first;
                let hi = (lo + len).min(n);
                // The scratch is the worker's last block's: every row zeroed
                // before its fill, the padding rows past the last compression too.
                scratch.iter_mut().for_each(|v| *v = FE::zero());
                for (k, record) in records.iter().enumerate().take(hi).skip(lo) {
                    let (prep, block_len, flags) = consts(k);
                    let fs = lean::final_state(record, block_len, flags);
                    let at = (k - lo) * width;
                    lean::fill_head_uninverted(
                        &mut scratch[at..at + width],
                        prep,
                        record,
                        &fs,
                        &mut hists.counted,
                    );
                }
                lean::invert_heads(scratch);
            },
        )?;
        hist = hist.merge(&part);
        heads.push(HeldTable::Narrow(packed));
        start += size;
    }
    Some((heads, hist))
}

/// The byte table over every lookup's count, held narrow.
fn byte_table(hist: &TableHist) -> HeldTable {
    let table = lean::table_trace(hist);
    HeldTable::from_rows(
        table.main_table.row_major_data().to_vec(),
        table::NUM_COLUMNS,
        B3lHold::Narrow,
    )
}

/// [`build_b3l_traces_held`]'s records path: each round chunk held as the
/// compressions that reach into it, the byte table's counts made on the host
/// from every compression once (its rows written to a scratch and dropped),
/// the head chunks filled narrow.
fn fill_records<'p>(
    n: usize,
    shape: &B3lShape,
    consts: &(dyn Fn(usize) -> (&'p [FE], u32, u32) + Sync),
    records: &[B3lValues],
) -> Option<B3lTraces> {
    let op_of = |k: usize| {
        let (_, block_len, flags) = consts(k);
        round_op(k, &records[k], block_len, flags)
    };
    let rounds = round_chunks_as_records(n, shape, |k_lo, k_hi| {
        #[cfg(feature = "parallel")]
        let ops: Vec<_> = {
            use rayon::prelude::*;
            (k_lo..k_hi)
                .into_par_iter()
                .with_min_len(1 << 12)
                .map(op_of)
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let ops: Vec<_> = (k_lo..k_hi).map(op_of).collect();
        let len = ops.len();
        (std::sync::Arc::new(ops), 0, len)
    });
    // The byte table counts every compression's round lookups once.
    let count = |k: usize, rows: &mut Vec<FE>, hist: &mut TableHist| {
        let (_, block_len, flags) = consts(k);
        count_rounds(k, &records[k], block_len, flags, rows, hist);
    };
    #[cfg(feature = "parallel")]
    let hist = {
        use rayon::prelude::*;
        // A turn is many compressions long: each starts a fresh count of the
        // byte table and ends merging it ([`BLOCKS_PER_WORKER_TURN`]'s reason).
        (0..n)
            .into_par_iter()
            .with_min_len(COMPRESSIONS_PER_COUNT_TURN)
            .fold(
                || {
                    (
                        TableHist::default(),
                        zeroed_fe_vec(l::ROUNDS * round::NUM_COLUMNS),
                    )
                },
                |(mut hist, mut rows), k| {
                    count(k, &mut rows, &mut hist);
                    (hist, rows)
                },
            )
            .map(|(hist, _)| hist)
            .reduce(TableHist::default, |a, b| a.merge(&b))
    };
    #[cfg(not(feature = "parallel"))]
    let hist = {
        let mut hist = TableHist::default();
        let mut rows = zeroed_fe_vec(l::ROUNDS * round::NUM_COLUMNS);
        for k in 0..n {
            count(k, &mut rows, &mut hist);
        }
        hist
    };
    let (heads, part) = fill_heads_narrow(n, shape, consts, records)?;
    let hist = hist.merge(&part);
    Some(B3lTraces {
        rounds,
        heads,
        b2l_rounds: Vec::new(),
        b2l_heads: Vec::new(),
        spread: None,
        table: byte_table(&hist),
        muxes: Vec::new(),
        caps: Vec::new(),
        cap_reads: Vec::new(),
    })
}

/// A program's `B3L_HEAD` row `k`: its instruction group's prefix, block
/// length and flags.
fn head_consts(g: &ColumnGroup, k: usize) -> (&[FE], u32, u32) {
    use math::field::traits::IsPrimeField;
    let prep = &g.data[k * g.width..(k + 1) * g.width];
    let canon = |c: usize| GoldilocksField::canonical(prep[c].value()) as u32;
    (prep, canon(l::BLEN), canon(l::FLAGS))
}

/// Fill round records and their byte counts alongside streamed execution. Write by each
/// compression's row so wave completion order cannot change the trace.
pub struct LeanFillBeside<'p> {
    program: &'p LfmProgram,
    ops: Vec<B3lRoundOp>,
    fed: Vec<bool>,
    count: usize,
    /// Rows fed twice or past the program's compressions.
    refused: usize,
    hist: TableHist,
    waves: usize,
    secs: f64,
}

/// What [`LeanFillBeside`] did: its waves, the compressions they held, and
/// the seconds its feeding took on its own thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct LeanBesideStats {
    pub waves: usize,
    pub compressions: usize,
    pub secs: f64,
}

/// The round records and the round lookups' count of every compression,
/// checked complete: [`build_b3l_traces_prefilled`] takes them in place of
/// the records path's own.
pub struct LeanPrefilled {
    ops: Vec<B3lRoundOp>,
    hist: TableHist,
}

impl<'p> LeanFillBeside<'p> {
    /// An empty fill of `program`'s compressions.
    pub fn new(program: &'p LfmProgram) -> Self {
        let n = program.groups.b3l.real_rows;
        LeanFillBeside {
            program,
            ops: vec![B3lRoundOp::default(); n],
            fed: vec![false; n],
            count: 0,
            refused: 0,
            hist: TableHist::default(),
            waves: 0,
            secs: 0.0,
        }
    }

    /// One wave's compressions: `(row, values)`, the row a compression's
    /// ordinal in the program.
    pub fn feed(&mut self, wave: &[(u32, B3lValues)]) {
        let t = std::time::Instant::now();
        let g = &self.program.groups.b3l;
        let n = self.fed.len();
        for (k, values) in wave {
            let k = *k as usize;
            match self.fed.get_mut(k) {
                Some(fed) if !*fed => {
                    *fed = true;
                    self.count += 1;
                    let (_, block_len, flags) = head_consts(g, k);
                    self.ops[k] = round_op(k, values, block_len, flags);
                }
                _ => self.refused += 1,
            }
        }
        let count = |(k, values): &(u32, B3lValues), rows: &mut Vec<FE>, hist: &mut TableHist| {
            let k = *k as usize;
            if k < n {
                let (_, block_len, flags) = head_consts(g, k);
                count_rounds(k, values, block_len, flags, rows, hist);
            }
        };
        #[cfg(feature = "parallel")]
        let part = {
            use rayon::prelude::*;
            wave.par_iter()
                .with_min_len(COMPRESSIONS_PER_COUNT_TURN)
                .fold(
                    || {
                        (
                            TableHist::default(),
                            zeroed_fe_vec(l::ROUNDS * round::NUM_COLUMNS),
                        )
                    },
                    |(mut hist, mut rows), entry| {
                        count(entry, &mut rows, &mut hist);
                        (hist, rows)
                    },
                )
                .map(|(hist, _)| hist)
                .reduce(TableHist::default, |a, b| a.merge(&b))
        };
        #[cfg(not(feature = "parallel"))]
        let part = {
            let mut hist = TableHist::default();
            let mut rows = zeroed_fe_vec(l::ROUNDS * round::NUM_COLUMNS);
            for entry in wave {
                count(entry, &mut rows, &mut hist);
            }
            hist
        };
        self.hist = part.merge(&self.hist);
        self.waves += 1;
        self.secs += t.elapsed().as_secs_f64();
    }

    pub fn stats(&self) -> LeanBesideStats {
        LeanBesideStats {
            waves: self.waves,
            compressions: self.count,
            secs: self.secs,
        }
    }

    /// The records and the count, once every compression has been fed exactly
    /// once; an error otherwise.
    pub fn finish(self) -> Result<LeanPrefilled, String> {
        let n = self.fed.len();
        if self.refused > 0 {
            return Err(format!(
                "the lean fill beside the execution was fed {} compressions twice or past the \
                 program's {n}",
                self.refused
            ));
        }
        if self.count != n {
            return Err(format!(
                "the lean fill beside the execution was fed {} of the program's {n} compressions",
                self.count
            ));
        }
        Ok(LeanPrefilled {
            ops: self.ops,
            hist: self.hist,
        })
    }
}

impl LeanPrefilled {
    /// A TEST-ONLY prefill that skips [`LeanFillBeside::finish`]'s check: what
    /// a fill fed a wave twice would hand on without it.
    #[cfg(test)]
    pub(crate) fn unchecked(fill: LeanFillBeside<'_>) -> Self {
        LeanPrefilled {
            ops: fill.ops,
            hist: fill.hist,
        }
    }
}

/// Reuse prefilled round records and counts, then fill heads and add their byte counts. The
/// resulting tables must match [`build_b3l_traces_held`] column for column.
pub fn build_b3l_traces_prefilled(
    program: &LfmProgram,
    records: &[B3lValues],
    prefilled: LeanPrefilled,
) -> Option<B3lTraces> {
    let g = &program.groups.b3l;
    let n = g.real_rows;
    if n == 0 || records.len() != n || prefilled.ops.len() != n {
        return None;
    }
    let shape = B3lShape::of_program(program);
    let consts = |k: usize| head_consts(g, k);
    let LeanPrefilled { ops, hist } = prefilled;
    let ops = std::sync::Arc::new(ops);
    let rounds = round_chunks_as_records(n, &shape, |k_lo, k_hi| (ops.clone(), k_lo, k_hi));
    let (heads, part) = fill_heads_narrow(n, &shape, &consts, records)?;
    let hist = hist.merge(&part);
    Some(B3lTraces {
        rounds,
        heads,
        b2l_rounds: Vec::new(),
        b2l_heads: Vec::new(),
        spread: None,
        table: byte_table(&hist),
        muxes: Vec::new(),
        caps: Vec::new(),
        cap_reads: Vec::new(),
    })
}

/// Process-wide test override for the prover's tail rule. Set it only in the isolated mutant
/// process so every worker sees the same shape while the default verifier keeps [`TAIL_LOG`].
#[cfg(test)]
pub(crate) mod test_tail {
    use std::sync::atomic::{AtomicU32, Ordering};

    const UNSET: u32 = u32::MAX;
    static TAIL: AtomicU32 = AtomicU32::new(UNSET);

    /// Sets the tail log for the rest of this process. Refuses unless the
    /// process is a mutant's own.
    pub(crate) fn set_in_a_mutant_process(t: u32) {
        assert_eq!(
            std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
            Ok("mutant"),
            "the lean tail is moved in a mutant's process of its own"
        );
        TAIL.store(t, Ordering::Relaxed);
    }

    pub(super) fn get() -> Option<u32> {
        match TAIL.load(Ordering::Relaxed) {
            UNSET => None,
            t => Some(t),
        }
    }
}

/// A TEST-ONLY override of the holding every lean fill on this thread takes.
#[cfg(test)]
pub(crate) mod test_hold {
    use std::cell::Cell;

    use super::B3lHold;

    thread_local! {
        static HOLD: Cell<Option<B3lHold>> = const { Cell::new(None) };
    }

    /// The override, restored when dropped.
    pub(crate) struct Override(Option<B3lHold>);

    impl Drop for Override {
        fn drop(&mut self) {
            HOLD.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn set(hold: B3lHold) -> Override {
        Override(HOLD.with(|c| c.replace(Some(hold))))
    }

    pub(super) fn get() -> Option<B3lHold> {
        HOLD.with(Cell::get)
    }
}

/// A TEST-ONLY mutant of the cap tables (their padding gate, or their node
/// read, dropped), per thread, restored when the guard drops; it reaches
/// prover and verifier alike.
#[cfg(test)]
pub(crate) mod test_cap {
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct CapMutant {
        pub(crate) drop_real_gate: bool,
        pub(crate) drop_node_read: bool,
    }

    thread_local! {
        static CAP: Cell<Option<CapMutant>> = const { Cell::new(None) };
    }

    pub(crate) struct Override(Option<CapMutant>);

    impl Drop for Override {
        fn drop(&mut self) {
            CAP.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn set(mutant: CapMutant) -> Override {
        Override(CAP.with(|c| c.replace(Some(mutant))))
    }

    pub(super) fn get() -> Option<CapMutant> {
        CAP.with(Cell::get)
    }
}
