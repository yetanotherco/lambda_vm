//! Split the Keccak round, BLAKE3, base-ALU and hash rows into AIR instances under the program's
//! chunking policies. Trace and artifact construction must use the same boundaries so their table
//! commitments agree.

/// Trace rows one permutation occupies in `KECCAK_RND` — one per round.
pub const KECCAK_RND_ROWS_PER_PERMUTATION: usize = 24;

/// Default Keccak round-chunk target. Smaller chunks reduce per-chunk device memory while adding
/// sub-proofs.
pub const KECCAK_RND_MAX_CHUNK_ROWS: usize = 1 << 19;

/// How a program's permutations are distributed over `KECCAK_RND` instances.
///
/// Carried on [`LfmProgram`](super::compiler::LfmProgram), so trace generation
/// and artifact building read the same policy and cannot disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeccakChunking {
    permutations_per_chunk: usize,
}

impl KeccakChunking {
    /// The policy that fills chunks to at most `max_rows` trace rows.
    ///
    /// Panics at compile time (it is `const`) if `max_rows` cannot hold a
    /// single permutation.
    pub const fn from_max_rows(max_rows: usize) -> Self {
        let permutations_per_chunk = max_rows / KECCAK_RND_ROWS_PER_PERMUTATION;
        assert!(
            permutations_per_chunk > 0,
            "a KECCAK_RND chunk must hold at least one permutation (24 rows)"
        );
        Self {
            permutations_per_chunk,
        }
    }

    /// The policy that puts at most `permutations_per_chunk` permutations in
    /// each chunk. The small-limit constructor tests use to force several
    /// chunks out of a tiny program.
    pub const fn from_permutations(permutations_per_chunk: usize) -> Self {
        assert!(
            permutations_per_chunk > 0,
            "a KECCAK_RND chunk must hold at least one permutation"
        );
        Self {
            permutations_per_chunk,
        }
    }

    pub const fn permutations_per_chunk(self) -> usize {
        self.permutations_per_chunk
    }

    /// Number of `KECCAK_RND` instances a program with `num_permutations`
    /// permutations gets — never zero, so the chip is present (and its
    /// constraints verified) even for a program containing no keccak at all.
    pub fn chunk_count(self, num_permutations: usize) -> usize {
        num_permutations
            .div_ceil(self.permutations_per_chunk)
            .max(1)
    }

    /// Splits per-permutation records into exactly [`Self::chunk_count`]
    /// slices. The single rule both trace generation and the artifact/AIR
    /// shape derive from; `split_agrees_with_chunk_count` pins the agreement.
    pub fn split<T>(self, permutations: &[T]) -> Vec<&[T]> {
        if permutations.is_empty() {
            vec![&permutations[..0]]
        } else {
            permutations.chunks(self.permutations_per_chunk).collect()
        }
    }
}

impl Default for KeccakChunking {
    fn default() -> Self {
        Self::from_max_rows(KECCAK_RND_MAX_CHUNK_ROWS)
    }
}

/// Chunks `total` one-row records need at `per` records per chunk — never
/// zero, so a chip stays present for an empty program. The one rule
/// [`Blake3Chunking`] and [`BaluChunking`] share.
fn row_chunk_count(per: usize, total: usize) -> usize {
    total.div_ceil(per).max(1)
}

/// The half-open record range chunk `chunk` covers at `per` records per
/// chunk, clamped to `total`.
fn row_chunk_range(per: usize, total: usize, chunk: usize) -> core::ops::Range<usize> {
    let start = per.saturating_mul(chunk).min(total);
    let end = start.saturating_add(per).min(total);
    start..end
}

/// Read at emission. Value `k` caps BLAKE3 chunks at `2^k` compressions. Unset uses one table.
pub const BLAKE3_MAX_CHUNK_ROWS_LOG2_ENV: &str = "LFM_BLAKE3_MAX_CHUNK_ROWS_LOG2";

/// One trace row per standalone BLAKE3 compression.
pub const BLAKE3_ROWS_PER_COMPRESSION: usize = 1;

/// Trace and artifact construction share this BLAKE3 policy on
/// [`LfmProgram`](super::compiler::LfmProgram). The program digest binds the resulting chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blake3Chunking {
    compressions_per_chunk: usize,
}

impl Blake3Chunking {
    /// Use one table for any compression count.
    pub const fn unbounded() -> Self {
        Self {
            compressions_per_chunk: usize::MAX,
        }
    }

    /// The policy that fills chunks to at most `max_rows` trace rows.
    pub const fn from_max_rows(max_rows: usize) -> Self {
        let compressions_per_chunk = max_rows / BLAKE3_ROWS_PER_COMPRESSION;
        assert!(
            compressions_per_chunk > 0,
            "an LFM_BLAKE3 chunk must hold at least one compression"
        );
        Self {
            compressions_per_chunk,
        }
    }

    /// The policy that puts at most `compressions_per_chunk` compressions in
    /// each chunk. The small-limit constructor tests use to force several chunks
    /// out of a tiny program.
    pub const fn from_compressions(compressions_per_chunk: usize) -> Self {
        assert!(
            compressions_per_chunk > 0,
            "an LFM_BLAKE3 chunk must hold at least one compression"
        );
        Self {
            compressions_per_chunk,
        }
    }

    /// The policy [`BLAKE3_MAX_CHUNK_ROWS_LOG2_ENV`] names, or `None` when it is
    /// unset.
    ///
    /// `None` rather than [`Self::unbounded`] so a caller can tell "the operator
    /// chose one table" from "the operator said nothing" and print accordingly;
    /// both produce the same shape.
    ///
    /// # Panics
    ///
    /// On a value that is not a `u32`, or one at or above `usize::BITS`. This is
    /// read once, at program-emission time, by a driver an operator launched —
    /// a typo there must stop the run, not silently prove a different shape than
    /// the one asked for.
    pub fn from_env() -> Option<Self> {
        Self::from_env_value(
            std::env::var(BLAKE3_MAX_CHUNK_ROWS_LOG2_ENV)
                .ok()
                .as_deref(),
        )
    }

    /// Parse a supplied value so tests can avoid mutating process-global environment state.
    pub fn from_env_value(raw: Option<&str>) -> Option<Self> {
        let raw = raw?;
        let log2: u32 = raw.parse().unwrap_or_else(|_| {
            panic!("{BLAKE3_MAX_CHUNK_ROWS_LOG2_ENV} must be a base-2 row exponent, got {raw:?}")
        });
        assert!(
            log2 < usize::BITS,
            "{BLAKE3_MAX_CHUNK_ROWS_LOG2_ENV}={log2} is not a representable row count"
        );
        Some(Self::from_max_rows(1usize << log2))
    }

    pub const fn compressions_per_chunk(self) -> usize {
        self.compressions_per_chunk
    }

    /// Return at least one instance. The
    /// [`ChipSet::blake3_chunks`](super::airs::ChipSet::blake3_chunks) mask decides whether to omit
    /// the family.
    pub fn chunk_count(self, num_compressions: usize) -> usize {
        row_chunk_count(self.compressions_per_chunk, num_compressions)
    }

    /// The half-open row range chunk `chunk` covers, clamped to
    /// `num_compressions`. The single rule the group split, the record split and
    /// the census heights all read, so they cannot disagree about a boundary.
    pub fn chunk_range(self, num_compressions: usize, chunk: usize) -> core::ops::Range<usize> {
        row_chunk_range(self.compressions_per_chunk, num_compressions, chunk)
    }

    /// Splits per-compression records into exactly [`Self::chunk_count`]
    /// slices — the analogue of [`KeccakChunking::split`].
    pub fn split<T>(self, compressions: &[T]) -> Vec<&[T]> {
        (0..self.chunk_count(compressions.len()))
            .map(|c| &compressions[self.chunk_range(compressions.len(), c)])
            .collect()
    }
}

impl Default for Blake3Chunking {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Read at emission. Value `k` caps base-ALU chunks at `2^k` operations. Unset uses one table.
pub const BALU_MAX_CHUNK_ROWS_LOG2_ENV: &str = "LFM_BALU_MAX_CHUNK_ROWS_LOG2";

/// Trace rows one ALU operation occupies in `LFM_BALU` — exactly one
/// (`emit_column_groups` opens one row per `Balu` instruction).
pub const BALU_ROWS_PER_OP: usize = 1;

/// The chunk height the sizing under [`BaluChunking`] arrives at: `2^22` rows.
pub const BALU_TARGET_CHUNK_ROWS_LOG2: u32 = 22;

/// How a program's ALU operations are distributed over `LFM_BALU` instances —
/// the row-chunking arm for the machine's TALL-NARROW chips.
///
/// # Why this chip needs it
///
/// `LFM_BALU` is one row per operation at 4 value + 10 preprocessed columns:
/// narrow, and on the aggregator very tall — the program pads to `2^27` rows
/// at 110 queries and `2^28` at 219, a census contribution that is trivial in
/// cells and enormous in rows. At blowup 2 the ONE-table device set of the R1
/// commit alone is
///
/// | rows | LDE `2n·14·8` | snapshot `n·14·8` | tree `(2n−1)·32` | R1 set |
/// |------|---------------|-------------------|------------------|--------|
/// | 2^27 | 28.0 GiB      | 14.0 GiB          | 8.0 GiB          | 50 GiB |
/// | 2^22 | 0.875 GiB     | 0.44 GiB          | 0.25 GiB         | 1.6 GiB|
///
/// and rounds 2–4 add the aux LDE and its tree, the resident aux trace, `H`
/// and the two composition parts with their tree, the inverted denominators,
/// the DEEP codeword and the FRI chain — the scheduler's throttle model,
/// `stark::device_set::table_device_set`, which
/// `the_balu_chunk_sizing_is_the_doc` reads rather than restates: ~150 GiB at
/// `2^27` against a 32 GiB card, ~4.9 GiB per chunk at `2^22`, so five chunks
/// prove concurrently inside a 25.6 GiB admission budget. `2^22` is the
/// target because `2^24` chunks (~19 GiB each) would serialise the chunks
/// outright, and `2^20` chunks would quadruple the per-chunk FRI and query
/// overhead the verifier pays for nothing. That overhead — one FRI commit and
/// one set of openings PER CHUNK — is the counter-pressure against smaller
/// chunks, and the reason the default stays one table until the aggregator is
/// emitted with the knob set.
///
/// # Why row chunking, not column streaming
///
/// Streaming the commit column group by column group lowers only the commit's
/// own peak; rounds 2–4 read every column of every row from the RESIDENT LDE,
/// so the `2n · cols · 8` buffer has to be on the card for the whole table
/// however the leaves were hashed. For a tall-narrow chip that buffer IS the
/// problem (28 GiB at `2^27`), and nothing short of splitting the rows shrinks
/// it. Column streaming is the shape for SHORT-WIDE chips (`LFM_HASH` at
/// `2^21 × 449`), and since the fused commit transposes its one LDE buffer in
/// place it buys little even there: the LDE stays resident for rounds 2–4
/// either way.
///
/// # Why splitting the rows is free
///
/// The property [`KeccakChunking`] and [`Blake3Chunking`] rest on, checked on
/// this chip: every constraint `BaluConstraints` emits reads `main(0, ..)` —
/// no row-to-row coupling — and every bus interaction is a within-row `LfmMem`
/// token gated by the row's own selector or multiplicity column. Operands and
/// results travel by address matching, and the addresses are PREPROCESSED
/// program data, so which instance a row lives in is invisible to the balance.
///
/// # What it costs
///
/// Like `LFM_BLAKE3` and unlike `KECCAK_RND`, this chip carries a preprocessed
/// instruction group, so **each chunk is its own committed matrix with its
/// own root and its own height**: a chunked program is a different program
/// identity by name, and the chunk roots ride the artifacts and fold into
/// `program_id` exactly as the BLAKE3 chunk roots do. Wiring — the program
/// field, the per-chunk group, the AIR instances, the artifact roots and the
/// slot map — follows the BLAKE3 template one for one and is not in this
/// module.
///
/// `LFM_LANES` (4 value + 12 preprocessed, `2^24` rows in the 110-query wrap)
/// is the next chip of this shape; its device set at `2^24` is ~23 GiB under
/// the same model — it proves alone — one doubling from needing the same arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaluChunking {
    ops_per_chunk: usize,
}

impl BaluChunking {
    /// One table, whatever the operation count — **the default**, and the
    /// machine as it stands before the aggregator is emitted chunked.
    /// `usize::MAX` rather than an `Option` for [`Blake3Chunking::unbounded`]'s
    /// reason: one code path.
    pub const fn unbounded() -> Self {
        Self {
            ops_per_chunk: usize::MAX,
        }
    }

    /// The policy that fills chunks to at most `max_rows` trace rows.
    pub const fn from_max_rows(max_rows: usize) -> Self {
        let ops_per_chunk = max_rows / BALU_ROWS_PER_OP;
        assert!(
            ops_per_chunk > 0,
            "an LFM_BALU chunk must hold at least one operation"
        );
        Self { ops_per_chunk }
    }

    /// The policy that puts at most `ops_per_chunk` operations in each chunk.
    /// The small-limit constructor tests use to force several chunks out of a
    /// tiny program.
    pub const fn from_ops(ops_per_chunk: usize) -> Self {
        assert!(
            ops_per_chunk > 0,
            "an LFM_BALU chunk must hold at least one operation"
        );
        Self { ops_per_chunk }
    }

    /// The sizing's target: chunks of `2^22` rows
    /// ([`BALU_TARGET_CHUNK_ROWS_LOG2`]).
    pub const fn target() -> Self {
        Self::from_max_rows(1usize << BALU_TARGET_CHUNK_ROWS_LOG2)
    }

    /// The policy [`BALU_MAX_CHUNK_ROWS_LOG2_ENV`] names, or `None` when it is
    /// unset — on [`Blake3Chunking::from_env`]'s terms, including the panic on
    /// a value that is not a row exponent.
    pub fn from_env() -> Option<Self> {
        Self::from_env_value(std::env::var(BALU_MAX_CHUNK_ROWS_LOG2_ENV).ok().as_deref())
    }

    /// [`Self::from_env`] with the variable's value supplied, so the parse is
    /// testable without mutating process-global state.
    pub fn from_env_value(raw: Option<&str>) -> Option<Self> {
        let raw = raw?;
        let log2: u32 = raw.parse().unwrap_or_else(|_| {
            panic!("{BALU_MAX_CHUNK_ROWS_LOG2_ENV} must be a base-2 row exponent, got {raw:?}")
        });
        assert!(
            log2 < usize::BITS,
            "{BALU_MAX_CHUNK_ROWS_LOG2_ENV}={log2} is not a representable row count"
        );
        Some(Self::from_max_rows(1usize << log2))
    }

    pub const fn ops_per_chunk(self) -> usize {
        self.ops_per_chunk
    }

    /// Number of `LFM_BALU` instances a program with `num_ops` operations gets
    /// — never zero, so the chip is present (and its constraints verified)
    /// even for a program containing no ALU operation at all.
    pub fn chunk_count(self, num_ops: usize) -> usize {
        row_chunk_count(self.ops_per_chunk, num_ops)
    }

    /// The half-open row range chunk `chunk` covers, clamped to `num_ops` —
    /// the single rule a group split, a record split and a census height
    /// would all read.
    pub fn chunk_range(self, num_ops: usize, chunk: usize) -> core::ops::Range<usize> {
        row_chunk_range(self.ops_per_chunk, num_ops, chunk)
    }

    /// Splits per-operation records into exactly [`Self::chunk_count`] slices.
    pub fn split<T>(self, ops: &[T]) -> Vec<&[T]> {
        (0..self.chunk_count(ops.len()))
            .map(|c| &ops[self.chunk_range(ops.len(), c)])
            .collect()
    }
}

impl Default for BaluChunking {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Enable [`HashChunking::for_rows`] when the pipeline's default or override asks for it.
pub const HASH_SPLIT_DEFAULT: bool = false;

/// `LAMBDA_VM_LFM_HASH_SPLIT`: `0` keeps one table, `1` splits by the rule,
/// unset is [`HASH_SPLIT_DEFAULT`]. Anything else stops the run.
pub const HASH_SPLIT_ENV: &str = "LAMBDA_VM_LFM_HASH_SPLIT";

/// [`HASH_SPLIT_ENV`]'s reading of a raw value.
pub fn hash_split_setting(raw: Option<&str>) -> bool {
    super::airs::env_switch(HASH_SPLIT_ENV, raw).unwrap_or(HASH_SPLIT_DEFAULT)
}

/// Whether this process splits `LFM_HASH` by the rule. Read once; the setting is
/// named on stderr either way, so a log states which programs it proved.
pub fn hash_split_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var(HASH_SPLIT_ENV).ok();
        let on = hash_split_setting(raw.as_deref());
        let source = match raw.as_deref().map(str::trim) {
            Some(v) if !v.is_empty() => HASH_SPLIT_ENV,
            _ => "the pipeline default",
        };
        super::airs::announce(&format!(
            "LFM HASH SPLIT: {} ({source})",
            if on { "on" } else { "off" }
        ));
        on
    })
}

/// Require a minimum padding reduction so the saved rows justify an additional sub-proof.
pub const HASH_SPLIT_MIN_SAVING_LOG2: u32 = 15;

/// How a program's hash rows are spread over `LFM_HASH` instances — at most
/// two, split at a power of two.
///
/// # Why this chip, and why this rule
///
/// `LFM_HASH` is the widest chip every recursion proof carries (329 value
/// columns under RPX) and its height is a power of two like every other, so a
/// program with `R` hash rows pays for `R.next_power_of_two()` of them. On the
/// block that is 56 % fill in the typical STARK wrap — 293,778 rows committed as
/// 524,288, 75.8 M cells of padding. Two
/// instances of `2^a` and `(R − 2^a).next_power_of_two()` rows, `2^a` the largest
/// power of two below `R`, commit 294,912 rows for the same program.
///
/// The split is taken only when it removes at least
/// `2^`[`HASH_SPLIT_MIN_SAVING_LOG2`] rows, so a table that is already mostly
/// full (`R` above three quarters of its padded height) stays one instance.
///
/// # Why splitting the rows is free
///
/// The property [`Blake3Chunking`] rests on, checked on this chip: every
/// constraint `HashConstraints` emits reads the current row only — one
/// permutation (or leaf absorb) per row, no row-to-row coupling — and every bus
/// interaction is a within-row `LfmMem` token gated by the row's own mode and
/// multiplicity columns, whose addresses are PREPROCESSED program data. Which
/// instance a row lives in is invisible to the balance.
///
/// # What it costs
///
/// Like `LFM_BLAKE3`, the chip carries a preprocessed instruction group, so each
/// chunk is its own committed matrix with its own root and height: chunk 0 is
/// slot 5's entry, chunk 1 rides the artifacts and folds into `program_id` as a
/// tail. A split program is a different program identity by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashChunking {
    /// Rows of chunk 0 — the split point — or `None` for one table.
    split: Option<usize>,
}

impl HashChunking {
    /// One table, whatever the row count — **the default**.
    pub const fn unbounded() -> Self {
        Self { split: None }
    }

    /// Chunk 0 holds exactly `rows` rows and chunk 1 the rest. The constructor
    /// tests use to force a split of a tiny program.
    pub const fn split_at(rows: usize) -> Self {
        assert!(rows > 0, "an LFM_HASH chunk must hold at least one row");
        Self { split: Some(rows) }
    }

    /// The split rule for a program with `real_rows` hash rows: split at the
    /// largest power of two below `real_rows` when that removes at least
    /// `2^HASH_SPLIT_MIN_SAVING_LOG2` padded rows, else one table.
    pub fn for_rows(real_rows: usize) -> Self {
        if real_rows <= 1 || real_rows.is_power_of_two() {
            return Self::unbounded();
        }
        let first = 1usize << (usize::BITS - 1 - real_rows.leading_zeros());
        let one_table = super::layout::padded_rows(real_rows);
        let split = first + super::layout::padded_rows(real_rows - first);
        if one_table.saturating_sub(split) >= 1usize << HASH_SPLIT_MIN_SAVING_LOG2 {
            Self::split_at(first)
        } else {
            Self::unbounded()
        }
    }

    /// The policy this process compiles under: [`Self::for_rows`] when it splits
    /// ([`hash_split_enabled`]), one table otherwise.
    pub fn for_process(real_rows: usize) -> Self {
        if hash_split_enabled() {
            Self::for_rows(real_rows)
        } else {
            Self::unbounded()
        }
    }

    /// `LFM_HASH` instances for `num_rows` hash rows — one or two, never zero.
    pub fn chunk_count(self, num_rows: usize) -> usize {
        match self.split {
            Some(first) if num_rows > first => 2,
            _ => 1,
        }
    }

    /// The half-open row range chunk `chunk` covers, clamped to `num_rows` — the
    /// single rule the group split, the record split and the census read.
    pub fn chunk_range(self, num_rows: usize, chunk: usize) -> core::ops::Range<usize> {
        match (self.split, chunk) {
            (Some(first), 0) => 0..first.min(num_rows),
            (Some(first), 1) => first.min(num_rows)..num_rows,
            (None, 0) => 0..num_rows,
            _ => num_rows..num_rows,
        }
    }
}

impl Default for HashChunking {
    fn default() -> Self {
        Self::unbounded()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_is_the_documented_geometry() {
        let c = KeccakChunking::default();
        assert_eq!(c.permutations_per_chunk(), 21845);
        assert!(
            c.permutations_per_chunk() * KECCAK_RND_ROWS_PER_PERMUTATION
                <= KECCAK_RND_MAX_CHUNK_ROWS
        );
        // One chunk up to the limit, two past it.
        assert_eq!(c.chunk_count(21845), 1);
        assert_eq!(c.chunk_count(21846), 2);
        // The ~460k-permutation wrap the design targets.
        assert_eq!(c.chunk_count(460_000), 22);
    }

    #[test]
    fn empty_programs_still_get_one_chunk() {
        for per in [1usize, 2, 7, 21845] {
            let c = KeccakChunking::from_permutations(per);
            assert_eq!(c.chunk_count(0), 1);
            assert_eq!(c.split::<u8>(&[]).len(), 1);
            assert!(c.split::<u8>(&[])[0].is_empty());
        }
    }

    /// `split` and `chunk_count` are the same rule seen twice; if they ever
    /// disagree the prover builds a different number of traces than the
    /// verifier builds AIRs.
    #[test]
    fn split_agrees_with_chunk_count() {
        for per in [1usize, 2, 3, 5, 24] {
            let c = KeccakChunking::from_permutations(per);
            for n in 0..40usize {
                let ops: Vec<usize> = (0..n).collect();
                let split = c.split(&ops);
                assert_eq!(
                    split.len(),
                    c.chunk_count(n),
                    "per={per} n={n}: split and chunk_count disagree"
                );
                assert_eq!(
                    split.iter().map(|s| s.len()).sum::<usize>(),
                    n,
                    "per={per} n={n}: split lost or duplicated permutations"
                );
                assert!(
                    split.iter().all(|s| s.len() <= per),
                    "per={per} n={n}: a chunk exceeded the limit"
                );
            }
        }
    }

    /// The default is ONE table at any scale — the property that makes the
    /// knob-unset machine the machine that was there before.
    #[test]
    fn the_blake3_default_is_a_single_table() {
        let c = Blake3Chunking::default();
        assert_eq!(c, Blake3Chunking::unbounded());
        for n in [0usize, 1, 1_000, 1_390_000, usize::MAX - 1] {
            assert_eq!(c.chunk_count(n), 1, "n={n} must stay one table");
        }
    }

    /// `2^k` rows is `2^k` compressions: the chip is one row per compression, so
    /// the row knob and the compression count are the same number.
    #[test]
    fn the_blake3_row_cap_is_a_compression_cap() {
        for log2 in [3usize, 10, 18] {
            let c = Blake3Chunking::from_max_rows(1 << log2);
            assert_eq!(c.compressions_per_chunk(), 1 << log2);
            assert_eq!(c.chunk_count(1 << log2), 1);
            assert_eq!(c.chunk_count((1 << log2) + 1), 2);
        }
        // The aggregation program's shape at the 2^18 target.
        assert_eq!(
            Blake3Chunking::from_max_rows(1 << 18).chunk_count(1_390_000),
            6
        );
    }

    /// `split`, `chunk_count` and `chunk_range` are one rule seen three times;
    /// if they ever disagree the prover builds a different number of traces than
    /// the verifier builds AIRs, or a chunk's rows and its records come from
    /// different boundaries.
    #[test]
    fn blake3_split_agrees_with_chunk_count_and_range() {
        for per in [1usize, 2, 3, 5, 8] {
            let c = Blake3Chunking::from_compressions(per);
            for n in 0..40usize {
                let ops: Vec<usize> = (0..n).collect();
                let split = c.split(&ops);
                assert_eq!(
                    split.len(),
                    c.chunk_count(n),
                    "per={per} n={n}: split and chunk_count disagree"
                );
                assert_eq!(
                    split.iter().map(|s| s.len()).sum::<usize>(),
                    n,
                    "per={per} n={n}: split lost or duplicated compressions"
                );
                assert!(
                    split.iter().all(|s| s.len() <= per),
                    "per={per} n={n}: a chunk exceeded the limit"
                );
                for (i, s) in split.iter().enumerate() {
                    let r = c.chunk_range(n, i);
                    assert_eq!(
                        &ops[r], *s,
                        "per={per} n={n} chunk {i}: chunk_range and split disagree"
                    );
                }
            }
        }
    }

    /// The knob's own parse: unset is one table, and a value is a row exponent.
    #[test]
    fn the_blake3_env_knob_parses_a_row_exponent() {
        assert_eq!(Blake3Chunking::from_env_value(None), None);
        for log2 in [0usize, 3, 18, 21] {
            assert_eq!(
                Blake3Chunking::from_env_value(Some(&log2.to_string())),
                Some(Blake3Chunking::from_max_rows(1 << log2)),
                "{log2} must name 2^{log2} rows per chunk"
            );
        }
        // The aggregation program's target: 1.39M compressions at 2^18.
        assert_eq!(
            Blake3Chunking::from_env_value(Some("18"))
                .expect("set")
                .chunk_count(1_390_000),
            6
        );
    }

    /// A typo stops the run rather than silently proving a different shape.
    #[test]
    #[should_panic(expected = "must be a base-2 row exponent")]
    fn a_malformed_blake3_knob_panics() {
        let _ = Blake3Chunking::from_env_value(Some("2^18"));
    }

    /// An empty program still gets one chunk, so the chip stays in the set.
    #[test]
    fn empty_blake3_programs_still_get_one_chunk() {
        for per in [1usize, 2, 7] {
            let c = Blake3Chunking::from_compressions(per);
            assert_eq!(c.chunk_count(0), 1);
            assert_eq!(c.split::<u8>(&[]).len(), 1);
            assert!(c.split::<u8>(&[])[0].is_empty());
            assert_eq!(c.chunk_range(0, 0), 0..0);
        }
    }

    /// The default is ONE `LFM_BALU` table at any scale — the machine as it
    /// stands.
    #[test]
    fn the_balu_default_is_a_single_table() {
        let c = BaluChunking::default();
        assert_eq!(c, BaluChunking::unbounded());
        for n in [0usize, 1, 1 << 27, 1 << 28, usize::MAX - 1] {
            assert_eq!(c.chunk_count(n), 1, "n={n} must stay one table");
        }
        assert_eq!(BaluChunking::from_env_value(None), None);
    }

    /// The target policy splits the aggregator's `2^27` (110 q) and `2^28`
    /// (219 q) rows into 32 and 64 chunks of `2^22`; the knob names the same
    /// policy.
    #[test]
    fn the_balu_target_sizes_the_aggregator() {
        let c = BaluChunking::target();
        assert_eq!(c.ops_per_chunk(), 1 << 22);
        assert_eq!(c.chunk_count(1 << 27), 32);
        assert_eq!(c.chunk_count(1 << 28), 64);
        assert_eq!(c.chunk_count((1 << 27) + 1), 33);
        assert_eq!(BaluChunking::from_env_value(Some("22")), Some(c));
        for log2 in [0usize, 3, 18, 22] {
            assert_eq!(
                BaluChunking::from_env_value(Some(&log2.to_string())),
                Some(BaluChunking::from_max_rows(1 << log2)),
                "{log2} must name 2^{log2} rows per chunk"
            );
        }
    }

    /// The device-set arithmetic the `BaluChunking` doc tabulates, read from
    /// the scheduler's own model (`stark::device_set`) so the doc cannot drift
    /// from what the throttle admits: one table at `2^27` does not fit a
    /// 32 GiB card; a `2^22` chunk is ~4.9 GiB, so five prove concurrently
    /// inside the 25.6 GiB budget and a `2^24` chunk proves alone. Columns:
    /// 14 base (4 value + 10 preprocessed), 2 ext3 aux, 2 composition parts,
    /// 2 OOD points, blowup 2.
    #[test]
    fn the_balu_chunk_sizing_is_the_doc() {
        use stark::device_set::{TableShape, table_device_set};
        const GIB: u64 = 1 << 30;
        const BUDGET: u64 = 32 * GIB / 5 * 4;
        let balu = |n: usize| {
            table_device_set(TableShape {
                n,
                blowup: 2,
                main_cols: 14,
                aux_cols: 2,
                num_parts: 2,
                num_eval_points: 2,
            })
        };
        let one_table = balu(1 << 27);
        assert!(one_table.main.total() > 50 * GIB && one_table.main.total() < 52 * GIB);
        assert!(
            one_table.total() > 148 * GIB && one_table.total() < 152 * GIB,
            "{one_table:?}"
        );
        let chunk = balu(1 << 22).total();
        assert!(
            chunk > 4 * GIB + GIB / 2 && chunk < 5 * GIB + GIB / 2,
            "{chunk}"
        );
        assert!(5 * chunk <= BUDGET && 6 * chunk > BUDGET);
        assert_eq!(BaluChunking::target().chunk_count(1 << 27), 32);
        let big_chunk = balu(1 << 24).total();
        assert!(big_chunk <= BUDGET && 2 * big_chunk > BUDGET, "{big_chunk}");
    }

    /// `split`, `chunk_count` and `chunk_range` are one rule seen three times
    /// for this chip too.
    #[test]
    fn balu_split_agrees_with_chunk_count_and_range() {
        for per in [1usize, 2, 3, 5, 8] {
            let c = BaluChunking::from_ops(per);
            for n in 0..40usize {
                let ops: Vec<usize> = (0..n).collect();
                let split = c.split(&ops);
                assert_eq!(split.len(), c.chunk_count(n), "per={per} n={n}");
                assert_eq!(split.iter().map(|s| s.len()).sum::<usize>(), n);
                assert!(split.iter().all(|s| s.len() <= per));
                for (i, s) in split.iter().enumerate() {
                    assert_eq!(&ops[c.chunk_range(n, i)], *s, "per={per} n={n} chunk {i}");
                }
            }
            assert_eq!(c.chunk_count(0), 1);
            assert_eq!(c.chunk_range(0, 0), 0..0);
        }
    }

    /// A typo stops the run rather than silently proving a different shape.
    #[test]
    #[should_panic(expected = "must be a base-2 row exponent")]
    fn a_malformed_balu_knob_panics() {
        let _ = BaluChunking::from_env_value(Some("2^22"));
    }
}
