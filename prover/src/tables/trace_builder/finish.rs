//! [`FinishPlan::new`] gathers the whole-run LT, BITWISE, HALT, register, public output and page
//! inputs, then counts the tables in [`RestHeader`] without generating them.
//! [`FinishPlan::emit_all`] builds the tables and rejects a layout that disagrees with the header
//! used for the statement.

use super::super::{arith256, arith256_div, arith256_wide};
use super::arith_calls::ArithmeticRows;
use super::*;
use crate::call_tables::{
    ARITHMETIC_ROWS_PER_TABLE, BN254_CALL_ROWS, CallTable, FIELD_CALL_MAX_ROWS,
};
use crate::tables::fp381::{self, Fp381Operation};
use crate::tables::trace_hash::with_seed;
use crate::tables::{bn254, bn254_steps};
use executor::fp381::Field;

/// What a statement reads off a build before any of its tables exists.
#[derive(Clone)]
pub(crate) struct RestHeader {
    /// How many tables each counted chip makes ([`Traces::table_counts`] of the
    /// tables the plan builds).
    pub(crate) table_counts: crate::TableCounts,
    /// One a PAGE table, in their order (none in a continuation epoch).
    pub(crate) page_configs: Vec<PageConfig>,
    pub(crate) public_output_bytes: Vec<u8>,
    pub(crate) num_blake3_ops: usize,
    /// The CPU tables' heights, in order: what fixes each one's timestamp base
    /// and the final PC timestamp (`tables::cpu::timestamp_bases`), so a block's
    /// AIRs can be built before its tables are.
    pub(crate) cpu_heights: Vec<usize>,
    /// The rest is handed on in AIR order but BITWISE, which comes after every
    /// other ([`StreamSkip::bitwise_last`], [`hand_on_order_first`]): the order the
    /// layout admits.
    pub(crate) bitwise_last: bool,
    /// BITWISE's lookups from LT's, BRANCH's and BYTEWISE's tables, counted as
    /// each is built ([`StreamSkip::bitwise_from_tables`]), BITWISE last.
    pub(crate) bitwise_from_tables: bool,
    /// KECCAK_RND's tables are handed on before every other, in their AIR
    /// order, then the rest as [`Self::bitwise_last`] says
    /// ([`StreamSkip::keccak_rnd_first`], [`hand_on_order_first`]): the order
    /// the layout admits.
    pub(crate) keccak_rnd_first: bool,
    /// The page tables are handed on right after KECCAK_RND's (or first,
    /// without them), in their AIR order ([`StreamSkip::pages_first`]): the
    /// order the layout admits.
    pub(crate) pages_first: bool,
    /// The fused memory format's MEM_LOAD and MEM_STORE tables (none under the
    /// split format): counted apart from [`crate::TableCounts`], which a proof
    /// archives as it always has.
    pub(crate) fused_counts: [usize; 2],
    /// The word memory format's tables, family by family (none under any other
    /// format), counted apart as the fused ones.
    pub(crate) word_counts: [usize; 7],
    /// The call tables the plan counts ([`Traces::call_counts`]: `[id,
    /// tables]` a kind, in increasing order of id; none under any other
    /// format than the word one), what a streamed rest builds its call
    /// tables' AIRs from. The finish is refused when the tables it builds,
    /// whole or streamed, are not these.
    pub(crate) call_counts: Vec<[u64; 2]>,
    /// The page runs the plan cut its page tables at
    /// ([`StreamSkip::page_run_log2`]): one table a page at 0.
    pub(crate) page_run_log2: u8,
}

impl RestHeader {
    /// [`Traces::runtime_page_ranges`] of the tables the plan builds.
    pub(crate) fn runtime_page_ranges(&self) -> Vec<crate::RuntimePageRange> {
        runtime_page_ranges_of(&self.page_configs)
    }
}

/// [`crate::TableCounts`] field by field, to compare two.
pub(super) fn counts_of(c: &crate::TableCounts) -> [usize; 23] {
    [
        c.cpu,
        c.lt,
        c.memw,
        c.memw_aligned,
        c.load,
        c.mul,
        c.dvrm,
        c.shift,
        c.branch,
        c.memw_register,
        c.eq,
        c.bytewise,
        c.store,
        c.cpu32,
        c.keccak,
        c.keccak_rnd,
        c.ecsm,
        c.ecdas,
        c.hint,
        c.copy,
        c.blake3,
        c.is_wh,
        c.ecrec,
    ]
}

/// LT's ops as phase 3 leaves them: the segments its list is the
/// concatenation of, in this order ([`Segmented`]); with
/// [`StreamSkip::concat_lt`], all of them in `walk`.
#[derive(Default)]
struct LtLists {
    /// The walk's LT ops not streamed and what DVRM implies, in blocks.
    walk: BlockVec<LtOperation>,
    /// The phase-3 LT ops of the MEMW and MEMW_A ops a windowed build dropped.
    memw_lt: CompactLt,
    /// The phase-3 LT ops of the MEMW ops left.
    from_memw: Vec<LtOperation>,
    memw_aligned_lt: CompactLt,
    from_memw_aligned: Vec<LtOperation>,
    /// HINT's range checks.
    from_hints: Vec<LtOperation>,
}

impl LtLists {
    fn segments(&self) -> Segmented<'_, LtOperation> {
        let mut parts: Vec<Part<'_, LtOperation>> = self.walk.parts().map(Part::Ops).collect();
        parts.extend([
            Part::Compact(&self.memw_lt),
            Part::Ops(&self.from_memw),
            Part::Compact(&self.memw_aligned_lt),
            Part::Ops(&self.from_memw_aligned),
            Part::Ops(&self.from_hints),
        ]);
        Segmented { parts }
    }

    /// The parts of [`Self::segments`] that hold the comparisons phase 3
    /// derived from MEMW and MEMW_A ops (the four after the walk's), when
    /// `merge` ([`StreamSkip::lt_merge`]); `None` otherwise. With
    /// [`StreamSkip::concat_lt`] those four are empty: nothing merges.
    fn merged_parts(&self, merge: bool) -> LtMergedParts {
        let walk = self.walk.parts().count();
        merge.then_some(walk..walk + 4)
    }

    /// The rows of LT's table of ops `start..end` ([`lt_chunk_rows`]): what
    /// its table is built from and its per-row lookups are counted from.
    fn rows(&self, start: usize, end: usize, merge: bool) -> Vec<(LtOperation, u64)> {
        lt_chunk_rows(&self.segments(), &self.merged_parts(merge), start, end)
    }
}

/// How many tables a chunked list of `len` ops makes at `max` ops a table, the
/// first `skip` of them streamed ahead: [`chunk_and_generate_skipping`]'s and
/// [`chunk_and_generate_segmented`]'s count (`tails`: the list holds only the
/// ops past the streamed chunks; `optional`: an empty list makes no table).
pub(super) fn chunked(
    len: usize,
    max: usize,
    skip: usize,
    tails: bool,
    optional: bool,
) -> Result<usize, Error> {
    let chunks = len.div_ceil(max.max(1));
    if skip == 0 {
        return Ok(if len == 0 && !optional { 1 } else { chunks });
    }
    if tails {
        return Ok(skip + chunks);
    }
    if skip > chunks {
        return Err(Error::Prover(format!(
            "{skip} chunks were streamed but the run has {chunks} of this table"
        )));
    }
    Ok(chunks)
}

/// A build's table phase, planned: every list phase 5 reads, what phases 3 and
/// 4 derived from them, and the [`RestHeader`]. See the module docs.
pub(super) struct FinishPlan<'a> {
    memory_state: &'a MemoryState,
    register_init: &'a [u32],
    decode_trace: TraceTable<GoldilocksField, GoldilocksExtension>,
    decode_table: &'a DecodeTable,
    max_rows: &'a crate::tables::MaxRowsConfig,
    l2g_memory_bookend: bool,
    skip: StreamSkip,
    cpu_ops: Vec<CpuOperation>,
    /// One a CPU op under the in-row register format; empty otherwise.
    cpu_side: Vec<super::super::cpu::CpuSide>,
    memw_ops: Vec<MemwOperation>,
    memw_aligned_ops: Vec<memw_aligned::AlignedRow>,
    memw_register_rows: Vec<RegRow>,
    load_ops: Vec<LoadOperation>,
    lt: LtLists,
    shift_ops: BlockVec<ShiftOperation>,
    branch_ops: CompactBranch,
    mul_ops: BlockVec<(MulOperation, bool)>,
    dvrm_ops: BlockVec<(DvrmOperation, bool)>,
    copy_ops: BlockVec<copy::CopyOperation>,
    keccak_ops: BlockVec<KeccakOperation>,
    blake3_ops: BlockVec<Blake3Operation>,
    blake3_absorb_ops: BlockVec<blake3::Blake3AbsorbOperation>,
    eq_ops: CompactEq,
    bytewise_ops: CompactBytewise,
    store_ops: BlockVec<store::StoreOperation>,
    cpu32_ops: BlockVec<cpu32::Cpu32Operation>,
    ecsm_ops: BlockVec<ecsm::EcsmOperation>,
    ecdas_ops: BlockVec<ecdas::CompactEcdasOp>,
    /// ECDAS's rows' BITWISE lookups, counted where the ECREC witnesses were
    /// computed (`LAMBDA_VM_FINISH_EARLY=ecdas-count`,
    /// [`ecrec::EcdasCount`]): phase 4 adds these instead of counting the
    /// rows. `None`: it counts the rows.
    ecdas_planes: Option<std::sync::Arc<Vec<bitwise::BitwisePlane>>>,
    hint_ops: BlockVec<hint::HintOperation>,
    ecrec_ops: BlockVec<ecrec::EcrecOperation>,
    /// The fused memory format's rows; empty under the split format.
    mem_load_rows: Vec<super::super::mem_load::MemLoadRow>,
    mem_store_rows: Vec<super::super::mem_store::MemStoreRow>,
    /// The word memory format's CPU word-table rows; empty under any other.
    word_rows: super::WordRows,
    /// IS_WH's rows ([`is_wh::dedup_is_wh_rows`] over KECCAK's state addresses),
    /// shared by its BITWISE lookups and its table.
    is_wh_rows: Vec<(is_wh::IsWhKey, u64)>,
    bitwise: BitwiseCount<'a>,
    num_padding_rows: usize,
    halt_timestamp: u64,
    halt_next_pc: u64,
    register_final_state: FinalRegisterStateMap,
    header: RestHeader,
    /// [`Self::cut_line`].
    cut_line: Option<String>,
    /// How many of the CPU ops' first ones had DECODE's lookups counted where
    /// they were made ([`PreCounted::cpu_decoded`]): DECODE counts the rest.
    cpu_decoded: usize,
}

/// The lists phase 4 counts the BITWISE lookups of ([`count_bitwise`]).
#[derive(Clone, Copy)]
struct P4Lists<'s> {
    lt: &'s LtLists,
    shift_ops: &'s BlockVec<ShiftOperation>,
    store_ops: &'s BlockVec<store::StoreOperation>,
    memw_aligned_ops: &'s [memw_aligned::AlignedRow],
    memw_register_rows: &'s [RegRow],
    branch_ops: &'s CompactBranch,
    mul_ops: &'s BlockVec<(MulOperation, bool)>,
    dvrm_ops: &'s BlockVec<(DvrmOperation, bool)>,
    eq_ops: &'s CompactEq,
    bytewise_ops: &'s CompactBytewise,
    keccak_ops: &'s BlockVec<KeccakOperation>,
    ecdas_ops: &'s BlockVec<ecdas::CompactEcdasOp>,
    /// [`FinishPlan::ecdas_planes`]: added instead of `ecdas_ops` counted.
    ecdas_planes: Option<&'s [bitwise::BitwisePlane]>,
    copy_ops: &'s BlockVec<copy::CopyOperation>,
    blake3_ops: &'s BlockVec<Blake3Operation>,
    blake3_absorb_ops: &'s BlockVec<blake3::Blake3AbsorbOperation>,
    ecsm_ops: &'s BlockVec<ecsm::EcsmOperation>,
    hint_ops: &'s BlockVec<hint::HintOperation>,
    ecrec_ops: &'s BlockVec<ecrec::EcrecOperation>,
    /// The SHA-256 calls' records (the SHA256 tables' rows).
    sha256_ops: &'s [super::super::sha256::Operation],
    arithmetic: &'s ArithmeticRows,
    /// The field calls ([`super::WordRows::field_calls`]).
    field_calls: [&'s [Fp381Operation]; Field::ALL.len()],
    /// The bn254 multiplications ([`super::WordRows::bn254`]).
    bn254: &'s [bn254::Bn254Operation],
    is_wh_rows: &'s [(is_wh::IsWhKey, u64)],
    max_rows: &'s crate::tables::MaxRowsConfig,
    num_padding_rows: usize,
    /// The byte checks SHIFT's and KECCAK_RND's padding rows send
    /// ([`padding_byte_checks`]).
    padding_byte_checks: u64,
    /// How the count runs ([`P4Mode`]).
    mode: P4Mode,
}

/// How phase 4 counts: the per-row lookups on the pool and how
/// ([`StreamSkip::p4_rows`], [`StreamSkip::p4_by`]), and LT's and KECCAK's
/// lookups straight into the histograms ([`StreamSkip::p4_direct`]).
#[derive(Clone, Copy)]
struct P4Mode {
    rows_on_pool: bool,
    by: RowCount,
    direct: bool,
    /// LT's, BRANCH's and BYTEWISE's lookups are left to their tables' jobs
    /// ([`StreamSkip::bitwise_from_tables`]): none of their ops is read here.
    from_tables: bool,
    /// Which byte checks KECCAK_RND sends ([`StreamSkip::keccak_rnd_form`]).
    keccak_rnd_form: keccak_rnd::KeccakRndForm,
    /// Which relations ECDAS proves its steps with ([`StreamSkip::ecdas_form`]).
    ecdas_form: ecdas::EcdasForm,
    /// LT's per-row lookups are counted from merged rows ([`lt_count_merge`]).
    lt_merge: bool,
}

impl P4Mode {
    fn of(skip: &StreamSkip) -> Self {
        Self {
            rows_on_pool: skip.p4_rows,
            by: skip.p4_by,
            direct: skip.p4_direct,
            from_tables: false,
            keccak_rnd_form: skip.keccak_rnd_form,
            ecdas_form: skip.ecdas_form,
            lt_merge: lt_count_merge(skip),
        }
    }
}

/// Whether LT's per-row lookups are counted from merged rows: the tables'
/// rule ([`StreamSkip::lt_merge`]), but the map's under a test's fault
/// ([`StreamSkip::lt_merge_count_fault`]).
fn lt_count_merge(skip: &StreamSkip) -> bool {
    #[cfg(test)]
    if skip.lt_merge_count_fault {
        return false;
    }
    skip.lt_merge
}

/// PAGE's BITWISE lookups, from the initial image and the memory state.
type PageCount<'a> = Box<dyn Fn(&mut bitwise::BitwiseHistogram) + Send + Sync + 'a>;

/// The SHA-256 calls a BITWISE collector counts the tables' lookups of.
const SHA256_COUNT_CALLS: usize = 1024;

/// Phase 4: the BITWISE histogram of every source, the in-walk lookups
/// (`bitwise_ops`) and PAGE's (`page`) with them, on top of what the windows
/// counted (`pre`). With `own_threads`, the buckets run on threads of their
/// own instead of the pool.
fn count_bitwise(
    lists: P4Lists<'_>,
    bitwise_ops: &BlockVec<BitwiseOperation>,
    page: Option<&(dyn Fn(&mut bitwise::BitwiseHistogram) + Sync)>,
    pre: Option<PreCounted>,
    #[cfg_attr(not(feature = "parallel"), allow(unused_variables))] own_threads: bool,
) -> bitwise::BitwiseHistogram {
    let P4Lists {
        lt,
        shift_ops,
        store_ops,
        memw_aligned_ops,
        memw_register_rows,
        branch_ops,
        mul_ops,
        dvrm_ops,
        eq_ops,
        bytewise_ops,
        keccak_ops,
        ecdas_ops,
        ecdas_planes,
        copy_ops,
        blake3_ops,
        blake3_absorb_ops,
        ecsm_ops,
        hint_ops,
        ecrec_ops,
        sha256_ops,
        arithmetic,
        field_calls,
        bn254,
        is_wh_rows,
        max_rows,
        num_padding_rows,
        padding_byte_checks,
        mode:
            P4Mode {
                rows_on_pool,
                by,
                direct,
                from_tables,
                keccak_rnd_form,
                ecdas_form,
                lt_merge,
            },
    } = lists;
    let lt_ops = lt.segments();
    let lt_merged = lt.merged_parts(lt_merge);
    let branch_segments = branch_ops.segments();
    let bytewise_segments = bytewise_ops.segments();
    // The MEMW_A and SHIFT rows their walkers counted where they made them
    // ([`PreCounted::memw_aligned_rows`], [`PreCounted::shift_rows`]): the rest.
    let (aligned_counted, shift_counted) = pre
        .as_ref()
        .map_or((0, 0), |pre| (pre.memw_aligned_rows, pre.shift_rows));
    let memw_aligned_ops = &memw_aligned_ops[aligned_counted.min(memw_aligned_ops.len())..];
    let shift_parts: Vec<&[ShiftOperation]> = {
        let mut skip = shift_counted;
        shift_ops
            .parts()
            .filter_map(|part| {
                let from = skip.min(part.len());
                skip -= from;
                (from < part.len()).then(|| &part[from..])
            })
            .collect()
    };
    // BITWISE counts combine by addition, so collect independent sources in parallel and sum the
    // histograms. MUL and DVRM deduplicate inside each table. Keep the same chunk sizes or their
    // per-instance sign and range sends will disagree with the counts. Continuation PAGE counts
    // belong to L2G. Count dense sources directly into the histogram to avoid building a full
    // lookup list.
    type Collector<'a> = Box<dyn Fn(&mut bitwise::BitwiseHistogram) + Sync + 'a>;
    let mul_chunk = max_rows.mul;
    let dvrm_chunk = max_rows.dvrm;
    // The sources that are a sum over their ops are cut into slices of whole ops, so phase 4's
    // buckets share them (a whole source was one bucket's long pole) and no slice's list of
    // lookups grows with the run. MUL and DVRM deduplicate per instance, so each of their
    // slices is one instance. The in-walk lookups and MEMW_R are split in the parallel path
    // below; the rest stay one collector each.
    let mut collectors: Vec<Collector> = Vec::new();
    // Where each source's collectors start in `collectors`, in order, so the
    // parallel path can say what each source cost (the `BLOCK P4 ROWS` line).
    let mut starts: Vec<(&'static str, usize)> = Vec::new();
    // LT's segments slice by slice; a compact one through a temporary of a
    // slice's ops at a time.
    starts.push(("LT", collectors.len()));
    // Counted straight into the histogram (`skip.p4_direct`), or
    // through each slice's list of lookups, as before.
    let lt_lookups = move |slice: &[LtOperation], h: &mut bitwise::BitwiseHistogram| {
        if direct {
            count_bitwise_from_lt_ops(slice, h)
        } else {
            h.add_ops(&collect_bitwise_from_lt_ops(slice))
        }
    };
    let lt_slice = p4_slice_len(P4Source::Lt, mul_chunk, dvrm_chunk);
    for part in lt_ops.parts.iter().filter(|_| !from_tables) {
        match *part {
            Part::Ops(ops) => {
                for slice in ops.chunks(lt_slice) {
                    collectors.push(Box::new(move |h| lt_lookups(slice, h)));
                }
            }
            Part::Compact(compact) => {
                for start in (0..compact.len()).step_by(lt_slice) {
                    collectors.push(Box::new(move |h| {
                        let mut slice = Vec::new();
                        compact.expand_into(start, start + lt_slice, &mut slice);
                        lt_lookups(&slice, h)
                    }));
                }
            }
        }
    }
    // MUL and DVRM deduplicate per instance: their slices are the
    // instances of the concatenation (copied only where one straddles two
    // blocks). The other sources are sums over their ops: block by block.
    starts.push(("MUL", collectors.len()));
    let mul_slice = p4_slice_len(P4Source::Mul, mul_chunk, dvrm_chunk);
    for k in 0..mul_ops.len().div_ceil(mul_slice) {
        let mul_ops = &mul_ops;
        collectors.push(Box::new(move |h| {
            let slice = mul_ops.range(k * mul_slice, (k + 1) * mul_slice);
            h.add_ops(&collect_bitwise_from_mul(&slice, mul_chunk))
        }));
    }
    starts.push(("DVRM", collectors.len()));
    let dvrm_slice = p4_slice_len(P4Source::Dvrm, mul_chunk, dvrm_chunk);
    for k in 0..dvrm_ops.len().div_ceil(dvrm_slice) {
        let dvrm_ops = &dvrm_ops;
        collectors.push(Box::new(move |h| {
            let slice = dvrm_ops.range(k * dvrm_slice, (k + 1) * dvrm_slice);
            h.add_ops(&collect_bitwise_from_dvrm(&slice, dvrm_chunk))
        }));
    }
    starts.push(("BRANCH", collectors.len()));
    let branch_slice = p4_slice_len(P4Source::Branch, mul_chunk, dvrm_chunk);
    let branch_slices = if from_tables {
        0
    } else {
        branch_ops.len().div_ceil(branch_slice.max(1))
    };
    for k in 0..branch_slices {
        let branch_ops = &branch_ops;
        collectors.push(Box::new(move |h| {
            let slice = branch_ops.range(k * branch_slice, (k + 1) * branch_slice);
            h.add_ops(&collect_bitwise_from_branch_ops(&slice))
        }));
    }
    starts.push(("SHIFT", collectors.len()));
    let shift_slice = p4_slice_len(P4Source::Shift, mul_chunk, dvrm_chunk);
    for slice in shift_parts
        .iter()
        .copied()
        .flat_map(|part| part.chunks(shift_slice))
    {
        collectors.push(Box::new(move |h| {
            h.add_ops(&shift::collect_bitwise_from_shift(slice))
        }));
    }
    starts.push(("BYTEWISE", collectors.len()));
    let bytewise_slice = p4_slice_len(P4Source::Bytewise, mul_chunk, dvrm_chunk);
    let bytewise_slices = if from_tables {
        0
    } else {
        bytewise_ops.len().div_ceil(bytewise_slice.max(1))
    };
    for k in 0..bytewise_slices {
        let bytewise_ops = &bytewise_ops;
        collectors.push(Box::new(move |h| {
            for op in bytewise_ops.range(k * bytewise_slice, (k + 1) * bytewise_slice) {
                h.add_ops(&op.collect_bitwise_ops());
            }
        }));
    }
    starts.push(("EQ", collectors.len()));
    let eq_slice = p4_slice_len(P4Source::Eq, mul_chunk, dvrm_chunk);
    for k in 0..eq_ops.len().div_ceil(eq_slice.max(1)) {
        let eq_ops = &eq_ops;
        collectors.push(Box::new(move |h| {
            for op in eq_ops.range(k * eq_slice, (k + 1) * eq_slice) {
                h.add_ops(&op.collect_bitwise_ops());
            }
        }));
    }
    starts.push(("STORE", collectors.len()));
    let store_slice = p4_slice_len(P4Source::Store, mul_chunk, dvrm_chunk);
    for slice in store_ops.parts().flat_map(|part| part.chunks(store_slice)) {
        collectors.push(Box::new(move |h| {
            for op in slice {
                h.add_ops(&op.collect_bitwise_ops());
            }
        }));
    }
    starts.push(("MEMW_A", collectors.len()));
    for slice in memw_aligned_ops.chunks(p4_slice_len(P4Source::MemwAligned, mul_chunk, dvrm_chunk))
    {
        collectors.push(Box::new(move |h| {
            h.add_ops(&collect_bitwise_from_memw_aligned(slice))
        }));
    }
    starts.push(("KECCAK", collectors.len()));
    let keccak_slice = p4_slice_len(P4Source::Keccak, mul_chunk, dvrm_chunk);
    for slice in keccak_ops
        .parts()
        .flat_map(|part| part.chunks(keccak_slice))
    {
        collectors.push(Box::new(move |h| {
            if direct {
                count_bitwise_from_keccak_for(slice, keccak_rnd_form, h)
            } else {
                h.add_ops(&collect_bitwise_from_keccak_for(slice, keccak_rnd_form))
            }
        }));
    }
    starts.push(("ECDAS", collectors.len()));
    if let Some(planes) = ecdas_planes {
        // Counted where the ECREC witnesses were computed: added, a
        // collector a plane.
        for plane in planes {
            collectors.push(Box::new(move |h| h.merge_plane(plane)));
        }
    } else {
        let ecdas_slice = p4_slice_len(P4Source::Ecdas, mul_chunk, dvrm_chunk);
        for slice in ecdas_ops.parts().flat_map(|part| part.chunks(ecdas_slice)) {
            collectors.push(Box::new(move |h| {
                h.add_ops(&collect_bitwise_from_compact_ecdas_in(slice, ecdas_form))
            }));
        }
    }
    // COPY's rows are millions at a block's size: a collector a block of
    // them, each counted straight into its histogram.
    starts.push(("COPY", collectors.len()));
    for part in copy_ops.parts() {
        collectors.push(Box::new(move |h| count_bitwise_from_copy(part, h)));
    }
    for (k, name) in ["BLAKE3", "ECSM", "HINT", "ECREC", "PADDING"]
        .into_iter()
        .enumerate()
    {
        starts.push((name, collectors.len() + k));
    }
    collectors.extend([
        // Small lists, one block each at a block's size: whole.
        Box::new(|h: &mut bitwise::BitwiseHistogram| {
            if !strip_blake3_side_effects() {
                h.add_ops(&collect_bitwise_from_blake3(
                    &blake3_ops.whole(),
                    &blake3_absorb_ops.whole(),
                ));
            }
        }) as Collector,
        Box::new(|h| h.add_ops(&collect_bitwise_from_ecsm(&ecsm_ops.whole()))),
        Box::new(|h| h.add_ops(&collect_bitwise_from_hint(&hint_ops.whole()))),
        Box::new(|h| h.add_ops(&collect_bitwise_from_ecrec(&ecrec_ops.whole()))),
        Box::new(|h| add_padding_byte_checks(h, num_padding_rows)),
    ]);
    // The SHA-256 tables' lookups (~1.7 k a call): a collector a block of
    // calls.
    starts.push(("SHA256", collectors.len()));
    for slice in sha256_ops.chunks(SHA256_COUNT_CALLS) {
        collectors.push(Box::new(move |h| {
            h.add_ops(&super::super::sha256::bitwise_ops(slice))
        }));
    }
    starts.push((arith256::NAME, collectors.len()));
    for slice in arithmetic.modular.chunks(1024) {
        collectors.push(Box::new(move |h| {
            for op in slice {
                h.add_ops(&arith256::bitwise_ops(op));
            }
        }));
    }
    starts.push((arith256_wide::NAME, collectors.len()));
    for slice in arithmetic.wide.chunks(1024) {
        collectors.push(Box::new(move |h| {
            for op in slice {
                h.add_ops(&arith256_wide::bitwise_ops(op));
            }
        }));
    }
    starts.push((arith256_div::NAME, collectors.len()));
    for slice in arithmetic.divide.chunks(1024) {
        collectors.push(Box::new(move |h| {
            for op in slice {
                h.add_ops(&arith256_div::bitwise_ops(op));
            }
        }));
    }
    // The field calls' tables' lookups (up to ~380 a call): a collector a
    // block of calls, kind by kind.
    starts.push(("FIELD_CALLS", collectors.len()));
    for calls in field_calls {
        for slice in calls.chunks(1024) {
            collectors.push(Box::new(move |h| {
                for op in slice {
                    h.add_ops(&fp381::bitwise_ops(op));
                }
            }));
        }
    }
    // The bn254 multiplications' rows' lookups: a call's row and its steps'
    // (each call's ladder made again here), a collector a block of calls;
    // none when their tables count them as they build them (`from_tables`).
    // A call whose rows cannot be made counts nothing: its step or call
    // table's job refuses it by name, before any proof.
    starts.push((bn254::NAME, collectors.len()));
    for slice in bn254.chunks(16).filter(|_| !from_tables) {
        collectors.push(Box::new(move |h| {
            for op in slice {
                let Ok((row, steps)) = bn254_steps::call_rows(op) else {
                    continue;
                };
                h.add_ops(&bn254::row_bitwise_ops(&row));
                for step in &steps {
                    h.add_ops(&bn254_steps::row_bitwise_ops(step));
                }
            }
        }));
    }
    // The per-row lookups (`types::MU_MAX`): the μ bound every row of a
    // deduplicating table sends, padding rows included, and the byte checks
    // SHIFT's and KECCAK_RND's padding rows send, over exactly the tables
    // this build generates, a collector a table: the chunks of the lists here
    // ([`list_chunks`]); with only the tails kept, the streamed chunks' were
    // counted as they were handed out (their full chunks' padding here).
    // With `skip.p4_rows` they are counted on the whole pool instead
    // (`count_row_lookups`, below).
    starts.push(("LT_ROWS", collectors.len()));
    for (start, end) in list_chunks(lt_ops.len(), max_rows.lt)
        .into_iter()
        .filter(|_| !rows_on_pool && !from_tables)
    {
        let (lt_ops, lt_merged) = (&lt_ops, &lt_merged);
        collectors.push(Box::new(move |h| {
            h.add_ops(&lt_rows_lookups(&lt_chunk_rows(
                lt_ops, lt_merged, start, end,
            )))
        }));
    }
    starts.push(("BRANCH_ROWS", collectors.len()));
    for (start, end) in list_chunks(branch_segments.len(), max_rows.branch)
        .into_iter()
        .filter(|_| !rows_on_pool && !from_tables)
    {
        let branch_segments = &branch_segments;
        collectors.push(Box::new(move |h| {
            h.add_ops(&branch_row_lookups(&branch_segments.range(start, end)))
        }));
    }
    starts.push(("BYTEWISE_ROWS", collectors.len()));
    for (start, end) in list_chunks(bytewise_segments.len(), max_rows.bytewise)
        .into_iter()
        .filter(|_| !rows_on_pool && !from_tables)
    {
        let bytewise_segments = &bytewise_segments;
        collectors.push(Box::new(move |h| {
            h.add_ops(&bytewise_row_lookups(&bytewise_segments.range(start, end)))
        }));
    }
    let count_rows = || {
        (rows_on_pool && !from_tables).then(|| {
            count_row_lookups(
                &lt_ops,
                &lt_merged,
                &branch_segments,
                &bytewise_segments,
                max_rows,
                by,
            )
        })
    };
    // Without a row count there is no `BLOCK P4 ROWS` line to say the
    // collectors' walls on: one that says why.
    #[cfg(feature = "parallel")]
    if from_tables {
        start_row_scan_line(
            "BLOCK P4 ROWS: none in phase 4 · LT's, BRANCH's and BYTEWISE's lookups counted from \
             their tables' rows"
                .to_string(),
        );
    }
    starts.push(("PADDING", collectors.len()));
    collectors.push(Box::new(move |h| {
        h.bump_n(
            BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, 0, 0),
            padding_byte_checks,
        )
    }));
    starts.push(("IS_WH", collectors.len()));
    collectors.push(Box::new(|h| {
        is_wh::collect_bitwise_from_is_wh(is_wh_rows, h)
    }));
    starts.push(("PAGE", collectors.len()));
    if let Some(page) = page {
        collectors.push(Box::new(move |h| page(h)));
    }
    let (mut base, counted_iw, counted_reg) = match pre {
        Some(pre) => (pre.histogram, pre.bitwise_ops, pre.memw_register_rows),
        None => (bitwise::BitwiseHistogram::new(), 0, 0),
    };
    // The in-walk lookups past the counted ones, block by block.
    let mut skip_iw = counted_iw;
    let uncounted_iw: Vec<&[BitwiseOperation]> = bitwise_ops
        .parts()
        .filter_map(|part| {
            let from = skip_iw.min(part.len());
            skip_iw -= from;
            (from < part.len()).then(|| &part[from..])
        })
        .collect();
    let uncounted_reg = &memw_register_rows[counted_reg..];

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        // Cap concurrent 80 MiB histograms at `cap` to bound peak memory. The two dominant
        // sources — the in-walk lookups and MEMW_R (each tens of millions of items) — are
        // split into ~`cap` row-range slices so they parallelize INTERNALLY instead of each
        // pinning one core while the rest idle. Every unit (whole collectors + the heavy
        // slices) is round-robined into exactly `cap` buckets, one histogram each, so the
        // split heavy work is spread across buckets rather than piled into one.
        // add_ops/bump/merge form a commutative monoid, so any partition yields
        // byte-identical multiplicities (same as the serial fallback below).
        let cap = rayon::current_num_threads().clamp(1, 8);
        let mut units: Vec<(&'static str, Collector)> =
            Vec::with_capacity(collectors.len() + 2 * cap);
        let iw_total: usize = uncounted_iw.iter().map(|part| part.len()).sum();
        let iw_chunk = iw_total.div_ceil(cap).max(1);
        for slice in uncounted_iw.iter().flat_map(|part| part.chunks(iw_chunk)) {
            units.push(("IN_WALK", Box::new(move |h| h.add_ops(slice))));
        }
        let reg_chunk = uncounted_reg.len().div_ceil(cap).max(1);
        for slice in uncounted_reg.chunks(reg_chunk) {
            units.push((
                "MEMW_R",
                Box::new(move |h| memw_register::collect_bitwise_from_memw_register(slice, h)),
            ));
        }
        let mut at = 0usize;
        for (k, unit) in collectors.into_iter().enumerate() {
            while at + 1 < starts.len() && starts[at + 1].1 <= k {
                at += 1;
            }
            let name = starts.get(at).filter(|s| s.1 <= k).map_or("OTHER", |s| s.0);
            units.push((name, unit));
        }

        let mut buckets: Vec<Vec<(&'static str, Collector)>> =
            (0..cap).map(|_| Vec::new()).collect();
        for (i, unit) in units.into_iter().enumerate() {
            buckets[i % cap].push(unit);
        }
        // The row counts on the pool beside the buckets; the line says how
        // long the buckets took beside them, and what each source cost.
        type Run = (
            bitwise::BitwiseHistogram,
            Vec<(&'static str, f64)>,
            f64,
            f64,
        );
        let run_bucket = |bucket: &Vec<(&'static str, Collector)>| -> Run {
            let begun = std::time::Instant::now();
            let mut h = bitwise::BitwiseHistogram::new();
            let mut by: Vec<(&'static str, f64)> = Vec::new();
            for (name, f) in bucket {
                let t = std::time::Instant::now();
                f(&mut h);
                add_source_seconds(&mut by, name, t.elapsed().as_secs_f64());
            }
            let wall = begun.elapsed().as_secs_f64();
            (h, by, wall, wall)
        };
        let merge_runs = |(mut a, mut by, most, least): Run, (b, more, m, l): Run| -> Run {
            a.merge(&b);
            for (name, secs) in more {
                add_source_seconds(&mut by, name, secs);
            }
            (a, by, most.max(m), least.min(l))
        };
        let run_bucket = &run_bucket;
        let buckets = &buckets;
        // On the pool, or beside the rest's builds on threads of their own, so
        // the pool's queue of builds cannot hold the buckets back.
        let run_buckets = |own: bool| {
            let started = std::time::Instant::now();
            let reduced = if own {
                std::thread::scope(|scope| {
                    let running: Vec<_> = buckets
                        .iter()
                        .map(|bucket| scope.spawn(move || run_bucket(bucket)))
                        .collect();
                    running
                        .into_iter()
                        .map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .reduce(merge_runs)
                })
            } else {
                buckets.par_iter().map(run_bucket).reduce_with(merge_runs)
            };
            (reduced, started.elapsed().as_secs_f64())
        };
        let (reduced, rows) = if own_threads {
            std::thread::scope(|scope| {
                let counting = scope.spawn(count_rows);
                let reduced = run_buckets(true);
                let rows = counting
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e));
                (reduced, rows)
            })
        } else {
            rayon::join(|| run_buckets(false), count_rows)
        };
        let (reduced, collectors) = reduced;
        let reduced = reduced.map(|(h, by, most, least)| {
            if rows.is_some() || from_tables {
                add_to_row_scan_line(&format!(
                    " · beside it, phase 4's other collectors in {collectors:.2} s on {cap} \
                     buckets (the longest {most:.2} s, the shortest {least:.2} s) · by source, \
                     summed over the buckets: {}",
                    by.iter()
                        .map(|(name, secs)| format!("{name} {secs:.2} s"))
                        .collect::<Vec<_>>()
                        .join(" · ")
                ));
                add_to_row_scan_line(if direct {
                    " · LT's and KECCAK's lookups counted directly"
                } else {
                    " · LT's and KECCAK's lookups through lists"
                });
            }
            h
        });
        if let Some(reduced) = reduced {
            base.merge(&reduced);
        }
        if let Some(rows) = rows {
            rows.bump_into(&mut base);
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        for part in &uncounted_iw {
            base.add_ops(part);
        }
        memw_register::collect_bitwise_from_memw_register(uncounted_reg, &mut base);
        for f in &collectors {
            f(&mut base);
        }
        if let Some(rows) = count_rows() {
            rows.bump_into(&mut base);
        }
    }
    if rows_on_pool && !from_tables {
        build_stamps::mark("p4 rows pool");
    }
    base
}

/// The BITWISE histogram, counted in [`FinishPlan::new`] or, beside the
/// rest's builds ([`StreamSkip::p4_beside`]), left for BITWISE's own table to
/// count: with it what phase 4 reads that the plan does not keep.
enum BitwiseCount<'a> {
    Counted(bitwise::BitwiseHistogram),
    Beside(Box<P4Pending<'a>>),
}

struct P4Pending<'a> {
    bitwise_ops: BlockVec<BitwiseOperation>,
    page: Option<PageCount<'a>>,
    pre: Option<PreCounted>,
}

/// The lists phase 4 reads, each shared with the units that build its
/// tables ([`FinishPlan::units_keeping`]).
#[derive(Clone)]
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
struct P4Shared {
    lt: std::sync::Arc<LtLists>,
    shift_ops: std::sync::Arc<BlockVec<ShiftOperation>>,
    store_ops: std::sync::Arc<BlockVec<store::StoreOperation>>,
    memw_aligned_ops: std::sync::Arc<Vec<memw_aligned::AlignedRow>>,
    memw_register_rows: std::sync::Arc<Vec<RegRow>>,
    branch_ops: std::sync::Arc<CompactBranch>,
    mul_ops: std::sync::Arc<BlockVec<(MulOperation, bool)>>,
    dvrm_ops: std::sync::Arc<BlockVec<(DvrmOperation, bool)>>,
    eq_ops: std::sync::Arc<CompactEq>,
    bytewise_ops: std::sync::Arc<CompactBytewise>,
    keccak_ops: std::sync::Arc<BlockVec<KeccakOperation>>,
    ecdas_ops: std::sync::Arc<BlockVec<ecdas::CompactEcdasOp>>,
    ecdas_planes: Option<std::sync::Arc<Vec<bitwise::BitwisePlane>>>,
    copy_ops: std::sync::Arc<BlockVec<copy::CopyOperation>>,
    blake3_ops: std::sync::Arc<BlockVec<Blake3Operation>>,
    blake3_absorb_ops: std::sync::Arc<BlockVec<blake3::Blake3AbsorbOperation>>,
    ecsm_ops: std::sync::Arc<BlockVec<ecsm::EcsmOperation>>,
    hint_ops: std::sync::Arc<BlockVec<hint::HintOperation>>,
    ecrec_ops: std::sync::Arc<BlockVec<ecrec::EcrecOperation>>,
    sha256_ops: std::sync::Arc<Vec<super::super::sha256::Operation>>,
    arithmetic: std::sync::Arc<ArithmeticRows>,
    field_calls: [std::sync::Arc<Vec<Fp381Operation>>; Field::ALL.len()],
    bn254: std::sync::Arc<Vec<bn254::Bn254Operation>>,
    is_wh_rows: std::sync::Arc<Vec<(is_wh::IsWhKey, u64)>>,
}

impl P4Shared {
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    fn lists<'s>(
        &'s self,
        max_rows: &'s crate::tables::MaxRowsConfig,
        num_padding_rows: usize,
        padding_byte_checks: u64,
        mode: P4Mode,
    ) -> P4Lists<'s> {
        P4Lists {
            lt: &self.lt,
            shift_ops: &self.shift_ops,
            store_ops: &self.store_ops,
            memw_aligned_ops: &self.memw_aligned_ops,
            memw_register_rows: &self.memw_register_rows,
            branch_ops: &self.branch_ops,
            mul_ops: &self.mul_ops,
            dvrm_ops: &self.dvrm_ops,
            eq_ops: &self.eq_ops,
            bytewise_ops: &self.bytewise_ops,
            keccak_ops: &self.keccak_ops,
            ecdas_ops: &self.ecdas_ops,
            ecdas_planes: self.ecdas_planes.as_deref().map(Vec::as_slice),
            copy_ops: &self.copy_ops,
            blake3_ops: &self.blake3_ops,
            blake3_absorb_ops: &self.blake3_absorb_ops,
            ecsm_ops: &self.ecsm_ops,
            hint_ops: &self.hint_ops,
            ecrec_ops: &self.ecrec_ops,
            sha256_ops: &self.sha256_ops,
            arithmetic: &self.arithmetic,
            field_calls: self.field_calls.each_ref().map(|ops| ops.as_slice()),
            bn254: &self.bn254,
            is_wh_rows: &self.is_wh_rows,
            max_rows,
            num_padding_rows,
            padding_byte_checks,
            mode,
        }
    }
}

impl P4Pending<'_> {
    /// The histogram, counted now over `lists` (`own_threads` as
    /// [`count_bitwise`]).
    fn count(self, lists: P4Lists<'_>, own_threads: bool) -> bitwise::BitwiseHistogram {
        let Self {
            bitwise_ops,
            page,
            pre,
        } = self;
        let page = page.as_deref().map(|p| p as _);
        count_bitwise(lists, &bitwise_ops, page, pre, own_threads)
    }
}

/// The byte checks SHIFT's and KECCAK_RND's padding rows send: the tables of
/// the lists here ([`list_chunks`]) and, with only the tails kept, SHIFT's
/// streamed chunks' full tables.
fn padding_byte_checks(
    shift_ops: usize,
    keccak_ops: usize,
    max_rows: &crate::tables::MaxRowsConfig,
    skip: &StreamSkip,
) -> u64 {
    let shift_padding: usize = list_chunks(shift_ops, max_rows.shift)
        .iter()
        .map(|&(start, end)| padding_rows_of(end - start))
        .sum::<usize>()
        + if skip.tails {
            skip.shift * padding_rows_of(max_rows.shift)
        } else {
            0
        };
    let keccak_rnd_padding = skip.keccak_rnd_form.bitwise_are_bytes_per_row()
        * keccak_rnd_padding_rows(keccak_ops, skip.keccak_rnd_rows, skip.cut_padding);
    (shift_padding + keccak_rnd_padding) as u64
}

/// BITWISE's job: the histogram as counted, or what to count it from.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
enum BitwiseJob<'a> {
    Counted(bitwise::BitwiseHistogram),
    Beside(Box<P4Pending<'a>>, P4Shared),
    /// The other sources' count, sent by the finish's side count ([`Side`]),
    /// and LT's, BRANCH's and BYTEWISE's from their tables ([`FromTables`]).
    FromTables(
        std::sync::mpsc::Receiver<bitwise::BitwiseHistogram>,
        std::sync::Arc<FromTables>,
    ),
}

/// Work the sliding finish runs on a thread of its own while it builds the
/// rest: phase 4's count of the sources BITWISE's job does not get from the
/// tables ([`StreamSkip::bitwise_from_tables`]). BITWISE's job waits for it on
/// a pool thread, so it must not need the pool: its collectors run on threads
/// of their own ([`count_bitwise`] with `own_threads`) and none of them uses
/// the pool.
pub(super) type Side<'a> = Box<dyn FnOnce() + Send + 'a>;

/// BITWISE's lookups from LT's, BRANCH's and BYTEWISE's tables, and the bn254
/// multiplication's step and call tables ([`StreamSkip::bitwise_from_tables`]):
/// each table's job adds its rows' lookups as it builds the table, and
/// BITWISE's job, built after every one of them, takes the sum. A table that
/// adds after BITWISE took it, or a sum short of a table, is refused.
pub(super) struct FromTables {
    counted: std::sync::Mutex<Option<(bitwise::BitwiseHistogram, usize)>>,
    /// The tables that add to it: LT's, BRANCH's, BYTEWISE's, ECDAS_BN254's
    /// and BN254's built units.
    tables: std::sync::atomic::AtomicUsize,
}

impl FromTables {
    fn new() -> Self {
        Self {
            counted: std::sync::Mutex::new(Some((bitwise::BitwiseHistogram::new(), 0))),
            tables: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Adds one table's lookups.
    fn add(&self, plane: &bitwise::BitwisePlane) -> Result<(), Error> {
        let mut counted = self.counted.lock().unwrap_or_else(|e| e.into_inner());
        let (histogram, tables) = counted.as_mut().ok_or_else(|| {
            Error::Prover("a table's BITWISE lookups came after BITWISE was built".into())
        })?;
        histogram.merge_plane(plane);
        *tables += 1;
        Ok(())
    }

    /// The sum, once every table has added to it.
    fn take(&self) -> Result<bitwise::BitwiseHistogram, Error> {
        let (histogram, added) = self
            .counted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| {
                Error::Prover("BITWISE's lookups from the tables were taken twice".into())
            })?;
        let tables = self.tables.load(std::sync::atomic::Ordering::Relaxed);
        if added != tables {
            return Err(Error::Prover(format!(
                "BITWISE was built from {added} of the {tables} tables that send it lookups"
            )));
        }
        Ok(histogram)
    }
}

impl<'a> FinishPlan<'a> {
    /// Phases 3 and 4 and the header, from routed ops ([`super::build_traces`]'s
    /// arguments). `initial_image` controls PAGE: `Some(image)` plans real PAGE
    /// tables and their BITWISE lookups seeded from the initial-memory image;
    /// `None` plans none.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new<I: ImageSource + Sync>(
        ops: CollectedOps,
        initial_image: Option<&'a I>,
        memory_state: &'a MemoryState,
        register_init: &'a [u32],
        decode_trace: TraceTable<GoldilocksField, GoldilocksExtension>,
        decode_table: &'a DecodeTable,
        mut register_state: RegisterState,
        max_rows: &'a crate::tables::MaxRowsConfig,
        private_input: &[u8],
        is_final: bool,
        l2g_memory_bookend: bool,
        skip: &StreamSkip,
        mut pre: Option<PreCounted>,
    ) -> Result<Self, Error> {
        let CollectedOps {
            cpu_ops,
            cpu_side,
            memw_ops,
            memw_aligned_ops,
            memw_register_rows,
            load_ops,
            lt_ops: lt_walk,
            shift_ops,
            bitwise_ops,
            branch_ops,
            mul_ops,
            dvrm_ops,
            copy_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            eq_ops,
            bytewise_ops,
            store_ops,
            cpu32_ops,
            ecsm_ops,
            mut ecdas_ops,
            hint_ops,
            mut ecrec_ops,
            mem_load_rows,
            mem_store_rows,
            word_rows,
        } = ops;
        let words = skip.memory_format == super::super::fused_memory::MemoryFormat::Words;
        // The word memory format keeps no cross-epoch table: a continuation
        // epoch's bookend has no word form.
        if words && l2g_memory_bookend {
            return Err(Error::Prover(
                "the word memory format proves a whole run, not a continuation epoch".to_string(),
            ));
        }
        // Page runs cut PAGE_W's tables: the word memory format's alone.
        if skip.page_run_log2 > 0 && !words {
            return Err(Error::Prover(format!(
                "page runs (2^{} pages) cut PAGE_W's tables: the {:?} memory format has none",
                skip.page_run_log2, skip.memory_format
            )));
        }
        // The ECREC witnesses the walkers handed to the pool, in place.
        let joined = super::resolve_deferred_ecrec(
            &mut ecdas_ops,
            &mut ecrec_ops,
            pre.as_ref()
                .and_then(|pre| pre.ecdas_count.as_ref())
                .map(|count| count.form()),
        )?;
        // ECDAS's lookups counted where the witnesses were computed, when
        // they are every row's (`LAMBDA_VM_FINISH_EARLY=ecdas-count`).
        let ecdas_planes = pre
            .as_mut()
            .and_then(|pre| pre.ecdas_count.take())
            .and_then(|count| {
                let planes = joined.planes(&count, skip.ecdas_form);
                eprintln!(
                    "BLOCK ECDAS COUNT: {}",
                    match &planes {
                        Some(planes) => format!(
                            "ECDAS's lookups counted beside the ECREC witnesses, on {} planes",
                            planes.len()
                        ),
                        None => "not every ECDAS row's lookups counted beside the ECREC \
                                 witnesses: counted from the rows"
                            .to_string(),
                    }
                );
                planes
            })
            .map(std::sync::Arc::new);
        #[cfg(test)]
        if ecdas_planes.is_some() && skip.finish_early.counted {
            super::finish_early::note_ecdas_count();
        }

        // =====================================================================
        // PHASE 3: MEMW → LT (timestamp ordering and overflow checks)
        // =====================================================================
        // LT's list is these segments in this order, kept apart: concatenating them
        // into one list reallocated multi-GiB copies at a block's finish.
        let memw_lt = pre
            .as_mut()
            .map(|pre| std::mem::take(&mut pre.memw_lt))
            .unwrap_or_default();
        let lt_from_memw = collect_lt_from_memw(&memw_ops[skip.memw_lt_done.min(memw_ops.len())..]);
        build_stamps::mark("p3a lt from memw");
        let memw_aligned_lt = pre
            .as_mut()
            .map(|pre| std::mem::take(&mut pre.memw_aligned_lt))
            .unwrap_or_default();
        let lt_from_memw_aligned = collect_lt_from_memw_aligned(
            &memw_aligned_ops[skip.memw_aligned_lt_done.min(memw_aligned_ops.len())..],
        );
        build_stamps::mark("p3b lt from memw_a");
        // HINT range-checks: selector < 3 and both address low limbs < 2^32 - 31 (matching
        // the executor's HintUnknownSelector / HintAddressOverflow rejections). Three LT ops
        // per hint call; the HINT table sends the matching ALU LT interactions.
        let lt_from_hints: Vec<LtOperation> = hint_ops
            .iter()
            .flat_map(|op| {
                [
                    LtOperation::new(op.hint_id, hint::HINT_SELECTOR_BOUND, false),
                    LtOperation::new(op.in_addr & 0xFFFF_FFFF, hint::HINT_ADDR_LIMB_BOUND, false),
                    LtOperation::new(op.out_addr & 0xFFFF_FFFF, hint::HINT_ADDR_LIMB_BOUND, false),
                ]
            })
            .collect();
        let lt = if skip.concat_lt {
            // The A arm: one list, each segment appended and then freed, as before.
            let mut all = lt_walk.into_vec();
            memw_lt.expand_into(0, memw_lt.len(), &mut all);
            drop(memw_lt);
            all.extend(lt_from_memw);
            memw_aligned_lt.expand_into(0, memw_aligned_lt.len(), &mut all);
            drop(memw_aligned_lt);
            all.extend(lt_from_memw_aligned);
            all.extend(lt_from_hints);
            LtLists {
                walk: BlockVec::from_vec(all),
                ..LtLists::default()
            }
        } else {
            LtLists {
                walk: lt_walk,
                memw_lt,
                from_memw: lt_from_memw,
                memw_aligned_lt,
                from_memw_aligned: lt_from_memw_aligned,
                from_hints: lt_from_hints,
            }
        };

        build_stamps::mark("p3 lt");

        // =====================================================================
        // PHASE 4: All → Bitwise lookups
        // =====================================================================
        #[cfg(feature = "instruments")]
        let __sp = stark::instruments::span("p4_bitwise_collect");

        // The committed bytes flow through the COPY chip, so the public output is read
        // off its `write` rows. A zero-length `write` contributes a row that moves no
        // bytes; `count != 0` is exactly the `mu - count_borrows[1]` gate the AIR uses.
        // `dst` is the COMMIT-domain address, the running global byte index.
        // Under the word memory format the commit rows are COPY_W's, each
        // committing its window's bytes by index.
        let public_output_bytes: Vec<u8> = if words {
            let mut pairs: Vec<(u64, u8)> = word_rows
                .copy
                .iter()
                .flat_map(|row| row.commit_pairs())
                .collect();
            pairs.sort_by_key(|&(index, _)| index);
            pairs.into_iter().map(|(_, byte)| byte).collect()
        } else {
            let mut rows: Vec<&copy::CopyOperation> = copy_ops
                .iter()
                .filter(|op| op.functionality == copy::Functionality::Write && op.count != 0)
                .collect();
            rows.sort_by_key(|op| op.dst);
            rows.iter()
                .flat_map(|op| op.value[..op.width as usize].iter().copied())
                .collect()
        };

        // CPU padding rows send ARE_BYTES with all-zero values.
        // Add corresponding ops so the bitwise table multiplicities balance.
        // Without the streamed chunks' ops (`skip.tails`), their full chunks pad too.
        let padding = |len: usize| len.next_power_of_two().max(4) - len;
        let num_padding_rows: usize = cpu_ops
            .chunks(max_rows.cpu)
            .map(|chunk| padding(chunk.len()))
            .sum::<usize>()
            + if skip.tails {
                skip.cpu * padding(max_rows.cpu)
            } else {
                0
            };

        let streamed_last_ecall = pre.as_ref().and_then(|pre| pre.last_ecall);
        let cpu_decoded = pre.as_ref().map_or(0, |pre| pre.cpu_decoded);
        // IS_WH's rows from the `IS_WH` sends of every `IS_WHH` caller (today only
        // KECCAK's state pointers), deduplicated once and shared by its BITWISE
        // lookups and its table, so the two read the same rows by construction.
        let is_wh_rows = is_wh::dedup_is_wh_rows(keccak_ops.parts().flat_map(keccak::is_wh_keys));
        // With the page layout hoisted (`LAMBDA_VM_HOST_HOIST=pages`), it is
        // computed once, here, from the image's whole pages, and both its
        // readers below take it: the same configs as computing it twice.
        let hoisted_pages: Option<Arc<Vec<PageConfig>>> = match initial_image {
            Some(image) if skip.host_hoist.pages && !l2g_memory_bookend => {
                let layout_t = std::time::Instant::now();
                let configs = super::page_configs_hoisted(image, memory_state, private_input);
                build_stamps::mark(&format!(
                    "p3 pages hoisted took {:.3}s",
                    layout_t.elapsed().as_secs_f64()
                ));
                Some(Arc::new(configs))
            }
            _ => None,
        };
        // PAGE's lookups, from the initial image (a continuation epoch's L2G
        // table owns them).
        // Under the word memory format PAGE_W's: `IS_HALF` on each initial
        // half of a private-input page's words, none on any other page.
        let page = initial_image
            .filter(|_| !l2g_memory_bookend)
            .map(|image| -> PageCount<'a> {
                if let (true, Some(configs)) = (words, &hoisted_pages) {
                    let configs = Arc::clone(configs);
                    return Box::new(move |h: &mut bitwise::BitwiseHistogram| {
                        for config in configs.iter().filter(|config| config.is_private_input) {
                            for op in super::super::page_w::bitwise_ops(config) {
                                h.bump(op);
                            }
                        }
                    });
                }
                if words {
                    // The first page layout, timed on the build marks.
                    let layout_t = std::time::Instant::now();
                    let private: Vec<PageConfig> =
                        page_configs_of(image, memory_state, private_input)
                            .into_iter()
                            .filter(|config| config.is_private_input)
                            .collect();
                    build_stamps::mark(&format!(
                        "p3 pages call 1 took {:.3}s",
                        layout_t.elapsed().as_secs_f64()
                    ));
                    return Box::new(move |h: &mut bitwise::BitwiseHistogram| {
                        for config in &private {
                            for op in super::super::page_w::bitwise_ops(config) {
                                h.bump(op);
                            }
                        }
                    });
                }
                Box::new(move |h: &mut bitwise::BitwiseHistogram| {
                    collect_bitwise_from_page(image, memory_state, l2g_memory_bookend, h)
                })
            });
        let bitwise = if skip.p4_beside {
            // Counted by BITWISE's own table, beside the rest's builds: the
            // in-walk lookups wait for it.
            BitwiseCount::Beside(Box::new(P4Pending {
                bitwise_ops,
                page,
                pre,
            }))
        } else {
            let lists = P4Lists {
                lt: &lt,
                shift_ops: &shift_ops,
                store_ops: &store_ops,
                memw_aligned_ops: &memw_aligned_ops,
                memw_register_rows: &memw_register_rows,
                branch_ops: &branch_ops,
                mul_ops: &mul_ops,
                dvrm_ops: &dvrm_ops,
                eq_ops: &eq_ops,
                bytewise_ops: &bytewise_ops,
                keccak_ops: &keccak_ops,
                ecdas_ops: &ecdas_ops,
                ecdas_planes: ecdas_planes.as_deref().map(Vec::as_slice),
                copy_ops: &copy_ops,
                blake3_ops: &blake3_ops,
                blake3_absorb_ops: &blake3_absorb_ops,
                ecsm_ops: &ecsm_ops,
                hint_ops: &hint_ops,
                ecrec_ops: &ecrec_ops,
                sha256_ops: &word_rows.sha256,
                arithmetic: &word_rows.arithmetic,
                field_calls: word_rows.field_calls.each_ref().map(Vec::as_slice),
                bn254: &word_rows.bn254,
                is_wh_rows: &is_wh_rows,
                max_rows,
                num_padding_rows,
                padding_byte_checks: padding_byte_checks(
                    shift_ops.len(),
                    keccak_ops.len(),
                    max_rows,
                    skip,
                ),
                mode: P4Mode::of(skip),
            };
            let page = page.as_deref().map(|p| p as _);
            let histogram = count_bitwise(lists, &bitwise_ops, page, pre, false);
            // The in-walk lookups have been counted into the histogram; free them now.
            drop(bitwise_ops);
            BitwiseCount::Counted(histogram)
        };
        #[cfg(feature = "instruments")]
        drop(__sp);
        build_stamps::mark("p4 bitwise");

        // A monolithic run or the final continuation epoch terminates on the program's
        // halt ECALL. Intermediate continuation epochs do not halt, so fall back to the
        // last cycle's timestamp and skip HALT-based PC finalization — the PC is carried
        // to the next epoch via the register snapshot, and HALT is excluded from the
        // proof (`include_halt = false`) so `halt_trace` is unused there.
        let (halt_timestamp, halt_next_pc) = if is_final {
            let (halt_timestamp, halt_next_pc) = cpu_ops
                .iter()
                .rev()
                .find(|op| decode_table.entry(op.decode_row).fields.ecall)
                .map(|op| (op.timestamp, op.next_pc))
                .or(streamed_last_ecall)
                .ok_or(Error::MissingHaltEcall)?;
            // Finalize the PC (x255) on the REGISTER table. The CPU padding rows carry
            // pc=1 and chain the inline-PC `memory` tokens with a +4 timestamp cadence
            // starting from the HALT chip's emit_pc at `halt_timestamp + 1`; the last
            // padding write therefore lands at `halt_timestamp + 4*num_padding_rows + 1`
            // (= `halt_timestamp + 1` when there is no padding). The REGISTER final token
            // must match that last write to balance the memory argument.
            let final_pc = super::clock::final_pc_timestamp(halt_timestamp, num_padding_rows);
            super::clock::check_clock(final_pc, "the CPU's last padding row")?;
            register_state.write_pc(1, final_pc);
            (halt_timestamp, halt_next_pc)
        } else {
            (cpu_ops.last().map(|op| op.timestamp).unwrap_or(0), 0)
        };

        let register_final_state = register_state.to_final_state_map();

        // The PAGE layout: none in a continuation epoch (the L2G table owns every
        // touched cell's Memory init/fini there) or without an image.
        // The second page layout, timed on the build marks (the hoisted
        // layout's move or copy when `pages` is on).
        let layout_t = std::time::Instant::now();
        let page_configs = match (hoisted_pages, initial_image) {
            // The hoisted layout: moved out if BITWISE's count no longer
            // holds it, else copied.
            (Some(configs), _) => Arc::try_unwrap(configs).unwrap_or_else(|held| (*held).clone()),
            (None, Some(image)) if !l2g_memory_bookend => {
                page_configs_of(image, memory_state, private_input)
            }
            _ => Vec::new(),
        };
        build_stamps::mark(&format!(
            "p4 pages call 2 took {:.3}s",
            layout_t.elapsed().as_secs_f64()
        ));
        // The page tables the plan builds: refused here if the rule refuses
        // the pages.
        super::super::page_w::page_tables(&page_configs, skip.page_run_log2)
            .map_err(Error::Prover)?;
        let num_blake3_ops = blake3_ops.len() + blake3_absorb_ops.len();

        // Every table the plan builds, counted without building one.
        let tails = skip.tails;
        let keccak_rnd = match (keccak_ops.len(), skip.keccak_rnd_rows) {
            (n, 0) => usize::from(n > 0),
            (0, _) => 0,
            (n, rows) => {
                let total = (n * 24).next_power_of_two().max(4);
                let chunks = skip.cut_padding.tables(n * 24, rows);
                if skip.keccak_rnd > 0 && (total <= rows || skip.keccak_rnd > chunks) {
                    return Err(Error::Prover(format!(
                        "{} KECCAK_RND chunks were streamed but the run has {chunks}",
                        skip.keccak_rnd
                    )));
                }
                chunks
            }
        };
        // [`cut_tables`]' count, or the one whole table.
        let accelerator = |n: usize, rows: usize| {
            if rows > 0 {
                skip.cut_padding.tables(n, rows)
            } else {
                usize::from(n > 0)
            }
        };
        // The CPU tables' heights, as `chunk_and_generate_skipping` cuts them: with
        // only the tails kept, the streamed chunks (full, `max_rows.cpu` rows) and
        // then the list's; else the list's chunks past the streamed ones.
        let cpu_heights: Vec<usize> = {
            let height = |len: usize| len.next_power_of_two().max(4);
            let max = max_rows.cpu.max(1);
            let chunks: Vec<usize> = cpu_ops.chunks(max).map(|c| height(c.len())).collect();
            if skip.cpu == 0 && chunks.is_empty() {
                // An empty list is one empty table (CPU is not optional).
                vec![height(0)]
            } else if skip.cpu > 0 && tails {
                std::iter::repeat_n(height(max), skip.cpu)
                    .chain(chunks)
                    .collect()
            } else {
                chunks
            }
        };
        let table_counts = crate::TableCounts {
            cpu: chunked(cpu_ops.len(), max_rows.cpu, skip.cpu, tails, false)?,
            lt: chunked(lt.segments().len(), max_rows.lt, skip.lt, tails, true)?,
            memw: chunked(memw_ops.len(), max_rows.memw, skip.memw, tails, true)?,
            memw_aligned: chunked(
                memw_aligned_ops.len(),
                max_rows.memw_aligned,
                skip.memw_aligned,
                tails,
                true,
            )?,
            load: chunked(load_ops.len(), max_rows.load, skip.load, tails, true)?,
            mul: chunked(mul_ops.len(), max_rows.mul, 0, false, true)?,
            dvrm: chunked(dvrm_ops.len(), max_rows.dvrm, 0, false, true)?,
            shift: chunked(shift_ops.len(), max_rows.shift, skip.shift, tails, true)?,
            branch: chunked(branch_ops.len(), max_rows.branch, 0, false, true)?,
            memw_register: chunked(
                memw_register_rows.len(),
                max_rows.memw_register,
                skip.memw_register,
                tails,
                false,
            )?,
            eq: chunked(eq_ops.len(), max_rows.eq, 0, false, true)?,
            bytewise: chunked(bytewise_ops.len(), max_rows.bytewise, 0, false, true)?,
            store: chunked(store_ops.len(), max_rows.store, skip.store, tails, true)?,
            cpu32: chunked(cpu32_ops.len(), max_rows.cpu32, 0, false, true)?,
            keccak: accelerator(keccak_ops.len(), skip.keccak_rows),
            keccak_rnd,
            ecsm: accelerator(ecsm_ops.len(), skip.ecsm_rows),
            ecdas: accelerator(ecdas_ops.len(), skip.ecdas_rows),
            hint: usize::from(!hint_ops.is_empty()),
            // Under the word memory format COPY's tables are COPY_W's.
            copy: accelerator(
                if words {
                    word_rows.copy.len()
                } else {
                    copy_ops.len()
                },
                skip.copy_rows,
            ),
            blake3: usize::from(num_blake3_ops > 0),
            is_wh: usize::from(!is_wh_rows.is_empty()),
            ecrec: usize::from(!ecrec_ops.is_empty()),
        };
        let fused_counts = [
            chunked(
                mem_load_rows.len(),
                max_rows.mem_load,
                skip.mem_load,
                tails,
                true,
            )?,
            chunked(
                mem_store_rows.len(),
                max_rows.mem_store,
                skip.mem_store,
                tails,
                true,
            )?,
        ];
        // The word tables, each family cut at the fused tables' rows, those the
        // walk streamed ([`super::StreamSkip::words`]) first.
        let word_counts = super::word_walk::word_table_counts(
            &word_rows,
            super::word_walk::word_max_rows(max_rows),
            skip.words,
            tails,
        )?;
        // The call tables: the SHA-256 calls' four kinds, then the
        // arithmetic calls' three, each cut at its rows.
        let rows = &word_rows.arithmetic;
        let mut tables = crate::call_tables::sha256_tables(word_rows.sha256.len());
        tables.extend([
            (
                CallTable::Arith256,
                rows.modular.len().div_ceil(ARITHMETIC_ROWS_PER_TABLE),
            ),
            (
                CallTable::Arith256Wide,
                rows.wide.len().div_ceil(ARITHMETIC_ROWS_PER_TABLE),
            ),
            (
                CallTable::Arith256Div,
                rows.divide.len().div_ceil(ARITHMETIC_ROWS_PER_TABLE),
            ),
        ]);
        // Then the field calls', each kind cut at its rows.
        tables.extend(Field::ALL.map(|field| {
            (
                CallTable::of_field(field),
                word_rows.field_calls[field.index()]
                    .len()
                    .div_ceil(FIELD_CALL_MAX_ROWS),
            )
        }));
        // And the bn254 multiplications': their steps (counted from each
        // call's scalar) cut at the build's step cut, their calls at theirs.
        let bn254_steps = bn254_steps::step_starts(&word_rows.bn254)
            .last()
            .copied()
            .unwrap_or(0);
        tables.extend([
            (
                CallTable::Bn254Steps,
                bn254_steps.div_ceil(skip.bn254_steps_cut()),
            ),
            (
                CallTable::Bn254,
                word_rows.bn254.len().div_ceil(BN254_CALL_ROWS),
            ),
        ]);
        tables.sort_by_key(|&(kind, _)| kind);
        let call_counts = crate::call_tables::stated_pairs(&tables);
        crate::call_tables::call_tables_under(skip.memory_format, &call_counts)?;
        if cpu_heights.len() != table_counts.cpu {
            return Err(Error::InvalidTableCounts(format!(
                "{} CPU heights for {} CPU tables",
                cpu_heights.len(),
                table_counts.cpu
            )));
        }
        // The families cut at a fixed number of rows: the tables counted, and
        // how many of them hold a real row.
        let cut: Vec<String> = [
            (
                "KECCAK",
                skip.keccak_rows,
                keccak_ops.len(),
                table_counts.keccak,
            ),
            (
                "KECCAK_RND",
                skip.keccak_rnd_rows,
                keccak_ops.len() * 24,
                table_counts.keccak_rnd,
            ),
            ("ECSM", skip.ecsm_rows, ecsm_ops.len(), table_counts.ecsm),
            (
                "ECDAS",
                skip.ecdas_rows,
                ecdas_ops.len(),
                table_counts.ecdas,
            ),
            (
                "COPY",
                skip.copy_rows,
                if words {
                    word_rows.copy.len()
                } else {
                    copy_ops.len()
                },
                table_counts.copy,
            ),
        ]
        .into_iter()
        .filter(|&(_, rows, _, _)| rows > 0)
        .map(|(name, rows, n, tables)| {
            format!(
                "{name} {tables} ({})",
                CutPadding::LastTable.tables(n, rows)
            )
        })
        .collect();
        let cut_line = (!cut.is_empty()).then(|| {
            format!(
                "BLOCK CUT PADDING: {} · tables (of them with a real row): {}",
                match skip.cut_padding {
                    CutPadding::WholeRun => "the whole run padded, then cut",
                    CutPadding::LastTable => "cut, the last table padded (the default)",
                },
                cut.join(" · "),
            )
        });

        Ok(Self {
            memory_state,
            register_init,
            decode_trace,
            decode_table,
            max_rows,
            l2g_memory_bookend,
            skip: *skip,
            cpu_ops,
            cpu_side,
            memw_ops,
            memw_aligned_ops,
            memw_register_rows,
            load_ops,
            lt,
            shift_ops,
            branch_ops,
            mul_ops,
            dvrm_ops,
            copy_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            eq_ops,
            bytewise_ops,
            store_ops,
            cpu32_ops,
            ecsm_ops,
            ecdas_ops,
            ecdas_planes,
            hint_ops,
            ecrec_ops,
            mem_load_rows,
            mem_store_rows,
            word_rows,
            is_wh_rows,
            bitwise,
            num_padding_rows,
            halt_timestamp,
            halt_next_pc,
            register_final_state,
            header: RestHeader {
                table_counts,
                page_configs,
                public_output_bytes,
                num_blake3_ops,
                cpu_heights,
                bitwise_last: false,
                bitwise_from_tables: false,
                keccak_rnd_first: false,
                pages_first: false,
                fused_counts,
                word_counts,
                call_counts,
                page_run_log2: skip.page_run_log2,
            },
            cut_line,
            cpu_decoded,
        })
    }

    /// What a statement reads off the build, before any table is built.
    pub(crate) fn header(&self) -> &RestHeader {
        &self.header
    }

    /// The rest handed on with BITWISE after every other table
    /// ([`RestHeader::bitwise_last`]): for a finish that counts BITWISE's
    /// multiplicities beside the rest's builds and slides.
    pub(crate) fn hand_bitwise_last(&mut self) {
        self.header.bitwise_last = true;
    }

    /// The rest handed on with KECCAK_RND's tables before every other
    /// ([`RestHeader::keccak_rnd_first`]): for a sliding finish.
    pub(crate) fn hand_keccak_rnd_first(&mut self) {
        self.header.keccak_rnd_first = true;
    }

    /// The rest handed on with the page tables right after KECCAK_RND's
    /// ([`RestHeader::pages_first`]): for a sliding finish.
    pub(crate) fn hand_pages_first(&mut self) {
        self.header.pages_first = true;
    }

    /// BITWISE's lookups from LT's, BRANCH's and BYTEWISE's tables as each is
    /// built ([`RestHeader::bitwise_from_tables`]): for a finish that hands
    /// BITWISE on last and keeps only the streamed chunks' tails.
    pub(crate) fn count_bitwise_from_tables(&mut self) {
        self.header.bitwise_from_tables = true;
    }

    /// A `BLOCK CUT PADDING` line for the readout, when the build cuts a
    /// family at a fixed number of rows: the rule ([`StreamSkip::cut_padding`])
    /// and, per cut family, the tables it makes and how many hold a real row.
    pub(crate) fn cut_line(&self) -> Option<&str> {
        self.cut_line.as_deref()
    }

    /// The header's counts replaced (a test's wrong plan, which
    /// [`Self::emit_all`] must refuse).
    #[cfg(test)]
    pub(super) fn with_counts(mut self, table_counts: crate::TableCounts) -> Self {
        self.header.table_counts = table_counts;
        self
    }

    /// The header's call-table counts replaced (a test's plan counting call
    /// tables the finish does not build, which both finishes must refuse).
    #[cfg(test)]
    pub(super) fn with_call_counts(mut self, call_counts: Vec<[u64; 2]>) -> Self {
        self.header.call_counts = call_counts;
        self
    }

    /// Phase 5: every table, as [`super::build_traces`] always built them, in
    /// one parallel scope; refused unless they are the ones the header counted.
    pub(super) fn emit_all(self) -> Result<Traces, Error> {
        self.emit_all_with_bitwise(None)
    }

    pub(super) fn emit_all_with_bitwise(
        self,
        bitwise_slot: Option<&BitwiseSlot>,
    ) -> Result<Traces, Error> {
        let Self {
            memory_state,
            register_init,
            decode_trace,
            decode_table,
            max_rows,
            l2g_memory_bookend,
            skip,
            cpu_ops,
            cpu_side,
            memw_ops,
            memw_aligned_ops,
            memw_register_rows,
            load_ops,
            lt,
            shift_ops,
            branch_ops,
            mul_ops,
            dvrm_ops,
            copy_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            eq_ops,
            bytewise_ops,
            store_ops,
            cpu32_ops,
            ecsm_ops,
            ecdas_ops,
            ecdas_planes,
            hint_ops,
            ecrec_ops,
            mem_load_rows,
            mem_store_rows,
            mut word_rows,
            is_wh_rows,
            bitwise,
            num_padding_rows,
            halt_timestamp,
            halt_next_pc,
            register_final_state,
            header,
            cut_line: _,
            cpu_decoded,
        } = self;
        let bitwise_histogram = match bitwise {
            BitwiseCount::Counted(histogram) => histogram,
            BitwiseCount::Beside(pending) => pending.count(
                P4Lists {
                    lt: &lt,
                    shift_ops: &shift_ops,
                    store_ops: &store_ops,
                    memw_aligned_ops: &memw_aligned_ops,
                    memw_register_rows: &memw_register_rows,
                    branch_ops: &branch_ops,
                    mul_ops: &mul_ops,
                    dvrm_ops: &dvrm_ops,
                    eq_ops: &eq_ops,
                    bytewise_ops: &bytewise_ops,
                    keccak_ops: &keccak_ops,
                    ecdas_ops: &ecdas_ops,
                    ecdas_planes: ecdas_planes.as_deref().map(Vec::as_slice),
                    copy_ops: &copy_ops,
                    blake3_ops: &blake3_ops,
                    blake3_absorb_ops: &blake3_absorb_ops,
                    ecsm_ops: &ecsm_ops,
                    hint_ops: &hint_ops,
                    ecrec_ops: &ecrec_ops,
                    sha256_ops: &word_rows.sha256,
                    arithmetic: &word_rows.arithmetic,
                    field_calls: word_rows.field_calls.each_ref().map(Vec::as_slice),
                    bn254: &word_rows.bn254,
                    is_wh_rows: &is_wh_rows,
                    max_rows,
                    num_padding_rows,
                    padding_byte_checks: padding_byte_checks(
                        shift_ops.len(),
                        keccak_ops.len(),
                        max_rows,
                        &skip,
                    ),
                    mode: P4Mode::of(&skip),
                },
                false,
            ),
        };
        let lt_ops = lt.segments();

        // =====================================================================
        // PHASE 5: Generate final traces (parallelized)
        // =====================================================================
        #[cfg(feature = "instruments")]
        let __sp = stark::instruments::span("p5_generate_tables");

        // Each build below reads disjoint op lists and writes its own table, so
        // they all run in one rayon scope. Disk-spill stays sequential: its
        // generate→spill order keeps trace memory bounded.
        let cpu_ops_ref = &cpu_ops;
        let seed = skip.trace_seed;
        let pack = skip.pack;
        // A packing build writes each table packed as it generates it where the
        // generator can (G-pack, `StreamSkip::gpack`); `packed_by` then finds it
        // packed.
        let gpack = pack && skip.gpack;
        let form = if gpack {
            TraceForm::Narrow
        } else {
            TraceForm::Wide
        };
        let gen_cpus = || {
            chunk_and_generate_skipping(
                cpu_ops_ref,
                max_rows.cpu,
                skip.cpu,
                skip.tails,
                false,
                packed_by(pack, |ops: &[CpuOperation]| {
                    if skip.register_format == register::RegisterFormat::Tokens32 {
                        return cpu::generate_cpu_trace_as(ops, decode_table, form);
                    }
                    // A chunk of `cpu_ops`: its side records at the same place.
                    let start = if ops.is_empty() {
                        0
                    } else {
                        (ops.as_ptr() as usize - cpu_ops_ref.as_ptr() as usize)
                            / std::mem::size_of::<CpuOperation>()
                    };
                    cpu::generate_cpu_trace_inrow_segments_as(
                        &[ops],
                        &[&cpu_side[start..start + ops.len()]],
                        decode_table,
                        form,
                    )
                }),
            )
        };
        let gen_memws = || {
            chunk_and_generate_skipping(
                &memw_ops,
                max_rows.memw,
                skip.memw,
                skip.tails,
                true,
                packed_by(pack, |ops| memw::generate_memw_trace_as(ops, form)),
            )
        };
        let gen_memw_aligneds = || {
            chunk_and_generate_skipping(
                &memw_aligned_ops,
                max_rows.memw_aligned,
                skip.memw_aligned,
                skip.tails,
                true,
                packed_by(pack, |ops| {
                    memw_aligned::generate_memw_aligned_trace_as(ops, form)
                }),
            )
        };
        let gen_memw_registers = || {
            // Direct-to-column fill from compact RegRows — the register fast path never
            // materializes a `Vec<MemwOperation>`.
            chunk_and_generate_skipping(
                &memw_register_rows,
                max_rows.memw_register,
                skip.memw_register,
                skip.tails,
                false,
                packed_by(pack, |ops| {
                    finished_register_rows(ops, skip.register_format, form)
                }),
            )
        };
        let gen_loads = || {
            chunk_and_generate_skipping(
                &load_ops,
                max_rows.load,
                skip.load,
                skip.tails,
                true,
                packed_by(pack, |ops| load::generate_load_trace_as(ops, form)),
            )
        };
        // Each table from its rows ([`lt_chunk_rows`]), the rows its per-row
        // lookups were counted from.
        let lt_merged = lt.merged_parts(skip.lt_merge);
        let gen_lts = || {
            chunk_and_generate_ranges(
                lt_ops.len(),
                max_rows.lt,
                skip.lt,
                skip.tails,
                true,
                |start, end| {
                    let rows = with_seed(seed, || lt_chunk_rows(&lt_ops, &lt_merged, start, end));
                    packed_if(pack, lt::lt_trace_of_rows(&rows, form))
                },
            )
        };
        let gen_shifts = || {
            chunk_and_generate_segmented(
                &shift_ops.segments(),
                max_rows.shift,
                skip.shift,
                skip.tails,
                true,
                packed_by(pack, |ops| shift::generate_shift_trace_as(ops, form)),
            )
        };
        let gen_muls = || {
            chunk_and_generate_segmented(
                &mul_ops.segments(),
                max_rows.mul,
                0,
                false,
                true,
                packed_by(pack, |ops| {
                    with_seed(seed, || mul::generate_mul_trace_as(ops, form))
                }),
            )
        };
        let gen_dvrms = || {
            chunk_and_generate_segmented(
                &dvrm_ops.segments(),
                max_rows.dvrm,
                0,
                false,
                true,
                packed_by(pack, |ops| {
                    with_seed(seed, || dvrm::generate_dvrm_trace_as(ops, form))
                }),
            )
        };
        let gen_branches = || {
            chunk_and_generate_segmented(
                &branch_ops.segments(),
                max_rows.branch,
                0,
                false,
                true,
                packed_by(pack, |ops| {
                    with_seed(seed, || branch::generate_branch_trace_as(ops, form))
                }),
            )
        };
        // Auxiliary ALU / memory / CPU32 dispatch chips, each filtered out of the CPU
        // ops above.
        let gen_eqs = || {
            chunk_and_generate_segmented::<eq::EqOperation>(
                &eq_ops.segments(),
                max_rows.eq,
                0,
                false,
                true,
                packed_by(pack, |ops| eq::generate_eq_trace_as(ops, form)),
            )
        };
        let gen_bytewises = || {
            chunk_and_generate_segmented::<bytewise::BytewiseOperation>(
                &bytewise_ops.segments(),
                max_rows.bytewise,
                0,
                false,
                true,
                packed_by(pack, |ops| {
                    with_seed(seed, || bytewise::generate_bytewise_trace_as(ops, form))
                }),
            )
        };
        let gen_stores = || {
            chunk_and_generate_segmented(
                &store_ops.segments(),
                max_rows.store,
                skip.store,
                skip.tails,
                true,
                packed_by(pack, |ops| store::generate_store_trace_as(ops, form)),
            )
        };
        let gen_mem_loads = || {
            chunk_and_generate_skipping(
                &mem_load_rows,
                max_rows.mem_load,
                skip.mem_load,
                skip.tails,
                true,
                packed_by(pack, |rows| {
                    super::super::mem_load::generate_mem_load_trace_segments_as(&[rows], form)
                }),
            )
        };
        let gen_mem_stores = || {
            chunk_and_generate_skipping(
                &mem_store_rows,
                max_rows.mem_store,
                skip.mem_store,
                skip.tails,
                true,
                packed_by(pack, |rows| {
                    super::super::mem_store::generate_mem_store_trace_segments_as(&[rows], form)
                }),
            )
        };
        let gen_cpu32s = || {
            chunk_and_generate_segmented::<cpu32::Cpu32Operation>(
                &cpu32_ops.segments(),
                max_rows.cpu32,
                0,
                false,
                true,
                packed_by(pack, |ops| cpu32::generate_cpu32_trace_as(ops, form)),
            )
        };
        let gen_bitwise = || {
            let witness = BitwiseWitness::new(bitwise_histogram, pack, form);
            witness.hand_out(bitwise_slot)
        };
        // Each CPU operation looks up the DECODE table once; padding rows look up
        // pc=1 (the CPU padding entry). When CPU is split, each chunk pads
        // independently.
        let gen_decode = move || {
            let mut decode = decode_trace;
            let rows = cpu_ops_ref[cpu_decoded.min(cpu_ops_ref.len())..]
                .iter()
                .map(|op| op.decode_row as usize);
            let padding = std::iter::repeat_n(decode_table.padding_row(), num_padding_rows);
            decode::count_rows(&mut decode, rows.chain(padding));
            packed_if(pack && !skip.range_prefix, decode)
        };
        // Under the word memory format COPY's tables are COPY_W's, from the
        // word rows.
        let copy_w_rows = super::blocks::BlockVec::from_vec(std::mem::take(&mut word_rows.copy));
        let words = skip.memory_format == super::super::fused_memory::MemoryFormat::Words;
        let gen_copies = || {
            if words {
                if skip.copy_rows > 0 {
                    return cut_tables(
                        &copy_w_rows,
                        skip.copy_rows,
                        skip.cut_padding,
                        pack,
                        form,
                        super::super::copy_w::rows_written_packed,
                        super::super::copy_w::generate_copy_w_rows_as,
                    );
                }
                return generate_optional(&copy_w_rows.whole(), |rows| {
                    super::super::copy_w::generate_copy_w_trace_as(rows, TraceForm::Wide)
                });
            }
            if skip.copy_rows > 0 {
                return cut_tables(
                    &copy_ops,
                    skip.copy_rows,
                    skip.cut_padding,
                    pack,
                    form,
                    copy::rows_written_packed,
                    copy::generate_copy_rows_as,
                );
            }
            generate_optional(&copy_ops.whole(), copy::generate_copy_trace)
        };
        // Under the word memory format KECCAK's tables are KECCAK_W's (the
        // sponge rows hold their words).
        let gen_keccaks = || {
            if words {
                use super::super::keccak_w;
                if skip.keccak_rows > 0 {
                    return cut_tables(
                        &keccak_ops,
                        skip.keccak_rows,
                        skip.cut_padding,
                        pack,
                        form,
                        keccak_w::rows_written_packed,
                        keccak_w::generate_keccak_w_rows_as,
                    );
                }
                return generate_optional(&keccak_ops.whole(), |ops| {
                    keccak_w::generate_keccak_w_trace_as(ops, TraceForm::Wide)
                });
            }
            if skip.keccak_rows > 0 {
                return cut_tables(
                    &keccak_ops,
                    skip.keccak_rows,
                    skip.cut_padding,
                    pack,
                    form,
                    keccak::rows_written_packed,
                    keccak::generate_keccak_rows_as,
                );
            }
            generate_optional(&keccak_ops.whole(), keccak::generate_keccak_trace)
        };
        let gen_keccak_rnds = || {
            let keccak_rnd_ops: Vec<KeccakRoundOperation> = keccak_ops
                .iter()
                .map(|op| KeccakRoundOperation {
                    timestamp: op.timestamp,
                    input: op.input,
                    output: op.output,
                })
                .collect();
            if skip.keccak_rnd_rows == 0 {
                // Whole, it may be cut after the build: it stays wide.
                return generate_optional(&keccak_rnd_ops, keccak_rnd::generate_keccak_rnd_trace);
            }
            keccak_rnd_chunks(
                &keccak_rnd_ops,
                skip.keccak_rnd_rows,
                skip.keccak_rnd,
                skip.cut_padding,
                pack,
                form,
            )
        };
        let gen_blake3 = || {
            packed_if(
                pack,
                blake3::generate_blake3_trace(&blake3_ops.whole(), &blake3_absorb_ops.whole()),
            )
        };
        let gen_keccak_rc = || {
            let mut keccak_rc_trace = keccak_rc::generate_keccak_rc_trace();
            keccak_rc::update_multiplicities(&mut keccak_rc_trace, keccak_ops.len());
            packed_if(pack, keccak_rc_trace)
        };
        // The plan's page configs: none in a continuation epoch
        // (l2g_memory_bookend) or without an image ([`FinishPlan::new`]).
        // Under the word memory format a PAGE_W table a page table, the pages
        // cut at the plan's page runs.
        let gen_pages = || -> Result<Vec<_>, Error> {
            if words {
                let configs = &header.page_configs;
                return super::super::page_w::page_tables(configs, header.page_run_log2)
                    .map_err(Error::Prover)?
                    .iter()
                    .map(|table| {
                        Ok(packed_if(
                            pack,
                            super::word_walk::page_table_trace_from_state(
                                table,
                                configs,
                                memory_state,
                            )?,
                        ))
                    })
                    .collect();
            }
            header
                .page_configs
                .iter()
                .map(|config| {
                    Ok(packed_if(
                        pack,
                        page_trace(config, memory_state, l2g_memory_bookend),
                    ))
                })
                .collect()
        };
        // The word memory format's CPU word tables (none under any other).
        let gen_word_tables = || {
            super::word_walk::word_tables(
                &word_rows,
                super::word_walk::word_max_rows(max_rows),
                skip.words,
                skip.tails,
                |t| packed_if(pack, t),
                form,
            )
        };
        let gen_register = || register_for_finish(skip, pack, &register_final_state, register_init);
        let gen_halt = || halt_for_finish(skip, pack, halt_timestamp, halt_next_pc);
        // ECSM accelerator traces. A program that does not use ECSM carries no ECSM
        // and no ECDAS table at all — not a padded one.
        let gen_ecsms = || {
            if skip.ecsm_rows > 0 {
                return cut_tables(
                    &ecsm_ops,
                    skip.ecsm_rows,
                    skip.cut_padding,
                    pack,
                    form,
                    ecsm::rows_written_packed,
                    ecsm::generate_ecsm_rows_as,
                );
            }
            generate_optional(&ecsm_ops.whole(), ecsm::generate_ecsm_trace)
        };
        let ecdas_form = skip.ecdas_form;
        let gen_ecdases = || {
            // Under the limb form each table's fill refuses a step it cannot
            // lay out (`ecdas::try_generate_ecdas_rows_in`); the generators
            // here return tables, so the first refusal is kept and returned.
            let refused = std::sync::Mutex::new(None::<String>);
            let generate = |rows: &[_], num_rows, form| {
                ecdas::try_generate_ecdas_rows_in(rows, num_rows, form, ecdas_form).unwrap_or_else(
                    |problem| {
                        let mut first = refused.lock().unwrap_or_else(|e| e.into_inner());
                        first.get_or_insert(problem);
                        streamed_placeholder()
                    },
                )
            };
            let tables = if skip.ecdas_rows > 0 {
                cut_tables(
                    &ecdas_ops,
                    skip.ecdas_rows,
                    skip.cut_padding,
                    pack,
                    form,
                    match ecdas_form {
                        ecdas::EcdasForm::Bytes => ecdas::rows_written_packed,
                        ecdas::EcdasForm::Halves => ecdas::halves_rows_written_packed,
                    },
                    generate,
                )
            } else {
                generate_optional(&ecdas_ops.whole(), |rows| {
                    let num_rows = rows.len().next_power_of_two().max(4);
                    generate(rows, num_rows, TraceForm::Wide)
                })
            }?;
            match refused.into_inner().unwrap_or_else(|e| e.into_inner()) {
                Some(problem) => Err(Error::Prover(problem)),
                None => Ok(tables),
            }
        };
        // HINT table. Absent entirely for programs that make no hint ecalls.
        let gen_hints = || {
            generate_optional(
                &hint_ops.whole(),
                packed_by(pack, |ops| hint::generate_hint_trace_as(ops, form)),
            )
        };
        // ECREC table. Absent entirely for programs that make no ECREC call.
        // Under the word memory format it is ECREC_W's.
        let gen_ecrecs = || {
            if words {
                return generate_optional(&ecrec_ops.whole(), |ops| {
                    packed_if(pack, super::super::ecrec_w::generate_ecrec_w_trace(ops))
                });
            }
            generate_optional(
                &ecrec_ops.whole(),
                packed_by(pack, |ops| ecrec::generate_ecrec_trace_as(ops, form)),
            )
        };

        let (mut cpus_slot, mut memws_slot, mut memw_aligneds_slot, mut memw_registers_slot) =
            (None, None, None, None);
        let (mut loads_slot, mut lts_slot, mut shifts_slot, mut muls_slot) =
            (None, None, None, None);
        let (mut dvrms_slot, mut branches_slot, mut bitwise_slot, mut decode_slot) =
            (None, None, None, None);
        let (mut copies_slot, mut keccaks_slot, mut keccak_rnds_slot, mut keccak_rc_slot) =
            (None, None, None, None);
        let mut blake3_slot = None;
        let (mut pages_slot, mut register_slot, mut halt_slot) = (None, None, None);
        let (mut eqs_slot, mut bytewises_slot, mut stores_slot, mut cpu32s_slot) =
            (None, None, None, None);
        let (mut mem_loads_slot, mut mem_stores_slot) = (None, None);
        let mut word_tables_slot = None;
        let (mut ecsms_slot, mut ecdases_slot) = (None, None);
        let mut hints_slot = None;
        let mut ecrecs_slot = None;

        let sequential = cfg!(not(feature = "parallel"));

        if !sequential {
            #[cfg(feature = "parallel")]
            rayon::scope(|s| {
                macro_rules! spawn_into {
                    ($slot:ident, $gen:ident) => {{
                        let slot = &mut $slot;
                        s.spawn(move |_| {
                            *slot = Some($gen());
                            build_stamps::mark(concat!("p5 ", stringify!($gen)));
                        });
                    }};
                }
                // Heaviest builds first so the scheduler overlaps them with the rest.
                spawn_into!(memw_registers_slot, gen_memw_registers);
                spawn_into!(cpus_slot, gen_cpus);
                spawn_into!(memws_slot, gen_memws);
                spawn_into!(lts_slot, gen_lts);
                spawn_into!(decode_slot, gen_decode);
                spawn_into!(branches_slot, gen_branches);
                spawn_into!(bitwise_slot, gen_bitwise);
                spawn_into!(muls_slot, gen_muls);
                spawn_into!(memw_aligneds_slot, gen_memw_aligneds);
                spawn_into!(loads_slot, gen_loads);
                spawn_into!(shifts_slot, gen_shifts);
                spawn_into!(dvrms_slot, gen_dvrms);
                spawn_into!(pages_slot, gen_pages);
                spawn_into!(keccaks_slot, gen_keccaks);
                spawn_into!(keccak_rnds_slot, gen_keccak_rnds);
                spawn_into!(keccak_rc_slot, gen_keccak_rc);
                spawn_into!(blake3_slot, gen_blake3);
                spawn_into!(copies_slot, gen_copies);
                spawn_into!(register_slot, gen_register);
                spawn_into!(halt_slot, gen_halt);
                spawn_into!(eqs_slot, gen_eqs);
                spawn_into!(bytewises_slot, gen_bytewises);
                spawn_into!(stores_slot, gen_stores);
                spawn_into!(cpu32s_slot, gen_cpu32s);
                spawn_into!(ecsms_slot, gen_ecsms);
                spawn_into!(ecdases_slot, gen_ecdases);
                spawn_into!(hints_slot, gen_hints);
                spawn_into!(ecrecs_slot, gen_ecrecs);
                spawn_into!(mem_loads_slot, gen_mem_loads);
                spawn_into!(mem_stores_slot, gen_mem_stores);
                spawn_into!(word_tables_slot, gen_word_tables);
            });
        } else {
            cpus_slot = Some(gen_cpus());
            memws_slot = Some(gen_memws());
            memw_aligneds_slot = Some(gen_memw_aligneds());
            memw_registers_slot = Some(gen_memw_registers());
            loads_slot = Some(gen_loads());
            lts_slot = Some(gen_lts());
            shifts_slot = Some(gen_shifts());
            muls_slot = Some(gen_muls());
            dvrms_slot = Some(gen_dvrms());
            branches_slot = Some(gen_branches());
            bitwise_slot = Some(gen_bitwise());
            decode_slot = Some(gen_decode());
            copies_slot = Some(gen_copies());
            keccaks_slot = Some(gen_keccaks());
            keccak_rnds_slot = Some(gen_keccak_rnds());
            keccak_rc_slot = Some(gen_keccak_rc());
            blake3_slot = Some(gen_blake3());
            pages_slot = Some(gen_pages());
            register_slot = Some(gen_register());
            halt_slot = Some(gen_halt());
            eqs_slot = Some(gen_eqs());
            bytewises_slot = Some(gen_bytewises());
            stores_slot = Some(gen_stores());
            cpu32s_slot = Some(gen_cpu32s());
            ecsms_slot = Some(gen_ecsms());
            ecdases_slot = Some(gen_ecdases());
            hints_slot = Some(gen_hints());
            ecrecs_slot = Some(gen_ecrecs());
            mem_loads_slot = Some(gen_mem_loads());
            mem_stores_slot = Some(gen_mem_stores());
            word_tables_slot = Some(gen_word_tables());
        }

        build_stamps::mark("p5 end");
        const PHASE5_RAN: &str = "phase 5 generation ran in one of the branches above";
        let cpus = cpus_slot.expect(PHASE5_RAN)?;
        let memws = memws_slot.expect(PHASE5_RAN)?;
        let memw_aligneds = memw_aligneds_slot.expect(PHASE5_RAN)?;
        let memw_registers = memw_registers_slot.expect(PHASE5_RAN)?;
        let loads = loads_slot.expect(PHASE5_RAN)?;
        let lts = lts_slot.expect(PHASE5_RAN)?;
        let shifts = shifts_slot.expect(PHASE5_RAN)?;
        let muls = muls_slot.expect(PHASE5_RAN)?;
        let dvrms = dvrms_slot.expect(PHASE5_RAN)?;
        let branches = branches_slot.expect(PHASE5_RAN)?;
        let eqs = eqs_slot.expect(PHASE5_RAN)?;
        let bytewises = bytewises_slot.expect(PHASE5_RAN)?;
        let stores = stores_slot.expect(PHASE5_RAN)?;
        let cpu32s = cpu32s_slot.expect(PHASE5_RAN)?;
        #[allow(unused_mut)]
        let mut bitwise = bitwise_slot.expect(PHASE5_RAN)?;
        #[allow(unused_mut)]
        let mut decode = decode_slot.expect(PHASE5_RAN);
        let copies = copies_slot.expect(PHASE5_RAN)?;
        let keccaks = keccaks_slot.expect(PHASE5_RAN)?;
        let keccak_rnds = keccak_rnds_slot.expect(PHASE5_RAN)?;
        let keccak_rc_trace = keccak_rc_slot.expect(PHASE5_RAN);
        let blake3_trace = blake3_slot.expect(PHASE5_RAN);
        #[allow(unused_mut)]
        let mut pages = pages_slot.expect(PHASE5_RAN)?;
        #[allow(unused_mut)]
        let mut register_trace = register_slot.expect(PHASE5_RAN);
        #[allow(unused_mut)]
        let mut halt_trace = halt_slot.expect(PHASE5_RAN);
        let ecsms = ecsms_slot.expect(PHASE5_RAN)?;
        let ecdases = ecdases_slot.expect(PHASE5_RAN)?;
        let hints = hints_slot.expect(PHASE5_RAN)?;
        let ecrecs = ecrecs_slot.expect(PHASE5_RAN)?;
        let mem_loads = mem_loads_slot.expect(PHASE5_RAN)?;
        let mem_stores = mem_stores_slot.expect(PHASE5_RAN)?;
        let [load8s, store8s, loadws, storews, load2ws, store2ws, memw_ws] =
            word_tables_slot.expect(PHASE5_RAN)?;
        // IS_WH: one table of its rows, none when nothing sent `IS_WH`.
        let is_whs = generate_optional(&is_wh_rows, packed_by(pack, is_wh::generate_is_wh_trace))?;

        // Continuation callers derive the real cross-epoch boundary from this set and
        // install its L2G trace after provenance is applied. Avoid building a
        // throwaway genesis-only L2G trace here.
        let touched_memory_cells = if l2g_memory_bookend {
            touched_cells_from_memory_state(memory_state)
        } else {
            Vec::new()
        };
        let local_to_global = local_to_global::generate_local_to_global_trace(&[]);
        #[cfg(feature = "instruments")]
        drop(__sp);
        let RestHeader {
            table_counts,
            page_configs,
            public_output_bytes,
            num_blake3_ops,
            cpu_heights: _,
            bitwise_last: _,
            bitwise_from_tables: _,
            keccak_rnd_first: _,
            pages_first: _,
            fused_counts,
            word_counts,
            call_counts,
            page_run_log2: _,
        } = header;
        // The call tables: the SHA-256 calls' four kinds, each cut at its
        // rows, then the arithmetic calls' three, then the field calls' two.
        let mut call_tables = sha256_call_tables(&word_rows.sha256, pack);
        let rows = word_rows.arithmetic;
        for (kind, traces) in [
            (
                CallTable::Arith256,
                arithmetic_tables(
                    &rows.modular,
                    pack,
                    form,
                    arith256::try_generate_arith256_trace_as,
                )?,
            ),
            (
                CallTable::Arith256Wide,
                arithmetic_tables(
                    &rows.wide,
                    pack,
                    form,
                    arith256_wide::try_generate_arith256_wide_trace_as,
                )?,
            ),
            (
                CallTable::Arith256Div,
                arithmetic_tables(
                    &rows.divide,
                    pack,
                    form,
                    arith256_div::try_generate_arith256_div_trace_as,
                )?,
            ),
        ] {
            if !traces.is_empty() {
                call_tables.push((kind, traces));
            }
        }
        // Then the field calls', from the walk's rows.
        call_tables.extend(super::field_call_tables(
            &word_rows.field_calls,
            pack,
            form,
        )?);
        // The bn254 multiplications', their steps made from each call.
        call_tables.extend(super::bn254_call_tables(
            &word_rows.bn254,
            skip.bn254_steps_cut(),
            pack,
            form,
        )?);
        call_tables.sort_by_key(|(kind, _)| *kind);
        let traces = Traces {
            cpus,
            bitwise,
            lts,
            shifts,
            memws,
            memw_aligneds,
            loads,
            decode,
            muls,
            dvrms,
            pages,
            page_configs,
            register: register_trace,
            public_output_bytes,
            branches,
            halt: halt_trace,
            copies,
            keccaks,
            keccak_rnds,
            blake3: blake3_trace,
            num_blake3_ops,
            keccak_rc: keccak_rc_trace,
            ecsms,
            ecdases,
            hints,
            ecrecs,
            is_whs,
            memw_registers,
            local_to_global,
            touched_memory_cells,
            eqs,
            bytewises,
            stores,
            cpu32s,
            mem_loads,
            mem_stores,
            word_tables: [load8s, store8s, loadws, storews, load2ws, store2ws, memw_ws],
            call_tables,
        };
        // The tables are the ones the header counted, or the build is refused: the
        // header is what a statement can be read from before the tables exist.
        let built = traces.table_counts();
        if counts_of(&built) != counts_of(&table_counts) {
            return Err(Error::Prover(format!(
                "the finish built {built:?}, its plan counted {table_counts:?}"
            )));
        }
        if traces.fused_counts() != fused_counts {
            return Err(Error::Prover(format!(
                "the finish built {:?} fused tables, its plan counted {fused_counts:?}",
                traces.fused_counts()
            )));
        }
        if traces.word_counts() != word_counts {
            return Err(Error::Prover(format!(
                "the finish built {:?} word tables, its plan counted {word_counts:?}",
                traces.word_counts()
            )));
        }
        if traces.call_counts() != call_counts {
            return Err(Error::Prover(format!(
                "the finish built the call tables {:?}, its plan counted {call_counts:?}",
                traces.call_counts()
            )));
        }
        Ok(traces)
    }
}

/// The call tables of the SHA-256 calls `ops`: each kind with tables
/// ([`crate::tables::sha256::tables`]), in increasing order of id, packed
/// when `pack`.
fn sha256_call_tables(
    ops: &[super::super::sha256::Operation],
    pack: bool,
) -> Vec<(crate::call_tables::CallTable, Vec<Table>)> {
    use crate::call_tables::CallTable;
    let [core, round, schedule, k] = super::super::sha256::tables(ops);
    [
        (CallTable::Sha256, core),
        (CallTable::Sha256Round, round),
        (CallTable::Sha256Schedule, schedule),
        (CallTable::Sha256K, k),
    ]
    .into_iter()
    .filter(|(_, tables)| !tables.is_empty())
    .map(|(kind, tables)| {
        (
            kind,
            tables.into_iter().map(|t| packed_if(pack, t)).collect(),
        )
    })
    .collect()
}

type Table = TraceTable<GoldilocksField, GoldilocksExtension>;

type ArithmeticGenerator<T> = fn(&[T], usize, TraceForm) -> Result<Table, String>;

fn arithmetic_table<T>(
    ops: &[T],
    pack: bool,
    form: TraceForm,
    generate: ArithmeticGenerator<T>,
) -> Result<Table, Error> {
    generate(ops, rows_of(ops.len()), form)
        .map(|table| packed_if(pack, table))
        .map_err(Error::Prover)
}

fn arithmetic_tables<T>(
    ops: &[T],
    pack: bool,
    form: TraceForm,
    generate: ArithmeticGenerator<T>,
) -> Result<Vec<Table>, Error> {
    ops.chunks(ARITHMETIC_ROWS_PER_TABLE)
        .map(|ops| arithmetic_table(ops, pack, form, generate))
        .collect()
}

/// The finish computes the full histogram while it still has the walk's
/// lists. Its owner alone uses it to write the BITWISE trace.
pub(crate) struct BitwiseWitness {
    histogram: bitwise::BitwiseHistogram,
    pack: bool,
    form: TraceForm,
    direct: bool,
    tail: bool,
}

#[derive(Default)]
pub(crate) struct BitwiseSlot {
    witness: std::sync::Mutex<Option<BitwiseWitness>>,
    #[cfg(feature = "parallel")]
    walk_end: std::sync::OnceLock<std::time::Instant>,
}

#[cfg(feature = "parallel")]
impl BitwiseSlot {
    pub(crate) fn note_walk_end(&self) {
        let _ = self.walk_end.set(std::time::Instant::now());
    }

    pub(crate) fn walk_end(&self) -> Option<std::time::Instant> {
        self.walk_end.get().copied()
    }

    pub(crate) fn take(&self) -> Result<BitwiseWitness, Error> {
        self.witness
            .lock()
            .map_err(|_| Error::Prover("BITWISE handout lock poisoned".into()))?
            .take()
            .ok_or_else(|| Error::Prover("replica did not hand out its BITWISE histogram".into()))
    }
}

impl BitwiseWitness {
    fn new(histogram: bitwise::BitwiseHistogram, pack: bool, form: TraceForm) -> Self {
        Self {
            histogram,
            pack,
            form,
            direct: false,
            tail: false,
        }
    }

    fn hand_out(self, slot: Option<&BitwiseSlot>) -> Result<Table, Error> {
        let Some(slot) = slot else {
            return Ok(self.materialize());
        };
        let mut slot = slot
            .witness
            .lock()
            .map_err(|_| Error::Prover("BITWISE handout lock poisoned".into()))?;
        if slot.replace(self).is_some() {
            return Err(Error::Prover("duplicate BITWISE handout".into()));
        }
        // A shape-only marker consumed by the cluster layouter. The actual
        // data for this slot is the histogram above.
        let mut marker = Table::new_main(Vec::new(), bitwise::cols::NUM_COLUMNS, 1);
        marker.main_table.height = bitwise::NUM_ROWS;
        Ok(marker)
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of_val(self.histogram.counts())
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn counts(&self) -> &[u64] {
        self.histogram.counts()
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn change_count(&mut self) {
        use bitwise::{BitwiseOperation, BitwiseOperationType};
        self.histogram.bump(BitwiseOperation::single_byte(
            BitwiseOperationType::AreBytes,
            0,
        ));
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn add_range_counts(&mut self, counts: &[u64]) -> Result<(), Error> {
        self.histogram.add_range_counts(counts)
    }

    pub(crate) fn materialize(self) -> Table {
        materialize_bitwise(
            &self.histogram,
            self.pack,
            self.form,
            self.direct,
            self.tail,
        )
    }
}

fn materialize_bitwise(
    histogram: &bitwise::BitwiseHistogram,
    pack: bool,
    form: TraceForm,
    direct: bool,
    tail: bool,
) -> Table {
    if tail {
        let bounds = crate::tables::gpack::row_bounds_at(
            bitwise::NUM_ROWS,
            1 << 16,
            crate::tables::gpack::SPLIT_MAX_PARTS,
        );
        let trace = histogram.trace_as_rows(form, &bounds);
        build_stamps::mark(&format!("p5 bitwise by {} row ranges", bounds.len() - 1));
        return trace;
    }
    if direct && form == TraceForm::Narrow {
        return histogram.trace_as(form);
    }
    let mut table = bitwise::generate_bitwise_trace();
    histogram.fill_multiplicities(&mut table);
    packed_if(pack, table)
}

/// A table of the rest, not yet built: building it is calling this.
type Job<'a> = Box<dyn FnOnce() -> Result<Table, Error> + Send + 'a>;

/// A one-row-an-op family's cut generator: (ops, rows, form) → table.
type CutGenerator<'a, T> =
    std::sync::Arc<dyn Fn(&[T], usize, TraceForm) -> Table + Send + Sync + 'a>;

/// [`CutGenerator`] that can refuse its table.
type TryCutGenerator<'a, T> =
    std::sync::Arc<dyn Fn(&[T], usize, TraceForm) -> Result<Table, Error> + Send + Sync + 'a>;

/// A wave's slot: a unit's AIR position and, for a table, its number among
/// the rest's tables, its family, its stated rows and its job.
type WaveSlot<'a> = (usize, Option<(usize, usize, usize, Job<'a>)>);

/// One table of the rest, in AIR order ([`FinishPlan::units`]).
pub(super) enum Unit<'a> {
    /// A streamed chunk's slot of a family ([`FAMILIES`]): its table went out
    /// with the windows.
    Streamed { family: usize },
    /// A table to build: its family ([`FAMILIES`]), its rows and the job that
    /// builds it. The rows are the table's exactly (what the early statement
    /// reads; a table built at other rows is counted by [`rows_misses`]),
    /// except a family whose generator pads its deduplicated or merged rows
    /// ([`rows_late`]): an estimate, its height told once built.
    Build {
        family: usize,
        rows: usize,
        job: Job<'a>,
    },
}

/// What the streamed finish hands on, in AIR order ([`FinishPlan::emit_streamed`]):
/// the table at AIR `position`, or `None` for a streamed chunk's slot.
pub(crate) struct Emitted {
    pub(crate) position: usize,
    pub(crate) table: Option<Table>,
}

/// The rest's families in AIR order (`VmAirs::air_refs`), each with its
/// columns at eight bytes a cell: what a family's first table is estimated
/// at, before one of them has been built.
const FAMILIES: [(&str, usize); 47 + Field::ALL.len()] = [
    ("BITWISE", bitwise::cols::NUM_COLUMNS),
    ("DECODE", decode::cols::NUM_COLUMNS),
    ("KECCAK_RC", keccak_rc::cols::NUM_COLUMNS),
    ("REGISTER", register::cols::NUM_COLUMNS),
    ("HALT", halt::cols::NUM_COLUMNS),
    ("COPY", copy::cols::NUM_COLUMNS),
    ("KECCAK", keccak::cols::NUM_COLUMNS),
    ("KECCAK_RND", keccak_rnd::cols::NUM_COLUMNS),
    ("ECSM", ecsm::cols::NUM_COLUMNS),
    ("ECDAS", ecdas::cols::NUM_COLUMNS),
    ("HINT", hint::cols::NUM_COLUMNS),
    ("ECREC", ecrec::cols::NUM_COLUMNS),
    ("BLAKE3", blake3::cols::NUM_COLUMNS),
    ("IS_WH", is_wh::cols::NUM_COLUMNS),
    ("CPU", cpu::cols::NUM_COLUMNS),
    ("LT", lt::cols::NUM_COLUMNS),
    ("SHIFT", shift::cols::NUM_COLUMNS),
    ("MEMW", memw::cols::NUM_COLUMNS),
    ("MEMW_A", memw_aligned::cols::NUM_COLUMNS),
    ("LOAD", load::cols::NUM_COLUMNS),
    ("MUL", mul::cols::NUM_COLUMNS),
    ("DVRM", dvrm::cols::NUM_COLUMNS),
    ("BRANCH", branch::cols::NUM_COLUMNS),
    ("PAGE", page::cols::NUM_COLUMNS),
    ("MEMW_R", memw_register::cols::NUM_COLUMNS),
    ("EQ", eq::cols::NUM_COLUMNS),
    ("BYTEWISE", bytewise::cols::NUM_COLUMNS),
    ("STORE", store::cols::NUM_COLUMNS),
    ("MEM_LOAD", super::super::mem_load::cols::NUM_COLUMNS),
    ("MEM_STORE", super::super::mem_store::cols::NUM_COLUMNS),
    ("MEM_LOAD8", super::super::mem_load8::cols::NUM_COLUMNS),
    ("MEM_STORE8", super::super::mem_store8::cols::NUM_COLUMNS),
    ("MEM_LOADW", super::super::mem_loadw::cols::NUM_COLUMNS),
    ("MEM_STOREW", super::super::mem_storew::cols::NUM_COLUMNS),
    ("MEM_LOAD2W", super::super::mem_load2w::cols::NUM_COLUMNS),
    ("MEM_STORE2W", super::super::mem_store2w::cols::NUM_COLUMNS),
    ("MEMW_W", super::super::memw_w::cols::NUM_COLUMNS),
    ("CPU32", cpu32::cols::NUM_COLUMNS),
    // The call tables, after CPU32's (`VmAirs::air_refs`).
    ("SHA256", super::super::sha256::WIDTH),
    ("SHA256_ROUND", super::super::sha256_round::WIDTH),
    ("SHA256_SCHEDULE", super::super::sha256_schedule::WIDTH),
    ("SHA256_K", super::super::sha256_k::WIDTH),
    (arith256::NAME, arith256::cols::NUM_COLUMNS),
    (arith256_wide::NAME, arith256_wide::cols::NUM_COLUMNS),
    (bn254_steps::NAME, bn254_steps::cols::NUM_COLUMNS),
    (bn254::NAME, bn254::cols::NUM_COLUMNS),
    (arith256_div::NAME, arith256_div::cols::NUM_COLUMNS),
    (
        fp381::name(Field::Fp),
        fp381::Layout::of(Field::Fp).num_columns(),
    ),
    (
        fp381::name(Field::Fp2),
        fp381::Layout::of(Field::Fp2).num_columns(),
    ),
    (
        fp381::name(Field::Fp254),
        fp381::Layout::of(Field::Fp254).num_columns(),
    ),
    (
        fp381::name(Field::Fp2Bn254),
        fp381::Layout::of(Field::Fp2Bn254).num_columns(),
    ),
];

/// Which of the finish's tables are written straight into their packed form
/// rather than built at 8 bytes a cell and packed after: PAGE, on by default
/// (`LAMBDA_VM_FINISH_PAGE_DIRECT=0` builds it as before), and BITWISE, its
/// multiplicities in the same pass, off unless asked
/// (`LAMBDA_VM_FINISH_BITWISE_DIRECT=1`). Either way the tables' packed bytes
/// are the same, and only under the packed form ([`TraceForm::Narrow`]) does a
/// setting change how they are written.
#[derive(Clone, Copy)]
struct FinishDirect {
    page: bool,
    bitwise: bool,
}

fn finish_direct() -> FinishDirect {
    static DIRECT: std::sync::OnceLock<FinishDirect> = std::sync::OnceLock::new();
    let read = |word: fn(&str) -> Option<String>| FinishDirect {
        page: page_direct_from(word("LAMBDA_VM_FINISH_PAGE_DIRECT").as_deref()),
        bitwise: word("LAMBDA_VM_FINISH_BITWISE_DIRECT").is_some_and(|v| v.trim() == "1"),
    };
    #[cfg(feature = "parallel")]
    if crate::block_whir::cluster_tcp::witness_settings().is_some() {
        return read(crate::block_whir::cluster_tcp::setting);
    }
    *DIRECT.get_or_init(|| read(|name| std::env::var(name).ok()))
}

/// [`finish_direct`]'s reading of `LAMBDA_VM_FINISH_PAGE_DIRECT`: unset or any
/// word but `0` writes PAGE straight into its packed form; `0` is the rollback.
fn page_direct_from(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// `LAMBDA_VM_FINISH_KECCAK_W_SPLIT`: unset or any word but `0` (the default),
/// the sliding finish fills each KECCAK_W table as up to
/// [`crate::tables::gpack::SPLIT_MAX_PARTS`] row ranges at once
/// ([`keccak_w_bounds`]), on the pool it runs on; `0`, one fill a table (the
/// rollback). A KECCAK_W row reads its own operation alone, so the tables are
/// the same, word for word and packed byte for byte. With KECCAK_RND handed
/// out during the windows (`LAMBDA_VM_STREAM_KECCAK_RND`) the median and the
/// large block's phase A end 0.23 / 0.27 s sooner; alone it adds 0.07 s to the
/// large's, so the two are on together.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn keccak_w_split() -> bool {
    #[cfg(test)]
    if let Some(on) = keccak_w_split_test::on() {
        return on;
    }
    #[cfg(feature = "parallel")]
    if crate::block_whir::cluster_tcp::witness_settings().is_some() {
        return keccak_w_split_from(
            crate::block_whir::cluster_tcp::setting("LAMBDA_VM_FINISH_KECCAK_W_SPLIT").as_deref(),
        );
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        keccak_w_split_from(
            std::env::var("LAMBDA_VM_FINISH_KECCAK_W_SPLIT")
                .ok()
                .as_deref(),
        )
    })
}

/// [`keccak_w_split`]'s reading of `LAMBDA_VM_FINISH_KECCAK_W_SPLIT`.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
fn keccak_w_split_from(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// The fewest rows a part of a split KECCAK_W fill holds: a table of 2^17 rows
/// (`BLOCK_KECCAK_ROWS_LOG2`) is eight parts. A row is 1,031 cells, so a part
/// is ≈ 17 M cells, a fill of tens of milliseconds.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const KECCAK_W_SPLIT_MIN_ROWS: usize = 1 << 14;

/// The row ranges a KECCAK_W table of `rows` rows is filled by under
/// [`keccak_w_split`] ([`crate::tables::gpack::row_bounds_at`]).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
fn keccak_w_bounds(rows: usize) -> Vec<usize> {
    #[cfg(test)]
    if let Some(min_rows) = keccak_w_split_test::min_rows() {
        return crate::tables::gpack::row_bounds_at(
            rows,
            min_rows,
            crate::tables::gpack::SPLIT_MAX_PARTS,
        );
    }
    crate::tables::gpack::row_bounds_at(
        rows,
        KECCAK_W_SPLIT_MIN_ROWS,
        crate::tables::gpack::SPLIT_MAX_PARTS,
    )
}

/// The tests' choice of [`keccak_w_split`] and of the parts' fewest rows, in
/// place of the word and of [`KECCAK_W_SPLIT_MIN_ROWS`]: process-wide, so held
/// under one lock. A split moves no byte, so another test's build that sees it
/// builds the same tables.
#[cfg(test)]
pub(crate) mod keccak_w_split_test {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};

    static MODE: AtomicU8 = AtomicU8::new(0);
    static MIN_ROWS: AtomicUsize = AtomicUsize::new(0);
    static HELD: Mutex<()> = Mutex::new(());

    pub(super) fn on() -> Option<bool> {
        match MODE.load(Relaxed) {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    pub(super) fn min_rows() -> Option<usize> {
        let n = MIN_ROWS.load(Relaxed);
        (n > 0).then_some(n)
    }

    /// `f` with the split `on` and parts of at least `min_rows` rows.
    pub(crate) fn with<T>(on: bool, min_rows: usize, f: impl FnOnce() -> T) -> T {
        let _held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        MODE.store(if on { 2 } else { 1 }, Relaxed);
        MIN_ROWS.store(min_rows, Relaxed);
        let out = f();
        MODE.store(0, Relaxed);
        MIN_ROWS.store(0, Relaxed);
        out
    }
}

/// [`FAMILIES`]' index of a family.
fn family(name: &str) -> usize {
    FAMILIES
        .iter()
        .position(|&(f, _)| f == name)
        .unwrap_or(usize::MAX)
}

/// The bytes a table's main trace takes: packed, as records, or eight a cell.
fn table_bytes(table: &Table) -> usize {
    if let Some(records) = table.records_main() {
        return records.bytes();
    }
    table.narrow_main().map_or_else(
        || table.main_table.width * table.main_table.height * std::mem::size_of::<u64>(),
        |packed| packed.data().len(),
    )
}

/// The rows a table of `n` ops is padded to, as the generators pad it (an
/// upper bound for a family of [`rows_late`]).
fn rows_of(n: usize) -> usize {
    n.next_power_of_two().max(4)
}

/// A chunked list's units ([`chunk_and_generate_skipping`]'s and
/// [`chunk_and_generate_segmented`]'s tables, in their order): `skip` slots
/// streamed ahead, then a job a chunk of `max` ops (`chunk(start, end)`), an
/// empty list making one empty table unless `optional`.
#[allow(clippy::too_many_arguments)]
fn chunked_units<'a>(
    family: usize,
    len: usize,
    max: usize,
    skip: usize,
    tails: bool,
    optional: bool,
    chunk: impl Fn(usize, usize) -> Job<'a>,
) -> Result<Vec<Unit<'a>>, Error> {
    let max = max.max(1);
    let ranges: Vec<(usize, usize)> = (0..len.div_ceil(max))
        .map(|k| (k * max, ((k + 1) * max).min(len)))
        .collect();
    let (placeholders, ranges) = if skip == 0 {
        let ranges = if len == 0 && !optional {
            vec![(0, 0)]
        } else {
            ranges
        };
        (0, ranges)
    } else if tails {
        (skip, ranges)
    } else {
        if skip > ranges.len() {
            return Err(Error::Prover(format!(
                "{skip} chunks were streamed but the run has {} of this table",
                ranges.len()
            )));
        }
        (skip, ranges[skip..].to_vec())
    };
    let mut units: Vec<Unit<'a>> = (0..placeholders)
        .map(|_| Unit::Streamed { family })
        .collect();
    units.extend(ranges.into_iter().map(|(start, end)| Unit::Build {
        family,
        rows: rows_of(end - start),
        job: chunk(start, end),
    }));
    Ok(units)
}

/// A one-row-an-op family's units ([`cut_tables`]'s tables): none without
/// ops, one table when the whole is no taller than `rows`, else its cuts of
/// `rows` rows, as many as `padding` counts; or, without cuts (`rows` 0), the
/// whole table wide (`whole`), as the finish builds it to be split later.
#[allow(clippy::too_many_arguments)]
fn cut_units<'a, T: Clone + Send + Sync + 'a>(
    family: usize,
    ops: &std::sync::Arc<BlockVec<T>>,
    rows: usize,
    padding: CutPadding,
    pack: bool,
    form: TraceForm,
    generate: CutGenerator<'a, T>,
    whole: impl FnOnce(std::sync::Arc<BlockVec<T>>) -> Job<'a>,
) -> Result<Vec<Unit<'a>>, Error> {
    cut_units_try(
        family,
        ops,
        rows,
        padding,
        pack,
        form,
        std::sync::Arc::new(move |ops: &[T], rows, form| Ok(generate(ops, rows, form))),
        whole,
    )
}

/// ECDAS's cut generator in the units: its tables in `form`, each refusing a
/// step the limb form cannot lay out ([`ecdas::try_generate_ecdas_rows_in`]).
fn ecdas_cut_generator<'a>(form: ecdas::EcdasForm) -> TryCutGenerator<'a, ecdas::CompactEcdasOp> {
    std::sync::Arc::new(move |rows: &[ecdas::CompactEcdasOp], num_rows, trace| {
        ecdas::try_generate_ecdas_rows_in(rows, num_rows, trace, form).map_err(Error::Prover)
    })
}

/// ECDAS's whole table in the units (no cut), refusing as
/// [`ecdas_cut_generator`]'s tables do.
fn ecdas_whole_job<'a>(
    ops: std::sync::Arc<BlockVec<ecdas::CompactEcdasOp>>,
    form: ecdas::EcdasForm,
) -> Job<'a> {
    Box::new(move || {
        let rows = ops.whole();
        let num_rows = rows_of(rows.len());
        ecdas::try_generate_ecdas_rows_in(&rows, num_rows, TraceForm::Wide, form)
            .map_err(Error::Prover)
    })
}

/// [`cut_units`] with a generator that can refuse a table (its job's error).
#[allow(clippy::too_many_arguments)]
fn cut_units_try<'a, T: Clone + Send + Sync + 'a>(
    family: usize,
    ops: &std::sync::Arc<BlockVec<T>>,
    rows: usize,
    padding: CutPadding,
    pack: bool,
    form: TraceForm,
    generate: TryCutGenerator<'a, T>,
    whole: impl FnOnce(std::sync::Arc<BlockVec<T>>) -> Job<'a>,
) -> Result<Vec<Unit<'a>>, Error> {
    let n = ops.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if rows == 0 {
        return Ok(vec![Unit::Build {
            family,
            rows: rows_of(n),
            job: whole(std::sync::Arc::clone(ops)),
        }]);
    }
    if !rows.is_power_of_two() {
        return Err(Error::Prover(format!(
            "tables cut at {rows} rows: a power of two is needed"
        )));
    }
    let total = rows_of(n);
    if total <= rows {
        let ops = std::sync::Arc::clone(ops);
        return Ok(vec![Unit::Build {
            family,
            rows: total,
            job: Box::new(move || Ok(packed_if(pack, generate(&ops.whole(), total, form)?))),
        }]);
    }
    Ok((0..padding.tables(n, rows))
        .map(|k| {
            let ops = std::sync::Arc::clone(ops);
            let generate = std::sync::Arc::clone(&generate);
            let (first, end) = ((k * rows).min(n), ((k + 1) * rows).min(n));
            Unit::Build {
                family,
                rows,
                job: Box::new(move || {
                    Ok(packed_if(
                        pack,
                        generate(&ops.range(first, end), rows, form)?,
                    ))
                }) as Job<'a>,
            }
        })
        .collect())
}

/// `job` if `n > 0`: one table, or none ([`generate_optional`]'s tables).
fn optional_unit<'a>(family: usize, n: usize, job: impl FnOnce() -> Job<'a>) -> Vec<Unit<'a>> {
    if n == 0 {
        return Vec::new();
    }
    vec![Unit::Build {
        family,
        rows: rows_of(n),
        job: job(),
    }]
}

impl<'a> FinishPlan<'a> {
    /// Phase 5 as units: every table the header counted (and BITWISE, DECODE,
    /// KECCAK_RC, REGISTER and HALT), in AIR order, each a job that builds it
    /// as [`Self::emit_all`] does, or a streamed chunk's slot. A family's list
    /// is held by its jobs alone and goes with the last of them. Refused unless
    /// the units are the tables the header counted.
    #[cfg(test)]
    pub(super) fn units(self) -> Result<Vec<Unit<'a>>, Error> {
        self.units_keeping(false, None).map(|(units, _, _)| units)
    }

    /// [`Self::units`], and with `keep` the lists KECCAK_RND's and LT's units
    /// read, kept for phase B to build those tables again ([`RestRegen`]);
    /// with [`StreamSkip::bitwise_from_tables`], the count of phase 4's other
    /// sources to run beside the units ([`Side`]).
    #[allow(clippy::type_complexity)]
    pub(super) fn units_keeping(
        self,
        keep: bool,
        bitwise_slot: Option<&'a BitwiseSlot>,
    ) -> Result<(Vec<Unit<'a>>, Option<RestRegen>, Option<Side<'a>>), Error> {
        use std::sync::Arc;
        let Self {
            memory_state,
            register_init,
            decode_trace,
            decode_table,
            max_rows,
            l2g_memory_bookend,
            skip,
            cpu_ops,
            cpu_side,
            memw_ops,
            memw_aligned_ops,
            memw_register_rows,
            load_ops,
            lt,
            shift_ops,
            branch_ops,
            mul_ops,
            dvrm_ops,
            copy_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            eq_ops,
            bytewise_ops,
            store_ops,
            cpu32_ops,
            ecsm_ops,
            ecdas_ops,
            ecdas_planes,
            hint_ops,
            ecrec_ops,
            mem_load_rows,
            mem_store_rows,
            mut word_rows,
            is_wh_rows,
            bitwise,
            num_padding_rows,
            halt_timestamp,
            halt_next_pc,
            register_final_state,
            header,
            cut_line: _,
            cpu_decoded,
        } = self;
        let seed = skip.trace_seed;
        let pack = skip.pack;
        let gpack = pack && skip.gpack;
        let form = if gpack {
            TraceForm::Narrow
        } else {
            TraceForm::Wide
        };
        let tails = skip.tails;
        let (direct_page, direct_bitwise) = (finish_direct().page, finish_direct().bitwise);
        // `LAMBDA_VM_FINISH_EARLY=bitwise-tail`: BITWISE's job split, under
        // the packed form.
        let bitwise_tail = skip.finish_early.bitwise_tail && form == TraceForm::Narrow;
        // Every packed kind's width hint seeded before its first table, so
        // none is built at 8 bytes a cell first ([`crate::tables::gpack_seeds`];
        // `LAMBDA_VM_FINISH_SEED_WIDTHS=0` rolls it back). The packed bytes are
        // the same.
        if crate::tables::gpack_seeds::cpu_seed_base() {
            build_stamps::mark("p5 cpu seed base");
        }
        if crate::tables::gpack_seeds::seed_widths_on() {
            let seeded = crate::tables::gpack_seeds::seed_finish_widths();
            build_stamps::mark(&format!("p5 seeded {seeded} kinds"));
        }
        if keccak_w_split() && skip.memory_format == super::super::fused_memory::MemoryFormat::Words
        {
            build_stamps::mark("p5 KECCAK_W split by rows");
        }
        let byte_checks = padding_byte_checks(shift_ops.len(), keccak_ops.len(), max_rows, &skip);
        let p4_mode = P4Mode::of(&skip);
        // BITWISE's lookups from LT's, BRANCH's and BYTEWISE's tables as each
        // is built, the other sources counted beside the rest's builds.
        let from_tables = (header.bitwise_from_tables
            && matches!(bitwise, BitwiseCount::Beside(_)))
        .then(|| Arc::new(FromTables::new()));
        let mut units: Vec<Unit<'a>> = Vec::new();
        let mut regen = keep.then_some(RestRegen {
            keccak_ops: None,
            lt: None,
            skip,
            lt_rows: max_rows.lt,
            pack,
            form,
        });
        let cpu_ops = Arc::new(cpu_ops);
        let cpu_side = Arc::new(cpu_side);
        let register_format = skip.register_format;
        // The lists phase 4 reads, shared by their units and, when it counts
        // beside them ([`StreamSkip::p4_beside`]), BITWISE's.
        let shared = P4Shared {
            lt: Arc::new(lt),
            shift_ops: Arc::new(shift_ops),
            store_ops: Arc::new(store_ops),
            memw_aligned_ops: Arc::new(memw_aligned_ops),
            memw_register_rows: Arc::new(memw_register_rows),
            branch_ops: Arc::new(branch_ops),
            mul_ops: Arc::new(mul_ops),
            dvrm_ops: Arc::new(dvrm_ops),
            eq_ops: Arc::new(eq_ops),
            bytewise_ops: Arc::new(bytewise_ops),
            keccak_ops: Arc::new(keccak_ops),
            ecdas_ops: Arc::new(ecdas_ops),
            ecdas_planes,
            copy_ops: Arc::new(copy_ops),
            blake3_ops: Arc::new(blake3_ops),
            blake3_absorb_ops: Arc::new(blake3_absorb_ops),
            ecsm_ops: Arc::new(ecsm_ops),
            hint_ops: Arc::new(hint_ops),
            ecrec_ops: Arc::new(ecrec_ops),
            sha256_ops: Arc::new(std::mem::take(&mut word_rows.sha256)),
            arithmetic: Arc::new(std::mem::take(&mut word_rows.arithmetic)),
            field_calls: std::mem::take(&mut word_rows.field_calls).map(Arc::new),
            bn254: Arc::new(std::mem::take(&mut word_rows.bn254)),
            is_wh_rows: Arc::new(is_wh_rows),
        };

        // BITWISE, DECODE, KECCAK_RC, REGISTER, HALT. Counted beside the rest's
        // builds, BITWISE's job counts its multiplicities first: the slide
        // starts the tables after it meanwhile.
        // With the tables counting their own lookups, the other sources are
        // counted beside the rest's builds and sent to BITWISE's job, built
        // after every table.
        let (job, side) = match (bitwise, &from_tables) {
            (BitwiseCount::Counted(histogram), _) => (BitwiseJob::Counted(histogram), None),
            (BitwiseCount::Beside(pending), Some(tables)) => {
                let (sent, side_count) = std::sync::mpsc::channel();
                let shared = shared.clone();
                let mode = P4Mode {
                    from_tables: true,
                    ..p4_mode
                };
                let side: Side<'a> = Box::new(move || {
                    let histogram = pending.count(
                        shared.lists(max_rows, num_padding_rows, byte_checks, mode),
                        true,
                    );
                    build_stamps::mark("p4 bitwise beside");
                    let _ = sent.send(histogram);
                });
                (
                    BitwiseJob::FromTables(side_count, Arc::clone(tables)),
                    Some(side),
                )
            }
            (BitwiseCount::Beside(pending), None) => {
                (BitwiseJob::Beside(pending, shared.clone()), None)
            }
        };
        units.push(Unit::Build {
            family: family("BITWISE"),
            rows: bitwise::NUM_ROWS,
            job: Box::new(move || {
                let from = matches!(job, BitwiseJob::FromTables(..));
                let histogram = match job {
                    BitwiseJob::Counted(histogram) => histogram,
                    BitwiseJob::Beside(pending, shared) => {
                        let histogram = pending.count(
                            shared.lists(max_rows, num_padding_rows, byte_checks, p4_mode),
                            true,
                        );
                        build_stamps::mark("p4 bitwise beside");
                        histogram
                    }
                    BitwiseJob::FromTables(side_count, tables) => {
                        let mut histogram = side_count.recv().map_err(|_| {
                            Error::Prover("phase 4's other sources were never counted".into())
                        })?;
                        if bitwise_tail {
                            histogram.merge_in_chunks(&tables.take()?);
                        } else {
                            histogram.merge(&tables.take()?);
                        }
                        histogram
                    }
                };
                // Under the local tail path, keep the existing timed
                // log digest alongside the row-range writer.
                if bitwise_tail && bitwise_slot.is_none() {
                    let trace = std::thread::scope(|scope| {
                        scope.spawn(|| note_bitwise(&histogram, from));
                        materialize_bitwise(&histogram, pack, form, direct_bitwise, true)
                    });
                    #[cfg(test)]
                    if skip.finish_early.counted {
                        super::finish_early::note_bitwise_tail();
                    }
                    return Ok(trace);
                }
                note_bitwise(&histogram, from);
                BitwiseWitness {
                    histogram,
                    pack,
                    form,
                    direct: direct_bitwise,
                    tail: bitwise_tail,
                }
                .hand_out(bitwise_slot)
            }),
        });
        {
            let cpu_ops = Arc::clone(&cpu_ops);
            units.push(Unit::Build {
                family: family("DECODE"),
                rows: decode_trace.num_rows(),
                job: Box::new(move || {
                    let mut decode = decode_trace;
                    let rows = cpu_ops[cpu_decoded.min(cpu_ops.len())..]
                        .iter()
                        .map(|op| op.decode_row as usize);
                    let padding = std::iter::repeat_n(decode_table.padding_row(), num_padding_rows);
                    decode::count_rows(&mut decode, rows.chain(padding));
                    Ok(packed_if(pack && !skip.range_prefix, decode))
                }),
            });
        }
        let num_keccak = shared.keccak_ops.len();
        units.push(Unit::Build {
            family: family("KECCAK_RC"),
            rows: keccak_rc::NUM_ROWS,
            job: Box::new(move || {
                let mut keccak_rc = keccak_rc::generate_keccak_rc_trace();
                keccak_rc::update_multiplicities(&mut keccak_rc, num_keccak);
                Ok(packed_if(pack, keccak_rc))
            }),
        });
        units.push(Unit::Build {
            family: family("REGISTER"),
            rows: register_rows(register_format),
            job: Box::new(move || {
                Ok(register_for_finish(
                    skip,
                    pack,
                    &register_final_state,
                    register_init,
                ))
            }),
        });
        units.push(Unit::Build {
            family: family("HALT"),
            rows: 1,
            job: Box::new(move || Ok(halt_for_finish(skip, pack, halt_timestamp, halt_next_pc))),
        });

        // COPY, KECCAK, KECCAK_RND, ECSM, ECDAS, HINT, BLAKE3. Under the word
        // memory format COPY's tables are COPY_W's, from the word rows.
        if skip.memory_format == super::super::fused_memory::MemoryFormat::Words {
            use super::super::copy_w;
            let rows = Arc::new(super::blocks::BlockVec::from_vec(std::mem::take(
                &mut word_rows.copy,
            )));
            units.extend(cut_units(
                family("COPY"),
                &rows,
                skip.copy_rows,
                skip.cut_padding,
                pack,
                form,
                Arc::new(copy_w::generate_copy_w_rows_as),
                |rows| {
                    Box::new(move || {
                        Ok(copy_w::generate_copy_w_trace_as(
                            &rows.whole(),
                            TraceForm::Wide,
                        ))
                    })
                },
            )?);
        } else {
            let copy_ops = Arc::clone(&shared.copy_ops);
            units.extend(cut_units(
                family("COPY"),
                &copy_ops,
                skip.copy_rows,
                skip.cut_padding,
                pack,
                form,
                Arc::new(copy::generate_copy_rows_as),
                |ops| Box::new(move || Ok(copy::generate_copy_trace(&ops.whole()))),
            )?);
        }
        let keccak_ops = Arc::clone(&shared.keccak_ops);
        if skip.memory_format == super::super::fused_memory::MemoryFormat::Words {
            use super::super::keccak_w;
            units.extend(cut_units(
                family("KECCAK"),
                &keccak_ops,
                skip.keccak_rows,
                skip.cut_padding,
                pack,
                form,
                if keccak_w_split() {
                    Arc::new(|ops: &[KeccakOperation], rows: usize, form: TraceForm| {
                        keccak_w::generate_keccak_w_rows_split_as(ops, rows, form, &keccak_w_bounds)
                    })
                } else {
                    Arc::new(keccak_w::generate_keccak_w_rows_as)
                },
                |ops| {
                    Box::new(move || {
                        Ok(keccak_w::generate_keccak_w_trace_as(
                            &ops.whole(),
                            TraceForm::Wide,
                        ))
                    })
                },
            )?);
        } else {
            units.extend(cut_units(
                family("KECCAK"),
                &keccak_ops,
                skip.keccak_rows,
                skip.cut_padding,
                pack,
                form,
                Arc::new(keccak::generate_keccak_rows_as),
                |ops| Box::new(move || Ok(keccak::generate_keccak_trace(&ops.whole()))),
            )?);
        }
        units.extend(keccak_rnd_units(&keccak_ops, &skip, pack, form)?);
        // Tables held as their records are never dropped: nothing to keep.
        if let Some(regen) = regen.as_mut().filter(|_| !(skip.card_fill && pack)) {
            regen.keccak_ops = Some(Arc::clone(&keccak_ops));
        }
        drop(keccak_ops);
        let ecsm_ops = Arc::clone(&shared.ecsm_ops);
        units.extend(cut_units(
            family("ECSM"),
            &ecsm_ops,
            skip.ecsm_rows,
            skip.cut_padding,
            pack,
            form,
            Arc::new(ecsm::generate_ecsm_rows_as),
            |ops| Box::new(move || Ok(ecsm::generate_ecsm_trace(&ops.whole()))),
        )?);
        drop(ecsm_ops);
        let ecdas_ops = Arc::clone(&shared.ecdas_ops);
        let ecdas_form = skip.ecdas_form;
        // Under the limb form each ECDAS table's job refuses a step its fill
        // cannot lay out (`ecdas::try_generate_ecdas_rows_in`), on the units'
        // workers beside the other tables.
        units.extend(cut_units_try(
            family("ECDAS"),
            &ecdas_ops,
            skip.ecdas_rows,
            skip.cut_padding,
            pack,
            form,
            ecdas_cut_generator(ecdas_form),
            |ops| ecdas_whole_job(ops, ecdas_form),
        )?);
        drop(ecdas_ops);
        let hint_ops = Arc::clone(&shared.hint_ops);
        units.extend(optional_unit(family("HINT"), hint_ops.len(), || {
            Box::new(move || {
                Ok(packed_if(
                    pack,
                    hint::generate_hint_trace_as(&hint_ops.whole(), form),
                ))
            })
        }));
        let ecrec_ops = Arc::clone(&shared.ecrec_ops);
        let ecrec_w = skip.memory_format == super::super::fused_memory::MemoryFormat::Words;
        units.extend(optional_unit(family("ECREC"), ecrec_ops.len(), || {
            Box::new(move || {
                Ok(packed_if(
                    pack,
                    if ecrec_w {
                        super::super::ecrec_w::generate_ecrec_w_trace(&ecrec_ops.whole())
                    } else {
                        ecrec::generate_ecrec_trace_as(&ecrec_ops.whole(), form)
                    },
                ))
            })
        }));
        // BLAKE3 is a table of the proof only when it has ops (`VmAirs`'
        // `include_blake3` from the counts), whatever the build makes of it
        // otherwise. Read off the ops, so a miscounted header is refused below.
        let (blake3_ops, blake3_absorb_ops) = (
            Arc::clone(&shared.blake3_ops),
            Arc::clone(&shared.blake3_absorb_ops),
        );
        let num_blake3 = blake3_ops.len() + blake3_absorb_ops.len();
        if num_blake3 > 0 {
            // An absorb takes a row a block and its end row
            // ([`blake3::generate_blake3_trace`]).
            let absorb_rows: usize = blake3_absorb_ops.iter().map(|op| op.blocks.len() + 1).sum();
            let rows = rows_of(blake3_ops.len() + absorb_rows);
            units.push(Unit::Build {
                family: family("BLAKE3"),
                rows,
                job: Box::new(move || {
                    Ok(packed_if(
                        pack,
                        blake3::generate_blake3_trace(
                            &blake3_ops.whole(),
                            &blake3_absorb_ops.whole(),
                        ),
                    ))
                }),
            });
        }
        let is_wh_rows = Arc::clone(&shared.is_wh_rows);
        units.extend(optional_unit(family("IS_WH"), is_wh_rows.len(), || {
            Box::new(move || Ok(packed_if(pack, is_wh::generate_is_wh_trace(&is_wh_rows))))
        }));

        // An empty CPU table uses the same register format as the AIR.
        units.extend(chunked_units(
            family("CPU"),
            cpu_ops.len(),
            max_rows.cpu,
            skip.cpu,
            tails,
            false,
            |start, end| {
                let ops = Arc::clone(&cpu_ops);
                let side = Arc::clone(&cpu_side);
                Box::new(move || {
                    Ok(packed_if(
                        pack,
                        if skip.register_format == register::RegisterFormat::Tokens32 {
                            cpu::generate_cpu_trace_as(&ops[start..end], decode_table, form)
                        } else {
                            cpu::generate_cpu_trace_inrow_segments_as(
                                &[&ops[start..end]],
                                &[&side[start..end]],
                                decode_table,
                                form,
                            )
                        },
                    ))
                })
            },
        )?);
        drop(cpu_ops);
        drop(cpu_side);
        let lt = Arc::clone(&shared.lt);
        LT_ROWS_BUILT.reset();
        units.extend(lt_units(
            &lt,
            max_rows.lt,
            &skip,
            pack,
            form,
            from_tables.clone(),
            true,
        )?);
        if let Some(regen) = regen.as_mut() {
            regen.lt = Some(Arc::clone(&lt));
        }
        drop(lt);
        units.extend(segmented_units(
            family("SHIFT"),
            Arc::clone(&shared.shift_ops),
            max_rows.shift,
            skip.shift,
            tails,
            move |ops: &[ShiftOperation]| {
                packed_if(pack, shift::generate_shift_trace_as(ops, form))
            },
        )?);
        units.extend(vec_units(
            family("MEMW"),
            Arc::new(memw_ops),
            max_rows.memw,
            skip.memw,
            tails,
            true,
            move |ops: &[MemwOperation]| packed_if(pack, memw::generate_memw_trace_as(ops, form)),
        )?);
        units.extend(vec_units(
            family("MEMW_A"),
            Arc::clone(&shared.memw_aligned_ops),
            max_rows.memw_aligned,
            skip.memw_aligned,
            tails,
            true,
            move |ops: &[memw_aligned::AlignedRow]| {
                packed_if(
                    pack,
                    memw_aligned::generate_memw_aligned_trace_as(ops, form),
                )
            },
        )?);
        units.extend(vec_units(
            family("LOAD"),
            Arc::new(load_ops),
            max_rows.load,
            skip.load,
            tails,
            true,
            move |ops: &[LoadOperation]| packed_if(pack, load::generate_load_trace_as(ops, form)),
        )?);
        units.extend(segmented_units(
            family("MUL"),
            Arc::clone(&shared.mul_ops),
            max_rows.mul,
            0,
            false,
            move |ops: &[(MulOperation, bool)]| {
                packed_if(
                    pack,
                    with_seed(seed, || mul::generate_mul_trace_as(ops, form)),
                )
            },
        )?);
        units.extend(segmented_units(
            family("DVRM"),
            Arc::clone(&shared.dvrm_ops),
            max_rows.dvrm,
            0,
            false,
            move |ops: &[(DvrmOperation, bool)]| {
                packed_if(
                    pack,
                    with_seed(seed, || dvrm::generate_dvrm_trace_as(ops, form)),
                )
            },
        )?);
        {
            let tables = from_tables.clone();
            units.extend(segmented_units_try(
                family("BRANCH"),
                Arc::clone(&shared.branch_ops),
                max_rows.branch,
                0,
                false,
                move |ops: &[BranchOperation]| {
                    let rows = with_seed(seed, || dedup_rows(ops));
                    if let Some(tables) = &tables {
                        let mut plane = bitwise::BitwisePlane::new();
                        count_branch_table_lookups(&rows, &mut plane);
                        tables.add(&plane)?;
                    }
                    Ok(packed_if(pack, branch::branch_trace_of_rows(&rows, form)))
                },
            )?);
        }
        // PAGE: one a config, from the memory state; under the word memory
        // format a PAGE_W table a page table (the pages cut at the plan's page
        // runs), in PAGE's place.
        let page_configs = Arc::new(header.page_configs.clone());
        let words = skip.memory_format == super::super::fused_memory::MemoryFormat::Words;
        if words {
            let tables = super::super::page_w::page_tables(&page_configs, header.page_run_log2)
                .map_err(Error::Prover)?;
            units.extend(tables.into_iter().map(|table| {
                let configs = Arc::clone(&page_configs);
                Unit::Build {
                    family: family("PAGE"),
                    rows: table.rows(),
                    job: Box::new(move || {
                        Ok(packed_if(
                            pack,
                            super::word_walk::page_table_trace_from_state(
                                &table,
                                &configs,
                                memory_state,
                            )?,
                        ))
                    }) as Job<'a>,
                }
            }));
        }
        units.extend((0..page_configs.len()).filter(|_| !words).map(|k| {
            let configs = Arc::clone(&page_configs);
            Unit::Build {
                family: family("PAGE"),
                rows: page::DEFAULT_PAGE_SIZE,
                job: Box::new(move || {
                    if direct_page && form == TraceForm::Narrow {
                        return Ok(page_trace_as(
                            &configs[k],
                            memory_state,
                            l2g_memory_bookend,
                            form,
                        ));
                    }
                    Ok(packed_if(
                        pack,
                        page_trace(&configs[k], memory_state, l2g_memory_bookend),
                    ))
                }) as Job<'a>,
            }
        }));
        let register_format = skip.register_format;
        units.extend(vec_units(
            family("MEMW_R"),
            Arc::clone(&shared.memw_register_rows),
            max_rows.memw_register,
            skip.memw_register,
            tails,
            false,
            move |ops: &[RegRow]| {
                packed_if(pack, finished_register_rows(ops, register_format, form))
            },
        )?);
        units.extend(segmented_units(
            family("EQ"),
            Arc::clone(&shared.eq_ops),
            max_rows.eq,
            0,
            false,
            move |ops: &[eq::EqOperation]| packed_if(pack, eq::generate_eq_trace_as(ops, form)),
        )?);
        {
            let tables = from_tables.clone();
            units.extend(segmented_units_try(
                family("BYTEWISE"),
                Arc::clone(&shared.bytewise_ops),
                max_rows.bytewise,
                0,
                false,
                move |ops: &[bytewise::BytewiseOperation]| {
                    let rows = with_seed(seed, || dedup_rows(ops));
                    if let Some(tables) = &tables {
                        let mut plane = bitwise::BitwisePlane::new();
                        count_bytewise_table_lookups(&rows, &mut plane);
                        tables.add(&plane)?;
                    }
                    Ok(packed_if(
                        pack,
                        bytewise::bytewise_trace_of_rows(&rows, form),
                    ))
                },
            )?);
        }
        units.extend(segmented_units(
            family("STORE"),
            Arc::clone(&shared.store_ops),
            max_rows.store,
            skip.store,
            tails,
            move |ops: &[store::StoreOperation]| {
                packed_if(pack, store::generate_store_trace_as(ops, form))
            },
        )?);
        // The fused memory format's tables (none under the split format),
        // after STORE in AIR order.
        units.extend(vec_units(
            family("MEM_LOAD"),
            Arc::new(mem_load_rows),
            max_rows.mem_load,
            skip.mem_load,
            tails,
            true,
            move |rows: &[super::super::mem_load::MemLoadRow]| {
                packed_if(
                    pack,
                    super::super::mem_load::generate_mem_load_trace_segments_as(&[rows], form),
                )
            },
        )?);
        units.extend(vec_units(
            family("MEM_STORE"),
            Arc::new(mem_store_rows),
            max_rows.mem_store,
            skip.mem_store,
            tails,
            true,
            move |rows: &[super::super::mem_store::MemStoreRow]| {
                packed_if(
                    pack,
                    super::super::mem_store::generate_mem_store_trace_segments_as(&[rows], form),
                )
            },
        )?);
        // The word memory format's word tables (none under any other): the
        // CPU's six and MEMW_W, after the fused tables' place in AIR order;
        // those the walk streamed first ([`super::StreamSkip::words`]).
        {
            use super::super::{
                mem_load2w, mem_load8, mem_loadw, mem_store2w, mem_store8, mem_storew,
            };
            let caps = super::word_walk::word_max_rows(max_rows);
            let super::WordRows {
                load8,
                store8,
                loadw,
                storew,
                load2w,
                store2w,
                memw,
                copy: _,
                sha256: _,
                arithmetic: _,
                field_calls: _,
                bn254: _,
            } = word_rows;
            units.extend(vec_units(
                family("MEM_LOAD8"),
                Arc::new(load8),
                caps[0],
                skip.words[0],
                tails,
                true,
                move |rows: &[mem_load8::Load8Row]| {
                    packed_if(
                        pack,
                        mem_load8::generate_mem_load8_trace_segments_as(&[rows], form),
                    )
                },
            )?);
            units.extend(vec_units(
                family("MEM_STORE8"),
                Arc::new(store8),
                caps[1],
                skip.words[1],
                tails,
                true,
                move |rows: &[mem_store8::Store8Row]| {
                    packed_if(
                        pack,
                        mem_store8::generate_mem_store8_trace_segments_as(&[rows], form),
                    )
                },
            )?);
            units.extend(vec_units(
                family("MEM_LOADW"),
                Arc::new(loadw),
                caps[2],
                skip.words[2],
                tails,
                true,
                move |rows: &[mem_loadw::LoadWRow]| {
                    packed_if(
                        pack,
                        mem_loadw::generate_mem_loadw_trace_segments_as(&[rows], form),
                    )
                },
            )?);
            units.extend(vec_units(
                family("MEM_STOREW"),
                Arc::new(storew),
                caps[3],
                skip.words[3],
                tails,
                true,
                move |rows: &[mem_storew::StoreWRow]| {
                    packed_if(
                        pack,
                        mem_storew::generate_mem_storew_trace_segments_as(&[rows], form),
                    )
                },
            )?);
            units.extend(vec_units(
                family("MEM_LOAD2W"),
                Arc::new(load2w),
                caps[4],
                skip.words[4],
                tails,
                true,
                move |rows: &[mem_load2w::Load2WRow]| {
                    packed_if(
                        pack,
                        mem_load2w::generate_mem_load2w_trace_segments_as(&[rows], form),
                    )
                },
            )?);
            units.extend(vec_units(
                family("MEM_STORE2W"),
                Arc::new(store2w),
                caps[5],
                skip.words[5],
                tails,
                true,
                move |rows: &[mem_store2w::Store2WRow]| {
                    packed_if(
                        pack,
                        mem_store2w::generate_mem_store2w_trace_segments_as(&[rows], form),
                    )
                },
            )?);
            units.extend(vec_units(
                family("MEMW_W"),
                Arc::new(memw),
                caps[6],
                skip.words[6],
                tails,
                true,
                move |rows: &[super::super::memw_w::MemwWordRow]| {
                    packed_if(
                        pack,
                        super::super::memw_w::generate_memw_w_trace_segments_as(&[rows], form),
                    )
                },
            )?);
        }
        units.extend(segmented_units(
            family("CPU32"),
            Arc::new(cpu32_ops),
            max_rows.cpu32,
            0,
            false,
            move |ops: &[cpu32::Cpu32Operation]| {
                packed_if(pack, cpu32::generate_cpu32_trace_as(ops, form))
            },
        )?);
        // The call tables: the SHA-256 calls' four kinds, each table a unit.
        units.extend(sha256_units(&shared.sha256_ops, pack));
        units.extend(arithmetic_units(
            CallTable::Arith256,
            &shared.arithmetic,
            |rows| &rows.modular,
            (pack, form),
            arith256::try_generate_arith256_trace_as,
        )?);
        units.extend(arithmetic_units(
            CallTable::Arith256Wide,
            &shared.arithmetic,
            |rows| &rows.wide,
            (pack, form),
            arith256_wide::try_generate_arith256_wide_trace_as,
        )?);
        // The bn254 multiplications' steps, each job one cut of the steps
        // (the witness of each call it holds made in it: its ladder, its rows),
        // then their calls; with the tables counting BITWISE's lookups, each
        // job counts its rows' as it makes them.
        let ops = &shared.bn254;
        let starts = Arc::new(bn254_steps::step_starts(ops));
        units.extend(chunked_units(
            family(bn254_steps::NAME),
            starts.last().copied().unwrap_or(0),
            skip.bn254_steps_cut(),
            0,
            false,
            true,
            |start, end| {
                let (ops, starts) = (Arc::clone(ops), Arc::clone(&starts));
                let from_tables = from_tables.clone();
                Box::new(move || {
                    let rows = bn254_steps::step_rows_in(&ops, &starts, start, end)
                        .map_err(Error::Prover)?;
                    if let Some(tables) = &from_tables {
                        let mut plane = bitwise::BitwisePlane::new();
                        for row in &rows {
                            for op in bn254_steps::row_bitwise_ops(row) {
                                plane.bump_n(op, 1);
                            }
                        }
                        tables.add(&plane)?;
                    }
                    let table = bn254_steps::generate_step_rows(&rows, rows_of(end - start), form);
                    Ok(packed_if(pack, table))
                })
            },
        )?);
        units.extend(chunked_units(
            family(bn254::NAME),
            ops.len(),
            BN254_CALL_ROWS,
            0,
            false,
            true,
            |start, end| {
                let ops = Arc::clone(ops);
                let from_tables = from_tables.clone();
                Box::new(move || {
                    let rows = bn254::try_call_rows(&ops[start..end]).map_err(Error::Prover)?;
                    if let Some(tables) = &from_tables {
                        let mut plane = bitwise::BitwisePlane::new();
                        for row in &rows {
                            for op in bn254::row_bitwise_ops(row) {
                                plane.bump_n(op, 1);
                            }
                        }
                        tables.add(&plane)?;
                    }
                    let table = bn254::generate_call_rows(&rows, rows_of(end - start), form);
                    Ok(packed_if(pack, table))
                })
            },
        )?);
        units.extend(arithmetic_units(
            CallTable::Arith256Div,
            &shared.arithmetic,
            |rows| &rows.divide,
            (pack, form),
            arith256_div::try_generate_arith256_div_trace_as,
        )?);
        // Then the field calls' kinds, each job one cut.
        for (field, ops) in Field::ALL.into_iter().zip(&shared.field_calls) {
            units.extend(chunked_units(
                family(fp381::name(field)),
                ops.len(),
                FIELD_CALL_MAX_ROWS,
                0,
                false,
                true,
                |start, end| {
                    let ops = Arc::clone(ops);
                    Box::new(move || {
                        fp381::try_generate_fp381_trace_as(
                            field,
                            &ops[start..end],
                            rows_of(end - start),
                            form,
                        )
                        .map(|table| packed_if(pack, table))
                        .map_err(Error::Prover)
                    })
                },
            )?);
        }

        // The units are the tables the header counted, or the build is refused.
        check_units(
            &units,
            &header.table_counts,
            header.fused_counts,
            header.word_counts,
            &header.call_counts,
        )?;
        if let Some(tables) = &from_tables {
            let adding = [
                family("LT"),
                family("BRANCH"),
                family("BYTEWISE"),
                family(bn254_steps::NAME),
                family(bn254::NAME),
            ];
            let built = units
                .iter()
                .filter(
                    |unit| matches!(unit, Unit::Build { family, .. } if adding.contains(family)),
                )
                .count();
            tables
                .tables
                .store(built, std::sync::atomic::Ordering::Relaxed);
        }
        Ok((units, regen, side))
    }
}

/// The SHA-256 calls' tables as units ([`sha256_call_tables`]' tables, in
/// order): each counted kind's cuts, then the constant table.
fn sha256_units<'a>(
    ops: &std::sync::Arc<Vec<super::super::sha256::Operation>>,
    pack: bool,
) -> Vec<Unit<'a>> {
    use super::super::{sha256, sha256_k, sha256_round, sha256_schedule};
    type GenerateTable = fn(&[sha256::Operation]) -> Table;

    let mut units = Vec::new();
    let kinds: [(&str, usize, usize, GenerateTable); 3] = [
        ("SHA256", sha256::CORE_CALLS_PER_TABLE, 1, sha256::generate),
        (
            "SHA256_ROUND",
            sha256::ROUND_CALLS_PER_TABLE,
            64,
            sha256_round::generate,
        ),
        (
            "SHA256_SCHEDULE",
            sha256::SCHEDULE_CALLS_PER_TABLE,
            48,
            sha256_schedule::generate,
        ),
    ];
    for (name, per, rows_a_call, generate) in kinds {
        for start in (0..ops.len()).step_by(per) {
            let end = (start + per).min(ops.len());
            let ops = std::sync::Arc::clone(ops);
            units.push(Unit::Build {
                family: family(name),
                rows: rows_of(rows_a_call * (end - start)),
                job: Box::new(move || Ok(packed_if(pack, generate(&ops[start..end])))),
            });
        }
    }
    if !ops.is_empty() {
        let n = ops.len();
        units.push(Unit::Build {
            family: family("SHA256_K"),
            rows: sha256_k::NUM_ROWS,
            job: Box::new(move || Ok(packed_if(pack, sha256_k::generate(n)))),
        });
    }
    units
}

/// LT's real rows and ops the finish's LT units built (phase B's rebuilds
/// not counted), for the `p5 LT rows` mark: a measurement.
struct LtRowsBuilt {
    rows: std::sync::atomic::AtomicUsize,
    ops: std::sync::atomic::AtomicUsize,
}

impl LtRowsBuilt {
    fn reset(&self) {
        self.rows.store(0, std::sync::atomic::Ordering::Relaxed);
        self.ops.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn add(&self, rows: usize, ops: usize) {
        self.rows
            .fetch_add(rows, std::sync::atomic::Ordering::Relaxed);
        self.ops
            .fetch_add(ops, std::sync::atomic::Ordering::Relaxed);
    }

    /// The mark: rows, ops and rows an op.
    fn mark(&self) -> String {
        let rows = self.rows.load(std::sync::atomic::Ordering::Relaxed);
        let ops = self.ops.load(std::sync::atomic::Ordering::Relaxed);
        format!(
            "p5 LT rows {rows} of {ops} ops ({:.4} an op),",
            rows as f64 / ops.max(1) as f64
        )
    }
}

static LT_ROWS_BUILT: LtRowsBuilt = LtRowsBuilt {
    rows: std::sync::atomic::AtomicUsize::new(0),
    ops: std::sync::atomic::AtomicUsize::new(0),
};

/// LT's units: a streamed chunk's slot for each chunk the windows handed out,
/// then the list's cuts of `rows` rows. `count`: the finish's own (its rows
/// noted for the `p5 LT rows` mark), not phase B's rebuild.
fn lt_units<'a>(
    lt: &std::sync::Arc<LtLists>,
    rows: usize,
    skip: &StreamSkip,
    pack: bool,
    form: TraceForm,
    from_tables: Option<std::sync::Arc<FromTables>>,
    count: bool,
) -> Result<Vec<Unit<'a>>, Error> {
    chunked_units(
        family("LT"),
        lt.segments().len(),
        rows,
        skip.lt,
        skip.tails,
        true,
        |start, end| {
            let lt = std::sync::Arc::clone(lt);
            let from_tables = from_tables.clone();
            let seed = skip.trace_seed;
            let (merge, count_merge) = (skip.lt_merge, lt_count_merge(skip));
            Box::new(move || {
                // The table and its lookups from one list of rows (a test's
                // fault counts another).
                let rows = with_seed(seed, || lt.rows(start, end, merge));
                if count {
                    LT_ROWS_BUILT.add(rows.len(), end - start);
                }
                if let Some(tables) = &from_tables {
                    let mut plane = bitwise::BitwisePlane::new();
                    let other = (count_merge != merge)
                        .then(|| with_seed(seed, || lt.rows(start, end, count_merge)));
                    count_lt_table_lookups(other.as_deref().unwrap_or(&rows), &mut plane);
                    tables.add(&plane)?;
                }
                Ok(packed_if(pack, lt::lt_trace_of_rows(&rows, form)))
            })
        },
    )
}

/// The rest's families phase B builds again from lists kept for it (D-WHIR-NODISK
/// N3): their tables are dropped after their group's commit, as the streamed
/// chunks are. KECCAK_RND and LT are ≈ 82 % of the rest's packed bytes at 200
/// Mgas, against lists a fraction of that; the other families stay on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RegenFamily {
    KeccakRnd,
    Lt,
}

impl RegenFamily {
    /// Both, in AIR order.
    pub(crate) const ALL: [Self; 2] = [Self::KeccakRnd, Self::Lt];

    /// Its AIRs' name before the index.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::KeccakRnd => "KECCAK_RND",
            Self::Lt => "LT",
        }
    }

    /// The family and the index of a table's AIR name (`KECCAK_RND[3]`, `LT[0]`).
    pub(crate) fn of_air(name: &str) -> Option<(Self, usize)> {
        let (base, index) = name.strip_suffix(']')?.split_once('[')?;
        let family = Self::ALL.into_iter().find(|f| f.name() == base)?;
        Some((family, index.parse().ok()?))
    }
}

/// A table [`RestRegen`] builds again: building it is calling this.
pub(crate) type RegenJob = Box<dyn FnOnce() -> Result<Table, Error> + Send + 'static>;

/// What phase B needs to build KECCAK_RND's and LT's tables again
/// ([`RegenFamily`]): their lists, kept past the finish, and the cut the
/// finish made them with. The jobs are the finish's own, so their tables are
/// the finish's.
pub(crate) struct RestRegen {
    keccak_ops: Option<std::sync::Arc<BlockVec<KeccakOperation>>>,
    lt: Option<std::sync::Arc<LtLists>>,
    skip: StreamSkip,
    lt_rows: usize,
    pack: bool,
    form: TraceForm,
}

impl RestRegen {
    /// `family`'s tables in the family's AIR order: a streamed chunk's slot
    /// (`None`) or the job that builds the table again. The family's list goes
    /// with the jobs: once each has run or been dropped it is freed, and a
    /// second take of the family is refused.
    pub(crate) fn take(&mut self, family: RegenFamily) -> Result<Vec<Option<RegenJob>>, Error> {
        let units: Vec<Unit<'static>> = match family {
            // Its tables are held as their records and never dropped.
            RegenFamily::KeccakRnd if self.skip.card_fill && self.pack => Vec::new(),
            RegenFamily::KeccakRnd => {
                let ops = self
                    .keccak_ops
                    .take()
                    .ok_or_else(|| Error::Prover("KECCAK_RND's ops were taken already".into()))?;
                keccak_rnd_units(&ops, &self.skip, self.pack, self.form)?
            }
            RegenFamily::Lt => {
                let lt = self
                    .lt
                    .take()
                    .ok_or_else(|| Error::Prover("LT's lists were taken already".into()))?;
                lt_units(
                    &lt,
                    self.lt_rows,
                    &self.skip,
                    self.pack,
                    self.form,
                    None,
                    false,
                )?
            }
        };
        Ok(units
            .into_iter()
            .map(|unit| match unit {
                Unit::Streamed { .. } => None,
                Unit::Build { job, .. } => Some(job),
            })
            .collect())
    }
}

fn arithmetic_units<'a, T: Send + Sync + 'a>(
    kind: CallTable,
    rows: &std::sync::Arc<ArithmeticRows>,
    ops: fn(&ArithmeticRows) -> &[T],
    (pack, form): (bool, TraceForm),
    generate: ArithmeticGenerator<T>,
) -> Result<Vec<Unit<'a>>, Error> {
    chunked_units(
        family(kind.name()),
        ops(rows).len(),
        ARITHMETIC_ROWS_PER_TABLE,
        0,
        false,
        true,
        |start, end| {
            let rows = std::sync::Arc::clone(rows);
            Box::new(move || arithmetic_table(&ops(&rows)[start..end], pack, form, generate))
        },
    )
}

/// A family's units from a list held whole ([`chunk_and_generate_skipping`]).
#[allow(clippy::too_many_arguments)]
fn vec_units<'a, T: Send + Sync + 'a>(
    family: usize,
    ops: std::sync::Arc<Vec<T>>,
    max: usize,
    skip: usize,
    tails: bool,
    optional: bool,
    generate: impl Fn(&[T]) -> Table + Send + Sync + 'a,
) -> Result<Vec<Unit<'a>>, Error> {
    let len = ops.len();
    let generate = std::sync::Arc::new(generate);
    chunked_units(family, len, max, skip, tails, optional, |start, end| {
        let ops = std::sync::Arc::clone(&ops);
        let generate = std::sync::Arc::clone(&generate);
        Box::new(move || Ok(generate(&ops[start..end])))
    })
}

/// A list a family's chunks are read from as segments: in blocks, or
/// delta-coded ([`delta::DeltaStream`]).
trait SegmentList<T>: Send + Sync {
    fn list_len(&self) -> usize;
    fn list_segments(&self) -> Segmented<'_, T>;
}

impl<T: Send + Sync> SegmentList<T> for BlockVec<T> {
    fn list_len(&self) -> usize {
        self.len()
    }

    fn list_segments(&self) -> Segmented<'_, T> {
        self.segments()
    }
}

impl<C: delta::Codec> SegmentList<C::Op> for delta::DeltaStream<C> {
    fn list_len(&self) -> usize {
        self.len()
    }

    fn list_segments(&self) -> Segmented<'_, C::Op> {
        self.segments()
    }
}

/// A family's units from a list read as segments ([`chunk_and_generate_segmented`]
/// over them); an empty list makes no table.
fn segmented_units<'a, T: Clone + Send + Sync + 'a, S: SegmentList<T> + 'a>(
    family: usize,
    ops: std::sync::Arc<S>,
    max: usize,
    skip: usize,
    tails: bool,
    generate: impl Fn(&[T]) -> Table + Send + Sync + 'a,
) -> Result<Vec<Unit<'a>>, Error> {
    segmented_units_try(family, ops, max, skip, tails, move |ops: &[T]| {
        Ok(generate(ops))
    })
}

/// [`segmented_units`] whose tables' jobs can fail.
fn segmented_units_try<'a, T: Clone + Send + Sync + 'a, S: SegmentList<T> + 'a>(
    family: usize,
    ops: std::sync::Arc<S>,
    max: usize,
    skip: usize,
    tails: bool,
    generate: impl Fn(&[T]) -> Result<Table, Error> + Send + Sync + 'a,
) -> Result<Vec<Unit<'a>>, Error> {
    let len = ops.list_len();
    let generate = std::sync::Arc::new(generate);
    chunked_units(family, len, max, skip, tails, true, |start, end| {
        let ops = std::sync::Arc::clone(&ops);
        let generate = std::sync::Arc::clone(&generate);
        Box::new(move || generate(&ops.list_segments().range(start, end)))
    })
}

/// KECCAK_RND's units ([`keccak_rnd_chunks`]' tables, as many as
/// [`StreamSkip::cut_padding`] counts, or the whole table wide without
/// chunks): a chunk's round ops are derived from the KECCAK ops that reach it
/// as the chunk is built. With [`StreamSkip::card_fill`] a cut table holds
/// those ops instead (`keccak_rnd::KeccakRndRecords`), for the card to fill.
fn keccak_rnd_units<'a>(
    keccak_ops: &std::sync::Arc<BlockVec<KeccakOperation>>,
    skip: &StreamSkip,
    pack: bool,
    form: TraceForm,
) -> Result<Vec<Unit<'a>>, Error> {
    let f = family("KECCAK_RND");
    let n = keccak_ops.len();
    let rounds = |ops: &[KeccakOperation]| -> Vec<KeccakRoundOperation> {
        ops.iter()
            .map(|op| KeccakRoundOperation {
                timestamp: op.timestamp,
                input: op.input,
                output: op.output,
            })
            .collect()
    };
    let card_fill = skip.card_fill && pack;
    #[cfg(test)]
    let fault = skip.card_fill_fault;
    #[cfg(not(test))]
    let fault = 0;
    // Rows `skip..skip + rows` of the table `ops` make: as records for the
    // card, or built here.
    let build = move |ops: &[KeccakOperation], skip: usize, rows: usize| -> Table {
        let records = card_fill.then(|| {
            keccak_rnd::KeccakRndRecords::new(
                ops.iter().map(|op| multilinear::records::KeccakRndOp {
                    timestamp: op.timestamp,
                    input: op.input,
                }),
                skip + fault,
                rows,
            )
            .into_trace()
        });
        records.flatten().unwrap_or_else(|| {
            packed_if(
                pack,
                keccak_rnd::generate_keccak_rnd_rows_as(&rounds(ops), skip, rows, form),
            )
        })
    };
    if n == 0 {
        return Ok(Vec::new());
    }
    let rows = skip.keccak_rnd_rows;
    let streamed = skip.keccak_rnd;
    let total = (n * 24).next_power_of_two().max(4);
    if rows == 0 {
        let ops = std::sync::Arc::clone(keccak_ops);
        return Ok(vec![Unit::Build {
            family: f,
            rows: total,
            job: Box::new(move || Ok(keccak_rnd::generate_keccak_rnd_trace(&rounds(&ops.whole())))),
        }]);
    }
    if total <= rows {
        if streamed > 0 {
            return Err(Error::Prover(format!(
                "{streamed} KECCAK_RND chunks were streamed but the table is one of {total} rows"
            )));
        }
        let ops = std::sync::Arc::clone(keccak_ops);
        return Ok(vec![Unit::Build {
            family: f,
            rows: total,
            job: Box::new(move || Ok(build(&ops.whole(), 0, total))),
        }]);
    }
    let chunks = skip.cut_padding.tables(n * 24, rows);
    if streamed > chunks {
        return Err(Error::Prover(format!(
            "{streamed} KECCAK_RND chunks were streamed but the run has {chunks}"
        )));
    }
    Ok((0..chunks)
        .map(|c| {
            if c < streamed {
                return Unit::Streamed { family: f };
            }
            let ops = std::sync::Arc::clone(keccak_ops);
            let (first, end) = keccak_rnd_op_range(c, rows, n);
            Unit::Build {
                family: f,
                rows,
                job: Box::new(move || {
                    Ok(build(&ops.range(first, end), c * rows - first * 24, rows))
                }) as Job<'a>,
            }
        })
        .collect())
}

/// The units' tables, family by family, against the header's counts: the same,
/// or an error ([`FinishPlan::emit_all`]'s refusal). HALT and the four fixed
/// tables are one each.
fn check_units(
    units: &[Unit<'_>],
    counts: &crate::TableCounts,
    fused: [usize; 2],
    words: [usize; 7],
    calls: &[[u64; 2]],
) -> Result<(), Error> {
    let mut made = [0usize; FAMILIES.len()];
    for unit in units {
        let (Unit::Build { family, .. } | Unit::Streamed { family }) = unit;
        if let Some(n) = made.get_mut(*family) {
            *n += 1;
        }
    }
    let call_counts: Vec<[u64; 2]> = crate::call_tables::CallTable::ALL
        .into_iter()
        .filter_map(|kind| {
            let &count = made.get(family(kind.name()))?;
            (count > 0).then_some([kind.id(), count as u64])
        })
        .collect();
    if call_counts != calls {
        return Err(Error::Prover(format!(
            "the streamed finish would build the call tables {call_counts:?}, its plan counted {calls:?}"
        )));
    }
    let of = |name: &str| made[family(name)];
    let units_counts = crate::TableCounts {
        cpu: of("CPU"),
        lt: of("LT"),
        memw: of("MEMW"),
        memw_aligned: of("MEMW_A"),
        load: of("LOAD"),
        mul: of("MUL"),
        dvrm: of("DVRM"),
        shift: of("SHIFT"),
        branch: of("BRANCH"),
        memw_register: of("MEMW_R"),
        eq: of("EQ"),
        bytewise: of("BYTEWISE"),
        store: of("STORE"),
        cpu32: of("CPU32"),
        keccak: of("KECCAK"),
        keccak_rnd: of("KECCAK_RND"),
        ecsm: of("ECSM"),
        ecdas: of("ECDAS"),
        hint: of("HINT"),
        copy: of("COPY"),
        blake3: of("BLAKE3"),
        is_wh: of("IS_WH"),
        ecrec: of("ECREC"),
    };
    let fixed = ["BITWISE", "DECODE", "KECCAK_RC", "REGISTER", "HALT"];
    let units_fused = [of("MEM_LOAD"), of("MEM_STORE")];
    let units_words = [
        of("MEM_LOAD8"),
        of("MEM_STORE8"),
        of("MEM_LOADW"),
        of("MEM_STOREW"),
        of("MEM_LOAD2W"),
        of("MEM_STORE2W"),
        of("MEMW_W"),
    ];
    if counts_of(&units_counts) != counts_of(counts)
        || units_fused != fused
        || units_words != words
        || fixed.iter().any(|f| of(f) != 1)
    {
        return Err(Error::Prover(format!(
            "the streamed finish would build {units_counts:?}, {units_fused:?} fused tables and \
             {units_words:?} word tables, its plan counted {counts:?}, {fused:?} and {words:?}"
        )));
    }
    Ok(())
}

impl<'a> FinishPlan<'a> {
    /// Phase 5 streamed: the units ([`Self::units`]) built in waves and handed
    /// to `send` in AIR order, from this thread. A wave is the units in order
    /// up to half the gate's budget of estimated bytes, built in parallel; the
    /// gate holds each table's bytes from before it is built until the packer
    /// places it ([`gate::ByteGate`]), so at most one wave and the tables not
    /// yet placed are in memory. A table is estimated at its family's measured
    /// bytes a row once one of the family has been built, at eight bytes a
    /// cell before. A job's error, or `send`'s, stops the gate and is returned.
    #[cfg(test)]
    pub(super) fn emit_streamed(
        self,
        gate: &gate::ByteGate,
        send: &mut dyn FnMut(Emitted) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let ecdas_form = self.skip.ecdas_form;
        emit_streamed_units_ordered(
            self.units(),
            gate,
            send,
            false,
            &[],
            None,
            None,
            ecdas_form,
            None,
            &[],
        )
    }

    /// [`Self::emit_streamed`], and with `keep` what phase B needs to build
    /// KECCAK_RND's and LT's tables again ([`RestRegen`]); with `slide` the
    /// tables are built as they are admitted instead of in waves
    /// ([`emit_units_sliding`]). With `on_rows`, before any table is built,
    /// each unit's rows in AIR order ([`RowsNote::Stated`]), then each
    /// late family's table's height as its job returns ([`RowsNote::Built`]).
    /// Nothing is stated when the units fail.
    pub(super) fn emit_streamed_keeping(
        self,
        gate: &gate::ByteGate,
        send: &mut dyn FnMut(Emitted) -> Result<(), Error>,
        keep: bool,
        slide: bool,
        on_rows: Option<&mut dyn FnMut(RowsNote)>,
        bitwise_slot: Option<&'a BitwiseSlot>,
    ) -> Result<Option<RestRegen>, Error> {
        // BITWISE is the rest's first table: its position is 0.
        let last = (slide && self.header.bitwise_last).then_some(0);
        let keccak_rnd_first = slide && self.header.keccak_rnd_first;
        let pages_first = slide && self.header.pages_first;
        let late_first = slide && self.skip.late_first;
        let ecdas_form = self.skip.ecdas_form;
        let (units, regen, side) = match self.units_keeping(keep, bitwise_slot) {
            Ok((units, regen, side)) => (Ok(units), regen, side),
            Err(e) => (Err(e), None, None),
        };
        let mut on_rows = on_rows;
        if let (Ok(units), Some(on_rows)) = (&units, on_rows.as_mut()) {
            on_rows(RowsNote::Stated(units_rows(units)));
        }
        let first = match &units {
            Ok(units) => {
                let mut first = Vec::new();
                if keccak_rnd_first {
                    first.extend(positions_of(units, family("KECCAK_RND")));
                }
                if pages_first {
                    first.extend(positions_of(units, family("PAGE")));
                }
                first
            }
            _ => Vec::new(),
        };
        // Under `late_first`, the late families' tables start first.
        let start_first: Vec<usize> = match (&units, late_first) {
            (Ok(units), true) => units
                .iter()
                .enumerate()
                .filter(|(_, u)| matches!(u, Unit::Build { family, .. } if rows_late(*family)))
                .map(|(p, _)| p)
                .collect(),
            _ => Vec::new(),
        };
        emit_streamed_units_ordered(
            units,
            gate,
            send,
            slide,
            &first,
            last,
            side,
            ecdas_form,
            on_rows,
            &start_first,
        )?;
        Ok(regen)
    }
}

/// A unit's rows as the streamed finish states them before any table is
/// built ([`FinishPlan::emit_streamed_keeping`]'s `on_rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnitRows {
    /// A streamed chunk's slot: its table went out with the windows.
    Slot,
    /// A table built at exactly these rows.
    Exact(usize),
    /// A table whose rows are known once it is built ([`rows_late`]): its
    /// height follows as a [`RowsNote::Built`].
    Late,
}

/// What the streamed finish tells a rows sink: every unit's rows in AIR order,
/// once, before any table is built; then each late table's height as its job
/// returns (in the order the jobs return).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RowsNote {
    Stated(Vec<UnitRows>),
    Built { position: usize, rows: usize },
}

/// The families whose generators pad the rows left after deduplicating (or,
/// LT, merging) their ops, so a table's rows are known only once it is
/// built: LT, MUL, DVRM, BRANCH and BYTEWISE.
const LATE_FAMILIES: [&str; 5] = ["LT", "MUL", "DVRM", "BRANCH", "BYTEWISE"];

/// Whether `family`'s rows are known only once its table is built.
pub(super) fn rows_late(family: usize) -> bool {
    FAMILIES
        .get(family)
        .is_some_and(|&(name, _)| LATE_FAMILIES.contains(&name))
}

/// Each unit's rows in AIR order ([`UnitRows`]).
pub(super) fn units_rows(units: &[Unit<'_>]) -> Vec<UnitRows> {
    units
        .iter()
        .map(|unit| match unit {
            Unit::Streamed { .. } => UnitRows::Slot,
            Unit::Build { family, .. } if rows_late(*family) => UnitRows::Late,
            Unit::Build { rows, .. } => UnitRows::Exact(*rows),
        })
        .collect()
}

/// Tables the streamed finish built at other rows than their unit stated
/// exactly, since the process started: the early statement reads the stated
/// rows, so any miss makes it disagree with the final one (and fall back).
static ROWS_MISSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`ROWS_MISSES`]' count.
pub(crate) fn rows_misses() -> usize {
    ROWS_MISSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The table at AIR `position` of `family`, stated at `rows`, was built: a
/// late family's height goes to the rows sink; an exact one's is counted when
/// it differs.
fn note_built(
    position: usize,
    family: usize,
    rows: usize,
    table: &Table,
    on_rows: &mut Option<&mut dyn FnMut(RowsNote)>,
) {
    if rows_late(family) {
        if let Some(on_rows) = on_rows.as_mut() {
            on_rows(RowsNote::Built {
                position,
                rows: table.main_table.height,
            });
        }
    } else {
        note_rows(family, rows, table);
    }
}

/// A table of `family` stated at `rows` was built: counted when its height
/// differs.
fn note_rows(family: usize, rows: usize, table: &Table) {
    if table.main_table.height != rows {
        ROWS_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = FAMILIES.get(family).map_or("?", |&(name, _)| name);
        #[cfg(test)]
        ROWS_MISSED_HERE.with(|m| m.borrow_mut().push((name, rows, table.main_table.height)));
        #[cfg(not(test))]
        let _ = name;
    }
}

#[cfg(test)]
thread_local! {
    /// This thread's misses ([`note_rows`]): family, stated rows, built rows.
    static ROWS_MISSED_HERE: std::cell::RefCell<Vec<(&'static str, usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// This thread's misses since the last call: (family, stated rows, built rows).
#[cfg(test)]
pub(super) fn take_rows_missed_here() -> Vec<(&'static str, usize, usize)> {
    ROWS_MISSED_HERE.with(|m| std::mem::take(&mut *m.borrow_mut()))
}

/// [`FinishPlan::emit_streamed`] over `units`, in waves or sliding (`slide`;
/// a build without the `parallel` feature builds one table at a time either
/// way, so it always takes the waves), sliding with `last` handed on after
/// every other table and `side` run beside the builds ([`Side`]; `last` then
/// starts only once it is due): an error stops the gate, so it reaches every
/// waiter, and is returned.
#[cfg(test)]
fn emit_streamed_units<'a>(
    units: Result<Vec<Unit<'a>>, Error>,
    gate: &gate::ByteGate,
    send: &mut dyn FnMut(Emitted) -> Result<(), Error>,
    slide: bool,
    last: Option<usize>,
    side: Option<Side<'a>>,
) -> Result<(), Error> {
    emit_streamed_units_ordered(
        units,
        gate,
        send,
        slide,
        &[],
        last,
        side,
        ecdas::EcdasForm::Bytes,
        None,
        &[],
    )
}

/// [`emit_streamed_units`], sliding with the positions `first` (ascending)
/// handed on before every other, in their order ([`hand_on_order_first`]).
/// In waves `first` is ignored: AIR order. Each late family's built height
/// goes to `on_rows` ([`note_built`]).
#[allow(clippy::too_many_arguments)]
fn emit_streamed_units_ordered<'a>(
    units: Result<Vec<Unit<'a>>, Error>,
    gate: &gate::ByteGate,
    send: &mut dyn FnMut(Emitted) -> Result<(), Error>,
    slide: bool,
    first: &[usize],
    last: Option<usize>,
    side: Option<Side<'a>>,
    ecdas_form: ecdas::EcdasForm,
    mut on_rows: Option<&mut dyn FnMut(RowsNote)>,
    start_first: &[usize],
) -> Result<(), Error> {
    #[cfg(feature = "parallel")]
    let result = if slide {
        emit_units_sliding(
            units,
            gate,
            send,
            first,
            last,
            side,
            ecdas_form,
            &mut on_rows,
            start_first,
        )
    } else {
        if let Some(side) = side {
            side();
        }
        emit_units(units, gate, send, ecdas_form, &mut on_rows)
    };
    #[cfg(not(feature = "parallel"))]
    let result = {
        let _ = (slide, first, last, start_first);
        if let Some(side) = side {
            side();
        }
        emit_units(units, gate, send, ecdas_form, &mut on_rows)
    };
    if let Err(e) = &result {
        gate.stop(&format!("the finish stopped: {e:?}"));
    }
    result
}

/// A table's bytes before it is built: its family's measured bytes a row once
/// one of the family has been built, eight bytes a cell before (ECDAS at the
/// columns of the form it is built in).
struct Estimates {
    per_row: [Option<f64>; FAMILIES.len()],
    ecdas_columns: usize,
}

impl Estimates {
    fn new(ecdas_form: ecdas::EcdasForm) -> Self {
        Self {
            per_row: [None; FAMILIES.len()],
            ecdas_columns: ecdas_form.num_columns(),
        }
    }

    /// The columns a table of `family` is estimated at before one is built.
    fn columns(&self, family: usize) -> usize {
        if family == self::family("ECDAS") {
            return self.ecdas_columns;
        }
        FAMILIES.get(family).map_or(1, |&(_, columns)| columns)
    }

    fn of(&self, family: usize, rows: usize) -> usize {
        let wide = self.columns(family) * 8;
        let a_row = self
            .per_row
            .get(family)
            .copied()
            .flatten()
            .unwrap_or(wide as f64);
        (a_row * rows as f64).ceil() as usize
    }

    /// `table` of `family` was built at `bytes`.
    fn learn(&mut self, family: usize, table: &Table, bytes: usize) {
        if table.main_table.height > 0
            && let Some(slot) = self.per_row.get_mut(family)
        {
            *slot = Some(bytes as f64 / table.main_table.height as f64);
        }
    }
}

/// [`emit_streamed_units`]' loop in waves.
fn emit_units(
    units: Result<Vec<Unit<'_>>, Error>,
    gate: &gate::ByteGate,
    send: &mut dyn FnMut(Emitted) -> Result<(), Error>,
    ecdas_form: ecdas::EcdasForm,
    on_rows: &mut Option<&mut dyn FnMut(RowsNote)>,
) -> Result<(), Error> {
    let wave_bytes = (gate.budget() / 2).max(1);
    let mut estimates = Estimates::new(ecdas_form);
    let mut units = units?.into_iter().enumerate().peekable();
    let mut next_table = 0usize;
    while units.peek().is_some() {
        // The wave: units in order until one does not fit; its first table
        // waits for its bytes (the lowest not yet placed always goes).
        let mut wave: Vec<WaveSlot<'_>> = Vec::new();
        let mut bytes = 0usize;
        let mut tables = 0usize;
        while let Some((_, unit)) = units.peek() {
            if let Unit::Build { family, rows, .. } = unit {
                let est = estimates.of(*family, *rows);
                if tables == 0 {
                    gate.acquire(next_table, est)?;
                } else if bytes.saturating_add(est) > wave_bytes
                    || !gate.try_acquire(next_table, est)?
                {
                    break;
                }
                bytes = bytes.saturating_add(est);
                tables += 1;
            }
            let Some((position, unit)) = units.next() else {
                break;
            };
            match unit {
                Unit::Streamed { .. } => wave.push((position, None)),
                Unit::Build { family, rows, job } => {
                    wave.push((position, Some((next_table, family, rows, job))));
                    next_table += 1;
                }
            }
        }
        // Built in parallel; no worker waits on the gate or on `send`.
        let (slots, jobs): (Vec<_>, Vec<_>) = wave
            .into_iter()
            .map(|(position, build)| match build {
                Some((table, family, rows, job)) => {
                    ((position, Some((table, family, rows))), Some(job))
                }
                None => ((position, None), None),
            })
            .unzip();
        let jobs: Vec<Job<'_>> = jobs.into_iter().flatten().collect();
        #[cfg(feature = "parallel")]
        let built: Vec<Result<Table, Error>> = jobs.into_par_iter().map(|job| job()).collect();
        #[cfg(not(feature = "parallel"))]
        let built: Vec<Result<Table, Error>> = jobs.into_iter().map(|job| job()).collect();
        let mut built = built.into_iter();
        for (position, build) in slots {
            let table = match build {
                None => None,
                Some((number, family, rows)) => {
                    let table = built.next().ok_or_else(|| {
                        Error::Prover("the streamed finish lost a table of its wave".into())
                    })??;
                    note_built(position, family, rows, &table, on_rows);
                    let bytes = table_bytes(&table);
                    gate.resize(number, bytes);
                    estimates.learn(family, &table, bytes);
                    Some(table)
                }
            };
            send(Emitted { position, table })?;
        }
        build_stamps::mark("p5 wave");
    }
    build_stamps::mark("p5 end");
    Ok(())
}

/// A table built on the pool: its AIR position, its number among the rest's
/// tables, its family, its stated rows, the bytes it was estimated at, the
/// table or its error, and the seconds its job took.
#[cfg(feature = "parallel")]
type Built = (usize, usize, usize, usize, usize, Result<Table, Error>, f64);

/// A family's tables built by [`emit_units_sliding`], for the build's marks:
/// how many, when the first started and the last was built (seconds since the
/// marks' start), their jobs' seconds summed, the longest job's seconds and
/// their bytes.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Default)]
struct FamilyBuild {
    tables: usize,
    first_started: Option<f64>,
    last_built: f64,
    busy: f64,
    longest: f64,
    bytes: usize,
}

/// Build each table when its estimated bytes fit the gate, and hand completed tables on in AIR
/// order. The lowest unplaced table must be admitted for progress. The build cap limits concurrent
/// allocations while the larger budget can retain ready tables for packing. A panicking job ends
/// the stream with an error.
///
/// `last` is handed on after the other tables, using [`hand_on_order_first`] for gate order. It can
/// build early if admitted, or wait until due when built on the separate `side` thread.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn emit_units_sliding<'a>(
    units: Result<Vec<Unit<'a>>, Error>,
    gate: &gate::ByteGate,
    send: &mut dyn FnMut(Emitted) -> Result<(), Error>,
    first: &[usize],
    last: Option<usize>,
    side: Option<Side<'a>>,
    ecdas_form: ecdas::EcdasForm,
    on_rows: &mut Option<&mut dyn FnMut(RowsNote)>,
    start_first: &[usize],
) -> Result<(), Error> {
    let units = units?;
    let last_waits = side.is_some();
    std::thread::scope(|threads| {
        if let Some(side) = side {
            // A side that panics drops what it would have sent: its reader
            // fails instead of waiting.
            threads.spawn(move || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(side));
            });
        }
        slide_units(
            units,
            gate,
            send,
            first,
            last,
            last_waits,
            ecdas_form,
            on_rows,
            start_first,
        )
    })
}

/// [`emit_units_sliding`]'s loop.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn slide_units(
    units: Vec<Unit<'_>>,
    gate: &gate::ByteGate,
    send: &mut dyn FnMut(Emitted) -> Result<(), Error>,
    first: &[usize],
    last: Option<usize>,
    last_waits: bool,
    ecdas_form: ecdas::EcdasForm,
    on_rows: &mut Option<&mut dyn FnMut(RowsNote)>,
    start_first: &[usize],
) -> Result<(), Error> {
    let total = units.len();
    let mut estimates = Estimates::new(ecdas_form);
    // Built, not yet handed on, by AIR position (`Some(None)`: a streamed
    // chunk's slot).
    let mut ready: Vec<Option<Option<Table>>> = (0..total).map(|_| None).collect();
    // The positions in the order they are handed on: AIR order, but `first`
    // before every other and `last` after every other
    // ([`hand_on_order_first`]).
    let order = hand_on_order_first(total, first, last);
    // Each table's number at the gate: its place among the tables in that
    // order, the order the packer places and releases them in.
    let mut numbers = vec![0usize; total];
    let mut placed = 0usize;
    for &position in &order {
        if let Some(Unit::Build { .. }) = units.get(position) {
            numbers[position] = placed;
            placed += 1;
        }
    }
    let (tx, rx) = std::sync::mpsc::channel::<Built>();
    let (mut sent, mut building) = (0usize, 0usize);
    // The estimated bytes of the tables building now.
    let mut building_bytes = 0usize;
    // Started in the order they are handed on, but `last` first (it still
    // starts first when the gate admits it), then `start_first` (the same
    // way): without `first`, AIR order.
    let mut early_start = vec![false; total];
    for &p in start_first {
        if let Some(e) = early_start.get_mut(p) {
            *e = Some(p) != last;
        }
    }
    let mut slots: Vec<Option<Unit<'_>>> = units.into_iter().map(Some).collect();
    let mut units: std::collections::VecDeque<(usize, Unit<'_>)> = last
        .into_iter()
        .chain(order.iter().copied().filter(|&p| early_start[p]))
        .chain(
            order
                .iter()
                .copied()
                .filter(|&p| Some(p) != last && !early_start[p]),
        )
        .filter_map(|p| Some((p, slots.get_mut(p)?.take()?)))
        .collect();
    // `last`'s table (and a table started first) when the gate did not admit
    // it as it came: the tables after it start meanwhile, and it is tried
    // again before them, and goes once it is due.
    let mut aside: Vec<(usize, Unit<'_>)> = Vec::new();
    let mut families = [FamilyBuild::default(); FAMILIES.len()];
    rayon::in_place_scope_fifo(|scope| {
        loop {
            while let Some(&due) = order.get(sent) {
                let Some(table) = ready.get_mut(due).and_then(Option::take) else {
                    break;
                };
                send(Emitted {
                    position: due,
                    table,
                })?;
                sent += 1;
            }
            if sent == total {
                break;
            }
            // Start every table the gate admits, in order.
            let mut waiting = false;
            for unit in aside.drain(..).rev() {
                units.push_front(unit);
            }
            while let Some((position, unit)) = units.front() {
                // Started only once it is due ([`Side`]).
                if last_waits && Some(*position) == last && order.get(sent) != Some(position) {
                    aside.extend(units.pop_front());
                    continue;
                }
                let mut est_now = 0usize;
                if let Unit::Build { family, rows, .. } = unit {
                    let est = estimates.of(*family, *rows);
                    if building == 0 && order.get(sent) == Some(position) {
                        gate.acquire(numbers[*position], est)?;
                    } else if (building > 0 && building_bytes.saturating_add(est) > gate.build())
                        || !gate.try_acquire(numbers[*position], est)?
                    {
                        waiting = true;
                        if Some(*position) == last || early_start[*position] {
                            aside.extend(units.pop_front());
                            continue;
                        }
                        break;
                    }
                    est_now = est;
                }
                let Some((position, unit)) = units.pop_front() else {
                    break;
                };
                match unit {
                    Unit::Streamed { .. } => ready[position] = Some(None),
                    Unit::Build { family, rows, job } => {
                        if let Some(f) = families.get_mut(family)
                            && f.first_started.is_none()
                        {
                            f.first_started = build_stamps::since_start();
                        }
                        let (tx, number) = (tx.clone(), numbers[position]);
                        scope.spawn_fifo(move |_| {
                            let t = std::time::Instant::now();
                            let table = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
                                .unwrap_or_else(|_| {
                                    Err(Error::Prover(format!(
                                        "the rest's table {number} panicked while building"
                                    )))
                                });
                            let secs = t.elapsed().as_secs_f64();
                            let _ = tx.send((position, number, family, rows, est_now, table, secs));
                        });
                        building += 1;
                        building_bytes = building_bytes.saturating_add(est_now);
                        gate.note_building(building_bytes);
                    }
                }
            }
            if order.get(sent).is_some_and(|&due| ready[due].is_some()) || building == 0 {
                continue;
            }
            let built = if waiting {
                match rx.recv_timeout(std::time::Duration::from_millis(5)) {
                    Ok(built) => built,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(Error::Prover("the rest's builders stopped".into()));
                    }
                }
            } else {
                rx.recv()
                    .map_err(|_| Error::Prover("the rest's builders stopped".into()))?
            };
            let (position, number, family, rows, est, table, secs) = built;
            building -= 1;
            building_bytes = building_bytes.saturating_sub(est);
            let table = table?;
            note_built(position, family, rows, &table, on_rows);
            let bytes = table_bytes(&table);
            gate.resize(number, bytes);
            estimates.learn(family, &table, bytes);
            if let Some(f) = families.get_mut(family) {
                f.tables += 1;
                f.last_built = build_stamps::since_start().unwrap_or(0.0);
                f.busy += secs;
                f.longest = f.longest.max(secs);
                f.bytes += bytes;
            }
            ready[position] = Some(Some(table));
        }
        // Each family's span, its jobs' seconds summed (threads busy) and its
        // bytes: a measurement.
        for (f, &(name, _)) in families.iter().zip(&FAMILIES) {
            if let Some(first) = f.first_started {
                build_stamps::mark(&format!(
                    "p5 {name} {} built {first:.2}-{:.2} busy {:.2}s {:.2}GiB,",
                    f.tables,
                    f.last_built,
                    f.busy,
                    f.bytes as f64 / (1u64 << 30) as f64
                ));
            }
        }
        // Each family's longest table, the one-thread job that bounds when
        // the family can end: a measurement.
        let longest: Vec<String> = families
            .iter()
            .zip(&FAMILIES)
            .filter(|(f, _)| f.first_started.is_some())
            .map(|(f, &(name, _))| format!("{name} {:.3}s", f.longest))
            .collect();
        build_stamps::mark(&format!("p5 longest table a family: {}", longest.join(" ")));
        build_stamps::mark(&LT_ROWS_BUILT.mark());
        build_stamps::mark("p5 end");
        Ok(())
    })
}

/// [`hand_on_order_first`] without `first`: AIR order, `last` after every
/// other.
#[cfg(test)]
pub(crate) fn hand_on_order(total: usize, last: Option<usize>) -> Vec<usize> {
    hand_on_order_first(total, &[], last)
}

/// The order the sliding finish hands the rest's `total` positions on in:
/// the positions `first` (KECCAK_RND's, when the finish hands them on first:
/// [`StreamSkip::keccak_rnd_first`]) in their order, then AIR order without
/// `first` and `last`, then `last` (BITWISE's, when the finish counts it
/// beside the rest's builds and hands it on last: [`StreamSkip::bitwise_last`]).
/// Positions past `total`, repeats, and `last` are dropped from `first`, so
/// the order is always a permutation of `0..total`.
pub(crate) fn hand_on_order_first(
    total: usize,
    first: &[usize],
    last: Option<usize>,
) -> Vec<usize> {
    let last = last.filter(|&p| p < total);
    let mut early = vec![false; total];
    let mut order = Vec::with_capacity(total);
    for &p in first {
        if Some(p) != last
            && let Some(seen) = early.get_mut(p)
            && !*seen
        {
            *seen = true;
            order.push(p);
        }
    }
    order.extend((0..total).filter(|&p| early.get(p) == Some(&false) && Some(p) != last));
    order.extend(last);
    order
}

/// The positions of `units` of `family` ([`FAMILIES`]), ascending.
fn positions_of(units: &[Unit<'_>], family: usize) -> Vec<usize> {
    units
        .iter()
        .enumerate()
        .filter(|(_, unit)| match unit {
            Unit::Streamed { family: f } | Unit::Build { family: f, .. } => *f == family,
        })
        .map(|(p, _)| p)
        .collect()
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod stream_tests;

// The range layout still uses the ordinary table order. These slots carry
// only their shapes until the coordinator's global finish supplies the rows.
fn fixed_shape(width: usize, rows: usize) -> Table {
    let mut table = Table::new_main(Vec::new(), width, 1);
    table.main_table.height = rows;
    table
}

fn finished_register_rows(
    ops: &[RegRow],
    registers: register::RegisterFormat,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    if registers == register::RegisterFormat::InRow {
        super::super::register_residual::generate_residual_trace_segments_as(&[ops], form)
    } else {
        memw_register::generate_memw_register_trace_from_rows_as(ops, form)
    }
}

fn register_for_finish(
    skip: StreamSkip,
    pack: bool,
    state: &FinalRegisterStateMap,
    init: &[u32],
) -> Table {
    let format = skip.register_format;
    if skip.range_prefix {
        let width = match format {
            register::RegisterFormat::Tokens32 => register::cols::NUM_COLUMNS,
            register::RegisterFormat::InRow => register::inrow::cols::NUM_COLUMNS,
        };
        fixed_shape(width, register_rows(format))
    } else {
        packed_if(pack, register_trace(format, state, init))
    }
}

fn halt_for_finish(skip: StreamSkip, pack: bool, timestamp: u64, next_pc: u64) -> Table {
    if skip.range_prefix {
        fixed_shape(halt::cols::NUM_COLUMNS, 1)
    } else {
        packed_if(pack, halt::generate_halt_trace(timestamp, next_pc))
    }
}

/// The rows [`register_trace`] builds REGISTER's table at under `format`.
fn register_rows(format: super::super::register::RegisterFormat) -> usize {
    match format {
        super::super::register::RegisterFormat::Tokens32 => {
            register::NUM_REGISTER_ADDRESSES.next_power_of_two()
        }
        super::super::register::RegisterFormat::InRow => register::inrow::NUM_ROWS,
    }
}

/// REGISTER's trace in the run's register format: a word a row (today's), or
/// a register a row under [`RegisterFormat::InRow`], its final timestamps the
/// final state's and its final file the one the word rows would carry.
///
/// [`RegisterFormat::InRow`]: super::super::register::RegisterFormat::InRow
fn register_trace(
    format: super::super::register::RegisterFormat,
    final_state: &register::FinalRegisterStateMap,
    init: &[u32],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    match format {
        super::super::register::RegisterFormat::Tokens32 => {
            register::generate_register_trace(final_state, init)
        }
        super::super::register::RegisterFormat::InRow => {
            let fini = register::fini_from_final_state(final_state, init);
            register::inrow::generate_trace(init, &fini, &|reg| {
                final_state
                    .get(&register::register_base_address(reg as u8))
                    .map(|state| state.timestamp)
            })
        }
    }
}

#[cfg(test)]
mod page_direct_tests {
    use super::page_direct_from;

    /// PAGE is written packed by default; `0` is the rollback, and nothing
    /// else turns it off.
    #[test]
    fn page_direct_is_on_by_default_and_0_rolls_it_back() {
        assert!(page_direct_from(None));
        assert!(page_direct_from(Some("1")));
        assert!(page_direct_from(Some(" 1 ")));
        assert!(!page_direct_from(Some("0")));
        assert!(!page_direct_from(Some(" 0")));
    }
}
