//! Count the production word-memory layout without materializing trace columns.

use super::*;
use crate::block_whir::{BLOCK_WINDOW_LOG2, BlockOptions, block_page_tables};
use crate::call_tables::CallTable;
use executor::fp381::Field;
use executor::vm::fast::FastExecutor;
use std::collections::BTreeMap;

/// One table's dimensions before commitment grouping.
#[derive(Debug)]
pub struct TableShape {
    pub name: String,
    pub rows: usize,
    pub padded_rows: usize,
    /// The maximum number of operations per chunk, where applicable.
    pub chunk_rows: usize,
    pub main: usize,
    pub aux: usize,
    pub lookups: usize,
    pub constraints: usize,
    pub group: usize,
}

#[derive(Debug)]
pub struct EstimateLayout {
    pub cycles: usize,
    pub tables: Vec<TableShape>,
    pub calls: BTreeMap<u64, usize>,
    pub groups: usize,
}

#[derive(Default)]
struct Heights(BTreeMap<String, Vec<(usize, usize, usize)>>);

impl Heights {
    fn fixed(&mut self, name: impl Into<String>, rows: usize) {
        self.0
            .entry(name.into())
            .or_default()
            .push((rows, rows, rows));
    }

    fn chunks(&mut self, name: &str, rows: usize, cap: usize) -> usize {
        self.sized(name, rows, cap, |_, n| n)
    }

    fn sized(
        &mut self,
        name: &str,
        rows: usize,
        cap: usize,
        mut count: impl FnMut(usize, usize) -> usize,
    ) -> usize {
        let tables = self.0.entry(name.to_string()).or_default();
        for start in (0..rows).step_by(cap) {
            let n = count(start, (rows - start).min(cap));
            tables.push((n, n.next_power_of_two().max(4), cap));
        }
        tables.len()
    }

    fn cut(&mut self, name: &str, rows: usize, cap: usize) -> usize {
        let count = self.chunks(name, rows, cap);
        if count > 1 {
            for (_, padded, _) in self.0.get_mut(name).unwrap() {
                *padded = cap;
            }
        }
        count
    }

    fn call(
        &mut self,
        kind: CallTable,
        calls: usize,
        per_call: usize,
        calls_per_chunk: usize,
    ) -> usize {
        let count = self.sized(kind.name(), calls, calls_per_chunk, |_, n| n * per_call);
        for (_, _, cap) in self.0.get_mut(kind.name()).unwrap() {
            *cap *= per_call;
        }
        count
    }

    fn lookup(&self, name: &str) -> Result<(usize, usize, usize), Error> {
        let (base, index) = match name.strip_suffix(']').and_then(|n| n.rsplit_once('[')) {
            Some((base, index)) => (base, index.parse::<usize>().unwrap()),
            None => (name, 0),
        };
        self.0
            .get(base)
            .and_then(|heights| heights.get(index))
            .copied()
            .ok_or_else(|| Error::Prover(format!("missing estimate height for {name}")))
    }
}

fn dedup_tables<T: Clone>(
    heights: &mut Heights,
    name: &str,
    ops: &Segmented<'_, T>,
    cap: usize,
    count: impl Fn(&[T]) -> usize,
) -> usize {
    heights.sized(name, ops.len(), cap, |start, n| {
        count(&ops.range(start, start + n))
    })
}

/// Traverse the same decoded operations, register stamps and memory stamps
/// as the prover. Keep only one window of the walk's records at a time,
/// except for the compact ALU lists whose chunking precedes deduplication.
pub fn estimate_layout(program: &Elf, input: Vec<u8>) -> Result<EstimateLayout, Error> {
    Ok(count_layout(program, input, false)?.0)
}

/// The statement a prove of `program` on `input` makes, by [`estimate_layout`]'s count: the program
/// is run and its tables counted and grouped by the prover's slot plan, nothing is committed.
#[cfg_attr(
    not(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    )),
    allow(dead_code)
)]
pub(crate) fn counted_statement(
    program: &Elf,
    input: Vec<u8>,
) -> Result<crate::block_whir::OwnedBlockStatement, Error> {
    Ok(counted_block(program, input)?.1)
}

/// [`counted_statement`] with the count's own table (cycles, rows, calls).
#[cfg_attr(
    not(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    )),
    allow(dead_code)
)]
pub(crate) fn counted_block(
    program: &Elf,
    input: Vec<u8>,
) -> Result<(EstimateLayout, crate::block_whir::OwnedBlockStatement), Error> {
    count_layout(program, input, crate::block_whir::ROUTE2_SLOT_GROUPS)
}

/// [`estimate_layout`]'s count with the tables grouped by the slot plan (`slots`) or in order.
fn count_layout(
    program: &Elf,
    input: Vec<u8>,
    slots: bool,
) -> Result<(EstimateLayout, crate::block_whir::OwnedBlockStatement), Error> {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let options = BlockOptions::production();
    let max = &options.max_rows;
    let instructions =
        decode::instructions_from_elf(program).map_err(|e| Error::Execution(format!("{e}")))?;
    let decode = DecodeTable::from_instructions(&instructions);
    let image = build_initial_image_by_runs(program, &input);
    let mut memory = MemoryState::from_pages(&image);
    memory.lean = true;
    let mut registers = RegisterState::from_init(&register::register_init_from_entry_point(
        program.entry_point,
    ));
    let caps = word_walk::word_max_rows(max);
    let mut streamed = Vec::new();
    let mut emitted = [0; 5 + StreamTable::WORDS.len()];
    let mut calls = BTreeMap::new();
    let mut cycles = 0;
    let mut cpu = Vec::new();
    let mut sizes = WalkSizes::default();
    let mut routed = RoutedBlocks::new(max);
    let mut lt_walk = blocks::BlockVec::new(max.lt);
    let mut word_rows = [0; word_walk::WORD_ROW_LISTS];
    let mut arithmetic = [0; 4];
    let mut fields = [0; Field::ALL.len()];
    // The bn254 multiplications and their steps.
    let mut bn254 = [0usize; 2];
    let (mut register_rows, mut cpu32_rows, mut shift_rows) = (0, 0, 0);
    let (mut keccak, mut ecrec, mut ecdas, mut sha256) = (0, 0, 0, 0);
    // The JUMPDEST analyses' rows.
    let mut jumpdest = 0usize;
    // The BLAKE2b calls and their rounds.
    let mut blake2b = [0usize; 2];

    // Execution and counting are independent once a batch of execution logs
    // exists. Bound the queue so even large guests keep only a few batches.
    let public_output = std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        let (recycled, reuse) = std::sync::mpsc::sync_channel(1);
        let vm_input = input.clone();
        let executor = scope.spawn(move || {
            let execution =
                |e: executor::vm::execution::ExecutorError| Error::Execution(e.to_string());
            let mut vm = FastExecutor::new(program, vm_input).map_err(execution)?;
            loop {
                if let Ok(logs) = reuse.try_recv() {
                    vm.recycle(logs);
                }
                let Some(logs) = vm.resume_owned(1 << 16).map_err(execution)? else {
                    break;
                };
                if send.send((logs, vm.pc() == 0)).is_err() {
                    break;
                }
            }
            Ok::<_, Error>(vm.memory().public_output_bytes().to_vec())
        });
        for (logs, halted) in receive {
            cpu.clear();
            collect_cpu_ops_into(&logs, &decode, cycles, &mut cpu)?;
            let mut walk = WalkOutputs::for_walk_sized(logs.len(), false, &sizes, true);
            walk_cpu_ops::<true, true>(
                &cpu,
                &decode,
                &mut memory,
                &mut registers,
                &mut walk,
                false,
                ecrec::EcrecDefer::default(),
                None,
            )?;
            if memory.is_missing() {
                return Err(Error::Prover(
                    "the estimate's walk is missing memory state".into(),
                ));
            }
            let mut router = CpuRouter::default();
            for op in &cpu {
                let op = decode.op(op);
                if op.decode.fields.ecall {
                    *calls.entry(op.rv1).or_default() += 1;
                }
                router.push(op);
            }
            cycles += logs.len();
            sizes = WalkSizes::of(&walk, logs.len());
            let segments = router.finish::<false>(&walk.cpu32_ops);
            routed.append(segments);
            lt_walk.extend(walk.lt_ops);
            register_rows += walk.memw.register_rows.len();
            cpu32_rows += walk.cpu32_ops.len();
            shift_rows += walk.shift_ops.len();
            keccak += walk.keccak_ops.len();
            ecrec += walk.ecrec_ops.len();
            ecdas += walk.ecdas_ops.len();
            sha256 += walk.word_rows.sha256.len();
            blake2b[0] += walk.word_rows.blake2b.len();
            blake2b[1] += crate::tables::blake2b::round_count(&walk.word_rows.blake2b) as usize;
            jumpdest += walk
                .word_rows
                .jumpdest
                .iter()
                .map(super::super::jumpdest::JumpdestOperation::rows)
                .sum::<usize>();
            for (total, n) in word_rows.iter_mut().zip(walk.word_access_counts) {
                *total += n;
            }
            word_rows[6] += walk.word_rows.memw.len();
            word_rows[7] += walk.word_rows.copy.len();
            let arith = walk.word_rows.arithmetic;
            for (total, n) in arithmetic.iter_mut().zip([
                arith.modular.len(),
                arith.wide.len(),
                arith.divide.len(),
                arith.bswap.len(),
            ]) {
                *total += n;
            }
            for (field, count) in Field::ALL.into_iter().zip(walk.field_call_counts) {
                fields[field.index()] += count;
                // Each field call reads X and Y and writes one result.
                word_rows[6] += count * 3 * field.words() * field.components();
            }
            // Each bn254 call reads P's eight words and K's four and writes
            // the result's eight.
            word_rows[6] += 20 * walk.bn254_counts[0];
            bn254[0] += walk.bn254_counts[0];
            bn254[1] += walk.bn254_counts[1];
            if cycles.is_multiple_of(1 << BLOCK_WINDOW_LOG2) && !halted {
                let counts = [
                    (StreamTable::Cpu, cycles / max.cpu),
                    (StreamTable::MemwRegister, register_rows / max.memw_register),
                    (StreamTable::Lt, lt_walk.len() / max.lt),
                    (StreamTable::Shift, shift_rows / max.shift),
                    (
                        StreamTable::KeccakRnd,
                        24 * keccak / (1 << options.keccak_rnd_rows_log2),
                    ),
                ];
                let words = StreamTable::WORDS
                    .into_iter()
                    .enumerate()
                    .map(|(i, family)| (family, word_rows[i] / caps[i]));
                for ((family, chunks), previous) in
                    counts.into_iter().chain(words).zip(&mut emitted)
                {
                    streamed.extend((*previous..chunks).map(|i| (family, i)));
                    *previous = chunks;
                }
            }
            let _ = recycled.try_send(logs);
        }
        executor
            .join()
            .map_err(|_| Error::Execution("the estimate's executor panicked".into()))?
    })?;

    let mut halt = MemwBuckets::with_register_capacity(0);
    halt.extend_ops(collect_halt_ops(&mut registers));
    halt.refusal()?;
    register_rows += halt.register_rows.len();
    let pages = page_configs_hoisted(&image, &memory, &input);
    drop(memory);
    let mut heights = Heights::default();
    heights.fixed("BITWISE", bitwise::NUM_ROWS);
    let decode_rows = decode.padding_row() + 1;
    heights.0.insert(
        "DECODE".into(),
        vec![(
            decode_rows,
            decode_rows.next_power_of_two().max(2),
            usize::MAX,
        )],
    );
    heights.fixed("KECCAK_RC", super::super::keccak_rc::NUM_ROWS);
    heights.fixed("REGISTER", register::inrow::NUM_ROWS);
    heights.fixed("HALT", 1);
    for page in block_page_tables(&pages, &format)? {
        heights.fixed(page.name(), page.rows());
    }
    let lt = lt_walk
        .chain(routed.lt_dvrm_filter)
        .chain(routed.lt_dvrm_cpu32);
    let mul = routed
        .mul_filter
        .chain(routed.mul_cpu32)
        .chain(routed.mul_dvrm_filter)
        .chain(routed.mul_dvrm_cpu32);
    let dvrm = routed.dvrm_filter.chain(routed.dvrm_cpu32);
    let table_counts = crate::TableCounts {
        cpu: heights.chunks("CPU", cycles, max.cpu),
        lt: dedup_tables(&mut heights, "LT", &lt.segments(), max.lt, |ops| {
            dedup_rows(ops).len()
        }),
        shift: heights.chunks("SHIFT", shift_rows + routed.shift_cpu32.len(), max.shift),
        mul: dedup_tables(&mut heights, "MUL", &mul.segments(), max.mul, |ops| {
            mul::dedup_mul_rows(ops).len()
        }),
        dvrm: dedup_tables(&mut heights, "DVRM", &dvrm.segments(), max.dvrm, |ops| {
            dvrm::dedup_dvrm_rows(ops).len()
        }),
        branch: dedup_tables(
            &mut heights,
            "BRANCH",
            &Segmented {
                parts: vec![Part::Compact(&routed.branch_ops)],
            },
            max.branch,
            |ops| dedup_rows(ops).len(),
        ),
        eq: heights.chunks("EQ", routed.eq_ops.len(), max.eq),
        bytewise: dedup_tables(
            &mut heights,
            "BYTEWISE",
            &Segmented {
                parts: vec![Part::Compact(&routed.bytewise_ops)],
            },
            max.bytewise,
            |ops| dedup_rows(ops).len(),
        ),
        memw_register: if register_rows == 0 {
            heights.sized("MEMW_R", 1, max.memw_register, |_, _| 0)
        } else {
            heights.chunks("MEMW_R", register_rows, max.memw_register)
        },
        cpu32: heights.chunks("CPU32", cpu32_rows, max.cpu32),
        copy: heights.cut("COPY_W", word_rows[7], 1 << options.copy_rows_log2),
        keccak: heights.cut("KECCAK_W", keccak, 1 << options.keccak_rows_log2),
        keccak_rnd: heights.cut("KECCAK_RND", 24 * keccak, 1 << options.keccak_rnd_rows_log2),
        ecrec: heights.chunks("ECREC_W", ecrec, usize::MAX),
        ecdas: heights.cut("ECDAS", ecdas, 1 << options.ecdas_rows_log2),
        memw: 0,
        memw_aligned: 0,
        load: 0,
        store: 0,
        ecsm: 0,
        hint: 0,
        blake3: 0,
        is_wh: 0,
    };
    let words = std::array::from_fn(|i| {
        heights.chunks(
            super::super::word_cpu::WORD_TABLES[i],
            word_rows[i],
            caps[i],
        )
    });
    let mut call_counts = Vec::new();
    let mut call_table = |kind: CallTable, n, per_call, cap| {
        let count = heights.call(kind, n, per_call, cap);
        if count != 0 {
            call_counts.push((kind, count));
        }
    };
    use super::super::sha256::{
        CORE_CALLS_PER_TABLE, ROUND_CALLS_PER_TABLE, SCHEDULE_CALLS_PER_TABLE,
    };
    use crate::call_tables::{ARITHMETIC_ROWS_PER_TABLE, FIELD_CALL_MAX_ROWS};
    call_table(CallTable::Sha256, sha256, 1, CORE_CALLS_PER_TABLE);
    call_table(CallTable::Sha256Round, sha256, 64, ROUND_CALLS_PER_TABLE);
    call_table(
        CallTable::Sha256Schedule,
        sha256,
        48,
        SCHEDULE_CALLS_PER_TABLE,
    );
    call_table(CallTable::Sha256K, usize::from(sha256 > 0), 64, 1);
    for (kind, n) in [
        CallTable::Arith256,
        CallTable::Arith256Wide,
        CallTable::Arith256Div,
        CallTable::Bswap64,
    ]
    .into_iter()
    .zip(arithmetic)
    {
        call_table(kind, n, 1, ARITHMETIC_ROWS_PER_TABLE);
    }
    for (field, n) in Field::ALL.into_iter().zip(fields) {
        call_table(CallTable::of_field(field), n, 1, FIELD_CALL_MAX_ROWS);
    }
    call_table(
        CallTable::Bn254Steps,
        bn254[1],
        1,
        crate::call_tables::BN254_STEPS_CUT,
    );
    call_table(
        CallTable::Bn254,
        bn254[0],
        1,
        crate::call_tables::BN254_CALL_ROWS,
    );
    call_table(
        CallTable::Blake2b,
        blake2b[0],
        1,
        crate::tables::blake2b::CALL_CUT_ROWS,
    );
    call_table(
        CallTable::Blake2bRound,
        blake2b[1],
        1,
        crate::tables::blake2b::ROUND_CUT_ROWS,
    );
    call_table(
        CallTable::Jumpdest,
        jumpdest,
        1,
        crate::call_tables::JUMPDEST_ROWS,
    );
    call_table(
        CallTable::JumpdestStep,
        usize::from(jumpdest > 0),
        super::super::jumpdest_step::NUM_ROWS,
        1,
    );
    call_counts.sort_unstable_by_key(|&(kind, _)| kind);

    let proof_options = crate::lfm::proof::block_base_options_under(&format.zf);
    let cpu_heights = cpu::table_heights(cycles, max.cpu);
    cpu::validate_heights(&cpu_heights)?;
    let committed_bytes = u32::try_from(public_output.len())
        .map_err(|_| Error::InvalidTableCounts("the public output exceeds u32 range".into()))?;
    let inputs = crate::BlockAirInputs {
        cpu_heights,
        cpu_start: 0,
        // No roots are requested when reading dimensions.
        register: crate::RegisterFiles {
            init: register::register_init_from_entry_point(program.entry_point),
            fini: register::halted_fini(committed_bytes),
        },
        decoded: None,
        kept_bitwise: false,
    };
    let mut airs = crate::block_airs(
        program,
        &proof_options,
        &table_counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory_at(&proof_options, words, &pages, format.page_run_log2)?;
    airs.with_call_tables(&proof_options, &call_counts)?;
    let mut tables = Vec::new();
    for air in airs.air_refs() {
        let (rows, padded_rows, chunk_rows) = heights.lookup(air.name())?;
        let (main, aux) = air.trace_layout();
        tables.push(TableShape {
            name: air.name().to_string(),
            rows,
            padded_rows,
            chunk_rows,
            main,
            aux,
            lookups: air.bus_interactions().len(),
            constraints: air.context().num_transition_constraints,
            group: 0,
        });
    }
    let groups = crate::block_whir::estimate_groups(
        &format,
        &proof_options,
        &mut tables,
        streamed,
        &pages,
        slots,
    )?;
    let statement = crate::block_whir::OwnedBlockStatement {
        table_num_vars: tables
            .iter()
            .map(|t| t.padded_rows.trailing_zeros() as u8)
            .collect(),
        runtime_page_ranges: runtime_page_ranges_of(&pages),
        table_counts,
        public_output,
        num_private_input_pages: pages.iter().filter(|p| p.is_private_input).count(),
        groups,
        fused_memory: [0, 0],
        word_memory: words.map(|n| n as u64),
        call_tables: crate::call_tables::stated_pairs(&call_counts),
        split: None,
    };
    let layout = EstimateLayout {
        cycles,
        tables,
        calls,
        groups: statement.groups.len(),
    };
    Ok((layout, statement))
}

/// Marginal rows priced in CPU instructions, away from padding boundaries.
pub fn instruction_equivalents(main_cell: f64, lookup_slot: f64) -> [(&'static str, f64); 5] {
    use crate::block_whir::B3_BASE_KECCAK_RND;
    use crate::call_tables::{CallTable, call_table_air};
    use crate::tables::types::{GoldilocksExtension, GoldilocksField};
    use crate::test_utils::{
        create_cpu_air, create_ecdas_air_for, create_ecrec_w_air, create_keccak_rnd_air_for,
        create_keccak_w_air, create_mem_load8_air, create_mem_loadw_air, create_memw_w_air,
        create_register_residual_air,
    };
    use stark::proof::options::ProofOptions;
    use stark::traits::AIR;

    let opts = ProofOptions::default_test_options();
    let row = |air: &dyn AIR<
        Field = GoldilocksField,
        FieldExtension = GoldilocksExtension,
        PublicInputs = (),
    >| {
        main_cell * air.trace_layout().0 as f64 + lookup_slot * air.bus_interactions().len() as f64
    };
    let cpu = row(&create_cpu_air(&opts, 0));
    let memory = row(&create_memw_w_air(&opts));
    let register = row(&create_register_residual_air(&opts));
    let keccak = cpu
        + 2.0
            * (row(&create_keccak_w_air(&opts))
                + 24.0 * row(&create_keccak_rnd_air_for(&opts, B3_BASE_KECCAK_RND)))
        + 21.0 * memory
        + 3.0 * register;
    let ecdas = create_ecdas_air_for(&opts, crate::tables::ecdas::EcdasForm::Halves, "ECDAS");
    let ecrec = cpu
        + row(&create_ecrec_w_air(&opts))
        + 770.0 * row(ecdas.as_ref())
        + 21.0 * memory
        + 4.0 * register;
    let sha = [
        (CallTable::Sha256, 1.0),
        (CallTable::Sha256Round, 64.0),
        (CallTable::Sha256Schedule, 48.0),
    ]
    .into_iter()
    .map(|(kind, rows)| {
        rows * row(call_table_air(kind, 0, &opts)
            .expect("SHA-256 AIR")
            .as_ref())
    })
    .sum::<f64>()
        + cpu
        + 12.0 * memory
        + 2.0 * register;
    [
        ("Keccak-256, 136 aligned bytes", keccak / cpu),
        ("ECRECOVER, successful typical call", ecrec / cpu),
        ("SHA-256 compression", sha / cpu),
        (
            "Aligned 64-bit load",
            1.0 + row(&create_mem_load8_air(&opts)) / cpu,
        ),
        (
            "Aligned 32-bit load",
            1.0 + row(&create_mem_loadw_air(&opts)) / cpu,
        ),
    ]
}
