use std::time::Instant;

use super::{Key, Packer, StreamAirs, table_of};
use crate::tables::gpack::TraceForm;
use crate::tables::lt::{self, LtOperation};
use crate::tables::trace_builder::StreamTable;
use multilinear::whir_chain::StackVars;
use stark::proof::options::ProofOptions;

/// ★ Every streamed chunk is laid out with the AIR the verifier builds for
/// its table ([`crate::block_airs`]), under either register format: each
/// CPU table (its own timestamp base, the last one shorter) and each
/// streamed family the same width, constraints and interactions. The
/// argue reads the AIR a chunk was laid out with, so a chunk laid out with
/// another format's AIR proves a block its verifier refuses.
#[test]
fn streamed_chunks_are_laid_out_with_the_verifiers_airs() {
    use super::{BlockFormat, DynAir};
    use crate::tables::register::RegisterFormat;
    let opts = ProofOptions::default_test_options();
    let elf = crate::test_utils::asm_elf_bytes("keep_alive_regs");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &program,
        &[],
        0,
        1 << 20,
    )
    .expect("pages");
    let cpu_rows = 1 << 4;
    let heights = vec![cpu_rows, cpu_rows, cpu_rows, cpu_rows / 2];
    let counts = crate::TableCounts {
        cpu: heights.len(),
        lt: 2,
        memw: 2,
        memw_aligned: 2,
        load: 2,
        mul: 1,
        dvrm: 1,
        shift: 2,
        branch: 1,
        memw_register: 3,
        eq: 1,
        bytewise: 1,
        store: 2,
        cpu32: 1,
        keccak: 1,
        keccak_rnd: 2,
        ecsm: 1,
        ecdas: 1,
        hint: 1,
        copy: 1,
        blake3: 1,
        is_wh: 1,
        ecrec: 1,
    };
    let inputs =
        crate::BlockAirInputs::new(&opts, &program, heights.clone(), &[]).expect("the AIR inputs");
    // An AIR's interactions read on a row of distinct column values: each
    // one's bus, side, multiplicity and values.
    use crate::tables::types::FE;
    use stark::lookup::{LinearTerm, Multiplicity};
    let g = |c: usize| FE::from((c as u64 + 3) * 1_000_003);
    let weight = |m: &Multiplicity| match m {
        Multiplicity::One => FE::one(),
        Multiplicity::Column(c) => g(*c),
        Multiplicity::Sum(a, b) => g(*a) + g(*b),
        Multiplicity::Negated(c) => FE::one() - g(*c),
        Multiplicity::Diff(a, b) => g(*a) - g(*b),
        Multiplicity::Sum3(a, b, c) => g(*a) + g(*b) + g(*c),
        Multiplicity::Linear(ts) => ts.iter().fold(FE::zero(), |acc, t| match *t {
            LinearTerm::Column {
                coefficient,
                column,
            } => acc + g(column) * FE::from(coefficient),
            LinearTerm::ColumnUnsigned {
                coefficient,
                column,
            } => acc + g(column) * FE::from(coefficient),
            LinearTerm::Constant(v) => acc + FE::from(v),
        }),
    };
    let shape = |air: &DynAir| {
        let interactions: Vec<(u64, bool, u64, Vec<u64>)> = air
            .bus_interactions()
            .iter()
            .map(|bi| {
                let values = bi
                    .values
                    .iter()
                    .flat_map(|v| v.combine_from(g))
                    .map(|x: FE| x.canonical_u64())
                    .collect();
                (
                    bi.bus_id,
                    bi.is_sender,
                    weight(&bi.multiplicity).canonical_u64(),
                    values,
                )
            })
            .collect();
        (
            air.trace_layout(),
            air.num_transition_constraints(),
            interactions,
        )
    };
    for registers in [RegisterFormat::Tokens32, RegisterFormat::InRow] {
        let format = BlockFormat {
            registers,
            ..BlockFormat::production()
        };
        let mut airs = crate::block_airs(
            &program,
            &opts,
            &pages,
            &counts,
            &inputs,
            format.keccak_rnd,
            format.memw_aligned,
            registers,
            format.ecdas,
        );
        // The fused memory format's families, as a fused block holds them.
        airs.with_fused_memory(&opts, [2, 2]);
        let stream = StreamAirs::new(
            &opts,
            TraceForm::Wide,
            cpu_rows,
            format.keccak_rnd,
            format.memw_aligned,
            registers,
        );
        for (i, &height) in heights.iter().enumerate() {
            let laid = stream
                .of_chunk(StreamTable::Cpu, i, height)
                .expect("a CPU chunk's AIR");
            assert_eq!(laid.name(), airs.cpus[i].name());
            assert_eq!(
                shape(laid),
                shape(airs.cpus[i].as_ref()),
                "{registers:?} CPU[{i}]"
            );
        }
        for (table, verifier) in [
            (StreamTable::MemwRegister, &airs.memw_registers),
            (StreamTable::MemwAligned, &airs.memw_aligneds),
            (StreamTable::Memw, &airs.memws),
            (StreamTable::Load, &airs.loads),
            (StreamTable::Lt, &airs.lts),
            (StreamTable::Shift, &airs.shifts),
            (StreamTable::Store, &airs.stores),
            (StreamTable::KeccakRnd, &airs.keccak_rnds),
            (StreamTable::MemLoad, &airs.mem_loads),
            (StreamTable::MemStore, &airs.mem_stores),
        ] {
            let laid = stream.of(table).expect("the family's AIR");
            for (i, air) in verifier.iter().enumerate() {
                assert_eq!(
                    shape(laid),
                    shape(air.as_ref()),
                    "{registers:?} {table:?}[{i}]"
                );
            }
        }
    }
}

/// The packer closes every table into groups in order, and phase A, taking
/// slowly through the channel of one, is handed those groups in that
/// order.
#[test]
fn the_packer_hands_phase_a_its_groups_in_order() {
    let opts = ProofOptions::default_test_options();
    let airs = StreamAirs::new(
        &opts,
        TraceForm::Wide,
        1 << 21,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
        crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        crate::tables::register::RegisterFormat::Tokens32,
    );
    let air = airs.of(StreamTable::Lt).expect("LT's AIR is the family's");
    // Tables of 4, 8 and 16 rows, in an order that makes uneven groups.
    let heights: Vec<usize> = (0..60).map(|k| [3, 5, 12, 2][k * 7 % 4]).collect();
    let pack = |out: std::sync::mpsc::SyncSender<_>| -> Vec<Vec<usize>> {
        let mut packer = Packer {
            open: Vec::new(),
            witness: Vec::new(),
            open_shapes: Vec::new(),
            open_keys: Vec::new(),
            group_keys: Vec::new(),
            out,
            cap: StackVars::new(10).expect("a valid stack"),
            max_polys: 2,
            max_groups: 64,
            start: Instant::now(),
            closed_at: Vec::new(),
            blocked: 0.0,
            replicated: false,
            range: None,
            ledger: None,
            open_bytes: 0,
            own: None,
            close_ahead: None,
            local: None,
        };
        for (index, &ops) in heights.iter().enumerate() {
            let ops: Vec<LtOperation> = (0..ops as u64)
                .map(|k| LtOperation::new(k, k + 1, false))
                .collect();
            let mut trace = lt::generate_lt_trace_as(&ops, TraceForm::Wide);
            let shape = (
                trace.main_table.width,
                trace.main_table.height.trailing_zeros() as usize,
            );
            let table = table_of(air, &mut trace, shape, true).expect("a table");
            packer
                .place(Key::Streamed(StreamTable::Lt, index), shape, table, None)
                .expect("phase A takes it");
        }
        let (groups, _, _) = packer.finish().expect("phase A takes the last");
        groups
            .into_iter()
            .map(|keys| {
                keys.into_iter()
                    .map(|key| match key {
                        Key::Streamed(_, index) => index,
                        Key::Air(index) | Key::Local(index) => index,
                    })
                    .collect()
            })
            .collect()
    };
    // What phase A is handed: each group's tables by their heights.
    let take = |groups: std::sync::mpsc::Receiver<super::CommitAssignment<'_>>| {
        let mut assignments = super::CommitAssignments::from(&groups);
        let heights = assignments
            .by_ref()
            .map(|group| {
                std::thread::sleep(std::time::Duration::from_millis(2));
                group
                    .iter()
                    .map(|table| table.num_vars())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assignments
            .finish(Ok(heights))
            .expect("indexed assignments")
    };
    let (packed, taken) = std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let taker = scope.spawn(move || take(rx));
        (pack(tx), taker.join().expect("the taker"))
    });
    assert!(packed.len() >= 4, "{} groups", packed.len());
    assert_eq!(packed.concat(), (0..heights.len()).collect::<Vec<_>>());
    assert_eq!(
        taken.iter().map(Vec::len).collect::<Vec<_>>(),
        packed.iter().map(Vec::len).collect::<Vec<_>>()
    );
}
