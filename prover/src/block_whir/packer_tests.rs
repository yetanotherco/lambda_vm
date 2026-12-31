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
    let opts = ProofOptions::default_test_options();
    let elf = crate::test_utils::asm_elf_bytes("keep_alive_regs");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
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
    let format = BlockFormat::production();
    let airs = crate::block_airs(
        &program,
        &opts,
        &counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    let stream = StreamAirs::new(&opts, TraceForm::Wide, cpu_rows, format.keccak_rnd);
    for (i, &height) in heights.iter().enumerate() {
        let laid = stream
            .of_chunk(StreamTable::Cpu, i, height)
            .expect("a CPU chunk's AIR");
        assert_eq!(laid.name(), airs.cpus[i].name());
        assert_eq!(shape(laid), shape(airs.cpus[i].as_ref()), "CPU[{i}]");
    }
    for (table, verifier) in [
        (StreamTable::MemwRegister, &airs.memw_registers),
        (StreamTable::Lt, &airs.lts),
        (StreamTable::Shift, &airs.shifts),
        (StreamTable::KeccakRnd, &airs.keccak_rnds),
    ] {
        let laid = stream.of(table).expect("the family's AIR");
        for (i, air) in verifier.iter().enumerate() {
            assert_eq!(shape(laid), shape(air.as_ref()), "{table:?}[{i}]");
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
            slot: None,
            labels: None,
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

/// ★ The packer takes the packing that the memory forecast priced. At the first table of the rest a
/// run whose call tables ask for 129 slot groups leaves the slot plan, and one of 128 stays. A packer
/// that stayed all the same is refused at its flush, in words of its own that pack the run again.
#[test]
fn the_packer_is_held_to_the_choice_the_forecast_made() {
    use super::{GROUP_CAP_REFUSAL, LOST_CHOICE_REFUSAL, SlotBuf, slot_plan};
    use crate::call_tables::CallTable;
    let opts = ProofOptions::default_test_options();
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let streams = StreamAirs::new(
        &opts,
        TraceForm::Wide,
        1 << 21,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
    );
    let air = streams
        .of(StreamTable::Lt)
        .expect("LT's AIR is the family's");
    let cap = StackVars::new(27).expect("a valid stack");
    let mut counts = no_tables();
    (counts.cpu, counts.lt) = (1, 1);
    for (schedules, leaves) in [(58, false), (59, true)] {
        let calls = [
            [CallTable::Sha256.id(), 1],
            [CallTable::Sha256Round.id(), 70],
            [CallTable::Sha256Schedule.id(), schedules],
            [CallTable::Sha256K.id(), 1],
        ];
        let run = crate::test_utils::word_airs(
            &program,
            &opts,
            &counts,
            vec![4],
            &[],
            [0; 7],
            &[],
            &calls,
        );
        let names: Vec<String> = run
            .air_refs()
            .iter()
            .map(|a| a.name().to_string())
            .collect();
        let lt = names
            .iter()
            .position(|name| name.starts_with("LT"))
            .expect("an LT table");
        let run_airs = std::sync::OnceLock::new();
        assert!(run_airs.set(run).is_ok());
        // `lost`: the choice was never made.
        for lost in [false, true] {
            let (out, _taken) = std::sync::mpsc::sync_channel(8);
            let mut packer = Packer {
                open: Vec::new(),
                witness: Vec::new(),
                open_shapes: Vec::new(),
                open_keys: Vec::new(),
                group_keys: Vec::new(),
                out,
                cap,
                max_polys: slot_plan::MAXP,
                max_groups: super::BLOCK_MAX_GROUPS,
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
                slot: Some(SlotBuf {
                    run_airs: &run_airs,
                    stream: slot_plan::SlotStream::new(cap.get(), slot_plan::MAXP),
                    items: Vec::new(),
                    pending: Vec::new(),
                    last_close: 0.0,
                    classes: String::new(),
                    sent: 0,
                    decided: lost,
                    ordinary: false,
                    prepared: Vec::new(),
                }),
                labels: None,
            };
            let mut trace =
                lt::generate_lt_trace_as(&[LtOperation::new(1, 2, false)], TraceForm::Wide);
            let main = &trace.main_table;
            let shape = (main.width, main.height.trailing_zeros() as usize);
            let table = table_of(air, &mut trace, shape, true).expect("a table");
            packer
                .place(Key::Air(lt), shape, table, None)
                .expect("placed");
            let left = packer.slot.as_ref().expect("the slot buffer").ordinary;
            assert_eq!(left, leaves && !lost, "{schedules} schedules, lost {lost}");
            match packer.flush_slots() {
                Err(why) if leaves && lost => {
                    let why = why.to_string();
                    assert!(why.contains(LOST_CHOICE_REFUSAL), "{why}");
                    assert!(why.contains("more than 128 groups"), "{why}");
                    assert!(!why.contains(GROUP_CAP_REFUSAL), "in its own words: {why}");
                }
                flushed => {
                    assert!(!(leaves && lost), "not held to the choice");
                    flushed.expect("flushed");
                    // The table left either packing in a group of its own.
                    assert_eq!(packer.group_keys.len(), 1);
                    assert!(matches!(packer.group_keys[0][..], [Key::Air(i)] if i == lt));
                }
            }
        }
    }
}

/// A run of no table.
fn no_tables() -> crate::TableCounts {
    crate::TableCounts {
        cpu: 0,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 0,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 0,
        keccak_rnd: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    }
}
