//! Scratch CPU proof of a fixed LFM body at two table heights.

use std::time::Instant;

use crypto::fiat_shamir::is_transcript::IsTranscript;
use multilinear::Error;
use multilinear::mle::Mle;
use multilinear::whir_chain::ChainConfig;
use multilinear::whir_hash::{WhirSponge, whir_sponge};
use stark::multilinear_air::TiledColumn;
use stark::multilinear_block::{
    BlockCommitted, BlockProved, Narrowing, absorb_roots_and_answers, block_prove_on_forks,
    block_verify_with,
};
use stark::multilinear_table::batched::VerifierChecks;
use stark::multilinear_table::{CommittedTable, TableLayout};

use crate::multilinear_prove::{declared_preprocessed_count, layout_of, stacks};
use crate::tables::types::{FE, FEE, GoldilocksExtension as E, GoldilocksField as F};

use super::airs::{DynLfmAir, LfmAirs};
use super::b3l_tables::{B3lAirs, B3lShape, HEAD_NAME, ROUND_NAME, TABLE_NAME};
use super::builder::{B3Block, B3Cv, LfmBuilder};
use super::compiler::compile;
use super::edsl::fri_fold;
use super::executor::execute;
use super::instr::ArenaId;
use super::layout;
use super::proof::expected_public_balance;
use super::wlfm::{WlfmRate, air_options, whir_lfm_airs, wlfm_config};
use super::word::{LfmWord, base_word, ext_word, word_as_ext};

const DEPTH: usize = 4;
const PUBLIC_STRIDE: u64 = 8;
const PUBLIC_FIRST: u64 = 1;
const PUBLIC_LAST: u64 = 2;

#[derive(Clone, Copy)]
enum Mode {
    Unrolled,
    Tiled,
}

#[derive(Clone, Copy)]
enum Fault {
    None,
    Witness,
    Body,
    RepeatIndex,
}

struct Routine {
    tables: Vec<BodyTable>,
    output: [LfmWord; 3],
    identity: [u8; 32],
}

struct BodyTable {
    name: String,
    rom: Vec<TiledColumn<F>>,
    witness: Vec<Vec<FE>>,
    repeat: bool,
}

impl BodyTable {
    fn num_vars(&self, repeats: usize) -> usize {
        self.rom[0].body.num_vars()
            + if self.repeat {
                repeats.ilog2() as usize
            } else {
                0
            }
    }

    fn columns(&self, repeats: usize, mode: Mode) -> (usize, usize) {
        let prefix = match mode {
            Mode::Unrolled => self.rom.len(),
            Mode::Tiled if !self.repeat => self.rom.len(),
            Mode::Tiled => 0,
        };
        (prefix + self.witness.len(), self.num_vars(repeats))
    }

    fn unrolled(&self, repeats: usize) -> Vec<Mle<F>> {
        let vars = self.num_vars(repeats);
        self.rom
            .iter()
            .map(|col| col.table(vars).unwrap())
            .collect()
    }

    fn layout<'a>(
        &self,
        air: DynLfmAir<'a>,
        repeats: usize,
        mode: Mode,
        fault: Fault,
    ) -> TableLayout<'a, F, E> {
        assert_eq!(air.name(), self.name);
        let width = self.rom.len() + self.witness.len();
        let layout = layout_of(air, width, self.num_vars(repeats)).unwrap();
        if matches!(mode, Mode::Unrolled) || !self.repeat {
            return layout;
        }
        let mut cols: Vec<_> = self
            .rom
            .iter()
            .map(|col| TiledColumn {
                body: Mle::new(col.body.evals().iter().map(|v| v.to_extension()).collect())
                    .unwrap(),
                repeat_stride: col.repeat_stride.to_extension(),
                first: col.first.to_extension(),
                last: col.last.to_extension(),
            })
            .collect();
        if self.name == "LFM_XALU" && matches!(fault, Fault::Body) {
            let mut values = cols[layout::xalu::SEL_ADD].body.evals().to_vec();
            values[0] += FEE::one();
            cols[layout::xalu::SEL_ADD].body = Mle::new(values).unwrap();
        }
        if self.name == "LFM_HINT" && matches!(fault, Fault::RepeatIndex) {
            // The prover addresses each hint as though its repeat index were zero.
            cols[layout::hint::OUT_ADDR].repeat_stride = FEE::zero();
        }
        layout.with_tiled_prefix(cols).unwrap()
    }

    fn witness_column(&self, col: usize, repeats: usize, fault: Fault) -> Vec<FE> {
        let mut values = if self.repeat {
            self.witness[col].repeat(repeats)
        } else {
            // The fixed XOR lookup consumes the multiplicity of all bodies.
            self.witness[col]
                .iter()
                .map(|v| v * FE::from(repeats as u64))
                .collect()
        };
        if self.name == "LFM_HINT" && col == 0 && matches!(fault, Fault::Witness) {
            values[3 * self.witness[col].len()] += FE::one();
        }
        values
    }
}

fn word(lanes: [u32; 4]) -> LfmWord {
    lanes.map(|x| FE::from(u64::from(x)))
}

fn digest_words(bytes: [u8; 32]) -> [LfmWord; 2] {
    core::array::from_fn(|w| {
        word(core::array::from_fn(|l| {
            let start = 16 * w + 4 * l;
            u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
        }))
    })
}

fn fixture() -> (Vec<LfmWord>, [LfmWord; 3]) {
    let leaf_bytes = core::array::from_fn(|i| 0x20 + i as u8);
    let leaf = digest_words(leaf_bytes);
    let mut hints = leaf.to_vec();
    let mut current = leaf_bytes;
    for i in 0..DEPTH {
        let sibling = [0x40 + i as u8; 32];
        hints.extend(digest_words(sibling));
        let (first, second) = if i % 2 == 0 {
            (current, sibling)
        } else {
            (sibling, current)
        };
        let mut block = [0; 64];
        block[..32].copy_from_slice(&first);
        block[32..].copy_from_slice(&second);
        current = *blake3::hash(&block).as_bytes();
    }
    let [root0, root1] = digest_words(current);
    let lo = word_as_ext(&leaf[0]).unwrap();
    let hi = word_as_ext(&leaf[1]).unwrap();
    let folded = lo + hi + FEE::from(3 * 5) * (lo - hi);
    hints.push(base_word(FE::from(0b1010)));
    (hints, [root0, root1, ext_word(&folded)])
}

fn emit_body(b: &mut LfmBuilder, arena: ArenaId) {
    let leaf = [b.hint_word(arena, 0), b.hint_word(arena, 1)];
    let index = b.hint_felt(arena, (2 + 2 * DEPTH) as u32);
    let bits = b.bit_dec(index, DEPTH);
    let mut current = leaf;
    for (i, bit) in bits.into_iter().enumerate() {
        let sibling = [
            b.hint_word(arena, (2 + 2 * i) as u32),
            b.hint_word(arena, (3 + 2 * i) as u32),
        ];
        let (l0, r0) = b.select(bit, current[0], sibling[0]);
        let (l1, r1) = b.select(bit, current[1], sibling[1]);
        current = b.b3_compress(
            B3Cv::Iv,
            B3Block::Lanes([l0, l1, r0, r1]),
            64,
            crypto::hash::blake3::chain::FLAGS_ONE_BLOCK as u8,
        );
    }
    let zeta = b.ext_const(&FEE::from(3));
    let inv_x = b.felt_const(FE::from(5));
    let folded = fri_fold(b, leaf[0].as_ext(), leaf[1].as_ext(), zeta, inv_x);
    b.public(current[0]);
    b.public(current[1]);
    b.public(folded.as_cell());
}

fn frame_stride(name: &str, col: usize, frame: u64) -> u64 {
    match name {
        "LFM_CONST" if col == layout::const_::ADDR => frame,
        "LFM_XALU" | "LFM_BALU" if col <= layout::xalu::OUT_ADDR => frame,
        "LFM_SELECT" if col <= layout::select::OUTR_ADDR => frame,
        "LFM_BITDEC" if matches!(col, 0 | 130 | 132) || (2..130).contains(&col) && col % 2 == 0 => {
            frame
        }
        "LFM_LANES" if col <= 4 => frame,
        "LFM_HINT" if col == layout::hint::OUT_ADDR => frame,
        "LFM_PUBLIC" if col == layout::public::IN_ADDR => frame,
        "LFM_PUBLIC" if col == layout::public::INDEX => PUBLIC_STRIDE,
        HEAD_NAME if (7..15).contains(&col) || (17..19).contains(&col) => frame,
        HEAD_NAME | ROUND_NAME if col == layout::b3l::TAG => DEPTH as u64,
        _ => 0,
    }
}

fn body_table(air: DynLfmAir<'_>, mut cols: Vec<Vec<FE>>, frame: u64) -> BodyTable {
    let name = air.name();
    let witness = cols.split_off(declared_preprocessed_count(air));
    let rom = cols
        .into_iter()
        .enumerate()
        .map(|(i, values)| {
            let public_index = name == "LFM_PUBLIC" && i == layout::public::INDEX;
            TiledColumn {
                body: Mle::new(values).unwrap(),
                repeat_stride: FE::from(frame_stride(name, i, frame)),
                first: FE::from(if public_index { PUBLIC_FIRST } else { 0 }),
                last: FE::from(if public_index { PUBLIC_LAST } else { 0 }),
            }
        })
        .collect();
    BodyTable {
        name: name.to_owned(),
        rom,
        witness,
        repeat: name != TABLE_NAME,
    }
}

fn identity(tables: &[BodyTable], repeats: Option<usize>) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("lambda-vm tiled-p2 program");
    h.update(&(tables.len() as u64).to_le_bytes());
    for table in tables {
        h.update(&(table.name.len() as u64).to_le_bytes());
        h.update(table.name.as_bytes());
        h.update(&(table.rom.len() as u64).to_le_bytes());
        h.update(&(table.witness.len() as u64).to_le_bytes());
        for col in &table.rom {
            if let Some(repeats) = repeats {
                let expanded = col.table(table.num_vars(repeats)).unwrap();
                h.update(&(expanded.len() as u64).to_le_bytes());
                for v in expanded.evals() {
                    h.update(&v.canonical_u64().to_le_bytes());
                }
            } else {
                h.update(&(col.body.len() as u64).to_le_bytes());
                for v in col
                    .body
                    .evals()
                    .iter()
                    .chain([&col.repeat_stride, &col.first, &col.last])
                {
                    h.update(&v.canonical_u64().to_le_bytes());
                }
            }
        }
    }
    *h.finalize().as_bytes()
}

fn routine(lfm: &LfmAirs, b3l: &B3lAirs) -> Routine {
    let (hints, output) = fixture();
    let mut b = LfmBuilder::new();
    let arena = b.declare_arena(hints.len() as u32);
    emit_body(&mut b, arena);
    let program = compile(b.finish());
    let frame = program.num_addrs.next_power_of_two();
    assert!(program.num_addrs <= frame && frame * 8 < u32::MAX as u64);
    let execution = execute(&program, &[hints]).unwrap();
    assert_eq!(
        execution
            .public_words
            .iter()
            .map(|(_, word)| *word)
            .collect::<Vec<_>>(),
        output
    );
    let mut traces = super::trace::build_traces(&program, &execution.records);
    let mut lean = super::b3l_tables::build_b3l_traces(&program, &execution.records.b3l).unwrap();
    let mut tables = Vec::new();
    for (air, table, _) in lfm.air_trace_pairs(&mut traces) {
        if air.name() != "LFM_RANGE" {
            tables.push(body_table(air, table.main_table.columns_blocked(), frame));
        }
    }
    for (air, table) in b3l.pairs(&mut lean).unwrap() {
        let cols = (0..table.cols()).map(|i| table.column(i)).collect();
        tables.push(body_table(air, cols, frame));
    }
    let identity = identity(&tables, None);
    Routine {
        tables,
        output,
        identity,
    }
}

fn public_words(routine: &Routine, repeats: usize) -> Vec<(u32, LfmWord)> {
    let mut words = Vec::new();
    for i in 0..repeats {
        let mut start = PUBLIC_STRIDE * i as u64;
        if i == 0 {
            start += PUBLIC_FIRST;
        }
        if i + 1 == repeats {
            start += PUBLIC_LAST;
        }
        for (j, word) in routine.output.iter().enumerate() {
            words.push(((start + j as u64) as u32, *word));
        }
    }
    words
}

fn transcript(id: &[u8; 32], heights: &[(usize, usize)], words: &[(u32, LfmWord)]) -> WhirSponge {
    let mut t = whir_sponge();
    t.append_bytes(b"tiled-p2");
    t.append_bytes(id);
    for &(cols, vars) in heights {
        t.append_bytes(&(cols as u64).to_le_bytes());
        t.append_bytes(&(vars as u64).to_le_bytes());
    }
    for (index, word) in words {
        t.append_bytes(&index.to_le_bytes());
        for lane in word {
            t.append_bytes(&lane.canonical_u64().to_le_bytes());
        }
    }
    t
}

fn prove(
    routine: &Routine,
    airs: &[DynLfmAir<'_>],
    repeats: usize,
    mode: Mode,
    fault: Fault,
    config: &ChainConfig,
    mut t: WhirSponge,
) -> BlockProved<F, E> {
    let tables = routine
        .tables
        .iter()
        .zip(airs)
        .map(|(body, &air)| {
            let layout = body.layout(air, repeats, mode, fault);
            let prefix = body.rom.len();
            let prepared = if layout.num_columns() == prefix + body.witness.len() {
                body.unrolled(repeats)
            } else {
                Vec::new()
            };
            CommittedTable::from_layout(layout, |col| {
                let col = usize::from(col);
                if col < prefix {
                    prepared[col].evals().to_vec()
                } else {
                    body.witness_column(col - prefix, repeats, fault)
                }
            })
            .unwrap()
        })
        .collect::<Vec<_>>();
    let _permit = super::device_permit::hold_labeled("multi_prove");
    let sizes = [tables.len()];
    let committed = BlockCommitted::commit::<WhirSponge>(
        tables,
        &sizes,
        config,
        multilinear::whir_commit::TreeDrop::uniform(0),
        Narrowing::Wide,
        false,
    )
    .unwrap();
    block_prove_on_forks(
        committed,
        config,
        &mut t,
        &[],
        &[],
        &|g| g,
        &Default::default(),
    )
    .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn verify(
    routine: &Routine,
    airs: &[DynLfmAir<'_>],
    repeats: usize,
    mode: Mode,
    shapes: &[(usize, usize)],
    words: &[(u32, LfmWord)],
    config: &ChainConfig,
    mut t: WhirSponge,
    proof: &BlockProved<F, E>,
) -> Result<(), Error> {
    let layouts: Vec<_> = routine
        .tables
        .iter()
        .zip(airs)
        .map(|(body, &air)| body.layout(air, repeats, mode, Fault::None))
        .collect();
    let prepared: Vec<_> = routine
        .tables
        .iter()
        .zip(&layouts)
        .map(|(body, layout)| {
            if layout.num_columns() == body.witness.len() {
                Vec::new()
            } else {
                body.unrolled(repeats)
            }
        })
        .collect();
    let statements: Vec<_> = layouts
        .iter()
        .zip(&prepared)
        .map(|(layout, cols)| layout.statement_with_preprocessed(cols))
        .collect();
    let sizes = [statements.len()];
    let (stacks, domains) = stacks(shapes, &sizes, config).unwrap();
    let (main, argues, prepared, _, commit_ood, _) = proof;
    let mut probe = t.clone();
    absorb_roots_and_answers::<E, _>(&mut probe, &main.roots, &[], commit_ood);
    let z = probe.sample_field_element();
    let alpha = probe.sample_field_element();
    let balance = expected_public_balance(words, &z, &alpha).ok_or(Error::BusImbalance)?;
    block_verify_with(
        main,
        commit_ood,
        argues,
        prepared,
        &[],
        &statements,
        &stacks,
        &domains,
        &sizes,
        &balance,
        config,
        &mut t,
        VerifierChecks::ALL,
        None,
    )
}

fn cells(shapes: &[(usize, usize)]) -> usize {
    shapes.iter().map(|&(cols, vars)| cols << vars).sum()
}

#[test]
#[ignore = "scratch P2 measurement, run explicitly at test security"]
fn tiled_p2_cpu() {
    assert_eq!(crate::security_posture::chain_security_bits(), 32);
    let opts = air_options();
    let lfm = whir_lfm_airs(&opts);
    let b3l = B3lAirs::new(&B3lShape::of(DEPTH), &opts);
    let routine = routine(&lfm, &b3l);
    let airs: Vec<_> = lfm
        .air_refs()
        .into_iter()
        .filter(|air| air.name() != "LFM_RANGE")
        .chain(b3l.refs())
        .collect();
    println!(
        "ROM {}",
        blake3::Hash::from_bytes(routine.identity).to_hex()
    );

    for repeats in [4, 8] {
        // Compare at a non-Boolean point to check the MLE's bit order and selectors.
        for table in routine.tables.iter().filter(|table| table.repeat) {
            let vars = table.num_vars(repeats);
            let point: Vec<_> = (0..vars).map(|j| FE::from(37 + 53 * j as u64)).collect();
            for column in &table.rom {
                assert_eq!(
                    column.evaluate(&point).unwrap(),
                    column
                        .table(vars)
                        .unwrap()
                        .evaluate_on_host(&point)
                        .unwrap(),
                );
            }
        }
        let words = public_words(&routine, repeats);
        let unrolled_id = identity(&routine.tables, Some(repeats));
        let unrolled: Vec<_> = routine
            .tables
            .iter()
            .map(|b| b.columns(repeats, Mode::Unrolled))
            .collect();
        let tiled: Vec<_> = routine
            .tables
            .iter()
            .map(|b| b.columns(repeats, Mode::Tiled))
            .collect();
        let config = wlfm_config(WlfmRate::Four, &unrolled);
        println!(
            "R={repeats} cells tiled={} unrolled={}",
            cells(&tiled),
            cells(&unrolled)
        );
        for run in 1..=3 {
            for (label, mode, id, shapes) in [
                ("unrolled", Mode::Unrolled, unrolled_id, &unrolled),
                ("tiled", Mode::Tiled, routine.identity, &tiled),
            ] {
                let t = transcript(&id, shapes, &words);
                let start = Instant::now();
                let proof = prove(
                    &routine,
                    &airs,
                    repeats,
                    mode,
                    Fault::None,
                    &config,
                    t.clone(),
                );
                let secs = start.elapsed().as_secs_f64();
                verify(
                    &routine, &airs, repeats, mode, shapes, &words, &config, t, &proof,
                )
                .unwrap();
                println!("R={repeats} run={run} {label} {secs:.6} s verified");
            }
        }
        if repeats == 4 {
            let t = transcript(&routine.identity, &tiled, &words);
            for (label, fault) in [
                ("witness", Fault::Witness),
                ("body", Fault::Body),
                ("repeat index", Fault::RepeatIndex),
            ] {
                let proof = prove(
                    &routine,
                    &airs,
                    repeats,
                    Mode::Tiled,
                    fault,
                    &config,
                    t.clone(),
                );
                let error = verify(
                    &routine,
                    &airs,
                    repeats,
                    Mode::Tiled,
                    &tiled,
                    &words,
                    &config,
                    t.clone(),
                    &proof,
                )
                .expect_err(label);
                println!("R=4 fault={label}: {error:?}");
            }
        }
    }
}
