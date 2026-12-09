//! E3, timing only: what a row pays on the card to fetch its instruction.
//!
//! One extension-ALU chip (`LFM_XALU`'s constraints, unchanged) at
//! `2^ROW_COST_LOG` rows (default 22), proved through the W-LFM block path
//! (`BlockCommitted::commit` + `block_prove_on_forks`, level 1's rate and
//! group cap, every column committed as level 1's digested policy does), in
//! three forms:
//!
//! - **plain**: today's chip; its 11 instruction columns are trace columns.
//! - **fetch**: plus a `PC` column and one receive of `(pc, 11 instruction
//!   columns)` from a `2^16`-line program table that sends each line with
//!   its fetch count.
//! - **chain**: fetch, the four addresses read as frame offsets (memory
//!   tokens carry `fp + offset`), plus a state chain: each row receives
//!   `(clk, pc, fp)` and sends `(clk + 1, pc_next, fp_next)` (`CLK`, `FP`,
//!   `PC_NEXT`, `FP_NEXT` columns).
//!
//! ⛔ NOT A PROOF FORMAT and never verified: the memory bus has no writers
//! here (the same in every form), so the proofs would not verify. Only the
//! prover's wall time is read. Run on a card box:
//! `ROW_COST_LOG=22 cargo test --release -p lambda-vm-prover --features cuda --lib
//! lfm::row_cost_tests -- --ignored --nocapture`.

use std::time::Instant;

use math::field::element::FieldElement;
use rayon::prelude::*;
use stark::constraints::builder::EmptyConstraints;
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, LinearTerm, Multiplicity,
    NullBoundaryConstraintBuilder, Packing,
};
use stark::multilinear_air::Uniforms;
use stark::multilinear_block::{self, ArgueDeviation, BlockCommitted, Narrowing};
use stark::multilinear_table::CommittedTable;
use stark::proof::options::ProofOptions;
use stark::traits::AIR;

use super::chips::xalu;
use super::layout::xalu as lay;
use super::wlfm::{WlfmRate, wlfm_config, wlfm_group_polys};
use crate::tables::types::{BusId, GoldilocksExtension, GoldilocksField};

type F = GoldilocksField;
type E = GoldilocksExtension;
type FE = FieldElement<F>;

const FETCH_BUS: u64 = 900;
const STATE_BUS: u64 = 901;
const ROM_LOG: usize = 16;

/// Instruction columns fetched: the four addresses, six selectors and the
/// output multiplicity (`layout::xalu` 0..11).
const INSTR: usize = lay::PREP_WIDTH;

// Columns past the chip's own.
const PC: usize = xalu::cols::NUM_COLUMNS;
const FETCH_COLUMNS: usize = PC + 1;
const CLK: usize = PC + 1;
const FP: usize = PC + 2;
const PC_NEXT: usize = PC + 3;
const FP_NEXT: usize = PC + 4;
const CHAIN_COLUMNS: usize = PC + 5;

// The program table: `pc`, the instruction, its fetch count.
const ROM_PC: usize = 0;
const ROM_MULT: usize = 1 + INSTR;
const ROM_COLUMNS: usize = ROM_MULT + 1;

/// A form's chip columns and its program table's.
type Columns = (Vec<Vec<FE>>, Vec<Vec<FE>>);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Plain,
    Fetch,
    Chain,
}

fn direct(col: usize) -> BusValue {
    BusValue::Packed {
        start_column: col,
        packing: Packing::Direct,
    }
}

fn is_real() -> Multiplicity {
    Multiplicity::Linear(
        (0..lay::NUM_SELECTORS)
            .map(|i| LinearTerm::ColumnUnsigned {
                coefficient: 1,
                column: lay::SEL_ADD + i,
            })
            .collect(),
    )
}

/// `fp + col`: a frame-relative address.
fn framed(col: usize) -> BusValue {
    BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: FP,
        },
        LinearTerm::Column {
            coefficient: 1,
            column: col,
        },
    ])
}

fn ext_token(addr: BusValue, lanes: usize) -> Vec<BusValue> {
    vec![
        addr,
        direct(lanes),
        direct(lanes + 1),
        direct(lanes + 2),
        BusValue::constant(0),
    ]
}

fn chip_interactions(form: Form) -> Vec<BusInteraction> {
    use xalu::cols as c;
    let addr = |col: usize| {
        if form == Form::Chain {
            framed(col)
        } else {
            direct(col)
        }
    };
    let mem = BusId::LfmMem as u64;
    let mut out = vec![
        BusInteraction::receiver(mem, is_real(), ext_token(addr(c::A_ADDR), c::A0)),
        BusInteraction::receiver(mem, is_real(), ext_token(addr(c::B_ADDR), c::B0)),
        BusInteraction::receiver(
            mem,
            Multiplicity::Column(c::SEL_MULADD),
            ext_token(addr(c::C_ADDR), c::C0),
        ),
        BusInteraction::sender(
            mem,
            Multiplicity::Column(c::MULT),
            ext_token(addr(c::OUT_ADDR), c::OUT0),
        ),
    ];
    if form != Form::Plain {
        let mut fetched = vec![direct(PC)];
        fetched.extend((0..INSTR).map(direct));
        out.push(BusInteraction::receiver(FETCH_BUS, is_real(), fetched));
    }
    if form == Form::Chain {
        out.push(BusInteraction::receiver(
            STATE_BUS,
            is_real(),
            vec![direct(CLK), direct(PC), direct(FP)],
        ));
        out.push(BusInteraction::sender(
            STATE_BUS,
            is_real(),
            vec![
                BusValue::Linear(vec![
                    LinearTerm::Column {
                        coefficient: 1,
                        column: CLK,
                    },
                    LinearTerm::Constant(1),
                ]),
                direct(PC_NEXT),
                direct(FP_NEXT),
            ],
        ));
    }
    out
}

fn rom_interactions() -> Vec<BusInteraction> {
    vec![BusInteraction::sender(
        FETCH_BUS,
        Multiplicity::Column(ROM_MULT),
        (0..ROM_MULT).map(direct).collect(),
    )]
}

type ChipAir = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), xalu::XaluConstraints>;
type RomAir = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints>;

fn chip_air(form: Form, options: &ProofOptions) -> ChipAir {
    let width = match form {
        Form::Plain => xalu::cols::NUM_COLUMNS,
        Form::Fetch => FETCH_COLUMNS,
        Form::Chain => CHAIN_COLUMNS,
    };
    AirWithBuses::new(
        width,
        AuxiliaryTraceBuildData {
            interactions: chip_interactions(form),
        },
        options,
        1,
        xalu::XaluConstraints,
    )
    .with_name("ROW_COST_XALU")
}

fn rom_air(options: &ProofOptions) -> RomAir {
    AirWithBuses::new(
        ROM_COLUMNS,
        AuxiliaryTraceBuildData {
            interactions: rom_interactions(),
        },
        options,
        1,
        EmptyConstraints,
    )
    .with_name("ROW_COST_ROM")
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn rnd(seed: u64, a: u64, b: u64) -> FE {
    FE::from(mix(seed ^ mix(a ^ mix(b))) >> 1)
}

/// `X·Y` in `Fp[w]/(w³ − 2)`, lanes (as `XaluConstraints::product`).
fn product(x: &[FE; 3], y: &[FE; 3]) -> [FE; 3] {
    let two = FE::from(2u64);
    [
        x[0] * y[0] + two * (x[1] * y[2] + x[2] * y[1]),
        x[0] * y[1] + x[1] * y[0] + two * x[2] * y[2],
        x[0] * y[2] + x[1] * y[1] + x[2] * y[0],
    ]
}

/// The program table's line `l`: the instruction columns (`layout::xalu`
/// order), one selector set, cycling through the six ops.
fn instruction(l: usize) -> [FE; INSTR] {
    let mut out = [FE::zero(); INSTR];
    for (i, o) in out.iter_mut().enumerate().take(4) {
        *o = FE::from(mix((l * 4 + i) as u64) % (1 << 20));
    }
    out[lay::SEL_ADD + l % lay::NUM_SELECTORS] = FE::one();
    out[lay::MULT] = FE::from(1 + (l % 3) as u64);
    out
}

/// Every column of the chip under `form` (row `r` runs line `r mod 2^16`),
/// and the program table's columns with each line's fetch count.
fn columns(form: Form, log: usize) -> Columns {
    use xalu::cols as c;
    let rows = 1usize << log;
    let rom_rows = 1usize << ROM_LOG;
    let width = match form {
        Form::Plain => c::NUM_COLUMNS,
        Form::Fetch => FETCH_COLUMNS,
        Form::Chain => CHAIN_COLUMNS,
    };
    let lines: Vec<[FE; INSTR]> = (0..rom_rows).map(instruction).collect();
    let row_major: Vec<Vec<FE>> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let line = r % rom_rows;
            let mut row = vec![FE::zero(); width];
            row[..INSTR].copy_from_slice(&lines[line]);
            let v = |k: u64| -> [FE; 3] {
                [
                    rnd(k, r as u64, 0),
                    rnd(k, r as u64, 1),
                    rnd(k, r as u64, 2),
                ]
            };
            let (mut a, mut b, cc) = (v(1), v(2), v(3));
            let op = line % lay::NUM_SELECTORS;
            let out = match op {
                0 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
                1 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
                2 => product(&a, &b),
                3 => {
                    // Div as reversed mul: P(B, OUT) = A.
                    let out = v(4);
                    a = product(&b, &out);
                    out
                }
                4 => {
                    let p = product(&a, &b);
                    [p[0] + cc[0], p[1] + cc[1], p[2] + cc[2]]
                }
                _ => {
                    b[1] = FE::zero();
                    b[2] = FE::zero();
                    [a[0] * b[0], a[1] * b[0], a[2] * b[0]]
                }
            };
            row[c::A0..c::A0 + 3].copy_from_slice(&a);
            row[c::B0..c::B0 + 3].copy_from_slice(&b);
            row[c::C0..c::C0 + 3].copy_from_slice(&cc);
            row[c::OUT0..c::OUT0 + 3].copy_from_slice(&out);
            if form != Form::Plain {
                row[PC] = FE::from(line as u64);
            }
            if form == Form::Chain {
                let fp = |r: usize| FE::from(((r / 64) as u64) << 20);
                row[CLK] = FE::from(r as u64);
                row[FP] = fp(r);
                row[PC_NEXT] = FE::from(((r + 1) % rom_rows) as u64);
                row[FP_NEXT] = fp(r + 1);
            }
            row
        })
        .collect();
    let chip: Vec<Vec<FE>> = (0..width)
        .into_par_iter()
        .map(|col| row_major.iter().map(|row| row[col]).collect())
        .collect();
    drop(row_major);
    let fetches = (rows / rom_rows) as u64;
    let mut rom: Vec<Vec<FE>> = (0..ROM_COLUMNS)
        .map(|_| Vec::with_capacity(rom_rows))
        .collect();
    for (l, line) in lines.iter().enumerate() {
        rom[ROM_PC].push(FE::from(l as u64));
        for (i, v) in line.iter().enumerate() {
            rom[1 + i].push(*v);
        }
        rom[ROM_MULT].push(FE::from(fetches.max(1)));
    }
    (chip, rom)
}

/// One prove of `form`: `(commit secs, prove secs, groups opened)`.
fn prove_once(
    form: Form,
    chip_air: &ChipAir,
    rom_air: &RomAir,
    chip: &[Vec<FE>],
    rom: &[Vec<FE>],
    log: usize,
) -> (f64, f64, usize) {
    let mut tables: Vec<CommittedTable<'_, F, E>> = vec![
        CommittedTable::new(
            chip_air.constraint_program(),
            chip_air.constraints_meta(),
            chip_air.bus_interactions(),
            chip.len(),
            log,
            Uniforms::default(),
            |col| chip[col as usize].clone(),
        )
        .expect("the chip table"),
    ];
    let mut shapes = vec![(chip.len(), log)];
    if form != Form::Plain {
        tables.push(
            CommittedTable::new(
                rom_air.constraint_program(),
                rom_air.constraints_meta(),
                rom_air.bus_interactions(),
                rom.len(),
                ROM_LOG,
                Uniforms::default(),
                |col| rom[col as usize].clone(),
            )
            .expect("the program table"),
        );
        shapes.push((rom.len(), ROM_LOG));
    }
    let config = wlfm_config(WlfmRate::Two, &shapes);
    let sizes = multilinear_block::block_groups(&shapes, config.format.stack, wlfm_group_polys())
        .expect("groups");
    let t_a = Instant::now();
    let committed = BlockCommitted::commit::<multilinear::whir_hash::WhirSponge>(
        tables,
        &sizes,
        &config,
        multilinear::whir_commit::TreeDrop::uniform(0),
        Narrowing::Wide,
        false,
    )
    .expect("phase A");
    let commit = t_a.elapsed().as_secs_f64();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    let t_b = Instant::now();
    let proved =
        multilinear_block::block_prove_on_forks::<F, E, multilinear::whir_hash::WhirSponge>(
            committed,
            &config,
            &mut transcript,
            &[],
            &[],
            &|g| g,
            &ArgueDeviation::default(),
        )
        .expect("phase B");
    let prove = t_b.elapsed().as_secs_f64();
    // Groups opened: a check that the prove ran over every group.
    (commit, prove, proved.0.columns.len())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
    v[v.len() / 2]
}

#[test]
#[ignore = "E3 timing: 2^22-row chip on the card; run on a card box with --ignored --nocapture"]
fn row_cost_fetch_and_chain() {
    let log: usize = std::env::var("ROW_COST_LOG")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(22);
    let reps: usize = std::env::var("ROW_COST_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    assert!(log >= ROM_LOG, "the chip must cover the program table");
    let options = ProofOptions::default_test_options();
    let forms = [Form::Plain, Form::Fetch, Form::Chain];
    let airs: Vec<ChipAir> = forms.iter().map(|&f| chip_air(f, &options)).collect();
    let rom_air = rom_air(&options);
    let cols: Vec<Columns> = forms.iter().map(|&f| columns(f, log)).collect();
    let _card = super::device_permit::hold_labeled("row_cost");
    eprintln!(
        "ROWCOST log={log} reps={reps} widths plain={} fetch={}+rom{} chain={}+rom{} \
         interactions plain={} fetch={}+1 chain={}+1",
        cols[0].0.len(),
        cols[1].0.len(),
        ROM_COLUMNS,
        cols[2].0.len(),
        ROM_COLUMNS,
        airs[0].bus_interactions().len(),
        airs[1].bus_interactions().len(),
        airs[2].bus_interactions().len(),
    );
    // Warm-up (one of each), then `reps` rounds alternating the forms.
    let mut totals: Vec<Vec<f64>> = vec![Vec::new(); 3];
    for rep in 0..=reps {
        for (k, &form) in forms.iter().enumerate() {
            let (chip, rom) = &cols[k];
            let (commit, prove, groups) = prove_once(form, &airs[k], &rom_air, chip, rom, log);
            eprintln!(
                "ROWCOST rep={rep} form={form:?} commit={commit:.3} prove={prove:.3} \
                 total={:.3} groups={groups}{}",
                commit + prove,
                if rep == 0 { " (warm-up)" } else { "" }
            );
            if rep > 0 {
                totals[k].push(commit + prove);
            }
        }
    }
    let m: Vec<f64> = totals.into_iter().map(median).collect();
    eprintln!(
        "ROWCOST median total plain={:.3} fetch={:.3} chain={:.3} ratio fetch={:.3} chain={:.3}",
        m[0],
        m[1],
        m[2],
        m[1] / m[0],
        m[2] / m[0]
    );
}
