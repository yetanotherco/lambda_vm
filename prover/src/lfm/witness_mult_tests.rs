//! Witness multiplicities (`WlfmLevers::witness_mult`, `SOUNDNESS.md` §8): the
//! program-side premises (the sink, one send slot an address) and the rule
//! that picks the free columns. No proof here: the proving forgeries (a wrong
//! count, a read with no write, the lanes self-cancel and its gate's mutation)
//! are the box request in `thoughts/zf/codex/out-designB-mult.md`.

use math::field::traits::IsPrimeField;
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};

use crate::tables::types::{BusId, FE, GoldilocksField};

use super::airs::LfmAirs;
use super::b3l_tables::{
    B2L_HEAD_NAME, B3lAirs, B3lShape, CAP_NAME, CAP_READ_NAME, HEAD_NAME, MUX_NAME,
};
use super::builder::{Felt, LfmBuilder};
use super::compiler::{ColumnGroup, LfmColumnGroups, LfmProgram, compile, emit_rows};
use super::instr::{
    Addr, B2lCv, B2lHalf, B2lOperands, B3lBlock, B3lCv, B3lOperands, B3lReversed, BaseOp,
    CapTableOperands, ExtOp, Instr,
};
use super::layout;
use super::validator::{LfmViolation, check_witness_mult, mult_columns, send_slots, validate};
use super::wlfm::{digested_columns, whir_lfm_airs_with, witness_mult_columns};

/// A value through every send-carrying LFM chip the leaf uses: constants, a
/// base op, an unpack and a pack (the lanes chip's both directions), a
/// decomposition, a select, published.
fn program(witness_mult: bool) -> LfmProgram {
    let mut b = LfmBuilder::new();
    if witness_mult {
        b = b.with_witness_mult();
    }
    let x = b.felt_const(FE::from(5u64));
    let y = b.felt_const(FE::from(7u64));
    let s = b.add(x, y);
    let lanes = b.unpack(s.as_cell());
    let w = b.pack_word(lanes);
    let bits = b.bit_dec(Felt(w.0), 4);
    let (l, r) = b.select(bits[0], x.as_cell(), y.as_cell());
    b.public(w);
    b.public(l);
    b.public(r);
    compile(b.finish())
}

/// An honest program under the lever passes the plain validator and the
/// witness premises; today's program (address 0 a real cell) fails the sink.
#[test]
fn the_sink_holds_only_under_the_lever() {
    let wm = program(true);
    validate(&wm).expect("admissible");
    check_witness_mult(&wm).expect("the sink and one send slot an address");
    let today = program(false);
    validate(&today).expect("admissible");
    assert_eq!(check_witness_mult(&today), Err(LfmViolation::SinkWritten));
}

/// ★ A second send slot at a live address is refused, padding rows
/// included: a padding row given a constant's address could send a forged
/// word there with a free count.
#[test]
fn a_second_send_slot_is_refused() {
    let mut wm = program(true);
    let g = &mut wm.groups.const_;
    assert!(
        g.padded_rows > g.real_rows,
        "the constants have a padding row"
    );
    let live = *g.at(0, layout::const_::ADDR);
    let pad = g.real_rows;
    g.set(pad, layout::const_::ADDR, live);
    assert!(matches!(
        check_witness_mult(&wm),
        Err(LfmViolation::DoubleSendSlot {
            chip: "LFM_CONST",
            ..
        })
    ));
}

/// Two compressions under the lever: the first with its tail and reversed digest (all seven send
/// slots live), the second without (its tail and reversed slots at address 0), each output read.
fn b2l_program() -> LfmProgram {
    use super::builder::{B2Cv, B2Half};
    let mut b = LfmBuilder::new().with_witness_mult();
    let z = b.digest_const([FE::zero(); 4]).as_cell();
    let outlen = super::b3l_tables::b2l_outlen() as u8;
    let halves = || [B2Half::Lanes([z; 4]), B2Half::Lanes([z; 4])];
    let full = b.b2_compress(outlen, B2Cv::Iv, halves(), 128, true, true, true);
    let bare = b.b2_compress(outlen, B2Cv::Iv, halves(), 128, true, false, false);
    for c in full.words.into_iter().chain(bare.words) {
        b.public(c);
    }
    b.public(full.tail.expect("a tail"));
    for c in full.rev.expect("a reversed digest") {
        b.public(c);
    }
    compile(b.finish())
}

/// ★ `B2L_HEAD`'s seven send slots are counted: the honest program passes the premises, and a
/// live address of the first head (an output word, its tail, a reversed word) given to a slot of
/// the second (an output slot, the absent tail's, the absent reversed word's) is two send slots at
/// one address, refused. Without them a second head could send a forged word at a live address
/// with a free count.
#[test]
fn b2l_duplicate_send_slot_is_refused() {
    use super::blake2b_lean::head as h;
    let honest = b2l_program();
    validate(&honest).expect("admissible");
    check_witness_mult(&honest).expect("the sink and one send slot an address");
    assert_eq!(honest.groups.b2l.real_rows, 2);
    for (from, to) in [
        (h::OADDR, h::OADDR + 1),
        (h::TADDR, h::TADDR),
        (h::RADDR + 1, h::RADDR),
    ] {
        let mut forged = b2l_program();
        let g = &mut forged.groups.b2l;
        let live = *g.at(0, from);
        assert_ne!(live, FE::zero(), "column {from} of the first head is live");
        g.set(1, to, live);
        assert!(
            matches!(
                check_witness_mult(&forged),
                Err(LfmViolation::DoubleSendSlot {
                    chip: "B2L_HEAD",
                    ..
                })
            ),
            "column {from} of the first head copied to column {to} of the second"
        );
    }
}

/// ★ An Unpack row's word address is a RECEIVE address: it counts as a send
/// slot only on Pack rows (the gate zeroes its count elsewhere). Counted on
/// every row, the honest program would read as a double write.
#[test]
fn the_lanes_slots_follow_the_mode() {
    let wm = program(true);
    let g = &wm.groups.lanes;
    let unpack = (0..g.real_rows)
        .find(|&r| *g.at(r, layout::lanes::MODE_UNPACK) == FE::one())
        .expect("an unpack row");
    assert_ne!(*g.at(unpack, layout::lanes::WORD_ADDR), FE::zero());
    check_witness_mult(&wm).expect("the word slot of an unpack row is not a send slot");
}

/// The AIRs a level takes from the process's one set are the ones built for its shape: names,
/// widths, interactions, constraint metadata and captured programs, table for table, on the second
/// taking as on the first.
#[test]
fn a_levels_airs_are_the_ones_built_for_it() {
    let options = super::wlfm::air_options();
    let same = |a: &[super::airs::DynLfmAir<'_>], b: &[super::airs::DynLfmAir<'_>], what: &str| {
        assert_eq!(a.len(), b.len(), "{what}");
        for (a, b) in a.iter().zip(b) {
            let name = a.name();
            assert_eq!(name, b.name(), "{what}");
            assert_eq!(a.trace_layout(), b.trace_layout(), "{what} {name}");
            let (p, q) = (a.options(), b.options());
            assert_eq!(format!("{p:?}"), format!("{q:?}"), "{what} {name}");
            assert_eq!(
                a.num_precomputed_columns(),
                b.num_precomputed_columns(),
                "{what} {name}"
            );
            assert_eq!(a.bus_interactions(), b.bus_interactions(), "{what} {name}");
            assert_eq!(a.constraints_meta(), b.constraints_meta(), "{what} {name}");
            let (p, q) = (a.constraint_program(), b.constraint_program());
            assert_eq!(format!("{p:?}"), format!("{q:?}"), "{what} {name}");
        }
    };
    for _ in 0..2 {
        for wm in [false, true] {
            let made = super::wlfm::level_lfm_airs(wm);
            let alone = whir_lfm_airs_with(&options, wm);
            same(&made.air_refs(), &alone.air_refs(), &format!("chips, {wm}"));
        }
        let mut shapes = vec![
            B3lShape::default(),
            B3lShape::of_rows(1, 0, 0, 0),
            B3lShape::of_rows(3, 5, 0, 2),
            B3lShape::of_rows(1 << 17, 1 << 21, 1 << 20, 9),
        ];
        // BLAKE2b's rounds, heads and spread table exist only in a build with that hash.
        if cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) {
            for (b3, b2) in [(0, 1), (0, 1 << 17), (3, 1 << 14)] {
                let shape = B3lShape::of_rows_with_tail(b3, b2, 5, 0, 2, false, None);
                assert!(shape.has_spread() && !shape.b2l_rounds().is_empty());
                shapes.push(shape);
            }
        }
        for shape in shapes {
            let (made, alone) = (B3lAirs::of_level(&shape), B3lAirs::new(&shape, &options));
            same(&made.refs(), &alone.refs(), &format!("{shape:?}"));
        }
    }
}

/// The free columns, derived from each chip's bus, are exactly the
/// validator's list of send counts; the gate only adds constraints.
#[test]
fn the_free_columns_are_the_send_counts() {
    let wm = program(true);
    let airs = whir_lfm_airs_with(&super::wlfm::air_options(), true);
    let today = LfmAirs::new(
        &[[0u8; 32]; super::airs::NUM_LFM_CHIPS],
        &super::wlfm::air_options(),
    );
    let lists = mult_columns(&wm.groups);
    for (air, base) in airs.air_refs().into_iter().zip(today.air_refs()) {
        let count = air.num_precomputed_columns();
        let free = witness_mult_columns(air.bus_interactions(), count).expect("send counts only");
        let name = air.name();
        if let Some((_, _, want)) = lists.iter().find(|(chip, _, _)| *chip == name) {
            let mut want = want.clone();
            want.sort_unstable();
            assert_eq!(free, want, "{name}");
        } else {
            assert!(free.is_empty(), "{name}");
        }
        let kept = digested_columns(true, air.bus_interactions(), count).expect("kept");
        assert_eq!(kept.len() + free.len(), count, "{name}");
        assert_eq!(
            digested_columns(false, base.bus_interactions(), count).expect("all"),
            (0..count).collect::<Vec<_>>()
        );
    }
}

// =========================================================================
// F3: the row layout behind (U′), read through the AIR's own interactions
// =========================================================================

/// Every chip's AIR as the verifier builds it under the lever: its name, its
/// bus interactions and its preprocessed prefix count. The fixed chips from
/// [`whir_lfm_airs_with`], the lean tables from [`B3lAirs`] (one chunk of
/// each), and `B2L_HEAD` from the function [`B3lAirs`] builds it from (its
/// chunks exist only under a BLAKE2b feature).
pub(super) fn chip_airs() -> Vec<(String, Vec<BusInteraction>, usize)> {
    let options = super::wlfm::air_options();
    let fixed = whir_lfm_airs_with(&options, true);
    // The BLAKE2b fields exist only under a BLAKE2b feature; the update fills them there.
    #[allow(clippy::needless_update)]
    let shape = B3lShape {
        rounds: vec![16],
        heads: vec![16],
        muxes: vec![16],
        caps: vec![16],
        cap_reads: vec![16],
        ..Default::default()
    };
    let lean = B3lAirs::new(&shape, &options);
    let mut out: Vec<_> = fixed
        .air_refs()
        .into_iter()
        .chain(lean.refs())
        .map(|a| {
            (
                a.name().to_string(),
                a.bus_interactions().to_vec(),
                a.num_precomputed_columns(),
            )
        })
        .collect();
    if !out.iter().any(|(name, ..)| name == B2L_HEAD_NAME) {
        out.push((
            B2L_HEAD_NAME.to_string(),
            super::blake2b_lean::head_interactions(),
            super::blake2b_lean::head::PREP_WIDTH,
        ));
    }
    out
}

/// The instruction group a chip's AIR reads its prefix from; `None` for a
/// chip with no program group (the range table, the round and byte tables).
pub(super) fn group_of<'a>(g: &'a LfmColumnGroups, name: &str) -> Option<&'a ColumnGroup> {
    Some(match name {
        "LFM_CONST" => &g.const_,
        "LFM_BALU" => &g.balu,
        "LFM_XALU" => &g.xalu,
        "LFM_SELECT" => &g.select,
        "LFM_BITDEC" => &g.bitdec,
        "LFM_LANES" => &g.lanes,
        "LFM_HINT" => &g.hint,
        "LFM_PUBLIC" => &g.public,
        HEAD_NAME => &g.b3l,
        MUX_NAME => &g.mux,
        CAP_NAME => &g.cap,
        CAP_READ_NAME => &g.cap_read,
        B2L_HEAD_NAME => &g.b2l,
        _ => return None,
    })
}

pub(super) fn is_mem(i: &BusInteraction) -> bool {
    i.bus_id == u64::from(BusId::LfmMem)
}

/// The address column of an `LfmMem` token: its first value, one column
/// taken as it is. Any other form fails the test (a new form needs a look).
pub(super) fn addr_column(name: &str, i: &BusInteraction) -> usize {
    match i.values.first() {
        Some(BusValue::Packed {
            start_column,
            packing: Packing::Direct,
        }) => *start_column,
        Some(BusValue::Linear(terms)) => match terms.as_slice() {
            [
                LinearTerm::Column {
                    coefficient: 1,
                    column,
                },
            ]
            | [
                LinearTerm::ColumnUnsigned {
                    coefficient: 1,
                    column,
                },
            ] => *column,
            _ => panic!("{name}: an LfmMem address that is not one column"),
        },
        _ => panic!("{name}: an LfmMem address that is not one column"),
    }
}

fn canonical(v: &FE) -> u64 {
    GoldilocksField::canonical(v.value())
}

/// One instance of every [`Instr`] variant (every ALU op, both lanes modes,
/// each compression's optional outputs on and off, a partial and a full
/// decomposition), its reads and its writes all distinct and nonzero.
fn instances() -> Vec<Instr> {
    let (mut read, mut write) = (0u64, 1u64 << 20);
    let mut r = || {
        read += 1;
        Addr(read)
    };
    let mut w = || {
        write += 1;
        Addr(write)
    };
    let mut v = vec![Instr::Const {
        out: w(),
        value: [FE::from(3u64); 4],
        mult: 2,
    }];
    for op in BASE_OPS {
        v.push(Instr::BaseAlu {
            op,
            out: w(),
            a: r(),
            b: r(),
            c: if op == BaseOp::MulAdd { r() } else { Addr(0) },
            mult: 1,
        });
    }
    for op in EXT_OPS {
        v.push(Instr::ExtAlu {
            op,
            out: w(),
            a: r(),
            b: r(),
            c: if op == ExtOp::MulAdd { r() } else { Addr(0) },
            mult: 1,
        });
    }
    v.push(Instr::Select {
        bit: r(),
        out_l: w(),
        out_r: w(),
        in_l: r(),
        in_r: r(),
        mult_l: 1,
        mult_r: 2,
    });
    v.push(Instr::Mux {
        bit: r(),
        out: w(),
        in_l: r(),
        in_r: r(),
        mult: 1,
    });
    v.push(Instr::CapTable(Box::new(CapTableOperands {
        tag: 0,
        nodes: vec![r(), r(), r()],
        handle: w(),
        handle_mult: 2,
    })));
    v.push(Instr::CapRead {
        handle: r(),
        index: r(),
        out: w(),
        mult: 1,
    });
    v.push(Instr::BitDec {
        input: r(),
        bits: (0..layout::bitdec::NUM_BITS).map(|_| (w(), 1)).collect(),
        halves: Some([(w(), 1), (w(), 1)]),
    });
    v.push(Instr::BitDec {
        input: r(),
        bits: vec![(w(), 1), (w(), 0), (w(), 3)],
        halves: None,
    });
    v.push(Instr::Hint {
        arena: 0,
        index: 0,
        out: w(),
        mult: 1,
    });
    v.push(Instr::Pack {
        lanes: [r(), r(), r(), r()],
        out: w(),
        mult: 1,
    });
    v.push(Instr::Unpack {
        input: r(),
        outs: [w(), w(), w(), w()],
        mults: [1, 2, 0, 1],
    });
    use layout::b3l::{DIGEST_WORDS, FELT_WORDS, LANE_WORDS};
    for (iv, lanes, rev) in (0..8).map(|k| (k & 1 == 0, k & 2 == 0, k & 4 == 0)) {
        let cv = if iv {
            B3lCv::Iv
        } else {
            B3lCv::Words(core::array::from_fn(|_| r()))
        };
        let block = if lanes {
            B3lBlock::Lanes(core::array::from_fn::<_, LANE_WORDS, _>(|_| r()))
        } else {
            B3lBlock::Felts(core::array::from_fn::<_, FELT_WORDS, _>(|_| r()))
        };
        let rev = rev.then(|| B3lReversed {
            outs: core::array::from_fn::<_, DIGEST_WORDS, _>(|_| w()),
            mults: [1; DIGEST_WORDS],
        });
        v.push(Instr::B3l(Box::new(B3lOperands {
            cv,
            block,
            block_len: 64,
            flags: 0,
            outs: core::array::from_fn(|_| w()),
            mults: [1; DIGEST_WORDS],
            rev,
        })));
    }
    for full in [false, true] {
        let cv = if full {
            B2lCv::Words(core::array::from_fn(|_| r()))
        } else {
            B2lCv::Iv
        };
        let lanes = B2lHalf::Lanes(core::array::from_fn(|_| r()));
        let felts = B2lHalf::Felts(core::array::from_fn(|_| r()));
        v.push(Instr::B2l(Box::new(B2lOperands {
            outlen: if full { 40 } else { 32 },
            cv,
            halves: if full { [felts, lanes] } else { [lanes, felts] },
            t: 128,
            ctr: full.then(&mut r),
            last: full,
            outs: core::array::from_fn(|_| w()),
            mults: [1; 4],
            tail: full.then(|| (w(), 1)),
            rev: full.then(|| B3lReversed {
                outs: core::array::from_fn(|_| w()),
                mults: [1; DIGEST_WORDS],
            }),
        })));
    }
    v.push(Instr::Public {
        addr: r(),
        index: 0,
    });
    v
}

const BASE_OPS: [BaseOp; 5] = [
    BaseOp::Add,
    BaseOp::Sub,
    BaseOp::Mul,
    BaseOp::Div,
    BaseOp::MulAdd,
];
const EXT_OPS: [ExtOp; 6] = [
    ExtOp::Add,
    ExtOp::Sub,
    ExtOp::Mul,
    ExtOp::Div,
    ExtOp::MulAdd,
    ExtOp::MulBase,
];

/// Each variant's ordinal. Exhaustive on purpose: a new [`Instr`],
/// [`BaseOp`] or [`ExtOp`] variant stops this compiling until
/// [`instances`] has one.
fn variant(i: &Instr) -> usize {
    match i {
        Instr::Const { .. } => 0,
        Instr::BaseAlu { op, .. } => {
            1 + match op {
                BaseOp::Add | BaseOp::Sub | BaseOp::Mul | BaseOp::Div | BaseOp::MulAdd => 0,
            }
        }
        Instr::ExtAlu { op, .. } => {
            2 + match op {
                ExtOp::Add
                | ExtOp::Sub
                | ExtOp::Mul
                | ExtOp::Div
                | ExtOp::MulAdd
                | ExtOp::MulBase => 0,
            }
        }
        Instr::Select { .. } => 3,
        Instr::Mux { .. } => 4,
        Instr::CapTable(_) => 5,
        Instr::CapRead { .. } => 6,
        Instr::BitDec { .. } => 7,
        Instr::Hint { .. } => 8,
        Instr::Pack { .. } => 9,
        Instr::Unpack { .. } => 10,
        Instr::B3l(_) => 11,
        Instr::B2l(_) => 12,
        Instr::Public { .. } => 13,
    }
}
const VARIANTS: usize = 14;

/// Lay `instrs` out and read every `LfmMem` interaction of every chip off
/// the rows, taking each address column from the AIR. Returns the nonzero
/// addresses of the send slots that can carry a count and of the live
/// receives. On the way it checks, row by row:
/// - every send count is one preprocessed column;
/// - a send whose address column is also a live receive's on that row (the
///   lanes chip's other mode) is the lanes chip's, and its count there is 0;
/// - a padding row sends only at 0 and receives nothing;
/// - a live receive's gate is 1.
fn layout_addresses(
    instrs: &[Instr],
    airs: &[(String, Vec<BusInteraction>, usize)],
) -> (Vec<u64>, Vec<u64>) {
    let groups = emit_rows(instrs, 0, 0).finish();
    let (mut sent, mut received) = (Vec::new(), Vec::new());
    for (name, interactions, count) in airs {
        let mem: Vec<&BusInteraction> = interactions.iter().filter(|i| is_mem(i)).collect();
        let Some(g) = group_of(&groups, name) else {
            continue;
        };
        assert_eq!(g.width, *count, "{name}: the group is the AIR's prefix");
        for row in 0..g.padded_rows {
            let real = row < g.real_rows;
            let gate = |i: &BusInteraction| {
                i.multiplicity.evaluate_with::<GoldilocksField, _>(|c| {
                    assert!(c < g.width, "{name}: a receive gate outside the prefix");
                    *g.at(row, c)
                })
            };
            for i in &mem {
                let col = addr_column(name, i);
                assert!(col < g.width, "{name}: an address outside the prefix");
                let a = canonical(g.at(row, col));
                if i.is_sender {
                    let Multiplicity::Column(m) = i.multiplicity else {
                        panic!("{name}: a send count that is not one column");
                    };
                    assert!(m < g.width, "{name}: a send count outside the prefix");
                    let read_here = mem.iter().any(|r| {
                        !r.is_sender && addr_column(name, r) == col && gate(r) != FE::zero()
                    });
                    if read_here {
                        assert_eq!(
                            name, "LFM_LANES",
                            "{name} row {row}: a send address column holds a read"
                        );
                        assert_eq!(*g.at(row, m), FE::zero(), "{name} row {row}");
                        continue;
                    }
                    if a != 0 {
                        assert!(real, "{name}: padding row {row} sends at {a}");
                        sent.push(a);
                    }
                } else {
                    let on = gate(i);
                    if on != FE::zero() {
                        assert!(real, "{name}: padding row {row} receives");
                        assert_eq!(on, FE::one(), "{name} row {row}: a receive gate");
                        received.push(a);
                    }
                }
            }
        }
    }
    sent.sort_unstable();
    received.sort_unstable();
    (sent, received)
}

fn sorted(addrs: Vec<Addr>) -> Vec<u64> {
    let mut v: Vec<u64> = addrs.into_iter().map(|a| a.0).collect();
    v.sort_unstable();
    v
}

/// ★ F3, (U′) from the layout: for one instance of every instruction, alone
/// and all in one program (both lanes modes in one group), the send slots
/// that can carry a count hold exactly its writes, each once, and the live
/// receives exactly its reads. So no send address column holds a read, no
/// address has a second slot, and padding sends only at the sink.
#[test]
fn every_instruction_sends_only_its_writes() {
    let airs = chip_airs();
    let all = instances();
    let mut seen = [false; VARIANTS];
    for instr in &all {
        seen[variant(instr)] = true;
        let (sent, received) = layout_addresses(std::slice::from_ref(instr), &airs);
        assert_eq!(sent, sorted(instr.writes()), "{instr:?}: send slots");
        assert_eq!(received, sorted(instr.reads()), "{instr:?}: receives");
    }
    assert!(
        seen.iter().all(|&s| s),
        "an instruction variant has no instance"
    );
    let (sent, received) = layout_addresses(&all, &airs);
    assert_eq!(sent, sorted(all.iter().flat_map(Instr::writes).collect()));
    assert_eq!(
        received,
        sorted(all.iter().flat_map(Instr::reads).collect())
    );
    let mut once = sent.clone();
    once.dedup();
    assert_eq!(once, sent, "an address with two send slots");
}

/// ★ F3, the validator's hand list: `send_slots` (what `check_witness_mult`
/// counts) names, per chip and over the same group, exactly the AIR's `LfmMem`
/// send address columns, gated exactly where the column is also a receive
/// address (the lanes chip), and its gate is 1 on a real row exactly when no
/// receive at that column is live there. A chip with no slot list sends
/// nothing on `LfmMem`.
#[test]
fn the_validators_send_slots_are_the_airs() {
    let airs = chip_airs();
    let groups = emit_rows(&instances(), 0, 0).finish();
    let slots = send_slots(&groups);
    for (chip, ..) in &slots {
        assert!(airs.iter().any(|(name, ..)| name == chip), "{chip}: no AIR");
    }
    for (name, interactions, _) in &airs {
        let mem: Vec<&BusInteraction> = interactions.iter().filter(|i| is_mem(i)).collect();
        let mut senders: Vec<usize> = mem
            .iter()
            .filter(|i| i.is_sender)
            .map(|i| addr_column(name, i))
            .collect();
        senders.sort_unstable();
        let receives: Vec<&BusInteraction> = mem.iter().copied().filter(|i| !i.is_sender).collect();
        let Some((_, group, list)) = slots.iter().find(|(chip, ..)| chip == name) else {
            assert!(
                senders.is_empty(),
                "{name}: sends on LfmMem with no slot list"
            );
            continue;
        };
        let own = group_of(&groups, name).expect("a slot list has a group");
        assert!(std::ptr::eq(*group, own), "{name}: the slot list's group");
        let mut cols: Vec<usize> = list.iter().map(|&(c, _)| c).collect();
        cols.sort_unstable();
        assert_eq!(cols, senders, "{name}: send address columns");
        for &(col, gate) in list {
            let shared: Vec<&BusInteraction> = receives
                .iter()
                .copied()
                .filter(|r| addr_column(name, r) == col)
                .collect();
            assert_eq!(gate.is_some(), !shared.is_empty(), "{name} column {col}");
            let Some(gate) = gate else { continue };
            assert!(own.real_rows > 1, "{name}: rows of both modes");
            for row in 0..own.real_rows {
                let read = shared.iter().any(|r| {
                    r.multiplicity
                        .evaluate_with::<GoldilocksField, _>(|c| *own.at(row, c))
                        != FE::zero()
                });
                assert_eq!(*own.at(row, gate) == FE::one(), !read, "{name} row {row}");
            }
        }
    }
    // The gate that makes those slots counts on their mode's rows only is on under the lever.
    assert!(super::chips::lanes::constraints(true).gate);
    assert!(!super::chips::lanes::constraints(false).gate);
}
