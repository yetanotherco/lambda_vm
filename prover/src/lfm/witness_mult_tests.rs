//! Witness multiplicities (`WlfmLevers::witness_mult`, `SOUNDNESS.md` §8): the
//! program-side premises (the sink, one send slot an address) and the rule
//! that picks the free columns. No proof here: the proving forgeries (a wrong
//! count, a read with no write, the lanes self-cancel and its gate's mutation)
//! are the box request in `thoughts/zf/codex/out-designB-mult.md`.

use crate::tables::types::FE;

use super::airs::LfmAirs;
use super::builder::{Felt, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::layout;
use super::validator::{LfmViolation, check_witness_mult, mult_columns, validate};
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
