//! The width-16 socket wired into the machine: `Instr::Hash16` from the
//! builder through compilation, admission, both execution schedules and the
//! `LFM_HASH` trace, under `HasherKind::Poseidon1W16`.

use crate::tables::types::FE;
use crypto::hash::poseidon1_w16 as p1;

use super::builder::{Cell, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::executor::{LfmExecError, execute_serial, execute_with_merged_levels};
use super::hash::HasherKind;
use super::validator::{LfmViolation, validate};

fn word(seed: u64) -> [FE; 4] {
    core::array::from_fn(|i| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i as u64))
}

/// Two chained width-16 permutations over constant cells, the first's cell 0
/// read twice and every output cell of the second published, so the
/// multiplicities are 2, 0, 0, 0 and then 1, 1, 1, 1. Returns the program and
/// the host's expected outputs of both rows.
fn chained_program() -> (LfmProgram, [FE; 16], [FE; 16]) {
    let mut b = LfmBuilder::new();
    let ins: [Cell; 4] = core::array::from_fn(|k| b.digest_const(word(k as u64 + 1)).as_cell());
    let first = b.hash16(ins);
    let zero = b.digest_const([FE::zero(); 4]).as_cell();
    let second = b.hash16([first[0], zero, first[0], ins[3]]);
    for c in second {
        b.public(c);
    }
    let program = compile(b.finish());

    let mut s0 = [FE::zero(); 16];
    for k in 0..4 {
        s0[4 * k..4 * k + 4].copy_from_slice(&word(k as u64 + 1));
    }
    let o0 = p1::permute(s0);
    let mut s1 = [FE::zero(); 16];
    s1[0..4].copy_from_slice(&o0[0..4]);
    s1[8..12].copy_from_slice(&o0[0..4]);
    s1[12..16].copy_from_slice(&word(4));
    (program, o0, p1::permute(s1))
}

#[test]
fn a_width16_row_under_a_twelve_felt_hasher_is_refused() {
    let (program, _, _) = chained_program();
    let err = execute_serial(&program, &[], &HasherKind::Test).map(|_| ());
    assert!(
        matches!(err, Err(LfmExecError::HasherRejected(_))),
        "{err:?}"
    );
}

#[test]
fn a_twelve_felt_row_under_the_socket_is_refused() {
    let mut b = LfmBuilder::new();
    let a = b.digest_const(word(1));
    let c = b.digest_const(word(2));
    let d = b.compress(a, c);
    b.public(d.as_cell());
    let program = compile(b.finish());
    assert!(!program.hash16());
    let err = execute_serial(&program, &[], &HasherKind::Poseidon1W16).map(|_| ());
    assert!(
        matches!(err, Err(LfmExecError::HasherRejected(_))),
        "{err:?}"
    );
}

/// The socket review's A2: under the width-16 socket the twelve-felt contract
/// hands out no hash at all — every hashing method refuses, so no host caller
/// can take an unproved twelve-felt Poseidon1 value for a proved one. (The
/// executor never gets that far: `admits` refuses the row first, as
/// [`a_twelve_felt_row_under_the_socket_is_refused`] shows.)
#[test]
fn the_twelve_felt_contract_hands_out_no_hash_under_the_socket() {
    use super::hash::LfmHasher;
    let h = HasherKind::Poseidon1W16;
    let w = word(3);
    type Call = fn(HasherKind, [FE; 4]);
    let calls: [(&str, Call); 4] = [
        ("permute", |h, _| {
            let _ = h.permute([FE::zero(); 12]);
        }),
        ("compress", |h, w| {
            let _ = h.compress(&w, &w);
        }),
        ("transcript", |h, w| {
            let _ = h.transcript(&w, &w);
        }),
        ("leaf", |h, w| {
            let _ = h.leaf(&w, &w);
        }),
    ];
    for (what, call) in calls {
        assert!(
            std::panic::catch_unwind(move || call(h, w)).is_err(),
            "{what} returned a twelve-felt hash under the socket"
        );
    }
}

/// A2's reachability, driven: every production entry point that hashes a
/// twelve-felt row with a program's hasher, handed a twelve-felt row of each
/// mode under the width-16 socket, refuses it as a TYPED error and never reaches
/// the refusing `permute` (a panic here fails the test).
///
/// - The executor, under all three schedules: `hash_compute` reads `mode_iv`
///   (the zero IV), then `admits` refuses before any hashing method runs.
/// - The trace filler over twelve-felt records (a twelve-felt execution's) handed the
///   socket's hasher: its socket arm fills no witness and hashes nothing.
///
/// The other callers of the twelve-felt contract are not production entry
/// points with a program's hasher: the host block transcript is pinned to
/// `BLOCK_HASHER` at compile time (`hash_pin`), and `fixture`'s host sponge and
/// tree serve the fixture programs and the suites only.
#[test]
fn no_production_entry_point_reaches_the_twelve_felt_hash_under_the_socket() {
    use super::executor::execute;
    use super::trace::build_traces_with_hasher;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let programs: Vec<(&str, LfmProgram)> = vec![
        ("compress", {
            let mut b = LfmBuilder::new();
            let a = b.digest_const(word(1));
            let c = b.digest_const(word(2));
            let d = b.compress(a, c);
            b.public(d.as_cell());
            compile(b.finish())
        }),
        ("transcript", {
            let mut b = LfmBuilder::new();
            let a = b.digest_const(word(3));
            let c = b.digest_const(word(4));
            let d = b.transcript_step(a, c);
            b.public(d.as_cell());
            compile(b.finish())
        }),
        ("leaf", {
            let mut b = LfmBuilder::new();
            let a = b.digest_const(word(5));
            let f = b.digest_const(word(6)).as_cell();
            let d = b.leaf(a, f);
            b.public(d.as_cell());
            compile(b.finish())
        }),
        ("permute", {
            let mut b = LfmBuilder::new();
            let s: [Cell; 3] =
                core::array::from_fn(|k| b.digest_const(word(7 + k as u64)).as_cell());
            let out = b.permute(s);
            b.public(out[0]);
            compile(b.finish())
        }),
    ];
    let socket = HasherKind::Poseidon1W16;
    for (mode, program) in &programs {
        assert!(!program.hash16(), "{mode}: a twelve-felt program");
        type Entry = fn(&LfmProgram, HasherKind) -> Result<(), LfmExecError>;
        let entries: [(&str, Entry); 3] = [
            ("execute (the default schedule)", |p, h| {
                execute(p, &[], &h).map(|_| ())
            }),
            ("execute_serial", |p, h| {
                execute_serial(p, &[], &h).map(|_| ())
            }),
            ("execute_with_merged_levels", |p, h| {
                execute_with_merged_levels(p, &[], &h, 1, 2).map(|_| ())
            }),
        ];
        for (entry, run) in entries {
            let got = catch_unwind(AssertUnwindSafe(|| run(program, socket)));
            assert!(
                matches!(got, Ok(Err(LfmExecError::HasherRejected(_)))),
                "{entry} on a {mode} row under the socket: {:?}",
                got.map_err(|_| "panicked")
            );
        }
        // The trace filler: twelve-felt records, the socket's hasher.
        let exec = execute_serial(program, &[], &HasherKind::Test)
            .expect("executes on a twelve-felt hasher");
        let filled = catch_unwind(AssertUnwindSafe(|| {
            build_traces_with_hasher(program, &exec.records, socket);
        }));
        assert!(
            filled.is_ok(),
            "the trace filler hashed a {mode} row under the socket"
        );
    }
}

#[test]
fn a_program_mixing_the_two_widths_is_not_admitted() {
    let mut b = LfmBuilder::new();
    let ins: [Cell; 4] = core::array::from_fn(|k| b.digest_const(word(k as u64)).as_cell());
    let out = b.hash16(ins);
    let d = b.compress(out[0].as_digest(), out[1].as_digest());
    b.public(d.as_cell());
    let program = compile(b.finish());
    assert!(matches!(
        validate(&program),
        Err(LfmViolation::MixedHashWidths { .. })
    ));
}

/// The AIR set under the socket: `LFM_HASH` is the socket's AIR, with its
/// eight interactions.
#[test]
fn the_air_set_under_the_socket_carries_the_socket_chip() {
    use super::airs::{ChipSet, LfmAirs, NUM_LFM_CHIPS};
    use super::chips::hash;
    let opts = super::proof::aggregation_wrap_options();
    let roots = [[0u8; 32]; NUM_LFM_CHIPS];
    let airs = LfmAirs::new_with_hasher(&roots, &opts, 1, HasherKind::Poseidon1W16, ChipSet::FULL);
    let names: Vec<&str> = airs.air_refs().iter().map(|a| a.name()).collect();
    assert!(names.contains(&"LFM_HASH"));
    assert_eq!(hash::num_columns(HasherKind::Poseidon1W16), 329);
    assert_eq!(hash::bus_interactions(HasherKind::Poseidon1W16).len(), 8);
    assert_eq!(HasherKind::Poseidon1W16.as_tag(), 5);
}
