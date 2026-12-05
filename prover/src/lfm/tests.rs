//! Milestone A suite: the software layer round-trips — build → compile →
//! validate → execute — plus the negative paths (validator rejections,
//! executor runtime checks, compiler invariant panics).

use math::field::traits::IsPrimeField;

use crate::tables::types::{FE, GoldilocksField};

use super::builder::{LfmBuilder, LfmProgramSource};
use super::compiler::{LfmProgram, compile};
use super::executor::{LfmExecError, LfmExecution, execute};
use super::hash::TestPermutation;
use super::instr::{Addr, HashMode, Instr};
use super::layout;
use super::validator::{LfmViolation, validate};
use super::word::{LfmWord, base_word};

const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;

fn fe(v: u64) -> FE {
    FE::from(v)
}

fn run(program: &LfmProgram, arenas: &[Vec<LfmWord>]) -> LfmExecution {
    validate(program).expect("valid program");
    execute(program, arenas, &TestPermutation).expect("execution succeeds")
}

fn cell(exec: &LfmExecution, addr: Addr) -> LfmWord {
    exec.memory.get(addr).expect("cell written")
}

fn base_at(exec: &LfmExecution, addr: Addr) -> FE {
    super::word::word_as_base(&cell(exec, addr)).expect("base word")
}

// ---- base ALU ----

#[test]
fn div_zero_conventions() {
    // 0/0 = 1 (the assert mechanism's accepting case).
    let mut b = LfmBuilder::new();
    let z = b.felt_const(FE::zero());
    let q = b.div(z, z);
    let program = compile(b.finish());
    let exec = run(&program, &[]);
    assert_eq!(base_at(&exec, q.addr()), FE::one());

    // x/0 with x ≠ 0 errors.
    let mut b = LfmBuilder::new();
    let x = b.felt_const(fe(3));
    let z = b.felt_const(FE::zero());
    let _ = b.div(x, z);
    let program = compile(b.finish());
    validate(&program).expect("structurally valid");
    let err = execute(&program, &[], &TestPermutation).unwrap_err();
    assert!(matches!(err, LfmExecError::DivByZero { .. }));
}

#[test]
fn assert_lowering_pass_and_fail() {
    let mut b = LfmBuilder::new();
    let x = b.felt_const(fe(6));
    let y = b.felt_const(fe(2));
    let three = b.felt_const(fe(3));
    let q = b.mul(y, three);
    b.assert_eq(x, q);
    let program = compile(b.finish());
    run(&program, &[]); // passes

    let mut b = LfmBuilder::new();
    let x = b.felt_const(fe(6));
    let y = b.felt_const(fe(5));
    b.assert_eq(x, y);
    let program = compile(b.finish());
    let err = execute(&program, &[], &TestPermutation).unwrap_err();
    assert!(matches!(err, LfmExecError::DivByZero { .. }));
}

// ---- Fp3 ALU ----

// ---- select / bitdec ----

#[test]
fn non_boolean_select_bit_rejected() {
    let mut b = LfmBuilder::new();
    let l = b.felt_const(fe(1));
    let r = b.felt_const(fe(2));
    let two = b.felt_const(fe(2));
    let (_, _) = b.select(super::builder::Bit(two.addr()), l.as_cell(), r.as_cell());
    let program = compile(b.finish());
    let err = execute(&program, &[], &TestPermutation).unwrap_err();
    assert!(matches!(err, LfmExecError::NonBooleanBit(_)));
}

// ---- hash ----

// ---- hints / public ----

#[test]
fn arena_out_of_bounds_rejected_by_validator_and_executor() {
    let mut b = LfmBuilder::new();
    let arena = b.declare_arena(2);
    let h = b.hint_word(arena, 5); // past the declared length
    b.public(h);
    let program = compile(b.finish());
    assert_eq!(
        validate(&program).unwrap_err(),
        LfmViolation::ArenaOutOfBounds { arena: 0, index: 5 }
    );
    let err = execute(&program, &[vec![base_word(fe(1)); 2]], &TestPermutation).unwrap_err();
    assert!(matches!(err, LfmExecError::ArenaOutOfBounds { .. }));
}

// ---- validator negatives (via mutation of a valid program) ----

fn small_valid_program() -> LfmProgram {
    let mut b = LfmBuilder::new();
    let x = b.felt_const(fe(4));
    let y = b.felt_const(fe(9));
    let s = b.add(x, y);
    let p = b.mul(s, x);
    b.public(p.as_cell());
    compile(b.finish())
}

#[test]
fn validator_rejects_double_write() {
    let mut program = small_valid_program();
    // Point the mul's destination at the add's (already-written) cell.
    let add_out = program
        .instrs
        .iter()
        .find_map(|i| match i {
            Instr::BaseAlu {
                op: super::instr::BaseOp::Add,
                out,
                ..
            } => Some(*out),
            _ => None,
        })
        .unwrap();
    for i in &mut program.instrs {
        if let Instr::BaseAlu {
            op: super::instr::BaseOp::Mul,
            out,
            ..
        } = i
        {
            *out = add_out;
        }
    }
    assert_eq!(
        validate(&program).unwrap_err(),
        LfmViolation::DoubleWrite { addr: add_out.0 }
    );
    // The executor independently catches it.
    let err = execute(&program, &[], &TestPermutation).unwrap_err();
    assert_eq!(err, LfmExecError::DoubleWrite(add_out.0));
}

/// ★ The check the split memory layout made load-bearing.
///
/// The value array is zero-filled and the occupancy bit is now the ONLY thing
/// separating "never written" from "written zero" — `Option<LfmWord>` used to
/// carry that distinction inside the cell. So both halves are asserted here: a
/// genuine zero reads back as a zero, and an address no instruction has written
/// is an error rather than that same zero.
///
/// ⚠ Nothing else in the suite asserted `ReadBeforeWrite` from the executor
/// (the cycle test stops at the validator), so deleting the bit test would have
/// been silent.
#[test]
fn executor_rejects_read_before_write() {
    // A written zero is a value.
    let mut b = LfmBuilder::new();
    let z = b.felt_const(fe(0));
    let one = b.felt_const(fe(1));
    let s = b.add(z, one);
    b.public(s.as_cell());
    let program = compile(b.finish());
    let exec = run(&program, &[]);
    assert_eq!(base_at(&exec, z.addr()), fe(0), "a written zero is a value");
    assert_eq!(base_at(&exec, s.addr()), fe(1));

    // An address only a LATER instruction writes is not that zero.
    let mut program = small_valid_program();
    let mul_out = program
        .instrs
        .iter()
        .find_map(|i| match i {
            Instr::BaseAlu {
                op: super::instr::BaseOp::Mul,
                out,
                ..
            } => Some(*out),
            _ => None,
        })
        .unwrap();
    for i in &mut program.instrs {
        if let Instr::BaseAlu {
            op: super::instr::BaseOp::Add,
            a,
            ..
        } = i
        {
            *a = mul_out;
        }
    }
    let err = execute(&program, &[], &TestPermutation).unwrap_err();
    assert_eq!(err, LfmExecError::ReadBeforeWrite(mul_out.0));
}

/// An address past `num_addrs` is out of range in both directions, and the two
/// directions report differently: a read is indistinguishable from an unwritten
/// cell, a write is a caller bug the executor names.
#[test]
fn executor_rejects_addresses_outside_the_program() {
    let mut program = small_valid_program();
    let past = Addr(program.num_addrs);
    for i in &mut program.instrs {
        if let Instr::BaseAlu {
            op: super::instr::BaseOp::Add,
            a,
            ..
        } = i
        {
            *a = past;
        }
    }
    assert_eq!(
        execute(&program, &[], &TestPermutation).unwrap_err(),
        LfmExecError::ReadBeforeWrite(past.0)
    );

    let mut program = small_valid_program();
    let past = Addr(program.num_addrs);
    for i in &mut program.instrs {
        if let Instr::BaseAlu {
            op: super::instr::BaseOp::Add,
            out,
            ..
        } = i
        {
            *out = past;
        }
    }
    assert_eq!(
        execute(&program, &[], &TestPermutation).unwrap_err(),
        LfmExecError::Internal("address out of range")
    );
}

#[test]
fn validator_rejects_cycle() {
    let mut program = small_valid_program();
    for i in &mut program.instrs {
        if let Instr::BaseAlu {
            op: super::instr::BaseOp::Mul,
            out,
            a,
            ..
        } = i
        {
            *a = *out; // a := f(a) — balances for any value; must die here
        }
    }
    assert!(matches!(
        validate(&program).unwrap_err(),
        LfmViolation::CyclicRead { .. }
    ));
}

#[test]
fn validator_rejects_wrong_mult() {
    let mut program = small_valid_program();
    for i in &mut program.instrs {
        if let Instr::Const { mult, .. } = i {
            *mult += 1;
            break;
        }
    }
    assert!(matches!(
        validate(&program).unwrap_err(),
        LfmViolation::MultMismatch { .. }
    ));
}

#[test]
fn validator_rejects_non_one_hot_selector() {
    let mut program = small_valid_program();
    // Turn a second selector on in the first real BALU row.
    program.groups.balu.set(0, layout::balu::SEL_SUB, FE::one());
    assert_eq!(
        validate(&program).unwrap_err(),
        LfmViolation::NonOneHotSelector {
            chip: "LFM_BALU",
            row: 0
        }
    );
}

#[test]
fn validator_rejects_dirty_padding() {
    let mut program = small_valid_program();
    let row = program.groups.balu.real_rows; // first padding row
    program.groups.balu.set(row, layout::balu::MULT, fe(1));
    assert_eq!(
        validate(&program).unwrap_err(),
        LfmViolation::DirtyPadding {
            chip: "LFM_BALU",
            row
        }
    );
}

/// Check 9 at the level it operates: a multiplicity column of the COMMITTED
/// group, with the instruction list left honest.
///
/// `p − 1` is what `−1` looks like as a canonical field element, and a
/// negative send is the one stray multiplicity the LogUp count argument cannot
/// catch: it cancels an honest write instead of adding an unmatched token.
#[test]
fn validator_rejects_negative_multiplicity() {
    let mut program = small_valid_program();
    // Honest-path control: the program is otherwise admissible, so the
    // rejection below is about the multiplicity and nothing else.
    validate(&program).expect("the untampered program must pass admission");

    program
        .groups
        .const_
        .set(0, layout::const_::MULT, fe(GOLDILOCKS_P - 1));
    assert!(
        matches!(
            validate(&program).unwrap_err(),
            LfmViolation::MultOutOfRange {
                chip: "LFM_CONST",
                row: 0,
                col: layout::const_::MULT,
                ..
            }
        ),
        "a field-negative multiplicity must fail admission"
    );
}

/// The bound is a bound, not merely a sign test: a multiplicity far above any
/// read count the program can emit is rejected even though it is positive.
#[test]
fn validator_rejects_oversized_multiplicity() {
    let mut program = small_valid_program();
    validate(&program).expect("the untampered program must pass admission");

    program.groups.balu.set(0, layout::balu::MULT, fe(1 << 40));
    assert!(matches!(
        validate(&program).unwrap_err(),
        LfmViolation::MultOutOfRange {
            chip: "LFM_BALU",
            row: 0,
            ..
        }
    ));
}

/// The forgery this pair of checks exists for: a `Compress` row whose two
/// *spare* output slots carry a `−1` / `+1` pair aimed at one address.
///
/// `Instr::writes()` hides those slots for `Compress`, so checks 1 and 4 never
/// look at them — yet `emit_column_groups` copies them into the committed
/// group and `chips::hash` sends all three slots gated only by their own
/// `MULT`, with no mode factor. The negative send cancels the victim cell's
/// honest write and the positive one re-supplies it with the row's own
/// permutation output, so the token count is preserved exactly and the reader
/// observes a word nobody committed. This was executed end to end against the
/// real prover and verifier, and accepted, before these checks existed.
#[test]
fn validator_rejects_compress_ghost_slot_forgery() {
    let konst = |out: u64, v: u64| Instr::Const {
        out: Addr(out),
        value: [fe(v), FE::zero(), FE::zero(), FE::zero()],
        mult: 0,
    };
    let source = LfmProgramSource {
        instrs: vec![
            konst(0, 1),
            konst(1, 2),
            konst(2, 3), // the victim: a program constant the ghost pair replaces
            Instr::Hash {
                mode: HashMode::Compress,
                ins: [Addr(0), Addr(1), Addr(0)],
                outs: [Addr(3), Addr(2), Addr(2)],
                mults: [0, GOLDILOCKS_P - 1, 1],
            },
            Instr::Public {
                addr: Addr(2),
                index: 0,
            },
        ],
        num_addrs: 4,
        read_counts: vec![1, 1, 1, 0],
        arena_schema: Default::default(),
        public_len: 1,
    };
    let mut program = compile(source);

    // Leg 1: the point check on `instr.rs`'s placeholder convention.
    assert_eq!(
        validate(&program).unwrap_err(),
        LfmViolation::CompressSlotNotPlaceholder { instr: 3 }
    );

    // Leg 2: and check 9 denies it on its own. Repair the INSTRUCTION list —
    // the object checks 1–4 read — and leave the COMMITTED group hostile,
    // which is precisely the divergence that made the forgery admissible.
    let Instr::Hash { outs, mults, .. } = &mut program.instrs[3] else {
        panic!("instruction 3 is the hash row");
    };
    *outs = [Addr(3), Addr(0), Addr(0)];
    *mults = [0, 0, 0];
    assert!(matches!(
        validate(&program).unwrap_err(),
        LfmViolation::MultOutOfRange {
            chip: "LFM_HASH",
            row: 0,
            col: layout::hash::MULT1,
            ..
        }
    ));
}

#[test]
fn validator_rejects_read_of_unwritten() {
    let mut program = small_valid_program();
    let bogus = Addr(program.num_addrs - 1); // allocated range, but rewire below
    // Extend the address space by one and point an operand at the unwritten slot.
    program.num_addrs += 1;
    let unwritten = Addr(program.num_addrs - 1);
    for i in &mut program.instrs {
        if let Instr::BaseAlu {
            op: super::instr::BaseOp::Mul,
            b,
            ..
        } = i
        {
            *b = unwritten;
        }
    }
    let _ = bogus;
    assert_eq!(
        validate(&program).unwrap_err(),
        LfmViolation::ReadOfUnwritten { addr: unwritten.0 }
    );
}

// ---- compiler invariant panics (tripwires behind the validator) ----

#[test]
fn compiler_panics_on_double_assignment() {
    let source = LfmProgramSource {
        instrs: vec![
            Instr::Const {
                out: Addr(0),
                value: [FE::zero(), FE::zero(), FE::zero(), FE::zero()],
                mult: 0,
            },
            Instr::Const {
                out: Addr(0),
                value: [FE::one(), FE::zero(), FE::zero(), FE::zero()],
                mult: 0,
            },
        ],
        num_addrs: 1,
        read_counts: vec![0],
        arena_schema: Default::default(),
        public_len: 0,
    };
    let result = std::panic::catch_unwind(|| compile(source));
    assert!(result.is_err());
}

#[test]
fn compiler_panics_on_undrained_read_counts() {
    let mut read_counts = vec![0u64; 8];
    read_counts[7] = 1; // a read of an address nothing writes
    let source = LfmProgramSource {
        instrs: vec![Instr::Const {
            out: Addr(0),
            value: [FE::zero(), FE::zero(), FE::zero(), FE::zero()],
            mult: 0,
        }],
        num_addrs: 8,
        read_counts,
        arena_schema: Default::default(),
        public_len: 0,
    };
    let result = std::panic::catch_unwind(|| compile(source));
    assert!(result.is_err());
}

// ---- misc structural ----

#[test]
fn canonical_helper_sanity() {
    // p ≡ 0: the canonical map the executor's BitDec relies on.
    assert_eq!(GoldilocksField::canonical(fe(GOLDILOCKS_P).value()), 0);
    assert_eq!(GoldilocksField::canonical(fe(5).value()), 5);
}

#[test]
fn digest_packing_round_trips() {
    let w: LfmWord = core::array::from_fn(|i| fe(0xDEAD_0000 + i as u64));
    let packed = super::word::pack_digest(&w);
    assert_eq!(super::word::unpack_digest(&packed), w);
}

// ==================== Transcript emitter guards ====================
//
// Moved from the deleted machine tests: each guards an assert the BLAKE3
// W-LFM transcript still reaches (`whir_transcript` calls the replay
// emitter's half splice, its aligned append and its power-of-two sampler).

/// A half at or above `2^32` has no four-byte rendering, so the splice must
/// refuse it rather than silently absorb the wrong bytes.
///
/// `bit_dec` alone bounds its input by `p`, not by `2^32`; the recomposition
/// assert inside `split_half` is what closes the gap, and this is the test that
/// fails if it is removed.
#[test]
fn splice_rejects_a_non_u32_half() {
    let program = super::programs::splice_program(2, 8);
    let mut arenas: Vec<Vec<LfmWord>> = vec![
        super::keccak_host::pack_stream(&super::programs::splice_dynamic(32))
            .into_iter()
            .map(base_word)
            .collect(),
    ];
    arenas[0][0][0] = FE::from(1u64 << 32);
    match execute(&program, &arenas, &TestPermutation) {
        Err(LfmExecError::DivByZero { .. }) => {}
        other => panic!(
            "a half at 2^32 must fail the splice's recomposition assert, got {:?}",
            other.map(|_| "accepted")
        ),
    }
}

/// The emitter refuses a power-of-two draw wider than 32 bits.
///
/// ⚠ The expected string names "at most 32" deliberately. A substring loose
/// enough to match any assert in this function would pass on a reintroduced
/// lower bound as readily as on this one, which is the failure mode this test
/// exists to catch.
#[test]
#[should_panic(expected = "nbits must be at most 32")]
fn sample_u64_pow2_rejects_more_than_32_bits() {
    use super::transcript_replay::TranscriptReplay;
    let mut b = LfmBuilder::new();
    let mut t = TranscriptReplay::new(super::programs::TRANSCRIPT_SEED);
    let _ = t.sample_u64_pow2(&mut b, 33);
}

/// The packing obligation, made unmissable: a constant whose length is not a
/// multiple of four leaves the segment byte-misaligned, and machine data
/// appended after one would straddle a half boundary, which needs the
/// byte-level splice, not a silent miscoding here.
#[test]
#[should_panic(expected = "must start on a 4-byte boundary")]
fn machine_data_after_a_misaligned_constant_is_rejected() {
    use super::transcript_replay::TranscriptReplay;
    let mut b = LfmBuilder::new();
    let mut t = TranscriptReplay::new(b"abc");
    let z = b.felt_const(FE::from(0u64));
    t.append_halves(&[z]);
}
