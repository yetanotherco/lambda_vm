//! The program, its static checker's rules, honest runs, forgeries, timing.

use math::field::element::FieldElement;

use super::air::{
    self, BOOT_AT, E, FE, Key, RANGE_AT, Trace, Verdict, Word, c, canon, diagnose, judge,
    table_name,
};
use super::exec::{Bend, POINTER, Run, Site, plain, run, trace};
use super::rom::*;
use crate::lfm::chips::{balu, const_, hint, xalu};

mod forging;

// -------------------------------- the program -------------------------------
// main (N, M, w): loop 1 runs N times, hints a_i and carries s = s + a_i; loop 2
// runs M times a body of 64 lines that copies w through its owner's pointer,
// makes a pointer to a_(M-1-i) from an address it computes and copies through
// it, calls Q (32 lines, w passed as a pointer) and carries acc = acc * w + r.
// main copies both results through the exit pointers and publishes N, M, s, acc.
// With the pointer slot, no line copies w: each extension-ALU line that uses it
// (always as operand A) reads it in place.

const FP0: u64 = 1 << 20;

fn key(rom: &Rom, expected: &[Word], logs: [usize; CHIPS]) -> Key {
    air::key(rom, expected, logs).expect("a line on every chip")
}

const N: Off = 0;
const M: Off = 1;
const ZERO: Off = 2;
const H1: Off = 8;
const S1: Off = 3;
/// Body 1: the hint, then the sum.
const SUM: Off = 1;

/// Body 2.
const K: Off = 2;
/// The pointer to a_(M-1-i), a_(M-1-i), w.
const PA: Off = 5;
const A: Off = 6;
const W: Off = 7;
const FILL: Off = 8;
const FILLS: Off = 53;
const HC: Off = 62;
const R: Off = 31;
const ACC: Off = HC + 32;
const S2: Off = ACC + 2;

const MAIN: usize = 0;
const BODY1: usize = 1;
const BODY2: usize = 2;
const Q: usize = 3;

/// Extension-ALU rows a pass of both loops runs.
const XALU_A_PASS: usize = 1 + FILLS as usize + 1 + 31;

/// The offsets that depend on the cap.
#[derive(Clone, Copy)]
struct Places {
    /// `w` sits right after loop 1's hole.
    w: Off,
    /// The bases of the last passes, written by the loops' exits: each above
    /// the hole it points into.
    p1: Off,
    s_fin: Off,
    h2: Off,
    p2: Off,
    acc_fin: Off,
}

fn places(cap: u64) -> Places {
    let cap = cap as Off;
    let w = H1 + cap * S1;
    let h2 = w + 4 + S2;
    let p2 = h2 + cap * S2;
    Places { w, p1: w + 2, s_fin: w + 3, h2, p2, acc_fin: p2 + 1 }
}

fn program(cap: u64) -> Vec<Source> {
    program_with(cap, false)
}

fn program_with(cap: u64, slot: bool) -> Vec<Source> {
    let p = places(cap);
    let i = Src::I;
    let konst = |out, v| i(Op::Const { out, v: [v, 0, 0, 0] });
    let hint = |out| i(Op::Hint { out });
    let main = vec![
        hint(N),
        hint(M),
        hint(p.w),
        konst(ZERO, 0),
        // The carried values' starts, one stride below the first pass.
        konst(H1 - S1 + SUM, 0),
        i(Op::Balu { op: ADD, a: M, b: ZERO, c: 0, out: p.h2 - S2 + K }),
        konst(p.h2 - S2 + ACC, 0),
        Src::Loop { h: H1, s: S1, callee: BODY1, n: N, ptr: p.p1, nmax: cap },
        Src::Loop { h: p.h2, s: S2, callee: BODY2, n: M, ptr: p.p2, nmax: cap },
        i(Op::Copy { p: p.p1, a: SUM, w: p.s_fin }),
        i(Op::Copy { p: p.p2, a: ACC, w: p.acc_fin }),
        i(Op::Public { a: N, index: 0 }),
        i(Op::Public { a: M, index: 1 }),
        i(Op::Public { a: p.s_fin, index: 2 }),
        i(Op::Public { a: p.acc_fin, index: 3 }),
    ];
    let body1 = vec![hint(0), i(Op::Xalu { op: ADD, a: SUM - S1, b: 0, c: 0, out: SUM })];

    let mut body2 = vec![
        konst(0, S1 as u64),
        konst(1, 1),
        i(Op::Balu { op: SUB, a: K - S2, b: 1, c: 0, out: K }),
        i(Op::Balu { op: MUL, a: K, b: 0, c: 0, out: 3 }),
        i(Op::Balu { op: ADD, a: -1, b: 3, c: 0, out: 4 }),
        i(Op::Ptr { r: Some(4), k: H1, hi: 0, w: PA }),
        i(Op::Copy { p: PA, a: 0, w: A }),
    ];
    if !slot {
        body2.push(i(Op::Copy { p: -1, a: p.w, w: W }));
    }
    let (a, w) = (A, W);
    // A line whose operand A is w.
    let of_w = |op, b, c, out| {
        i(if slot {
            Op::XaluAt { op, p: -1, a: p.w, b, c, out }
        } else {
            Op::Xalu { op, a: w, b, c, out }
        })
    };
    for j in 0..FILLS {
        let y = |k: Off| FILL + j - k;
        let out = if j == FILLS - 1 { HC - 1 } else { FILL + j };
        let x = |op, a, b, c| i(Op::Xalu { op, a, b, c, out });
        body2.push(match (j, j % 4) {
            (0, _) => of_w(MULADD, a, a, out),
            (1, _) => x(DIV, 1, a, 0),
            (2, _) => x(MULADD, y(1), y(2), a),
            (3, _) => x(MULBASE, y(1), 0, 0),
            (_, 0) => x(ADD, y(1), y(2), 0),
            (_, 1) => of_w(SUB, y(1), 0, out),
            (_, 2) => x(MUL, y(1), y(3), 0),
            _ => x(MULADD, y(1), a, y(2)),
        });
    }
    // w for Q, as a pointer.
    let (r, k) = if slot { (Some(-1), p.w) } else { (None, w) };
    body2.push(i(Op::Ptr { r, k, hi: 0, w: HC - 2 }));
    body2.push(Src::Call { h: HC, callee: Q });
    body2.push(of_w(MULADD, ACC - S2, HC + R, ACC));

    let (x, w) = (-1, 0);
    let q = (Off::from(slot)..32)
        .map(|j| {
            let op = |op, a, b, c| i(Op::Xalu { op, a, b, c, out: j });
            let of_w = |op, b, c| {
                i(if slot {
                    Op::XaluAt { op, p: -2, a: 0, b, c, out: j }
                } else {
                    Op::Xalu { op, a: w, b, c, out: j }
                })
            };
            match (j, j % 4) {
                (0, _) => i(Op::Copy { p: -2, a: 0, w }),
                (1, _) => of_w(MULADD, x, x),
                (2, _) => of_w(SUB, 1, 0),
                (_, 0) => op(ADD, j - 1, j - 2, 0),
                (_, 1) => op(SUB, j - 1, x, 0),
                (_, 2) => op(MUL, j - 1, j - 2, 0),
                _ => of_w(MULADD, j - 1, j - 2),
            }
        })
        .collect();
    assert_eq!(body2.len(), 64 - usize::from(slot));
    vec![
        Source { n_args: 0, lines: main },
        Source { n_args: 1, lines: body1 },
        Source { n_args: 1, lines: body2 },
        Source { n_args: 2, lines: q },
    ]
}

/// The largest cap whose extension-ALU rows fit `2^log`.
fn cap_for(log: usize) -> u64 {
    ((1usize << log) / XALU_A_PASS) as u64
}

/// The chips' heights: the cap's, whatever N and M are.
fn heights(cap: u64) -> [usize; CHIPS] {
    let cap = cap as usize;
    // One pass over the cap fits too, and a second run's public words: a
    // forger's rows are never short of room.
    let rows = [
        3 + 2 * cap,
        1 + 3 * cap,
        XALU_A_PASS * cap,
        4 + cap,
        2 + 2 * cap,
        3 + 3 * cap,
        8,
        7 + 3 * cap,
    ];
    rows.map(|r| r.next_power_of_two().trailing_zeros() as usize)
}

// ----------------------------- its native values ----------------------------

type X = FieldElement<E>;

fn ext(w: &Word) -> X {
    X::new([FE::from(w[0]), FE::from(w[1]), FE::from(w[2])])
}

fn word(e: &X) -> Word {
    let v = e.value();
    [canon(&v[0]), canon(&v[1]), canon(&v[2]), 0]
}

fn native_q(x: &X, w: &X) -> Vec<X> {
    let mut q = vec![w.clone(), x * w + x];
    q.push(w - &q[1]);
    for j in 3..32 {
        let (a, b) = (q[j - 1], q[j - 2]);
        q.push(match j % 4 {
            0 => a + b,
            1 => a - *x,
            2 => a * b,
            _ => a * *w + b,
        });
    }
    q
}

/// `N, M, s, acc` computed without the machine.
fn native(n: u64, m: u64, w: &Word, a: &[Word]) -> Vec<Word> {
    let w = ext(w);
    let s = a[..n as usize].iter().fold(X::zero(), |s, a| s + ext(a));
    let mut acc = X::zero();
    for i in 0..m as usize {
        let a = ext(&a[m as usize - 1 - i]);
        let mut y = vec![a * w + a, a.inv().expect("a is not 0")];
        y.push(y[1] * y[0] + a);
        y.push(y[2] * X::from(S1 as u64));
        for j in 4..FILLS as usize {
            let v = match j % 4 {
                0 => y[j - 1] + y[j - 2],
                1 => w - y[j - 1],
                2 => y[j - 1] * y[j - 3],
                _ => y[j - 1] * a + y[j - 2],
            };
            y.push(v);
        }
        acc = acc * w + native_q(&y[FILLS as usize - 1], &w)[R as usize];
    }
    vec![[n, 0, 0, 0], [m, 0, 0, 0], word(&s), word(&acc)]
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) >> 1
}

fn some(k: u64) -> Word {
    [mix(3 * k), mix(3 * k + 1), mix(3 * k + 2), 0]
}

struct Inputs {
    n: u64,
    m: u64,
    w: Word,
    a: Vec<Word>,
}

impl Inputs {
    fn new(n: u64, m: u64) -> Self {
        Self { n, m, w: some(1_000_000), a: (0..n).map(some).collect() }
    }
    fn hints(&self) -> Vec<Word> {
        let mut h = vec![[self.n, 0, 0, 0], [self.m, 0, 0, 0], self.w];
        h.extend(&self.a);
        h
    }
    fn native(&self) -> Vec<Word> {
        native(self.n, self.m, &self.w, &self.a)
    }
}

// ------------------------------ the static rules ----------------------------

const CAP: u64 = 46;

fn checked(cap: u64) -> Rom {
    checked_with(cap, false)
}

fn checked_with(cap: u64, slot: bool) -> Rom {
    let rom = layout(&program_with(cap, slot), FP0);
    validate_rom(&rom).expect("the program passes its checker");
    rom
}

/// The program with one source line changed, as its checker sees it.
fn changed(r: usize, line: usize, to: Src) -> Result<(), RomError> {
    let mut p = program(CAP);
    p[r].lines[line] = to;
    validate_rom(&layout(&p, FP0))
}

fn at(rom: &Rom, r: usize, line: u64) -> u64 {
    rom.routines[r].first + line
}

#[test]
fn rom_the_program_passes() {
    let rom = checked(CAP);
    let lens: Vec<u64> = rom.routines.iter().map(|r| r.len).collect();
    assert_eq!(lens, [15, 2, 64, 32]);
    assert_eq!(rom.routines[BODY1].frame + 1, S1, "loop 1 is packed tight");
    assert_eq!(rom.routines[BODY2].frame + 1, S2, "loop 2 is packed tight");
    checked(cap_for(22));
}

#[test]
fn rom_refuses_two_slots_on_one_offset() {
    let e = changed(MAIN, 3, Src::I(Op::Const { out: M, v: [0; 4] }));
    assert_eq!(e, Err(RomError::DoubleWrite { routine: MAIN, off: M }));
    // A loop's exit pointer is a slot too.
    let e = changed(
        MAIN,
        7,
        Src::Loop { h: H1, s: S1, callee: BODY1, n: N, ptr: ZERO, nmax: CAP },
    );
    assert_eq!(e, Err(RomError::DoubleWrite { routine: MAIN, off: ZERO }));
    // So are a pointer line's and a copy's.
    for op in [Op::Ptr { r: None, k: W, hi: 0, w: W }, Op::Copy { p: -1, a: 0, w: W }] {
        let e = changed(BODY2, 61, Src::I(op));
        assert_eq!(e, Err(RomError::DoubleWrite { routine: BODY2, off: W }));
    }
}

#[test]
fn rom_refuses_a_read_not_below_its_write() {
    let rom = checked(CAP);
    let line = at(&rom, Q, 5);
    for off in [5, 6] {
        let e = changed(Q, 5, Src::I(Op::Xalu { op: ADD, a: off, b: 0, c: 0, out: 5 }));
        assert_eq!(e, Err(RomError::ReadNotBelowWrite { line, off }));
    }
    // A loop's count must lie below the first cell its passes write.
    let p = places(CAP);
    let e = changed(
        MAIN,
        7,
        Src::Loop { h: H1, s: S1, callee: BODY1, n: p.w, ptr: p.p1, nmax: CAP },
    );
    assert_eq!(e, Err(RomError::ReadNotBelowWrite { line: at(&rom, MAIN, 7), off: p.w }));
    // A pointer line's source, a copy's pointer.
    let e = changed(BODY2, 5, Src::I(Op::Ptr { r: Some(PA), k: H1, hi: 0, w: PA }));
    assert_eq!(e, Err(RomError::ReadNotBelowWrite { line: at(&rom, BODY2, 5), off: PA }));
    let e = changed(BODY2, 6, Src::I(Op::Copy { p: A, a: 0, w: A }));
    assert_eq!(e, Err(RomError::ReadNotBelowWrite { line: at(&rom, BODY2, 6), off: A }));
}

#[test]
fn rom_refuses_a_read_with_no_writer() {
    let rom = checked(CAP);
    let p = places(CAP);
    let public = |a| Src::I(Op::Public { a, index: 0 });
    // A cell of main nobody writes; a cell of a loop's hole at a fixed offset.
    for off in [5, H1] {
        let e = changed(MAIN, 11, public(off));
        assert_eq!(e, Err(RomError::NoWriter { line: at(&rom, MAIN, 11), off }));
    }
    // Past the arguments a routine declares.
    let e = changed(Q, 5, Src::I(Op::Xalu { op: ADD, a: -3, b: 0, c: 0, out: 5 }));
    assert_eq!(e, Err(RomError::NoWriter { line: at(&rom, Q, 5), off: -3 }));
    // A carried value with no start. main's copy of the result misses it when no
    // pass runs; with that copy on another cell, the first pass misses it.
    let mut q = program(CAP);
    q[MAIN].lines[6] = Src::I(Op::Const { out: p.h2 - S2 + ACC - 1, v: [0; 4] });
    let e = validate_rom(&layout(&q, FP0));
    assert_eq!(e, Err(RomError::NoWriter { line: at(&rom, MAIN, 10), off: ACC }));
    q[MAIN].lines[10] = Src::I(Op::Copy { p: p.p2, a: K, w: p.acc_fin });
    let e = validate_rom(&layout(&q, FP0));
    let off = ACC - S2;
    assert_eq!(e, Err(RomError::NoWriter { line: at(&rom, BODY2, 63), off }));
    // Two passes back.
    let line = at(&rom, BODY1, 1);
    let off = SUM - 2 * S1;
    let e = changed(BODY1, 1, Src::I(Op::Xalu { op: ADD, a: off, b: 0, c: 0, out: SUM }));
    assert_eq!(e, Err(RomError::NoWriter { line, off }));
}

#[test]
fn rom_refuses_holes_arguments_and_own_cells_that_meet() {
    let p = places(CAP);
    let konst = |out| Src::I(Op::Const { out, v: [0; 4] });
    // An own cell in a loop's hole, on a pass's pointer cell, in the arguments.
    for out in [H1 + 5, H1 - 1, -1] {
        let e = changed(MAIN, 3, konst(out));
        assert_eq!(e, Err(RomError::Overlap { routine: MAIN, off: out }));
    }
    // Two holes that share their edge: loop 2 one cell too low.
    let mut q = program(CAP);
    q[MAIN].lines[8] =
        Src::Loop { h: p.w, s: S2, callee: BODY2, n: M, ptr: p.p2, nmax: CAP };
    let e = validate_rom(&layout(&q, FP0));
    assert_eq!(e, Err(RomError::Overlap { routine: MAIN, off: p.w - 1 }));
}

#[test]
fn rom_refuses_a_frame_larger_than_its_hole() {
    let good = checked(CAP);
    // The hole's own size, and a callee that grew after its caller was laid out.
    for (r, hole) in [(MAIN, 0), (MAIN, 1), (BODY2, 0)] {
        let mut rom = good.clone();
        rom.routines[r].holes[hole].size -= 1;
        let line = rom.routines[r].holes[hole].line;
        assert_eq!(validate_rom(&rom), Err(RomError::HoleTooSmall { line }));
    }
    let mut rom = good.clone();
    rom.routines[Q].frame += 1;
    assert_eq!(validate_rom(&rom), Err(RomError::HoleTooSmall { line: at(&good, BODY2, 62) }));
    // A frame declared smaller than what its lines write.
    let mut rom = good.clone();
    rom.routines[Q].frame -= 1;
    assert_eq!(validate_rom(&rom), Err(RomError::Overlap { routine: Q, off: 31 }));
}

#[test]
fn rom_refuses_a_stride_below_arguments_and_frame() {
    let rom = checked(CAP);
    let e = changed(
        MAIN,
        7,
        Src::Loop { h: H1, s: S1 - 1, callee: BODY1, n: N, ptr: places(CAP).p1, nmax: CAP },
    );
    // Body 1's carried read is one stride down: a wrong stride may surface
    // there or here, and the frame rule is the one checked first.
    assert_eq!(e, Err(RomError::StrideTooSmall { line: at(&rom, MAIN, 7) }));
}

#[test]
fn rom_refuses_a_cycle_of_calls() {
    let mut rom = checked(CAP);
    // Q's last line calls body 2, whose line 62 calls Q.
    let (first, past) = (rom.routines[BODY2].first, rom.routines[BODY2].past());
    let line = at(&rom, Q, 31);
    rom.chips[XALU].retain(|l| l.line != line);
    let (chip, f) = Op::Call { h: 40, first, past }.encode();
    rom.chips[chip].push(RomLine { line, f });
    assert!(matches!(validate_rom(&rom), Err(RomError::CallCycle { .. })));
}

#[test]
fn rom_refuses_a_line_in_two_chips() {
    let good = checked(CAP);
    let line = at(&good, BODY2, 63);
    let op = Op::Balu { op: MULADD, a: ACC - S2, b: W, c: HC + R, out: ACC };
    let mut rom = good.clone();
    rom.chips[BALU].push(RomLine { line, f: op.encode().1 });
    assert_eq!(validate_rom(&rom), Err(RomError::LineTwice { line }));
    let mut rom = good.clone();
    let again = rom.chips[XALU].iter().find(|l| l.line == line).expect("the line").clone();
    rom.chips[XALU].push(again);
    assert_eq!(validate_rom(&rom), Err(RomError::LineTwice { line }));
    // Nor a line no chip holds, or one no routine has.
    let mut rom = good.clone();
    rom.chips[XALU].retain(|l| l.line != line);
    assert_eq!(validate_rom(&rom), Err(RomError::LineMissing { line }));
    let mut rom = good.clone();
    rom.chips[HINT].push(RomLine { line: 5000, f: vec![0] });
    assert_eq!(validate_rom(&rom), Err(RomError::LineMissing { line: 5000 }));
}

#[test]
fn rom_refuses_a_line_past_a_routines_end() {
    let good = checked(CAP);
    for r in 0..4 {
        let mut rom = good.clone();
        let line = rom.routines[r].past();
        rom.chips[HINT].push(RomLine { line, f: vec![0] });
        assert_eq!(validate_rom(&rom), Err(RomError::PastEndUsed { line }));
    }
}

#[test]
fn rom_refuses_a_free_extension_quotient() {
    let rom = checked(CAP);
    let line = at(&rom, BODY2, 9);
    let div = |a| Src::I(Op::Xalu { op: DIV, a, b: A, c: 0, out: FILL + 1 });
    // The numerator is a copied value: 0/0 leaves the quotient free.
    assert_eq!(changed(BODY2, 9, div(A)), Err(RomError::FreeQuotient { line }));
    // A constant that is 0 is no better.
    let mut p = program(CAP);
    p[BODY2].lines[1] = Src::I(Op::Const { out: 1, v: [0; 4] });
    assert_eq!(validate_rom(&layout(&p, FP0)), Err(RomError::FreeQuotient { line }));
    // Unread by any line, but a copy at a computed address could reach it.
    let e = changed(Q, 30, Src::I(Op::Xalu { op: DIV, a: 29, b: 28, c: 0, out: 30 }));
    assert_eq!(e, Err(RomError::FreeQuotient { line: at(&rom, Q, 30) }));
}

#[test]
fn rom_refuses_a_copy_whose_cell_is_no_pointer() {
    let rom = checked(CAP);
    let not = |r, k| Err(RomError::NotAPointer { line: at(&rom, r, k) });
    // An address the base ALU computed, not yet checked by a pointer line.
    assert_eq!(changed(BODY2, 6, Src::I(Op::Copy { p: 4, a: 0, w: A })), not(BODY2, 6));
    // An argument that some caller fills with a constant, or a copied pointer.
    let konst = Op::Const { out: HC - 2, v: [FP0, 0, 0, 0] };
    for op in [konst, Op::Copy { p: -1, a: M, w: HC - 2 }] {
        assert_eq!(changed(BODY2, 61, Src::I(op)), not(Q, 0));
    }
    // The pointer of the pass before: the first pass finds main's constant.
    let mut p = program(CAP);
    p[BODY2].lines[6] = Src::I(Op::Copy { p: PA - S2, a: 0, w: A });
    assert_eq!(
        validate_rom(&layout(&p, FP0)),
        Err(RomError::NoWriter { line: at(&rom, BODY2, 6), off: PA - S2 })
    );
    let start = places(CAP).h2 - S2 + PA;
    p[MAIN].lines[3] = Src::I(Op::Const { out: start, v: [0; 4] });
    p[MAIN].lines[5] = Src::I(Op::Balu { op: ADD, a: M, b: N, c: 0, out: start - PA + K });
    assert_eq!(validate_rom(&layout(&p, FP0)), not(BODY2, 6));
}

#[test]
fn rom_refuses_an_offset_past_the_pointers_reach() {
    let rom = checked(CAP);
    let p = places(CAP);
    let far = |r, k| Err(RomError::PointerReach { line: at(&rom, r, k) });
    let copy = |p, a, w| Src::I(Op::Copy { p, a, w });
    let ptr = |r, k, hi, w| Src::I(Op::Ptr { r, k, hi, w });
    // A pointer line's: 0 ..= HI, at every call site.
    for a in [-1, 1] {
        assert_eq!(changed(BODY2, 6, copy(PA, a, A)), far(BODY2, 6));
        assert_eq!(changed(Q, 0, copy(-2, a, 0)), far(Q, 0));
    }
    let mut wide = program(CAP);
    wide[BODY2].lines[5] = ptr(Some(4), H1, 1, PA);
    wide[BODY2].lines[6] = copy(PA, 1, A);
    assert_eq!(validate_rom(&layout(&wide, FP0)), Ok(()));
    // The owner's: below the hole, whose first cell is pass 0's own pointer.
    for a in [-1, p.h2 - 1, p.h2, p.h2 + S2] {
        assert_eq!(changed(BODY2, 7, copy(-1, a, W)), far(BODY2, 7));
    }
    assert_eq!(changed(BODY2, 7, copy(-1, p.h2 - 2, W)), Ok(()));
    let off = p.h2 - 3;
    let e = Err(RomError::NoWriter { line: at(&rom, BODY2, 7), off });
    assert_eq!(changed(BODY2, 7, copy(-1, off, W)), e, "a cell of main nobody writes");
    assert_eq!(changed(MAIN, 9, copy(p.p1, -1, p.s_fin)), far(MAIN, 9));
    // Past the last pass's cells; a cell that no pass writes when N = 0.
    for off in [S1 - 1, 0] {
        let e = Err(RomError::NoWriter { line: at(&rom, MAIN, 9), off });
        assert_eq!(changed(MAIN, 9, copy(p.p1, off, p.s_fin)), e);
    }
    // A pointer into the own frame that no run can prove to look down.
    let own = HC - 2;
    for (k, hi) in [(own, 0), (W, own - W), (W, -1)] {
        assert_eq!(changed(BODY2, 61, ptr(None, k, hi, own)), far(BODY2, 61));
    }
}

// Every way a value becomes a pointer, one test a row of the judge's table
// (JUDGE-JMACHINE-opus.md, 9.8). Each reads through the pointer with a copy and
// with the extension ALU's slot: both go through one function of the checker.

/// The second program with `lines` before its public lines and `routines` after
/// its own (their first index is 2), as the checker sees it.
fn extended(lines: &[Src], routines: &[(Off, Vec<Src>)]) -> Rom {
    let mut p = toy_source(0);
    let end = p[0].lines.len() - 2;
    p[0].lines.splice(end..end, lines.iter().copied());
    p.extend(routines.iter().map(|(n_args, lines)| Source { n_args: *n_args, lines: lines.clone() }));
    layout(&p, FP0)
}

/// The checker's word on `build(read)`, `read(p, a, w)` a line that reads cell
/// `a` past the pointer in `p` and writes `w`: the same for a copy and the slot.
fn verdict(build: &dyn Fn(&dyn Fn(Off, Off, Off) -> Src) -> Rom) -> Result<(), RomError> {
    let copy = validate_rom(&build(&|p, a, w| Src::I(Op::Copy { p, a, w })));
    let slot = validate_rom(&build(&|p, a, w| {
        Src::I(Op::XaluAt { op: MULBASE, p, a, b: p, c: 0, out: w })
    }));
    assert_eq!(copy, slot, "a copy and the slot are judged alike");
    copy
}

fn hint_at(out: Off) -> Src {
    Src::I(Op::Hint { out })
}
fn ptr_at(r: Option<Off>, k: Off, hi: Off, w: Off) -> Src {
    Src::I(Op::Ptr { r, k, hi, w })
}
fn one_at(out: Off) -> Src {
    Src::I(Op::Const { out, v: [1, 0, 0, 0] })
}
/// Which refusal, whatever the line.
fn kind(r: Result<(), RomError>) -> &'static str {
    match r {
        Ok(()) => "ok",
        Err(RomError::NotAPointer { .. }) => "not a pointer",
        Err(RomError::PointerReach { .. }) => "reach",
        Err(RomError::ExitPointerLow { .. }) => "exit low",
        Err(RomError::NoWriter { .. }) => "no writer",
        Err(e) => panic!("another refusal: {e:?}"),
    }
}

#[test]
fn origin_01_a_pointer_line_into_its_own_frame() {
    let of = |k, hi, a| kind(verdict(&|read| extended(&[ptr_at(None, k, hi, 20), read(20, a, 21)], &[])));
    assert_eq!(of(0, 1, 1), "ok");
    assert_eq!(of(0, 1, 2), "reach");
    assert_eq!(of(0, 1, -1), "reach");
    assert_eq!(of(18, 1, 1), "ok");
    assert_eq!(of(18, 2, 0), "reach", "no run can prove it");
}

#[test]
fn origin_02_a_pointer_line_on_a_cell() {
    // A hint, a base-ALU result, an extension-ALU result, a constant, another
    // pointer, the loop count of `looped`'s kind (a constant here).
    for base in [0, 10, TOY_E, 6, TOY_P] {
        let of = |a| kind(verdict(&|read| extended(&[ptr_at(Some(base), 5, 3, 20), read(20, a, 21)], &[])));
        assert_eq!([of(0), of(3), of(4), of(-1)], ["ok", "ok", "reach", "reach"], "base {base}");
    }
}

/// main with a loop at 24 of stride 3 and cap 2, its exit pointer at `ptr`,
/// a body of `body`, then `after`.
fn one_loop(ptr: Off, body: Vec<Src>, after: &[Src]) -> Rom {
    let mut lines =
        vec![one_at(16), one_at(21), Src::Loop { h: 24, s: 3, callee: 2, n: 16, ptr, nmax: 2 }];
    lines.extend(after);
    extended(&lines, &[(1, body)])
}

#[test]
fn origin_03_a_passs_pointer_to_its_owner() {
    let of = |a| kind(verdict(&|read| one_loop(30, vec![read(-1, a, 0)], &[one_at(22)])));
    assert_eq!([of(16), of(22)], ["ok", "ok"]);
    assert_eq!([of(23), of(24), of(-1)], ["reach"; 3]);
    assert_eq!(of(17), "no writer");
}

#[test]
fn origin_04_a_loops_pointer_to_its_last_pass() {
    let of = |ptr, a| kind(verdict(&|read| one_loop(ptr, vec![one_at(0)], &[read(ptr, a, 40)])));
    assert_eq!([of(30, 0), of(31, 0)], ["ok", "ok"]);
    assert_eq!([of(29, 0), of(17, 0)], ["exit low", "exit low"]);
    assert_eq!([of(30, 1), of(30, 2)], ["no writer"; 2], "outside the pass's frame");
    assert_eq!(of(30, -1), "reach");
}

#[test]
fn origin_05_an_argument_read_in_place() {
    // Two calls of one routine; the second caller's argument varies.
    let of = |arg: &[Src], a| {
        kind(verdict(&|read| {
            let mut lines = vec![ptr_at(None, 0, 1, 20), Src::Call { h: 21, callee: 2 }];
            lines.extend(arg);
            lines.push(Src::Call { h: 41, callee: 2 });
            extended(&lines, &[(1, vec![read(-1, a, 0)])])
        }))
    };
    assert_eq!(of(&[ptr_at(None, 0, 1, 40)], 1), "ok");
    assert_eq!(of(&[ptr_at(None, 0, 0, 40)], 1), "reach", "one call site reaches less");
    assert_eq!(of(&[one_at(40)], 0), "not a pointer", "one call site passes a constant");
    assert_eq!(of(&[], 0), "no writer");
}

#[test]
fn origin_06_a_result_read_in_place() {
    let of = |made: Src, a| {
        kind(verdict(&|read| {
            extended(&[Src::Call { h: 20, callee: 2 }, read(21, a, 30)], &[(0, vec![one_at(0), made])])
        }))
    };
    assert_eq!(of(ptr_at(None, 0, 0, 1), 0), "ok");
    assert_eq!(of(ptr_at(None, 0, 0, 1), 1), "reach");
    assert_eq!(of(hint_at(1), 0), "not a pointer");
}

#[test]
fn origin_07_the_pointer_of_the_pass_before() {
    // The body reads the last pass's pointer, then makes its own.
    let of = |start: Src, own: Off, a| {
        kind(verdict(&|read| {
            let body = vec![ptr_at(None, -1, own, 1), read(1 - 4, a, 2)];
            let lines =
                [one_at(16), start, Src::Loop { h: 24, s: 4, callee: 2, n: 16, ptr: 32, nmax: 2 }];
            extended(&lines, &[(1, body)])
        }))
    };
    assert_eq!(of(ptr_at(None, 0, 1, 21), 1, 1), "ok");
    assert_eq!(of(ptr_at(None, 0, 0, 21), 1, 1), "reach", "the owner's start reaches less");
    assert_eq!(of(ptr_at(None, 0, 1, 21), 0, 1), "reach", "the pass before reaches less");
    assert_eq!(of(one_at(21), 1, 0), "not a pointer");
    assert_eq!(of(one_at(20), 1, 0), "no writer");
}

#[test]
fn origin_08_a_copy_of_a_pointer_is_no_pointer() {
    let copied = [
        Src::I(Op::Copy { p: TOY_O, a: TOY_P, w: 20 }),
        Src::I(Op::Balu { op: ADD, a: TOY_P, b: 6, c: 0, out: 20 }),
        Src::I(Op::Xalu { op: ADD, a: TOY_P, b: 6, c: 0, out: 20 }),
    ];
    for c in copied {
        // TOY_O reaches one cell only, so it is widened first.
        let wide = ptr_at(None, 0, TOY_P, TOY_O);
        let of = |tail: &[Src], p| {
            kind(verdict(&|read| {
                let mut lines = vec![c];
                lines.extend(tail);
                lines.push(read(p, 0, 30));
                let mut rom = extended(&lines, &[]);
                let (chip, f) = match wide {
                    Src::I(op) => op.encode(),
                    _ => unreachable!("a pointer line"),
                };
                let line = at(&rom, 0, 8);
                rom.chips[chip].iter_mut().find(|l| l.line == line).expect("o's line").f = f;
                rom
            }))
        };
        assert_eq!(of(&[], 20), "not a pointer", "{c:?}");
        // One pointer line with K = 0 makes it one again.
        assert_eq!(of(&[ptr_at(Some(20), 0, 0, 21)], 21), "ok", "{c:?}");
    }
}

#[test]
fn origin_09_no_other_lines_output_is_a_pointer() {
    for cell in [0, 6, 10, TOY_E, TOY_C, 11] {
        let of = kind(verdict(&|read| extended(&[read(cell, 0, 30)], &[])));
        assert_eq!(of, "not a pointer", "cell {cell}");
    }
}

#[test]
fn origin_10_the_owners_pointer_is_not_passed_on_in_place() {
    // The pass calls a routine at its own base: the callee's -1 is the pass's -1.
    let of = |h, first: &[Src]| {
        kind(verdict(&|read| {
            let mut body = first.to_vec();
            body.push(Src::Call { h, callee: 3 });
            let lines =
                [one_at(16), one_at(20), Src::Loop { h: 24, s: 4, callee: 2, n: 16, ptr: 32, nmax: 2 }];
            extended(&lines, &[(1, body), (1, vec![read(-1, 16, 0)])])
        }))
    };
    assert_eq!(of(0, &[]), "no writer");
    // A pointer line passes it.
    assert_eq!(of(1, &[ptr_at(Some(-1), 0, 16, 0)]), "ok");
}

#[test]
fn rom_checks_the_pointer_slot_as_it_checks_a_copy() {
    let good = checked_with(CAP, true);
    let p = places(CAP);
    // The first line that reads w in place.
    let k = 7;
    let line = at(&good, BODY2, k);
    let is = |op, p, a, b| {
        let mut q = program_with(CAP, true);
        q[BODY2].lines[k as usize] = Src::I(Op::XaluAt { op, p, a, b, c: 0, out: FILL });
        validate_rom(&layout(&q, FP0))
    };
    assert_eq!(is(MUL, -1, p.w, A), Ok(()));
    assert_eq!(is(MUL, 4, 0, A), Err(RomError::NotAPointer { line }));
    for (q, a) in [(PA, 1), (PA, -1), (-1, p.h2 - 1), (-1, -1)] {
        assert_eq!(is(MUL, q, a, A), Err(RomError::PointerReach { line }));
    }
    assert_eq!(is(MUL, -1, p.h2 - 3, A), Err(RomError::NoWriter { line, off: p.h2 - 3 }));
    assert_eq!(is(MUL, FILL, 0, A), Err(RomError::ReadNotBelowWrite { line, off: FILL }));
    // A numerator read in place is no constant the checker knows.
    assert_eq!(is(DIV, -1, p.w, A), Err(RomError::FreeQuotient { line }));
    // A program that says it has no slot has no such line.
    let mut rom = good.clone();
    rom.slot = false;
    assert!(matches!(validate_rom(&rom), Err(RomError::Malformed { .. })));
}

#[test]
fn rom_refuses_an_exit_pointer_not_above_its_hole() {
    let rom = checked(CAP);
    let end = H1 + CAP as Off * S1;
    let with = |ptr| {
        let mut q = program(CAP);
        // main's copy goes, so that only the loop's own line is at stake; w moves
        // off the first cell above the hole.
        q[MAIN].lines[7] = Src::Loop { h: H1, s: S1, callee: BODY1, n: N, ptr, nmax: CAP };
        q[MAIN].lines[9] = Src::I(Op::Const { out: places(CAP).s_fin, v: [0; 4] });
        q[MAIN].lines[2] = Src::I(Op::Hint { out: places(CAP).p1 });
        q[BODY2].lines[7] = Src::I(Op::Copy { p: -1, a: places(CAP).p1, w: W });
        validate_rom(&layout(&q, FP0))
    };
    // Below the hole, its last cell, the first cell above it.
    let line = at(&rom, MAIN, 7);
    for ptr in [3, end - 1] {
        assert_eq!(with(ptr), Err(RomError::ExitPointerLow { line }));
    }
    assert_eq!(with(end), Ok(()));
}

/// The rule by itself: two routines that call each other and write nothing
/// break no other rule. (A cycle that writes also breaks the holes: each frame
/// holds its callee's, so round a cycle no cell is left over.)
#[test]
fn rom_refuses_a_cycle_of_calls_that_breaks_nothing_else() {
    let rom = ring(false);
    assert!(matches!(validate_rom(&rom), Err(RomError::CallCycle { .. })));
}

#[test]
fn rom_refuses_an_address_at_2_to_the_48() {
    let p = program(CAP);
    let frame = layout(&p, FP0).routines[MAIN].frame as u64;
    let top = (1 << 48) - frame;
    assert_eq!(validate_rom(&layout(&p, top)), Ok(()));
    assert_eq!(validate_rom(&layout(&p, top + 1)), Err(RomError::AddressRange));
    assert_eq!(validate_rom(&layout(&p, 0)), Err(RomError::AddressRange));
}

#[test]
fn rom_refuses_rows_that_are_no_instruction() {
    let good = checked(CAP);
    // Two selectors, no selector, a flag that is 2, an unused operand set.
    for (chip, field, v) in [(XALU, 4, 2), (BALU, 5, 1), (PTR, 4, 2), (CTRL, 0, 1), (XALU, 9, 1)]
    {
        let mut rom = good.clone();
        let row = &mut rom.chips[chip][0];
        let line = row.line;
        row.f[field] = if row.f[field] == v { 0 } else { v };
        assert_eq!(validate_rom(&rom), Err(RomError::Malformed { line }), "{}", NAMES[chip]);
    }
    // The cap past the range table, a target that is no routine, a public
    // word published twice.
    let p = places(CAP);
    let bad = Src::Loop { h: H1, s: S1, callee: BODY1, n: N, ptr: p.p1, nmax: 0 };
    let line = at(&good, MAIN, 7);
    assert_eq!(changed(MAIN, 7, bad), Err(RomError::BadCap { line }));
    let mut rom = good.clone();
    let row = rom.chips[CTRL].iter_mut().find(|l| l.line == line).expect("loop 1");
    row.f[4] += 1;
    assert_eq!(validate_rom(&rom), Err(RomError::BadTarget { line }));
    let e = changed(MAIN, 14, Src::I(Op::Public { a: p.acc_fin, index: 2 }));
    assert_eq!(e, Err(RomError::BadPublic { line: at(&good, MAIN, 14) }));
}

// -------------------------------- honest runs --------------------------------

#[test]
fn honest_runs_are_accepted() {
    honest(&checked(CAP));
}

#[test]
fn honest_runs_with_the_pointer_slot_are_accepted() {
    honest(&checked_with(CAP, true));
}

fn honest(rom: &Rom) {
    let mut shapes = None;
    for (n, m) in [(1, 1), (5, 4), (17, 9), (30, 30), (CAP, CAP), (5, 0), (0, 0)] {
        let input = Inputs::new(n, m);
        let r = run(rom, &input.hints(), None).expect("an honest run");
        assert_eq!(r.words, input.native(), "N {n} M {m}: the machine against the native values");
        let v = key(rom, &input.native(), heights(CAP));
        let t = trace(&v, &r);
        assert_eq!(diagnose(&v, &t), Vec::<String>::new(), "N {n} M {m}");
        assert_eq!(*shapes.get_or_insert(v.shapes()), v.shapes(), "one set of heights");
        let start = std::time::Instant::now();
        let verdict = judge(&v, &t);
        eprintln!(
            "J3 HONEST N={n} M={m} slot {} -> {verdict:?} ({:.2} s)",
            rom.slot,
            start.elapsed().as_secs_f64()
        );
        assert_eq!(verdict, Verdict::Accepted, "N {n} M {m}");
    }
    // A loop's count over its cap, and a copy of a cell no pass wrote, stop
    // the honest interpreter.
    assert!(run(rom, &Inputs::new(CAP + 1, 1).hints(), None).is_err());
    assert!(run(rom, &Inputs::new(3, 4).hints(), None).is_err());
}

// --------------------------------- forgeries ---------------------------------

/// A forged trace and what the verifier is asked to believe.
struct Forgery {
    name: String,
    /// The verifier's key: the true program, the forger's claimed words.
    v: Key,
    t: Trace,
    /// The only rules the trace breaks, as [`diagnose`] names them.
    breaks: Vec<&'static str>,
    /// The error the verifier must give.
    error: &'static str,
}

const BUS: &str = "BusImbalance";
const BATCH: &str = "BatchMismatch";
const FIXED: &str = "PreprocessedMismatch";

/// Frame bases and lines of the program at [`CAP`].
struct At {
    cap: u64,
    rom: Rom,
    p: Places,
}

impl At {
    fn line(&self, r: usize, k: u64) -> u64 {
        at(&self.rom, r, k)
    }
    fn pass1(&self, i: u64) -> u64 {
        FP0 + H1 as u64 + i * S1 as u64
    }
    fn pass2(&self, i: u64) -> u64 {
        FP0 + self.p.h2 as u64 + i * S2 as u64
    }
    fn q(&self, i: u64) -> u64 {
        self.pass2(i) + HC as u64
    }
    fn acc(&self) -> u64 {
        self.line(BODY2, 63)
    }
    fn honest(&self, i: &Inputs) -> Run {
        run(&self.rom, &i.hints(), None).expect("an honest run")
    }
    fn bent(&self, i: &Inputs, bend: Bend<'_>) -> Run {
        run(&self.rom, &i.hints(), Some(bend)).expect("a forged run")
    }
    /// The trace of `r` against its own words, with the true program.
    fn claim(&self, r: &Run) -> (Key, Trace) {
        let v = key(&self.rom, &r.words, heights(self.cap));
        let t = trace(&v, r);
        (v, t)
    }
}

fn plus_one(w: Word) -> Word {
    let mut w = w;
    w[0] = canon(&(FE::from(w[0]) + FE::one()));
    w
}

/// Copies rows of a run, changed by `edit`.
fn copy(r: &mut Run, chip: usize, rows: &[usize], edit: impl Fn(&mut [FE])) {
    for &k in rows {
        let mut row = r.rows[chip].row(k).to_vec();
        edit(&mut row);
        r.rows[chip].push(&row);
    }
}

fn drop_rows(r: &mut Run, chip: usize, mut rows: Vec<usize>) {
    rows.sort_unstable();
    for k in rows.into_iter().rev() {
        r.rows[chip].remove(k);
    }
}

fn set(row: &mut [FE], at: usize, w: &[u64]) {
    for (k, v) in w.iter().enumerate() {
        row[at + k] = FE::from(*v);
    }
}

fn forgeries(cap: u64) -> Vec<Forgery> {
    let x = At { cap, rom: checked(cap), p: places(cap) };
    let input = Inputs::new(5, 4);
    let mut out: Vec<Forgery> = vec![];
    let mut add = |name: &str, (v, t): (Key, Trace), breaks: &[&'static str], error| {
        out.push(Forgery { name: name.into(), v, t, breaks: breaks.to_vec(), error });
    };
    let loop1 = x.line(MAIN, 7);
    let loop2 = x.line(MAIN, 8);
    use c::ctrl;

    // 1. A pass of loop 1 runs twice, with two hints: the sum takes one, loop 2
    // the other.
    {
        let (i, other) = (2u64, some(77));
        let site = x.line(BODY2, 6);
        let cell = x.pass1(i);
        let read = |s: Site, a: u64, _: Option<Word>| {
            (s.line == site && s.slot == 1 && a == cell).then_some(other)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let pass: Vec<usize> = r
            .at(CTRL, loop1..loop1 + 1, FP0)
            .into_iter()
            .filter(|&k| {
                let row = r.rows[CTRL].row(k);
                row[ctrl::ITER] == FE::one() && canon(&row[ctrl::PREV]) == cell - S1 as u64
            })
            .collect();
        assert_eq!(pass.len(), 1);
        copy(&mut r, CTRL, &pass, |_| {});
        let hint_row = r.one(HINT, x.line(BODY1, 0), cell);
        copy(&mut r, HINT, &[hint_row], |row| set(row, hint::cols::V0, &other));
        let sum_row = r.one(XALU, x.line(BODY1, 1), cell);
        copy(&mut r, XALU, &[sum_row], |row| {
            use xalu::cols as l;
            set(row, l::B0, &other[..3]);
            for k in 0..3 {
                row[l::OUT0 + k] = row[l::A0 + k] + row[l::B0 + k];
            }
        });
        add("1 a pass run twice", x.claim(&r), &["loop bus"], BUS);
    }

    // 2. Loop 2 skips a pass: M is published, M - 1 passes ran.
    {
        let passes = |l: u64, n: u64| (l == loop2).then(|| (vec![n, n - 1, n - 3], 0));
        let r = x.bent(&input, Bend { passes: Some(&passes), ..Bend::default() });
        add("2 a pass skipped", x.claim(&r), &["loop bus"], BUS);
    }

    // 3. N one over the cap: the last pass's hint lands on w's cell. The first
    // pass of loop 2 reads w, the others the hint.
    {
        let over = Inputs::new(cap + 1, 4);
        let (site, first) = (x.line(BODY2, 7), x.pass2(0));
        assert_eq!(x.pass1(cap), FP0 + x.p.w as u64, "the frames overlap at w");
        let w = over.w;
        let read =
            |s: Site, _: u64, _: Option<Word>| {
                (s.line == site && s.slot == 1 && s.fp == first).then_some(w)
            };
        let r = x.bent(&over, Bend { read: Some(&read), ..Bend::default() });
        add("3 N over the cap, frames overlapping", x.claim(&r), &["range bus"], BUS);
    }

    // 4. Loop 2 ends with a pass left.
    let early = |l: u64, n: u64| (l == loop2).then(|| ((2..=n).rev().collect(), 1));
    let r = x.bent(&input, Bend { passes: Some(&early), ..Bend::default() });
    add("4a EXIT at n = 1", x.claim(&r), &["constraint 5 of CTRL"], BATCH);
    let early = |l: u64, n: u64| (l == loop2).then(|| ((2..=n).rev().collect(), 0));
    let r = x.bent(&input, Bend { passes: Some(&early), ..Bend::default() });
    add("4b EXIT that says n = 0 where 1 is left", x.claim(&r), &["loop bus"], BUS);

    // 5. One more pass of loop 1, at n = 0.
    let mut more = Inputs::new(6, 4);
    more.n = 5;
    let late = |l: u64, n: u64| (l == loop1).then(|| ((0..=n).rev().collect(), 0));
    let r = x.bent(&more, Bend { passes: Some(&late), ..Bend::default() });
    add("5a a pass at n = 0, then EXIT at 0", x.claim(&r), &["loop bus"], BUS);
    let minus_one = canon(&(FE::zero() - FE::one()));
    let late = |l: u64, n: u64| (l == loop1).then(|| ((0..=n).rev().collect(), minus_one));
    let r = x.bent(&more, Bend { passes: Some(&late), ..Bend::default() });
    add("5b a pass at n = 0, then EXIT at -1", x.claim(&r), &["constraint 5 of CTRL"], BATCH);

    // 4 again, N = -1 and no pass: N passes the cap's look-up.
    {
        let mut none = Inputs::new(0, 0);
        none.n = minus_one;
        let zero = |l: u64, _: u64| (l == loop1).then(|| (vec![], 0));
        let r = x.bent(&none, Bend { passes: Some(&zero), ..Bend::default() });
        add("4c N = -1, EXIT at 0", x.claim(&r), &["loop bus"], BUS);
        let same = |l: u64, _: u64| (l == loop1).then(|| (vec![], minus_one));
        let r = x.bent(&none, Bend { passes: Some(&same), ..Bend::default() });
        add("4d N = -1, EXIT at -1", x.claim(&r), &["constraint 5 of CTRL"], BATCH);
    }

    // 6. A call row and its callee's rows, twice.
    {
        let mut r = x.honest(&input);
        let call = r.one(CTRL, x.line(BODY2, 62), x.pass2(1));
        copy(&mut r, CTRL, &[call], |_| {});
        for (chip, n) in [(XALU, 31), (COPY, 1)] {
            let body = r.at(chip, x.line(Q, 0)..x.line(Q, 32), x.q(1));
            assert_eq!(body.len(), n);
            copy(&mut r, chip, &body, |_| {});
        }
        add("6 a call row doubled", x.claim(&r), &["step bus"], BUS);
    }

    // 7. A callee that never runs; a hint row nobody entered writes its result.
    {
        let (acc, fp, forged) = (x.acc(), x.pass2(1), some(99));
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 2).then_some(forged)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        for chip in [XALU, COPY] {
            let body = r.at(chip, x.line(Q, 0)..x.line(Q, 32), x.q(1));
            drop_rows(&mut r, chip, body);
        }
        let any = r.one(HINT, x.line(BODY1, 0), x.pass1(0));
        let result = x.q(1) + R as u64;
        copy(&mut r, HINT, &[any], |row| {
            set(row, hint::cols::V0, &forged);
            set(row, c::PC[HINT] + 1, &[result]);
        });
        add("7 a call whose callee never runs", x.claim(&r), &["step bus"], BUS);
    }

    // 8. The caller reads the result as another value.
    {
        let (acc, fp) = (x.acc(), x.pass2(1));
        let read = |s: Site, _: u64, v: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 2).then(|| plus_one(v.expect("r")))
        };
        let r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        add("8 a callee's result read as another value", x.claim(&r), &["memory bus"], BUS);
    }

    // 9. The carry of pass i - 2.
    {
        let (acc, fp) = (x.acc(), x.pass2(2));
        let h = x.honest(&input);
        let old = h.rows[XALU].row(h.one(XALU, acc, x.pass2(0)));
        let old: Word = std::array::from_fn(|k| {
            if k < 3 { canon(&old[xalu::cols::OUT0 + k]) } else { 0 }
        });
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 1).then_some(old)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        add("9a carry of pass i-2 at the address of i-1", x.claim(&r), &["memory bus"], BUS);
        let k = r.one(XALU, acc, fp);
        let off = field(ACC - 2 * S2);
        set(r.rows[XALU].row_mut(k), xalu::cols::B_ADDR, &[off]);
        add("9b carry of pass i-2 at its own address", x.claim(&r), &["fetch XALU bus"], BUS);
    }

    // 10. A pointer read as another value: the owner's, then the exit's.
    {
        let (site, fp) = (x.line(BODY2, 7), x.pass2(1));
        // Such that pointer + W is a_0's cell: w is read as a_0.
        let to = x.pass1(0) - x.p.w as u64;
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == site && s.fp == fp && s.slot == 0).then_some([to, 0, 0, 0])
        };
        let r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        add("10a the owner's pointer read as another", x.claim(&r), &["memory bus"], BUS);
        let (site, to) = (x.line(MAIN, 10), x.pass2(1));
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == site && s.slot == 0).then_some([to, 0, 0, 0])
        };
        let r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        add("10b the exit pointer read as an earlier pass", x.claim(&r), &["memory bus"], BUS);
    }

    // 11, 13 and 23, on a second program whose pointers come from hints, so that
    // nothing but the pointer line's own check stands in the way.
    {
        let v_free = some(55);
        let mut case = |name: &str, reach: Off, p: Off, q: Off, free: bool, bent: bool| {
            let toy = toy(reach);
            validate_rom(&toy).expect("the checker takes a hinted base");
            let c = at(&toy, 0, 4);
            let read =
                |s: Site, _: u64, _: Option<Word>| (free && s.slot == 1 && s.line == c).then_some(v_free);
            let hints = [p, q].map(|o| [FP0 + o as u64, 0, 0, 0]);
            let bend = Bend { read: Some(&read), limbs_out_of_range: bent, ..Bend::default() };
            let r = run(&toy, &hints, Some(bend)).expect("a forged run");
            let v = key(&toy, &r.words, heights(cap));
            let t = trace(&v, &r);
            let (breaks, error): (&[&'static str], _) =
                if bent { (&["range bus"], BUS) } else { (&["constraint 3 of PTR"], BATCH) };
            let limbs = if bent { "limbs past 16 bits" } else { "limbs in range" };
            add(&format!("{name}, {limbs}"), (v, t), breaks, error);
        };
        for bent in [true, false] {
            // p at d, q at c, any value.
            case("11 two copies that feed each other", 0, TOY_D, TOY_C, true, bent);
            // e = c + 0 and c = [e].
            case("13 a pointer above the copy's destination", 0, TOY_E, 0, true, bent);
            // The pointer's own cell; the same with HI = 2, where the copy's own
            // cell is 2 further: any value; the copy's own cell itself.
            case("23a a pointer at its own cell", 0, TOY_P, 0, false, bent);
            case("23b own cell, read 2 further: a copy of itself", 2, TOY_P, 0, true, bent);
            case("23c a copy of itself", 0, TOY_C, 0, true, bent);
            // Only HI is past the own cell; the value it points at is not.
            case("23d the last offset at the own cell", 1, TOY_P - 1, 0, false, bent);
        }
    }

    // 23, on honest rows of that program, changed.
    {
        use c::{copy as cp, ptr as pt};
        let mut case = |name: &str, reach: Off, p: Off, edit: &dyn Fn(&Rom, &mut Run), breaks: &[&'static str], error| {
            let toy = toy(reach);
            let hints = [[FP0 + p as u64, 0, 0, 0], [FP0, 0, 0, 0]];
            let free = |s: Site, a: u64, v: Option<Word>| {
                (v.is_none() && s.slot == 1 && a == FP0 + TOY_C as u64).then_some(some(55))
            };
            let bend = Bend { read: Some(&free), ..Bend::default() };
            let mut r = run(&toy, &hints, Some(bend)).expect("a run");
            edit(&toy, &mut r);
            let v = key(&toy, &r.words, heights(cap));
            let t = trace(&v, &r);
            add(name, (v, t), breaks, error);
        };
        // D is right, its limbs are not 16 bits each.
        case(
            "23e an honest pointer, limbs that add up outside 16 bits",
            0,
            1,
            &|toy, r| {
                let k = r.one(PTR, at(toy, 0, 2), FP0);
                let row = r.rows[PTR].row_mut(k);
                row[pt::D0] = row[pt::D0] + FE::from(1u64 << 16);
                row[pt::D0 + 1] = row[pt::D0 + 1] - FE::one();
            },
            &["range bus"],
            BUS,
        );
        // The own-frame pointer takes c's address for its frame.
        case(
            "23f a pointer into the own frame with X not FP",
            0,
            1,
            &|toy, r| {
                let to = FP0 + TOY_C as u64;
                let k = r.one(PTR, at(toy, 0, 8), FP0);
                set(r.rows[PTR].row_mut(k), pt::X, &[to]);
                set(r.rows[PTR].row_mut(k), pt::D0, &[(TOY_O - 1 - TOY_C) as u64]);
                let from = r.rows[COPY].row(r.one(COPY, at(toy, 0, 4), FP0)).to_vec();
                let k = r.one(COPY, at(toy, 0, 9), FP0);
                let row = r.rows[COPY].row_mut(k);
                set(row, cp::Q, &[to]);
                row[cp::V0..cp::V0 + 4].copy_from_slice(&from[cp::V0..cp::V0 + 4]);
            },
            &["constraint 4 of PTR"],
            BATCH,
        );
        // Base 1, reach 3: the copy reads its own cell; the row says HI = 0.
        case(
            "23g HI not the program's: a copy of itself",
            3,
            1,
            &|toy, r| {
                let k = r.one(PTR, at(toy, 0, 2), FP0);
                set(r.rows[PTR].row_mut(k), pt::HI, &[0]);
                set(r.rows[PTR].row_mut(k), pt::D0, &[0, 0, 0]);
            },
            &["fetch PTR bus"],
            BUS,
        );
        // The base is not read: p = FP.
        case(
            "23h IS_PTR = 0 on a line that reads its base",
            0,
            1,
            &|toy, r| {
                let from = r.rows[HINT].row(r.one(HINT, at(toy, 0, 0), FP0)).to_vec();
                let k = r.one(PTR, at(toy, 0, 2), FP0);
                let row = r.rows[PTR].row_mut(k);
                set(row, pt::X, &[FP0]);
                set(row, pt::D0, &[(TOY_P - 1) as u64]);
                set(row, pt::IS_PTR, &[0]);
                let v: [FE; 4] = std::array::from_fn(|j| from[hint::cols::V0 + j]);
                let k = r.one(COPY, at(toy, 0, 4), FP0);
                set(r.rows[COPY].row_mut(k), cp::Q, &[FP0]);
                r.rows[COPY].row_mut(k)[cp::V0..cp::V0 + 4].copy_from_slice(&v);
                let k = r.one(XALU, at(toy, 0, 7), FP0);
                let row = r.rows[XALU].row_mut(k);
                for j in 0..3 {
                    row[xalu::cols::A0 + j] = v[j];
                    row[xalu::cols::OUT0 + j] = v[j];
                }
                for k in 0..2 {
                    set(r.rows[PUBLIC].row_mut(k), crate::lfm::chips::public::cols::V0, &v.map(|v| canon(&v)));
                    r.words[k] = v.map(|v| canon(&v));
                }
            },
            &["fetch PTR bus"],
            BUS,
        );
        // A real row that sends (FP + OFF_R, FP): the base ALU takes it for the
        // first hint.
        case(
            "23i IS_PTR = -1 on a real line",
            0,
            1,
            &|toy, r| {
                let k = r.one(PTR, at(toy, 0, 8), FP0);
                r.rows[PTR].row_mut(k)[pt::IS_PTR] = FE::zero() - FE::one();
                let k = r.one(BALU, at(toy, 0, 10), FP0);
                set(r.rows[BALU].row_mut(k), balu::cols::A, &[FP0]);
                set(r.rows[BALU].row_mut(k), balu::cols::OUT, &[FP0]);
            },
            &["fetch PTR bus"],
            BUS,
        );
    }

    // 12. M = N + 1: the first pass copies a_N, which nobody wrote.
    {
        let short = Inputs::new(5, 6);
        let (site, cell) = (x.line(BODY2, 6), x.pass1(5));
        let read = |s: Site, a: u64, v: Option<Word>| {
            (s.line == site && s.slot == 1 && a == cell && v.is_none()).then_some(some(66))
        };
        let r = x.bent(&short, Bend { read: Some(&read), ..Bend::default() });
        add("12 a copy of a cell nobody writes", x.claim(&r), &["memory bus"], BUS);
    }

    // 24. A copy, or a pointer line, fed another valid pointer.
    {
        let one = |v: u64| [v, 0, 0, 0];
        let fp = x.pass2(1);
        let mut fed = |name: &str, line: u64, fp: u64, to: u64| {
            let read = |s: Site, _: u64, _: Option<Word>| {
                (s.line == line && s.fp == fp && s.slot == 0).then_some(one(to))
            };
            let r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
            add(name, x.claim(&r), &["memory bus"], BUS);
            r
        };
        // Pass i of loop 2 points at a_(M-1-i).
        let first = x.pass1(input.m - 1);
        let mut r = fed("24a a copy fed the pointer of the pass before", x.line(BODY2, 6), fp, first);
        fed(
            "24b a pointer line fed the address of the pass before",
            x.line(BODY2, 5),
            fp,
            first - H1 as u64,
        );
        fed("24c Q's copy fed its caller's other pointer", x.line(Q, 0), x.q(1), x.pass1(2));
        fed("24d loop 1's result through loop 2's exit pointer", x.line(MAIN, 9), FP0, x.pass2(3));
        // The first again, from the cell of the pass before.
        let k = r.one(COPY, x.line(BODY2, 6), fp);
        set(r.rows[COPY].row_mut(k), c::copy::OFF_P, &[field(PA - S2)]);
        add("24e the pointer of the pass before, at its address", x.claim(&r), &["fetch COPY bus"], BUS);
        // The right pointer, one cell further than it was checked for: the sum
        // in place of the hint. Then a pointer line that adds one more.
        let site = x.line(BODY2, 6);
        let sum = x.pass1(2) + SUM as u64;
        let h = x.honest(&input);
        let v = h.rows[XALU].row(h.one(XALU, x.line(BODY1, 1), x.pass1(2)));
        let v: Word =
            std::array::from_fn(|j| if j < 3 { canon(&v[xalu::cols::OUT0 + j]) } else { 0 });
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == site && s.fp == fp && s.slot == 1).then_some(v)
        };
        let far = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let mut r = far.clone();
        let k = r.one(COPY, site, fp);
        set(r.rows[COPY].row_mut(k), c::copy::OFF_A, &[1]);
        add("24f the right pointer, an offset past its reach", x.claim(&r), &["fetch COPY bus"], BUS);
        let mut r = far;
        let k = r.one(COPY, site, fp);
        set(r.rows[COPY].row_mut(k), c::copy::Q, &[sum]);
        let k = r.one(PTR, x.line(BODY2, 5), fp);
        let row = r.rows[PTR].row_mut(k);
        row[c::ptr::K] = row[c::ptr::K] + FE::one();
        row[c::ptr::D0] = row[c::ptr::D0] - FE::one();
        add("24g a pointer line that adds another constant", x.claim(&r), &["fetch PTR bus"], BUS);
    }

    // 25. A second copy of w, wrong, whose fetch and step a row that counts -1
    // takes back. The last line of the body reads it.
    {
        let (acc, fp) = (x.acc(), x.pass2(1));
        let wrong = plus_one(input.w);
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 0).then_some(wrong)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let k = r.one(COPY, x.line(BODY2, 7), fp);
        for real in [1, minus_one] {
            copy(&mut r, COPY, &[k], |row| {
                set(row, c::copy::V0, &wrong);
                set(row, c::copy::IS_REAL, &[real]);
            });
        }
        // Counts go to the first row that offers a token: the one that counts 1.
        add("25c a wrong copy, taken back by a row that counts -1", x.claim(&r), &["constraint 0 of COPY"], BATCH);
    }

    // 14 and 15. Rows that are not real: M is published as M + 1, and the
    // forged word is offered by a padding row.
    {
        let site = x.line(MAIN, 12);
        let read = |s: Site, _: u64, v: Option<Word>| {
            (s.line == site).then(|| plus_one(v.expect("M")))
        };
        let r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let m = FP0 + M as u64;
        let v = input.m + 1;
        let neg = minus_one;
        let mut pad = |name: &str, chip: usize, cells: &[(usize, u64)], breaks: &[&'static str], error| {
            let (k, mut t) = x.claim(&r);
            let row = r.rows[chip].len();
            for &(col, v) in cells {
                assert_eq!(t.tables[chip][col][row], FE::zero(), "a padding row");
                t.tables[chip][col][row] = FE::from(v);
            }
            add(name, (k, t), breaks, error);
        };
        use c::{copy as cp, ptr as pt};
        pad(
            "14a padding CONST row with MULT = 1",
            CONST,
            &[(const_::cols::ADDR, m), (const_::cols::V0, v), (const_::cols::MULT, 1)],
            &["constraint 1 of CONST"],
            BATCH,
        );
        {
            use balu::cols as l;
            pad(
                "14b padding BALU row with MULT = 1",
                BALU,
                &[(l::OUT_ADDR, m), (l::OUT, v), (l::MULT, 1)],
                &["constraint 11 of BALU"],
                BATCH,
            );
            pad(
                "15a padding BALU row, ADD = 1, MULADD = -1",
                BALU,
                &[
                    (l::SEL_ADD, 1),
                    (l::SEL_MULADD, neg),
                    (l::A, v),
                    (l::OUT, v),
                    (l::C_ADDR, m),
                    (l::C, v),
                ],
                &["constraint 10 of BALU", "constraint 6 of BALU"],
                BATCH,
            );
        }
        {
            use xalu::cols as l;
            pad(
                "14c padding XALU row with MULT = 1",
                XALU,
                &[(l::OUT_ADDR, m), (l::OUT0, v), (l::MULT, 1)],
                &["constraint 27 of XALU"],
                BATCH,
            );
            pad(
                "15b padding XALU row, ADD = 1, MULADD = -1",
                XALU,
                &[
                    (l::SEL_ADD, 1),
                    (l::SEL_MULADD, neg),
                    (l::A0, v),
                    (l::OUT0, v),
                    (l::C_ADDR, m),
                    (l::C0, v),
                ],
                &["constraint 21 of XALU", "constraint 25 of XALU"],
                BATCH,
            );
        }
        pad(
            "14d padding HINT row with MULT = 1",
            HINT,
            &[(hint::cols::OUT_ADDR, m), (hint::cols::V0, v), (hint::cols::MULT, 1)],
            &["constraint 1 of HINT"],
            BATCH,
        );
        pad(
            "14e padding PTR row with MULT = 1",
            PTR,
            &[(pt::OFF_W, m), (pt::K, v), (pt::MULT, 1)],
            &["constraint 2 of PTR"],
            BATCH,
        );
        pad(
            "14h padding COPY row with MULT = 1",
            COPY,
            &[(cp::OFF_W, m), (cp::V0, v), (cp::MULT, 1)],
            &["constraint 1 of COPY"],
            BATCH,
        );
        // Sends (FP + OFF_R, X); with IS_PTR = -1 the row must have X = FP.
        pad(
            "25a padding PTR row, IS_PTR = -1",
            PTR,
            &[(pt::IS_PTR, neg), (pt::X, v), (pt::FP, v), (pt::OFF_R, m - v)],
            &["constraint 1 of PTR"],
            BATCH,
        );
        // The same without that: the row breaks the base rule too.
        pad(
            "25b padding PTR row, IS_PTR = -1, X not FP",
            PTR,
            &[(pt::IS_PTR, neg), (pt::X, v), (pt::OFF_R, m)],
            &["constraint 1 of PTR", "constraint 4 of PTR"],
            BATCH,
        );
        pad(
            "14f padding CTRL row that writes an owner pointer",
            CTRL,
            &[(ctrl::PREV, m + 1), (ctrl::FP, v), (ctrl::ENV_MULT, 1)],
            &["constraint 6 of CTRL"],
            BATCH,
        );
        pad(
            "14g padding CTRL row that writes an exit pointer",
            CTRL,
            &[(ctrl::OFF_PTR, m), (ctrl::PREV, v), (ctrl::PTR_MULT, 1)],
            &["constraint 7 of CTRL"],
            BATCH,
        );
    }

    // 16. The base ALU serves a line of the extension ALU, on base values.
    {
        let mut low = Inputs::new(5, 4);
        low.w = [low.w[0], 0, 0, 0];
        low.a.iter_mut().for_each(|a| *a = [a[0], 0, 0, 0]);
        let mut r = x.honest(&low);
        let k = r.one(XALU, x.acc(), x.pass2(1));
        let from = r.rows[XALU].row(k).to_vec();
        drop_rows(&mut r, XALU, vec![k]);
        let mut row = vec![FE::zero(); c::WIDTH[BALU]];
        {
            use balu::cols as l;
            use xalu::cols as e;
            row[..4].copy_from_slice(&from[..4]);
            row[l::SEL_MULADD] = FE::one();
            for (to, at) in [(l::A, e::A0), (l::B, e::B0), (l::C, e::C0), (l::OUT, e::OUT0)] {
                row[to] = from[at];
            }
            row[c::PC[BALU]] = from[c::PC[XALU]];
            row[c::PC[BALU] + 1] = from[c::PC[XALU] + 1];
        }
        r.rows[BALU].push(&row);
        add("16 the base ALU serving an extension line", x.claim(&r), &["fetch BALU bus"], BUS);
    }

    // 17. A second run of main at another frame.
    {
        let one = x.honest(&input);
        let mut far = x.rom.clone();
        far.fp0 = FP0 + (1 << 30);
        let mut i2 = Inputs::new(5, 4);
        i2.w = some(5555);
        let two = run(&far, &i2.hints(), None).expect("the second run");
        let join = |a: &Run, b: &Run| {
            let mut r = a.clone();
            for k in 0..CHIPS {
                r.rows[k].data.extend_from_slice(&b.rows[k].data);
            }
            r
        };
        add(
            "17a a whole second run at another FP",
            x.claim(&join(&one, &two)),
            &["public bus", "step bus"],
            BUS,
        );
        // N, M and s of the first run, acc of the second.
        let (mut a, mut b) = (one, two);
        let k = a.one(PUBLIC, x.line(MAIN, 14), FP0);
        drop_rows(&mut a, PUBLIC, vec![k]);
        let ks = b.at(PUBLIC, x.line(MAIN, 11)..x.line(MAIN, 14), far.fp0);
        drop_rows(&mut b, PUBLIC, ks);
        let mut r = join(&a, &b);
        r.words[3] = b.words[3];
        add("17b two runs, each publishing a part", x.claim(&r), &["step bus"], BUS);
        // The same with a boot table that starts and ends both.
        let (v, mut t) = x.claim(&r);
        let main = &x.rom.routines[MAIN];
        let rows = [
            [main.first, x.line(MAIN, 14), FP0, 1],
            [main.first, x.line(MAIN, 11), far.fp0, 1],
            [x.line(MAIN, 14), main.past(), far.fp0, 1],
        ];
        for (k, row) in rows.iter().enumerate() {
            for (col, v) in row.iter().enumerate() {
                t.tables[BOOT_AT][col][k] = FE::from(*v);
            }
        }
        add("17c the same, the boot table changed to match", (v, t), &["fixed"], FIXED);
    }

    // 18. A row past Q's last line, which writes another result.
    {
        let (acc, fp, forged) = (x.acc(), x.pass2(1), some(98));
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 2).then_some(forged)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let any = r.one(HINT, x.line(BODY1, 0), x.pass1(0));
        let past = x.rom.routines[Q].past();
        copy(&mut r, HINT, &[any], |row| {
            set(row, hint::cols::OUT_ADDR, &[R as u64]);
            set(row, hint::cols::V0, &forged);
            set(row, c::PC[HINT], &[past, x.q(1)]);
        });
        add(
            "18 a run past a routine's end",
            x.claim(&r),
            &["fetch HINT bus", "step bus"],
            BUS,
        );
    }

    // 19. One cell of a fixed table changed, and everything run by it.
    {
        let mut cell = |name: &str, chip: usize, line: u64, f: usize, v: u64, i: &Inputs| {
            let mut rom = x.rom.clone();
            let row = rom.chips[chip].iter_mut().find(|l| l.line == line).expect("the line");
            assert_ne!(row.f[f], v);
            row.f[f] = v;
            let r = run(&rom, &i.hints(), Some(Bend::default())).expect("a run of the other ROM");
            let t = trace(&key(&rom, &r.words, heights(cap)), &r);
            add(name, (key(&x.rom, &r.words, heights(cap)), t), &["fixed"], FIXED);
        };
        cell("19a CONST: acc starts at 7", CONST, x.line(MAIN, 6), 1, 7, &input);
        cell("19b BALU: loop 2 counts down from N", BALU, x.line(MAIN, 5), 0, N as u64, &input);
        cell("19c XALU: y_5 is a - y_4, not w - y_4", XALU, x.line(BODY2, 13), 0, A as u64, &input);
        cell("19d PTR: the sum of a pass, not its hint", PTR, x.line(BODY2, 5), 2, H1 as u64 + 1, &input);
        cell("19h COPY: s is the last hint", COPY, x.line(MAIN, 9), 1, 0, &input);
        cell("19e PUBLIC: s published for acc", PUBLIC, x.line(MAIN, 14), 0, x.p.s_fin as u64, &input);
        cell("19f CTRL: loop 1's cap one higher", CTRL, loop1, 8, cap + 1, &Inputs::new(cap + 1, 4));
        // Forgery 3 with a range table that holds -1.
        let r = x.bent(&Inputs::new(cap + 1, 4), Bend::default());
        let (v, mut t) = x.claim(&r);
        let spare = (0..1 << 16)
            .rev()
            .find(|&k| t.tables[RANGE_AT][1][k] == FE::zero())
            .expect("an unused value");
        t.tables[RANGE_AT][0][spare] = FE::zero() - FE::one();
        t.tables[RANGE_AT][1][spare] = FE::one();
        add("19g RANGE: a row holds -1, N over the cap", (v, t), &["fixed"], FIXED);
    }

    // 20. One published word changed.
    {
        let r = x.honest(&input);
        let mut words = r.words.clone();
        words[3] = plus_one(words[3]);
        let (_, t) = x.claim(&r);
        let v = key(&x.rom, &words, heights(cap));
        add("20a a word changed, the prover keeps the true one", (v, t), &["fixed"], FIXED);
        let v = key(&x.rom, &words, heights(cap));
        let t = trace(&v, &r);
        add("20b a word changed on both sides", (v, t), &["public bus"], BUS);
    }

    // 21 and 22. Rows no control row entered. Body 1 (a hint, then a sum) at a
    // frame whose first cell is Q's result in pass 1 of loop 2.
    {
        let (acc, fp) = (x.acc(), x.pass2(1));
        let target = x.q(1) + R as u64;
        let read_as = |v: Word| {
            let read = |s: Site, _: u64, _: Option<Word>| {
                (s.line == acc && s.fp == fp && s.slot == 2).then_some(v)
            };
            x.bent(&input, Bend { read: Some(&read), ..Bend::default() })
        };
        // Appends `n` passes of body 1 from frame `target`, on the sum below it.
        let body = |r: &mut Run, n: u64| {
            let h = r.one(HINT, x.line(BODY1, 0), x.pass1(0));
            let e = r.one(XALU, x.line(BODY1, 1), x.pass1(0));
            let below = r.one(XALU, x.line(Q, R as u64 - 2), x.q(1));
            use xalu::cols as l;
            let below = r.rows[XALU].row(below);
            let mut s: [FE; 3] = std::array::from_fn(|j| below[l::OUT0 + j]);
            for i in 0..n {
                let (at, v) = (target + i * S1 as u64, some(99 + i));
                copy(r, HINT, &[h], |row| {
                    set(row, hint::cols::V0, &v);
                    set(row, c::PC[HINT] + 1, &[at]);
                });
                let a = s;
                s = std::array::from_fn(|j| a[j] + FE::from(v[j]));
                copy(r, XALU, &[e], |row| {
                    row[l::A0..l::A0 + 3].copy_from_slice(&a);
                    set(row, l::B0, &v[..3]);
                    row[l::OUT0..l::OUT0 + 3].copy_from_slice(&s);
                    set(row, c::PC[XALU] + 1, &[at]);
                });
            }
        };
        let mut r = read_as(some(99));
        body(&mut r, 1);
        add("21a a body with a hint at a frame nobody entered", x.claim(&r), &["step bus"], BUS);
        // The body's own-frame pointer line, alone.
        let at = target - (HC as u64 - 2);
        let mut r = read_as([at + W as u64, 0, 0, 0]);
        let k = r.one(PTR, x.line(BODY2, 61), fp);
        copy(&mut r, PTR, &[k], |row| {
            set(row, c::ptr::FP, &[at]);
            set(row, c::ptr::X, &[at]);
        });
        add("21b a pointer line at a frame nobody entered", x.claim(&r), &["step bus"], BUS);
        // Passes of loop 1 that no ENTER started.
        for n in [1, 2] {
            let mut r = read_as(some(99));
            body(&mut r, n);
            let any = r
                .at(CTRL, loop1..loop1 + 1, FP0)
                .into_iter()
                .find(|&k| r.rows[CTRL].row(k)[ctrl::ITER] == FE::one())
                .expect("a pass");
            for i in 0..n {
                copy(&mut r, CTRL, &[any], |row| {
                    set(row, ctrl::N, &[n - i, target + i * S1 as u64 - S1 as u64]);
                });
            }
            add(&format!("22 a run of {n} passes with no ENTER"), x.claim(&r), &["loop bus"], BUS);
        }
    }
    out
}

/// 26 to 28: the program whose extension ALU has the pointer slot.
fn slot_forgeries(cap: u64) -> Vec<Forgery> {
    use c::slot as sl;
    use xalu::cols as l;
    let x = At { cap, rom: checked_with(cap, true), p: places(cap) };
    let input = Inputs::new(5, 4);
    let mut out: Vec<Forgery> = vec![];
    let mut add = |name: &str, (v, t): (Key, Trace), breaks: &[&'static str], error| {
        out.push(Forgery { name: name.into(), v, t, breaks: breaks.to_vec(), error });
    };
    let fp = x.pass2(1);
    // `line` under `fp` reads `v` as operand A (and `q` as its pointer).
    let bent = |line: u64, fp: u64, v: Option<Word>, q: Option<u64>| {
        let read = |s: Site, _: u64, _: Option<Word>| match s.slot {
            _ if s.line != line || s.fp != fp => None,
            0 => v,
            POINTER => q.map(|q| [q, 0, 0, 0]),
            _ => None,
        };
        x.bent(&input, Bend { read: Some(&read), ..Bend::default() })
    };
    let edit = |r: &mut Run, line: u64, fp: u64, cells: &[(usize, u64)]| {
        let k = r.one(XALU, line, fp);
        for &(col, v) in cells {
            set(r.rows[XALU].row_mut(k), col, &[v]);
        }
    };
    let result = |r: &Run, line: u64, fp: u64| -> Word {
        let row = r.rows[XALU].row(r.one(XALU, line, fp));
        std::array::from_fn(|j| if j < 3 { canon(&row[l::OUT0 + j]) } else { 0 })
    };
    let h = x.honest(&input);

    // y_2 = y_1 * y_0 + a, an ordinary line, takes y_1 of the pass before.
    let (y1, y2) = (x.line(BODY2, 8), x.line(BODY2, 9));
    let old = result(&h, y1, x.pass2(0));
    let mut r = bent(y2, fp, Some(old), None);
    edit(&mut r, y2, fp, &[(sl::Q, x.pass2(0))]);
    add("26a IS_PTR = 0, Q the frame of the pass before", x.claim(&r), &["constraint 29 of XALU"], BATCH);
    // The same by a pointer the row says it has: its cell is a real pointer.
    let to = x.pass1(2);
    let (off, a) = (field(PA), field(SUM));
    let sum = result(&h, x.line(BODY1, 1), to);
    let mut r = bent(y2, fp, Some(sum), None);
    let cells = [(sl::Q, to), (sl::OFF_P, off), (sl::IS_PTR, 1), (l::A_ADDR, a)];
    edit(&mut r, y2, fp, &cells);
    add("27a an ordinary line that reads through a pointer", x.claim(&r), &["fetch XALU bus"], BUS);

    // The last line reads w through [-1]: the pointer read as another value.
    let acc = x.line(BODY2, 62);
    let away = x.pass1(0) - x.p.w as u64;
    let r = bent(acc, fp, None, Some(away));
    add("26b the pointer read as another", x.claim(&r), &["memory bus"], BUS);
    // The line says it has no pointer: A at FP + w's offset, a cell of a later
    // pass, with as many passes as that takes.
    {
        let there = fp + x.p.w as u64;
        let m = 3 + (x.p.w / S2) as u64;
        let more = Inputs::new(m, m);
        let h = x.honest(&more);
        let row = (0..h.rows[XALU].len())
            .map(|k| h.rows[XALU].row(k))
            .find(|row| canon(&(row[l::OUT_ADDR] + row[c::PC[XALU] + 1])) == there)
            .expect("an extension-ALU cell of a later pass");
        let v = std::array::from_fn(|j| if j < 3 { canon(&row[l::OUT0 + j]) } else { 0 });
        // A lie in the carry reaches later passes' last lines only.
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 0).then_some(v)
        };
        let mut r = x.bent(&more, Bend { read: Some(&read), ..Bend::default() });
        edit(&mut r, acc, fp, &[(sl::Q, fp), (sl::OFF_P, 0), (sl::IS_PTR, 0)]);
        add("27b IS_PTR = 0 on a line that has a pointer", x.claim(&r), &["fetch XALU bus"], BUS);
    }
    // Q reads w through its argument; now through its caller's pointer to a.
    let first = x.line(Q, 0);
    let a_cell = x.pass1(2);
    let r = bent(first, x.q(1), None, Some(a_cell));
    add("26c Q's pointer read as its caller's other one", x.claim(&r), &["memory bus"], BUS);
    let mut r = r;
    edit(&mut r, first, x.q(1), &[(sl::OFF_P, field(PA - HC))]);
    add("27c OFF_P not the program's", x.claim(&r), &["fetch XALU bus"], BUS);
    // The right pointer, another offset: main's sum in place of w.
    let s_fin = result(&h, x.line(BODY1, 1), x.pass1(4));
    let mut r = bent(acc, fp, Some(s_fin), None);
    edit(&mut r, acc, fp, &[(l::A_ADDR, x.p.s_fin as u64)]);
    add("27d another offset past the right pointer", x.claim(&r), &["fetch XALU bus"], BUS);

    // 28. M is published as M + 1.
    {
        let site = x.line(MAIN, 12);
        let read = |s: Site, _: u64, v: Option<Word>| {
            (s.line == site).then(|| plus_one(v.expect("M")))
        };
        let r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let (m, v) = (FP0 + M as u64, input.m + 1);
        let neg = canon(&(FE::zero() - FE::one()));
        let mut pad = |name: &str, cells: &[(usize, u64)], breaks: &[&'static str]| {
            let (k, mut t) = x.claim(&r);
            for &(col, v) in cells {
                t.tables[XALU][col][r.rows[XALU].len()] = FE::from(v);
            }
            add(name, (k, t), breaks, BATCH);
        };
        let fp = c::PC[XALU] + 1;
        pad(
            "28a padding XALU row, IS_PTR = -1",
            &[(sl::IS_PTR, neg), (sl::Q, v), (fp, v), (sl::OFF_P, m - v)],
            &["constraint 28 of XALU"],
        );
        pad(
            "28b padding XALU row, IS_PTR = -1, Q not FP",
            &[(sl::IS_PTR, neg), (sl::Q, v), (sl::OFF_P, m)],
            &["constraint 28 of XALU", "constraint 29 of XALU"],
        );
        pad(
            "14c padding XALU row with MULT = 1, slot",
            &[(l::OUT_ADDR, m), (l::OUT0, v), (l::MULT, 1)],
            &["constraint 27 of XALU"],
        );
        pad(
            "15b padding XALU row, ADD = 1, MULADD = -1, slot",
            &[(l::SEL_ADD, 1), (l::SEL_MULADD, neg), (l::A0, v), (l::OUT0, v), (l::C_ADDR, m), (l::C0, v)],
            &["constraint 21 of XALU", "constraint 25 of XALU"],
        );
    }
    // A real ordinary line that sends (FP + OFF_P, FP): in main's frame there is
    // none, so body 1's sum offers its own frame's base as its hint.
    {
        let (line, at) = (x.line(BODY1, 1), x.pass1(1));
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == line && s.fp == at && s.slot == 1).then_some([at, 0, 0, 0])
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let neg = canon(&(FE::zero() - FE::one()));
        edit(&mut r, line, at, &[(sl::IS_PTR, neg)]);
        add("28c IS_PTR = -1 on a real line", x.claim(&r), &["fetch XALU bus"], BUS);
    }
    out
}

/// The second program's cells: p, q, c = [p + reach], d = [q], e = c + 0, and
/// o, a pointer into the own frame.
const TOY_P: Off = 2;
const TOY_C: Off = 4;
const TOY_D: Off = 5;
const TOY_E: Off = 7;
const TOY_O: Off = 8;

/// The bases of p and q are hints; every chip has a line.
fn toy_source(reach: Off) -> Vec<Source> {
    let i = Src::I;
    let lines = vec![
        i(Op::Hint { out: 0 }),
        i(Op::Hint { out: 1 }),
        i(Op::Ptr { r: Some(0), k: 0, hi: reach, w: TOY_P }),
        i(Op::Ptr { r: Some(1), k: 0, hi: 0, w: 3 }),
        i(Op::Copy { p: TOY_P, a: reach, w: TOY_C }),
        i(Op::Copy { p: 3, a: 0, w: TOY_D }),
        i(Op::Const { out: 6, v: [0; 4] }),
        i(Op::Xalu { op: ADD, a: TOY_C, b: 6, c: 0, out: TOY_E }),
        i(Op::Ptr { r: None, k: 0, hi: 0, w: TOY_O }),
        i(Op::Copy { p: TOY_O, a: 0, w: 9 }),
        i(Op::Balu { op: ADD, a: 0, b: 6, c: 0, out: 10 }),
        Src::Call { h: 11, callee: 1 },
        i(Op::Public { a: TOY_C, index: 0 }),
        i(Op::Public { a: TOY_E, index: 1 }),
    ];
    let one = vec![i(Op::Const { out: 0, v: [1, 0, 0, 0] })];
    vec![Source { n_args: 0, lines }, Source { n_args: 0, lines: one }]
}

fn toy(reach: Off) -> Rom {
    layout(&toy_source(reach), FP0)
}

/// The second program with a loop of one line: its body copies the owner's
/// cell `a`, main copies the last pass's cell through the exit pointer at `ptr`
/// into `w` and publishes it.
fn looped(a: Off, ptr: Off, w: Off) -> Rom {
    let mut p = toy_source(0);
    let i = Src::I;
    let end = p[0].lines.len() - 2;
    let konst = |out, v| i(Op::Const { out, v: [v, 0, 0, 0] });
    p[0].lines.splice(
        end..end,
        [
            konst(16, 1),
            konst(20, 9),
            konst(LOOPED_H - 3, 0),
            Src::Loop { h: LOOPED_H, s: 3, callee: 2, n: 16, ptr, nmax: 4 },
            i(Op::Copy { p: ptr, a: 0, w }),
            i(Op::Public { a: w, index: 2 }),
        ],
    );
    p.push(Source { n_args: 1, lines: vec![i(Op::Copy { p: -1, a, w: 0 })] });
    layout(&p, FP0)
}
const LOOPED_H: Off = 24;

/// The second program with a loop at 24 whose body runs a loop of its own and
/// copies, into its cell 11, the first cell of the last inner pass of the pass
/// before, through the pointer in cell 10. `start` writes that pointer for the
/// first pass (main's cell 21). main copies the last pass's cell 11 into 51 and
/// publishes it. Where `start` is a loop, its body, routine 4, copies its
/// owner's cell 51.
fn carried(start: Src) -> Rom {
    let copy = |p, a, w| Src::I(Op::Copy { p, a, w });
    let mut routines = vec![
        (
            1,
            vec![
                one_at(0),
                one_at(1),
                Src::Loop { h: 4, s: 3, callee: 3, n: 0, ptr: 10, nmax: 2 },
                copy(10 - 13, 0, 11),
            ],
        ),
        (1, vec![copy(-1, 0, 0)]),
    ];
    if matches!(start, Src::Loop { .. }) {
        routines.push((1, vec![copy(-1, 51, 0)]));
    }
    extended(
        &[
            one_at(16),
            one_at(52),
            start,
            one_at(22),
            Src::Loop { h: 24, s: 13, callee: 2, n: 16, ptr: 50, nmax: 2 },
            copy(50, 11, 51),
            Src::I(Op::Public { a: 51, index: 2 }),
        ],
        &routines,
    )
}

/// The second program and two routines nobody calls, A and B, that call each
/// other at offset 0. With `hint`, A's first line writes its cell 0.
fn ring(hint: bool) -> Rom {
    let mut p = toy_source(0);
    let line = |out| Src::I(Op::Const { out, v: [0; 4] });
    p.push(Source { n_args: 0, lines: vec![line(0), line(1)] });
    p.push(Source { n_args: 0, lines: vec![line(0)] });
    let mut rom = layout(&p, FP0);
    let [a, b] = [2, 3].map(|r: usize| rom.routines[r].first);
    rom.chips[CONST].retain(|l| l.line < a);
    // Without the hint, A is its call line alone.
    let call_b = if hint { a + 1 } else { a };
    if !hint {
        rom.routines[2].len = 1;
    }
    let mut put = |line: u64, op: Op| {
        let (chip, f) = op.encode();
        rom.chips[chip].push(RomLine { line, f });
    };
    if hint {
        put(a, Op::Hint { out: 0 });
    }
    put(call_b, Op::Call { h: 0, first: b, past: b + 1 });
    put(b, Op::Call { h: 0, first: a, past: call_b + 1 });
    for (r, line) in [(2, call_b), (3, b)] {
        let q = &mut rom.routines[r];
        q.frame = Off::from(hint);
        q.holes = vec![Hole { line, at: 0, size: q.frame }];
    }
    rom
}

#[test]
fn the_second_program_is_accepted_when_its_pointers_look_down() {
    let accept = |rom: &Rom, hints: &[Word], words: &[Word]| {
        validate_rom(rom).expect("the checker takes it");
        let r = run(rom, hints, None).expect("an honest run");
        assert_eq!(r.words, words);
        let v = key(rom, &r.words, heights(CAP));
        let t = trace(&v, &r);
        assert_eq!(diagnose(&v, &t), Vec::<String>::new());
        assert_eq!(judge(&v, &t), Verdict::Accepted);
    };
    let one = |v: u64| [v, 0, 0, 0];
    // p at the first hint, just below its own cell with and without a reach.
    accept(&toy(0), &[one(FP0 + 1), one(FP0 + 2)], &[one(FP0 + 2); 2]);
    accept(&toy(1), &[one(FP0), one(FP0 + 2)], &[one(FP0 + 2); 2]);
    // A base below address 0 whose last offset is still above it.
    let below = canon(&(FE::zero() - FE::from(5u64)));
    let mut far = toy_source(0);
    far[0].lines[2] = Src::I(Op::Ptr { r: Some(0), k: FP0 as Off + 6, hi: 0, w: TOY_P });
    accept(&layout(&far, FP0), &[one(below), one(FP0 + 2)], &[one(FP0 + 2); 2]);
    let hints = [one(FP0 + 1), one(FP0 + 2)];
    accept(&looped(20, 40, 41), &hints, &[one(FP0 + 2), one(FP0 + 2), one(9)]);
    // A pointer carried from pass to pass, the first one made by a pointer line.
    let c = one(FP0 + 2);
    accept(&carried(ptr_at(None, 6, 0, 21)), &hints, &[c, c, [0; 4]]);
}

/// NOT wrong traces of the real program. These are other programs, which the
/// checker refuses; each has a FALSE result that the verifier accepts if the
/// checker is skipped. They show that the rule which refuses each is needed: no
/// rule on the trace covers it.
#[test]
fn programs_only_the_checker_stops() {
    let forged = some(55);
    let one = |v: u64| [v, 0, 0, 0];
    let line = |rom: &Rom, k| at(rom, 0, k);
    let takes = |what: &str, rom: &Rom, e: RomError, r: &Run, index: usize| {
        assert_eq!(validate_rom(rom), Err(e), "{what}");
        assert_eq!(broken_rules(rom), [e], "{what}: no other rule");
        assert_eq!(r.words[index], forged, "{what}: any value");
        let v = key(rom, &r.words, heights(CAP));
        let t = trace(&v, r);
        assert_eq!(diagnose(&v, &t), Vec::<String>::new(), "{what}");
        let verdict = judge(&v, &t);
        eprintln!("J3 CHECKER-ONLY PROGRAM {what}: validate_rom refuses it, {e:?}; if it is skipped: {verdict:?}");
        assert_eq!(verdict, Verdict::Accepted, "{what}");
    };
    // The first read of a cell nobody wrote yet is any value.
    let free = |_: Site, _: u64, v: Option<Word>| v.is_none().then_some(forged);
    let bend = || Some(Bend { read: Some(&free), ..Bend::default() });

    // A copy whose pointer is a hint: c = [c]. (The pointer line on that hint
    // would refuse it, so it takes the other one.)
    let mut p = toy_source(0);
    p[0].lines[2] = Src::I(Op::Ptr { r: Some(1), k: 0, hi: 0, w: TOY_P });
    p[0].lines[4] = Src::I(Op::Copy { p: 0, a: 0, w: TOY_C });
    let rom = layout(&p, FP0);
    let hints = [one(FP0 + TOY_C as u64), one(FP0)];
    let r = run(&rom, &hints, bend()).expect("a run");
    takes("a copy through a hint", &rom, RomError::NotAPointer { line: line(&rom, 4) }, &r, 0);

    // An offset past HI: base 1, read 3 further.
    let mut p = toy_source(0);
    p[0].lines[4] = Src::I(Op::Copy { p: TOY_P, a: 3, w: TOY_C });
    let rom = layout(&p, FP0);
    let r = run(&rom, &[one(FP0 + 1), one(FP0)], bend()).expect("a run");
    takes("an offset past HI", &rom, RomError::PointerReach { line: line(&rom, 4) }, &r, 0);

    // A pass that reads its own cell through its owner's pointer.
    let hints = [one(FP0 + 1), one(FP0 + 2)];
    let rom = looped(LOOPED_H, 40, 41);
    let r = run(&rom, &hints, bend()).expect("a run");
    let e = RomError::PointerReach { line: at(&rom, 2, 0) };
    takes("an owner's pointer into the hole", &rom, e, &r, 2);

    // An exit pointer below its hole: main's cell 18 is the last pass's cell,
    // which is main's cell 18.
    let rom = looped(18, 17, 18);
    let r = run(&rom, &hints, bend()).expect("a run");
    let low = |rom: &Rom, k| RomError::ExitPointerLow { line: line(rom, k) };
    takes("an exit pointer below the hole", &rom, low(&rom, 15), &r, 2);

    // The same pointer as a call's argument: the callee, whose hole lies below
    // the loop's, copies the last pass's cell; the pass copies the callee's.
    let public = |a| Src::I(Op::Public { a, index: 2 });
    let copy_at = |p, a, w| Src::I(Op::Copy { p, a, w });
    let rom = extended(
        &[
            one_at(16),
            one_at(21),
            Src::Loop { h: 24, s: 3, callee: 2, n: 16, ptr: 18, nmax: 2 },
            Src::Call { h: 19, callee: 3 },
            public(19),
        ],
        &[(1, vec![copy_at(-1, 19, 0)]), (1, vec![copy_at(-1, 0, 0)])],
    );
    let r = run(&rom, &hints, bend()).expect("a run");
    takes("an exit pointer below the hole, passed to a call", &rom, low(&rom, 14), &r, 2);

    // Carried: each outer pass copies through the exit pointer of the pass
    // before, the first through main's loop at 55, whose hole lies above the
    // outer loop's. main copies the last outer pass's copy into cell 51, which is
    // what the loop at 55 copies.
    let rom = carried(Src::Loop { h: 55, s: 3, callee: 4, n: 16, ptr: 21, nmax: 2 });
    let r = run(&rom, &hints, bend()).expect("a run");
    takes("an exit pointer below the hole, carried by an outer loop", &rom, low(&rom, 14), &r, 2);

    // A ring of calls nobody entered, with a hint: A at the frame whose cell 0
    // is main's cell 6, the 0 that e = c + 0 adds.
    let rom = ring(true);
    let e_line = line(&rom, 7);
    let c = one(FP0 + 2);
    let gap: Word = std::array::from_fn(|k| canon(&(FE::from(forged[k]) - FE::from(c[k]))));
    let read = |s: Site, _: u64, _: Option<Word>| (s.line == e_line && s.slot == 1).then_some(gap);
    let mut r = run(&rom, &hints, Some(Bend { read: Some(&read), ..Bend::default() })).expect("a run");
    let fp = FP0 + 6;
    let (a, b) = (rom.routines[2].first, rom.routines[3].first);
    copy(&mut r, HINT, &[0], |row| {
        set(row, hint::cols::OUT_ADDR, &[0]);
        set(row, hint::cols::V0, &gap);
        set(row, c::PC[HINT], &[a, fp]);
    });
    for (at, first, past) in [(a + 1, b, b + 1), (b, a, a + 2)] {
        copy(&mut r, CTRL, &[0], |row| {
            set(row, c::ctrl::PC, &[at, fp]);
            set(row, c::ctrl::H, &[0, 0, first, past]);
        });
    }
    takes("a ring of calls", &rom, RomError::CallCycle { routine: 2 }, &r, 1);
}

/// Every wrong trace breaks exactly the rules it is meant to break, and the
/// VERIFIER refuses it, with the error those rules give.
#[test]
fn every_wrong_trace_is_refused_by_the_verifier() {
    refuse_all(CAP);
}

/// The same at a height where the card's kernels run.
#[test]
#[ignore = "run on a card box with --ignored --nocapture"]
fn every_wrong_trace_is_refused_on_the_card() {
    refuse_all(cap_for(env("J3_FORGE_LOG", 18)));
}

fn refuse_all(cap: u64) {
    let mut bad = vec![];
    for f in forgeries(cap).into_iter().chain(slot_forgeries(cap)) {
        let found = diagnose(&f.v, &f.t);
        let mut want: Vec<&str> = f.breaks.clone();
        want.sort_unstable();
        let mut got: Vec<&str> = found.iter().map(String::as_str).collect();
        got.sort_unstable();
        let as_meant = !got.is_empty()
            && want.iter().all(|w| got.iter().any(|g| g.starts_with(w)))
            && got.iter().all(|g| want.iter().any(|w| g.starts_with(w)));
        let verdict = judge(&f.v, &f.t);
        eprintln!("J3 FORGERY {} | breaks: {} | {verdict:?}", f.name, found.join(", "));
        match &verdict {
            Verdict::Accepted => bad.push(format!("ACCEPTED: {}", f.name)),
            Verdict::NoEvidence(e) => bad.push(format!("no evidence: {} ({e})", f.name)),
            Verdict::Refused(e) if !e.contains(f.error) => {
                bad.push(format!("another refusal: {} ({e}, not {})", f.name, f.error))
            }
            Verdict::Refused(_) => {}
        }
        if !as_meant {
            bad.push(format!("{}: breaks {found:?}, meant {:?}", f.name, f.breaks));
        }
    }
    eprintln!("J3 FORGERIES at cap {cap}: {} not as meant; {}", bad.len(), host_memory());
    assert!(bad.is_empty(), "{bad:#?}");
}

// --------------------- cells nothing on their row constrains --------------------

/// Changes every cell of every row of an honest trace, one at a time, and
/// lists the columns where some row's constraints and bus tokens do not move.
/// Such a cell must be one no rule reads: the list is checked by hand.
#[test]
fn cells_nothing_constrains() {
    for slot in [false, true] {
        sweep(&checked_with(CAP, slot));
    }
}

fn sweep(rom: &Rom) {
    let input = Inputs::new(17, 9);
    let v = key(rom, &input.native(), heights(CAP));
    let t = trace(&v, &run(rom, &input.hints(), None).expect("an honest run"));
    let mut free: std::collections::BTreeMap<String, usize> = Default::default();
    for (chip, name) in NAMES.iter().enumerate() {
        let cols = &t.tables[chip];
        let real = air::real_cols(chip);
        for r in 0..cols[0].len() {
            let kind = match real.iter().position(|&k| cols[k][r] == FE::one()) {
                None => "padding".to_string(),
                Some(k) if chip == XALU || chip == BALU || chip == CTRL => format!("kind {k}"),
                Some(_) => "real".into(),
            };
            // One padding row stands for all of them.
            if kind == "padding" && r + 1 < cols[0].len() {
                continue;
            }
            for k in 0..cols.len() {
                if v.row_is_blind(chip, k, &|j| cols[j][r]) {
                    *free.entry(format!("{name} {kind} column {k}")).or_default() += 1;
                }
            }
        }
    }
    let real: Vec<_> = free.iter().filter(|(k, _)| !k.contains("padding")).collect();
    let mut padding: std::collections::BTreeMap<&str, Vec<&str>> = Default::default();
    for k in free.keys().filter(|k| k.contains("padding")) {
        let (chip, col) = k.split_once(" padding column ").expect("a name");
        padding.entry(chip).or_default().push(col);
    }
    for (k, n) in &real {
        eprintln!("J3 FREE {k}: {n} rows (slot {})", rom.slot);
    }
    eprintln!("J3 FREE on padding rows (slot {}): {padding:?}", rom.slot);
    // By hand: a third operand that the operation does not use, and on control
    // rows the loop columns of a kind that has no loop token.
    for (k, _) in &real {
        let ok = (k.starts_with("BALU") && k.ends_with(&format!(" {}", balu::cols::C)))
            || (k.starts_with("XALU")
                && (0..3).any(|j| k.ends_with(&format!(" {}", xalu::cols::C0 + j))))
            || [c::ctrl::N, c::ctrl::PREV].iter().any(|j| **k == format!("CTRL kind 0 column {j}"))
            || **k == format!("CTRL kind 1 column {}", c::ctrl::PREV);
        assert!(ok, "{k} is read by no rule");
    }
}

// ------------------------------------ time -----------------------------------

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

/// This process's host memory, now and at its highest (Linux only).
fn host_memory() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let gib = |key: &str| {
        let kib = status.lines().find_map(|l| l.strip_prefix(key)?.split_whitespace().next()?.parse().ok());
        kib.map_or("?".into(), |k: f64| format!("{:.1}", k / (1u64 << 20) as f64))
    };
    format!("host memory {} GiB, highest {} GiB", gib("VmRSS:"), gib("VmHWM:"))
}

#[test]
#[ignore = "writes the extension ALU's zerocheck program to J3_ZC"]
fn export_the_compiled_walk() {
    let dir = std::env::var("J3_ZC").expect("J3_ZC, a folder");
    for slot in [false, true] {
        println!("J3 SELECT {}", air::export_xalu(&dir, slot).expect("an export"));
    }
}

/// The largest cap whose small tables (base ALU, copies, control) fill the
/// height below the one they need at [`cap_for`]: the same extension-ALU height,
/// little padding elsewhere.
fn cap_full(log: usize) -> u64 {
    let small = heights(cap_for(log))[CTRL] - 1;
    ((1u64 << small) - 7) / 3
}

/// The size to time: `J3_LOG`, and `J3_FULL=1` for [`cap_full`].
fn timed_cap() -> u64 {
    let log = env("J3_LOG", 22);
    let cap = if env("J3_FULL", 0) == 1 { cap_full(log) } else { cap_for(log) };
    assert_eq!(heights(cap)[XALU], log, "the extension ALU's height");
    cap
}

/// Both forms of the machine and the plain form, on the same work.
struct Arms {
    /// Without and with the pointer slot.
    forms: Vec<(Key, Trace)>,
    plain_airs: Vec<air::Air>,
    plain: Trace,
    plain_logs: Vec<usize>,
}

impl Arms {
    fn new(cap: u64, slots: &[bool]) -> Self {
        let start = std::time::Instant::now();
        let input = Inputs::new(cap, cap);
        let words = input.native();
        let mut plain_form: Option<(Trace, Vec<usize>)> = None;
        let mut forms = vec![];
        for &slot in slots {
            let rom = checked_with(cap, slot);
            let r = run(&rom, &input.hints(), None).expect("an honest run");
            assert_eq!(r.words, words, "the machine against the native values");
            let v = key(&rom, &words, heights(cap));
            let t = trace(&v, &r);
            let (tables, logs) = plain(&r, &words);
            report(["J", "J+slot"][usize::from(slot)], &r, &v, &tables, &logs);
            match &plain_form {
                // The slot changes where w is read, not the work.
                Some((p, _)) => assert!(p.tables == tables, "one plain form for both"),
                None => plain_form = Some((Trace { tables }, logs)),
            }
            forms.push((v, t));
        }
        let (plain, plain_logs) = plain_form.expect("the plain form");
        eprintln!(
            "J3 TIME N=M={cap} built in {:.1} s; {}",
            start.elapsed().as_secs_f64(),
            host_memory()
        );
        Self { forms, plain_airs: air::plain_airs(), plain, plain_logs }
    }

    fn plain_parts(&self) -> Vec<air::Part<'_>> {
        air::parts(&self.plain_airs, &self.plain, &self.plain_logs)
    }

    fn verify_plain(&self, proved: &air::Proved) -> Result<(), String> {
        let shapes: Vec<(usize, usize)> =
            self.plain.tables.iter().zip(&self.plain_logs).map(|(c, &l)| (c.len(), l)).collect();
        let mut fixed = vec![vec![]; self.plain_airs.len()];
        fixed[4] = self.plain.tables[4].clone();
        air::verify_tables(&self.plain_airs, &shapes, &fixed, proved)
    }
}

/// Proves each arm in turn, `rounds` times after a warm-up that `check` reads,
/// and gives each arm's median commit, prove and total.
fn time(
    arms: &[(String, Vec<air::Part<'_>>)],
    rounds: usize,
    check: &dyn Fn(usize, &air::Proved) -> Option<Result<(), String>>,
) -> Vec<[f64; 3]> {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut times: Vec<Vec<[f64; 3]>> = vec![vec![]; arms.len()];
    for round in 0..=rounds {
        for (arm, (name, parts)) in arms.iter().enumerate() {
            multilinear::gpu::reset_reserved_window();
            let (commit, prove, proved) = air::prove(parts).expect("a proof");
            let peak = gib(multilinear::gpu::reserved_window_peak());
            let word = if round == 0 { check(arm, &proved) } else { None };
            eprintln!(
                "J3 TIME round {round} {name}: commit {commit:.3} prove {prove:.3} total {:.3} · \
                 card peak {peak:.2} GiB · {}{}",
                commit + prove,
                host_memory(),
                word.as_ref().map_or(String::new(), |w| format!(" · verified {w:?}")),
            );
            assert!(word.is_none_or(|w| w.is_ok()), "the warm-up verifies");
            if round > 0 {
                times[arm].push([commit, prove, commit + prove]);
            }
        }
    }
    times
        .iter()
        .map(|t| {
            std::array::from_fn(|k| {
                let mut v: Vec<f64> = t.iter().map(|t| t[k]).collect();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
            })
        })
        .collect()
}

/// The machine, without and with the pointer slot, against today's rows on the
/// same work: `2^J3_LOG` extension-ALU rows, alternating, after a warm-up that
/// is verified.
#[test]
#[ignore = "timing; run on a card box with --ignored --nocapture"]
fn timing_against_plain() {
    let cap = timed_cap();
    let a = Arms::new(cap, &[false, true]);
    let mut arms = vec![("plain".to_string(), a.plain_parts())];
    for ((v, t), name) in a.forms.iter().zip(["J", "J+slot"]) {
        arms.push((name.into(), v.parts(t)));
    }
    let med = time(&arms, env("J3_ROUNDS", 3), &|arm, proved| {
        Some(if arm == 0 { a.verify_plain(proved) } else { air::verify(&a.forms[arm - 1].0, proved) })
    });
    for (k, what) in ["commit", "prove", "total"].iter().enumerate() {
        let of = |arm: usize| format!("{:.3} ({:.3}x)", med[arm][k], med[arm][k] / med[0][k]);
        eprintln!(
            "J3 MEDIAN N=M={cap} {what}: plain {:.3} J {} J+slot {}",
            med[0][k],
            of(1),
            of(2)
        );
    }
}

/// Where the extra time of the form without the slot goes: the same block with
/// one table left out, or with today's extension-ALU table in place of its own.
/// Such a block does not balance, so nothing verifies it: only its time is read.
#[test]
#[ignore = "timing; run on a card box with --ignored --nocapture"]
fn where_the_extra_time_goes() {
    let cap = timed_cap();
    let a = Arms::new(cap, &[false]);
    let (v, t) = &a.forms[0];
    let all = v.parts(t);
    let plain = a.plain_parts();
    let cells = |parts: &[air::Part<'_>]| parts.iter().map(|p| p.cols.len() << p.log).sum::<usize>();
    let mut arms = vec![("plain".to_string(), plain.clone()), ("J".to_string(), all.clone())];
    for chip in [CTRL, PTR, COPY, BALU] {
        let left = (0..all.len()).filter(|&k| k != chip && k != air::ROM_AT + chip).map(|k| all[k]);
        arms.push((format!("J without {}", NAMES[chip]), left.collect()));
    }
    let mut old = all.clone();
    old[XALU] = plain[1];
    arms.push(("J with today's XALU".into(), old));
    let med = time(&arms, env("J3_ROUNDS", 5), &|_, _| None);
    let extra = med[1][2] - med[0][2];
    eprintln!("J3 SHARE N=M={cap}: plain {:.3} J {:.3}, extra {extra:.3} s", med[0][2], med[1][2]);
    let mut named = 0.0;
    for (k, (name, parts)) in arms.iter().enumerate().skip(2) {
        let d = med[1][2] - med[k][2];
        named += d;
        eprintln!(
            "J3 SHARE N=M={cap} {name}: {d:.3} s less, {:.0} % of the extra; {:.2} M cells less",
            100.0 * d / extra,
            (cells(&all) - cells(parts)) as f64 / 1e6
        );
    }
    eprintln!("J3 SHARE N=M={cap} the rest (range, boot, other programs, overlap): {:.3} s", extra - named);
}

/// What a row of each chip costs, in units of a row of today's extension ALU:
/// a block of one such table of `2^J3_LOG` rows, with a second table of the same
/// height beside it. The rows are real ones, repeated, and no padding. Such a
/// block does not balance, so nothing verifies it: only its time is read. The
/// chips other than the extension ALU have no compiled walk here.
#[test]
#[ignore = "timing; run on a card box with --ignored --nocapture"]
fn what_a_row_costs() {
    let log = env("J3_LOG", 22);
    let a = Arms::new(cap_for(log.min(16)), &[false, true]);
    // The real rows of a table, over and over, to `2^log`.
    let tall = |cols: &[Vec<FE>], real: &[usize]| -> Vec<Vec<FE>> {
        let is_real = |r: usize| real.iter().any(|&k| cols[k][r] != FE::zero());
        let n = (0..cols[0].len()).take_while(|&r| is_real(r)).count();
        cols.iter().map(|c| (0..1usize << log).map(|r| c[r % n]).collect()).collect()
    };
    let (v, t) = &a.forms[0];
    let (vs, ts) = &a.forms[1];
    let old = &a.plain_airs[1];
    let of = |chip: usize| tall(&t.tables[chip], &air::real_cols(chip));
    let plain = tall(&a.plain.tables[1], &air::real_cols(XALU));
    let second = [
        ("today's XALU", old, plain.clone()),
        ("J XALU", v.air(XALU), of(XALU)),
        ("J+slot XALU", vs.air(XALU), tall(&ts.tables[XALU], &air::real_cols(XALU))),
        ("CTRL", v.air(CTRL), of(CTRL)),
        ("PTR", v.air(PTR), of(PTR)),
        ("COPY", v.air(COPY), of(COPY)),
        ("J BALU", v.air(BALU), of(BALU)),
    ];
    let first = air::Part { air: old, cols: &plain, log };
    let mut arms = vec![("one table".to_string(), vec![first])];
    for (name, air, cols) in &second {
        arms.push((format!("and {name}"), vec![first, air::Part { air, cols, log }]));
    }
    let med = time(&arms, env("J3_ROUNDS", 3), &|_, _| None);
    let unit: [f64; 3] = std::array::from_fn(|k| med[1][k] - med[0][k]);
    for (k, (name, air, cols)) in second.iter().enumerate() {
        let d: [f64; 3] = std::array::from_fn(|j| med[k + 1][j] - med[0][j]);
        use stark::traits::AIR;
        eprintln!(
            "J3 ROW {name}: 2^{log} rows add commit {:.3} prove {:.3} total {:.3} s = {:.2} of a plain row \
             ({} columns, {:.2} of its cells; {} bus terms)",
            d[0],
            d[1],
            d[2],
            d[2] / unit[2],
            cols.len(),
            cols.len() as f64 / plain.len() as f64,
            air.bus_interactions().len()
        );
    }
}

/// Rows and cells by table, real and padded, against the plain form's.
fn report(form: &str, r: &Run, v: &Key, plain: &[Vec<Vec<FE>>], plain_logs: &[usize]) {
    let shapes = v.shapes();
    let (mut rows, mut real) = (0usize, 0usize);
    for (k, name) in NAMES.iter().enumerate() {
        let (n, (w, l)) = (r.rows[k].len(), shapes[k]);
        rows += n;
        real += n * w;
        eprintln!(
            "J3 ROWS {form} {name}: {n} real rows of 2^{l}, {w} columns, {} bus terms",
            v.interactions(k).len()
        );
    }
    for (k, (w, l)) in shapes.iter().enumerate().skip(CHIPS) {
        eprintln!("J3 ROWS {form} {}: 2^{l}, {w} columns", table_name(k));
    }
    let cells: usize = shapes.iter().map(|(w, l)| w << l).sum();
    let plain_cells: usize = plain.iter().zip(plain_logs).map(|(c, &l)| c.len() << l).sum();
    let extra: usize = [CTRL, PTR, COPY].iter().map(|&k| r.rows[k].len()).sum();
    eprintln!(
        "J3 ROWS {form} total: {rows} real rows, {real} real cells, {cells} cells with padding; plain \
         {plain_cells} cells ({:.3}x); control, pointer and copy rows {extra} = {:.2} %",
        cells as f64 / plain_cells as f64,
        100.0 * extra as f64 / rows as f64
    );
}
