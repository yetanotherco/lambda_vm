//! The program, its static checker's rules, honest runs, forgeries, timing.

use math::field::element::FieldElement;

use super::air::{
    self, BOOT_AT, E, EXPECTED_AT, F, FE, Key, RANGE_AT, TABLES, Trace, Verdict, Word, c, canon,
    diagnose, judge, key, table_name,
};
use super::exec::{Bend, Run, Site, plain, run, settle, trace};
use super::rom::*;
use crate::lfm::chips::{balu, const_, hint, public, xalu};

// -------------------------------- the program -------------------------------
// main (N, M, w): loop 1 runs N times, hints a_i and carries s = s + a_i; loop 2
// runs M times a body of 64 lines that reads w through its owner's pointer,
// loads a_(M-1-i) at an address it computes, calls Q (32 lines) and carries
// acc = acc * w + r. main publishes N, M, s and acc.

const FP0: u64 = 1 << 20;

const N: Off = 0;
const M: Off = 1;
const ZERO: Off = 2;
/// The bases of the last passes, written by the loops' exits.
const P1: Off = 3;
const P2: Off = 4;
const H1: Off = 8;
const S1: Off = 3;
/// Body 1: the hint, then the sum.
const SUM: Off = 1;

/// Body 2.
const K: Off = 2;
const FILL: Off = 7;
const FILLS: Off = 54;
const HC: Off = 62;
const R: Off = 31;
const ACC: Off = HC + 32;
const S2: Off = ACC + 2;

const MAIN: usize = 0;
const BODY1: usize = 1;
const BODY2: usize = 2;
const Q: usize = 3;

/// Extension-ALU rows a pass of both loops runs.
const XALU_A_PASS: usize = 1 + FILLS as usize + 1 + 32;

/// The offsets that depend on the cap.
#[derive(Clone, Copy)]
struct Places {
    cap: Off,
    /// `w` sits right after loop 1's hole.
    w: Off,
    s_fin: Off,
    h2: Off,
    acc_fin: Off,
}

fn places(cap: u64) -> Places {
    let cap = cap as Off;
    let w = H1 + cap * S1;
    let h2 = w + 3 + S2;
    Places { cap, w, s_fin: w + 2, h2, acc_fin: h2 + cap * S2 }
}

fn program(cap: u64) -> Vec<Source> {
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
        Src::Loop { h: H1, s: S1, callee: BODY1, n: N, ptr: P1, nmax: cap },
        Src::Loop { h: p.h2, s: S2, callee: BODY2, n: M, ptr: P2, nmax: cap },
        i(Op::Load { p: Some(P1), r: SUM, w: p.s_fin }),
        i(Op::Load { p: Some(P2), r: ACC, w: p.acc_fin }),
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
        i(Op::Load { p: Some(4), r: H1, w: 5 }),
        i(Op::Load { p: Some(-1), r: p.w, w: 6 }),
    ];
    let (a, w) = (5, 6);
    for j in 0..FILLS {
        let y = |k: Off| FILL + j - k;
        let out = if j == FILLS - 1 { HC - 1 } else { FILL + j };
        let x = |op, a, b, c| i(Op::Xalu { op, a, b, c, out });
        body2.push(match (j, j % 4) {
            (0, _) => x(MULADD, a, w, a),
            (1, _) => x(DIV, 1, w, 0),
            (2, _) => x(MULADD, y(1), y(2), a),
            (3, _) => x(MULBASE, y(1), 0, 0),
            (_, 0) => x(ADD, y(1), y(2), 0),
            (_, 1) => x(SUB, y(1), w, 0),
            (_, 2) => x(MUL, y(1), y(3), 0),
            _ => x(MULADD, y(1), a, y(2)),
        });
    }
    body2.push(i(Op::Load { p: None, r: w, w: HC - 2 }));
    body2.push(Src::Call { h: HC, callee: Q });
    body2.push(i(Op::Xalu { op: MULADD, a: ACC - S2, b: w, c: HC + R, out: ACC }));

    let (x, w) = (-1, -2);
    let q = (0..32)
        .map(|j| {
            let op = |op, a, b, c| i(Op::Xalu { op, a, b, c, out: j });
            match (j, j % 4) {
                (0, _) => op(MULADD, x, w, x),
                (1, _) => op(SUB, 0, w, 0),
                (_, 0) => op(ADD, j - 1, j - 2, 0),
                (_, 1) => op(SUB, j - 1, x, 0),
                (_, 2) => op(MUL, j - 1, j - 2, 0),
                _ => op(MULADD, j - 1, w, j - 2),
            }
        })
        .collect();
    assert_eq!(body2.len(), 64);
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
    // One pass over the cap fits too: a forger's rows are never short of room.
    let rows = [3 + 2 * cap, 1 + 3 * cap, XALU_A_PASS * cap, 4 + cap, 2 + 3 * cap, 4, 7 + 3 * cap];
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
    let mut q = vec![x * w + x];
    q.push(&q[0] - w);
    for j in 2..32 {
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
        let mut y = vec![a * w + a, w.inv().expect("w is not 0")];
        y.push(y[1] * y[0] + a);
        y.push(y[2] * X::from(S1 as u64));
        for j in 4..FILLS as usize {
            let v = match j % 4 {
                0 => y[j - 1] + y[j - 2],
                1 => y[j - 1] - w,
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
    let rom = layout(&program(cap), FP0);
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
        Src::Loop { h: H1, s: S1, callee: BODY1, n: p.w, ptr: P1, nmax: CAP },
    );
    assert_eq!(e, Err(RomError::ReadNotBelowWrite { line: at(&rom, MAIN, 7), off: p.w }));
    // The pointer of a load at a computed address.
    let e = changed(BODY2, 5, Src::I(Op::Load { p: Some(5), r: H1, w: 5 }));
    assert_eq!(e, Err(RomError::ReadNotBelowWrite { line: at(&rom, BODY2, 5), off: 5 }));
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
    // A carried value with no start: only the first pass misses it.
    let e = changed(MAIN, 6, Src::I(Op::Const { out: p.h2 - S2 + ACC - 1, v: [0; 4] }));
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
        Src::Loop { h: p.w, s: S2, callee: BODY2, n: M, ptr: P2, nmax: CAP };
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
        Src::Loop { h: H1, s: S1 - 1, callee: BODY1, n: N, ptr: P1, nmax: CAP },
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
    let op = Op::Balu { op: MULADD, a: ACC - S2, b: 6, c: HC + R, out: ACC };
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
    let line = at(&rom, BODY2, 8);
    let div = |a| Src::I(Op::Xalu { op: DIV, a, b: 6, c: 0, out: FILL + 1 });
    // The numerator is a loaded value: 0/0 leaves the quotient free.
    assert_eq!(changed(BODY2, 8, div(5)), Err(RomError::FreeQuotient { line }));
    // A constant that is 0 is no better.
    let mut p = program(CAP);
    p[BODY2].lines[1] = Src::I(Op::Const { out: 1, v: [0; 4] });
    assert_eq!(validate_rom(&layout(&p, FP0)), Err(RomError::FreeQuotient { line }));
    // Unread by any line, but a load at a computed address could reach it.
    let e = changed(Q, 30, Src::I(Op::Xalu { op: DIV, a: 29, b: 28, c: 0, out: 30 }));
    assert_eq!(e, Err(RomError::FreeQuotient { line: at(&rom, Q, 30) }));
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
    for (chip, field, v) in [(XALU, 4, 2), (BALU, 5, 1), (LOAD, 3, 2), (CTRL, 0, 1), (XALU, 9, 1)]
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
    let bad = Src::Loop { h: H1, s: S1, callee: BODY1, n: N, ptr: P1, nmax: 0 };
    let line = at(&good, MAIN, 7);
    assert_eq!(changed(MAIN, 7, bad), Err(RomError::BadCap { line }));
    let mut rom = good.clone();
    let row = rom.chips[CTRL].iter_mut().find(|l| l.line == line).expect("loop 1");
    row.f[4] += 1;
    assert_eq!(validate_rom(&rom), Err(RomError::BadTarget { line }));
    let e = changed(MAIN, 14, Src::I(Op::Public { a: p.acc_fin, index: 2 }));
    assert_eq!(e, Err(RomError::BadPublic { line: at(&good, MAIN, 14) }));
}
