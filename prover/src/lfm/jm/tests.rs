//! The program, its static checker's rules, honest runs, forgeries, timing.

use math::field::element::FieldElement;

use super::air::{
    self, BOOT_AT, E, FE, Key, RANGE_AT, Trace, Verdict, Word, c, canon, diagnose, judge, key,
    table_name,
};
use super::exec::{Bend, Run, Site, plain, run, trace};
use super::rom::*;
use crate::lfm::chips::{balu, const_, hint, xalu};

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
    // One pass over the cap fits too, and a second run's public words: a
    // forger's rows are never short of room.
    let rows = [3 + 2 * cap, 1 + 3 * cap, XALU_A_PASS * cap, 4 + cap, 2 + 3 * cap, 8, 7 + 3 * cap];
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

// -------------------------------- honest runs --------------------------------

/// The verifier's key for these words, and the same key as the prover's.
fn verifier(cap: u64, words: &[Word]) -> Key {
    key(&checked(cap), words, heights(cap))
}

#[test]
fn honest_runs_are_accepted() {
    let rom = checked(CAP);
    let mut shapes = None;
    for (n, m) in [(1, 1), (5, 4), (17, 9), (30, 30), (CAP, CAP), (5, 0), (0, 0)] {
        let input = Inputs::new(n, m);
        let r = run(&rom, &input.hints(), None).expect("an honest run");
        assert_eq!(r.words, input.native(), "N {n} M {m}: the machine against the native values");
        let v = verifier(CAP, &input.native());
        let t = trace(&v, &r);
        assert_eq!(diagnose(&v, &t), Vec::<String>::new(), "N {n} M {m}");
        assert_eq!(*shapes.get_or_insert(v.shapes()), v.shapes(), "one set of heights");
        let start = std::time::Instant::now();
        let verdict = judge(&v, &t);
        eprintln!("J3 HONEST N={n} M={m} -> {verdict:?} ({:.2} s)", start.elapsed().as_secs_f64());
        assert_eq!(verdict, Verdict::Accepted, "N {n} M {m}");
    }
    // A loop's count over its cap, and a load of a cell no pass wrote, stop
    // the honest interpreter.
    assert!(run(&rom, &Inputs::new(CAP + 1, 1).hints(), None).is_err());
    assert!(run(&rom, &Inputs::new(3, 4).hints(), None).is_err());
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
        let site = x.line(BODY2, 5);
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
        let (site, first) = (x.line(BODY2, 6), x.pass2(0));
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

    // 6. A call row and its callee's rows, twice.
    {
        let mut r = x.honest(&input);
        let call = r.one(CTRL, x.line(BODY2, 62), x.pass2(1));
        copy(&mut r, CTRL, &[call], |_| {});
        let body = r.at(XALU, x.line(Q, 0)..x.line(Q, 32), x.q(1));
        assert_eq!(body.len(), 32);
        copy(&mut r, XALU, &body, |_| {});
        add("6 a call row doubled", x.claim(&r), &["step bus"], BUS);
    }

    // 7. A callee that never runs; a hint row nobody entered writes its result.
    {
        let (acc, fp, forged) = (x.acc(), x.pass2(1), some(99));
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 2).then_some(forged)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        let body = r.at(XALU, x.line(Q, 0)..x.line(Q, 32), x.q(1));
        drop_rows(&mut r, XALU, body);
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
            (s.line == acc && s.fp == fp && s.slot == 0).then_some(old)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        add("9a carry of pass i-2 at the address of i-1", x.claim(&r), &["memory bus"], BUS);
        let k = r.one(XALU, acc, fp);
        let off = field(ACC - 2 * S2);
        set(r.rows[XALU].row_mut(k), xalu::cols::A_ADDR, &[off]);
        add("9b carry of pass i-2 at its own address", x.claim(&r), &["fetch XALU bus"], BUS);
    }

    // 10. A pointer read as another value: the owner's, then the exit's.
    {
        let (site, fp) = (x.line(BODY2, 6), x.pass2(1));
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

    // 11 and 13, on a second program whose pointers are hints, so that nothing
    // but the load's own order rule stands in the way.
    {
        let toy = toy();
        validate_rom(&toy).expect("the checker takes a hinted pointer");
        let v_free = some(55);
        let (l, d) = (at(&toy, 0, 2), at(&toy, 0, 3));
        let mut case = |name: &str, p: Off, q: Off, bent: bool| {
            let read = |s: Site, _: u64, _: Option<Word>| {
                let forged = s.slot == 1 && (s.line == l || (s.line == d && q == 2));
                forged.then_some(v_free)
            };
            let hints = [p, q].map(|o| [FP0 + o as u64, 0, 0, 0]);
            let bend = Bend { read: Some(&read), limbs_out_of_range: bent, ..Bend::default() };
            let r = run(&toy, &hints, Some(bend)).expect("a forged run");
            let v = key(&toy, &r.words, heights(cap));
            let t = trace(&v, &r);
            let (breaks, error): (&[&'static str], _) = if bent {
                (&["range bus"], BUS)
            } else {
                (&["constraint 3 of LOAD"], BATCH)
            };
            add(name, (v, t), breaks, error);
        };
        // c = [p] and d = [q]: p at d, q at c, any value.
        case("11a two loads that feed each other, limbs past 16 bits", 3, 2, true);
        case("11b two loads that feed each other, limbs in range", 3, 2, false);
        // e = c + 0 and c = [e].
        case("13a a load above its destination, limbs past 16 bits", 5, 0, true);
        case("13b a load above its destination, limbs in range", 5, 0, false);
    }

    // 12. M = N + 1: the first pass loads a_N, which nobody wrote.
    {
        let short = Inputs::new(5, 6);
        let (site, cell) = (x.line(BODY2, 5), x.pass1(5));
        let read = |s: Site, a: u64, v: Option<Word>| {
            (s.line == site && s.slot == 1 && a == cell && v.is_none()).then_some(some(66))
        };
        let r = x.bent(&short, Bend { read: Some(&read), ..Bend::default() });
        add("12 a load of a cell nobody writes", x.claim(&r), &["memory bus"], BUS);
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
        use c::load;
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
            "14e padding LOAD row with MULT = 1",
            LOAD,
            &[(load::OFF_W, m), (load::V0, v), (load::MULT, 1)],
            &["constraint 2 of LOAD"],
            BATCH,
        );
        pad(
            "15c padding LOAD row, IS_PTR = -1",
            LOAD,
            &[(load::IS_PTR, neg), (load::X, v), (load::FP, v), (load::OFF_P, m - v)],
            &["constraint 1 of LOAD"],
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
        cell("19c XALU: y_5 subtracts a, not w", XALU, x.line(BODY2, 12), 1, 5, &input);
        cell("19d LOAD: s is the last hint", LOAD, x.line(MAIN, 9), 1, 0, &input);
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

    // 21. Q's rows at a frame nobody entered: its arguments are Q's own first
    // cells, one of its cells sits on Q's result.
    {
        let (acc, fp) = (x.acc(), x.pass2(1));
        let h = x.honest(&input);
        let body = h.at(XALU, x.line(Q, 0)..x.line(Q, 32), x.q(1));
        let out_of = |k: usize| -> Word {
            let row = h.rows[XALU].row(body[k]);
            std::array::from_fn(|j| if j < 3 { canon(&row[xalu::cols::OUT0 + j]) } else { 0 })
        };
        let (a, w) = (ext(&out_of(1)), ext(&out_of(0)));
        let chain = native_q(&a, &w);
        let forged = word(&chain[R as usize - 2]);
        let read = |s: Site, _: u64, _: Option<Word>| {
            (s.line == acc && s.fp == fp && s.slot == 2).then_some(forged)
        };
        let mut r = x.bent(&input, Bend { read: Some(&read), ..Bend::default() });
        for (j, &k) in body.iter().enumerate() {
            copy(&mut r, XALU, &[k], |row| {
                use xalu::cols as l;
                let mut operand = |addr: usize, lanes: usize| {
                    let v = match canon(&row[addr]) {
                        o if o == field(-1) => a,
                        o if o == field(-2) => w,
                        o => chain[o as usize],
                    };
                    set(row, lanes, &word(&v)[..3]);
                };
                operand(l::A_ADDR, l::A0);
                operand(l::B_ADDR, l::B0);
                if row[l::SEL_MULADD] == FE::one() {
                    let mut operand = |addr: usize, lanes: usize| {
                        let v = match canon(&row[addr]) {
                            o if o == field(-1) => a,
                            o => chain[o as usize],
                        };
                        set(row, lanes, &word(&v)[..3]);
                    };
                    operand(l::C_ADDR, l::C0);
                }
                set(row, l::OUT0, &word(&chain[j])[..3]);
                set(row, c::PC[XALU] + 1, &[x.q(1) + 2]);
            });
        }
        add("21 a routine at a frame nobody entered", x.claim(&r), &["step bus"], BUS);
    }

    // 22. N = -1, no pass: N passes the cap's look-up.
    {
        let mut none = Inputs::new(0, 0);
        none.n = minus_one;
        let zero = |l: u64, _: u64| (l == loop1).then(|| (vec![], 0));
        let r = x.bent(&none, Bend { passes: Some(&zero), ..Bend::default() });
        add("22a N = -1, EXIT at 0", x.claim(&r), &["loop bus"], BUS);
        let same = |l: u64, _: u64| (l == loop1).then(|| (vec![], minus_one));
        let r = x.bent(&none, Bend { passes: Some(&same), ..Bend::default() });
        add("22b N = -1, EXIT at -1", x.claim(&r), &["constraint 5 of CTRL"], BATCH);
    }
    out
}

/// c = [p], d = [q], e = c + 0; p and q are hints; every chip has a line.
fn toy() -> Rom {
    let i = Src::I;
    let lines = vec![
        i(Op::Hint { out: 0 }),
        i(Op::Hint { out: 1 }),
        i(Op::Load { p: Some(0), r: 0, w: 2 }),
        i(Op::Load { p: Some(1), r: 0, w: 3 }),
        i(Op::Const { out: 4, v: [0; 4] }),
        i(Op::Xalu { op: ADD, a: 2, b: 4, c: 0, out: 5 }),
        i(Op::Balu { op: ADD, a: 0, b: 4, c: 0, out: 6 }),
        Src::Call { h: 7, callee: 1 },
        i(Op::Public { a: 2, index: 0 }),
        i(Op::Public { a: 5, index: 1 }),
    ];
    let one = vec![i(Op::Const { out: 0, v: [1, 0, 0, 0] })];
    layout(&[Source { n_args: 0, lines }, Source { n_args: 0, lines: one }], FP0)
}

#[test]
fn the_pointer_program_is_accepted_when_its_pointers_look_down() {
    let toy = toy();
    // c = [1] and d = [2]: each source below its destination.
    let hints = [[FP0 + 1, 0, 0, 0], [FP0 + 2, 0, 0, 0]];
    let r = run(&toy, &hints, None).expect("an honest run");
    assert_eq!(r.words, [[FP0 + 2, 0, 0, 0]; 2]);
    let v = key(&toy, &r.words, heights(CAP));
    let t = trace(&v, &r);
    assert_eq!(diagnose(&v, &t), Vec::<String>::new());
    assert_eq!(judge(&v, &t), Verdict::Accepted);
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
    for f in forgeries(cap) {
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
    eprintln!("J3 FORGERIES at cap {cap}: {} not as meant", bad.len());
    assert!(bad.is_empty(), "{bad:#?}");
}

// --------------------- cells nothing on their row constrains --------------------

/// Changes every cell of every row of an honest trace, one at a time, and
/// lists the columns where some row's constraints and bus tokens do not move.
/// Such a cell must be one no rule reads: the list is checked by hand.
#[test]
fn cells_nothing_constrains() {
    let rom = checked(CAP);
    let input = Inputs::new(17, 9);
    let v = verifier(CAP, &input.native());
    let t = trace(&v, &run(&rom, &input.hints(), None).expect("an honest run"));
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
        eprintln!("J3 FREE {k}: {n} rows");
    }
    eprintln!("J3 FREE on padding rows: {padding:?}");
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

#[test]
#[ignore = "writes the extension ALU's zerocheck program to J3_ZC"]
fn export_the_compiled_walk() {
    let dir = std::env::var("J3_ZC").expect("J3_ZC, a folder");
    println!("J3 SELECT {}", air::export_xalu(&dir).expect("an export"));
}

/// The machine against today's rows on the same work: `2^J3_LOG` extension-ALU
/// rows, alternating, after a warm-up that is verified.
#[test]
#[ignore = "timing; run on a card box with --ignored --nocapture"]
fn timing_against_plain() {
    let log = env("J3_LOG", 22);
    let rounds = env("J3_ROUNDS", 3);
    let cap = cap_for(log);
    let start = std::time::Instant::now();
    let rom = checked(cap);
    let input = Inputs::new(cap, cap);
    let words = input.native();
    let r = run(&rom, &input.hints(), None).expect("an honest run");
    assert_eq!(r.words, words, "the machine against the native values");
    let v = key(&rom, &words, heights(cap));
    let t = trace(&v, &r);
    let (plain_cols, plain_logs) = plain(&r, &words);
    let plain_airs = air::plain_airs();
    let plain_shapes: Vec<(usize, usize)> =
        plain_cols.iter().zip(&plain_logs).map(|(c, &l)| (c.len(), l)).collect();
    let plain_fixed = {
        let mut f = vec![vec![]; plain_airs.len()];
        *f.last_mut().expect("the expected words") = plain_cols[4].clone();
        f
    };
    let plain_t = Trace { tables: plain_cols };
    eprintln!("J3 TIME log={log} N=M={cap} built in {:.1} s", start.elapsed().as_secs_f64());

    let (mut rows, mut cells) = (0usize, 0usize);
    for (k, name) in NAMES.iter().enumerate() {
        let n = r.rows[k].len();
        rows += n;
        eprintln!(
            "J3 ROWS {name}: {n} real rows of 2^{}, {} columns, {} bus terms",
            v.logs[k],
            c::WIDTH[k],
            v.interactions(k).len()
        );
    }
    for (k, (w, l)) in v.shapes().into_iter().enumerate() {
        cells += w << l;
        if k >= CHIPS {
            eprintln!("J3 ROWS {}: 2^{l}, {w} columns", table_name(k));
        }
    }
    let plain_cells: usize = plain_shapes.iter().map(|&(w, l)| w << l).sum();
    let extra = r.rows[CTRL].len() + r.rows[LOAD].len();
    eprintln!(
        "J3 ROWS total {rows} real, {cells} cells; plain {plain_cells} cells ({:.3}x); control and \
         load rows {extra} = {:.2} %",
        cells as f64 / plain_cells as f64,
        100.0 * extra as f64 / rows as f64
    );
    eprintln!("J3 ROWS plain shapes {plain_shapes:?}");
    drop(r);

    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut times: [Vec<[f64; 3]>; 2] = Default::default();
    for round in 0..=rounds {
        for form in 0..2 {
            multilinear::gpu::reset_reserved_window();
            let name = ["plain", "J"][form];
            let (commit, prove, proved) = if form == 0 {
                air::prove_tables(&plain_airs, &plain_shapes, &plain_t)
            } else {
                air::prove(&v, &t)
            }
            .expect("a proof");
            let peak = gib(multilinear::gpu::reserved_window_peak());
            let checked = (round == 0).then(|| {
                let s = std::time::Instant::now();
                let res = if form == 0 {
                    air::verify_tables(&plain_airs, &plain_shapes, &plain_fixed, &proved)
                } else {
                    air::verify(&v, &proved)
                };
                format!(" verified {res:?} in {:.2} s", s.elapsed().as_secs_f64())
            });
            eprintln!(
                "J3 TIME round {round} {name}: commit {commit:.3} prove {prove:.3} total {:.3} · \
                 card peak {peak:.2} GiB{}",
                commit + prove,
                checked.as_deref().unwrap_or("")
            );
            assert!(checked.is_none_or(|c| c.contains("Ok(())")), "the warm-up verifies");
            if round > 0 {
                times[form].push([commit, prove, commit + prove]);
            }
        }
    }
    let median = |form: usize, k: usize| {
        let mut v: Vec<f64> = times[form].iter().map(|t| t[k]).collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let of = |k: usize| (median(0, k), median(1, k), median(1, k) / median(0, k));
    for (k, what) in ["commit", "prove", "total"].iter().enumerate() {
        let (p, j, x) = of(k);
        eprintln!("J3 MEDIAN log={log} {what}: plain {p:.3} J {j:.3} ({x:.3}x)");
    }
}
