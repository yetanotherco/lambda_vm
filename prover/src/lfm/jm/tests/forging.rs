//! For each rule of the checker, a program that breaks this rule and no other
//! (as [`broken_rules`] lists them) and has a FALSE result the verifier accepts
//! if the checker is skipped: nothing on the trace covers the rule.
//!
//! NOT wrong traces of the real program: these are other programs, and the
//! checker refuses every one.
//!
//! Rules with no such program, because each alone is not needed for soundness:
//! - `PastEndUsed`, `LineMissing`: for one FP the step tokens are a flow along
//!   the line numbers, and every bracket spans exactly one routine (`BadTarget`),
//!   so the brackets fix how often each line runs, whatever its neighbours;
//! - `AddressRange`: addresses matter only relative to FP and an offset is
//!   below p / 2, so to wrap a program needs a reach past 2^48 as well
//!   ([`a_huge_frame_with_a_huge_reach`]);
//! - `BadCap`: a larger cap refuses honest runs of few passes, it accepts none;
//! - `NoWriter`: a read no write matches cannot balance; `BadPublic`: the
//!   expected table takes each word once.

use super::*;

const HINTS: [Word; 2] = [[FP0 + 1, 0, 0, 0], [FP0 + 2, 0, 0, 0]];

fn base(v: u64) -> Word {
    [v, 0, 0, 0]
}
fn call(h: Off, callee: usize) -> Src {
    Src::Call { h, callee }
}
fn const_at(out: Off, v: u64) -> Src {
    Src::I(Op::Const { out, v: base(v) })
}
fn copy_at(p: Off, a: Off, w: Off) -> Src {
    Src::I(Op::Copy { p, a, w })
}
fn xalu_at(op: usize, a: Off, b: Off, c: Off, out: Off) -> Src {
    Src::I(Op::Xalu { op, a, b, c, out })
}
/// The word at stake: the third, after the second program's two.
fn public(a: Off) -> Src {
    Src::I(Op::Public { a, index: 2 })
}
/// Line `k` of what `extended` adds to main.
fn added(rom: &Rom, k: u64) -> u64 {
    at(rom, 0, 12 + k)
}

/// A run of `rom` on [`HINTS`] and `more`, `bend` first at every read; the first
/// read of a cell nobody wrote yet is `some(55)`.
fn go(rom: &Rom, more: &[Word], bend: &dyn Fn(Site) -> Option<Word>) -> Run {
    let read =
        |s: Site, _: u64, v: Option<Word>| bend(s).or(v.is_none().then_some(some(55)));
    run(rom, &[&HINTS, more].concat(), Some(Bend { read: Some(&read), ..Bend::default() }))
        .expect("a run")
}
fn no(_: Site) -> Option<Word> {
    None
}

/// Changes the one row of `line` under `fp`.
fn alter(r: &mut Run, chip: usize, line: u64, fp: u64, to: &[(usize, u64)]) {
    let k = r.one(chip, line, fp);
    for &(column, v) in to {
        r.rows[chip].row_mut(k)[column] = FE::from(v);
    }
}

/// `rom` breaks `rules` and no other, `r` breaks nothing, and the verifier
/// accepts its third word, `word`.
fn stops(what: &str, rom: &Rom, rules: &[RomError], r: &Run, word: Word) {
    assert_eq!(broken_rules(rom), rules, "{what}");
    assert_eq!(validate_rom(rom), Err(rules[0]), "{what}");
    assert_eq!(r.words[2], word, "{what}");
    let v = key(rom, &r.words, heights(CAP));
    let t = trace(&v, r);
    assert_eq!(diagnose(&v, &t), Vec::<String>::new(), "{what}");
    let verdict = judge(&v, &t);
    eprintln!("J3 CHECKER-ONLY PROGRAM {what}: breaks {rules:?}; if the checker is skipped: {verdict:?}");
    assert_eq!(verdict, Verdict::Accepted, "{what}");
}

/// Two line numbers that are one field element: the program calls the constant's
/// line, the trace runs the hint's.
#[test]
fn out_of_field() {
    let good = extended(&[public(11)], &[]);
    let one = good.routines[1].first;
    let mut rom = extended(&[public(11)], &[(0, vec![hint_at(0)])]);
    let was = rom.routines[2].first;
    rom.routines[2].first = P + one;
    rom.chips[HINT].iter_mut().find(|l| l.line == was).expect("the hint").line = P + one;

    let site = added(&good, 0);
    let mut r = go(&good, &[], &|s| (s.line == site).then_some(some(55)));
    let fp = FP0 + 11;
    let k = r.one(CONST, one, fp);
    drop_rows(&mut r, CONST, vec![k]);
    copy(&mut r, HINT, &[0], |row| {
        set(row, hint::cols::OUT_ADDR, &[0]);
        set(row, hint::cols::V0, &some(55));
        set(row, c::PC[HINT], &[one, fp]);
    });
    let e = RomError::OutOfField { line: P + one };
    stops("a line number at p + l", &rom, &[e; 2], &r, some(55));
}

/// 0 / 0, on both ALUs: the numerator a hint, a constant 0, the constant p.
#[test]
fn free_quotient() {
    let all = [
        ("a base quotient of a hint", BALU, hint_at(12)),
        ("a base quotient of the constant 0", BALU, const_at(12, 0)),
        ("an extension quotient of a hint", XALU, hint_at(12)),
        ("an extension quotient of the constant 0", XALU, const_at(12, 0)),
        ("an extension quotient of the constant p", XALU, const_at(12, P)),
    ];
    for (what, chip, zero) in all {
        let (word, op) = if chip == BALU {
            (base(77), Src::I(Op::Balu { op: DIV, a: 12, b: 12, c: 0, out: 13 }))
        } else {
            (some(55), xalu_at(DIV, 12, 12, 0, 13))
        };
        let rom = extended(&[zero, op, public(13)], &[]);
        let line = added(&rom, 1);
        // word / 1, then both operands 0 on the row.
        let mut r = go(&rom, &[base(0)], &|s| {
            (s.line == line).then(|| if s.slot == 0 { word } else { base(1) })
        });
        let operands: Vec<(usize, u64)> = if chip == BALU {
            vec![(balu::cols::A, 0), (balu::cols::B, 0)]
        } else {
            (0..3).flat_map(|k| [(xalu::cols::A0 + k, 0), (xalu::cols::B0 + k, 0)]).collect()
        };
        alter(&mut r, chip, line, FP0, &operands);
        let mut rules = vec![RomError::FreeQuotient { line }];
        if matches!(zero, Src::I(Op::Const { v: [P, ..], .. })) {
            rules.insert(0, RomError::OutOfField { line: added(&rom, 0) });
        }
        stops(what, &rom, &rules, &r, word);
    }
}

/// A row of two selectors, 2 and -1: `out = a b + c` and `b out = a`, `c` read
/// at `out`. No single instruction reads and writes what it does.
#[test]
fn malformed() {
    let good = extended(&[xalu_at(MULADD, 6, 6, 12, 12), public(12)], &[]);
    let line = added(&good, 0);
    let mut rom = good.clone();
    let row = rom.chips[XALU].iter_mut().find(|l| l.line == line).expect("the row");
    row.f[4 + MULADD] = 2;
    row.f[4 + DIV] = P - 1;
    let mut r = go(&good, &[], &no);
    let sel = xalu::cols::SEL_ADD;
    alter(&mut r, XALU, line, FP0, &[(sel + MULADD, 2), (sel + DIV, P - 1)]);
    // The line is then no line of the checker's.
    let rules = [RomError::Malformed { line }, RomError::LineMissing { line }];
    stops("a row of two selectors", &rom, &rules, &r, some(55));
}

/// One line on two chips: the callee's one line is a constant and a hint.
#[test]
fn line_twice() {
    let mut rom = extended(&[public(11)], &[]);
    let line = rom.routines[1].first;
    rom.chips[HINT].push(RomLine { line, f: vec![0] });
    let r = go(&rom, &[some(55)], &no);
    stops("a line on two chips", &rom, &[RomError::LineTwice { line }], &r, some(55));
}

/// A call into the middle of a routine: no routine, so no frame to compare with
/// main's cell 13.
#[test]
fn bad_target() {
    let mut rom =
        extended(&[one_at(13), call(13, 2), public(13)], &[(0, vec![one_at(1), hint_at(0)])]);
    let line = added(&rom, 1);
    let middle = rom.routines[2].first + 1;
    rom.chips[CTRL].iter_mut().find(|l| l.line == line).expect("the call").f[4] = middle;
    rom.routines[0].holes.pop();
    // The interpreter is told of the half routine.
    let mut told = rom.clone();
    told.routines.push(Routine { first: middle, len: 1, n_args: 0, frame: 1, holes: vec![] });
    let r = go(&told, &[some(55)], &no);
    stops("a call into a routine's middle", &rom, &[RomError::BadTarget { line }], &r, some(55));
}

#[test]
fn double_write() {
    let rom = extended(&[one_at(12), hint_at(12), public(12)], &[]);
    let r = go(&rom, &[some(55)], &no);
    let e = RomError::DoubleWrite { routine: 0, off: 12 };
    stops("a constant and a hint on one cell", &rom, &[e], &r, some(55));
}

/// A second writer of a cell by way of a hole, each way two spans can meet.
#[test]
fn overlap() {
    let hint = || (0, vec![hint_at(0)]);
    let cell = |routine, off| [RomError::Overlap { routine, off }];
    let with = |what: &str, rom: Rom, rules: &[RomError]| {
        let r = go(&rom, &[some(55)], &no);
        stops(what, &rom, rules, &r, some(55));
    };
    with("an own cell in a hole", extended(&[hint_at(11), public(11)], &[]), &cell(0, 11));
    with("two holes that meet", extended(&[call(11, 2), public(11)], &[hint()]), &cell(0, 11));

    // The callee writes main's cell 13, a constant, and declares a frame of 0.
    let small = |routines: &[(Off, Vec<Src>)]| {
        let mut rom = extended(&[one_at(13), call(13, 2), public(13)], routines);
        rom.routines[2].frame = 0;
        rom.routines[0].holes[1].size = 0;
        rom
    };
    with("a cell past the frame", small(&[hint()]), &cell(2, 0));
    with("a hole past the frame", small(&[(0, vec![call(0, 3)]), hint()]), &cell(2, 0));

    // The same cell, one below the callee's frame.
    let below = |n_args, body: Vec<Src>, more: &[(Off, Vec<Src>)]| {
        let lines = [one_at(12), one_at(13), call(14, 2), public(13)];
        extended(&lines, &[&[(n_args, body)], more].concat())
    };
    with("a cell below the frame", below(0, vec![hint_at(-1)], &[]), &cell(2, -1));
    with("a hole below the frame", below(0, vec![call(-1, 3)], &[hint()]), &cell(2, -1));
    // A loop at 0: its first pass's owner pointer is the cell below.
    let body = Src::Loop { h: 0, s: 2, callee: 3, n: -2, ptr: 2, nmax: 1 };
    let rom = below(2, vec![body], &[(1, vec![one_at(0)])]);
    let r = go(&rom, &[], &no);
    stops("a loop at offset 0", &rom, &cell(2, -1), &r, base(FP0 + 14));
}

/// A callee that writes past what its caller left for it.
#[test]
fn hole_too_small() {
    let good = extended(&[one_at(13), call(13, 2), public(13)], &[(0, vec![hint_at(0)])]);
    let line = added(&good, 1);
    type Edit = fn(&mut Vec<Hole>);
    let edits: [(&str, Edit); 3] = [
        ("a hole of no cell", |h| h[1].size = 0),
        ("no hole", |h| h.truncate(1)),
        ("a hole at another offset", |h| h[1].at = 12),
    ];
    for (what, edit) in edits {
        let mut rom = good.clone();
        edit(&mut rom.routines[0].holes);
        let r = go(&rom, &[some(55)], &no);
        stops(what, &rom, &[RomError::HoleTooSmall { line }], &r, some(55));
    }
    // A loop's third pass, in a hole for two.
    let lp = Src::Loop { h: 16, s: 2, callee: 2, n: 12, ptr: 22, nmax: 3 };
    let mut rom =
        extended(&[const_at(12, 3), one_at(20), lp, public(20)], &[(1, vec![hint_at(0)])]);
    rom.routines[0].holes[1].size = 4;
    let r = go(&rom, &[some(1), some(2), some(55)], &no);
    let e = RomError::HoleTooSmall { line: added(&rom, 2) };
    stops("a pass past the hole", &rom, &[e], &r, some(55));
}

/// A stride one cell short: a pass's last cell, a hint, is the next pass's owner
/// pointer, which the copy then aims at the cell it writes.
#[test]
fn stride_too_small() {
    let rom = extended(
        &[
            const_at(12, 2),
            one_at(16),
            one_at(22),
            Src::Loop { h: 24, s: 2, callee: 2, n: 12, ptr: 33, nmax: 4 },
            copy_at(33, 0, 34),
            public(34),
        ],
        &[(1, vec![hint_at(1), copy_at(-1, 16, 0)])],
    );
    let (reader, pass) = (at(&rom, 2, 1), FP0 + 26);
    let aim = base(pass - 16);
    let r = go(&rom, &[aim, base(0)], &|s| {
        (s.line == reader && s.fp == pass && s.slot == 0).then_some(aim)
    });
    let e = RomError::StrideTooSmall { line: added(&rom, 3) };
    stops("a stride one cell short", &rom, &[e], &r, some(55));
}

#[test]
fn read_not_below_write() {
    // Two cells, each the other plus 0.
    let rom = extended(&[xalu_at(ADD, 13, 6, 0, 12), xalu_at(ADD, 12, 6, 0, 13), public(12)], &[]);
    let r = go(&rom, &[], &no);
    let e = RomError::ReadNotBelowWrite { line: added(&rom, 0), off: 13 };
    stops("two cells that add 0 to each other", &rom, &[e], &r, some(55));

    // A pointer line whose source is its own cell: X + 0 = X, any address below.
    let rom = extended(&[ptr_at(Some(12), 0, 0, 12), copy_at(12, 0, 13), public(13)], &[]);
    let e = RomError::ReadNotBelowWrite { line: added(&rom, 0), off: 12 };
    for (k, word) in [(0, HINTS[0]), (1, HINTS[1])] {
        let r = go(&rom, &[], &|s| (s.line == added(&rom, 0)).then_some(base(FP0 + k)));
        stops("a pointer that is its own source", &rom, &[e], &r, word);
    }

    // A loop that counts its passes, and takes that for their number.
    let rom = extended(
        &[
            const_at(18, 0),
            Src::Loop { h: 20, s: 3, callee: 2, n: 36, ptr: 35, nmax: 5 },
            copy_at(35, 1, 36),
            public(36),
        ],
        &[(1, vec![one_at(0), xalu_at(ADD, 1 - 3, 0, 0, 1)])],
    );
    let line = added(&rom, 1);
    let e = RomError::ReadNotBelowWrite { line, off: 36 };
    for n in [0, 2, 5] {
        let r = go(&rom, &[], &|s| (s.line == line).then_some(base(n)));
        stops("a loop that counts its own passes", &rom, &[e], &r, base(n));
    }
}

/// `AddressRange` and the bound on a pointer line's HI hold together what
/// neither holds alone: the first cell of the reach, 2^47 + HI below the pointer,
/// wraps round p to the cell the copy writes.
#[test]
fn a_huge_frame_with_a_huge_reach() {
    let hi = P / 2 - 10;
    let far = P - hi + 12 - (1 << 47);
    let lines = |hi, w| [hint_at(12), ptr_at(Some(12), 0, hi, 13), copy_at(13, 0, w), public(w)];
    let rom = extended(&lines(hi as Off, far as Off), &[]);
    // The same run with the copy's cell near, then the row's true offsets.
    let near = extended(&lines(0, 14), &[]);
    let mut r = go(&near, &[base(FP0 + far)], &no);
    let line = |k| added(&rom, k);
    use c::ptr as l;
    let limbs = [(l::HI, hi), (l::D0, 0), (l::D0 + 1, 0), (l::D0 + 2, 1 << 15)];
    alter(&mut r, PTR, line(1), FP0, &limbs);
    alter(&mut r, COPY, line(2), FP0, &[(c::copy::OFF_W, far)]);
    alter(&mut r, PUBLIC, line(3), FP0, &[(crate::lfm::chips::public::cols::IN_ADDR, far)]);
    let range = RomError::AddressRange;
    let rules = [range, range, RomError::PointerReach { line: line(1) }];
    stops("a frame and a reach of about p / 2", &rom, &rules, &r, some(55));
}

/// The bounds no other test touches.
#[test]
fn bounds() {
    let good = extended(&[], &[]);
    let edited = |edit: &dyn Fn(&mut Rom)| {
        let mut rom = good.clone();
        edit(&mut rom);
        broken_rules(&rom)
    };
    let range = RomError::AddressRange;
    assert_eq!(edited(&|_| ()), []);
    assert_eq!(edited(&|r| r.routines[0].n_args = 1), [range]);
    assert_eq!(edited(&|r| r.routines[1].n_args = -1), [range]);
    // A routine writes, so a frame below 0 always breaks a second rule.
    let below = RomError::Overlap { routine: 1, off: 0 };
    assert_eq!(edited(&|r| r.routines[1].frame = -1), [range, below]);

    // Lines and fields.
    let one = good.routines[1].first;
    let out = |line| RomError::OutOfField { line };
    let moved = |to: u64| {
        edited(&|r| {
            r.routines[1].first = to;
            r.chips[CONST].iter_mut().find(|l| l.line == one).expect("the line").line = to;
            let row = r.chips[CTRL].last_mut().expect("the call");
            (row.f[4], row.f[5]) = (to, to + 1);
        })
    };
    assert_eq!(moved(LINE_LIMIT - 2), []);
    assert_eq!(moved(LINE_LIMIT - 1), [out(LINE_LIMIT - 1)], "past the end is 2^32");
    assert_eq!(moved(LINE_LIMIT), [out(LINE_LIMIT); 2]);
    assert_eq!(moved(0), [RomError::LineMissing { line: 0 }]);
    let last = Routine { first: u64::MAX, len: 1, n_args: 0, frame: 0, holes: vec![] };
    assert_eq!(edited(&|r| r.routines.push(last.clone())), [out(u64::MAX)]);
    let hint = good.chips[HINT][0].line;
    for v in [P, P + 7, u64::MAX] {
        let e = edited(&|r| r.chips[HINT][0].f[0] = v);
        assert_eq!(e[0], out(hint));
    }
    let empty = extended(&[], &[(0, vec![])]);
    let line = empty.routines[2].first;
    assert_eq!(broken_rules(&empty), [RomError::LineMissing { line }]);
    // A third operand that the operation does not read.
    for chip in [BALU, XALU] {
        let line = good.chips[chip][0].line;
        let rules = [RomError::Malformed { line }, RomError::LineMissing { line }];
        assert_eq!(edited(&|r| r.chips[chip][0].f[2] = 5), rules);
    }

    // Holes: one listed twice, one for a line that is no control line.
    let call_line = at(&good, 0, 11);
    let spare = RomError::Overlap { routine: 0, off: 0 };
    let twice = edited(&|r| {
        let h = r.routines[0].holes[0];
        r.routines[0].holes.push(h);
    });
    assert_eq!(twice, [RomError::HoleTooSmall { line: call_line }, spare]);
    let nobodys = Hole { line: call_line - 1, at: 12, size: 0 };
    assert_eq!(edited(&|r| r.routines[0].holes.push(nobodys)), [spare]);

    // A loop's cap.
    for (nmax, ok) in [((1 << 16) - 1, true), (1 << 16, false)] {
        let lp = Src::Loop { h: 24, s: 3, callee: 2, n: 16, ptr: 24 + 3 * nmax as Off, nmax };
        let rom = extended(&[const_at(16, 0), lp], &[(1, vec![one_at(0)])]);
        let e = RomError::BadCap { line: added(&rom, 1) };
        assert_eq!(broken_rules(&rom), if ok { vec![] } else { vec![e] });
        // What it is for: with a larger cap an honest run of no pass has a
        // look-up past the table.
        let r = go(&rom, &[], &no);
        let v = key(&rom, &r.words, heights(CAP));
        let broken = diagnose(&v, &trace(&v, &r));
        assert_eq!(broken.is_empty(), ok, "{broken:?}");
    }

    // A pointer line's K and HI.
    let limit: Off = 1 << 48;
    for (k, hi, ok) in [
        (limit - 1, 0, true),
        (1 - limit, 0, true),
        (limit, 0, false),
        (-limit, 0, false),
        (0, limit - 1, true),
        (0, limit, false),
        (0, -1, false),
    ] {
        let rom = extended(&[ptr_at(Some(0), k, hi, 12)], &[]);
        let e = RomError::PointerReach { line: added(&rom, 0) };
        assert_eq!(broken_rules(&rom), if ok { vec![] } else { vec![e] }, "k {k} hi {hi}");
    }

    // In a routine nobody calls: a public word, a read below its arguments.
    let rom = extended(&[], &[(0, vec![one_at(0), public(0)])]);
    assert_eq!(broken_rules(&rom), [RomError::BadPublic { line: at(&rom, 2, 1) }]);
    let rom = extended(&[], &[(1, vec![copy_at(-1, 0, 0)])]);
    assert_eq!(broken_rules(&rom), [RomError::NoWriter { line: at(&rom, 2, 0), off: -1 }]);
}

/// A program with no line on some chip, or a row short of a field, has no key:
/// an error, not a panic.
#[test]
fn a_program_with_no_key_is_an_error() {
    let mut p = toy_source(0);
    p[0].lines[10] = one_at(10);
    let rom = layout(&p, FP0);
    assert_eq!(validate_rom(&rom), Ok(()));
    let e = air::key(&rom, &[], heights(CAP)).err().expect("no key");
    assert_eq!(e, "the program has no line on BALU");
    let mut rom = toy(0);
    rom.chips[COPY][0].f.pop();
    let line = rom.chips[COPY][0].line;
    assert_eq!(validate_rom(&rom), Err(RomError::Malformed { line }));
    let e = air::key(&rom, &[], heights(CAP)).err().expect("no key");
    assert_eq!(e, "a line of COPY has not its fields");
}
