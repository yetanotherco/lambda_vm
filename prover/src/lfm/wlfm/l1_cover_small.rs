//! J-1's third arm, "small": the covered rows cut at the routine census's
//! "mid" routines instead of whole groups, with the rows that go with them.
//! Again a COST measurement, never a proof format.
//!
//! The cut comes from a file made off line from the same program
//! (`LAMBDA_VM_J1_CUT`): the order of the instructions, and a tree of scopes.
//! Each scope is one run of a routine, with a frame of its own inside its
//! caller's. Beside the chips' rows (as in the covered arm) a run has
//! - POINTER rows, one for each other run it reads from (13 columns, 8 terms);
//! - COPY rows, one for each cell it reads there (12 columns, 6 terms);
//! - CONSTANT rows, one for each release constant it reads (9 columns);
//! - CALL rows, one a call it makes (6 columns, 5 terms).
//!
//! A caller reads its callees' cells at fixed offsets, without a copy. Free
//! schedule columns here, bound to nothing: a pointer's step `K` and reach
//! `HI`, a copy's source offset, a call's first and last line, a statement
//! constant's value. The report counts how many more routines the source
//! offsets would make if they were fetched.

use super::*;
use std::collections::BTreeMap;

const RANGE_BUS: u64 = 9_002;
const PTR_TAG: u64 = IMPORT_TAG + 1;
const COPY_TAG: u64 = IMPORT_TAG + 2;
const CONST_TAG: u64 = IMPORT_TAG + 3;
const CALL_TAG: u64 = IMPORT_TAG + 4;
const CALL: u32 = 1 << 31;
const NONE: u32 = u32::MAX;

/// The scopes of the cut, as the census names them.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Main,
    Routine,
    /// A scope whose body the caller chooses (the weight's evaluation).
    Hole,
    /// About 64 rows of what lies between the routines.
    Unit,
}

struct Scope {
    lo: usize,
    hi: usize,
    parent: u32,
    kind: Kind,
}

struct Cut {
    order: Vec<u32>,
    scopes: Vec<Scope>,
    release: usize,
}

fn read_cut(kept: &Kept, path: &str) -> Result<Cut, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let word = |i: usize| -> Result<u32, String> {
        let b = bytes.get(4 * i..4 * i + 4).ok_or("J1: a short cut file")?;
        Ok(u32::from_le_bytes(b.try_into().expect("four bytes")))
    };
    let head: Vec<u32> = (0..6).map(word).collect::<Result<_, _>>()?;
    let (n, m) = (head[1] as usize, head[4] as usize);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &c in &kept.seq {
        h = (h ^ u64::from(c)).wrapping_mul(0x100_0000_01b3);
    }
    let theirs = u64::from(head[2]) | u64::from(head[3]) << 32;
    if head[0] != 0x4A31_4355 || n != kept.seq.len() || h != theirs {
        return Err(format!(
            "J1: the cut is of another program ({n} instructions, {theirs:016x}; ours {}, {h:016x})",
            kept.seq.len()
        ));
    }
    let order: Vec<u32> = (0..n).map(|i| word(6 + i)).collect::<Result<_, _>>()?;
    let scopes = (0..m)
        .map(|i| {
            let at = 6 + n + 4 * i;
            Ok(Scope {
                lo: word(at)? as usize,
                hi: word(at + 1)? as usize,
                parent: word(at + 2)?,
                kind: match word(at + 3)? {
                    0 => Kind::Main,
                    1 => Kind::Routine,
                    2 => Kind::Hole,
                    _ => Kind::Unit,
                },
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Cut {
        order,
        scopes,
        release: head[5] as usize,
    })
}

/// One run of a routine.
#[derive(Default)]
struct Run {
    /// An instruction, or `CALL | run`.
    items: Vec<u32>,
    own: u32,
    /// The runs whose frames it reads through a pointer.
    ptrs: Vec<u32>,
    /// `(cell, pointer, reads)`.
    copies: Vec<(u32, u32, u32)>,
    /// `(release constant's cell, reads)`.
    consts: Vec<(u32, u32)>,
    /// Its frame's cells with its callees', and where it lies.
    size: u32,
    frame: u32,
}

impl Run {
    fn heads(&self) -> u32 {
        (self.ptrs.len() + self.copies.len() + self.consts.len()) as u32
    }
    fn lines(&self) -> u32 {
        self.heads() + self.items.len() as u32
    }
}

/// The small arm's specs: a constant row's value is not fetched.
pub(super) fn specs() -> Vec<Spec> {
    let mut all = super::specs();
    let c = all
        .iter_mut()
        .find(|s| s.chip == chip::CONST)
        .expect("the constants");
    let addr = c.addrs[0].col;
    c.fetched.retain(|&col| col == addr);
    all
}

fn air(name: &'static str, width: usize, inter: Vec<BusInteraction>, real: usize, gates: &[usize]) -> BoxAir {
    let mut all = vec![vec![(1i64, real)]];
    all.extend(gates.iter().map(|&g| vec![(1i64, g)]));
    Box::new(build_lfm_air(
        width,
        inter,
        &air_options(),
        Covered {
            inner: EmptyConstraints,
            inner_count: 0,
            w: width,
            e: 0,
            real: vec![real],
            gates: all,
        },
        name,
        [0u8; 32],
        0,
    ))
}

fn word_at(addr: BusValue, v: usize) -> Vec<BusValue> {
    let mut t = vec![addr];
    t.extend((0..4).map(|k| direct(v + k)));
    t
}

fn pointer_word(addr: BusValue, value: BusValue) -> Vec<BusValue> {
    let mut t = vec![addr, value];
    t.extend((0..3).map(|_| BusValue::constant(0)));
    t
}

/// POINTER columns.
mod ptr {
    pub const LINE: usize = 0;
    pub const FRAME: usize = 1;
    pub const REAL: usize = 2;
    pub const X: usize = 3;
    pub const MULT: usize = 4;
    pub const D: usize = 5;
    pub const OFF_R: usize = 8;
    pub const OFF_W: usize = 9;
    pub const K: usize = 10;
    pub const HI: usize = 11;
    pub const IS_PTR: usize = 12;
    pub const WIDTH: usize = 13;
}

/// `X` is the frame, or a pointer read at `FRAME + OFF_R`; the row writes
/// `X + K` at `FRAME + OFF_W`, and all that is read through it, up to
/// `X + K + HI`, lies below that cell.
struct Pointer;
impl ConstraintSet<F, E> for Pointer {
    fn max_degree(&self) -> usize {
        2
    }
    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        let c = |b: &B, i: usize| b.main(0, i);
        let (real, is_ptr) = (c(b, ptr::REAL), c(b, ptr::IS_PTR));
        for (k, g) in [ptr::REAL, ptr::MULT, ptr::IS_PTR].into_iter().enumerate() {
            let e = (b.one() - real.clone()) * c(b, g);
            b.emit_base(k, e);
        }
        let e = (b.one() - is_ptr) * (c(b, ptr::X) - c(b, ptr::FRAME));
        b.emit_base(3, e);
        let e = real
            * (c(b, ptr::FRAME) + c(b, ptr::OFF_W)
                - b.one()
                - c(b, ptr::X)
                - c(b, ptr::K)
                - c(b, ptr::HI)
                - c(b, ptr::D)
                - b.const_base(1 << 16) * c(b, ptr::D + 1)
                - b.const_base(1 << 32) * c(b, ptr::D + 2));
        b.emit_base(4, e);
    }
}

fn ptr_air() -> BoxAir {
    let real = || Multiplicity::Column(ptr::REAL);
    let mem = BusId::LfmMem;
    let mut inter = vec![
        BusInteraction::new(
            mem,
            Multiplicity::Column(ptr::IS_PTR),
            pointer_word(plus(ptr::FRAME, ptr::OFF_R), direct(ptr::X)),
            false,
        ),
        BusInteraction::new(
            mem,
            Multiplicity::Column(ptr::MULT),
            pointer_word(plus(ptr::FRAME, ptr::OFF_W), plus(ptr::X, ptr::K)),
            true,
        ),
    ];
    inter.extend((0..3).map(|k| {
        BusInteraction::new(RANGE_BUS, real(), vec![direct(ptr::D + k)], true)
    }));
    inter.extend(cover_slots(
        PTR_TAG,
        ptr::LINE,
        ptr::FRAME,
        &[ptr::OFF_R, ptr::OFF_W, ptr::IS_PTR],
        real(),
    ));
    Box::new(build_lfm_air(
        ptr::WIDTH,
        inter,
        &air_options(),
        Pointer,
        "J1_POINTER",
        [0u8; 32],
        0,
    ))
}

/// COPY columns.
mod copy {
    pub const LINE: usize = 0;
    pub const FRAME: usize = 1;
    pub const REAL: usize = 2;
    pub const Q: usize = 3;
    pub const V0: usize = 4;
    pub const MULT: usize = 8;
    pub const OFF_P: usize = 9;
    pub const OFF_A: usize = 10;
    pub const OFF_W: usize = 11;
    pub const WIDTH: usize = 12;
}

fn copy_air() -> BoxAir {
    let real = || Multiplicity::Column(copy::REAL);
    let mem = BusId::LfmMem;
    let mut inter = vec![
        BusInteraction::new(
            mem,
            real(),
            pointer_word(plus(copy::FRAME, copy::OFF_P), direct(copy::Q)),
            false,
        ),
        BusInteraction::new(mem, real(), word_at(plus(copy::Q, copy::OFF_A), copy::V0), false),
        BusInteraction::new(
            mem,
            Multiplicity::Column(copy::MULT),
            word_at(plus(copy::FRAME, copy::OFF_W), copy::V0),
            true,
        ),
    ];
    inter.extend(cover_slots(
        COPY_TAG,
        copy::LINE,
        copy::FRAME,
        &[copy::OFF_P, copy::OFF_W],
        real(),
    ));
    air("J1_COPY", copy::WIDTH, inter, copy::REAL, &[copy::MULT])
}

/// Constant columns: `LINE, FRAME, REAL, OFF, V0..3, MULT`.
fn const_air() -> BoxAir {
    let mut inter = vec![BusInteraction::new(
        BusId::LfmMem,
        Multiplicity::Column(8),
        word_at(plus(3, 1), 4),
        true,
    )];
    inter.extend(cover_slots(
        CONST_TAG,
        0,
        1,
        &[3, 4, 5, 6, 7],
        Multiplicity::Column(2),
    ));
    air("J1_LOCAL_CONST", 9, inter, 2, &[8])
}

/// Call columns: `LINE, FRAME, REAL, START, END, HOLE`. The row takes its
/// caller's token, starts the callee in the hole, takes its last token and
/// hands the caller its next line.
fn site_air() -> BoxAir {
    let real = || Multiplicity::Column(2);
    let state = |line: BusValue, frame: BusValue, send: bool| {
        BusInteraction::new(STATE_BUS, real(), vec![line, frame], send)
    };
    let inter = vec![
        BusInteraction::new(
            FETCH_BUS,
            real(),
            vec![BusValue::constant(CALL_TAG), direct(0), direct(5)],
            false,
        ),
        state(direct(0), direct(1), false),
        state(direct(3), plus(1, 5), true),
        state(direct(4), plus(1, 5), false),
        state(next_line(0), direct(1), true),
    ];
    air("J1_SITE", 6, inter, 2, &[])
}

/// The 16-bit values (a fixed column in a real format) and their uses.
fn range_air() -> BoxAir {
    Box::new(build_lfm_air(
        2,
        vec![BusInteraction::new(
            RANGE_BUS,
            Multiplicity::Column(1),
            vec![direct(0)],
            false,
        )],
        &air_options(),
        EmptyConstraints,
        "J1_RANGE16",
        [0u8; 32],
        0,
    ))
}

fn push_rows<'a>(
    own: &mut Vec<AirRef<'a>>,
    tables: &mut Vec<ArmTable>,
    name: &str,
    width: usize,
    make: &dyn Fn() -> BoxAir,
    rows: &[Vec<u64>],
) -> Result<(), String> {
    let mut at = 0usize;
    for rows_in in cut(rows.len()) {
        let part = &rows[at.min(rows.len())..(at + rows_in).min(rows.len())];
        let columns: Vec<Vec<FE>> = (0..width)
            .into_par_iter()
            .map(|c| {
                let mut col: Vec<FE> = part.iter().map(|r| FE::from(r[c])).collect();
                col.resize(rows_in, FE::zero());
                col
            })
            .collect();
        own.push(AirRef::Own(make()));
        tables.push(ArmTable {
            name: name.into(),
            air: own.len() - 1,
            width,
            log: rows_in.ilog2() as usize,
            src: Src::Narrow(Arc::new(narrow(&columns)?)),
            chip: None,
        });
        at += rows_in;
    }
    Ok(())
}

fn minus(a: u64, b: u64) -> u64 {
    canon(&(FE::from(a) - FE::from(b)))
}

pub(super) fn arm<'a>(
    kept: &Kept,
    airs: &'a super::super::WlfmAirs,
    specs: &[Spec],
    path: &str,
) -> Result<Arm<'a>, String> {
    let t0 = Instant::now();
    let file = read_cut(kept, path)?;
    let (chips, cells) = chip_plans(kept, specs)?;
    let cell = |c: usize, row: usize, col: usize| cells[c].as_ref().expect("a chip").at(row, col);
    let spec_of = |c: usize| &specs[chips[c].as_ref().expect("a chip").spec];

    // Every instruction's chip row, then the runs with their items.
    let mut place = vec![0u32; kept.seq.len()];
    let mut at = [0usize; NUM_CHIPS];
    for (i, &c) in kept.seq.iter().enumerate() {
        let c = c as usize;
        place[i] = match kept.page.as_ref() {
            Some(p) => p.inv.as_ref().ok_or("J1: a page order without inverse")?[c][at[c]],
            None => at[c] as u32,
        };
        at[c] += 1;
    }
    let n = file.scopes.len();
    let mut kids: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, s) in file.scopes.iter().enumerate().skip(1) {
        if s.parent as usize >= i {
            return Err("J1: a scope before its caller".into());
        }
        kids[s.parent as usize].push(i as u32);
    }
    let mut runs: Vec<Run> = file
        .scopes
        .par_iter()
        .enumerate()
        .map(|(i, s)| {
            let mut items = Vec::new();
            let mut at = s.lo;
            for &k in &kids[i] {
                let kid = &file.scopes[k as usize];
                items.extend_from_slice(&file.order[at..kid.lo]);
                items.push(CALL | k);
                at = kid.hi;
            }
            items.extend_from_slice(&file.order[at..s.hi]);
            Run {
                items,
                ..Run::default()
            }
        })
        .collect();
    let mut depth = vec![0u32; n];
    for i in 1..n {
        depth[i] = depth[file.scopes[i].parent as usize] + 1;
    }
    // Who writes each cell, and its place among its run's own cells.
    let mut writer = vec![NO_WRITER; kept.num_addrs];
    let mut owner = vec![NONE; kept.num_addrs];
    let mut index = vec![0u32; kept.num_addrs];
    let mut fixed = vec![false; kept.num_addrs];
    for (s, run) in runs.iter_mut().enumerate() {
        for &i in run.items.iter().filter(|&&i| i & CALL == 0) {
            let (c, row) = (kept.seq[i as usize] as usize, place[i as usize] as usize);
            for (k, a) in spec_of(c).addrs.iter().enumerate() {
                if a.count.is_none() {
                    continue;
                }
                let addr = cell(c, row, a.col);
                if use_of(a, addr, &|col| cell(c, row, col)) == Use::Write {
                    let x = addr as usize;
                    if writer[x] != NO_WRITER {
                        return Err(format!("J1: address {x} written twice"));
                    }
                    run.own += 1;
                    writer[x] = pack_writer(c, k, row);
                    owner[x] = s as u32;
                    index[x] = run.own;
                    fixed[x] = c == chip::CONST && (i as usize) < file.release;
                }
            }
        }
    }
    let up = |s: u32| file.scopes[s as usize].parent;
    // The run whose frame `s` reaches `o`'s cells through; `s` itself when they
    // are its own or its callees'.
    let base_of = |s: u32, o: u32| -> u32 {
        let (mut a, mut b, mut below) = (s, o, o);
        while depth[b as usize] > depth[a as usize] {
            (below, b) = (b, up(b));
        }
        while depth[a as usize] > depth[b as usize] {
            a = up(a);
        }
        while a != b {
            (below, a, b) = (b, up(a), up(b));
        }
        if a == s {
            s
        } else if a == o {
            o
        } else {
            below
        }
    };
    let values = |x: usize| -> [u64; 4] {
        let (c, a, row) = unpack_writer(writer[x]);
        let cp = chips[c].as_ref().expect("a chip");
        let spec = &specs[cp.spec];
        let &(t, first) = cp
            .tables
            .iter()
            .rev()
            .find(|(_, first)| *first <= row)
            .expect("a table");
        let cells = kept.tables[t].row(row - first);
        let send = spec
            .inter
            .iter()
            .find(|i| {
                i.is_sender
                    && i.bus_id == u64::from(BusId::LfmMem)
                    && column_of(&i.values[0]) == spec.addrs[a].col
            })
            .expect("a send");
        std::array::from_fn(|l| canon(&value_at(&send.values[1 + l], &cells)))
    };
    // What each run reads: directly, copied, or a release constant.
    let zeros = || -> Vec<AtomicU32> { (0..kept.num_addrs).map(|_| AtomicU32::new(0)).collect() };
    let (reads, total) = (zeros(), zeros());
    runs.par_iter_mut()
        .enumerate()
        .try_for_each(|(s, run)| -> Result<(), String> {
            let mut seen: HashMap<u32, u32> = HashMap::new();
            for j in 0..run.items.len() {
                let i = run.items[j];
                if i & CALL != 0 {
                    continue;
                }
                let (c, row) = (kept.seq[i as usize] as usize, place[i as usize] as usize);
                for a in &spec_of(c).addrs {
                    let addr = cell(c, row, a.col);
                    let Use::Read(k) = use_of(a, addr, &|col| cell(c, row, col)) else {
                        continue;
                    };
                    let x = addr as usize;
                    if writer[x] == NO_WRITER {
                        return Err(format!("J1: address {x} is read, never written"));
                    }
                    total[x].fetch_add(k, Relaxed);
                    let base = base_of(s as u32, owner[x]);
                    if !fixed[x] && base == s as u32 {
                        reads[x].fetch_add(k, Relaxed);
                        continue;
                    }
                    if let Some(&at) = seen.get(&(x as u32)) {
                        if fixed[x] {
                            run.consts[at as usize].1 += k;
                        } else {
                            run.copies[at as usize].2 += k;
                        }
                        continue;
                    }
                    if fixed[x] {
                        seen.insert(x as u32, run.consts.len() as u32);
                        run.consts.push((x as u32, k));
                        continue;
                    }
                    let p = run.ptrs.iter().position(|&b| b == base).unwrap_or_else(|| {
                        run.ptrs.push(base);
                        run.ptrs.len() - 1
                    });
                    seen.insert(x as u32, run.copies.len() as u32);
                    run.copies.push((x as u32, p as u32, k));
                    reads[x].fetch_add(1, Relaxed);
                }
            }
            Ok(())
        })?;
    // A caller-chosen body's hole is as large as the largest, so that what
    // follows it in the frame does not move.
    let mut hole = vec![0u32; n];
    let mut largest = 0u32;
    for pass in 0..2 {
        for s in (0..n).rev() {
            let mut size = 1 + runs[s].heads() + runs[s].own;
            for &k in &kids[s] {
                hole[k as usize] = size;
                size = size
                    .checked_add(match file.scopes[k as usize].kind {
                        Kind::Hole if pass == 1 => largest,
                        _ => runs[k as usize].size,
                    })
                    .ok_or("J1: frames past 32 bits")?;
            }
            runs[s].size = size;
            if file.scopes[s].kind == Kind::Hole {
                largest = largest.max(size);
            }
        }
    }
    for s in 1..n {
        runs[s].frame = runs[up(s as u32) as usize].frame + hole[s];
    }
    let addr_of = |x: usize| -> u32 {
        let o = &runs[owner[x] as usize];
        o.frame + o.heads() + index[x]
    };
    // A run's body, apart from its callees; `far`: with the source offsets.
    let body = |s: usize, far: bool| -> [u64; 2] {
        let run = &runs[s];
        let mut h = [1u64, 2u64];
        mix(&mut h, u64::from(run.own));
        mix(&mut h, run.ptrs.len() as u64);
        for &(x, p, _) in &run.copies {
            mix(&mut h, u64::from(p));
            if far {
                mix(
                    &mut h,
                    u64::from(addr_of(x as usize) - runs[run.ptrs[p as usize] as usize].frame),
                );
            }
        }
        mix(&mut h, run.copies.len() as u64);
        for &(x, _) in &run.consts {
            values(x as usize).into_iter().for_each(|v| mix(&mut h, v));
        }
        let local: HashMap<u32, u32> = run
            .copies
            .iter()
            .map(|c| c.0)
            .chain(run.consts.iter().map(|c| c.0))
            .enumerate()
            .map(|(k, x)| (x, 1 + (run.ptrs.len() + k) as u32))
            .collect();
        for &i in &run.items {
            if i & CALL != 0 {
                mix(&mut h, u64::from(hole[(i & !CALL) as usize]));
                mix(&mut h, u64::MAX);
                continue;
            }
            let (c, row) = (kept.seq[i as usize] as usize, place[i as usize] as usize);
            let spec = spec_of(c);
            mix(&mut h, c as u64);
            let plan = chips[c].as_ref().expect("a chip");
            for (k, a) in spec.addrs.iter().enumerate() {
                let addr = cell(c, row, a.col);
                let x = addr as usize;
                let new = match use_of(a, addr, &|col| cell(c, row, col)) {
                    Use::None => 0,
                    Use::Write => run.heads() + index[x],
                    Use::Read(_) => local
                        .get(&(x as u32))
                        .copied()
                        .unwrap_or_else(|| addr_of(x) - run.frame),
                };
                plan.addr[k][row].store(new, Relaxed);
                mix(&mut h, u64::from(new));
            }
            for &col in &spec.fetched {
                if !spec.addrs.iter().any(|a| a.col == col) {
                    mix(&mut h, cell(c, row, col));
                }
            }
        }
        h
    };
    let routines_of = |far: bool| -> (Vec<usize>, Vec<Routine>) {
        let mut h: Vec<[u64; 2]> = (0..n).into_par_iter().map(|s| body(s, far)).collect();
        for s in (0..n).rev() {
            for &k in &kids[s] {
                let k = k as usize;
                // Whose body the caller chooses is no part of the routine.
                let kid = match file.scopes[k].kind {
                    Kind::Hole => [3, 4],
                    _ => h[k],
                };
                let mut own = h[s];
                mix(&mut own, kid[0]);
                mix(&mut own, kid[1]);
                h[s] = own;
            }
        }
        let mut known: HashMap<[u64; 2], usize> = HashMap::new();
        let mut list: Vec<Routine> = Vec::new();
        let of = (0..n)
            .map(|s| {
                let r = *known.entry(h[s]).or_insert_with(|| {
                    list.push(Routine { rep: s, uses: 0 });
                    list.len() - 1
                });
                list[r].uses += 1;
                r
            })
            .collect();
        (of, list)
    };
    let far = routines_of(true).1.len();
    let (of, routines) = routines_of(false);
    let mut line_of = Vec::with_capacity(routines.len());
    let mut lines = 0u32;
    for r in &routines {
        line_of.push(lines);
        lines += runs[r.rep].lines() + 1;
    }
    let line0: Vec<u32> = of.iter().map(|&r| line_of[r]).collect();
    let t_plan = t0.elapsed().as_secs_f64();
    // The chips' rows.
    let wrong = AtomicU32::new(0);
    runs.par_iter().enumerate().for_each(|(s, run)| {
        for (j, &i) in run.items.iter().enumerate() {
            if i & CALL != 0 {
                continue;
            }
            let (c, row) = (kept.seq[i as usize] as usize, place[i as usize] as usize);
            let plan = chips[c].as_ref().expect("a chip");
            plan.line[row].store(line0[s] + run.heads() + j as u32, Relaxed);
            plan.frame[row].store(run.frame, Relaxed);
            for (k, a) in specs[plan.spec].addrs.iter().enumerate() {
                let Some(count) = a.count else { continue };
                let addr = cell(c, row, a.col);
                if use_of(a, addr, &|col| cell(c, row, col)) == Use::Write {
                    let x = addr as usize;
                    if cell(c, row, count) != u64::from(total[x].load(Relaxed)) {
                        wrong.fetch_add(1, Relaxed);
                    }
                    plan.count[k][row].store(reads[x].load(Relaxed), Relaxed);
                }
            }
        }
    });
    if wrong.load(Relaxed) != 0 {
        return Err(format!(
            "J1: {} write counts are not the reads",
            wrong.load(Relaxed)
        ));
    }
    // The rows beside them.
    type Beside = [Vec<Vec<u64>>; 4];
    let beside: Vec<Beside> = runs
        .par_iter()
        .enumerate()
        .map(|(s, run)| {
            let mut out: Beside = Default::default();
            let frame = u64::from(run.frame);
            let mut line = u64::from(line0[s]);
            let mut next = || {
                line += 1;
                line - 1
            };
            let from = |x: u32, p: u32| {
                u64::from(addr_of(x as usize)) - u64::from(runs[run.ptrs[p as usize] as usize].frame)
            };
            for (p, &base) in run.ptrs.iter().enumerate() {
                let q = u64::from(runs[base as usize].frame);
                let through = run.copies.iter().filter(|c| c.1 as usize == p);
                let hi = through.clone().map(|c| from(c.0, c.1)).max().unwrap_or(0);
                let off = p as u64 + 1;
                let d = minus(frame + off, q + hi + 1);
                let mut row = vec![0u64; ptr::WIDTH];
                row[ptr::LINE] = next();
                row[ptr::FRAME] = frame;
                row[ptr::REAL] = 1;
                row[ptr::X] = frame;
                row[ptr::MULT] = through.count() as u64;
                for k in 0..3 {
                    row[ptr::D + k] = d >> (16 * k) & 0xffff;
                }
                row[ptr::OFF_W] = off;
                row[ptr::K] = minus(q, frame);
                row[ptr::HI] = hi;
                // A source above its reader: the look-ups cannot hold it.
                if d >> 48 != 0 {
                    wrong.fetch_add(1, Relaxed);
                }
                out[0].push(row);
            }
            for (k, &(x, p, reads)) in run.copies.iter().enumerate() {
                let mut row = vec![0u64; copy::WIDTH];
                row[copy::LINE] = next();
                row[copy::FRAME] = frame;
                row[copy::REAL] = 1;
                row[copy::Q] = u64::from(runs[run.ptrs[p as usize] as usize].frame);
                row[copy::V0..copy::V0 + 4].copy_from_slice(&values(x as usize));
                row[copy::MULT] = u64::from(reads);
                row[copy::OFF_P] = u64::from(p) + 1;
                row[copy::OFF_A] = from(x, p);
                row[copy::OFF_W] = (1 + run.ptrs.len() + k) as u64;
                out[1].push(row);
            }
            for (k, &(x, reads)) in run.consts.iter().enumerate() {
                let off = (1 + run.ptrs.len() + run.copies.len() + k) as u64;
                let mut row = vec![next(), frame, 1, off];
                row.extend(values(x as usize));
                row.push(u64::from(reads));
                out[2].push(row);
            }
            for &i in &run.items {
                let line = next();
                if i & CALL != 0 {
                    let k = (i & !CALL) as usize;
                    out[3].push(vec![
                        line,
                        frame,
                        1,
                        u64::from(line0[k]),
                        u64::from(line0[k] + runs[k].lines()),
                        u64::from(hole[k]),
                    ]);
                }
            }
            out
        })
        .collect();
    if wrong.load(Relaxed) != 0 {
        return Err(format!(
            "J1: {} pointers reach above their reader",
            wrong.load(Relaxed)
        ));
    }
    let mut rows: Beside = Default::default();
    for (k, all) in rows.iter_mut().enumerate() {
        all.reserve(beside.iter().map(|b| b[k].len()).sum());
        beside.iter().for_each(|b| all.extend(b[k].iter().cloned()));
    }
    let mut ranged = vec![0u64; 1 << 16];
    for r in &rows[0] {
        (0..3).for_each(|k| ranged[r[ptr::D + k] as usize] += 1);
    }
    // What the arm is made of.
    let real = kept.seq.len();
    let share = |n: usize| 100.0 * n as f64 / real as f64;
    eprintln!(
        "J1 SMALL: {n} runs, {} routines ({far} if a copy's source offset is part of one), {lines} \
         lines | rows {real} + pointers {} ({:.2} %) + copies {} ({:.2} %) + constants {} ({:.2} %) \
         + calls {} ({:.2} %) | {} cells of frames, the largest caller-chosen body {largest} | \
         {t_plan:.2}s",
        routines.len(),
        rows[0].len(),
        share(rows[0].len()),
        rows[1].len(),
        share(rows[1].len()),
        rows[2].len(),
        share(rows[2].len()),
        rows[3].len(),
        share(rows[3].len()),
        runs[0].size,
    );
    let mut by: BTreeMap<&str, [u64; 4]> = BTreeMap::new();
    for r in &routines {
        let e = by
            .entry(match file.scopes[r.rep].kind {
                Kind::Main => "main",
                Kind::Routine => "routine",
                Kind::Hole => "caller-chosen",
                Kind::Unit => "between",
            })
            .or_default();
        e[0] += 1;
        e[1] += u64::from(r.uses);
        e[2] += u64::from(runs[r.rep].lines());
        e[3] += u64::from(runs[r.rep].lines()) * u64::from(r.uses);
    }
    for (kind, [n, uses, lines, rows]) in by {
        eprintln!("J1 SMALL {kind}: {n} routines, {uses} runs, {lines} lines, {rows} rows");
    }
    // The tables.
    let mut own: Vec<AirRef<'a>> = Vec::new();
    let mut tables: Vec<ArmTable> = Vec::new();
    chip_tables(kept, airs, specs, &chips, &mut own, &mut tables)?;
    push_rows(&mut own, &mut tables, "J1_POINTER", ptr::WIDTH, &ptr_air, &rows[0])?;
    push_rows(&mut own, &mut tables, "J1_COPY", copy::WIDTH, &copy_air, &rows[1])?;
    push_rows(&mut own, &mut tables, "J1_LOCAL_CONST", 9, &const_air, &rows[2])?;
    push_rows(&mut own, &mut tables, "J1_SITE", 6, &site_air, &rows[3])?;
    let boot = vec![vec![
        1,
        u64::from(line0[0]),
        u64::from(runs[0].frame),
        u64::from(line0[0] + runs[0].lines()),
    ]];
    push_rows(&mut own, &mut tables, "J1_CALL", 4, &call_air, &boot)?;
    let ranged: Vec<Vec<u64>> = ranged
        .into_iter()
        .enumerate()
        .map(|(v, n)| vec![v as u64, n])
        .collect();
    push_rows(&mut own, &mut tables, "J1_RANGE16", 2, &range_air, &ranged)?;
    let main = tables.len();
    // The routine tables.
    for spec in specs {
        let cp = chips[spec.chip].as_ref().ok_or("J1: a chip")?;
        let shown: Vec<(u32, u32)> = routines
            .iter()
            .flat_map(|r| {
                let uses = r.uses;
                runs[r.rep]
                    .items
                    .iter()
                    .filter(|&&i| i & CALL == 0 && kept.seq[i as usize] as usize == spec.chip)
                    .map(|&i| (place[i as usize], uses))
                    .collect::<Vec<_>>()
            })
            .collect();
        line_tables(kept, spec, cp, &shown, &mut own, &mut tables)?;
    }
    let fields: [&[usize]; 4] = [
        &[ptr::LINE, ptr::OFF_R, ptr::OFF_W, ptr::IS_PTR],
        &[copy::LINE, copy::OFF_P, copy::OFF_W],
        &[0, 3, 4, 5, 6, 7],
        &[0, 5],
    ];
    let names = ["J1_POINTER_LINES", "J1_COPY_LINES", "J1_LOCAL_CONST_LINES", "J1_SITE_LINES"];
    for (k, tag) in [PTR_TAG, COPY_TAG, CONST_TAG, CALL_TAG].into_iter().enumerate() {
        let shown: Vec<Vec<u64>> = routines
            .iter()
            .flat_map(|r| {
                beside[r.rep][k].iter().map(|row| {
                    let mut line: Vec<u64> = fields[k].iter().map(|&c| row[c]).collect();
                    line.push(u64::from(r.uses));
                    line
                })
            })
            .collect();
        if shown.is_empty() {
            continue;
        }
        let width = fields[k].len() + 1;
        push_rows(
            &mut own,
            &mut tables,
            names[k],
            width,
            &|| routine_air("J1_ROUTINE", tag, width - 2),
            &shown,
        )?;
    }
    eprintln!("J1 SMALL BUILT: {:.2}s", t0.elapsed().as_secs_f64());
    Ok(Arm {
        airs: own,
        tables,
        main,
    })
}

/// The AIR of the tables this arm adds, by name.
#[cfg(test)]
pub(super) fn air_named(name: &str) -> BoxAir {
    match name {
        "J1_POINTER" => ptr_air(),
        "J1_COPY" => copy_air(),
        "J1_LOCAL_CONST" => const_air(),
        "J1_SITE" => site_air(),
        "J1_RANGE16" => range_air(),
        "J1_POINTER_LINES" => routine_air("J1_ROUTINE", PTR_TAG, 3),
        "J1_COPY_LINES" => routine_air("J1_ROUTINE", COPY_TAG, 2),
        "J1_LOCAL_CONST_LINES" => routine_air("J1_ROUTINE", CONST_TAG, 5),
        "J1_SITE_LINES" => routine_air("J1_ROUTINE", CALL_TAG, 1),
        other => panic!("J1: no table {other}"),
    }
}
