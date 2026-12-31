//! J-1's eight forgeries: covered traces changed so that memory, fetches and
//! counts still close wherever the forger can make them, judged by the
//! unchanged prover and verifier. Each prints which buses its own edits leave
//! open and how many gates they break, so that what refuses it is known.

use super::*;

/// Edited rows of the covered arm, by `(table, row)`.
struct Edits<'k> {
    cov: &'k Arm<'k>,
    plan: &'k Plan,
    specs: &'k [Spec],
    /// New address -> its writing row ([`pack_writer`], chip [`IMPORT`] for an
    /// import row).
    by_new: &'k [u64],
    /// Line -> `(chip, row of the chip's routine lines)`.
    by_line: &'k [(u8, u32)],
    rows: HashMap<(usize, usize), Vec<u64>>,
    /// Rows replaced whole: no count of theirs is touched after.
    replaced: std::collections::HashSet<(usize, usize)>,
}

const P: u64 = 0xFFFF_FFFF_0000_0001;

impl<'k> Edits<'k> {
    fn spec(&self, c: usize) -> &'k Spec {
        &self.specs[self.plan.chips[c].as_ref().expect("a chip").spec]
    }

    /// Where chip `c`'s row lies: its level-1 table, or its routine table.
    fn at(&self, c: usize, row: usize, routine: bool) -> (usize, usize) {
        let range = if routine {
            self.cov.main..self.cov.tables.len()
        } else {
            0..self.cov.main
        };
        range
            .rev()
            .find_map(|t| match self.cov.tables[t].chip {
                Some((chip, first)) if chip == c && first <= row => Some((t, row - first)),
                _ => None,
            })
            .expect("a table holds the row")
    }

    fn cells(&self, at: (usize, usize)) -> Vec<u64> {
        self.rows
            .get(&at)
            .cloned()
            .unwrap_or_else(|| self.cov.tables[at.0].src.row(at.1))
    }

    fn replace(&mut self, at: (usize, usize), cells: Vec<u64>) {
        self.rows.insert(at, cells);
        self.replaced.insert(at);
    }

    fn add(&mut self, at: (usize, usize), col: usize, by: i64) {
        let mut cells = self.cells(at);
        let v = i128::from(cells[col]) + i128::from(by);
        cells[col] = v.rem_euclid(i128::from(P)) as u64;
        self.rows.insert(at, cells);
    }

    /// The count of the row that writes new address `addr`, moved by `by`.
    fn bump(&mut self, addr: u64, by: i64) {
        let (c, k, row) = unpack_writer(self.by_new[addr as usize]);
        let at = self.at(c, row, false);
        if self.replaced.contains(&at) {
            return;
        }
        let col = if c == IMPORT {
            imp::MULT
        } else {
            self.spec(c).addrs[k].count.expect("a written cell's count")
        };
        self.add(at, col, by);
    }

    /// The uses of `line`, moved by `by`.
    fn uses(&mut self, line: u64, by: i64) {
        let (c, row) = self.by_line[line as usize];
        let at = self.at(c as usize, row as usize, true);
        let col = self.cov.tables[at.0].width - 1;
        self.add(at, col, by);
    }

    /// The new addresses covered row `cells` of chip `c` reads, with counts.
    fn reads(&self, c: usize, cells: &[u64]) -> Vec<(u64, i64)> {
        let spec = self.spec(c);
        spec.addrs
            .iter()
            .filter_map(|a| {
                let n: i64 = a
                    .reads
                    .iter()
                    .flatten()
                    .map(|&(k, col)| k * cells[col] as i64)
                    .sum();
                (n != 0).then(|| (cells[spec.frame()] + cells[a.col], n))
            })
            .collect()
    }

    /// `cells` with every send count 0.
    fn unread(&self, c: usize, mut cells: Vec<u64>) -> Vec<u64> {
        for a in &self.spec(c).addrs {
            if let Some(count) = a.count {
                cells[count] = 0;
            }
        }
        cells
    }

    /// The covered row of line `j` of run `s`: `(chip, place, cells)`.
    fn line(&self, s: usize, j: usize) -> (usize, (usize, usize), Vec<u64>) {
        let (c, row) = self.plan.segs[s].rows[j];
        let at = self.at(c as usize, row as usize, false);
        (c as usize, at, self.cov.tables[at.0].src.row(at.1))
    }

    /// The bus sums the edits move, by bus, and the gates they break.
    fn open(&self) -> String {
        let z = FE::from(0x1234_5678_9abc_def1u64);
        let alpha = FE::from(0x0fed_cba9_8765_4321u64);
        let mut sums: std::collections::BTreeMap<u64, FE> = Default::default();
        let mut gates = 0usize;
        for (&(t, r), after) in &self.rows {
            let table = &self.cov.tables[t];
            let before = table.src.row(r);
            let inter = self.cov.airs[table.air].get().bus_interactions();
            for (cells, sign) in [(&before, -FE::one()), (after, FE::one())] {
                for i in inter {
                    let n: FE = terms_of(&i.multiplicity)
                        .into_iter()
                        .fold(FE::zero(), |a, (k, c)| a + signed(k) * FE::from(cells[c]));
                    if n == FE::zero() {
                        continue;
                    }
                    let mut power = alpha;
                    let mut f = z - FE::from(i.bus_id);
                    for v in &i.values {
                        f = f - value_at(v, cells) * power;
                        power *= alpha;
                    }
                    let term = sign * n * f.inv().expect("no collision");
                    let sum = sums.entry(i.bus_id).or_insert_with(FE::zero);
                    *sum = if i.is_sender {
                        *sum + term
                    } else {
                        *sum - term
                    };
                }
            }
            if let (Some((c, _)), true) = (table.chip, t < self.cov.main)
                && c != IMPORT
            {
                let spec = self.spec(c);
                let real = spec
                    .real_cols()
                    .iter()
                    .fold(FE::zero(), |a, &c| a + FE::from(after[c]));
                for g in spec.gates() {
                    let n = g
                        .iter()
                        .fold(FE::zero(), |a, &(k, c)| a + signed(k) * FE::from(after[c]));
                    gates += usize::from((FE::one() - real) * n != FE::zero());
                }
            }
        }
        let name = |b: u64| match b {
            FETCH_BUS => "FETCH".to_string(),
            STATE_BUS => "CHAIN".to_string(),
            b if b == u64::from(BusId::LfmMem) => "MEMORY".to_string(),
            b => format!("bus {b}"),
        };
        let buses: Vec<String> = sums
            .iter()
            .map(|(&b, v)| {
                format!(
                    "{} {}",
                    name(b),
                    if *v == FE::zero() { "closed" } else { "OPEN" }
                )
            })
            .collect();
        format!("{} · gates broken {gates}", buses.join(", "))
    }

    /// The arm's tables with the edits in, the untouched ones shared.
    fn tables(&self) -> Vec<ArmTable> {
        let mut by_table: HashMap<usize, Vec<(usize, &Vec<u64>)>> = HashMap::new();
        for (&(t, r), cells) in &self.rows {
            by_table.entry(t).or_default().push((r, cells));
        }
        self.cov
            .tables
            .iter()
            .enumerate()
            .map(|(t, table)| {
                let src = match by_table.get(&t) {
                    None => table.src.clone(),
                    Some(rows) => {
                        let mut columns = table.src.columns();
                        columns.par_iter_mut().enumerate().for_each(|(c, col)| {
                            for (r, cells) in rows {
                                col[*r] = FE::from(cells[c]);
                            }
                        });
                        Src::Wide(Arc::new(columns))
                    }
                };
                ArmTable {
                    name: table.name.clone(),
                    air: table.air,
                    width: table.width,
                    log: table.log,
                    src,
                    chip: table.chip,
                }
            })
            .collect()
    }
}

/// The lines of run `s` from `from` on whose cells only such lines read (they
/// feed checks alone), last first; the hash heads and the published words
/// stay.
fn idle_lines(e: &Edits<'_>, s: usize, from: usize) -> Vec<usize> {
    let seg = &e.plan.segs[s];
    let mut left: HashMap<u64, i64> = HashMap::new();
    let mut out = Vec::new();
    for j in (from..seg.rows.len()).rev() {
        let (c, _, cells) = e.line(s, j);
        if c == chip::B3L || c == chip::PUBLIC || c == chip::CONST {
            continue;
        }
        let spec = e.spec(c);
        let idle = spec.addrs.iter().all(|a| {
            a.count.is_none_or(|n| {
                let addr = cells[spec.frame()] + cells[a.col];
                cells[n] as i64 + left.get(&addr).copied().unwrap_or(0) == 0
            })
        });
        if idle {
            for (addr, n) in e.reads(c, &cells) {
                *left.entry(addr).or_default() -= n;
            }
            out.push(j);
        }
    }
    out
}

pub(super) fn run(
    kept: &Kept,
    airs: &super::super::WlfmAirs,
    specs: &[Spec],
    plan: &Plan,
    cov: &Arm<'_>,
    f: &Frame,
) -> Result<(), String> {
    let _ = airs;
    let cells: usize = plan
        .segs
        .iter()
        .map(|s| s.own as usize + s.imports.len() + 1)
        .sum();
    let mut by_new = vec![NO_WRITER; cells];
    for x in 0..plan.writer.len() {
        if plan.writer[x] != NO_WRITER {
            let at = plan.segs[plan.owner[x] as usize].frame + plan.offset[x];
            by_new[at as usize] = plan.writer[x];
        }
    }
    let mut import = 0usize;
    for seg in &plan.segs {
        for k in 0..seg.imports.len() {
            by_new[seg.frame as usize + seg.own as usize + 1 + k] = pack_writer(IMPORT, 0, import);
            import += 1;
        }
    }
    let lines = plan
        .segs
        .iter()
        .map(|s| s.line0 as usize + s.imports.len() + s.rows.len() + 1)
        .max()
        .unwrap_or(0);
    let mut by_line = vec![(u8::MAX, 0u32); lines];
    let mut at = [0u32; IMPORT + 1];
    for r in &plan.routines {
        let seg = &plan.segs[r.rep];
        for k in 0..seg.imports.len() {
            by_line[seg.line0 as usize + k] = (IMPORT as u8, at[IMPORT]);
            at[IMPORT] += 1;
        }
        for (j, &(c, _)) in seg.rows.iter().enumerate() {
            by_line[seg.line0 as usize + seg.imports.len() + j] = (c, at[c as usize]);
            at[c as usize] += 1;
        }
    }
    let fresh = || Edits {
        cov,
        plan,
        specs,
        by_new: &by_new,
        by_line: &by_line,
        rows: HashMap::new(),
        replaced: Default::default(),
    };
    // Two runs of one routine: B is forged, A lends its frame.
    let (a, b) = plan
        .routines
        .iter()
        .enumerate()
        .find_map(|(r, routine)| {
            let runs: Vec<usize> = (0..plan.segs.len())
                .filter(|&s| plan.segs[s].routine == r)
                .collect();
            (routine.uses > 1).then(|| (runs[0], runs[1]))
        })
        .ok_or("J1: no routine runs twice")?;
    let len = plan.segs[b].rows.len();
    let first = plan.segs[b].line0 as u64 + plan.segs[b].imports.len() as u64;
    let probe = fresh();
    let idle = idle_lines(&probe, b, len / 2);
    let idle_of = |c: usize| {
        idle.iter()
            .copied()
            .find(|&j| plan.segs[b].rows[j].0 as usize == c)
    };
    eprintln!(
        "J1 FORGE: run {b} ({len} lines, second half's {} lines feed checks alone), lender run {a}",
        idle.len()
    );

    // 1. The first half of a routine run twice, in place of its second half.
    let mut e = fresh();
    let mut half: Vec<Vec<usize>> = vec![Vec::new(); NUM_CHIPS];
    for j in 0..len / 2 {
        half[plan.segs[b].rows[j].0 as usize].push(j);
    }
    let mut twice = 0usize;
    let mut moves = Vec::new();
    for &j in &idle {
        let (c, at, was) = e.line(b, j);
        let Some(&i) = half[c].get(twice % half[c].len().max(1)) else {
            continue;
        };
        let (_, _, again) = e.line(b, i);
        moves.push((j, i, c, was, again.clone()));
        let again = e.unread(c, again);
        e.replace(at, again);
        twice += 1;
    }
    for (j, i, c, was, again) in &moves {
        for (addr, n) in e.reads(*c, was) {
            e.bump(addr, -n);
        }
        for (addr, n) in e.reads(*c, again) {
            e.bump(addr, n);
        }
        e.uses(first + *j as u64, -1);
        e.uses(first + *i as u64, 1);
    }
    judge(
        kept,
        cov,
        f,
        &e,
        &format!(
            "half a routine twice ({twice} lines of the second half replaced by lines of the first)"
        ),
    );

    // 2. One line skipped.
    let mut e = fresh();
    let j = idle_of(chip::XALU)
        .or_else(|| idle_of(chip::BALU))
        .ok_or("J1: no idle line")?;
    let (c, at, was) = e.line(b, j);
    e.replace(at, vec![0; was.len()]);
    for (addr, n) in e.reads(c, &was) {
        e.bump(addr, -n);
    }
    e.uses(first + j as u64, -1);
    judge(kept, cov, f, &e, "a line skipped");

    // 3. One line run in another call's frame.
    let mut e = fresh();
    let (_, _, lent) = e.line(a, j);
    let cells = e.unread(c, lent.clone());
    e.replace(at, cells);
    for (addr, n) in e.reads(c, &was) {
        e.bump(addr, -n);
    }
    for (addr, n) in e.reads(c, &lent) {
        e.bump(addr, n);
    }
    judge(kept, cov, f, &e, "a wrong frame");

    // 4. A padding row writes a cell in its writer's place.
    let mut e = fresh();
    let pad_at = |c: usize, k: usize| {
        let real = plan.chips[c].as_ref().expect("a chip").real;
        let (t, r) = probe.at(c, real + k, false);
        (r < 1 << cov.tables[t].log).then_some((t, r))
    };
    let pad = |c: usize| pad_at(c, 0);
    let c4 = [chip::XALU, chip::BALU]
        .into_iter()
        .find(|&c| pad(c).is_some())
        .ok_or("J1: no padding row")?;
    let spec = probe.spec(c4);
    let out = spec
        .addrs
        .iter()
        .find(|a| a.count.is_some())
        .expect("an output");
    let (count, addr_col) = (out.count.expect("a count"), out.col);
    let j4 = (0..len)
        .find(|&j| {
            plan.segs[b].rows[j].0 as usize == c4 && {
                let (_, _, cells) = probe.line(b, j);
                cells[count] > 0
            }
        })
        .ok_or("J1: no written cell")?;
    let (_, _, cells) = e.line(b, j4);
    let addr = cells[spec.frame()] + cells[addr_col];
    let mut forged = vec![0u64; cells.len()];
    let lanes = (spec.width - spec.w) / 4;
    let first_out = spec.w + spec.extra() + 3 * lanes;
    forged[first_out..first_out + lanes].copy_from_slice(&cells[first_out..first_out + lanes]);
    forged[addr_col] = addr;
    forged[count] = 1;
    e.replace(pad(c4).expect("found above"), forged);
    e.bump(addr, -1);
    judge(kept, cov, f, &e, "a count on a padding row");

    // 6. A padding ALU row that writes through its third operand: ADD = 1 and
    // MULADD = -1 leave the flag 0 and receive that operand -1 times. With
    // a = c = out and b = 0 the chip's own constraints hold.
    let mut e = fresh();
    let minus = P - 1;
    let mut forged = vec![0u64; cells.len()];
    let operand = spec.w + spec.extra();
    for lane in 0..lanes {
        let v = cells[operand + 3 * lanes + lane];
        forged[operand + lane] = v;
        forged[operand + 2 * lanes + lane] = v;
        forged[operand + 3 * lanes + lane] = v;
    }
    let (add, muladd, c_addr) = match c4 {
        chip::XALU => (
            layout::xalu::SEL_ADD,
            layout::xalu::SEL_MULADD,
            layout::xalu::C_ADDR,
        ),
        _ => (
            layout::balu::SEL_ADD,
            layout::balu::SEL_MULADD,
            layout::balu::C_ADDR,
        ),
    };
    forged[add] = 1;
    forged[muladd] = minus;
    forged[c_addr] = addr;
    e.replace(pad(c4).expect("found above"), forged);
    e.bump(addr, -1);
    judge(
        kept,
        cov,
        f,
        &e,
        "a padding ALU row with ADD = 1, MULADD = -1",
    );

    // 7. A padding hash head that writes BLAKE3's IV words where it likes:
    // IVF = 1 and MU = 0 receive the chaining value -1 times (the chip then
    // forces its value to the IV). A second padding head reads them back, so
    // that every bus closes and the gate alone is left.
    let heads = (pad_at(chip::B3L, 0), pad_at(chip::B3L, 1));
    let head = blake3_head(probe.spec(chip::B3L));
    if let (Some(first), Some(second)) = heads {
        let mut e = fresh();
        for (at, ivf) in [(first, 1), (second, minus)] {
            e.replace(at, head.iv_row(ivf, [addr, addr + 1]));
        }
        judge(
            kept,
            cov,
            f,
            &e,
            "a padding hash head with MU = 0, IVF = 1",
        );

        // 8. The same through the block: MFELTS = -1 writes any two words.
        let mut e = fresh();
        let mut victims = (0..len)
            .filter(|&j| plan.segs[b].rows[j].0 as usize == c4)
            .filter_map(|j| {
                let (_, _, cells) = probe.line(b, j);
                (cells[count] > 0).then(|| {
                    let mut word = [0u64; 4];
                    let out = spec.w + spec.extra() + 3 * lanes;
                    word[..lanes].copy_from_slice(&cells[out..out + lanes]);
                    (cells[spec.frame()] + cells[addr_col], word)
                })
            });
        let (x, y) = victims
            .next()
            .zip(victims.next())
            .ok_or("J1: no two written cells")?;
        e.replace(first, head.felts_row(minus, [x, y]));
        e.bump(x.0, -1);
        e.bump(y.0, -1);
        judge(
            kept,
            cov,
            f,
            &e,
            "a padding hash head with MU = 0, MFELTS = -1",
        );
    } else {
        eprintln!("J1 FORGERY padding hash heads: NOT RUN (no two padding rows)");
    }

    // 5. A base-field line run by the extension chip.
    match (idle_of(chip::BALU), pad(chip::XALU)) {
        (Some(j), Some(at)) => {
            let mut e = fresh();
            let (_, from, was) = e.line(b, j);
            let (balu, xalu) = (e.spec(chip::BALU), e.spec(chip::XALU));
            let mut cells = vec![0u64; xalu.width + xalu.extra()];
            // The addresses and the five shared selectors lie alike.
            cells[..9].copy_from_slice(&was[..9]);
            cells[xalu.line()] = was[balu.line()];
            cells[xalu.frame()] = was[balu.frame()];
            for k in 0..4 {
                cells[xalu.w + xalu.extra() + 3 * k] = was[balu.w + balu.extra() + k];
            }
            e.replace(at, cells);
            e.replace(from, vec![0; was.len()]);
            e.uses(first + j as u64, -1);
            judge(kept, cov, f, &e, "a line served by another chip");
        }
        (j, at) => eprintln!(
            "J1 FORGERY a line served by another chip: NOT RUN (idle base line {j:?}, padding row {at:?})"
        ),
    }
    Ok(())
}

/// Forged rows of the hash head, over its covered columns.
struct Head<'k>(&'k Spec);

fn blake3_head(spec: &Spec) -> Head<'_> {
    Head(spec)
}

impl Head<'_> {
    fn put(&self, row: &mut [u64], col: usize, v: u64) {
        row[self.0.moved(col)] = v;
    }

    /// A row whose chaining value is BLAKE3's IV at `at`, with `IVF = ivf`.
    fn iv_row(&self, ivf: u64, at: [u64; 2]) -> Vec<u64> {
        use blake3_lean::head as h;
        let mut row = vec![0u64; self.0.width + self.0.extra()];
        self.put(&mut row, h::IVF, ivf);
        for (w, a) in at.into_iter().enumerate() {
            self.put(&mut row, h::HADDR + w, a);
        }
        for (i, iv) in crate::lfm::blake3::BLAKE3_IV.into_iter().enumerate() {
            let iv = iv as u64;
            if i < 4 {
                self.put(&mut row, h::HL + 2 * i, iv & 0xffff);
                self.put(&mut row, h::HL + 2 * i + 1, iv >> 16);
            } else {
                for k in 0..4 {
                    self.put(&mut row, h::HB + 4 * (i - 4) + k, (iv >> (8 * k)) & 0xff);
                }
            }
        }
        row
    }

    /// A row whose block is two words of field elements, with `MFELTS = mode`.
    fn felts_row(&self, mode: u64, words: [(u64, [u64; 4]); 2]) -> Vec<u64> {
        use blake3_lean::head as h;
        let mut row = vec![0u64; self.0.width + self.0.extra()];
        self.put(&mut row, h::MFELTS, mode);
        for (w, (addr, felts)) in words.into_iter().enumerate() {
            self.put(&mut row, h::MADDR + w, addr);
            for (l, v) in felts.into_iter().enumerate() {
                let f = 4 * w + l;
                for (k, byte) in v.to_be_bytes().into_iter().enumerate() {
                    self.put(&mut row, h::MB + 8 * f + k, u64::from(byte));
                }
                let gap = 0xFFFF_FFFF - (v >> 32);
                if gap == 0 {
                    self.put(&mut row, h::CZ + f, 1);
                } else {
                    let inv = FE::from(gap).inv().expect("not zero");
                    self.put(&mut row, h::CG + f, canon(&inv));
                }
            }
        }
        row
    }
}

fn judge(kept: &Kept, cov: &Arm<'_>, f: &Frame, e: &Edits<'_>, what: &str) {
    let open = e.open();
    let arm = Arm {
        airs: cov.airs.iter().map(|a| AirRef::Level1(a.get())).collect(),
        tables: e.tables(),
        main: cov.main,
    };
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        prove(kept, &arm, f, "forged")
            .map_err(|e| format!("prover: {e}"))
            .and_then(|run| {
                verify(kept, &arm, f, &run.proved).map_err(|e| format!("verifier: {e}"))
            })
    }));
    let said = match out {
        Err(_) => "REFUSED (a panic)".to_string(),
        Ok(Err(e)) => format!("REFUSED ({})", e.chars().take(200).collect::<String>()),
        Ok(Ok(())) => "ACCEPTED".to_string(),
    };
    eprintln!(
        "J1 FORGERY {what}: {said} | {} rows edited: {open}",
        e.rows.len()
    );
}
