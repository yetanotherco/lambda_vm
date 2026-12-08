//! PoC A ("routines in aligned slots", D-RECALT-fable §1): routines.
//!
//! A1, census mode: [`LfmBuilder::routine`] runs its body as today and, when a
//! census is armed on this thread ([`arm`]), records the body's instructions
//! with addresses made relative to its frame (the cells it allocated), its
//! constants by value, and every other read as an outside address. The census
//! then reports, per key: instances, exact translations (same relative body),
//! the bases an instance's outside reads need (distinct address deltas against
//! the key's first instance), rows by chip and the rows R2 pads.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use super::compiler::{NUM_CHIPS, chip_rows_of};
use super::instr::{Addr, B3lBlock, B3lCv, Instr};

/// One key's census.
#[derive(Default)]
struct KeyCensus {
    instances: usize,
    exact: usize,
    first_hash: u64,
    first_outside: Vec<u64>,
    first_hints: Vec<u64>,
    hashes: HashSet<u64>,
    /// Rows by chip of the first instance (consts emitted in the body apart).
    rows: [usize; NUM_CHIPS],
    /// Rows by chip, summed over instances.
    rows_sum: [usize; NUM_CHIPS],
    /// Rows by chip under R2, summed over instances.
    padded_sum: [usize; NUM_CHIPS],
    /// Instances that emitted a first-use constant inside the body.
    with_consts: usize,
    /// Outside reads, summed over instances.
    outside_sum: usize,
    outside_max: usize,
    /// Over exact instances: distinct outside deltas (bases), histogram.
    bases_hist: BTreeMap<usize, usize>,
    /// Outside reads whose delta is not one of the instance's first few
    /// (distinct deltas beyond `MAX_BASES`), summed.
    cells_written_sum: u64,
}

/// A thread's census.
#[derive(Default)]
pub(crate) struct Census {
    keys: BTreeMap<String, KeyCensus>,
    /// Constants by address (every `Const` the builder made while armed).
    consts: HashMap<u64, u64>,
    /// (key hash, body hash) pairs → rows: the distinct lines.
    distinct: HashMap<(u64, u64), usize>,
}

thread_local! {
    static CENSUS: RefCell<Option<Census>> = const { RefCell::new(None) };
}

thread_local! {
    static WALK_NS: std::cell::Cell<[u64; 8]> = const { std::cell::Cell::new([0; 8]) };
}

/// PoC A walk counters: 0 scratch runs (carried loops), 1 skipped instances
/// (carried loops), 2 skipped instances counted.
pub(crate) fn add_time(i: usize, d: std::time::Duration) {
    WALK_NS.with(|c| {
        let mut v = c.get();
        v[i] += d.as_nanos() as u64;
        c.set(v);
    });
}

pub(crate) fn add_count(n: u64) {
    WALK_NS.with(|c| {
        let mut v = c.get();
        v[2] += n;
        c.set(v);
    });
}

pub(crate) fn take_walk() -> [u64; 8] {
    WALK_NS.with(|c| c.replace([0; 8]))
}

thread_local! {
    static PROF: RefCell<Option<(Vec<(usize, &'static str)>, Vec<&'static str>)>> =
        const { RefCell::new(None) };
}

pub(crate) fn prof_arm() {
    PROF.with_borrow_mut(|p| *p = Some((vec![(0, "top")], vec!["top"])));
}

pub(crate) fn prof_take() -> Vec<(usize, &'static str)> {
    PROF.with_borrow_mut(|p| p.take().map(|x| x.0).unwrap_or_default())
}

pub(crate) fn prof_begin(b: &super::builder::LfmBuilder, name: &'static str) {
    PROF.with_borrow_mut(|p| {
        if let Some((ev, st)) = p.as_mut() {
            ev.push((b.instrs().len(), name));
            st.push(name);
        }
    });
}

pub(crate) fn prof_end(b: &super::builder::LfmBuilder) {
    PROF.with_borrow_mut(|p| {
        if let Some((ev, st)) = p.as_mut() {
            st.pop();
            ev.push((b.instrs().len(), st.last().copied().unwrap_or("top")));
        }
    });
}

/// Arms a census on this thread.
pub(crate) fn arm() {
    CENSUS.with_borrow_mut(|c| *c = Some(Census::default()));
}

/// Disarms the census and hands it over.
pub(crate) fn take() -> Option<Census> {
    CENSUS.with_borrow_mut(|c| c.take())
}

pub(crate) fn armed() -> bool {
    CENSUS.with_borrow(|c| c.is_some())
}

/// The builder made a constant at `addr` (census only).
pub(crate) fn note_const(addr: Addr, key: &[u64; 4]) {
    CENSUS.with_borrow_mut(|c| {
        if let Some(c) = c.as_mut() {
            let mut h = DefaultHasher::new();
            key.hash(&mut h);
            c.consts.insert(addr.0, h.finish());
        }
    });
}

/// `n` rounded up to four significant binary digits (R2).
pub(crate) fn r2_round(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let bits = usize::BITS - n.leading_zeros();
    if bits <= 4 {
        return n;
    }
    let shift = bits - 4;
    let unit = 1usize << shift;
    n.div_ceil(unit) * unit
}

/// Records one instance: `instrs` emitted into the frame `[first, end)`.
pub(crate) fn record(key: &str, first: u64, end: u64, instrs: &[Instr]) {
    CENSUS.with_borrow_mut(|c| {
        let Some(c) = c.as_mut() else { return };
        c.record(key, first, end, instrs);
    });
}

const T_FRAME: u64 = 1 << 60;
const T_CONST: u64 = 2 << 60;
const T_OUT: u64 = 3 << 60;

impl Census {
    fn record(&mut self, key: &str, first: u64, end: u64, instrs: &[Instr]) {
        // The body's own constants: they shift the frame's dense offsets.
        let mut frame_consts: Vec<u64> = instrs
            .iter()
            .filter_map(|i| match i {
                Instr::Const { out, .. } if out.0 >= first => Some(out.0),
                _ => None,
            })
            .collect();
        frame_consts.sort_unstable();
        let consts = &self.consts;
        let mut outside = Vec::new();
        let mut hints = Vec::new();
        let mut tokens: Vec<u64> = Vec::with_capacity(instrs.len() * 8);
        let mut rows = [0usize; NUM_CHIPS];
        let norm = |a: Addr, outside: &mut Vec<u64>| -> u64 {
            if let Some(&v) = consts.get(&a.0) {
                return T_CONST | (v >> 4);
            }
            if a.0 >= first && a.0 < end {
                let skipped = frame_consts.partition_point(|&x| x < a.0) as u64;
                T_FRAME | (a.0 - first - skipped)
            } else {
                outside.push(a.0);
                T_OUT
            }
        };
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        for instr in instrs {
            if let Instr::Const { out, .. } = instr
                && out.0 >= first
            {
                continue;
            }
            let (chip, n) = chip_rows_of(instr);
            rows[chip] += n;
            tokens.push(std::mem::discriminant(instr).hash_u64());
            match instr {
                Instr::BaseAlu { op, .. } => tokens.push(*op as u64),
                Instr::ExtAlu { op, .. } => tokens.push(*op as u64),
                Instr::BitDec { bits, halves, .. } => {
                    tokens.push(bits.len() as u64);
                    tokens.push(halves.is_some() as u64);
                }
                Instr::Hint { arena, index, .. } => {
                    tokens.push(*arena as u64);
                    hints.push(*index as u64);
                }
                Instr::B3l(k) => {
                    tokens.push(k.block_len as u64);
                    tokens.push(k.flags as u64);
                    tokens.push(matches!(k.cv, B3lCv::Iv) as u64);
                    tokens.push(matches!(k.block, B3lBlock::Lanes(_)) as u64);
                    tokens.push(k.rev.is_some() as u64);
                }
                Instr::CapTable(t) => tokens.push(t.nodes.len() as u64),
                Instr::Public { index, .. } => tokens.push(*index as u64),
                _ => {}
            }
            writes.clear();
            reads.clear();
            instr.writes_into(&mut writes);
            instr.reads_into(&mut reads);
            for &w in &writes {
                tokens.push(norm(w, &mut outside));
            }
            tokens.push(u64::MAX);
            for &r in &reads {
                tokens.push(norm(r, &mut outside));
            }
        }
        let mut h = DefaultHasher::new();
        tokens.hash(&mut h);
        let hash = h.finish();
        let mut kh = DefaultHasher::new();
        key.hash(&mut kh);
        let key_hash = kh.finish();
        let total_rows: usize = rows.iter().sum();
        self.distinct.insert((key_hash, hash), total_rows);

        let k = self.keys.entry(key.to_string()).or_default();
        if k.instances == 0 {
            k.first_hash = hash;
            k.first_outside = outside.clone();
            k.first_hints = hints.clone();
            k.rows = rows;
        }
        k.instances += 1;
        k.hashes.insert(hash);
        for (chip, &n) in rows.iter().enumerate() {
            k.rows_sum[chip] += n;
            k.padded_sum[chip] += r2_round(n);
        }
        if !frame_consts.is_empty() {
            k.with_consts += 1;
        }
        k.outside_sum += outside.len();
        k.outside_max = k.outside_max.max(outside.len());
        k.cells_written_sum += end - first;
        if hash == k.first_hash
            && outside.len() == k.first_outside.len()
            && hints.len() == k.first_hints.len()
        {
            k.exact += 1;
            let mut deltas: Vec<i128> = outside
                .iter()
                .zip(&k.first_outside)
                .map(|(&a, &b)| a as i128 - b as i128)
                .collect();
            deltas.extend(
                hints
                    .iter()
                    .zip(&k.first_hints)
                    .map(|(&a, &b)| (1i128 << 80) + a as i128 - b as i128),
            );
            deltas.sort_unstable();
            deltas.dedup();
            *k.bases_hist.entry(deltas.len()).or_insert(0) += 1;
        }
    }

    /// The census as one JSON value, against a program of `program_rows`
    /// instructions (by chip).
    #[cfg(test)]
    pub(crate) fn report(&self, program_rows: &[usize; NUM_CHIPS]) -> serde_json::Value {
        let mut keys = Vec::new();
        let mut instances = 0usize;
        let mut exact = 0usize;
        let mut rows_sum = [0usize; NUM_CHIPS];
        let mut padded_sum = [0usize; NUM_CHIPS];
        let mut with_consts = 0usize;
        let mut outside_sum = 0usize;
        let mut outside_max = 0usize;
        let mut bases_max = 0usize;
        let mut bases_hist: BTreeMap<usize, usize> = BTreeMap::new();
        for (name, k) in &self.keys {
            instances += k.instances;
            exact += k.exact;
            with_consts += k.with_consts;
            outside_sum += k.outside_sum;
            outside_max = outside_max.max(k.outside_max);
            for c in 0..NUM_CHIPS {
                rows_sum[c] += k.rows_sum[c];
                padded_sum[c] += k.padded_sum[c];
            }
            for (&b, &n) in &k.bases_hist {
                *bases_hist.entry(b).or_insert(0) += n;
                bases_max = bases_max.max(b);
            }
            keys.push(serde_json::json!({
                "key": name, "instances": k.instances, "exact": k.exact,
                "hashes": k.hashes.len(), "rows": k.rows,
                "lines": k.rows.iter().sum::<usize>(),
                "with_consts": k.with_consts,
                "outside_avg": k.outside_sum as f64 / k.instances as f64,
                "outside_max": k.outside_max,
                "bases": k.bases_hist,
                "frame_avg": k.cells_written_sum as f64 / k.instances as f64,
            }));
        }
        let distinct_lines: usize = self.distinct.values().sum();
        let routine_rows: usize = rows_sum.iter().sum();
        let padded_rows: usize = padded_sum.iter().sum();
        let program: usize = program_rows.iter().sum();
        serde_json::json!({
            "instances": instances,
            "exact": exact,
            "exact_share": exact as f64 / instances.max(1) as f64,
            "keys": self.keys.len(),
            "distinct_bodies": self.distinct.len(),
            "distinct_lines": distinct_lines,
            "routine_rows": routine_rows,
            "routine_rows_by_chip": rows_sum,
            "program_rows": program,
            "program_rows_by_chip": program_rows,
            "routine_share": routine_rows as f64 / program.max(1) as f64,
            "r2_padded_rows_by_chip": padded_sum,
            "r2_pad_share": (padded_rows - routine_rows) as f64 / routine_rows.max(1) as f64,
            "with_consts": with_consts,
            "outside_avg": outside_sum as f64 / instances.max(1) as f64,
            "outside_max": outside_max,
            "bases_hist": bases_hist,
            "bases_max": bases_max,
            "per_key": keys,
        })
    }
}

trait HashU64 {
    fn hash_u64(&self) -> u64;
}

impl<T: Hash> HashU64 for T {
    fn hash_u64(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::builder::LfmBuilder;
    use crate::tables::types::FE;

    #[test]
    fn r2_rounds_to_four_binary_digits() {
        assert_eq!(r2_round(308), 320);
        assert_eq!(r2_round(217), 224);
        assert_eq!(r2_round(36), 36);
        assert_eq!(r2_round(15), 15);
        assert_eq!(r2_round(17), 18);
    }

    #[test]
    fn a_toy_body_recorded_twice_gives_one_relative_hash() {
        arm();
        let mut b = LfmBuilder::new();
        let three = b.felt_const(FE::from(3u64));
        let x = b.add(three, three);
        let mut acc = x;
        for i in 0..2 {
            acc = b.routine(
                || "toy".to_string(),
                |b| {
                    let two = b.felt_const(FE::from(2u64));
                    let y = b.mul(acc, two);
                    let z = b.add(y, x);
                    let _ = i;
                    b.mul(z, z)
                },
            );
        }
        let census = take().unwrap();
        let k = &census.keys["toy"];
        assert_eq!(k.instances, 2);
        assert_eq!(k.exact, 2);
        assert_eq!(k.hashes.len(), 1);
        assert_eq!(k.with_consts, 1);
    }
}

#[cfg(all(test, feature = "parallel"))]
mod census_corpus {
    use super::*;
    use crate::block_whir::BlockFormat;
    use crate::lfm::last_level::ProofCompression;
    use crate::lfm::levels::{
        LevelStop, build_level_shape, child_of_build, level_rounds, verifier_level_plan,
    };
    use crate::lfm::levels_file::BlockLevelsFile;
    use crate::lfm::merkle_cap::CapMux;
    use crate::lfm::wlfm::ProgramRows;
    use std::time::Instant;

    fn chip_rows(instrs: &[Instr]) -> [usize; NUM_CHIPS] {
        let mut rows = [0usize; NUM_CHIPS];
        for i in instrs {
            let (c, n) = chip_rows_of(i);
            rows[c] += n;
        }
        rows
    }

    fn rnd_point(n: usize, seed: &mut u64) -> Vec<crate::tables::types::FEE> {
        use crate::tables::types::{FE, FEE};
        let mut next = || {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            FE::from(*seed >> 1)
        };
        (0..n).map(|_| FEE::new([next(), next(), next()])).collect()
    }

    /// A3a–A8 on the corpus: the prover's program under the slot layout (and
    /// its admission), the verifier's walk without the routine bodies, and
    /// every level-1 table's instruction columns at random points, structured
    /// against flat. Prints the stamps.
    #[test]
    #[ignore = "corpus; level 1 under the slot layout (box)"]
    fn poca_structured_level1() -> Result<(), String> {
        use crate::lfm::levels::DEFAULT_BLOCK_LAST;
        use crate::lfm::pieces::{LevelFrame, fixed_sums, fold_chip};
        use crate::lfm::wlfm::{check_digested_points, table_rows, wlfm_chunk_log};
        use crate::tables::types::FEE;
        super::set_layout(true);
        let elf = std::fs::read(std::env::var("POCA_ELF").unwrap()).unwrap();
        let files = std::env::var_os("POCA_FILES").unwrap();
        let oracle = std::env::var("POCA_ORACLE").map_or(true, |v| v != "0");
        for path in std::env::split_paths(&files) {
            let block = path.file_name().unwrap().to_string_lossy().to_string();
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let (_, file) = BlockLevelsFile::from_published(&bytes, None)?;
            let plan = verifier_level_plan(
                &elf,
                &BlockFormat::DEFAULT,
                file.statement.view(),
                CapMux::Packed,
            )?;
            let b3_lean = plan.closed_block_builder().b3_lean();
            // The verifier's walk.
            let _ = super::take_walk();
            let profile = std::env::var_os("POCA_PROFILE").is_some();
            if profile {
                super::prof_arm();
            }
            let t = Instant::now();
            let threads: usize = std::env::var("POCA_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            let b = if threads > 1 {
                plan.walk_closed_parallel(threads)?
            } else {
                let mut b = plan.closed_block_builder();
                b.set_routine_skip();
                plan.walk_closed_onto(&mut b)?;
                b
            };
            if profile {
                let ev = super::prof_take();
                let mut by: BTreeMap<&str, [usize; NUM_CHIPS]> = BTreeMap::new();
                let instrs = b.instrs();
                for (n, w) in ev.windows(2).map(|w| (w[0], w[1].0)).chain(ev.last().map(|&l| (l, instrs.len()))) {
                    let (from, name) = n;
                    let e = by.entry(name).or_default();
                    for i in &instrs[from..w] {
                        let (c, k) = chip_rows_of(i);
                        e[c] += k;
                    }
                }
                let tot: BTreeMap<&str, usize> = by.iter().map(|(k, v)| (*k, v.iter().sum())).collect();
                println!("POCA-P {}", serde_json::json!({"block": block, "rows": tot, "by_chip": by}));
            }
            let walk_s = t.elapsed().as_secs_f64();
            let walk_parts = super::take_walk();
            let t = Instant::now();
            let (instrs, reads, next, rt, zero) = b.finish_skipped();
            let fallbacks = rt.fallbacks.clone();
            let (templates, loops, instances) = (rt.templates.len(), rt.loops.len(), rt.sinst.len());
            let laid = super::structured::lay_out_skipped(instrs, reads, next, rt, zero);
            let layout_s = t.elapsed().as_secs_f64();
            let totals = laid.totals;
            let residue_rows = laid.residue_rows;
            let width = crate::lfm::compiler::emit_rows(&[], 0)
                .into_array()
                .map(|b| b.width);
            let rows = ProgramRows {
                real: totals,
                width,
                greedy_lean_tail: false,
            };
            let t = Instant::now();
            let build = build_level_shape(
                &rows,
                level_rounds(&plan),
                (LevelStop::DEFAULT, 1),
                DEFAULT_BLOCK_LAST,
                Some(*plan.id()),
            )?;
            let mut seed = 7u64;
            let points: Vec<Vec<FEE>> = build
                .artifacts
                .digested_tables()
                .iter()
                .map(|&(_, nv, _)| rnd_point(nv as usize, &mut seed))
                .collect();
            let tables = check_digested_points(&build.artifacts, &points)?;
            let frame = LevelFrame::new(
                table_rows(&rows, wlfm_chunk_log()).0,
                &build.artifacts.counts,
                &points,
                totals,
                b3_lean,
            )
            .map_err(|r| r.text())?;
            let shape_s = t.elapsed().as_secs_f64();
            let mut stamps = super::structured::Stamps::default();
            let t = Instant::now();
            let mut sums = super::structured::fold_level(
                laid,
                &frame,
                &points,
                &build.artifacts.counts,
                &mut stamps,
            )?;
            let fold_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            for (tab, v) in crate::lfm::pieces::fixed_sums_opt(&frame, false).map_err(|r| r.text())? {
                sums.insert(tab, v);
            }
            let fixed_s = t.elapsed().as_secs_f64();
            println!(
                "POCA-S {}",
                serde_json::json!({"block": block, "walk_s": walk_s, "layout_s": layout_s,
                    "shape_s": shape_s, "fold_s": fold_s, "fixed_s": fixed_s,
                    "residue_s": stamps.residue, "templates_s": stamps.templates,
                    "slots_s": stamps.slots, "contract_s": stamps.contract, "extras_s": stamps.extras,
                    "slots": stamps.slot_count, "pieces": stamps.pieces, "lines": stamps.lines,
                    "seq_s": stamps.seq, "seq_loops": stamps.seq_loops, "seq_instances": stamps.seq_instances,
                    "seq_fallback_loops": stamps.seq_fallback_loops,
                    "walk_seq_scratch_ms": walk_parts[0] as f64 / 1e6, "walk_seq_skip_ms": walk_parts[1] as f64 / 1e6,
                    "walk_seq_skipped": walk_parts[2],
                    "walk_loop_scratch_ms": walk_parts[3] as f64 / 1e6, "walk_loop_skip_ms": walk_parts[4] as f64 / 1e6,
                    "incl_loop_ms": walk_parts[5] as f64 / 1e6, "incl_seq_ms": walk_parts[6] as f64 / 1e6, "incl_call_ms": walk_parts[7] as f64 / 1e6,
                    "templates": templates, "loops": loops, "instances": instances,
                    "residue_rows": residue_rows, "rows": totals.iter().sum::<usize>(),
                    "rows_by_chip": totals, "fallbacks": fallbacks,
                    "total_ms": 1e3 * (walk_s + layout_s + shape_s + fold_s + fixed_s)})
            );
            if !oracle {
                continue;
            }
            // The prover's program under the layout, admitted, folded flat.
            let t = Instant::now();
            let (program, _, (emit_walk_s, emit_compile_s)) = plan.closed_block_program_marked_timed(true)?;
            let prove_emit_s = t.elapsed().as_secs_f64();
            println!("POCA-E {block} prover walk {:.1} ms compile {:.1} ms", emit_walk_s * 1e3, emit_compile_s * 1e3);
            super::set_layout(false);
            let t = Instant::now();
            let (p0, _, (w0, c0)) = plan.closed_block_program_marked_timed(true)?;
            println!("POCA-E {block} today's walk {:.1} ms compile {:.1} ms rows {} ({:.1} s total)", w0 * 1e3, c0 * 1e3, p0.instrs.len(), t.elapsed().as_secs_f64());
            drop(p0);
            super::set_layout(true);
            let t = Instant::now();
            crate::lfm::validator::validate(&program)
                .map_err(|e| format!("the laid-out program is not admissible: {e:?}"))?;
            let admit_s = t.elapsed().as_secs_f64();
            let prog_rows = ProgramRows::of(&program).real;
            if prog_rows != totals {
                return Err(format!(
                    "{block}: the prover's rows {prog_rows:?}, the verifier's {totals:?}"
                ));
            }
            let t = Instant::now();
            let mut flat: HashMap<usize, Vec<FEE>> = HashMap::new();
            for (c, g) in program.groups.as_array().into_iter().enumerate() {
                fold_chip(&frame, c, 0, g, &mut flat).map_err(|r| r.text())?;
            }
            for (tab, v) in fixed_sums(&frame).map_err(|r| r.text())? {
                flat.insert(tab, v);
            }
            let flat_s = t.elapsed().as_secs_f64();
            let mut bad = Vec::new();
            for &(tab, _, _) in &tables {
                let zero = vec![FEE::zero(); 0];
                let a = sums.get(&tab).unwrap_or(&zero);
                let b = flat.get(&tab).unwrap_or(&zero);
                if a != b {
                    let cols: Vec<usize> = (0..a.len().max(b.len()))
                        .filter(|&i| a.get(i) != b.get(i))
                        .collect();
                    bad.push((tab, format!("{:?}", frame.tables[tab].source), cols));
                }
            }
            println!(
                "POCA-O {}",
                serde_json::json!({"block": block, "tables": tables.len(), "mismatched": bad.len(),
                    "bad": format!("{:?}", &bad[..bad.len().min(12)]),
                    "prove_emit_s": prove_emit_s, "admit_s": admit_s, "flat_fold_s": flat_s,
                    "program_rows": prog_rows.iter().sum::<usize>()})
            );
            if !bad.is_empty() {
                return Err(format!("{block}: {} tables differ", bad.len()));
            }
        }
        Ok(())
    }

    /// The census of §1.5 over published files: `POCA_ELF`, `POCA_FILES` (a
    /// path list), `POCA_LEVELS` (default 3).
    #[test]
    #[ignore = "corpus census; emits whole verifier programs (box)"]
    fn poca_census_published() -> Result<(), String> {
        let elf = std::fs::read(std::env::var("POCA_ELF").unwrap()).unwrap();
        let files = std::env::var_os("POCA_FILES").unwrap();
        let max_level: usize = std::env::var("POCA_LEVELS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        for path in std::env::split_paths(&files) {
            let block = path.file_name().unwrap().to_string_lossy().to_string();
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let (profile, file) = BlockLevelsFile::from_published(&bytes, None)?;
            let statement = file.statement.view();
            let t = Instant::now();
            let plan =
                verifier_level_plan(&elf, &BlockFormat::DEFAULT, statement, CapMux::Packed)?;
            println!("POCA plan {block} {:.3}s", t.elapsed().as_secs_f64());
            let extension = if matches!(profile, ProofCompression::One) {
                LevelStop::Levels(3)
            } else {
                profile.stop()
            };
            let mut child = None;
            for level in 1..=max_level {
                arm();
                let t = Instant::now();
                let program = match &child {
                    None => plan.closed_block_program_marked_timed(true)?.0,
                    Some(child) => crate::lfm::wlfm_leg::levels_leg_program(child)?
                        .with_greedy_lean_tail(plan.greedy_lean_tail),
                };
                let secs = t.elapsed().as_secs_f64();
                let census = take().unwrap();
                let report = census.report(&chip_rows(&program.instrs));
                println!(
                    "POCA {}",
                    serde_json::json!({"block": block, "level": level, "derive_s": secs,
                        "summary": {
                            "instances": report["instances"], "exact_share": report["exact_share"],
                            "keys": report["keys"], "distinct_bodies": report["distinct_bodies"],
                            "distinct_lines": report["distinct_lines"],
                            "routine_share": report["routine_share"],
                            "r2_pad_share": report["r2_pad_share"],
                            "outside_avg": report["outside_avg"], "outside_max": report["outside_max"],
                            "bases_hist": report["bases_hist"], "with_consts": report["with_consts"],
                            "program_rows": report["program_rows"],
                        },
                        "full": report})
                );
                if level == max_level {
                    break;
                }
                let build = build_level_shape(
                    &ProgramRows::of(&program),
                    level_rounds(&plan),
                    (extension, level),
                    profile.last(),
                    Some(*plan.id()),
                )?;
                if build.artifacts.prep != crate::lfm::wlfm::WlfmPrep::Digested {
                    break;
                }
                child = Some(child_of_build(&plan, &build, level));
            }
        }
        Ok(())
    }
}

// =============================================================================
// The routine layout (A3a, A4, A5, A8): templates, loops, instances.
// =============================================================================

use super::compiler::{chip, emit_rows};
use crate::tables::types::{FE, FEE};

static LAYOUT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Whether routine loops are laid out in slots (`POCA_LAYOUT=1`, or a test's
/// [`set_layout`]). Off: every routine loop emits its bodies as today.
pub(crate) fn layout_on() -> bool {
    use std::sync::atomic::Ordering;
    match LAYOUT.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("POCA_LAYOUT").is_ok_and(|v| v == "1");
            LAYOUT.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

/// A test's switch for [`layout_on`].
#[cfg(test)]
pub(crate) fn set_layout(on: bool) {
    LAYOUT.store(on as u8, std::sync::atomic::Ordering::Relaxed);
}

// Encoded addresses in a template: the class in the top byte.
const SHIFT: u32 = 56;
const C_FRAME: u64 = 1;
const C_BASE: u64 = 2;
const C_ABS: u64 = 3;
const C_PAD: u64 = 4;
const C_CONST: u64 = 5;
const BIAS: i64 = 1 << 39;
const COMP_SHIFT: u32 = 40;

fn enc(class: u64, payload: u64) -> Addr {
    Addr((class << SHIFT) | payload)
}

fn class_of(a: Addr) -> (u64, u64) {
    (a.0 >> SHIFT, a.0 & ((1 << SHIFT) - 1))
}

/// What a template's encoded addresses stand for in one instance.
pub(crate) struct Ctx<'a> {
    pub(crate) fb: u64,
    pub(crate) bases: &'a [u64],
    pub(crate) pad: u64,
    pub(crate) abs: &'a [u64],
    pub(crate) consts: &'a [u64],
}

impl Ctx<'_> {
    pub(crate) fn decode(&self, a: Addr) -> Addr {
        let (class, p) = class_of(a);
        Addr(match class {
            0 => p,
            C_FRAME => self.fb + p,
            C_BASE => {
                let comp = (p >> COMP_SHIFT) as usize;
                let off = (p & ((1 << COMP_SHIFT) - 1)) as i64 - BIAS;
                (self.bases[comp] as i64 + off) as u64
            }
            C_ABS => self.abs[p as usize],
            C_PAD => self.pad + p,
            C_CONST => self.consts[p as usize],
            _ => unreachable!("an encoded address of class {class}"),
        })
    }
}

/// Every address field of `i` through `f`, in one fixed order.
pub(crate) fn map_instr(i: &Instr, f: &mut impl FnMut(Addr) -> Addr) -> Instr {
    map_instr_h(i, f, &mut |x| x)
}

/// [`map_instr`], a hint's arena index through `fh`.
pub(crate) fn map_instr_h(
    i: &Instr,
    f: &mut impl FnMut(Addr) -> Addr,
    fh: &mut impl FnMut(u32) -> u32,
) -> Instr {
    use super::instr::{B3lOperands, B3lReversed, CapTableOperands};
    match i {
        Instr::Const { out, value, mult } => Instr::Const {
            out: f(*out),
            value: *value,
            mult: *mult,
        },
        Instr::BaseAlu {
            op,
            out,
            a,
            b,
            c,
            mult,
        } => {
            let (a, b, c) = (f(*a), f(*b), f(*c));
            Instr::BaseAlu {
                op: *op,
                out: f(*out),
                a,
                b,
                c,
                mult: *mult,
            }
        }
        Instr::ExtAlu {
            op,
            out,
            a,
            b,
            c,
            mult,
        } => {
            let (a, b, c) = (f(*a), f(*b), f(*c));
            Instr::ExtAlu {
                op: *op,
                out: f(*out),
                a,
                b,
                c,
                mult: *mult,
            }
        }
        Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            mult_l,
            mult_r,
        } => {
            let (bit, in_l, in_r) = (f(*bit), f(*in_l), f(*in_r));
            let (out_l, out_r) = (f(*out_l), f(*out_r));
            Instr::Select {
                bit,
                out_l,
                out_r,
                in_l,
                in_r,
                mult_l: *mult_l,
                mult_r: *mult_r,
            }
        }
        Instr::Mux {
            bit,
            out,
            in_l,
            in_r,
            mult,
        } => {
            let (bit, in_l, in_r) = (f(*bit), f(*in_l), f(*in_r));
            Instr::Mux {
                bit,
                out: f(*out),
                in_l,
                in_r,
                mult: *mult,
            }
        }
        Instr::CapTable(t) => {
            let nodes = t.nodes.iter().map(|&n| f(n)).collect();
            Instr::CapTable(Box::new(CapTableOperands {
                tag: t.tag,
                nodes,
                handle: f(t.handle),
                handle_mult: t.handle_mult,
            }))
        }
        Instr::CapRead {
            handle,
            index,
            out,
            mult,
        } => {
            let (handle, index) = (f(*handle), f(*index));
            Instr::CapRead {
                handle,
                index,
                out: f(*out),
                mult: *mult,
            }
        }
        Instr::BitDec {
            input,
            bits,
            halves,
        } => {
            let input = f(*input);
            let bits = bits.iter().map(|&(a, m)| (f(a), m)).collect();
            let halves = halves.map(|h| h.map(|(a, m)| (f(a), m)));
            Instr::BitDec {
                input,
                bits,
                halves,
            }
        }
        Instr::Hint {
            arena,
            index,
            out,
            mult,
        } => Instr::Hint {
            arena: *arena,
            index: fh(*index),
            out: f(*out),
            mult: *mult,
        },
        Instr::Pack { lanes, out, mult } => {
            let lanes = lanes.map(&mut *f);
            Instr::Pack {
                lanes,
                out: f(*out),
                mult: *mult,
            }
        }
        Instr::Unpack { input, outs, mults } => {
            let input = f(*input);
            Instr::Unpack {
                input,
                outs: outs.map(&mut *f),
                mults: *mults,
            }
        }
        Instr::B3l(k) => {
            let cv = match k.cv {
                B3lCv::Iv => B3lCv::Iv,
                B3lCv::Words(w) => B3lCv::Words(w.map(&mut *f)),
            };
            let block = match k.block {
                B3lBlock::Lanes(w) => B3lBlock::Lanes(w.map(&mut *f)),
                B3lBlock::Felts(w) => B3lBlock::Felts(w.map(&mut *f)),
            };
            let outs = k.outs.map(&mut *f);
            let rev = k.rev.as_ref().map(|r| B3lReversed {
                outs: r.outs.map(&mut *f),
                mults: r.mults,
            });
            Instr::B3l(Box::new(B3lOperands {
                cv,
                block,
                block_len: k.block_len,
                flags: k.flags,
                outs,
                mults: k.mults,
                rev,
            }))
        }
        Instr::Public { addr, index } => Instr::Public {
            addr: f(*addr),
            index: *index,
        },
    }
}

/// One no-effect instruction of `chip`: it reads `zero` and writes fresh
/// cells from `alloc`.
pub(crate) fn pad_instr(c: usize, zero: Addr, alloc: &mut impl FnMut() -> Addr) -> Instr {
    pad_instr_a(c, zero, 0, alloc)
}

/// [`pad_instr`], a hint pad reading word 0 of `arena`.
pub(crate) fn pad_instr_a(
    c: usize,
    zero: Addr,
    arena: u32,
    alloc: &mut impl FnMut() -> Addr,
) -> Instr {
    use super::instr::{BaseOp, ExtOp};
    match c {
        chip::HINT => Instr::Hint {
            arena: arena as super::instr::ArenaId,
            index: 0,
            out: alloc(),
            mult: 0,
        },
        chip::BALU => Instr::BaseAlu {
            op: BaseOp::Add,
            a: zero,
            b: zero,
            c: Addr(0),
            out: alloc(),
            mult: 0,
        },
        chip::XALU => Instr::ExtAlu {
            op: ExtOp::Add,
            a: zero,
            b: zero,
            c: Addr(0),
            out: alloc(),
            mult: 0,
        },
        chip::SELECT => {
            let (out_l, out_r) = (alloc(), alloc());
            Instr::Select {
                bit: zero,
                out_l,
                out_r,
                in_l: zero,
                in_r: zero,
                mult_l: 0,
                mult_r: 0,
            }
        }
        chip::MUX => Instr::Mux {
            bit: zero,
            out: alloc(),
            in_l: zero,
            in_r: zero,
            mult: 0,
        },
        chip::LANES => Instr::Pack {
            lanes: [zero; 4],
            out: alloc(),
            mult: 0,
        },
        chip::BITDEC => Instr::BitDec {
            input: zero,
            bits: Vec::new(),
            halves: None,
        },
        chip::B3L => {
            use super::instr::B3lOperands;
            Instr::B3l(Box::new(B3lOperands {
                cv: B3lCv::Iv,
                block: B3lBlock::Felts([zero; super::layout::b3l::FELT_WORDS]),
                block_len: 0,
                flags: 0,
                outs: core::array::from_fn(|_| alloc()),
                mults: [0; super::layout::b3l::DIGEST_WORDS],
                rev: None,
            }))
        }
        _ => panic!("no no-effect instruction for chip {c}"),
    }
}

/// A chip's slot size, log2, for `n` rows of one instance: R2's unit
/// (four significant binary digits), none for the hash heads.
fn slot_log(c: usize, n: usize) -> u32 {
    if c == chip::B3L || n == 0 {
        return 0;
    }
    (usize::BITS - n.leading_zeros()).saturating_sub(4)
}

/// A routine body recorded once, its addresses encoded.
pub(crate) struct Template {
    pub(crate) key: String,
    /// The body (its selects as the select pass will leave them, its
    /// multiplicities its own reads), then its pads.
    pub(crate) instrs: Vec<Instr>,
    pub(crate) body_len: usize,
    pub(crate) frame_len: u64,
    pub(crate) pad_len: u64,
    pub(crate) consts: Vec<[u64; 4]>,
    /// Base components: how many anchors of the call site it uses.
    pub(crate) comps: usize,
    pub(crate) abs: usize,
    pub(crate) rows: [usize; NUM_CHIPS],
    pub(crate) padded: [usize; NUM_CHIPS],
    pub(crate) k: [u32; NUM_CHIPS],
    /// The reads of cells outside the frame (each an encoded address).
    pub(crate) outside_reads: Vec<Addr>,
    /// The chips of the pads, in order.
    pub(crate) pad_chips: Vec<usize>,
    /// Each hint's arena index (the template's hint `index` is its ordinal
    /// here): raw (`comp` = None) or an anchor's plus an offset.
    pub(crate) hidx: Vec<(Option<usize>, i64)>,
    /// The arena of the body's hints (the hint pads read its word 0).
    pub(crate) hint_arena: u32,
    /// Reads from outside the instance each frame cell nobody inside reads
    /// is expected to get (the multiplicity the template carries).
    pub(crate) ext_reads: u64,
    /// Which components are arena positions (a hint's index), not cells.
    pub(crate) hint_comps: Vec<bool>,
}

impl Template {
    pub(crate) fn hint_index(&self, j: u32, bases: &[u64]) -> u32 {
        let (comp, off) = self.hidx[j as usize];
        match comp {
            None => off as u32,
            Some(c) => (bases[c] as i64 + off) as u32,
        }
    }
}

/// One loop of instances: its template, its anchors' columns, its
/// loop-constant cells.
pub(crate) struct Loop {
    /// A carried-state loop: its instances adjacent, every chip one slot of
    /// a power of two each, so its sums over instances have closed forms.
    pub(crate) seq: bool,
    pub(crate) tmpl: u32,
    pub(crate) comp_anchor: Vec<usize>,
    pub(crate) abs: Vec<u64>,
    pub(crate) consts: Vec<u64>,
}

/// One instance under the verifier's walk.
pub(crate) struct SInst {
    pub(crate) pos: usize,
    pub(crate) lp: u32,
    pub(crate) fb: u64,
    pub(crate) bases: Vec<u64>,
}

/// A builder's routine state.
#[derive(Default)]
pub(crate) struct Rt {
    pub(crate) skip: bool,
    pub(crate) templates: Vec<Template>,
    pub(crate) loops: Vec<Loop>,
    /// Prover: instances as instruction ranges, by template.
    pub(crate) pinst: Vec<(usize, usize, u32)>,
    /// Verifier: instances not emitted.
    pub(crate) sinst: Vec<SInst>,
    pub(crate) fallbacks: Vec<String>,
    /// Single-call routines by key: none when the body would not record.
    pub(crate) calls: HashMap<String, Option<CallT>>,
}

/// A single-call routine's template and how to move what it returns.
pub(crate) struct CallT {
    pub(crate) tid: u32,
    pub(crate) comp_input: Vec<usize>,
    pub(crate) consts: Vec<u64>,
    pub(crate) first: u64,
    pub(crate) frame: u64,
    pub(crate) inputs0: HashMap<u64, usize>,
    pub(crate) ret: Box<dyn std::any::Any + Send>,
}

impl Rt {
    pub(crate) fn intern(&mut self, t: Template) -> u32 {
        if let Some(i) = self.templates.iter().position(|o| {
            o.key == t.key && o.instrs == t.instrs && o.comps == t.comps && o.abs == t.abs
        }) {
            return i as u32;
        }
        self.templates.push(t);
        (self.templates.len() - 1) as u32
    }
}

/// One scratch run of a body: its instructions, its frame, its read counts
/// of its own cells (by offset).
pub(crate) struct Run {
    pub(crate) instrs: Vec<Instr>,
    pub(crate) first: u64,
    pub(crate) end: u64,
    pub(crate) reads: Vec<u64>,
}

/// A template from one or two runs of a loop's body (instances 0 and 1) and
/// their anchors: each outside read is a base (it moves with an anchor), a
/// constant or a loop-constant cell. `consts` maps a constant's address to
/// its value; `zero` is the zero constant's address. Returns the template,
/// the anchors it uses (by component) and the loop's constant cells.
pub(crate) fn make_template(
    key: String,
    r0: &Run,
    r1: Option<&Run>,
    a0: &[Addr],
    a1: &[Addr],
    consts: &HashMap<u64, [u64; 4]>,
    zero: Addr,
    ext_reads: u64,
    pow2: bool,
) -> Result<(Template, Vec<usize>, Vec<u64>), String> {
    make_template_x(key, r0, r1, a0, a1, consts, zero, ext_reads, pow2, false)
}

/// [`make_template`]; with `exact`, every read outside the frame that is not
/// a constant must be one of the anchors (`a0`) itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn make_template_x(
    key: String,
    r0: &Run,
    r1: Option<&Run>,
    a0: &[Addr],
    a1: &[Addr],
    consts: &HashMap<u64, [u64; 4]>,
    zero: Addr,
    ext_reads: u64,
    pow2: bool,
    exact: bool,
) -> Result<(Template, Vec<usize>, Vec<u64>), String> {
    let exact_index: HashMap<u64, usize> = if exact {
        let mut m = HashMap::new();
        for (i, a) in a0.iter().enumerate() {
            m.entry(a.0).or_insert(i);
        }
        m
    } else {
        HashMap::new()
    };
    if r0.instrs.iter().any(|i| matches!(i, Instr::Const { .. })) {
        return Err("a body made a constant after the hoist".into());
    }
    if let Some(r1) = r1
        && (r1.instrs.len() != r0.instrs.len() || r1.end - r1.first != r0.end - r0.first)
    {
        return Err("two instances of different lengths".into());
    }
    // The run-1 addresses, field by field.
    let mut addrs1: Vec<Addr> = Vec::new();
    let mut hints1: Vec<u32> = Vec::new();
    if let Some(r1) = r1 {
        for i in &r1.instrs {
            map_instr_h(
                i,
                &mut |a| {
                    addrs1.push(a);
                    a
                },
                &mut |x| {
                    hints1.push(x);
                    x
                },
            );
        }
    }
    let mut hidx: Vec<(Option<usize>, i64)> = Vec::new();
    let hint_comp_set: RefCell<Vec<usize>> = RefCell::new(Vec::new());
    let mut hint_arena = 0u32;
    let comp_anchor: RefCell<Vec<usize>> = RefCell::new(Vec::new());
    let mut abs: Vec<u64> = Vec::new();
    let mut const_vals: Vec<[u64; 4]> = Vec::new();
    let err: RefCell<Option<String>> = RefCell::new(None);
    let mut at = 0usize;
    let mut body: Vec<Instr> = Vec::with_capacity(r0.instrs.len());
    for i in &r0.instrs {
        let mut f = |a: Addr| -> Addr {
            let b = addrs1.get(at).copied();
            at += 1;
            if a.0 == 0 {
                return Addr(0);
            }
            if (r0.first..r0.end).contains(&a.0) {
                return enc(C_FRAME, a.0 - r0.first);
            }
            if let Some(v) = consts.get(&a.0) {
                let idx = match const_vals.iter().position(|c| c == v) {
                    Some(i) => i,
                    None => {
                        const_vals.push(*v);
                        const_vals.len() - 1
                    }
                };
                return enc(C_CONST, idx as u64);
            }
            if exact {
                return match exact_index.get(&a.0) {
                    Some(&i) => {
                        let comp = {
                            let mut ca = comp_anchor.borrow_mut();
                            match ca.iter().position(|&c| c == i) {
                                Some(c) => c,
                                None => {
                                    ca.push(i);
                                    ca.len() - 1
                                }
                            }
                        };
                        enc(C_BASE, ((comp as u64) << COMP_SHIFT) | BIAS as u64)
                    }
                    None => {
                        *err.borrow_mut() = Some(format!("an undeclared read of {}", a.0));
                        Addr(0)
                    }
                };
            }
            match b {
                Some(b) if b != a => {
                    let delta = b.0 as i128 - a.0 as i128;
                    let anchor = (0..a0.len().min(a1.len()))
                        .find(|&i| a1[i].0 as i128 - a0[i].0 as i128 == delta);
                    match anchor {
                        Some(i) => {
                            let comp = {
                                let mut ca = comp_anchor.borrow_mut();
                                match ca.iter().position(|&c| c == i) {
                                    Some(c) => c,
                                    None => {
                                        ca.push(i);
                                        ca.len() - 1
                                    }
                                }
                            };
                            let off = a.0 as i64 - a0[i].0 as i64;
                            if off.abs() >= BIAS || comp >= 65535 {
                                *err.borrow_mut() = Some(format!("an offset {off} from anchor {i}"));
                                return Addr(0);
                            }
                            enc(C_BASE, ((comp as u64) << COMP_SHIFT) | (off + BIAS) as u64)
                        }
                        None => {
                            *err.borrow_mut() = Some(format!("a read moving by {delta} with no anchor"));
                            Addr(0)
                        }
                    }
                }
                _ => {
                    let idx = match abs.iter().position(|&x| x == a.0) {
                        Some(i) => i,
                        None => {
                            abs.push(a.0);
                            abs.len() - 1
                        }
                    };
                    enc(C_ABS, idx as u64)
                }
            }
        };
        let mut fh = |x: u32| -> u32 {
            let j = hidx.len();
            let y = hints1.get(j).copied().unwrap_or(x);
            if y == x {
                hidx.push((None, x as i64));
            } else {
                let delta = y as i128 - x as i128;
                match (0..a0.len().min(a1.len()))
                    .find(|&i| a1[i].0 as i128 - a0[i].0 as i128 == delta)
                {
                    Some(i) => {
                        let comp = {
                            let mut ca = comp_anchor.borrow_mut();
                            match ca.iter().position(|&c| c == i) {
                                Some(c) => c,
                                None => {
                                    ca.push(i);
                                    ca.len() - 1
                                }
                            }
                        };
                        hint_comp_set.borrow_mut().push(comp);
                        hidx.push((Some(comp), x as i64 - a0[i].0 as i64));
                    }
                    None => {
                        *err.borrow_mut() = Some(format!("a hint index moving by {delta} with no anchor"));
                        hidx.push((None, 0));
                    }
                }
            }
            j as u32
        };
        if let Instr::Hint { arena, .. } = i {
            hint_arena = *arena as u32;
        }
        let mapped = map_instr_h(i, &mut f, &mut fh);
        body.push(mapped);
    }
    if let Some(e) = err.into_inner() {
        return Err(e);
    }
    let comp_anchor = comp_anchor.into_inner();
    // The select pass as the program's finish will make it (outputs no
    // instruction of the body reads), then the body's own multiplicities.
    let frame_reads = |a: Addr| -> u64 {
        let (class, p) = class_of(a);
        if class == C_FRAME {
            r0.reads[p as usize]
        } else {
            u64::MAX
        }
    };
    super::builder::one_output_selects(&mut body, |a| frame_reads(a) == 0);
    for i in &mut body {
        super::compiler::backfill(i, &mut |a| {
            let n = frame_reads(a);
            assert!(n != u64::MAX, "a body writes outside its frame");
            if n == 0 { ext_reads } else { n }
        });
    }
    let mut rows = [0usize; NUM_CHIPS];
    for i in &body {
        let (c, n) = chip_rows_of(i);
        rows[c] += n;
    }
    // Pads per chip to R2.
    let zero_idx = match const_vals.iter().position(|v| v == &[0u64; 4]) {
        Some(i) => i,
        None => {
            const_vals.push([0; 4]);
            const_vals.len() - 1
        }
    };
    let _ = zero;
    let mut k = [0u32; NUM_CHIPS];
    let mut padded = [0usize; NUM_CHIPS];
    let mut pad_chips = Vec::new();
    let mut pad_len = 0u64;
    let body_len = body.len();
    for c in 0..NUM_CHIPS {
        if rows[c] == 0 {
            continue;
        }
        k[c] = if pow2 {
            usize::BITS - (rows[c] - 1).leading_zeros()
        } else {
            slot_log(c, rows[c])
        };
        let unit = 1usize << k[c];
        padded[c] = rows[c].div_ceil(unit) * unit;
        for _ in rows[c]..padded[c] {
            let ins = pad_instr_a(c, enc(C_CONST, zero_idx as u64), hint_arena, &mut || {
                pad_len += 1;
                enc(C_PAD, pad_len - 1)
            });
            body.push(ins);
            pad_chips.push(c);
        }
    }
    let mut outside_reads = Vec::new();
    let mut buf = Vec::new();
    for i in &body {
        buf.clear();
        i.reads_into(&mut buf);
        for &a in &buf {
            let (class, p) = class_of(a);
            if class != C_FRAME && !(class == 0 && p == 0 && false) {
                outside_reads.push(a);
            }
        }
    }
    Ok((
        Template {
            key,
            instrs: body,
            body_len,
            frame_len: r0.end - r0.first,
            pad_len,
            consts: const_vals,
            comps: comp_anchor.len(),
            abs: abs.len(),
            rows,
            padded,
            k,
            outside_reads,
            pad_chips,
            hidx,
            hint_arena,
            ext_reads,
            hint_comps: {
                let set = hint_comp_set.into_inner();
                (0..comp_anchor.len()).map(|c| set.contains(&c)).collect()
            },
        },
        comp_anchor,
        abs,
    ))
}

/// The prover's layout pass (after the select pass): each instance's chips
/// aligned to its slots by no-effect rows before it, its pads after it, the
/// pads' cells from `next_addr` on. Returns the new instructions and the new
/// address count; `reads` grows with the pads' cells and counts their reads.
pub(crate) fn lay_out_prover(
    instrs: Vec<Instr>,
    rt: &Rt,
    zero: Addr,
    reads: &mut Vec<u64>,
    next_addr: u64,
) -> (Vec<Instr>, u64) {
    let mut out = Vec::with_capacity(instrs.len() + instrs.len() / 16);
    let mut cursor = [0usize; NUM_CHIPS];
    let mut p = next_addr;
    let mut alloc = |reads: &mut Vec<u64>| {
        let a = Addr(p);
        p += 1;
        reads.push(0);
        a
    };
    let _ = &mut alloc;
    let mut next = 0usize;
    let mut rows = [0usize; NUM_CHIPS];
    let mut inside: Option<(usize, u32)> = None;
    let mut buf = Vec::new();
    for (i, ins) in instrs.into_iter().enumerate() {
        if inside.is_none()
            && let Some(&(start, end, tid)) = rt.pinst.get(next)
            && start == i
        {
            let t = &rt.templates[tid as usize];
            for c in 0..NUM_CHIPS {
                if t.padded[c] == 0 {
                    continue;
                }
                let unit = 1usize << t.k[c];
                while !cursor[c].is_multiple_of(unit) {
                    let pad = pad_instr_a(c, zero, t.hint_arena, &mut || alloc(reads));
                    count_reads(&pad, reads, &mut buf);
                    out.push(pad);
                    cursor[c] += 1;
                }
            }
            inside = Some((end, tid));
            rows = [0; NUM_CHIPS];
        }
        let (c, n) = chip_rows_of(&ins);
        if inside.is_some() {
            rows[c] += n;
        } else {
            cursor[c] += n;
        }
        out.push(ins);
        if let Some((end, tid)) = inside
            && end == i + 1
        {
            let t = &rt.templates[tid as usize];
            assert_eq!(rows, t.rows, "an instance's rows differ from its template's ({})", t.key);
            for &c in &t.pad_chips {
                let pad = pad_instr_a(c, zero, t.hint_arena, &mut || alloc(reads));
                count_reads(&pad, reads, &mut buf);
                out.push(pad);
            }
            for c in 0..NUM_CHIPS {
                cursor[c] += t.padded[c];
            }
            inside = None;
            next += 1;
        }
    }
    assert_eq!(next, rt.pinst.len(), "every instance laid out");
    (out, p)
}

fn count_reads(i: &Instr, reads: &mut [u64], buf: &mut Vec<Addr>) {
    buf.clear();
    i.reads_into(buf);
    for a in buf.iter() {
        reads[a.0 as usize] += 1;
    }
}

/// A routine loop's carried state (the transcript, a running claim): its
/// shape, which the body may depend on, and its cells.
pub trait RoutineState: Clone {
    fn shape_key(&self) -> String;
    fn map_cells(&self, f: &dyn Fn(Addr) -> Addr) -> Self;
}

impl RoutineState for super::builder::Ext {
    fn shape_key(&self) -> String {
        String::new()
    }
    fn map_cells(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        super::builder::Ext(f(self.0))
    }
}

impl<A: RoutineState, B: RoutineState> RoutineState for (A, B) {
    fn shape_key(&self) -> String {
        format!("{}/{}", self.0.shape_key(), self.1.shape_key())
    }
    fn map_cells(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        (self.0.map_cells(f), self.1.map_cells(f))
    }
}

/// Anything a routine returns, moved to another instance's frame.
pub trait Relocate {
    fn relocate(&self, f: &dyn Fn(Addr) -> Addr) -> Self;
}

impl Relocate for () {
    fn relocate(&self, _: &dyn Fn(Addr) -> Addr) -> Self {}
}

impl Relocate for super::builder::Felt {
    fn relocate(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        super::builder::Felt(f(self.0))
    }
}

impl Relocate for super::builder::Cell {
    fn relocate(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        super::builder::Cell(f(self.0))
    }
}

impl<T: Relocate> Relocate for Vec<T> {
    fn relocate(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        self.iter().map(|x| x.relocate(f)).collect()
    }
}

impl<A: Relocate, B: Relocate> Relocate for (A, B) {
    fn relocate(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        (self.0.relocate(f), self.1.relocate(f))
    }
}

impl Relocate for super::edsl::WrapDigest {
    fn relocate(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        let cells: Vec<super::builder::Cell> = self.cells().iter().map(|c| c.relocate(f)).collect();
        super::edsl::WrapDigest::from_cells(&cells)
    }
}

impl Relocate for super::builder::Ext {
    fn relocate(&self, f: &dyn Fn(Addr) -> Addr) -> Self {
        super::builder::Ext(f(self.0))
    }
}

/// FE of an address.
fn fa(a: u64) -> FE {
    FE::from(a)
}

#[allow(dead_code)]
fn _unused(_: FEE) {}

// =============================================================================
// A5–A8: the verifier's structured fold of a level laid out in slots.
// =============================================================================

#[cfg(feature = "parallel")]
pub(crate) mod structured {
    use super::*;
    use crate::lfm::compiler::backfill;
    use crate::lfm::pieces::{LevelFrame, fold_chip};
    use crate::lfm::wlfm::TableSource;

    /// The residue in segments between instances (each with its first row
    /// by chip), each instance's first rows and pad base, the rows by chip.
    pub(crate) struct Laid {
        pub(crate) segments: Vec<(Vec<Instr>, [usize; NUM_CHIPS])>,
        pub(crate) firsts: Vec<([usize; NUM_CHIPS], u64)>,
        pub(crate) totals: [usize; NUM_CHIPS],
        pub(crate) reads: Vec<u64>,
        pub(crate) rt: Box<Rt>,
        pub(crate) residue_rows: usize,
    }

    /// The verifier's layout pass: the prover's ([`lay_out_prover`]) over
    /// the residue and the instances it did not emit.
    pub(crate) fn lay_out_skipped(
        instrs: Vec<Instr>,
        mut reads: Vec<u64>,
        next_addr: u64,
        rt: Box<Rt>,
        zero: Addr,
    ) -> Laid {
        let mut cursor = [0usize; NUM_CHIPS];
        let mut p = next_addr;
        let mut segments = Vec::with_capacity(rt.sinst.len() + 1);
        let mut firsts = Vec::with_capacity(rt.sinst.len());
        let mut seg: Vec<Instr> = Vec::new();
        let mut seg_first = cursor;
        let mut it = instrs.into_iter();
        let mut idx = 0usize;
        let mut buf = Vec::new();
        let mut residue_rows = 0usize;
        for inst in &rt.sinst {
            while idx < inst.pos {
                let ins = it.next().expect("an instance past the residue");
                let (c, n) = chip_rows_of(&ins);
                cursor[c] += n;
                residue_rows += n;
                seg.push(ins);
                idx += 1;
            }
            let t = &rt.templates[rt.loops[inst.lp as usize].tmpl as usize];
            for c in 0..NUM_CHIPS {
                if t.padded[c] == 0 {
                    continue;
                }
                let unit = 1usize << t.k[c];
                while !cursor[c].is_multiple_of(unit) {
                    let pad = pad_instr_a(c, zero, t.hint_arena, &mut || {
                        let a = Addr(p);
                        p += 1;
                        a
                    });
                    reads.resize(p as usize, 0);
                    count_reads(&pad, &mut reads, &mut buf);
                    seg.push(pad);
                    cursor[c] += 1;
                    residue_rows += 1;
                }
            }
            segments.push((std::mem::take(&mut seg), seg_first));
            firsts.push((cursor, p));
            p += t.pad_len;
            reads.resize(p as usize, 0);
            for c in 0..NUM_CHIPS {
                cursor[c] += t.padded[c];
            }
            seg_first = cursor;
        }
        for ins in it {
            let (c, n) = chip_rows_of(&ins);
            cursor[c] += n;
            residue_rows += n;
            seg.push(ins);
        }
        segments.push((seg, seg_first));
        Laid {
            segments,
            firsts,
            totals: cursor,
            reads,
            rt,
            residue_rows,
        }
    }

    fn eq_table(point: &[FEE]) -> Vec<FEE> {
        let mut table = vec![FEE::one()];
        for r in point {
            let one_minus = FEE::one() - r;
            table = table.iter().flat_map(|x| [x * &one_minus, x * r]).collect();
        }
        table
    }

    /// A table's equality weights by slot size.
    struct TEq {
        z: Vec<FEE>,
        h: usize,
        l: usize,
        hi: Vec<FEE>,
        mids: Vec<Option<Vec<FEE>>>,
        lows: Vec<Option<Vec<FEE>>>,
    }

    impl TEq {
        fn new(z: &[FEE]) -> Self {
            let h = z.len();
            let l = h.min(12);
            TEq {
                z: z.to_vec(),
                h,
                l,
                hi: eq_table(&z[..h - l]),
                mids: vec![None; 13],
                lows: vec![None; 13],
            }
        }
        fn prep(&mut self, k: u32) {
            let k = k as usize;
            assert!(k <= self.l, "a slot of 2^{k} rows in a table of 2^{}", self.h);
            if self.mids[k].is_none() {
                self.mids[k] = Some(eq_table(&self.z[self.h - self.l..self.h - k]));
                self.lows[k] = Some(eq_table(&self.z[self.h - k..]));
            }
        }
        /// `eq(z_high, σ)` for slots of `2^k` rows (after [`Self::prep`]).
        fn high(&self, k: u32, sigma: usize) -> FEE {
            let shift = self.l - k as usize;
            let mid = self.mids[k as usize].as_ref().unwrap();
            &self.hi[sigma >> shift] * &mid[sigma & ((1 << shift) - 1)]
        }
        fn low(&self, k: u32) -> &[FEE] {
            self.lows[k as usize].as_ref().unwrap()
        }
    }

    /// A template's columns: `t0` by chip (lines × width) at the reference
    /// point, the components' sparse columns by `(chip, piece)`, the loop
    /// constants' positions by `(chip, piece)`, and each frame cell's
    /// multiplicity column.
    struct Cols {
        t0: Vec<Vec<FE>>,
        width: [usize; NUM_CHIPS],
        comps: HashMap<(usize, usize), Vec<(usize, usize, usize, FE)>>,
        abs: HashMap<(usize, usize), Vec<(usize, usize, usize)>>,
        writer: HashMap<u64, (usize, usize, usize)>,
        /// Each frame cell's reads from outside the template assumes.
        expect: Vec<u64>,
    }

    const REF: u64 = 1 << 40;

    fn render(t: &Template, body: &[Instr], ctx: &Ctx<'_>, b3l_first: usize) -> [crate::lfm::compiler::ColumnGroupBuilder; NUM_CHIPS] {
        let instrs: Vec<Instr> = body
            .iter()
            .map(|i| map_instr_h(i, &mut |a| ctx.decode(a), &mut |j| t.hint_index(j, ctx.bases)))
            .collect();
        emit_rows(&instrs, b3l_first).into_array()
    }

    fn cols_of(t: &Template, consts: &[u64], varying: &[usize], learned: &[u64]) -> Cols {
        // The body's own reads of its cells; the multiplicities laid out are
        // those plus the reads from outside the first instance got.
        let mut inner = vec![0u64; t.frame_len as usize];
        let mut buf = Vec::new();
        for ins in &t.instrs[..t.body_len] {
            buf.clear();
            ins.reads_into(&mut buf);
            for &a in &buf {
                let (class, off) = class_of(a);
                if class == C_FRAME {
                    inner[off as usize] += 1;
                }
            }
        }
        let mut body = t.instrs.clone();
        for ins in &mut body[..t.body_len] {
            backfill(ins, &mut |a| {
                let (class, off) = class_of(a);
                assert_eq!(class, C_FRAME, "a body writes its frame");
                inner[off as usize] + learned[off as usize]
            });
        }
        let body = &body;
        let nb = t.comps;
        let ncomp = nb + 3; // fb, bases, pad, row
        let base_ref = vec![REF; nb];
        let abs0 = vec![0u64; t.abs];
        let ctx0 = Ctx {
            fb: REF,
            bases: &base_ref,
            pad: REF,
            abs: &abs0,
            consts,
        };
        let g0 = render(t, body, &ctx0, 0);
        let width = core::array::from_fn(|c| g0[c].width);
        let t0: Vec<Vec<FE>> = g0.iter().map(|g| g.data.clone()).collect();
        let piece = |c: usize, line: usize| line >> t.k[c];
        let mut comps: HashMap<(usize, usize), Vec<(usize, usize, usize, FE)>> = HashMap::new();
        let diff = |g: &[crate::lfm::compiler::ColumnGroupBuilder; NUM_CHIPS], comp: usize, comps: &mut HashMap<(usize, usize), Vec<(usize, usize, usize, FE)>>| {
            for c in 0..NUM_CHIPS {
                let w = width[c];
                for (i, (a, b)) in g[c].data.iter().zip(&t0[c]).enumerate() {
                    if a != b {
                        let line = i / w;
                        comps.entry((c, piece(c, line))).or_default().push((
                            line & ((1 << t.k[c]) - 1),
                            i % w,
                            comp,
                            a - b,
                        ));
                    }
                }
            }
        };
        // One render marks every component's cells: component `c` at the
        // reference plus `(c + 1)·2^MARK` (an address column holds one
        // address, so the difference names its component).
        const MARK: u32 = 24;
        {
            let bases: Vec<u64> = (0..nb).map(|c| REF + ((c as u64 + 2) << MARK)).collect();
            let ctx = Ctx {
                fb: REF + (1 << MARK),
                bases: &bases,
                pad: REF + ((nb as u64 + 2) << MARK),
                abs: &abs0,
                consts,
            };
            let g = render(t, body, &ctx, 0);
            for c in 0..NUM_CHIPS {
                let w = width[c];
                for (i, (x, y)) in g[c].data.iter().zip(&t0[c]).enumerate() {
                    if x != y {
                        let d = (x - y).canonical();
                        let comp = (d >> MARK) as usize - 1;
                        let line = i / w;
                        comps.entry((c, piece(c, line))).or_default().push((
                            line & ((1 << t.k[c]) - 1),
                            i % w,
                            comp,
                            FE::one(),
                        ));
                    }
                }
            }
            let g = render(t, body, &ctx0, 1);
            diff(&g, ncomp - 1, &mut comps);
        }
        let mut abs: HashMap<(usize, usize), Vec<(usize, usize, usize)>> = HashMap::new();
        if t.abs > 0 || !varying.is_empty() {
            let marks: Vec<u64> = (0..t.abs).map(|i| (i as u64 + 1) << MARK).collect();
            // Constants that differ between the template's loops (a group's
            // own) are marked too, after the loop-constant cells.
            let mut cmarks = consts.to_vec();
            for (j, &idx) in varying.iter().enumerate() {
                cmarks[idx] = (t.abs as u64 + j as u64 + 1) << MARK;
            }
            let ctx = Ctx {
                fb: REF,
                bases: &base_ref,
                pad: REF,
                abs: &marks,
                consts: &cmarks,
            };
            let g = render(t, body, &ctx, 0);
            for c in 0..NUM_CHIPS {
                let w = width[c];
                for (i, (x, y)) in g[c].data.iter().zip(&t0[c]).enumerate() {
                    if x != y {
                        let idx = ((x - y).canonical() >> MARK) as usize - 1;
                        let line = i / w;
                        abs.entry((c, piece(c, line))).or_default().push((
                            line & ((1 << t.k[c]) - 1),
                            i % w,
                            idx,
                        ));
                    }
                }
            }
        }
        // Each frame cell's writer: its row and its multiplicity column.
        let mut writer = HashMap::new();
        let mut line = [0usize; NUM_CHIPS];
        for ins in &body[..t.body_len] {
            let (c, _) = chip_rows_of(ins);
            let mut outs = Vec::new();
            ins.writes_into(&mut outs);
            for o in outs {
                let (class, off) = class_of(o);
                if class != C_FRAME {
                    continue;
                }
                let one = |target: Option<Addr>| {
                    let mut i = map_instr_h(ins, &mut |a| ctx0.decode(a), &mut |j| {
                        t.hint_index(j, ctx0.bases)
                    });
                    backfill(&mut i, &mut |a| (Some(a) == target) as u64);
                    emit_rows(std::slice::from_ref(&i), 0).into_array()[c].data.clone()
                };
                let (a, b) = (one(Some(ctx0.decode(o))), one(None));
                let col = a.iter().zip(&b).position(|(x, y)| x != y).expect("a mult column");
                writer.insert(off, (c, line[c], col));
            }
            line[c] += 1;
        }
        let expect = learned.to_vec();
        Cols {
            t0,
            width,
            comps,
            abs,
            writer,
            expect,
        }
    }

    fn fe_i(x: i128) -> FE {
        if x >= 0 {
            FE::from(x as u64)
        } else {
            -FE::from((-x) as u64)
        }
    }

    /// `(Σ eq(zh, σ), Σ (σ − a)·eq(zh, σ))` over `σ ∈ [a, b)`, `zh` against
    /// σ's most significant bit first: dyadic blocks, each a prefix's `eq`
    /// (the free bits sum to one) and the free bits' mean.
    fn range_sums(zh: &[FEE], a: usize, b: usize) -> (FEE, FEE) {
        let hb = zh.len();
        let mut w = FEE::zero();
        let mut sw = FEE::zero();
        let mut lo = a;
        while lo < b {
            let mut t = if lo == 0 { hb } else { lo.trailing_zeros() as usize }.min(hb);
            while (1usize << t) > b - lo {
                t -= 1;
            }
            let p = lo >> t;
            let mut e = FEE::one();
            for (i, z) in zh[..hb - t].iter().enumerate() {
                let bit = (p >> (hb - t - 1 - i)) & 1;
                e = if bit == 1 { &e * z } else { &e * &(FEE::one() - z) };
            }
            let mut mean = FEE::from((p << t) as u64);
            for jb in 0..t {
                mean += FEE::from(1u64 << jb) * &zh[hb - 1 - jb];
            }
            sw += &e * &mean;
            w += e;
            lo += 1 << t;
        }
        let q = sw - FEE::from(a as u64) * &w;
        (w, q)
    }

    /// A9: level 1's shape under the slot layout: the walk without the
    /// routine bodies, the layout, the shape-only build, the points a table
    /// and the frame. [`level1_fold`] finishes it.
    pub(crate) struct Level1Shape {
        counts: Vec<usize>,
        laid: Laid,
        points: Vec<Vec<FEE>>,
        tables: Vec<(usize, u8, usize)>,
        frame: LevelFrame,
        t0: std::time::Instant,
        walk: f64,
        layout: f64,
        shape: f64,
    }

    pub(crate) fn level1_shape(
        plan: &crate::lfm::whir_block::WhirBlockPlan,
        stop: crate::lfm::levels::LevelStop,
        last: crate::lfm::last_level::LastLevel,
        points: &[Vec<FEE>],
        grouped: bool,
    ) -> Result<(crate::lfm::wlfm::WlfmBuild, Level1Shape), String> {
        use crate::lfm::wlfm::{ProgramRows, check_digested_points, table_rows, wlfm_chunk_log};
        let t0 = std::time::Instant::now();
        let threads: usize = std::env::var("POCA_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let b = if threads > 1 {
            plan.walk_closed_parallel(threads)?
        } else {
            let mut b = plan.closed_block_builder();
            b.set_routine_skip();
            plan.walk_closed_onto(&mut b)?;
            b
        };
        let b3_lean = b.b3_lean();
        let walk = t0.elapsed().as_secs_f64();
        let (instrs, reads, next, rt, zero) = b.finish_skipped();
        let laid = lay_out_skipped(instrs, reads, next, rt, zero);
        let layout = t0.elapsed().as_secs_f64() - walk;
        let totals = laid.totals;
        let width = emit_rows(&[], 0).into_array().map(|b| b.width);
        let rows = ProgramRows {
            real: totals,
            width,
            greedy_lean_tail: false,
        };
        let build = crate::lfm::levels::build_level_shape(
            &rows,
            crate::lfm::levels::level_rounds(plan),
            (stop, 1),
            last,
            Some(*plan.id()),
        )?;
        let points: Vec<Vec<FEE>> = if grouped {
            crate::lfm::wlfm::expand_group_points(&build.artifacts, points)?
        } else {
            points.to_vec()
        };
        let tables = check_digested_points(&build.artifacts, &points)?;
        let frame = LevelFrame::new(
            table_rows(&rows, wlfm_chunk_log()).0,
            &build.artifacts.counts,
            &points,
            totals,
            b3_lean,
        )
        .map_err(|r| r.text())?;
        let shape = t0.elapsed().as_secs_f64() - walk - layout;
        let counts = build.artifacts.counts.clone();
        Ok((build, Level1Shape {
            counts,
            laid,
            points,
            tables,
            frame,
            t0,
            walk,
            layout,
            shape,
        }))
    }

    /// [`level1_shape`]'s fold: the digested tables, their values at the
    /// points, and the points a table.
    #[allow(clippy::type_complexity)]
    pub(crate) fn level1_fold(
        s: Level1Shape,
    ) -> Result<
        (
            Vec<(usize, u8, usize)>,
            Vec<Vec<FEE>>,
            Vec<Vec<FEE>>,
        ),
        String,
    > {
        let Level1Shape {
            counts,
            laid,
            points,
            tables,
            frame,
            t0,
            walk,
            layout,
            shape,
        } = s;
        let tf = std::time::Instant::now();
        let mut stamps = Stamps::default();
        let mut sums = fold_level(laid, &frame, &points, &counts, &mut stamps)?;
        for (tab, v) in crate::lfm::pieces::fixed_sums_opt(&frame, false).map_err(|r| r.text())? {
            sums.insert(tab, v);
        }
        let values = tables
            .iter()
            .map(|&(t, _, count)| sums.remove(&t).unwrap_or_else(|| vec![FEE::zero(); count]))
            .collect();
        if std::env::var_os("POCA_STAMPS").is_some() {
            eprintln!(
                "POCA level 1: walk {:.1} ms, layout {:.1}, shape {:.1}, fold {:.1} (residue {:.1}, slots {:.1}, seq {:.1}, templates {:.1}, contract {:.1}, extras {:.1}); fold ended {:.1} ms after the walk began",
                walk * 1e3,
                layout * 1e3,
                shape * 1e3,
                tf.elapsed().as_secs_f64() * 1e3,
                stamps.residue * 1e3,
                stamps.slots * 1e3,
                stamps.seq * 1e3,
                stamps.templates * 1e3,
                stamps.contract * 1e3,
                stamps.extras * 1e3,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok((tables, values, points))
    }

    /// The lean round table's three instruction columns at `z` (one table of
    /// `2^|z|` rows from global row `from`): row `i < 7n` is `(1, i div 7 +
    /// 1, i mod 7)`, later rows zero. A digit walk over the row's bits from
    /// the top keeps, per residue mod 7 and per "still equal to the bound",
    /// the sum of `eq` and of `eq · i`.
    fn rounds_closed(z: &[FEE], from: usize, n: usize) -> [FEE; 3] {
        let h = z.len();
        let total = 7 * n;
        let zero = [FEE::zero(), FEE::zero(), FEE::zero()];
        if total <= from {
            return zero;
        }
        let bound = total - from;
        let bounded = bound < (1usize << h);
        // state: (mod 7, tight) → (E, X)
        let mut e = vec![[FEE::zero(), FEE::zero()]; 7];
        let mut x = vec![[FEE::zero(), FEE::zero()]; 7];
        let p = from >> h;
        let ti = bounded as usize;
        e[p % 7][ti] = FEE::one();
        x[p % 7][ti] = FEE::from(p as u64);
        for (t, zt) in z.iter().enumerate() {
            let lb = (bound >> (h - 1 - t)) & 1;
            let one_minus = FEE::one() - zt;
            let mut e2 = vec![[FEE::zero(), FEE::zero()]; 7];
            let mut x2 = vec![[FEE::zero(), FEE::zero()]; 7];
            for m in 0..7 {
                for tight in 0..2 {
                    if e[m][tight] == FEE::zero() && x[m][tight] == FEE::zero() {
                        continue;
                    }
                    for bit in 0..2usize {
                        let nt = if tight == 1 {
                            match bit.cmp(&lb) {
                                std::cmp::Ordering::Less => 0,
                                std::cmp::Ordering::Equal => 1,
                                std::cmp::Ordering::Greater => continue,
                            }
                        } else {
                            0
                        };
                        let f = if bit == 1 { zt } else { &one_minus };
                        let nm = (2 * m + bit) % 7;
                        let ev = &e[m][tight] * f;
                        let xv = (x[m][tight].clone() + x[m][tight].clone()
                            + if bit == 1 { e[m][tight].clone() } else { FEE::zero() })
                            * f;
                        e2[nm][nt] += ev;
                        x2[nm][nt] += xv;
                    }
                }
            }
            e = e2;
            x = x2;
        }
        // Rows strictly below the bound end loose; with no bound, every row.
        let mut col0 = FEE::zero();
        let mut col1 = FEE::zero();
        let mut col2 = FEE::zero();
        let inv7 = FEE::from(7u64).inv().expect("7 is invertible");
        for m in 0..7 {
            let (em, xm) = (&e[m][0], &x[m][0]);
            let r = FEE::from(m as u64);
            col0 += em.clone();
            col2 += &r * em;
            // i div 7 + 1 = (i − r)/7 + 1
            col1 += (xm.clone() - &r * em) * &inv7 + em.clone();
        }
        [col0, col1, col2]
    }

    /// Seconds by part.
    #[derive(Default, Debug)]
    pub(crate) struct Stamps {
        pub(crate) residue: f64,
        pub(crate) templates: f64,
        pub(crate) slots: f64,
        pub(crate) contract: f64,
        pub(crate) extras: f64,
        pub(crate) fixed: f64,
        pub(crate) slot_count: usize,
        pub(crate) seq: f64,
        pub(crate) seq_loops: usize,
        pub(crate) seq_instances: usize,
        pub(crate) seq_fallback_loops: usize,
        pub(crate) pieces: usize,
        pub(crate) lines: usize,
    }

    /// Every chip table's instruction columns at its point (table index →
    /// values), from the residue's rows and the instances' slots.
    pub(crate) fn fold_level(
        laid: Laid,
        frame: &LevelFrame,
        points: &[Vec<FEE>],
        counts: &[usize],
        stamps: &mut Stamps,
    ) -> Result<HashMap<usize, Vec<FEE>>, String> {
        let Laid {
            segments,
            firsts,
            reads,
            rt,
            ..
        } = laid;
        let mut sums: HashMap<usize, Vec<FEE>> = HashMap::new();
        // The residue, segment by segment (on `POCA_THREADS` threads).
        let threads: usize = std::env::var("POCA_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| e.to_string())?;
        let t = std::time::Instant::now();
        {
            use rayon::prelude::*;
            let chunk = segments.len().div_ceil(threads * 8).max(1);
            let partial: Vec<Result<HashMap<usize, Vec<FEE>>, String>> = pool.install(|| {
                segments
                    .into_par_iter()
                    .chunks(chunk)
                    .map(|segs| {
                        let mut sums: HashMap<usize, Vec<FEE>> = HashMap::new();
                        for (mut seg, first) in segs {
                            for i in &mut seg {
                                backfill(i, &mut |a| reads.get(a.0 as usize).copied().unwrap_or(0));
                            }
                            let groups = emit_rows(&seg, first[chip::B3L]).into_array();
                            for (c, g) in groups.into_iter().enumerate() {
                                if g.real_rows > 0 {
                                    fold_chip(frame, c, first[c], &g.unpadded(), &mut sums)
                                        .map_err(|r| r.text())?;
                                }
                            }
                        }
                        Ok(sums)
                    })
                    .collect()
            });
            for p in partial {
                for (tab, v) in p? {
                    let sum = sums.entry(tab).or_insert_with(|| vec![FEE::zero(); v.len()]);
                    for (x, y) in sum.iter_mut().zip(&v) {
                        *x += y.clone();
                    }
                }
            }
        }
        stamps.residue = t.elapsed().as_secs_f64();
        // The tables' points.
        let mut teq: Vec<Option<TEq>> = Vec::with_capacity(counts.len());
        let mut pts = points.iter();
        for &count in counts {
            teq.push((count > 0).then(|| TEq::new(pts.next().unwrap())));
        }
        // The lean round tables in closed form.
        for (t, table) in frame.tables.iter().enumerate() {
            if let TableSource::Rounds { from, compressions } = table.source
                && let Some(te) = teq[t].as_ref()
            {
                sums.insert(t, rounds_closed(&te.z, from, compressions).to_vec());
            }
        }
        let locate = |c: usize, row: usize| -> (usize, usize) {
            for &t in &frame.by_chip[c] {
                if let TableSource::Chip { from, real, .. } = frame.tables[t].source
                    && (from..from + real).contains(&row)
                {
                    return (t, row - from);
                }
            }
            panic!("chip {c}'s row {row} in no table");
        };
        // Templates' columns.
        let t = std::time::Instant::now();
        let mut cols: Vec<Option<Cols>> = (0..rt.templates.len()).map(|_| None).collect();
        // Each template's constants: one address in every loop (rendered in
        // its columns), or not (summed per loop like a loop-constant cell).
        let mut common: Vec<Option<Vec<u64>>> = vec![None; rt.templates.len()];
        let mut varying: Vec<Vec<usize>> = vec![Vec::new(); rt.templates.len()];
        for lp in &rt.loops {
            let i = lp.tmpl as usize;
            match &common[i] {
                None => common[i] = Some(lp.consts.clone()),
                Some(c) => {
                    for (j, (a, b)) in c.iter().zip(&lp.consts).enumerate() {
                        if a != b && !varying[i].contains(&j) {
                            varying[i].push(j);
                        }
                    }
                }
            }
        }
        // A loop's values for its template's loop-constant positions.
        let loop_vals = |lp: &Loop| -> Vec<u64> {
            let mut v = lp.abs.clone();
            v.extend(varying[lp.tmpl as usize].iter().map(|&j| lp.consts[j]));
            v
        };
        let lvals: Vec<Vec<u64>> = rt.loops.iter().map(loop_vals).collect();
        for inst in &rt.sinst {
            let lp = &rt.loops[inst.lp as usize];
            let i = lp.tmpl as usize;
            if cols[i].is_none() {
                let tm = &rt.templates[i];
                let learned = &reads[inst.fb as usize..(inst.fb + tm.frame_len) as usize];
                let mut render_consts = common[i].clone().unwrap_or_default();
                for &j in &varying[i] {
                    render_consts[j] = 0;
                }
                cols[i] = Some(cols_of(tm, &render_consts, &varying[i], learned));
                stamps.lines += tm.instrs.len();
            }
        }
        stamps.templates = t.elapsed().as_secs_f64();
        // Slots: W and S by (table, piece), pieces numbered per template.
        let t = std::time::Instant::now();
        let mut piece_base = Vec::with_capacity(rt.templates.len());
        let mut chip_base: Vec<[usize; NUM_CHIPS]> = Vec::with_capacity(rt.templates.len());
        let mut npieces = 0usize;
        // Each piece's accumulator: W, then one S a component.
        let mut piece_off: Vec<usize> = vec![0];
        for tm in &rt.templates {
            piece_base.push(npieces);
            let mut cb = [0usize; NUM_CHIPS];
            for c in 0..NUM_CHIPS {
                cb[c] = npieces - piece_base[piece_base.len() - 1];
                let n = tm.padded[c] >> tm.k[c];
                npieces += n;
                for _ in 0..n {
                    let last = *piece_off.last().unwrap();
                    piece_off.push(last + tm.comps + 4);
                }
            }
            chip_base.push(cb);
        }
        let total_acc = *piece_off.last().unwrap();
        let stride = rt.templates.iter().map(|t| t.comps + 4).max().unwrap_or(1);
        let ntab = frame.tables.len();
        let mut acc: Vec<Vec<FEE>> = vec![Vec::new(); ntab];
        let mut last_tab = [usize::MAX; NUM_CHIPS];
        let refs = FE::from(REF);
        // Carried-state loops: each chip's slots are consecutive, the
        // instance's numbers affine in its index, so W and S have closed
        // forms over the loop.
        let t_seq = std::time::Instant::now();
        let mut handled = vec![false; rt.sinst.len()];
        let svec = |n: usize| -> Vec<i128> {
            let inst = &rt.sinst[n];
            let (first, pad) = firsts[n];
            let mut v = vec![inst.fb as i128 - REF as i128];
            v.extend(inst.bases.iter().map(|&b| b as i128 - REF as i128));
            v.push(pad as i128 - REF as i128);
            v.push(first[chip::B3L] as i128);
            v
        };
        let mut i = 0;
        while i < rt.sinst.len() {
            let lpid = rt.sinst[i].lp;
            let lp = &rt.loops[lpid as usize];
            let mut j = i;
            while j < rt.sinst.len() && rt.sinst[j].lp == lpid {
                j += 1;
            }
            if !lp.seq || j - i < 2 {
                i = j;
                continue;
            }
            let tid = lp.tmpl as usize;
            let tm = &rt.templates[tid];
            let col = cols[tid].as_ref().unwrap();
            let s0 = svec(i);
            let d: Vec<i128> = svec(i + 1).iter().zip(&s0).map(|(a, b)| a - b).collect();
            let mut ok = true;
            for n in i..j {
                let step = (n - i) as i128;
                if svec(n).iter().zip(&s0).zip(&d).any(|((x, a), dd)| *x != a + step * dd) {
                    ok = false;
                    break;
                }
                for c in 0..NUM_CHIPS {
                    if firsts[n].0[c] != firsts[i].0[c] + (n - i) * tm.padded[c] {
                        ok = false;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                stamps.seq_fallback_loops += 1;
                i = j;
                continue;
            }
            let dfe: Vec<FE> = d.iter().map(|&x| fe_i(x)).collect();
            for c in 0..NUM_CHIPS {
                if tm.padded[c] == 0 {
                    continue;
                }
                let k = tm.k[c];
                let m = tm.padded[c];
                assert_eq!(m, 1usize << k, "a carried-state loop's chip is one slot");
                let mut n = i;
                while n < j {
                    let row = firsts[n].0[c];
                    let (tab, local) = locate(c, row);
                    let TableSource::Chip { from, real, .. } = frame.tables[tab].source else {
                        unreachable!()
                    };
                    let cnt = (from + real - row).div_ceil(m).min(j - n);
                    let te = teq[tab].as_mut().expect("a chip table with a point");
                    te.prep(k);
                    let sa = local >> k;
                    let (w, q) = range_sums(&te.z[..te.h - k as usize], sa, sa + cnt);
                    let a = &mut acc[tab];
                    if a.is_empty() {
                        *a = vec![FEE::zero(); total_acc];
                    }
                    let pid = piece_base[tid] + chip_base[tid][c];
                    let slot = &mut a[piece_off[pid]..piece_off[pid] + 1 + s0.len()];
                    slot[0] += w.clone();
                    let step = (n - i) as i128;
                    for (x, (s0x, dx)) in s0.iter().zip(&d).enumerate() {
                        let sn = fe_i(s0x + step * dx);
                        slot[1 + x] += sn * &w + dfe[x].clone() * &q;
                    }
                    if let Some(list) = col.abs.get(&(c, 0)) {
                        let low = te.low(k);
                        let sum = sums
                            .entry(tab)
                            .or_insert_with(|| vec![FEE::zero(); col.width[c]]);
                        for &(jl, cl, idx) in list {
                            let v = FE::from(lvals[lpid as usize][idx]);
                            sum[cl] += v * &(&w * &low[jl]);
                        }
                    }
                    n += cnt;
                }
            }
            for h in &mut handled[i..j] {
                *h = true;
            }
            stamps.seq_loops += 1;
            stamps.seq_instances += j - i;
            i = j;
        }
        stamps.seq = t_seq.elapsed().as_secs_f64();
        // A mutant for the PoC's refusal check: one instance's slots left out.
        let dropped = std::env::var_os("POCA_MUTANT_DROP")
            .and_then(|_| (0..rt.sinst.len()).find(|&i| !handled[i]));
        for te in teq.iter_mut().flatten() {
            for k in 0..=te.l as u32 {
                te.prep(k);
            }
        }
        let teq_r = &teq;
        let work: Vec<usize> = (0..rt.sinst.len())
            .filter(|&i| !handled[i] && Some(i) != dropped)
            .collect();
        let chunk = work.len().div_ceil(threads * 4).max(1);
        type Part = (Vec<Vec<FEE>>, HashMap<usize, Vec<FEE>>, usize);
        let parts: Vec<Part> = {
            use rayon::prelude::*;
            pool.install(|| {
                work.par_chunks(chunk)
                    .map(|ids| {
                        let mut acc: Vec<Vec<FEE>> = vec![Vec::new(); ntab];
                        let mut sums: HashMap<usize, Vec<FEE>> = HashMap::new();
                        let mut last_tab = [usize::MAX; NUM_CHIPS];
                        let mut s: Vec<FE> = Vec::with_capacity(stride);
                        let mut n = 0usize;
                        for &ii in ids {
                            let inst = &rt.sinst[ii];
                            let (first, pad) = firsts[ii];
                            let lp = &rt.loops[inst.lp as usize];
                            let tid = lp.tmpl as usize;
                            let tm = &rt.templates[tid];
                            let col = cols[tid].as_ref().unwrap();
                            s.clear();
                            s.push(FE::from(inst.fb) - &refs);
                            s.extend(inst.bases.iter().map(|&b| FE::from(b) - &refs));
                            s.push(FE::from(pad) - &refs);
                            s.push(FE::from(first[chip::B3L] as u64));
                            for c in 0..NUM_CHIPS {
                                if tm.padded[c] == 0 {
                                    continue;
                                }
                                let k = tm.k[c];
                                for u in 0..(tm.padded[c] >> k) {
                                    let row = first[c] + (u << k);
                                    let lt = last_tab[c];
                                    let hit = (lt != usize::MAX)
                                        .then(|| match frame.tables[lt].source {
                                            TableSource::Chip { from, real, .. }
                                                if (from..from + real).contains(&row) =>
                                            {
                                                Some((lt, row - from))
                                            }
                                            _ => None,
                                        })
                                        .flatten();
                                    let (tab, local) = match hit {
                                        Some(x) => x,
                                        None => {
                                            let x = locate(c, row);
                                            last_tab[c] = x.0;
                                            x
                                        }
                                    };
                                    let te = teq_r[tab].as_ref().expect("a chip table with a point");
                                    let e = te.high(k, local >> k);
                                    n += 1;
                                    let a = &mut acc[tab];
                                    if a.is_empty() {
                                        *a = vec![FEE::zero(); total_acc];
                                    }
                                    let pid = piece_base[tid] + chip_base[tid][c] + u;
                                    let slot = &mut a[piece_off[pid]..piece_off[pid] + 1 + s.len()];
                                    slot[0] += e.clone();
                                    for (x, si) in slot[1..].iter_mut().zip(&s) {
                                        *x += si.clone() * &e;
                                    }
                                    if let Some(list) = col.abs.get(&(c, u)) {
                                        let low = te.low(k);
                                        let sum = sums
                                            .entry(tab)
                                            .or_insert_with(|| vec![FEE::zero(); col.width[c]]);
                                        for &(j, cl, idx) in list {
                                            let v = FE::from(lvals[inst.lp as usize][idx]);
                                            sum[cl] += v * &(&e * &low[j]);
                                        }
                                    }
                                }
                            }
                        }
                        (acc, sums, n)
                    })
                    .collect()
            })
        };
        for (pacc, psums, n) in parts {
            stamps.slot_count += n;
            for (tab, a) in pacc.into_iter().enumerate() {
                if a.is_empty() {
                    continue;
                }
                if acc[tab].is_empty() {
                    acc[tab] = a;
                } else {
                    for (x, y) in acc[tab].iter_mut().zip(&a) {
                        *x += y.clone();
                    }
                }
            }
            for (tab, v) in psums {
                let sum = sums.entry(tab).or_insert_with(|| vec![FEE::zero(); v.len()]);
                for (x, y) in sum.iter_mut().zip(&v) {
                    *x += y.clone();
                }
            }
        }
        stamps.slots = t.elapsed().as_secs_f64();
        // Each piece's columns at its table's low point.
        let t = std::time::Instant::now();
        for (tab, a) in acc.iter().enumerate() {
            if a.is_empty() {
                continue;
            }
            for (tid, tm) in rt.templates.iter().enumerate() {
                let Some(col) = cols[tid].as_ref() else { continue };
                for c in 0..NUM_CHIPS {
                    let k = tm.k[c];
                    for u in 0..(tm.padded[c] >> k) {
                        let pid = piece_base[tid] + chip_base[tid][c] + u;
                        let slot = &a[piece_off[pid]..piece_off[pid + 1]];
                        if slot[0] == FEE::zero() {
                            continue;
                        }
                        stamps.pieces += 1;
                        let w = &slot[0];
                        let sv = &slot[1..];
                        let te = teq[tab].as_ref().unwrap();
                        let low = te.low(k);
                        let width = col.width[c];
                        let sum = sums
                            .entry(tab)
                            .or_insert_with(|| vec![FEE::zero(); width]);
                        let mut tmp = vec![FEE::zero(); width];
                        let base = (u << k) * width;
                        for (j, lw) in low.iter().enumerate() {
                            let row = &col.t0[c][base + j * width..base + (j + 1) * width];
                            for (x, v) in tmp.iter_mut().zip(row) {
                                if *v != FE::zero() {
                                    *x += v.clone() * lw;
                                }
                            }
                        }
                        for (x, y) in sum.iter_mut().zip(&tmp) {
                            *x += w * y;
                        }
                        if let Some(list) = col.comps.get(&(c, u)) {
                            for &(j, cl, comp, ref coef) in list {
                                sum[cl] += coef.clone() * &(&sv[comp] * &low[j]);
                            }
                        }
                    }
                }
            }
        }
        stamps.contract = t.elapsed().as_secs_f64();
        // Reads of instances' cells from outside them.
        let t = std::time::Instant::now();
        for (inst, &(first, _)) in rt.sinst.iter().zip(&firsts) {
            let lp = &rt.loops[inst.lp as usize];
            let tm = &rt.templates[lp.tmpl as usize];
            let col = cols[lp.tmpl as usize].as_ref().unwrap();
            let cells = &reads[inst.fb as usize..(inst.fb + tm.frame_len) as usize];
            for (off, &n) in cells.iter().enumerate() {
                let expect = col.expect[off];
                if n == expect {
                    continue;
                }
                let &(c, line, cl) = col
                    .writer
                    .get(&(off as u64))
                    .ok_or("a frame cell with no writer")?;
                let (tab, local) = locate(c, first[c] + line);
                let w = frame.weights[tab].as_ref().unwrap().weight(local);
                let sum = sums.get_mut(&tab).unwrap();
                sum[cl] += (FE::from(n) - FE::from(expect)) * &w;
            }
        }
        stamps.extras = t.elapsed().as_secs_f64();
        Ok(sums)
    }
}
