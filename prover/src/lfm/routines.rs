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
