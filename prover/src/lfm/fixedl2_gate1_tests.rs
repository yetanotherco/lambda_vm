//! Fixed-L2 gate 1 probe (measure only, CPU): can the ordinary level-1
//! program's parts be expressed as reusable fragments placed at offsets?
//!
//! Emits the ordinary closed level-1 program part by part on one builder (the
//! oracle's stream, [`super::levels`]'s `level1_on_one_builder`), seals each
//! part, and compares every pair of parts of the same table composition after
//! relocating the part's own addresses to offsets from its first address.
//! Reads below the part are kept absolute when they fall in the front, and
//! counted as cross-part imports otherwise. Env: `FL2_ELF`, `FL2_FILES`
//! (colon list of published levels files). `FL2` lines.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};

use crate::block_whir::{BlockFormat, OwnedBlockStatement};

use super::compiler::{NUM_CHIPS, chip_rows_of};
use super::instr::Instr;
use super::merkle_cap::CapMux;
use super::pieces::SealedPiece;
use super::whir_block::{ClosedPart, PartsOf, WhirBlockPlan};

const CHIP_NAMES: [&str; NUM_CHIPS] = [
    "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX", "CAP",
    "CAP_READ", "B2L",
];

fn chip_name(c: usize) -> &'static str {
    CHIP_NAMES[c]
}

fn statements() -> Vec<(String, OwnedBlockStatement)> {
    let files = std::env::var("FL2_FILES").expect("FL2_FILES");
    files
        .split(':')
        .map(|path| {
            let bytes = std::fs::read(path).expect("file");
            let st = super::levels_file::statement_of_any_version(&bytes).expect("statement");
            (path.rsplit('/').next().unwrap_or(path).to_string(), st)
        })
        .collect()
}

/// One sealed part with its label.
struct Part {
    label: String,
    piece: SealedPiece,
}

/// Rewrite every `Addr(n)` of `text`: the part's own addresses as offsets
/// (`L`), reads below it as import symbols numbered by first use in the part
/// (`F` for the front, `X` for an earlier part), or as absolute addresses
/// when `absolute`.
fn reloc(
    text: &str,
    first: u64,
    front_end: u64,
    imports: &mut HashMap<u64, usize>,
    absolute: bool,
    consts: &HashMap<u64, u64>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("Addr(") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 5..];
        let j = after.find(')').expect("Addr(...)");
        let n: u64 = after[..j].parse().expect("addr");
        if let Some(v) = consts.get(&n).filter(|_| !absolute) {
            if LOOSE.with(std::cell::Cell::get) {
                // Constants as per-instance parameters: numbered by first use.
                let k = LOOSE_SLOTS.with_borrow_mut(|m| {
                    let k = m.len();
                    *m.entry(*v).or_insert(k)
                });
                out.push_str(&format!("P({k})"));
            } else {
                out.push_str(&format!("C({v:x})"));
            }
        } else if n >= first {
            // Rank among the part's non-constant addresses.
            let own_consts = LOCAL_CONSTS.with_borrow(|v| v.partition_point(|&c| c < n));
            out.push_str(&format!("L({})", n - first - own_consts as u64));
        } else if absolute {
            out.push_str(&format!("A({n})"));
        } else {
            let k = imports.len();
            let k = *imports.entry(n).or_insert(k);
            let _ = front_end;
            out.push_str(&format!("I({k})"));
        }
        rest = &after[j + 1..];
    }
    out.push_str(rest);
    out
}

/// A part's rows normalized: strict (imports absolute), symbolic (imports
/// as first-use symbols; hint indices relative to the part's first hint in
/// that arena; cap tags relative), and each row's chip and text.
struct Norm {
    strict: Vec<u64>,
    symbolic: Vec<u64>,
    /// Constants also as first-use parameters.
    loose: Vec<u64>,
    chips: Vec<usize>,
    imports_front: usize,
    imports_parts: usize,
    /// The part's own constant rows (left out of the rows: a pool's).
    const_rows: usize,
    /// Each kept row's index among the part's instructions.
    rows: Vec<usize>,
}

fn normalize(p: &SealedPiece, front_end: u64, consts: &HashMap<u64, u64>) -> Norm {
    set_local_consts(p);
    let cap0 = p.instrs.iter().find_map(|i| match i {
        Instr::CapTable(t) => Some(t.tag),
        _ => None,
    });
    let mut hint0: HashMap<u32, u32> = HashMap::new();
    for i in &p.instrs {
        if let Instr::Hint { arena, index, .. } = i {
            hint0.entry(*arena).or_insert(*index);
        }
    }
    let mut imports = HashMap::new();
    let mut loose_imports = HashMap::new();
    LOOSE_SLOTS.with_borrow_mut(HashMap::clear);
    let mut n = Norm {
        loose: Vec::with_capacity(p.instrs.len()),
        strict: Vec::with_capacity(p.instrs.len()),
        symbolic: Vec::with_capacity(p.instrs.len()),
        chips: Vec::with_capacity(p.instrs.len()),
        imports_front: 0,
        imports_parts: 0,
        const_rows: 0,
        rows: Vec::new(),
    };
    for (row, i) in p.instrs.iter().enumerate() {
        if matches!(i, Instr::Const { .. }) {
            n.const_rows += 1;
            continue;
        }
        n.rows.push(row);
        let raw = format!("{i:?}");
        let mut rel = i.clone();
        match &mut rel {
            Instr::Hint { arena, index, .. } => *index -= hint0[arena],
            Instr::CapTable(t) => t.tag -= cap0.unwrap_or(0),
            _ => {}
        }
        let rel = format!("{rel:?}");
        let strict = reloc(
            &raw,
            p.first_addr,
            front_end,
            &mut HashMap::new(),
            true,
            consts,
        );
        let symbolic = reloc(&rel, p.first_addr, front_end, &mut imports, false, consts);
        n.strict.push(h(&strict));
        LOOSE.with(|c| c.set(true));
        let loose = reloc(
            &rel,
            p.first_addr,
            front_end,
            &mut loose_imports,
            false,
            consts,
        );
        LOOSE.with(|c| c.set(false));
        n.loose.push(h(&loose));
        n.symbolic.push(h(&symbolic));
        n.chips.push(chip_rows_of(i).0);
    }
    n.imports_front = imports.keys().filter(|&&a| a < front_end).count();
    n.imports_parts = imports.len() - n.imports_front;
    n
}

thread_local! {
    static LOOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LOOSE_SLOTS: std::cell::RefCell<HashMap<u64, usize>> =
        std::cell::RefCell::new(HashMap::new());
    /// The current part's own constant addresses, sorted.
    static LOCAL_CONSTS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn set_local_consts(p: &SealedPiece) {
    let mut v: Vec<u64> = p
        .instrs
        .iter()
        .filter_map(|i| match i {
            Instr::Const { out, .. } => Some(out.0),
            _ => None,
        })
        .collect();
    v.sort_unstable();
    LOCAL_CONSTS.with_borrow_mut(|l| *l = v);
}

/// A part's read counts by its own non-constant address.
fn reads_without_consts(p: &SealedPiece, reads: &[u64]) -> Vec<u64> {
    let consts: std::collections::HashSet<u64> = p
        .instrs
        .iter()
        .filter_map(|i| match i {
            Instr::Const { out, .. } => Some(out.0 - p.first_addr),
            _ => None,
        })
        .collect();
    reads
        .iter()
        .enumerate()
        .filter(|(k, _)| !consts.contains(&(*k as u64)))
        .map(|(_, &c)| c)
        .collect()
}

fn h(s: &str) -> u64 {
    let mut x = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut x);
    x.finish()
}

fn variant(instr: &Instr) -> &'static str {
    chip_name(chip_rows_of(instr).0)
}

fn group_label(plan: &WhirBlockPlan, st: &OwnedBlockStatement, g: usize) -> String {
    let names = plan.table_names();
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for &t in &st.groups[g] {
        let t = t as usize;
        let name = names[t].split('[').next().unwrap_or(&names[t]);
        *kinds
            .entry(format!("{name}@{}", st.table_num_vars[t]))
            .or_default() += 1;
    }
    kinds
        .iter()
        .map(|(k, n)| {
            if *n > 1 {
                format!("{n}x{k}")
            } else {
                k.clone()
            }
        })
        .collect::<Vec<_>>()
        .join("+")
}

fn emit(plan: &WhirBlockPlan, st: &OwnedBlockStatement) -> (Vec<Part>, u64) {
    let groups: Vec<usize> = plan.partition().leaf(0).to_vec();
    let mut b = plan.closed_block_builder();
    let mut parts = Vec::new();
    let mut k = 0usize;
    plan.emit_parts(PartsOf::Closed, &mut b, |b, part| {
        let label = match part {
            ClosedPart::Front => "FRONT".to_string(),
            ClosedPart::Group { .. } => {
                let g = groups[k];
                k += 1;
                format!("G{g}:{}", group_label(plan, st, g))
            }
            ClosedPart::Tail => "TAIL".to_string(),
        };
        parts.push(Part {
            label,
            piece: b.seal(),
        });
        Ok(())
    })
    .expect("emit");
    (parts, b.next_addr())
}

struct Inst {
    block: String,
    part: usize,
    norm: Norm,
    reads: Vec<u64>,
    piece: SealedPiece,
    front_end: u64,
    consts: std::sync::Arc<HashMap<u64, u64>>,
}

/// Row `row`'s symbolic text in `inst` (imports numbered as the normalizer
/// numbers them).
fn row_text(inst: &Inst, row: usize) -> String {
    let p = &inst.piece;
    set_local_consts(p);
    let mut imports = HashMap::new();
    let cap0 = p.instrs.iter().find_map(|i| match i {
        Instr::CapTable(t) => Some(t.tag),
        _ => None,
    });
    let mut hint0: HashMap<u32, u32> = HashMap::new();
    for i in &p.instrs {
        if let Instr::Hint { arena, index, .. } = i {
            hint0.entry(*arena).or_insert(*index);
        }
    }
    let mut out = String::new();
    for i in p.instrs[..=inst.norm.rows[row]]
        .iter()
        .filter(|i| !matches!(i, Instr::Const { .. }))
    {
        let mut rel = i.clone();
        match &mut rel {
            Instr::Hint { arena, index, .. } => *index -= hint0[arena],
            Instr::CapTable(t) => t.tag -= cap0.unwrap_or(0),
            _ => {}
        }
        out = reloc(
            &format!("{rel:?}"),
            p.first_addr,
            inst.front_end,
            &mut imports,
            false,
            &inst.consts,
        );
    }
    out
}

fn chips_fmt(v: &[usize; NUM_CHIPS]) -> String {
    (0..NUM_CHIPS)
        .filter(|&c| v[c] > 0)
        .map(|c| format!("{}={}", chip_name(c), v[c]))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
#[ignore = "probe: needs FL2_ELF + FL2_FILES (CPU)"]
fn fixedl2_gate1_fragment_reuse() {
    let elf = std::fs::read(std::env::var("FL2_ELF").expect("FL2_ELF")).expect("elf");
    let examples: usize = std::env::var("FL2_EXAMPLES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let format = BlockFormat::DEFAULT;
    let mut catalog: BTreeMap<String, Vec<Inst>> = BTreeMap::new();
    for (name, st) in statements() {
        let t0 = std::time::Instant::now();
        let plan = super::levels::verifier_level_plan(&elf, &format, st.view(), CapMux::Packed)
            .expect("plan");
        let (mut parts, num_addrs) = emit(&plan, &st);
        let compiled = std::env::var("FL2_COMPILED").is_ok_and(|v| v == "1");
        if compiled {
            // The compiled program (multiplicities backfilled, the select
            // pass applied): one instruction per emitted one, in order.
            let t = std::time::Instant::now();
            let program = plan.closed_block_program().expect("compiled program");
            let total: usize = parts.iter().map(|p| p.piece.instrs.len()).sum();
            assert_eq!(program.instrs.len(), total, "compiled instruction count");
            let mut at = 0usize;
            for p in &mut parts {
                let n = p.piece.instrs.len();
                p.piece.instrs = program.instrs[at..at + n].to_vec();
                at += n;
            }
            for c in 0..NUM_CHIPS {
                let g = &program.groups.as_array()[c];
                println!(
                    "FL2 {name} compiled chip {}: width {} real rows {} padded {}",
                    chip_name(c),
                    g.width,
                    g.real_rows,
                    g.padded_rows
                );
            }
            println!("FL2 {name} compiled in {:.2}s", t.elapsed().as_secs_f64());
        }
        let front_end = parts[0].piece.end_addr;
        let consts: std::sync::Arc<HashMap<u64, u64>> = std::sync::Arc::new(
            parts
                .iter()
                .flat_map(|p| p.piece.instrs.iter())
                .filter_map(|i| match i {
                    Instr::Const { out, value, .. } => Some((out.0, h(&format!("{value:?}")))),
                    _ => None,
                })
                .collect(),
        );
        let mut rows_total = [0usize; NUM_CHIPS];
        println!(
            "FL2 {name}: {} groups, {} parts, {num_addrs} addresses, plan+emit {:.2}s",
            plan.num_groups(),
            parts.len(),
            t0.elapsed().as_secs_f64()
        );
        for (pi, p) in parts.iter().enumerate() {
            let mut rows = [0usize; NUM_CHIPS];
            for i in &p.piece.instrs {
                let (c, n) = chip_rows_of(i);
                rows[c] += n;
                rows_total[c] += n;
            }
            let norm = normalize(&p.piece, front_end, &consts);
            println!(
                "FL2 {name} part {pi} {}: addrs [{}, {}) rows {} [{}] · imports: {} front cells, \
                 {} earlier-part cells, {} own constant rows",
                p.label,
                p.piece.first_addr,
                p.piece.end_addr,
                rows.iter().sum::<usize>(),
                chips_fmt(&rows),
                norm.imports_front,
                norm.imports_parts,
                norm.const_rows,
            );
            let key = p
                .label
                .split_once(':')
                .map_or(p.label.clone(), |(_, l)| l.to_string());
            catalog.entry(key).or_default().push(Inst {
                block: name.clone(),
                part: pi,
                norm,
                reads: reads_without_consts(&p.piece, &p.piece.reads),
                piece: p.piece.clone(),
                front_end,
                consts: consts.clone(),
            });
        }
        println!("FL2 {name} chip rows: {}", chips_fmt(&rows_total));
    }
    for (label, list) in &catalog {
        // Classes of equal symbolic rows; the largest is the reference.
        let mut classes: Vec<Vec<usize>> = Vec::new();
        for (k, inst) in list.iter().enumerate() {
            match classes
                .iter_mut()
                .find(|c| list[c[0]].norm.symbolic == inst.norm.symbolic)
            {
                Some(c) => c.push(k),
                None => classes.push(vec![k]),
            }
        }
        classes.sort_by_key(|c| std::cmp::Reverse(c.len()));
        let mut loose: Vec<Vec<usize>> = Vec::new();
        for (k, inst) in list.iter().enumerate() {
            match loose
                .iter_mut()
                .find(|c| list[c[0]].norm.loose == inst.norm.loose)
            {
                Some(c) => c.push(k),
                None => loose.push(vec![k]),
            }
        }
        let params = |k: usize| {
            LOOSE_SLOTS.with_borrow(|_| ());
            list[k].norm.loose.len()
        };
        let _ = params;
        let short: String = label.chars().take(120).collect();
        let name_of = |k: usize| {
            let i = &list[k];
            format!("{}#{}", &i.block[6..14.min(i.block.len())], i.part)
        };
        println!(
            "FL2 REUSE [{short}]: {} instances, {} distinct fragments (pool constants and \
             import slots symbolic): {}",
            list.len(),
            classes.len(),
            classes
                .iter()
                .map(|c| format!(
                    "{{{} rows, {} import slots, {} own consts: {}}}",
                    list[c[0]].norm.symbolic.len(),
                    list[c[0]].norm.imports_front + list[c[0]].norm.imports_parts,
                    list[c[0]].norm.const_rows,
                    c.iter().map(|&k| name_of(k)).collect::<Vec<_>>().join(",")
                ))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!(
            "FL2 LOOSE [{short}]: {} distinct fragments with constants as parameters: {}",
            loose.len(),
            loose
                .iter()
                .map(|c| format!(
                    "{{{} rows: {}}}",
                    list[c[0]].norm.loose.len(),
                    c.iter().map(|&k| name_of(k)).collect::<Vec<_>>().join(",")
                ))
                .collect::<Vec<_>>()
                .join(" ")
        );
        for (ci, c) in classes.iter().enumerate().skip(1) {
            let inst = &list[c[0]];
            // The reference: the first earlier class of the same length, else the largest.
            let rc = classes[..ci]
                .iter()
                .find(|d| list[d[0]].norm.symbolic.len() == inst.norm.symbolic.len())
                .unwrap_or(&classes[0]);
            let r = &list[rc[0]];
            let tag = name_of(c[0]);
            let (a, b) = (&r.norm.symbolic, &inst.norm.symbolic);
            // Common prefix and suffix, then what is left in the middle.
            let pre = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
            let suf = a[pre..]
                .iter()
                .rev()
                .zip(b[pre..].iter().rev())
                .take_while(|(x, y)| x == y)
                .count();
            let (mid_a, mid_b) = (a.len() - pre - suf, b.len() - pre - suf);
            let mut pos = [0usize; NUM_CHIPS];
            if a.len() == b.len() {
                for row in 0..a.len() {
                    if a[row] != b[row] {
                        pos[r.norm.chips[row]] += 1;
                    }
                }
            }
            let reads_diff = inst
                .reads
                .iter()
                .zip(r.reads.iter())
                .filter(|(x, y)| x != y)
                .count();
            println!(
                "FL2 DIFF [{short}] {tag} vs {}: rows {} vs {} · common prefix {pre} suffix {suf} \
                 · middle {mid_a} vs {mid_b} rows · positional mismatches {} [{}] · own-read \
                 counts differ at {reads_diff} of {} cells",
                name_of(rc[0]),
                b.len(),
                a.len(),
                pos.iter().sum::<usize>(),
                chips_fmt(&pos),
                r.reads.len()
            );
            let mut shown = 0;
            for row in pre..(pre + mid_a.max(mid_b)).min(a.len()).min(b.len()) {
                if a[row] != b[row] && shown < examples {
                    shown += 1;
                    println!(
                        "FL2 EX [{short}] row {row}:\n   ref {}\n   got {}",
                        row_text(r, row).chars().take(300).collect::<String>(),
                        row_text(inst, row).chars().take(300).collect::<String>()
                    );
                }
            }
        }
    }
    // One-off parts against the reused fragments: the longest common prefix
    // and suffix of rows (constants as parameters) with each reference.
    let refs: Vec<(&String, &Inst)> = catalog
        .iter()
        .filter(|(_, l)| l.len() > 1)
        .flat_map(|(label, l)| l.iter().map(move |i| (label, i)))
        .collect();
    let mut tot = (0usize, 0usize);
    for (label, list) in &catalog {
        if list.len() > 1 || label == "FRONT" || label == "TAIL" {
            continue;
        }
        let inst = &list[0];
        let b = &inst.norm.loose;
        let (mut best_pre, mut best_suf) = ((0usize, String::new()), (0usize, String::new()));
        for (rl, r) in &refs {
            let a = &r.norm.loose;
            let pre = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
            let suf = a
                .iter()
                .rev()
                .zip(b.iter().rev())
                .take_while(|(x, y)| x == y)
                .count();
            if pre > best_pre.0 {
                best_pre = (
                    pre,
                    format!("{}#{} {}", &r.block[6..14], r.part, &rl[..rl.len().min(30)]),
                );
            }
            if suf > best_suf.0 {
                best_suf = (
                    suf,
                    format!("{}#{} {}", &r.block[6..14], r.part, &rl[..rl.len().min(30)]),
                );
            }
        }
        let covered = (best_pre.0 + best_suf.0).min(b.len());
        tot.0 += covered;
        tot.1 += b.len();
        println!(
            "FL2 ONEOFF {}#{} ({} rows): common prefix {} with {} · common suffix {} with {} · \
             left {} rows",
            &inst.block[6..14],
            inst.part,
            b.len(),
            best_pre.0,
            best_pre.1,
            best_suf.0,
            best_suf.1,
            b.len() - covered
        );
    }
    println!(
        "FL2 ONEOFF total: {} of {} one-off rows in a common prefix or suffix",
        tot.0, tot.1
    );
    let _ = variant;
}
