//! Route 2, step A: is a group's level-1 fragment the same program on two blocks?
//!
//! A fragment is a group's instructions as [`super::emit_leaf_group`] emits them in the closed
//! block program. Normalised so that only what a cached, relocated fragment could not absorb
//! shows: its own addresses renumbered by write order, constants by value (the builder's
//! constant pool places a constant inside or before a fragment by accident of order), its arena
//! reads relative to the group's first arena word, cap tags relative to its first, and every
//! address read from before the fragment (front cells, the claims of earlier groups) by its
//! first-read order. What is still per block after that is baked into the fragment as a
//! constant or as structure.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use super::super::instr::{Addr, B2lCv, B2lHalf, B3lBlock, B3lCv, Instr};
use super::*;

/// Every address operand of `instr`, mutably.
fn for_each_addr(instr: &mut Instr, f: &mut impl FnMut(&mut Addr)) {
    match instr {
        Instr::Const { out, .. } | Instr::Hint { out, .. } => f(out),
        Instr::BaseAlu { out, a, b, c, .. } | Instr::ExtAlu { out, a, b, c, .. } => {
            f(out);
            f(a);
            f(b);
            f(c);
        }
        Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            ..
        } => {
            f(bit);
            f(out_l);
            f(out_r);
            f(in_l);
            f(in_r);
        }
        Instr::Mux {
            bit,
            out,
            in_l,
            in_r,
            ..
        } => {
            f(bit);
            f(out);
            f(in_l);
            f(in_r);
        }
        Instr::CapTable(t) => {
            t.nodes.iter_mut().for_each(&mut *f);
            f(&mut t.handle);
        }
        Instr::CapRead {
            handle, index, out, ..
        } => {
            f(handle);
            f(index);
            f(out);
        }
        Instr::BitDec {
            input,
            bits,
            halves,
        } => {
            f(input);
            bits.iter_mut().for_each(|(a, _)| f(a));
            if let Some(h) = halves {
                h.iter_mut().for_each(|(a, _)| f(a));
            }
        }
        Instr::Pack { lanes, out, .. } => {
            lanes.iter_mut().for_each(&mut *f);
            f(out);
        }
        Instr::Unpack { input, outs, .. } => {
            f(input);
            outs.iter_mut().for_each(&mut *f);
        }
        Instr::B3l(k) => {
            if let B3lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(&mut *f);
            }
            match &mut k.block {
                B3lBlock::Lanes(w) => w.iter_mut().for_each(&mut *f),
                B3lBlock::Felts(w) => w.iter_mut().for_each(&mut *f),
            }
            k.outs.iter_mut().for_each(&mut *f);
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(&mut *f);
            }
        }
        Instr::B2l(k) => {
            if let B2lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(&mut *f);
            }
            for half in &mut k.halves {
                match half {
                    B2lHalf::Lanes(w) => w.iter_mut().for_each(&mut *f),
                    B2lHalf::Felts(w) => w.iter_mut().for_each(&mut *f),
                }
            }
            k.outs.iter_mut().for_each(&mut *f);
            if let Some((a, _)) = &mut k.tail {
                f(a);
            }
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(&mut *f);
            }
        }
        Instr::Public { addr, .. } => f(addr),
    }
}

/// The census's labels for the front and the tail (not group indices).
const FRONT_PART: usize = usize::MAX - 1;
const TAIL_PART: usize = usize::MAX;

/// Address classes of a normalised fragment, encoded in the address itself.
const INTERNAL: u64 = 1 << 62;
const CONST: u64 = 2 << 60;
const OUTSIDE: u64 = 3 << 60;

/// One fragment, normalised: its text (one line an instruction), the constants it reads by
/// value (sorted, with count), and the outside cells it reads in first-read order (absolute).
struct Normal {
    text: String,
    instrs: usize,
    outside: Vec<u64>,
    /// Each line's instruction index in the fragment (constants included).
    line_instr: Vec<usize>,
}

fn normalise(
    instrs: &[Instr],
    first_addr: u64,
    end_addr: u64,
    arena_start: u32,
    consts: &HashMap<u64, [u64; 4]>,
    const_ids: &mut BTreeMap<[u64; 4], u64>,
) -> Normal {
    let mut renumber: HashMap<u64, u64> = HashMap::new();
    let mut outside: Vec<u64> = Vec::new();
    let mut outside_at: HashMap<u64, u64> = HashMap::new();
    let mut text = String::new();
    let mut count = 0usize;
    let mut first_tag: Option<u32> = None;
    let mut line_instr = Vec::new();
    for (ix, instr) in instrs.iter().enumerate() {
        if matches!(instr, Instr::Const { .. }) {
            continue;
        }
        line_instr.push(ix);
        count += 1;
        let mut i = instr.clone();
        // Writes first, in write order, so the renumbering is canonical.
        for w in instr.writes() {
            let k = renumber.len() as u64;
            renumber.entry(w.0).or_insert(k);
        }
        if let Instr::Hint { index, .. } = &mut i {
            *index = index.wrapping_sub(arena_start);
        }
        if let Instr::CapTable(t) = &mut i {
            let first = *first_tag.get_or_insert(t.tag);
            t.tag -= first;
        }
        for_each_addr(&mut i, &mut |a: &mut Addr| {
            let x = a.0;
            a.0 = if let Some(v) = consts.get(&x) {
                let k = const_ids.len() as u64;
                CONST + *const_ids.entry(*v).or_insert(k)
            } else if (first_addr..end_addr).contains(&x) {
                INTERNAL + *renumber.get(&x).unwrap_or(&u64::MAX)
            } else {
                let k = outside.len() as u64;
                *outside_at.entry(x).or_insert_with(|| {
                    outside.push(x);
                    k
                }) + OUTSIDE
            };
        });
        let _ = writeln!(text, "{i:?}");
    }
    Normal {
        text,
        instrs: count,
        outside,
        line_instr,
    }
}

fn digest(s: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    format!("{:016x}", h.finish())
}

/// Route 2, step A (1): on each statement of `CENSUS_FILES` (the verifier's plan of its closed
/// block program), each group's fragment normalised as the module says, grouped by class; per
/// class the number of distinct fragments over all statements, the instruction and walk-time
/// share, and for the C class the first differing line between two statements' fragments.
/// Run alone (sets `ZF_R2_LEAF` when `R2_MODE` names a mode).
#[test]
// Box CPU only: it emits each statement's whole leaf, 10-11.6 GiB RSS on the laptop (12-12).
#[ignore = "route-2 step A: needs CENSUS_ELF + CENSUS_FILES; box CPU only (10+ GiB RSS)"]
fn route2_fragment_identity_census() {
    use super::super::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    if let Ok(m) = std::env::var("R2_MODE") {
        // SAFETY: the test runs alone (ignored, named filter); nothing else reads the env.
        unsafe { std::env::set_var("ZF_R2_LEAF", m) };
    }
    // class -> digest -> (count, first statement, text)
    let mut by_class: BTreeMap<char, BTreeMap<String, (usize, String, String)>> = BTreeMap::new();
    let mut instr_share: BTreeMap<char, (usize, f64)> = BTreeMap::new();
    let (mut total_instrs, mut total_walk) = (0usize, 0.0f64);
    // Constants by value, one id a value over the whole census.
    let mut const_ids: BTreeMap<[u64; 4], u64> = BTreeMap::new();
    let mut stages_of: HashMap<String, Vec<(&'static str, usize)>> = HashMap::new();
    let mut lines_of: HashMap<String, Vec<usize>> = HashMap::new();
    // `R2_FRAG_LIGHT` (the pre-card phase over the whole census, which a full run kills by memory
    // at about 50 statements on a 123 GiB box): each fragment's constants numbered on their own,
    // its digest over its text AND its constants' values in that order (equal digests = equal
    // fragments, independent of the statements before it), and texts kept only for the classes
    // `R2_DIFF` diffs.
    let light = std::env::var("R2_FRAG_LIGHT").is_ok();
    let diff_class = std::env::var("R2_DIFF").unwrap_or_else(|_| "C".into());
    // `R2_PAIR=<classes>` (lane r2e2e-25): the same-key diff. Per key (class, h, t, group position)
    // the first fragment's text is kept; the first later fragment of that key with another digest
    // is diffed against it (first differing line, its stage, differing lines by stage), once a key.
    // What whole-program equality still owes, per stage.
    let pair_class = std::env::var("R2_PAIR").unwrap_or_default();
    // `R2_PAIR_TUPLE=1`: the key is (the TUPLE's class sequence, group position) instead (h and t
    // are data inside a tuple): the exact same-tuple comparison the milestone needs.
    let pair_tuple = std::env::var("R2_PAIR_TUPLE").is_ok();
    #[allow(clippy::type_complexity)]
    let mut pair_first: BTreeMap<
        String,
        (String, String, String, Vec<usize>, Vec<(u64, [u64; 4])>),
    > = BTreeMap::new();
    let mut pair_done: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    // D13 piece 7: per tuple, every statement's whole-program raw digest.
    let mut prog_digests: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut shape_digests: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    // Every diffed key's distinct digests (the milestone counts: keys with more than one).
    let mut pair_digests: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
    // With the tuple key, a first pass reads each statement's tuple (its plan, no leaf): only
    // tuples of two or more statements keep texts (the whole-census tuple run otherwise holds every
    // fragment's text: SIGKILLed at 110 GiB, 12-13 06:59Z).
    let mut tuple_count: BTreeMap<String, usize> = BTreeMap::new();
    if pair_tuple {
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .expect("decode")
                .1
                .statement;
            let plan = verifier_plan(&elf, st.view(), &presets).expect("plan");
            let classes = crate::block_whir::slot_plan::slot_schedule(&plan.frame)
                .expect("schedule")
                .classes;
            *tuple_count.entry(classes).or_default() += 1;
        }
        println!(
            "R2PAIR tuples: {} over the census, {} with two or more statements",
            tuple_count.len(),
            tuple_count.values().filter(|&&n| n >= 2).count()
        );
    }
    for path in std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
    {
        let name = std::path::Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(path).expect("proof");
        let st = BlockLevelsFile::from_published(&bytes, None)
            .expect("decode")
            .1
            .statement;
        let plan = verifier_plan(&elf, st.view(), &presets).expect("plan");
        let schedule = crate::block_whir::slot_plan::slot_schedule(&plan.frame).expect("schedule");
        let groups: Vec<usize> = plan.partition.leaf(0).to_vec();
        let mut b = plan.closed_block_builder();
        // After each part: instructions emitted, next address, the time.
        let mut marks: Vec<(usize, u64, f64)> = Vec::new();
        let t0 = std::time::Instant::now();
        marks.push((0, 0, 0.0));
        let _ = super::stage_marks::take();
        plan.emit_closed_block_parts(&mut b, |b, _| {
            marks.push((b.emitted(), b.next_addr(), t0.elapsed().as_secs_f64()));
            Ok(())
        })
        .expect("emitted");
        let stages = super::stage_marks::take();
        let instrs = b.instrs();
        // D13 piece 7 (lane r2e2e-26): the WHOLE program's raw digest (every instruction as emitted,
        // constants' values included, and the arena schema): one program per tuple is equal raw
        // digests, no normalisation.
        {
            use std::fmt::Write as _;
            use std::hash::Hasher;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let mut line = String::new();
            for i in instrs {
                line.clear();
                let _ = write!(line, "{i:?}");
                h.write(line.as_bytes());
                h.write_u8(b'\n');
            }
            h.write(format!("{:?}", b.arena_schema()).as_bytes());
            let d = format!("{:016x}", h.finish());
            println!(
                "R2PROG {name} tuple {} instrs {} digest {d}",
                schedule.classes,
                instrs.len()
            );
            prog_digests
                .entry(schedule.classes.clone())
                .or_default()
                .push((name.clone(), d));
        }
        // Closing chain piece 0 (`R2_SHAPE=1`): level 1's shape under the fixed chain's levers
        // (table heights and group sizes): the distinct shapes are path M's level-2 classes.
        if std::env::var("R2_SHAPE").is_ok_and(|v| v == "1") {
            use std::hash::Hasher;
            let (vars, sizes) = crate::lfm::levels::fixed_level1_shape(&plan).expect("shape");
            let mut h = std::collections::hash_map::DefaultHasher::new();
            h.write(format!("{vars:?} {sizes:?}").as_bytes());
            let d = format!("{:016x}", h.finish());
            let rows: u64 = vars.iter().map(|&v| 1u64 << v).sum();
            println!(
                "R2SHAPE {name} tuple {} level1 shape {d} tables {} groups {} rows {rows}",
                schedule.classes,
                vars.len(),
                sizes.len()
            );
            shape_digests
                .entry(d)
                .or_default()
                .push((name.clone(), schedule.classes.clone()));
        }
        let consts: HashMap<u64, [u64; 4]> = instrs
            .iter()
            .filter_map(|i| match i {
                Instr::Const { out, value, .. } => Some((
                    out.0,
                    core::array::from_fn(|k| {
                        <GoldilocksField as math::field::traits::IsPrimeField>::canonical(
                            value[k].value(),
                        )
                    }),
                )),
                _ => None,
            })
            .collect();
        // The group's arena starts: the program's own marks.
        let (_, arena_ends, _) = plan
            .closed_block_program_marked_timed(false)
            .expect("marked");
        total_instrs += instrs.len();
        total_walk += marks.last().map(|m| m.2).unwrap_or(0.0);
        // marks[1] is after the front; group k spans marks[k + 1] .. marks[k + 2]; the tail
        // marks[G + 1] .. marks[G + 2]. Lane r2e2e-26 (D13 piece 4): the FRONT and the TAIL are
        // fragments too (classes `S` and `T`, printed as "part", outside the `g N class` lines a
        // SAME_AS comparison reads), keyed by the tuple under `R2_PAIR_TUPLE`.
        let mut c_seen = 0usize;
        let ng = groups.len();
        let mut parts: Vec<(usize, Option<usize>)> = vec![(FRONT_PART, None)];
        parts.extend(groups.iter().enumerate().map(|(k, &g)| (g, Some(k))));
        if marks.len() == ng + 3 {
            parts.push((TAIL_PART, None));
        }
        for (g, k) in parts {
            let class = match (g, k) {
                (FRONT_PART, None) => 'S',
                (TAIL_PART, None) => 'T',
                _ => schedule.classes.chars().nth(g).unwrap_or('?'),
            };
            let (slice, arena_start) = match (g, k) {
                (_, Some(k)) => (k + 1, arena_ends[k]),
                (FRONT_PART, None) => (0, 0),
                _ => (ng + 1, arena_ends.get(ng).copied().unwrap_or(0)),
            };
            let (i0, a0, t_start) = marks[slice];
            let (i1, a1, t_end) = marks[slice + 1];
            let mut own_ids: BTreeMap<[u64; 4], u64> = BTreeMap::new();
            let n = normalise(
                &instrs[i0..i1],
                a0,
                a1,
                arena_start,
                &consts,
                if light { &mut own_ids } else { &mut const_ids },
            );
            let e = instr_share.entry(class).or_default();
            e.0 += i1 - i0;
            e.1 += t_end - t_start;
            let mut values: Vec<(u64, [u64; 4])> =
                own_ids.iter().map(|(v, &id)| (id, *v)).collect();
            values.sort_unstable();
            let d = if light {
                digest(&format!("{}|{values:?}", digest(&n.text)))
            } else {
                digest(&n.text)
            };
            let keep = !light || diff_class.contains(class);
            if k.is_some() {
                println!(
                    "R2FRAG {name} g {g} class {class} instrs {} (no consts {}) outside reads {} digest {d}",
                    i1 - i0,
                    n.instrs,
                    n.outside.len()
                );
            } else {
                println!(
                    "R2FRAG {name} part {} class {class} instrs {} (no consts {}) outside reads {} consts {} digest {d}",
                    if class == 'S' { "front" } else { "tail" },
                    i1 - i0,
                    n.instrs,
                    n.outside.len(),
                    values.len()
                );
            }
            if class == 'C' {
                c_seen += 1;
            }
            // This group's stages, relative to its first instruction: the marks emitted inside
            // the group's instruction range (their count differs by group: a bounded chain adds
            // its own).
            let st: Vec<(&'static str, usize)> = stages
                .iter()
                .filter(|&&(_, at)| at > i0 && at <= i1)
                .map(|&(s, at)| (s, at - i0))
                .collect();
            stages_of.insert(format!("{name} g {g}"), st.clone());
            let shared_tuple =
                !pair_tuple || tuple_count.get(&schedule.classes).is_some_and(|&n| n >= 2);
            if pair_class.contains(class) && shared_tuple {
                let key = if k.is_none() {
                    format!(
                        "tuple {} {}",
                        schedule.classes,
                        if class == 'S' { "front" } else { "tail" }
                    )
                } else if pair_tuple {
                    format!("tuple {} g {g}", schedule.classes)
                } else {
                    let layout = &plan.frame.stack_layouts[g];
                    format!(
                        "{class} h {} t {} g {g}",
                        layout.n_stack(),
                        layout.num_polys()
                    )
                };
                pair_digests
                    .entry(key.clone())
                    .or_default()
                    .insert(d.clone());
                match pair_first.get(&key) {
                    None => {
                        pair_first.insert(
                            key,
                            (
                                d.clone(),
                                format!("{name} g {g}"),
                                n.text.clone(),
                                n.line_instr.clone(),
                                values.clone(),
                            ),
                        );
                    }
                    Some((d0, name0, text0, li0, v0)) if *d0 != d && !pair_done.contains(&key) => {
                        pair_done.insert(key.clone());
                        let (d0, name0, text0, li0, v0) = (
                            d0.clone(),
                            name0.clone(),
                            text0.clone(),
                            li0.clone(),
                            v0.clone(),
                        );
                        let (d0, name0, text0, li0, v0) = (&d0, &name0, &text0, &li0, &v0);
                        let _ = d0;
                        let (la, lb): (Vec<&str>, Vec<&str>) =
                            (text0.lines().collect(), n.text.lines().collect());
                        let differing = la.iter().zip(&lb).filter(|(x, y)| x != y).count();
                        let first = la.iter().zip(&lb).position(|(x, y)| x != y);
                        let st0 = stages_of.get(name0).cloned().unwrap_or_default();
                        let stage_at = |line: usize| {
                            st0.iter()
                                .find(|(_, end)| li0.get(line).is_some_and(|i| i < end))
                                .map_or("tail", |(s, _)| *s)
                        };
                        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
                        for (j, _) in la.iter().zip(&lb).enumerate().filter(|(_, (x, y))| x != y) {
                            *by.entry(stage_at(j)).or_default() += 1;
                        }
                        println!(
                            "R2PAIR class {class} key {key}: {name0} vs {name}: lines {} / {}, differing {differing}, first at {first:?} in stage {:?} | by stage {by:?} | stages {st0:?} / {st:?}",
                            la.len(),
                            lb.len(),
                            first.map(stage_at)
                        );
                        if let Some(i) = first {
                            for j in i..(i + 3).min(la.len()).min(lb.len()) {
                                println!("R2PAIR   A {}", la[j]);
                                println!("R2PAIR   B {}", lb[j]);
                            }
                        }
                        // Equal texts: the constants' values differ (light mode numbers them a
                        // fragment): the first few that differ, by local id.
                        let dc: Vec<String> = v0
                            .iter()
                            .zip(&values)
                            .filter(|(x, y)| x != y)
                            .take(4)
                            .map(|(x, y)| format!("{x:?} vs {y:?}"))
                            .collect();
                        println!(
                            "R2PAIR   constants {} / {}, differing (first 4): {dc:?}",
                            v0.len(),
                            values.len()
                        );
                        // Diffed once: free the kept text.
                        if let Some(e) = pair_first.get_mut(&key) {
                            e.2 = String::new();
                            e.3 = Vec::new();
                        }
                    }
                    Some(_) => {}
                }
            }
            let entry = by_class.entry(class).or_default().entry(d).or_insert((
                0,
                format!("{name} g {g}"),
                if keep { n.text } else { String::new() },
            ));
            if keep {
                lines_of.insert(format!("{name} g {g}"), n.line_instr);
            }
            entry.0 += 1;
        }
        println!("R2FRAG {name}: {c_seen} C groups of {}", groups.len());
    }
    if !shape_digests.is_empty() {
        let tuples: std::collections::BTreeSet<&String> =
            shape_digests.values().flatten().map(|(_, t)| t).collect();
        println!(
            "R2SHAPE summary: {} distinct level-1 shapes over {} tuples",
            shape_digests.len(),
            tuples.len()
        );
        for (d, v) in &shape_digests {
            let t: std::collections::BTreeSet<&String> = v.iter().map(|(_, t)| t).collect();
            println!("R2SHAPE class {d}: {} statements, tuples {t:?}", v.len());
        }
    }
    {
        let shared: Vec<_> = prog_digests.iter().filter(|(_, v)| v.len() >= 2).collect();
        let multi: Vec<_> = shared
            .iter()
            .filter(|(_, v)| {
                v.iter()
                    .map(|(_, d)| d)
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    > 1
            })
            .collect();
        println!(
            "R2PROG summary: {} tuples, {} shared by two or more statements, {} of them with more than one distinct whole program",
            prog_digests.len(),
            shared.len(),
            multi.len()
        );
        for (t, v) in &shared {
            let names: Vec<String> = v.iter().map(|(n, d)| format!("{n}={d}")).collect();
            println!("R2PROG tuple {t}: {}", names.join(" "));
        }
    }
    if !pair_class.is_empty() {
        let count = |pred: &dyn Fn(&str) -> bool| {
            let keys: Vec<_> = pair_digests.iter().filter(|(k, _)| pred(k)).collect();
            let multi = keys.iter().filter(|(_, d)| d.len() > 1).count();
            (keys.len(), multi)
        };
        let part = |k: &str| k.ends_with(" front") || k.ends_with(" tail");
        let (gk, gm) = count(&|k| !part(k));
        let (fk, fm) = count(&|k| k.ends_with(" front"));
        let (tk, tm) = count(&|k| k.ends_with(" tail"));
        println!(
            "R2PAIR class summary: group keys {gk}, {gm} with more than one distinct fragment | front keys {fk}, {fm} with more than one | tail keys {tk}, {tm} with more than one"
        );
    }
    for (class, digests) in &by_class {
        let (n, t) = instr_share[class];
        println!(
            "R2FRAG class {class}: {} fragments, {} distinct | instrs {n} ({:.1} % of {total_instrs}) | walk {t:.2} s ({:.1} % of {total_walk:.2} s)",
            digests.values().map(|v| v.0).sum::<usize>(),
            digests.len(),
            100.0 * n as f64 / total_instrs as f64,
            100.0 * t / total_walk
        );
    }
    // The C class: where two distinct fragments first differ.
    for (class, c) in by_class.iter().filter(|(k, _)| diff_class.contains(**k)) {
        println!("R2FRAG diffs of class {class}");
        let v: Vec<_> = c.values().collect();
        for pair in v.windows(2).take(6) {
            let (a, b) = (&pair[0], &pair[1]);
            let (la, lb): (Vec<&str>, Vec<&str>) = (a.2.lines().collect(), b.2.lines().collect());
            let first = la.iter().zip(&lb).position(|(x, y)| x != y);
            let differing = la.iter().zip(&lb).filter(|(x, y)| x != y).count();
            println!(
                "R2FRAG {class} diff {} vs {}: lines {} / {}, differing {differing}, first at {first:?} | stages {:?} / {:?}",
                a.1,
                b.1,
                la.len(),
                lb.len(),
                stages_of.get(&a.1),
                stages_of.get(&b.1)
            );
            // Differing lines by stage of A.
            if let (Some(st), Some(li)) = (stages_of.get(&a.1), lines_of.get(&a.1)) {
                let mut by: BTreeMap<&str, usize> = BTreeMap::new();
                for (j, _) in la.iter().zip(&lb).enumerate().filter(|(_, (x, y))| x != y) {
                    let s = st
                        .iter()
                        .find(|(_, end)| li[j] < *end)
                        .map(|(s, _)| *s)
                        .unwrap_or("?");
                    *by.entry(s).or_default() += 1;
                }
                println!("  differing lines by stage: {by:?}");
            }
            if let Some(i) = first {
                if let (Some(st), Some(li)) = (stages_of.get(&a.1), lines_of.get(&a.1)) {
                    let s = st.iter().find(|(_, end)| li[i] < *end).map(|(s, _)| *s);
                    println!("  first difference in stage {s:?}");
                }
                for j in i..(i + 3).min(la.len()).min(lb.len()) {
                    println!("  A {}", la[j]);
                    println!("  B {}", lb[j]);
                }
            }
        }
    }
}

/// D-ROUTE2-OPENINGS piece 9 (prepared stack), census over `CENSUS_FILES` (the verifier's plan of
/// each statement: roots derived, never read from a proof): the prepared stacks' groups, their
/// tables `(position in the group, kind, prefix, vars)`, their roots; and in the page group,
/// whether the prepared pages are the FIRST PAGE_W members in member order (so the k-th prepared
/// page is the k-th PAGE_W slot: `slot_schedule` assigns a kind's slots by walking the members
/// in order). One line a statement, then the distinct root lists and layouts.
#[test]
#[ignore = "route-2 piece 9: needs CENSUS_ELF + CENSUS_FILES"]
fn route2_prepared_roots_census() {
    use super::super::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let mut roots_seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut layouts_seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut first_pages_ok = 0usize;
    let mut statements = 0usize;
    for path in std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
    {
        let name = std::path::Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(path).expect("proof");
        let st = BlockLevelsFile::from_published(&bytes, None)
            .expect("decode")
            .1
            .statement;
        let plan = verifier_plan(&elf, st.view(), &presets).expect("plan");
        let frame = &plan.frame;
        let refs = frame.airs.air_refs();
        assert_eq!(plan.prepared.len(), 1, "{name}: one prepared stack");
        let p = &plan.prepared[0];
        let g = p.group;
        let start: usize = frame.sizes[..g].iter().sum();
        let members = &frame.order[start..start + frame.sizes[g]];
        let tables: Vec<String> = p
            .tables
            .iter()
            .zip(&p.vars)
            .map(|(&(slot, air, n), v)| {
                format!(
                    "{}@{slot}:{n}x2^{v}",
                    crate::block_whir::slot_plan::kind_of(refs[air].name())
                )
            })
            .collect();
        let roots: String = p
            .roots
            .iter()
            .map(|r| {
                r.iter()
                    .take(8)
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join(",");
        // The PAGE_W members in member order (their positions) and the prepared pages'.
        let page_w: Vec<usize> = members
            .iter()
            .enumerate()
            .filter(|(_, a)| crate::block_whir::slot_plan::kind_of(refs[**a].name()) == "PAGE_W")
            .map(|(i, _)| i)
            .collect();
        let prepared_pages: Vec<usize> = p
            .tables
            .iter()
            .filter(|&&(_, air, _)| {
                crate::block_whir::slot_plan::kind_of(refs[air].name()) == "PAGE_W"
            })
            .map(|&(slot, _, _)| slot)
            .collect();
        let first_k = page_w.len() >= prepared_pages.len()
            && page_w[..prepared_pages.len()] == prepared_pages[..];
        first_pages_ok += usize::from(first_k);
        let layout = format!(
            "n_stack {} polys {} | {}",
            p.layout.n_stack(),
            p.layout.num_polys(),
            tables
                .iter()
                .map(|t| t.split('@').next().unwrap_or("").to_string()
                    + ":"
                    + t.split(':').nth(1).unwrap_or(""))
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!(
            "R2PREP {name}: group {g} of {} ({} members), {} prepared tables, first page at {:?}, PAGE_W members {} (first {} prepared: {first_k}), roots {roots}",
            frame.sizes.len(),
            members.len(),
            p.tables.len(),
            prepared_pages.first(),
            page_w.len(),
            prepared_pages.len()
        );
        *roots_seen.entry(roots).or_default() += 1;
        *layouts_seen.entry(layout).or_default() += 1;
        statements += 1;
    }
    println!(
        "R2PREP {statements} statements: {} distinct root lists {:?}; {} distinct layouts {:?}; prepared pages = the first PAGE_W members in {first_pages_ok}",
        roots_seen.len(),
        roots_seen.values().collect::<Vec<_>>(),
        layouts_seen.len(),
        layouts_seen
    );
}

/// The plan's prepared stacks as [`route2_open::check_prepared_entry`] takes them.
#[allow(clippy::type_complexity)]
fn prepared_stacks(
    plan: &WhirBlockPlan,
) -> Vec<(usize, &[(usize, usize, usize)], &[usize], &StackedLayout)> {
    plan.prepared
        .iter()
        .map(|p| (p.group, p.tables.as_slice(), p.vars.as_slice(), &p.layout))
        .collect()
}

/// ★ D-ROUTE2-OPENINGS piece 9, the prepared roots authenticated at admission
/// (`route2_open::check_prepared_entry`, review R-ROUTE2-8C-R2's piece-9 gate). The entry's
/// prepared constants are built from the release ELF's derived stack on one statement; the
/// verifier's own derivation on every statement in `CENSUS_FILES` admits them (one root list an
/// ELF) and returns its first-page offset. Same-height root swap between distinct inputs: an ELF
/// with one read-only data byte changed (`CENSUS_ELF_ALT`) derives a stack of the SAME shape (same
/// heights) and different roots; its entry is refused by name against the release statement, and
/// the release entry against the other ELF's verifier. Mutant `HeightOnly` (the entry selected by
/// its shape alone) admits both swaps. Statement only (the plans commit the prepared stacks).
#[test]
#[ignore = "route-2 prepared entry: needs CENSUS_ELF + CENSUS_ELF_ALT + CENSUS_FILES"]
fn route2_prepared_entry_is_authenticated_at_admission() {
    use super::super::levels_file::BlockLevelsFile;
    use super::super::route2_open::{PreparedKeyMutation, check_prepared_entry, prepared_entry_of};
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let alt =
        std::fs::read(std::env::var("CENSUS_ELF_ALT").expect("CENSUS_ELF_ALT")).expect("alt elf");
    assert_ne!(elf, alt, "two distinct ELFs");
    let statements: Vec<_> = std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
        .map(|path| {
            let bytes = std::fs::read(path).expect("proof");
            (
                path.to_string(),
                BlockLevelsFile::from_published(&bytes, None)
                    .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                    .expect("decode")
                    .1
                    .statement,
            )
        })
        .collect();
    let plan0 = verifier_plan(&elf, statements[0].1.view(), &presets).expect("plan");
    let entry = prepared_entry_of(
        &plan0.frame,
        &prepared_stacks(&plan0),
        &plan0.prepared[0].roots,
    )
    .expect("the release entry");
    let mut firsts = BTreeMap::<usize, usize>::new();
    for (path, st) in &statements {
        let plan = verifier_plan(&elf, st.view(), &presets).expect("plan");
        let first = check_prepared_entry(
            &entry,
            &plan.frame,
            &prepared_stacks(&plan),
            &plan.prepared[0].roots,
            PreparedKeyMutation::Honest,
        )
        .unwrap_or_else(|e| panic!("{path}: {e}"));
        *firsts.entry(first).or_default() += 1;
    }
    // The other input: the same statement under the other ELF.
    let plan_alt = verifier_plan(&alt, statements[0].1.view(), &presets).expect("alt plan");
    let alt_entry = prepared_entry_of(
        &plan_alt.frame,
        &prepared_stacks(&plan_alt),
        &plan_alt.prepared[0].roots,
    )
    .expect("the other entry");
    assert_eq!(
        alt_entry.shape, entry.shape,
        "same prepared shape (same heights)"
    );
    assert_ne!(
        alt_entry.roots, entry.roots,
        "distinct inputs, distinct roots"
    );
    let swapped =
        |entry: &super::super::route2_open::PreparedEntry, plan: &WhirBlockPlan, mutation| {
            check_prepared_entry(
                entry,
                &plan.frame,
                &prepared_stacks(plan),
                &plan.prepared[0].roots,
                mutation,
            )
        };
    let e = swapped(&alt_entry, &plan0, PreparedKeyMutation::Honest)
        .expect_err("the other input's roots");
    assert!(
        e.contains("prepared root") && e.contains("not the entry's"),
        "{e}"
    );
    let e2 = swapped(&entry, &plan_alt, PreparedKeyMutation::Honest)
        .expect_err("the release roots under the other ELF");
    assert!(e2.contains("prepared root"), "{e2}");
    assert!(swapped(&alt_entry, &plan0, PreparedKeyMutation::HeightOnly).is_ok());
    assert!(swapped(&entry, &plan_alt, PreparedKeyMutation::HeightOnly).is_ok());
    println!(
        "R2PREPENTRY {} statements admitted by one entry ({} roots, shape {:?}); first-page offsets {firsts:?}; swap refused: {e}; HeightOnly admits both swaps",
        statements.len(),
        entry.roots.len(),
        entry.shape
    );
}

/// Piece 10's first slice: the rows of the in-leaf carried entry (`emit_carried_entry_in_leaf`,
/// between the `prepared` and `carried-entry` stage marks) for each routed group of each statement
/// in `CENSUS_FILES`, under `ZF_R2_LEAF=rect` (set here: run alone), with the group's class, its
/// column count `C` and its rows by chip. Statement only (the verifier's plan, no proving).
#[test]
// Box CPU only: it emits each statement's whole leaf (the census above peaked 10+ GiB RSS).
#[ignore = "route-2 piece 10 rows: needs CENSUS_ELF + CENSUS_FILES; sets ZF_R2_LEAF; box CPU only"]
fn route2_carried_entry_rows_in_leaf() {
    use super::super::compiler::{NUM_CHIPS, chip_rows_of};
    use super::super::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    // SAFETY: the test runs alone (ignored, named filter); nothing else reads the env.
    unsafe { std::env::set_var("ZF_R2_LEAF", "rect") };
    for path in std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
    {
        let name = std::path::Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(path).expect("proof");
        let st = BlockLevelsFile::from_published(&bytes, None)
            .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
            .expect("decode")
            .1
            .statement;
        let plan = verifier_plan(&elf, st.view(), &presets).expect("plan");
        let schedule = crate::block_whir::slot_plan::slot_schedule(&plan.frame).expect("schedule");
        let groups: Vec<usize> = plan.partition.leaf(0).to_vec();
        let mut b = plan.closed_block_builder();
        let _ = super::stage_marks::take();
        plan.emit_closed_block_parts(&mut b, |_, _| Ok(()))
            .expect("emitted");
        let stages = super::stage_marks::take();
        let instrs = b.instrs();
        let mut total = 0usize;
        let mut k = 0usize;
        let mut prepared_at = None;
        for &(stage, at) in &stages {
            match stage {
                "prepared" => prepared_at = Some(at),
                "carried-entry" => {
                    let g = groups[k];
                    k += 1;
                    let from = prepared_at.take().expect("a prepared mark first");
                    if at == from {
                        continue;
                    }
                    let mut rows = [0usize; NUM_CHIPS];
                    for i in &instrs[from..at] {
                        let (c, n) = chip_rows_of(i);
                        rows[c] += n;
                    }
                    let class = schedule.classes.chars().nth(g).unwrap_or('?');
                    let start: usize = plan.frame.sizes[..g].iter().sum();
                    let c: usize = plan.frame.order[start..start + plan.frame.sizes[g]]
                        .iter()
                        .map(|&air| plan.frame.shapes[air].0)
                        .sum();
                    let sum: usize = rows.iter().sum();
                    total += sum;
                    println!(
                        "R2CENTRY {name} group {g} class {class} C {c}: {sum} rows ({:.2} a column) by chip {rows:?}",
                        sum as f64 / c as f64
                    );
                }
                _ => {}
            }
        }
        println!("R2CENTRY {name}: {total} rows over the routed groups");
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("ZF_R2_LEAF") };
}

/// Verify-cost probe (lead 12-12, before any decision): the leaf front's emission time on one
/// statement's verifier plan (`CENSUS_FILES`: ONE statement; `R2_MODE` optional, unset = today's
/// leaf), and how often a verify emits it: the count pass emits it once per group plus the front
/// and the tail (`count_group` -> `front_only`), the pieces pass once per part plus the front piece
/// (`emit_part_alone` -> `emit_leaf_front`). Plan only, no proving (about 2 GiB).
#[test]
#[ignore = "verify-cost probe: needs CENSUS_ELF + CENSUS_FILES (one statement)"]
fn route2_front_emission_cost() {
    use super::super::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    if let Ok(m) = std::env::var("R2_MODE") {
        // SAFETY: the test runs alone (ignored, named filter); nothing else reads the env.
        unsafe { std::env::set_var("ZF_R2_LEAF", m) };
    }
    let path = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
    let bytes = std::fs::read(&path).expect("proof");
    let st = BlockLevelsFile::from_published(&bytes, None)
        .expect("decode")
        .1
        .statement;
    let plan = verifier_plan(&elf, st.view(), &presets).expect("plan");
    let groups = plan.partition.leaf(0).len();
    let (piece, words) = plan.emit_front_alone(PartsOf::Closed).expect("the front");
    let instrs = piece.instrs.len();
    drop(piece);
    let reps = 5;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        let _ = plan.emit_front_alone(PartsOf::Closed).expect("the front");
    }
    let per = t.elapsed().as_secs_f64() / reps as f64;
    let calls = 2 * (groups + 2);
    println!(
        "R2FRONT mode {:?}: groups {groups}, front {instrs} instrs / {words} arena words, one emission \
         {per:.4} s; a verify emits it about {calls} times (count pass groups + 2, pieces pass \
         groups + 2) = {:.3} CPU-s",
        std::env::var("ZF_R2_LEAF").ok(),
        per * calls as f64
    );
}

/// M4 (review R-ROUTE2-LEGS): the ELF's data pages' nonzero-byte counts against the genesis
/// density threshold at every genesis page count up to the block cap: whether the dense set can
/// change with the runtime page count for THIS ELF (`CENSUS_ELF`). Laptop-light (reads the ELF).
#[test]
#[ignore = "M4 density probe: needs CENSUS_ELF"]
fn route2_elf_density_margin() {
    use crate::genesis::{candidate_threshold_entries, fixed_stack_vars, nonzero_entries};
    use crate::tables::page_w::{PageTableKind, page_kind};
    let bytes = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let elf = executor::elf::Elf::load(&bytes).expect("the ELF loads");
    let configs = crate::tables::trace_builder::Traces::page_configs_from_elf(&elf);
    let data: Vec<usize> = configs
        .iter()
        .filter(|c| page_kind(c) == PageTableKind::Page)
        .map(nonzero_entries)
        .collect();
    let mut sorted = data.clone();
    sorted.sort_unstable();
    println!(
        "R2DENSITY ELF pages {} (data pages {}), nonzero counts smallest {:?}",
        configs.len(),
        data.len(),
        &sorted[..sorted.len().min(8)]
    );
    let nv = crate::tables::page_w::NUM_VARS;
    let mut last = None;
    for g in 1..=(1usize << 18) {
        let t = candidate_threshold_entries(nv, fixed_stack_vars(nv, g));
        if last != Some(t) {
            println!(
                "R2DENSITY genesis pages from {g}: threshold {t} nonzero entries; data pages below it {}",
                data.iter().filter(|&&n| n < t).count()
            );
            last = Some(t);
        }
    }
}

/// D13 piece 6 (the lead's ruling; the CURSOR reviewer's governance point): the output-length pin.
/// On the first statement of `CENSUS_FILES` under `ZF_R2_LEAF=stair-replace-chain`: the honest
/// statement (192 bytes) takes the fixed route-2 leaf; the same statement with its output cut to
/// 191 bytes is NOT governed and takes today's leaf (its plan derives, no refusal); the mutant (the
/// pin off) reaches descriptor v5's plan-time refusal by name. Box CPU (a plan a statement).
#[test]
#[ignore = "route-2 output pin: needs CENSUS_ELF + CENSUS_FILES; sets ZF_R2_LEAF; box CPU only"]
fn route2_output_pin_on_a_census_statement() {
    use super::super::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let path = std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
        .next()
        .expect("a statement")
        .to_string();
    // SAFETY: the test runs alone (ignored, named filter); nothing else reads the env.
    unsafe { std::env::set_var("ZF_R2_LEAF", "stair-replace-chain") };
    let bytes = std::fs::read(&path).expect("proof");
    let st = BlockLevelsFile::from_published(&bytes, None)
        .expect("decode")
        .1
        .statement;
    assert_eq!(st.public_output.len(), 192, "{path}: an ethrex output");
    let honest = verifier_plan(&elf, st.view(), &presets).expect("the honest plan");
    assert!(honest.r2_fixed(), "{path}: 192 bytes take the fixed leaf");
    assert_eq!(honest.top_layout().desc_words, 2);
    let mut cut = st.clone();
    cut.public_output.truncate(191);
    let today = verifier_plan(&elf, cut.view(), &presets).expect("a 191-byte output derives");
    assert!(
        today.route2_leaf.is_none() && !today.r2_fixed(),
        "{path}: 191 bytes take today's leaf"
    );
    assert_eq!(today.top_layout().desc_words, 0, "today's public layout");
    R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(true));
    let e = verifier_plan(&elf, cut.view(), &presets)
        .err()
        .expect("without the pin a 191-byte output reaches v5's refusal");
    R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
    assert!(e.contains("not the entry's 192"), "{e}");
    println!("R2PIN {path}: 192 fixed leaf; 191 today's leaf; pin off: {e}");
}

/// Piece 8 (D-ROUTE2-CLOSING section 8): the fixed-key verifier's one word builder
/// ([`fixed_public_words`], from S, the frame and the entry's shape alone) equals
/// [`tight_public_words`] of the plan derived in the fixed mode (no level-1 points), on every
/// statement of `CENSUS_FILES`; the refusal (the descriptor words zeroed: the words differ) and
/// the mutant (the FRONT record left out of the host rebuild: the digest differs from the plan's).
/// Then the builder's warm time on ONE thread (`WORDS_ITERS` runs, median), printed `R2WORDS`.
#[test]
#[ignore = "piece 8: needs CENSUS_ELF + CENSUS_FILES; sets ZF_R2_LEAF; a plan a statement"]
fn fixed_public_words_equal_the_plan_and_their_time() {
    use super::super::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let iters: usize = std::env::var("WORDS_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50);
    // SAFETY: the test runs alone (ignored, named filter); nothing else reads the env.
    unsafe { std::env::set_var("ZF_R2_LEAF", "stair-replace-chain") };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a one-thread pool");
    for path in std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
    {
        let bytes = std::fs::read(path).expect("proof");
        let st = BlockLevelsFile::from_published(&bytes, None)
            .expect("decode")
            .1
            .statement;
        let plan = verifier_plan(&elf, st.view(), &presets).expect("the fixed plan");
        assert!(plan.r2_fixed(), "{path}: the fixed leaf");
        let shape = FixedWordsShape {
            state_words: plan.top_layout().state_words,
            stair: true,
            profile: plan.r2_profile(),
        };
        let (want, want_state) = tight_public_words(&plan, &[]);
        let (got, state) = fixed_public_words(st.view(), &plan.frame, shape).expect("the words");
        assert_eq!(
            got, want,
            "{path}: the word builder equals the plan's words"
        );
        assert_eq!(state, want_state);
        // Refusal: the descriptor words zeroed (the `verify-desc-zero` form) are not the words.
        let mut zeroed = got.clone();
        let d = plan.top_layout().desc(0);
        zeroed[d] = base_word(FE::zero());
        zeroed[d + 1] = base_word(FE::zero());
        assert_ne!(zeroed, want, "{path}: zeroed descriptor words differ");
        // Mutant: a host rebuild without the FRONT record (v4's digest in v5's place) differs.
        let schedule = crate::block_whir::slot_plan::slot_schedule(&plan.frame).expect("slots");
        let routes =
            super::super::route2_routing::stream_routes(&plan.frame, &schedule).expect("routes");
        let calls = block_statement_calls_with_digest(
            st.view(),
            &plan.frame.tag,
            plan.frame.decoded.elf_digest(),
            &plan.frame.config,
        )
        .expect("calls");
        let openings = super::super::route2_open::check_opening_shapes(&plan.frame).expect("open");
        let members =
            super::super::route2_open::member_record(&plan.frame, &schedule).expect("members");
        let (_, v4_digest, _) = super::super::route2_routing::descriptor_v4_with(
            &super::super::route2_routing::statement_identity(&calls),
            0,
            &schedule,
            &routes,
            super::super::route2_routing::route_caps_stair,
            &openings,
            &members,
        )
        .expect("v4");
        assert_ne!(
            Some(&v4_digest),
            plan.r2_descriptor_digest(),
            "{path}: without FRONT the digest is not the plan's"
        );
        // Warm time on one thread.
        let mut times: Vec<f64> = one.install(|| {
            (0..iters)
                .map(|_| {
                    let t = std::time::Instant::now();
                    std::hint::black_box(
                        fixed_public_words(st.view(), &plan.frame, shape).expect("words"),
                    );
                    t.elapsed().as_secs_f64()
                })
                .collect()
        });
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "R2WORDS {path}: equal; {} words; one thread warm median {:.3} ms (min {:.3}, max {:.3}, n {iters})",
            got.len(),
            times[iters / 2] * 1e3,
            times[0] * 1e3,
            times[iters - 1] * 1e3
        );
    }
}

/// Stage 0 (D-BASENORM): per base group of level 1, the instructions between the group's stage
/// marks, ordinary leaf (`R2_MODE` unset) and the fixed exact-key leaf ([`R2_FIXED_LEAF_MODE`]),
/// on every statement of `CENSUS_FILES`. Plan and emission only, no proving. Prints `S0MARK` lines:
/// `mode file g class stage instrs` (a stage's instructions are those since the previous mark).
#[test]
#[ignore = "stage-0 marks: needs CENSUS_ELF + CENSUS_FILES; box CPU only (whole leaf emitted)"]
fn stage0_group_marks() {
    use super::super::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = verifier_presets(format);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let modes = [None, Some(super::R2_FIXED_LEAF_MODE)];
    for path in std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
    {
        let name = std::path::Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(path).expect("proof");
        let st = BlockLevelsFile::from_published(&bytes, None)
            .expect("decode")
            .1
            .statement;
        for mode in modes {
            // SAFETY: the test runs alone (ignored, named filter); nothing else reads the env.
            match mode {
                Some(m) => unsafe { std::env::set_var("ZF_R2_LEAF", m) },
                None => unsafe { std::env::remove_var("ZF_R2_LEAF") },
            }
            let tag = if mode.is_some() { "fixed" } else { "ordinary" };
            let plan = verifier_plan(&elf, st.view(), &presets).expect("plan");
            let classes = crate::block_whir::slot_plan::frame_classes(&plan.frame);
            let groups: Vec<usize> = plan.partition.leaf(0).to_vec();
            let mut b = plan.closed_block_builder();
            let mut ends: Vec<usize> = vec![0];
            let _ = super::stage_marks::take();
            plan.emit_closed_block_parts(&mut b, |b, _| {
                ends.push(b.emitted());
                Ok(())
            })
            .expect("emitted");
            let stages = super::stage_marks::take();
            let total = b.emitted();
            drop(b);
            println!(
                "S0PLAN {tag} {name} fixed={} groups={} parts={} total={total}",
                plan.r2_fixed(),
                groups.len(),
                ends.len() - 1
            );
            // Parts: front, one per group (in `groups` order), the tail.
            for (pi, w) in ends.windows(2).enumerate() {
                let (lo, hi) = (w[0], w[1]);
                let label = if pi == 0 {
                    "front".to_string()
                } else if pi <= groups.len() {
                    let g = groups[pi - 1];
                    format!(
                        "g{g} {}",
                        classes.get(g).copied().flatten().unwrap_or('?')
                    )
                } else {
                    "tail".to_string()
                };
                let mut prev = lo;
                for &(stage, at) in stages.iter().filter(|(_, at)| *at >= lo && *at <= hi) {
                    println!("S0MARK {tag} {name} {label} {stage} {}", at - prev);
                    prev = at;
                }
                println!("S0MARK {tag} {name} {label} rest {}", hi - prev);
                println!("S0PART {tag} {name} {label} {}", hi - lo);
            }
        }
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("ZF_R2_LEAF") };
}
