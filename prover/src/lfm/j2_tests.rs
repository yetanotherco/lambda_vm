//! J-2 (experiment, never a format): the routine census on real statements ([`super::j2_census`]).
use super::builder::census_hook as hook;
use super::designb_host::tests::statement_and_map;
use super::instr::{B2lCv, B2lHalf, B3lBlock, B3lCv, BaseOp, ExtOp, Instr};
use super::j2_census::{self as j2, Prog};
use crate::tables::types::{FE, GoldilocksField};
use math::field::traits::IsPrimeField;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);
thread_local! { static OPEN: Cell<bool> = const { Cell::new(false) }; }

/// The census mark of a piece (a body that is a function of its key), while the census runs.
pub(crate) fn piece_label(l: &'static str) -> Option<&'static str> {
    if !ON.load(Ordering::Relaxed) {
        return None;
    }
    Some(match l {
        "table_term" => "p:table_term",
        "xi_rounds" => "p:xi_rounds",
        "emit_mle_eval" => "p:mle_eval",
        "emit_shift_weight" => "p:shift_weight",
        "emit_power_coefficients" => "p:power_coefficients",
        "query_body" => "p:query_body",
        "emit_shift_claims" => "p:shift_claims",
        "chain_final_head" => "p:chain_final_head",
        "chain_sumcheck" => "p:chain_sumcheck",
        "chain_successor" => "p:chain_successor",
        "ladder_rounds" => "p:ladder_rounds",
        "ladder_head" => "p:ladder_head",
        "counted_rounds" => "p:counted_rounds",
        "emit_eq_eval" => "p:eq_eval",
        "emit_sumcheck_round" => "p:sumcheck_round",
        _ => "p:other",
    })
}

/// A chain's round starts (the one before it ends), or the rounds are over.
pub(crate) fn round(starts: bool) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    if OPEN.with(|o| o.replace(starts)) {
        hook::mark("j:chain_round", false);
    }
    if starts {
        hook::mark("j:chain_round", true);
    }
}

/// `J2_CAP=1`: the caps as lookup tables (an option the format has, not its default).
pub(crate) fn cap() -> Option<super::merkle_cap::CapMux> {
    let on = ON.load(Ordering::Relaxed) && std::env::var("J2_CAP").is_ok_and(|v| v == "1");
    on.then_some(super::merkle_cap::CapMux::Indexed)
}

fn canon(x: &FE) -> u64 {
    GoldilocksField::canonical(x.value())
}

pub(crate) fn prog(instrs: &[Instr], marks: &[(usize, &'static str, bool)]) -> Prog {
    let mut p = Prog::default();
    let mut labels: std::collections::HashMap<&'static str, u32> = Default::default();
    p.release = marks.iter().find(|m| m.1 == "release_end").expect("release_end").0 as u32;
    for &(at, l, enter) in marks {
        let n = labels.len() as u32;
        let id = *labels.entry(l).or_insert_with(|| {
            p.labels.push(l.into());
            n
        });
        p.marks.push((at as u32, id, enter as u32));
    }
    let mut out = Vec::new();
    let mut hint: std::collections::HashMap<u32, u32> = Default::default();
    let mut jumps = 0;
    for ins in instrs {
        p.r_at.push(p.reads.len() as u32);
        p.w_at.push(p.writes.len() as u32);
        out.clear();
        ins.reads_into(&mut out);
        p.reads.extend(out.iter().map(|a| u32::try_from(a.0).unwrap()));
        out.clear();
        ins.writes_into(&mut out);
        p.writes.extend(out.iter().map(|a| u32::try_from(a.0).unwrap()));
        let (mut kind, mut sub, mut imm, mut val, mut lines) = (0u32, 0u32, 0u64, 0u64, 1u32);
        match ins {
            Instr::Const { value, .. } => val = value.iter().fold(7, |h, x| j2::mix(h, canon(x))),
            Instr::BaseAlu { op, .. } => {
                kind = 1;
                sub = match op {
                    BaseOp::Add => 0,
                    BaseOp::Sub => 1,
                    BaseOp::Mul => 2,
                    BaseOp::Div => 3,
                    BaseOp::MulAdd => 4,
                };
            }
            Instr::ExtAlu { op, .. } => {
                kind = 2;
                sub = match op {
                    ExtOp::Add => 0,
                    ExtOp::Sub => 1,
                    ExtOp::Mul => 2,
                    ExtOp::Div => 3,
                    ExtOp::MulAdd => 4,
                    ExtOp::MulBase => 5,
                };
            }
            Instr::Select { .. } => kind = 3,
            Instr::BitDec { bits, halves, .. } => {
                kind = 4;
                imm = bits.len() as u64 | (halves.is_some() as u64) << 32;
            }
            Instr::Pack { .. } => kind = 5,
            Instr::Unpack { .. } => (kind, sub) = (5, 1),
            Instr::Hint { arena, index, .. } => {
                (kind, sub) = (6, *arena);
                let next = hint.entry(*arena).or_insert(0);
                jumps += (*next != *index) as u32;
                *next = *index + 1;
            }
            Instr::Public { index, .. } => (kind, imm) = (7, *index as u64),
            Instr::B3l(k) => {
                kind = 8;
                imm = k.block_len as u64
                    | (k.flags as u64) << 8
                    | (matches!(k.cv, B3lCv::Iv) as u64) << 16
                    | (matches!(k.block, B3lBlock::Lanes(_)) as u64) << 17
                    | (k.rev.is_some() as u64) << 18;
            }
            Instr::Mux { .. } => kind = 9,
            Instr::CapTable(t) => {
                kind = 10;
                lines = t.nodes.len() as u32;
                imm = lines as u64;
            }
            Instr::CapRead { .. } => kind = 11,
            Instr::B2l(k) => {
                kind = 12;
                let lanes = |h: &B2lHalf| matches!(h, B2lHalf::Lanes(_)) as u64;
                imm = [
                    k.outlen as u64,
                    matches!(k.cv, B2lCv::Iv) as u64,
                    lanes(&k.halves[0]),
                    lanes(&k.halves[1]),
                    k.t,
                    k.ctr.is_some() as u64,
                    k.last as u64,
                    k.tail.is_some() as u64,
                    k.rev.is_some() as u64,
                ]
                .iter()
                .fold(3, |h, x| j2::mix(h, *x));
            }
        }
        p.ops.push(kind | sub << 8);
        p.imm.push(imm);
        p.val.push(val);
        p.lines.push(lines);
    }
    p.r_at.push(p.reads.len() as u32);
    p.w_at.push(p.writes.len() as u32);
    eprintln!("J2 hints out of sequence {jumps}");
    p
}

/// `J2_ELF`, `J2_FILES` (paths, one a line), `J2_OUT`: each file's level 1 as a dump.
#[test]
#[ignore = "J-2: needs J2_ELF, J2_FILES, J2_OUT"]
fn j2_dump() {
    let elf = std::fs::read(std::env::var("J2_ELF").unwrap()).unwrap();
    let out = std::env::var("J2_OUT").unwrap();
    ON.store(true, Ordering::Relaxed);
    for f in std::fs::read_to_string(std::env::var("J2_FILES").unwrap()).unwrap().lines() {
        let path = std::path::Path::new(f);
        let (st, _) = statement_and_map(path);
        let (instrs, marks, plan_s, emit_s) = super::designb_host::emit(&elf, &st).unwrap();
        let p = prog(&instrs, &marks);
        let mut rows = [0u64; 13];
        (0..p.len()).for_each(|i| rows[(p.ops[i] & 0xff) as usize] += p.lines[i] as u64);
        println!("J2 {f} plan {plan_s:.2}s emit {emit_s:.2}s instrs {} marks {} rows {rows:?}", p.len(), marks.len());
        p.save(&format!("{out}/{}.j2", path.file_stem().unwrap().to_str().unwrap()));
    }
}

fn designs() -> Vec<j2::Design> {
    let v = |s: &str| -> Vec<String> { s.split(',').filter(|x| !x.is_empty()).map(String::from).collect() };
    let mid = "p:query_body,emit_chain,j:chain_round,p:ladder_rounds,p:ladder_head,p:counted_rounds,p:table_term";
    // A ladder step apart: its round, its equality evaluation, a tree's descent, the relation.
    let cut = "p:query_body,emit_chain,j:chain_round,p:ladder_rounds,p:ladder_head,p:counted_rounds,p:table_term,\
               p:sumcheck_round,p:eq_eval,ladder_rel,emit_relation";
    let group = "emit_leaf_group,emit_leaf_front,emit_leaf_tail";
    let all = [
        ("group", "emit_leaf_group", "", "emit_leaf_front,emit_leaf_tail", None),
        ("mid", mid, "emit_weight_at", group, None),
        ("midloop", mid, "emit_weight_at", group, Some(64)),
        ("cut", cut, "emit_weight_at", group, None),
        ("every", "*", "", "", None),
    ];
    let want = std::env::var("J2_DESIGNS").unwrap_or("group,mid,midloop".into());
    all.into_iter()
        .filter(|d| want.split(',').any(|w| w == d.0))
        .map(|(n, r, h, g, fold)| j2::Design { name: n.into(), routine: v(r), hole: v(h), glue: v(g), unit: 64, fold })
        .collect()
}

/// `J2_ELF`, `J2_OUT` (a file), `J2_WORKERS`; statements: the format's sweep with `J2_SPECS=1` (no block is read),
/// then `J2_FILES`. A line `F` a statement and design, `T` a template, `C` a template's base classes.
#[test]
#[ignore = "J-2: needs J2_ELF, J2_OUT"]
fn j2_bulk() {
    use super::designb_host::tests as dbh;
    use std::io::Write;
    use std::sync::{Arc, Mutex, atomic::AtomicUsize};
    let elf = std::fs::read(std::env::var("J2_ELF").unwrap()).unwrap();
    let workers: usize = std::env::var("J2_WORKERS").map_or(1, |v| v.parse().unwrap());
    let out = Mutex::new(std::io::BufWriter::new(std::fs::File::create(std::env::var("J2_OUT").unwrap()).unwrap()));
    let ds = designs();
    ON.store(true, Ordering::Relaxed);
    enum Job {
        Spec(dbh::Spec),
        File(String),
    }
    let mut jobs = Vec::new();
    if let Ok(h) = std::env::var("J2_SPECS") {
        let heights: Vec<usize> = if h == "1" { (0..=26).collect() } else { h.split(',').map(|x| x.parse().unwrap()).collect() };
        let blocks = if h == "1" { dbh::release_blocks() } else { vec![] };
        jobs.extend(dbh::release_specs(&heights, &blocks).into_iter().filter(|s| !matches!(s, dbh::Spec::Two(_))).map(Job::Spec));
    }
    if let Ok(f) = std::env::var("J2_FILES") {
        jobs.extend(std::fs::read_to_string(f).unwrap().lines().map(|l| Job::File(l.into())));
    }
    type Classes = std::collections::HashMap<u128, (u64, Vec<u32>)>;
    let lists: Vec<Mutex<(j2::LList, Classes)>> = ds.iter().map(|_| Default::default()).collect();
    let firsts: Vec<Arc<j2::Firsts>> = ds.iter().map(|_| Default::default()).collect();
    let next = AtomicUsize::new(0);
    let jobs = Mutex::new(jobs);
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    let mut again = None;
                    let (tag, st) = {
                        let j = jobs.lock().unwrap();
                        let Some(job) = j.get(i) else { break };
                        match job {
                            Job::Spec(s) => {
                                let s = s.clone();
                                drop(j);
                                let made = dbh::spec_statement(&elf, &s);
                                if let dbh::Spec::All { h, alone } = s {
                                    again = Some((h, alone));
                                }
                                (format!("{s:?}").replace(' ', ""), made)
                            }
                            Job::File(f) => {
                                let f = f.clone();
                                drop(j);
                                let st = std::panic::catch_unwind(|| statement_and_map(std::path::Path::new(&f)).0);
                                (f.rsplit('/').next().unwrap().to_string(), st.map_err(|_| "not read".to_string()))
                            }
                        }
                    };
                    let t0 = std::time::Instant::now();
                    let made = st.and_then(|st| super::designb_host::emit(&elf, &st).map(|e| (st, e)));
                    let (st, (instrs, marks, ..)) = match made {
                        Ok(m) => m,
                        Err(e) => {
                            let e: String = e.lines().next().unwrap_or("").chars().take(200).collect();
                            writeln!(out.lock().unwrap(), "R {tag} {e}").unwrap();
                            // Every kind at once is refused (by its statement or by the emitter): each kind by itself.
                            if let Some((h, alone)) = again {
                                let more = dbh::mix_kinds().into_iter().map(|kind| Job::Spec(dbh::Spec::Kind { kind, h, alone }));
                                jobs.lock().unwrap().extend(more);
                            }
                            continue;
                        }
                    };
                    let mask = std::env::var("J2_SINK").map_or(112, |v| v.parse().unwrap());
                    let raw = prog(&instrs, &marks);
                    drop((instrs, marks));
                    writeln!(out.lock().unwrap(), "M {tag} groups {} cells [written, read] of release constants, constants, hints, computed {:?}", st.groups.len(), j2::cells(&raw)).unwrap();
                    let mut p = j2::sink(&raw, mask);
                    drop(raw);
                    let nodes = j2::tree(&p);
                    for (k, d) in ds.iter().enumerate() {
                        j2::FIRSTS.with(|f| *f.borrow_mut() = Some(firsts[k].clone()));
                        let mut l = j2::LList::new();
                        let (t, runs) = j2::design(&mut p, &nodes, d, &tag, &mut l);
                        let mut new = String::new();
                        {
                            let mut g = lists[k].lock().unwrap();
                            let g = &mut *g;
                            for (id, t) in &l {
                                if t.label == "root" || t.label == "emit_weight_at" {
                                    continue;
                                }
                                match g.0.get_mut(id) {
                                    Some(e) => e.calls += t.calls,
                                    None => {
                                        new += &format!("T {} {id:032x} {} {:?} {} {} {} {} {tag}\n", d.name, t.label, t.own, t.sites, t.args, t.loops, t.imports).replace(", ", ",");
                                        g.0.insert(*id, t.clone());
                                    }
                                }
                            }
                            for (id, calls, c) in &t.classes {
                                match g.1.get_mut(id) {
                                    Some(e) => {
                                        e.0 += calls;
                                        if e.1.len() == c.len() {
                                            e.1 = j2::refine(&e.1, c);
                                        }
                                    }
                                    None => drop(g.1.insert(*id, (*calls, c.clone()))),
                                }
                            }
                        }
                        let ids: Vec<String> = runs
                            .iter()
                            .filter(|r| l.get(&r.0).is_some_and(|t| t.label != "root"))
                            .map(|(id, n)| format!("{:08x}:{n}", (id >> 96) as u32))
                            .collect();
                        let mut o = out.lock().unwrap();
                        write!(o, "{new}").unwrap();
                        writeln!(
                            o,
                            "F {} {tag} groups {} rows {} calls {} imports {} passes {} outer {} left {:?} | {}",
                            d.name, st.groups.len(), t.instrs, t.calls, t.imports, t.passes, t.outer, t.left, ids.join(" ")
                        )
                        .unwrap();
                        o.flush().unwrap();
                    }
                    if i % 20 == 0 {
                        println!("J2 {i} {tag} {:.1}s", t0.elapsed().as_secs_f64());
                    }
                }
            });
        }
    });
    let mut o = out.lock().unwrap();
    for (k, d) in ds.iter().enumerate() {
        let g = lists[k].lock().unwrap();
        for (id, (calls, c)) in &g.1 {
            let label = g.0.get(id).map_or("?", |t| &t.label);
            writeln!(o, "C {} {id:032x} {label} {calls} {} {:?}", d.name, c.len(), [1, 2, 3, 4].map(|r| j2::left_of(c, r))).unwrap();
        }
        println!("J2 DESIGN {}: {}\n{}", d.name, j2::ltable(&g.0), j2::lby_label(&g.0, 40));
    }
    println!("J2 DONE");
}
