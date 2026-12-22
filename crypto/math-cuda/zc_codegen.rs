//! Build-time CUDA for the fused zerocheck of the tables selected in
//! `zc_programs/SELECT`: each lowered program (exported by the prover's
//! `tests::zc_compiled_programs`) becomes straight-line walks — the grid pass
//! in the base field (whole program, or its low and high parts) and the later
//! rounds in ext3 — one `.cu` a table, compiled by parallel nvcc processes
//! (`build.rs`). The runtime dispatches a session to them only when its live
//! program equals the exported one word for word
//! (`src/argue_fused/compiled.rs`).
//!
//! `SELECT` lines: `<key> <flags>  # comment`, flags a subset of `g`
//! (whole-program grid), `s` (split grid, needs `<key>.split`) and `r` (later
//! rounds), each at most once. `TEST` has the same lines for the test build's
//! own programs, cut into pieces of a few steps and never in production.

use std::collections::HashMap;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

const P: u64 = 0xFFFF_FFFF_0000_0001;

fn add(a: u64, b: u64) -> u64 {
    ((u128::from(a) + u128::from(b)) % u128::from(P)) as u64
}
fn sub(a: u64, b: u64) -> u64 {
    ((u128::from(a) + u128::from(P) - u128::from(b % P)) % u128::from(P)) as u64
}
fn mul(a: u64, b: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(P)) as u64
}

pub struct Walk {
    slots: usize,
    nodes: Vec<u64>,
    constants: Vec<u64>,
}

impl Walk {
    fn parse(text: &str) -> Self {
        let mut lines = text.trim_matches('\n').splitn(3, '\n');
        let slots = lines.next().unwrap().trim().parse().unwrap();
        let words = |line: Option<&str>| -> Vec<u64> {
            line.unwrap_or("")
                .split_ascii_whitespace()
                .map(|word| u64::from_str_radix(word, 16).unwrap())
                .collect()
        };
        let nodes = words(lines.next());
        let constants = words(lines.next());
        assert!(slots > 0 && nodes.len().is_multiple_of(2));
        Self {
            slots,
            nodes,
            constants,
        }
    }

    fn steps(&self) -> impl Iterator<Item = (u32, usize, u32, usize)> + '_ {
        self.nodes.chunks_exact(2).map(|n| {
            (
                n[0] as u32,
                (n[0] >> 32) as usize,
                n[1] as u32,
                (n[1] >> 32) as usize,
            )
        })
    }

    /// The walk as a device function `NAME(const G &g, const uint64_t *betas)`
    /// returning `c`. `ext`: the later rounds' ext3 walk (factors ext3,
    /// constants base), else the grid's base walk. Constants fold; a factor is
    /// read at its first use (live ranges as short as the order allows).
    ///
    /// Outlining: past `chunk` steps the walk is cut into `__noinline__`
    /// pieces of `chunk` steps, so the compiler's input per function stays
    /// bounded (its time grows faster than linearly in a function's size). A
    /// value read past its piece is handed over through a per-thread array
    /// indexed by the program's own slot (the interpreter's live set).
    fn emit(&self, out: &mut String, name: &str, ext: bool, chunk: usize) {
        #[derive(Clone, Copy)]
        enum St {
            Const(u64),
            Factor(u32),
            Expr,
        }
        let (gty, ty) = if ext {
            ("ZccRound", "Fe")
        } else {
            ("ZccGrid", "uint64_t")
        };
        let steps: Vec<_> = self.steps().collect();
        // Pass 1: each slot read's reaching definition, and each definition's last read.
        let mut reaching: Vec<usize> = vec![usize::MAX; self.slots];
        let mut last_read: Vec<usize> = vec![0; steps.len()];
        let mut def_slot: Vec<usize> = vec![0; steps.len()];
        for (i, &(op, a, b, dst)) in steps.iter().enumerate() {
            let mut read = |slot: usize| {
                let d = reaching[slot];
                assert!(d != usize::MAX, "slot read before definition");
                last_read[d] = i;
            };
            match op {
                0 | 1 => {}
                6 => read(a),
                5 => read(a),
                _ => {
                    read(a);
                    read(b as usize);
                }
            }
            if op != 6 {
                reaching[dst] = i;
                def_slot[i] = dst;
            }
        }
        let outlined = steps.len() > chunk;
        let mut reaching: Vec<usize> = vec![usize::MAX; self.slots];
        let mut state: Vec<St> = vec![St::Expr; steps.len()];
        let mut stored: Vec<bool> = vec![false; steps.len()];
        let mut local: HashMap<usize, String> = HashMap::new();
        let mut factors: HashMap<u32, String> = HashMap::new();
        let mut body = String::new();
        let mut pieces = 0usize;
        let piece_head = |out: &mut String, n: usize| {
            writeln!(
                out,
                "__device__ __noinline__ void {name}_p{n}(const {gty} &g, const uint64_t *__restrict__ betas, {ty} *live, Fe &c) {{"
            )
            .unwrap();
        };
        if outlined {
            piece_head(&mut body, 0);
        }
        let k = |c: u64| format!("0x{c:x}ull");
        for (i, &(op, a, b, dst)) in steps.iter().enumerate() {
            if outlined && i > 0 && i % chunk == 0 {
                // Hand over what is read past this piece.
                let mut keep: Vec<(&usize, &String)> = local
                    .iter()
                    .filter(|(d, _)| last_read[**d] >= i && !stored[**d])
                    .collect();
                keep.sort();
                for (d, n) in keep {
                    writeln!(body, "    live[{}] = {n};", def_slot[*d]).unwrap();
                    stored[*d] = true;
                }
                body.push_str("}\n");
                local.clear();
                factors.clear();
                pieces += 1;
                piece_head(&mut body, pieces);
            }
            // A slot's value: Err(constant) or the name it has in this piece.
            let mut get = |slot: usize, body: &mut String| -> Result<String, u64> {
                let d = reaching[slot];
                match state[d] {
                    St::Const(c) => return Err(c),
                    St::Factor(f) => {
                        if !stored[d] {
                            if let Some(n) = local.get(&d) {
                                return Ok(n.clone());
                            }
                            let n = format!("v{d}");
                            writeln!(body, "    const {ty} {n} = g.factor({f});").unwrap();
                            local.insert(d, n.clone());
                            return Ok(n);
                        }
                    }
                    St::Expr => {}
                }
                if let Some(n) = local.get(&d) {
                    return Ok(n.clone());
                }
                assert!(stored[d], "value lost across pieces");
                let n = format!("r{d}");
                writeln!(body, "    const {ty} {n} = live[{}];", def_slot[d]).unwrap();
                local.insert(d, n.clone());
                Ok(n)
            };
            match op {
                0 => {
                    reaching[dst] = i;
                    state[i] = St::Const(self.constants[a]);
                    continue;
                }
                1 => {
                    reaching[dst] = i;
                    state[i] = St::Factor(a as u32);
                    continue;
                }
                6 => {
                    let v = get(a, &mut body);
                    let sel = (b != u32::MAX).then(|| {
                        factors
                            .entry(b)
                            .or_insert_with(|| {
                                writeln!(body, "    const {ty} s{b} = g.factor({b});").unwrap();
                                format!("s{b}")
                            })
                            .clone()
                    });
                    let beta = format!("zcc_load_ext(betas + {}ull * EXT_DEGREE)", dst as u64);
                    let term = match (v, sel, ext) {
                        (Err(0), _, _) => continue,
                        (Err(c), None, _) => format!("extension::mul_base({beta}, {})", k(c)),
                        (Err(c), Some(s), false) => {
                            format!(
                                "extension::mul_base({beta}, goldilocks::mul({s}, {}))",
                                k(c)
                            )
                        }
                        (Err(c), Some(s), true) => {
                            format!("zcc_mul_ee({beta}, extension::mul_base({s}, {}))", k(c))
                        }
                        (Ok(v), None, false) => format!("extension::mul_base({beta}, {v})"),
                        (Ok(v), Some(s), false) => {
                            format!("extension::mul_base({beta}, goldilocks::mul({v}, {s}))")
                        }
                        (Ok(v), None, true) => format!("zcc_mul_ee({beta}, {v})"),
                        (Ok(v), Some(s), true) => {
                            format!("zcc_mul_ee({beta}, zcc_mul_ee({v}, {s}))")
                        }
                    };
                    writeln!(body, "    c = extension::add(c, {term});").unwrap();
                    continue;
                }
                _ => {}
            }
            let x = get(a, &mut body);
            let y = if op == 5 {
                Err(0)
            } else {
                get(b as usize, &mut body)
            };
            let value: Result<String, u64> = match (op, x, y) {
                (2, Err(p), Err(q)) => Err(add(p, q)),
                (3, Err(p), Err(q)) => Err(sub(p, q)),
                (4, Err(p), Err(q)) => Err(mul(p, q)),
                (5, Err(p), _) => Err(sub(0, p)),
                (2, Ok(x), Err(0)) | (2, Err(0), Ok(x)) | (3, Ok(x), Err(0)) => Ok(x),
                (4, _, Err(0)) | (4, Err(0), _) => Err(0),
                (4, Ok(x), Err(1)) | (4, Err(1), Ok(x)) => Ok(x),
                (2, Ok(x), Ok(y)) => Ok(if ext {
                    format!("extension::add({x}, {y})")
                } else {
                    format!("goldilocks::add({x}, {y})")
                }),
                (3, Ok(x), Ok(y)) => Ok(if ext {
                    format!("extension::sub({x}, {y})")
                } else {
                    format!("goldilocks::sub({x}, {y})")
                }),
                (4, Ok(x), Ok(y)) => Ok(if ext {
                    format!("zcc_mul_ee({x}, {y})")
                } else {
                    format!("goldilocks::mul({x}, {y})")
                }),
                (5, Ok(x), _) => Ok(if ext {
                    format!("extension::neg({x})")
                } else {
                    format!("goldilocks::neg({x})")
                }),
                (2, Ok(x), Err(c)) | (2, Err(c), Ok(x)) => Ok(if ext {
                    format!("zcc_add_eb({x}, {})", k(c))
                } else {
                    format!("goldilocks::add({x}, {})", k(c))
                }),
                (3, Ok(x), Err(c)) => Ok(if ext {
                    format!("zcc_sub_eb({x}, {})", k(c))
                } else {
                    format!("goldilocks::sub({x}, {})", k(c))
                }),
                (3, Err(c), Ok(x)) => Ok(if ext {
                    format!("zcc_sub_be({}, {x})", k(c))
                } else {
                    format!("goldilocks::sub({}, {x})", k(c))
                }),
                (4, Ok(x), Err(c)) | (4, Err(c), Ok(x)) => Ok(if ext {
                    format!("extension::mul_base({x}, {})", k(c))
                } else {
                    format!("goldilocks::mul({x}, {})", k(c))
                }),
                (op, ..) => panic!("unknown fused opcode {op}"),
            };
            reaching[dst] = i;
            match value {
                Err(c) => state[i] = St::Const(c),
                Ok(expr) => {
                    state[i] = St::Expr;
                    let n = format!("v{i}");
                    writeln!(body, "    const {ty} {n} = {expr};").unwrap();
                    local.insert(i, n);
                }
            }
        }
        if outlined {
            body.push_str("}\n");
            out.push_str(&body);
            writeln!(
                out,
                "__device__ __forceinline__ Fe {name}(const {gty} &g, const uint64_t *__restrict__ betas) {{\n    {ty} live[{}];\n    Fe c = extension::zero();",
                self.slots
            )
            .unwrap();
            for n in 0..=pieces {
                writeln!(out, "    {name}_p{n}(g, betas, live, c);").unwrap();
            }
            writeln!(out, "    return c;\n}}").unwrap();
        } else {
            writeln!(
                out,
                "__device__ __forceinline__ Fe {name}(const {gty} &g, const uint64_t *__restrict__ betas) {{\n    Fe c = extension::zero();"
            )
            .unwrap();
            out.push_str(&body);
            writeln!(out, "    return c;\n}}").unwrap();
        }
    }

    fn rust(&self) -> String {
        format!("&{:?}, &{:?}, {}", self.nodes, self.constants, self.slots)
    }
}

/// FNV-1a over the program words, `compiled::key`'s.
fn key(w: &Walk) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |x: u64| {
        for byte in x.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    eat(w.slots as u64);
    eat(w.nodes.len() as u64);
    w.nodes.iter().for_each(|&x| eat(x));
    eat(w.constants.len() as u64);
    w.constants.iter().for_each(|&x| eat(x));
    h
}

/// One table's generated source.
pub struct Unit {
    pub source: PathBuf,
    pub cubin: PathBuf,
}

/// Writes one `.cu` a selected table and `zc_programs.rs` (the programs and
/// their cubins) into `out_dir`; returns the units to compile.
pub fn generate(manifest_dir: &Path, out_dir: &Path) -> Vec<Unit> {
    let dir = manifest_dir.join("zc_programs");
    println!("cargo:rerun-if-changed=zc_codegen.rs");
    println!("cargo:rerun-if-changed=zc_programs");
    println!("cargo:rerun-if-changed=kernels/zc_compiled.cuh");
    // Units of an earlier selection must not linger beside this one's.
    for entry in fs::read_dir(out_dir).into_iter().flatten().flatten() {
        if entry.file_name().to_string_lossy().starts_with("zcc_") {
            fs::remove_file(entry.path()).ok();
        }
    }
    let select = fs::read_to_string(dir.join("SELECT")).expect("zc_programs/SELECT is readable");
    // The test build's extra programs (synthetic walks cut every few steps so
    // their pieces' hand-over is exercised): `#[cfg(test)]` only, never in a
    // production registry.
    let tests = fs::read_to_string(dir.join("TEST")).expect("zc_programs/TEST is readable");
    let mut seen = std::collections::HashSet::new();
    let read = |k: &str| -> Walk {
        let path = dir.join(format!("{k}.zc"));
        println!("cargo:rerun-if-changed={}", path.display());
        let w = Walk::parse(&fs::read_to_string(&path).unwrap());
        assert_eq!(format!("{:016x}", key(&w)), k, "{} key", path.display());
        w
    };
    let mut specs = String::from("static PROGRAMS: &[CompiledProgram] = &[\n");
    let mut cubins = String::from("static CUBINS: &[&[u8]] = &[\n");
    let mut test_specs =
        String::from("#[cfg(test)]\nstatic TEST_PROGRAMS: &[CompiledProgram] = &[\n");
    let mut test_cubins = String::from("#[cfg(test)]\nstatic TEST_CUBINS: &[&[u8]] = &[\n");
    let mut units = Vec::new();
    let rows = select
        .lines()
        .map(|l| (l, false))
        .chain(tests.lines().map(|l| (l, true)));
    for (line, test) in rows {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let mut words = line.split_ascii_whitespace();
        let k = words.next().unwrap();
        let flags = words.next().unwrap_or("");
        let full = read(k);
        assert!(
            words.next().is_none()
                && !flags.is_empty()
                && flags.chars().all(|c| "gsr".contains(c))
                && ["g", "s", "r"]
                    .iter()
                    .all(|f| flags.matches(f).count() <= 1),
            "zc_programs: {k}: bad flags {flags:?} (one each of g, s, r)"
        );
        assert!(seen.insert(k.to_owned()), "zc_programs: {k} twice");
        let (g, s, r) = (
            flags.contains('g'),
            flags.contains('s'),
            flags.contains('r'),
        );
        let split = s.then(|| {
            let text = fs::read_to_string(dir.join(format!("{k}.split"))).unwrap();
            let mut parts = text.split_ascii_whitespace();
            let low = parts.next().unwrap().to_owned();
            let high = parts.next().unwrap().to_owned();
            ((low.clone(), read(&low)), (high.clone(), read(&high)))
        });
        let mut cu = String::new();
        // Steps per outlined piece (`Walk::emit`); a test program is cut every
        // few steps so its pieces' hand-over is exercised.
        let (base_chunk, ext_chunk) = if test { (4, 4) } else { (384, 256) };
        cu.push_str("#include \"zc_compiled.cuh\"\n\n");
        if g {
            full.emit(&mut cu, &format!("zcg_{k}_full_walk"), false, base_chunk);
            writeln!(cu, "ZCC_GRID(zcg_{k}_full, zcg_{k}_full_walk)\n").unwrap();
        }
        if let Some(((_, low), (_, high))) = &split {
            low.emit(&mut cu, &format!("zcg_{k}_low_walk"), false, base_chunk);
            writeln!(cu, "ZCC_GRID(zcg_{k}_low, zcg_{k}_low_walk)\n").unwrap();
            high.emit(&mut cu, &format!("zcg_{k}_high_walk"), false, base_chunk);
            writeln!(cu, "ZCC_GRID(zcg_{k}_high, zcg_{k}_high_walk)\n").unwrap();
        }
        if r {
            full.emit(&mut cu, &format!("zcr_{k}_walk"), true, ext_chunk);
            writeln!(cu, "ZCC_ROUND(zcr_{k}, zcr_{k}_walk)\n").unwrap();
        }
        let source = out_dir.join(format!("zcc_{k}.cu"));
        let cubin = out_dir.join(format!("zcc_{k}.cubin"));
        fs::write(&source, cu).unwrap();
        let rust_split = match &split {
            Some(((lk, low), (hk, high))) => format!(
                "Some([(0x{lk}, {}), (0x{hk}, {})])",
                low.rust(),
                high.rust()
            ),
            None => "None".to_owned(),
        };
        let spec = format!(
            "    CompiledProgram {{ key: 0x{k}, module: {}, nodes: &{:?}, consts: &{:?}, slots: {}, split: {rust_split}, grid_full: {g}, round: {r} }},\n",
            units.len(),
            full.nodes,
            full.constants,
            full.slots
        );
        let bytes = format!("    include_bytes!({:?}),\n", cubin.display().to_string());
        // The test registry is the production one followed by the test rows,
        // so a module index means the same unit in both.
        if !test {
            specs.push_str(&spec);
            cubins.push_str(&bytes);
        }
        test_specs.push_str(&spec);
        test_cubins.push_str(&bytes);
        units.push(Unit { source, cubin });
    }
    let mut text = String::new();
    for part in [specs, cubins, test_specs, test_cubins] {
        text.push_str(&part);
        text.push_str("];\n");
    }
    fs::write(out_dir.join("zc_programs.rs"), text).unwrap();
    units
}
