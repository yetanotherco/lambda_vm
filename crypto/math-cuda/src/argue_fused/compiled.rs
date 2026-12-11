//! The fused zerocheck compiled per table (`zc_codegen.rs`, `zc_programs/`):
//! a session whose live program equals a generated one word for word launches
//! that table's straight-line walks — the grid pass (whole, or its low and
//! high parts) and the later rounds — instead of the interpreter's. Every
//! other session, and every launch without a generated walk, stays on the
//! interpreter: the same sums, so the same proof.
//!
//! The walks are made from the programs exported under `zc_programs/` (see
//! the prover's `tests::zc_compiled_programs` for how they are checked against
//! the tables and regenerated). A program that changed no longer matches and
//! falls back; that test fails until the export is regenerated.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaFunction, CudaModule};

use super::FusedProgram;
use crate::Result;

/// A generated table: the exact words its walks were made from, its module,
/// and which walks exist (`zc_codegen.rs` writes `PROGRAMS` and `CUBINS`).
pub(crate) struct CompiledProgram {
    pub key: u64,
    pub module: usize,
    pub nodes: &'static [u64],
    pub consts: &'static [u64],
    pub slots: usize,
    /// The low and high grid parts: `(key, nodes, consts, slots)` each.
    pub split: Option<[SplitPart; 2]>,
    pub grid_full: bool,
    pub round: bool,
}

/// A grid part: `(key, nodes, consts, slots)`.
pub(crate) type SplitPart = (u64, &'static [u64], &'static [u64], usize);

include!(concat!(env!("OUT_DIR"), "/zc_programs.rs"));

/// FNV-1a over a program's words (`zc_codegen.rs`'s): the generated names.
pub fn key(nodes: &[u64], consts: &[u64], slots: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |w: u64| {
        for byte in w.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    eat(slots as u64);
    eat(nodes.len() as u64);
    nodes.iter().for_each(|&w| eat(w));
    eat(consts.len() as u64);
    consts.iter().for_each(|&w| eat(w));
    h
}

/// The interpreter's later rounds read each constant as three words; the
/// walks embed the base word. They agree only when every ext3 constant is the
/// base one lifted, `[c, 0, 0]`.
fn ext_consts_are_lifted(base: &[u64], ext: &[u64]) -> bool {
    ext.len() == 3 * base.len()
        && base
            .iter()
            .zip(ext.chunks_exact(3))
            .all(|(&c, e)| e == [c, 0, 0])
}

/// The generated program `live` is, if any: the key is only the first filter,
/// every word is compared.
fn find(programs: &[CompiledProgram], live: &FusedProgram<'_>, key: u64) -> Option<usize> {
    if !ext_consts_are_lifted(live.base_consts, live.ext_consts) {
        return None;
    }
    programs.iter().position(|p| {
        p.key == key
            && p.slots == live.num_slots
            && p.nodes == live.nodes
            && p.consts == live.base_consts
    })
}

/// Whether `parts` are the generated split of `program`, in order.
fn split_matches(program: &CompiledProgram, parts: &[FusedProgram<'_>; 2]) -> bool {
    program.split.is_some_and(|walks| {
        walks.iter().zip(parts).all(|(w, p)| {
            w.1 == p.nodes
                && w.2 == p.base_consts
                && w.3 == p.num_slots
                && ext_consts_are_lifted(p.base_consts, p.ext_consts)
        })
    })
}

#[cfg(any(test, feature = "test-faults"))]
thread_local! {
    /// A test's arm: `true` keeps this thread's new sessions on the interpreter.
    static INTERPRETED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with this thread's new sessions on the interpreter (`true`) or on
/// the compiled walks where they exist (`false`). Tests only.
#[cfg(any(test, feature = "test-faults"))]
pub fn with_interpreter<R>(interpreted: bool, f: impl FnOnce() -> R) -> R {
    let before = INTERPRETED.with(|c| c.replace(interpreted));
    let out = f();
    INTERPRETED.with(|c| c.set(before));
    out
}

fn interpreted() -> bool {
    #[cfg(any(test, feature = "test-faults"))]
    if INTERPRETED.with(std::cell::Cell::get) {
        return true;
    }
    false
}

/// Interpreted and compiled grid/round launches so far, process-wide.
static LAUNCHES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(super) fn note_launch(compiled: bool) {
    LAUNCHES[usize::from(compiled)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `(interpreted, compiled)` grid and round launches so far, process-wide.
#[doc(hidden)]
pub fn launches() -> (u64, u64) {
    let read = |i: usize| LAUNCHES[i].load(std::sync::atomic::Ordering::Relaxed);
    (read(0), read(1))
}

/// Module `index` on the current backend, loaded on first use there; `None`
/// when the build had no nvcc (empty cubin).
fn module(index: usize) -> Result<Option<Arc<CudaModule>>> {
    type Modules = Box<[OnceLock<Arc<CudaModule>>]>;
    static MODULES: crate::device::PerBackend<Modules> = crate::device::PerBackend::new();
    let cell = MODULES.current()?;
    let modules = cell.get_or_init(|| (0..CUBINS.len()).map(|_| OnceLock::new()).collect());
    let Some(slot) = modules.get(index) else {
        return Ok(None);
    };
    if let Some(m) = slot.get() {
        return Ok(Some(m.clone()));
    }
    let bytes = CUBINS[index];
    if bytes.is_empty() {
        return Ok(None);
    }
    let be = crate::device::backend()?;
    let loaded = be
        .ctx
        .load_module(cudarc::nvrtc::Ptx::from_binary(bytes.to_vec()))?;
    Ok(Some(slot.get_or_init(|| loaded).clone()))
}

/// A session's compiled walks, from its backend's module.
pub(super) struct Kernels {
    pub grid_full: Option<CudaFunction>,
    pub grid_split: Option<[CudaFunction; 2]>,
    pub round: Option<CudaFunction>,
    program: &'static CompiledProgram,
    _module: Arc<CudaModule>,
}

impl Kernels {
    pub(super) fn load(live: &FusedProgram<'_>) -> Result<Option<Self>> {
        if interpreted() || PROGRAMS.is_empty() {
            return Ok(None);
        }
        let k = key(live.nodes, live.base_consts, live.num_slots);
        let Some(index) = find(PROGRAMS, live, k) else {
            return Ok(None);
        };
        let program = &PROGRAMS[index];
        let Some(module) = module(program.module)? else {
            return Ok(None);
        };
        let name = format!("{:016x}", program.key);
        let function = |f: String| module.load_function(&f);
        Ok(Some(Self {
            grid_full: program
                .grid_full
                .then(|| function(format!("zcg_{name}_full")))
                .transpose()?,
            grid_split: program
                .split
                .map(|_| -> Result<[CudaFunction; 2]> {
                    Ok([
                        function(format!("zcg_{name}_low"))?,
                        function(format!("zcg_{name}_high"))?,
                    ])
                })
                .transpose()?,
            round: program
                .round
                .then(|| function(format!("zcr_{name}")))
                .transpose()?,
            program,
            _module: module,
        }))
    }

    /// Whether `parts` are the generated split parts, in order.
    pub(super) fn matches_split(&self, parts: &[FusedProgram<'_>; 2]) -> bool {
        self.grid_split.is_some() && split_matches(self.program, parts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leak(v: Vec<u64>) -> &'static [u64] {
        Box::leak(v.into_boxed_slice())
    }

    fn lifted(consts: &[u64]) -> Vec<u64> {
        consts.iter().flat_map(|&c| [c, 0, 0]).collect()
    }

    fn live(p: &CompiledProgram, ext: &[u64]) -> FusedProgram<'static> {
        FusedProgram {
            nodes: p.nodes,
            base_consts: p.consts,
            ext_consts: leak(ext.to_vec()),
            betas: &[],
            num_slots: p.slots,
        }
    }

    /// Host only: every generated program is found by its own words and key,
    /// and is not found once any word, length, constant, slot count or ext3
    /// triple differs, even when the candidate keeps the generated key (the
    /// key alone never selects a walk). Split parts match only in order.
    #[test]
    fn only_the_exact_program_selects_its_walks() {
        assert!(!PROGRAMS.is_empty(), "the build generated no program");
        for (i, p) in PROGRAMS.iter().enumerate() {
            let ext = lifted(p.consts);
            assert_eq!(
                key(p.nodes, p.consts, p.slots),
                p.key,
                "{:016x}: key",
                p.key
            );
            assert_eq!(find(PROGRAMS, &live(p, &ext), p.key), Some(i));
            // Different live betas still match: they are a kernel argument.
            let mut with_betas = live(p, &ext);
            with_betas.betas = &[1, 2, 3];
            assert_eq!(find(PROGRAMS, &with_betas, p.key), Some(i));

            let mut nodes = p.nodes.to_vec();
            *nodes.last_mut().unwrap() ^= 1;
            let changed = FusedProgram {
                nodes: leak(nodes),
                ..live(p, &ext)
            };
            assert_eq!(find(PROGRAMS, &changed, p.key), None, "last node");
            let shorter = FusedProgram {
                nodes: &p.nodes[..p.nodes.len() - 2],
                ..live(p, &ext)
            };
            assert_eq!(find(PROGRAMS, &shorter, p.key), None, "length");
            let slots = FusedProgram {
                num_slots: p.slots + 1,
                ..live(p, &ext)
            };
            assert_eq!(find(PROGRAMS, &slots, p.key), None, "slot count");

            if !p.consts.is_empty() {
                let mut consts = p.consts.to_vec();
                consts[0] ^= 1;
                let consts = leak(consts);
                let changed = FusedProgram {
                    base_consts: consts,
                    ext_consts: leak(lifted(consts)),
                    ..live(p, &ext)
                };
                assert_eq!(find(PROGRAMS, &changed, p.key), None, "constant");
                let mut ext2 = ext.clone();
                ext2[1] = 1;
                assert_eq!(find(PROGRAMS, &live(p, &ext2), p.key), None, "ext3 triple");
                assert_eq!(
                    find(PROGRAMS, &live(p, &ext[..ext.len() - 3]), p.key),
                    None,
                    "ext3 length"
                );
            }

            if let Some([low, high]) = p.split {
                let part = |w: SplitPart| FusedProgram {
                    nodes: w.1,
                    base_consts: w.2,
                    ext_consts: leak(lifted(w.2)),
                    betas: &[],
                    num_slots: w.3,
                };
                assert_eq!(key(low.1, low.2, low.3), low.0);
                assert_eq!(key(high.1, high.2, high.3), high.0);
                assert!(split_matches(p, &[part(low), part(high)]));
                assert!(!split_matches(p, &[part(high), part(low)]), "order");
                let mut nodes = high.1.to_vec();
                nodes[0] ^= 1 << 32;
                let mut changed = part(high);
                changed.nodes = leak(nodes);
                assert!(!split_matches(p, &[part(low), changed]), "a part's node");
            }
        }
    }

    /// The generated beta offsets are 64-bit literals (a sparse root index
    /// times three must not wrap a C++ `int`).
    #[test]
    fn generated_beta_offsets_are_64_bit() {
        let out = std::path::Path::new(env!("OUT_DIR"));
        let mut seen = 0;
        for entry in std::fs::read_dir(out).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if name.starts_with("zcc_") && name.ends_with(".cu") {
                let text = std::fs::read_to_string(&path).unwrap();
                assert!(!text.contains(" * 3)"), "{name}: a 32-bit offset");
                assert!(text.contains("betas + "), "{name}: no beta read");
                seen += 1;
            }
        }
        assert_eq!(seen, CUBINS.len(), "one source a program");
    }

    // ── card parity: the compiled walks against the interpreter ────────────

    const P: u64 = 0xFFFF_FFFF_0000_0001;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A field element, carry-sensitive values (near p, near 2^32) often.
        fn fe(&mut self) -> u64 {
            match self.next() % 8 {
                0 => P - 1 - (self.next() % 4),
                1 => 0xFFFF_FFFF - (self.next() % 4),
                2 => self.next() % 3,
                _ => self.next() % P,
            }
        }
        fn fes(&mut self, n: usize) -> Vec<u64> {
            (0..n).map(|_| self.fe()).collect()
        }
    }

    fn canon(v: &[u64]) -> Vec<u64> {
        v.iter().map(|&x| if x >= P { x - P } else { x }).collect()
    }

    /// Factors read, roots, and degree of a lowered program.
    fn shape(nodes: &[u64]) -> (usize, usize, usize) {
        let (mut width, mut roots, mut top) = (1usize, 0usize, 0usize);
        let mut deg = std::collections::HashMap::<usize, usize>::new();
        for n in nodes.chunks_exact(2) {
            let (op, a, b, dst) = (
                n[0] as u32,
                (n[0] >> 32) as usize,
                n[1] as u32,
                (n[1] >> 32) as usize,
            );
            match op {
                0 => {
                    deg.insert(dst, 0);
                }
                1 => {
                    width = width.max(a + 1);
                    deg.insert(dst, 1);
                }
                2 | 3 => {
                    let d = deg[&a].max(deg[&(b as usize)]);
                    deg.insert(dst, d);
                }
                4 => {
                    let d = deg[&a] + deg[&(b as usize)];
                    deg.insert(dst, d);
                }
                5 => {
                    let d = deg[&a];
                    deg.insert(dst, d);
                }
                _ => {
                    if b != u32::MAX {
                        width = width.max(b as usize + 1);
                    }
                    roots = roots.max(dst + 1);
                    top = top.max(deg[&a] + usize::from(b != u32::MAX));
                }
            }
        }
        (width, roots, top)
    }

    /// Every sum one arm makes: the grid's `T`, `U` and corner word, then each
    /// later round's rows at nodes `{0, 2.., d}` and at node 1, to the end.
    #[allow(clippy::too_many_arguments)]
    fn run_arm(
        interpreted: bool,
        p: &CompiledProgram,
        rows: usize,
        stride: u64,
        seed: u64,
    ) -> (Vec<Vec<u64>>, u64) {
        use cudarc::driver::DevicePtr;
        let be = crate::device::backend().expect("a card");
        let stream = be.next_stream();
        let (width, roots, degree) = shape(p.nodes);
        let mut rng = Rng(seed);
        let cells: Vec<u64> = (0..width * rows)
            .flat_map(|_| {
                let v = rng.fe();
                if stride == 3 { vec![v, 0, 0] } else { vec![v] }
            })
            .collect();
        let buffer = crate::device::htod_or_trim(&stream, &cells).unwrap();
        let addresses: Vec<u64> = {
            let (base, _r) = buffer.device_ptr(&stream);
            (0..width)
                .map(|k| base + (k * rows) as u64 * stride * 8)
                .collect()
        };
        let ptrs = crate::device::htod_or_trim(&stream, &addresses).unwrap();
        let view = crate::sumcheck::FactorView {
            stream: &stream,
            ptrs: &ptrs,
            stride,
            rows,
            width,
        };
        let vars = (rows / 4).trailing_zeros() as usize;
        let betas = rng.fes(3 * roots.max(1));
        let ext = lifted(p.consts);
        let program = FusedProgram {
            nodes: p.nodes,
            base_consts: p.consts,
            ext_consts: &ext,
            betas: &betas,
            num_slots: p.slots,
        };
        let coeffs = rng.fes(6);
        let bus = super::super::FusedBus {
            slots: &[0, (width - 1) as u32],
            coeffs: &coeffs,
            constant: [rng.fe(), rng.fe(), rng.fe()],
        };
        let r_tail = rng.fes(3 * vars);
        let rho_tail = rng.fes(3 * vars);
        let mut out = Vec::new();
        let before = launches();
        with_interpreter(interpreted, || {
            let mut zc = super::super::FusedZerocheck::new(
                view,
                program,
                bus,
                &r_tail,
                &rho_tail,
                16,
                8,
                None,
                |be, bytes| be.try_reserve(bytes).ok(),
            )
            .unwrap()
            .expect("room");
            assert_eq!(zc.compiled.is_some(), !interpreted, "dispatch");
            let parts: Option<Vec<(Vec<u64>, Vec<u64>)>> = p
                .split
                .map(|w| w.iter().map(|w| (lifted(w.2), w.1.to_vec())).collect());
            let (t, u, violation) = match (&parts, p.split) {
                (Some(exts), Some([low, high])) => {
                    let part = |w: SplitPart, e: &[u64]| FusedProgram {
                        nodes: w.1,
                        base_consts: w.2,
                        ext_consts: leak(e.to_vec()),
                        betas: &betas,
                        num_slots: w.3,
                    };
                    assert!(
                        zc.prepare_grid_split([part(low, &exts[0].0), part(high, &exts[1].0)])
                            .unwrap()
                    );
                    assert_eq!(zc.compiled_split, !interpreted, "split dispatch");
                    let high_points: Vec<(u32, u32)> = (0..4u32)
                        .flat_map(|a| (0..4u32).map(move |b| (a, b)))
                        .filter(|&(a, b)| a >= 2 || b >= 2)
                        .filter(|pt| !super::super::tests_low_points().contains(pt))
                        .collect();
                    zc.grid(&high_points, false, Some(&super::super::tests_low_points()))
                        .unwrap()
                }
                _ => {
                    let d = degree.max(2) as u32;
                    let points: Vec<(u32, u32)> = (0..=d)
                        .flat_map(|a| (0..=d).map(move |b| (a, b)))
                        .take(super::super::MAX_ROWS / 2)
                        .collect();
                    zc.grid(&points, false, None).unwrap()
                }
            };
            out.push(canon(&t));
            out.push(canon(&u));
            out.push(vec![violation.unwrap_or(u64::MAX)]);
            let mut w = [0u64; 12];
            w.iter_mut().for_each(|x| *x = rng.fe());
            let mut ch = [0u64; 6];
            ch.iter_mut().for_each(|x| *x = rng.fe());
            zc.fold2(&w, &ch).unwrap();
            let nodes: Vec<u32> = std::iter::once(0).chain(2..=degree.max(2) as u32).collect();
            while zc.len() >= 2 {
                out.push(canon(&zc.round(&nodes).unwrap()));
                out.push(canon(&zc.round(&[1]).unwrap()));
                let s = [rng.fe(), rng.fe(), rng.fe()];
                let more = zc.len() / 2 >= 2;
                zc.fold(&s, more).unwrap();
            }
            out.push(canon(&zc.values().unwrap().concat()));
        });
        let after = launches();
        let compiled = after.1 - before.1;
        (out, compiled)
    }

    /// Card: every generated program, at a small and a multi-chunk height,
    /// with base (stride 1) and lifted (stride 3) factors: the compiled arm,
    /// run first on fresh storage, makes every sum the interpreter makes, and
    /// it ran its compiled kernels. Fails at the first difference.
    #[test]
    #[ignore = "card: compiled zerocheck parity"]
    fn compiled_walks_make_the_interpreters_sums() {
        let mut checked = 0;
        for (i, p) in PROGRAMS.iter().enumerate() {
            for (rows, stride) in [(1usize << 6, 1u64), (1 << 11, 3), (1 << 13, 1)] {
                let seed = 0x9E37_79B9 ^ (i as u64) << 20 ^ rows as u64 ^ stride;
                let (compiled, n) = run_arm(false, p, rows, stride, seed);
                let (interp, m) = run_arm(true, p, rows, stride, seed);
                assert!(n > 0, "{:016x}: no compiled launch", p.key);
                assert_eq!(
                    m, 0,
                    "{:016x}: the interpreter arm ran compiled walks",
                    p.key
                );
                assert_eq!(compiled.len(), interp.len());
                for (j, (a, b)) in compiled.iter().zip(&interp).enumerate() {
                    assert_eq!(
                        a, b,
                        "{:016x} rows {rows} stride {stride}: sums #{j} differ",
                        p.key
                    );
                }
                checked += 1;
            }
        }
        eprintln!(
            "compiled zerocheck parity: {checked} cases, {} programs",
            PROGRAMS.len()
        );
    }
}
