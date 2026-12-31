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

use crate::EXT_DEGREE;

use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaFunction, CudaModule};

use super::FusedProgram;
use crate::device::Backend;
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

/// The generated programs: the selected tables', and in a test build the
/// test programs after them (`zc_programs/TEST`).
#[cfg(not(test))]
fn programs() -> &'static [CompiledProgram] {
    PROGRAMS
}

#[cfg(test)]
fn programs() -> &'static [CompiledProgram] {
    TEST_PROGRAMS
}

#[cfg(not(test))]
fn cubins() -> &'static [&'static [u8]] {
    CUBINS
}

#[cfg(test)]
fn cubins() -> &'static [&'static [u8]] {
    TEST_CUBINS
}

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

/// The generated walks embed a base word for each constant. The interpreter
/// reads the same constant as an extension element with zero upper limbs.
fn ext_consts_are_lifted(base: &[u64], ext: &[u64]) -> bool {
    ext.len() == EXT_DEGREE * base.len()
        && base
            .iter()
            .zip(ext.chunks_exact(EXT_DEGREE))
            .all(|(&c, e)| e[0] == c && e[1..].iter().all(|&limb| limb == 0))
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

/// A program's walks, loaded from its module on one backend.
#[derive(Clone)]
struct Loaded {
    grid_full: Option<CudaFunction>,
    grid_split: Option<[CudaFunction; 2]>,
    round: Option<CudaFunction>,
    _module: Arc<CudaModule>,
}

fn load_walks(be: &Backend, program: &CompiledProgram) -> crate::Result<Option<Loaded>> {
    let bytes = cubins()[program.module];
    if bytes.is_empty() {
        return Ok(None);
    }
    let module = be
        .ctx
        .load_module(cudarc::nvrtc::Ptx::from_binary(bytes.to_vec()))?;
    let name = format!("{:016x}", program.key);
    let function = |f: String| module.load_function(&f);
    Ok(Some(Loaded {
        grid_full: program
            .grid_full
            .then(|| function(format!("zcg_{name}_full")))
            .transpose()?,
        grid_split: program
            .split
            .map(|_| -> crate::Result<[CudaFunction; 2]> {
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
        _module: module.clone(),
    }))
}

/// Program `index`'s walks on `be`, loaded on first use there: one load a
/// backend and program (the slot's lock serializes a cold load). `None` when
/// the build had no nvcc (empty cubin) or the module or a walk failed to load
/// on this backend (said once; its sessions interpret).
fn walks(be: &'static Backend, index: usize) -> Option<Loaded> {
    type Slots = Box<[Mutex<Option<Option<Loaded>>>]>;
    static MODULES: crate::device::PerBackend<Slots> = crate::device::PerBackend::new();
    let slots = MODULES
        .of(be)
        .get_or_init(|| (0..programs().len()).map(|_| Mutex::new(None)).collect());
    let mut slot = slots[index].lock().unwrap_or_else(|e| e.into_inner());
    slot.get_or_insert_with(|| {
        let program = &programs()[index];
        load_walks(be, program).unwrap_or_else(|error| {
            eprintln!(
                "[gpu] compiled zerocheck {:016x} on card {}: not loaded ({error:?}); its \
                 sessions interpret",
                program.key,
                be.ordinal()
            );
            None
        })
    })
    .clone()
}

/// Scratch (J-1): the sessions opened so far by program key and by whether
/// they run compiled walks.
pub static SESSIONS: Mutex<std::collections::BTreeMap<(u64, bool), u64>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A session's compiled walks, from its backend's module.
pub(super) struct Kernels {
    pub grid_full: Option<CudaFunction>,
    pub grid_split: Option<[CudaFunction; 2]>,
    pub round: Option<CudaFunction>,
    program: &'static CompiledProgram,
    _module: Arc<CudaModule>,
}

impl Kernels {
    /// The walks of `live`'s program on `be` (the session's backend), if the
    /// build generated them and they loaded there; otherwise the session
    /// interprets.
    pub(super) fn load(be: &'static Backend, live: &FusedProgram<'_>) -> Option<Self> {
        if interpreted() || programs().is_empty() {
            return None;
        }
        let k = key(live.nodes, live.base_consts, live.num_slots);
        let found = find(programs(), live, k).and_then(|index| Some((index, walks(be, index)?)));
        if let Ok(mut seen) = SESSIONS.lock() {
            *seen.entry((k, found.is_some())).or_insert(0) += 1;
        }
        let (index, walks) = found?;
        Some(Self {
            grid_full: walks.grid_full,
            grid_split: walks.grid_split,
            round: walks.round,
            program: &programs()[index],
            _module: walks._module,
        })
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
        consts
            .iter()
            .flat_map(|&c| {
                let mut out = [0; EXT_DEGREE];
                out[0] = c;
                out
            })
            .collect()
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
        // The production registry is the test one's prefix; the test rows
        // (`zc_programs/TEST`) are not in it.
        assert!(TEST_PROGRAMS.len() > PROGRAMS.len());
        assert_eq!(CUBINS.len(), PROGRAMS.len());
        assert_eq!(TEST_CUBINS.len(), TEST_PROGRAMS.len());
        for (p, t) in PROGRAMS.iter().zip(TEST_PROGRAMS) {
            assert_eq!((p.key, p.module), (t.key, t.module));
        }
        for t in &TEST_PROGRAMS[PROGRAMS.len()..] {
            assert!(PROGRAMS.iter().all(|p| p.key != t.key), "{:016x}", t.key);
        }
        let all = programs();
        for (i, p) in all.iter().enumerate() {
            let ext = lifted(p.consts);
            assert_eq!(
                key(p.nodes, p.consts, p.slots),
                p.key,
                "{:016x}: key",
                p.key
            );
            assert_eq!(find(all, &live(p, &ext), p.key), Some(i));
            // Different live betas still match: they are a kernel argument.
            let mut with_betas = live(p, &ext);
            with_betas.betas = &[1, 2, 3];
            assert_eq!(find(all, &with_betas, p.key), Some(i));

            let mut nodes = p.nodes.to_vec();
            *nodes.last_mut().unwrap() ^= 1;
            let changed = FusedProgram {
                nodes: leak(nodes),
                ..live(p, &ext)
            };
            assert_eq!(find(all, &changed, p.key), None, "last node");
            let shorter = FusedProgram {
                nodes: &p.nodes[..p.nodes.len() - 2],
                ..live(p, &ext)
            };
            assert_eq!(find(all, &shorter, p.key), None, "length");
            let slots = FusedProgram {
                num_slots: p.slots + 1,
                ..live(p, &ext)
            };
            assert_eq!(find(all, &slots, p.key), None, "slot count");

            if !p.consts.is_empty() {
                let mut consts = p.consts.to_vec();
                consts[0] ^= 1;
                let consts = leak(consts);
                let changed = FusedProgram {
                    base_consts: consts,
                    ext_consts: leak(lifted(consts)),
                    ..live(p, &ext)
                };
                assert_eq!(find(all, &changed, p.key), None, "constant");
                let mut ext2 = ext.clone();
                ext2[1] = 1;
                assert_eq!(find(all, &live(p, &ext2), p.key), None, "extension value");
                assert_eq!(
                    find(all, &live(p, &ext[..ext.len() - EXT_DEGREE]), p.key),
                    None,
                    "extension length"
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
                assert!(
                    !text.contains(&format!(" * {EXT_DEGREE})")),
                    "{name}: a 32-bit offset"
                );
                assert!(text.contains("betas + "), "{name}: no beta read");
                seen += 1;
            }
        }
        assert_eq!(seen, TEST_CUBINS.len(), "one source a program");
    }

    // ── card parity: the compiled walks against the interpreter ────────────

    use super::super::probe::{Kind, SENTINEL};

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

    fn fadd(a: u64, b: u64) -> u64 {
        ((a as u128 + b as u128) % P as u128) as u64
    }
    fn fmul(a: u64, b: u64) -> u64 {
        ((a as u128 * b as u128) % P as u128) as u64
    }
    fn fneg(a: u64) -> u64 {
        (P - a % P) % P
    }
    fn finv(a: u64) -> u64 {
        let (mut base, mut e, mut out) = (a % P, P - 2, 1u64);
        while e > 0 {
            if e & 1 == 1 {
                out = fmul(out, base);
            }
            base = fmul(base, base);
            e >>= 1;
        }
        out
    }

    /// Each root's base value on one row `v` (the interpreter's node loop).
    fn roots_at(p: &CompiledProgram, v: &[u64]) -> Vec<u64> {
        let mut slots = vec![0u64; p.slots.max(1)];
        let mut roots = Vec::new();
        for n in p.nodes.chunks_exact(2) {
            let (op, a, b, dst) = (
                n[0] as u32,
                (n[0] >> 32) as usize,
                n[1] as u32,
                (n[1] >> 32) as usize,
            );
            let value = match op {
                0 => p.consts[a],
                1 => v[a],
                2 => fadd(slots[a], slots[b as usize]),
                3 => fadd(slots[a], fneg(slots[b as usize])),
                4 => fmul(slots[a], slots[b as usize]),
                5 => fneg(slots[a]),
                _ => {
                    let mut x = slots[a];
                    if b != u32::MAX {
                        x = fmul(x, v[b as usize]);
                    }
                    if roots.len() <= dst {
                        roots.resize(dst + 1, 0);
                    }
                    roots[dst] = fadd(roots[dst], x);
                    continue;
                }
            };
            slots[dst] = value % P;
        }
        roots
    }

    /// The corner value `Σ β_i·root_i` (ext3) of a row.
    fn corner_value(roots: &[u64], betas: &[u64]) -> [u64; EXT_DEGREE] {
        let mut c = [0u64; EXT_DEGREE];
        for (i, &r) in roots.iter().enumerate() {
            for (j, c) in c.iter_mut().enumerate() {
                *c = fadd(*c, fmul(betas[EXT_DEGREE * i + j], r));
            }
        }
        c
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

    /// The factor rows of a case.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Rows {
        /// Every row random.
        Random,
        /// Every row the same, the betas solved so every corner is zero: no
        /// violation.
        Satisfied,
        /// As `Satisfied`, but row `2q + 7` (corner (1, 0) of group 7) is
        /// random: the first violation is that row.
        LateViolation,
    }

    /// One arm's result: every sum it made, every walk launch's partials, its
    /// successful launches by kind and path, and the card it ran on.
    struct Arm {
        sums: Vec<Vec<u64>>,
        violation: Option<u64>,
        partials: Vec<(Kind, Vec<u64>)>,
        launches: [[u64; 2]; 4],
        rounds: u64,
        ordinal: usize,
        device: String,
    }

    /// One session from deterministic inputs on this thread's backend: the
    /// grid (the production split order with a split, else the whole grid
    /// `{0..d}²` with its corners checked), with a second bus, both folds, and
    /// every later round at nodes `{0, 2.., d}` and at node 1, to the end.
    fn run_arm(
        interpreted: bool,
        p: &CompiledProgram,
        rows: usize,
        stride: u64,
        seed: u64,
        mode: Rows,
    ) -> Arm {
        run_arm_switching(interpreted, p, rows, stride, seed, mode, None)
    }

    /// [`run_arm`]; with `switch`, the thread's role moves to that indexed
    /// backend inside the constructor's reservation callback (after the stream
    /// check) and stays there for the whole session.
    fn run_arm_switching(
        interpreted: bool,
        p: &CompiledProgram,
        rows: usize,
        stride: u64,
        seed: u64,
        mode: Rows,
        switch: Option<usize>,
    ) -> Arm {
        use cudarc::driver::DevicePtr;
        let be = crate::device::backend().expect("a card");
        let stream = be.next_stream();
        let (width, roots, degree) = shape(p.nodes);
        let q = rows / 4;
        let mut rng = Rng(seed);
        let row: Vec<u64> = rng.fes(width);
        let late = 2 * q + 7;
        let cells: Vec<u64> = (0..width * rows)
            .flat_map(|e| {
                let (k, r) = (e / rows, e % rows);
                let v = match mode {
                    Rows::Random => rng.fe(),
                    Rows::LateViolation if r == late => rng.fe(),
                    _ => row[k],
                };
                let mut cell = vec![0; stride as usize];
                cell[0] = v;
                cell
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
        let mut betas = rng.fes(EXT_DEGREE * roots.max(1));
        if mode != Rows::Random {
            // Solve one root's beta (each limb) so the repeated row's corner
            // value is zero.
            let r = roots_at(p, &row);
            if let Some(pivot) = r.iter().position(|&x| x != 0) {
                for j in 0..EXT_DEGREE {
                    betas[EXT_DEGREE * pivot + j] = 0;
                    let rest = corner_value(&r, &betas)[j];
                    betas[EXT_DEGREE * pivot + j] = fmul(fneg(rest), finv(r[pivot]));
                }
            }
            assert_eq!(corner_value(&r, &betas), [0; EXT_DEGREE], "the solved row");
        }
        let ext = lifted(p.consts);
        let program = FusedProgram {
            nodes: p.nodes,
            base_consts: p.consts,
            ext_consts: &ext,
            betas: &betas,
            num_slots: p.slots,
        };
        let coeffs = rng.fes(2 * EXT_DEGREE);
        let bus = super::super::FusedBus {
            slots: &[0, (width - 1) as u32],
            coeffs: &coeffs,
            constant: std::array::from_fn(|_| rng.fe()),
        };
        let coeffs2 = rng.fes(2 * EXT_DEGREE);
        let rho2 = rng.fes(EXT_DEGREE * vars);
        let second = super::super::SecondBus {
            bus: super::super::FusedBus {
                slots: &[(width / 2) as u32, 0],
                coeffs: &coeffs2,
                constant: std::array::from_fn(|_| rng.fe()),
            },
            rho_tail: &rho2,
        };
        let r_tail = rng.fes(EXT_DEGREE * vars);
        let rho_tail = rng.fes(EXT_DEGREE * vars);
        let mut sums = Vec::new();
        let role = crate::device::current_role();
        let (violation, probe, rounds) = with_interpreter(interpreted, || {
            let mut zc = super::super::FusedZerocheck::new(
                view,
                program,
                bus,
                &r_tail,
                &rho_tail,
                16,
                8,
                Some(second),
                |be, bytes| {
                    if let Some(index) = switch {
                        let to = crate::device::card_set().started(index).expect("started");
                        crate::device::set_thread_role(crate::device::DeviceRole::Card(
                            crate::device::CardId::of(to),
                        ));
                    }
                    be.try_reserve(bytes).ok()
                },
            )
            .unwrap()
            .expect("room");
            assert!(std::ptr::eq(zc.be, be), "the session's backend");
            assert!(
                Arc::ptr_eq(zc.stream.context(), &be.ctx),
                "the session's stream"
            );
            assert_eq!(zc.compiled.is_some(), !interpreted, "dispatch");
            zc.probe.capture = true;
            let split = p.split.filter(|_| mode == Rows::Random);
            let queued = match split {
                Some([low, high]) => {
                    let part = |w: SplitPart| FusedProgram {
                        nodes: w.1,
                        base_consts: w.2,
                        ext_consts: leak(lifted(w.2)),
                        betas: &betas,
                        num_slots: w.3,
                    };
                    assert!(zc.prepare_grid_split([part(low), part(high)]).unwrap());
                    assert_eq!(zc.compiled_split, !interpreted, "split dispatch");
                    // Production's order (`gpu_fused`): every non-corner
                    // point of the cubic grid high, the five low after them.
                    let high_points: Vec<(u32, u32)> = (0..=3u32)
                        .flat_map(|a| (0..=3u32).map(move |b| (a, b)))
                        .filter(|&(a, b)| a >= 2 || b >= 2)
                        .collect();
                    assert_eq!(high_points.len(), 12);
                    let low = super::super::tests_low_points();
                    zc.grid_queue(&high_points, false, Some(&low), true)
                        .unwrap()
                }
                None => {
                    let d = degree.max(2) as u32;
                    let points: Vec<(u32, u32)> =
                        (0..=d).flat_map(|a| (0..=d).map(move |b| (a, b))).collect();
                    assert!(
                        points.len() <= super::super::MAX_ROWS,
                        "{:016x}: grid",
                        p.key
                    );
                    zc.grid_queue(&points, false, None, true).unwrap()
                }
            };
            let grid = zc.grid_read(queued).unwrap();
            sums.push(canon(&grid.t));
            sums.push(canon(&grid.u));
            sums.push(canon(&grid.second.expect("the second bus")));
            sums.push(vec![grid.violation.unwrap_or(u64::MAX)]);
            let mut w = [0u64; 4 * EXT_DEGREE];
            w.iter_mut().for_each(|x| *x = rng.fe());
            let mut ch = [0u64; 2 * EXT_DEGREE];
            ch.iter_mut().for_each(|x| *x = rng.fe());
            zc.fold2(&w, &ch).unwrap();
            let nodes: Vec<u32> = std::iter::once(0).chain(2..=degree.max(2) as u32).collect();
            let mut rounds = 0;
            while zc.len() >= 2 {
                sums.push(canon(&zc.round(&nodes).unwrap()));
                sums.push(canon(&zc.round(&[1]).unwrap()));
                rounds += 1;
                let s = std::array::from_fn(|_| rng.fe());
                let more = zc.len() / 2 >= 2;
                zc.fold(&s, more).unwrap();
            }
            sums.push(canon(&zc.values().unwrap().concat()));
            zc.stream.synchronize().unwrap();
            let violation = grid.violation;
            let probe = std::mem::take(&mut zc.probe);
            (violation, probe, rounds)
        });
        crate::device::set_thread_role(role);
        Arm {
            sums,
            violation,
            partials: probe.partials,
            launches: probe.launches,
            rounds,
            ordinal: be.ordinal(),
            device: format!("{:?}", be.ctx.uuid().map(|u| u.bytes)),
        }
    }

    /// The walk launches a case must have made, on its path.
    fn expect_launches(p: &CompiledProgram, arm: &Arm, compiled: bool, split: bool, what: &str) {
        let path = usize::from(compiled);
        let other = usize::from(!compiled);
        let want = |kind: Kind| -> u64 {
            match kind {
                Kind::Full => u64::from(!split),
                Kind::Low | Kind::High => u64::from(split),
                Kind::Round => 2 * arm.rounds,
            }
        };
        for kind in [Kind::Full, Kind::Low, Kind::High, Kind::Round] {
            let has_walk = match kind {
                Kind::Full => p.grid_full,
                Kind::Low | Kind::High => p.split.is_some(),
                Kind::Round => p.round,
            };
            let n = arm.launches[kind as usize];
            if compiled && !has_walk {
                // No walk for this kind: the interpreter's launch.
                assert_eq!(n, [want(kind), 0], "{what}: {kind:?}");
            } else {
                assert_eq!(n[path], want(kind), "{what}: {kind:?} launches");
                assert_eq!(n[other], 0, "{what}: {kind:?} on the other path");
            }
        }
        assert!(arm.rounds > 0, "{what}: no later round");
    }

    /// Every sum and every active partial of `a` equals `b`'s, canonically.
    fn same(a: &Arm, b: &Arm, what: &str) {
        assert_eq!(a.sums.len(), b.sums.len(), "{what}: sums");
        for (j, (x, y)) in a.sums.iter().zip(&b.sums).enumerate() {
            assert_eq!(x, y, "{what}: sums #{j} differ");
        }
        assert_eq!(a.violation, b.violation, "{what}: corner");
        assert_eq!(a.partials.len(), b.partials.len(), "{what}: walk launches");
        for (j, ((ka, x), (kb, y))) in a.partials.iter().zip(&b.partials).enumerate() {
            assert_eq!(ka, kb, "{what}: launch #{j} kind");
            assert_eq!(x.len(), y.len(), "{what}: launch #{j} shape");
            assert_eq!(
                canon(x),
                canon(y),
                "{what}: launch #{j} ({ka:?}) partials differ"
            );
        }
    }

    /// The interpreter's own partials: every active block stored (no
    /// sentinel triple left), so the comparison above sees every store.
    fn every_block_stored(arm: &Arm, what: &str) {
        for (j, (kind, x)) in arm.partials.iter().enumerate() {
            assert!(
                x.chunks_exact(3).all(|t| t != [SENTINEL; 3]),
                "{what}: launch #{j} ({kind:?}) left a block unstored"
            );
        }
    }

    /// One case on this thread's card: the compiled arm (first, so it inherits
    /// nothing) and the forced interpreter on the same inputs. Returns the
    /// compiled arm.
    fn case(p: &CompiledProgram, rows: usize, stride: u64, seed: u64, mode: Rows) -> Arm {
        let what = format!("{:016x} rows {rows} stride {stride} {mode:?}", p.key);
        let compiled = run_arm(false, p, rows, stride, seed, mode);
        let interp = run_arm(true, p, rows, stride, seed, mode);
        let split = p.split.is_some() && mode == Rows::Random;
        expect_launches(p, &compiled, true, split, &format!("{what} compiled"));
        expect_launches(p, &interp, false, split, &format!("{what} interpreter"));
        every_block_stored(&interp, &what);
        same(&compiled, &interp, &what);
        assert_eq!(
            (compiled.ordinal, &compiled.device),
            (interp.ordinal, &interp.device)
        );
        match mode {
            Rows::Random => {}
            Rows::Satisfied => assert_eq!(compiled.violation, None, "{what}: violation"),
            Rows::LateViolation => {
                assert_eq!(
                    compiled.violation,
                    Some((2 * (rows / 4) + 7) as u64),
                    "{what}"
                )
            }
        }
        compiled
    }

    /// Whether this build compiled the walks (a build without nvcc embeds
    /// empty cubins and has no card to run them on).
    fn native_walks() -> bool {
        let native = cubins().iter().filter(|c| !c.is_empty()).count();
        assert!(native == 0 || native == cubins().len(), "some cubins empty");
        native > 0
    }

    /// Card (a native build requires one): every generated program, at a
    /// small and a multi-chunk height, with base (stride 1) and lifted
    /// (stride 3) factors and a second bus. A split program runs production's
    /// order (twelve high points, five low); a whole-grid one runs `{0..d}²`
    /// with its corners checked on random rows, on rows that satisfy every
    /// corner (no violation) and on rows whose first violation is a later row.
    /// Each case's compiled arm makes the interpreter's every sum, corner
    /// word and per-block partial (set to a sentinel before each launch), and
    /// both arms make exactly their expected launches by kind.
    #[test]
    fn compiled_walks_make_the_interpreters_sums() {
        assert!(!PROGRAMS.is_empty(), "the build generated no program");
        if !native_walks() {
            eprintln!("compiled zerocheck parity: no nvcc in this build, nothing to run");
            return;
        }
        let mut checked = 0;
        for (i, p) in programs().iter().enumerate() {
            let modes: &[Rows] = if p.grid_full {
                &[Rows::Random, Rows::Satisfied, Rows::LateViolation]
            } else {
                &[Rows::Random]
            };
            for (rows, stride) in [
                (1usize << 6, 1u64),
                (1 << 11, EXT_DEGREE as u64),
                (1 << 13, 1),
            ] {
                for &mode in modes {
                    let seed = 0x9E37_79B9 ^ (i as u64) << 20 ^ rows as u64 ^ stride;
                    case(p, rows, stride, seed, mode);
                    checked += 1;
                }
            }
        }
        let full = programs().iter().filter(|p| p.grid_full).count();
        assert_eq!(checked, 3 * (programs().len() + 2 * full));
        eprintln!(
            "compiled zerocheck parity: {checked} cases, {} programs",
            programs().len()
        );
    }

    /// ★ Two physical cards in one process (`LAMBDA_VM_CARDS=0,1` on a box
    /// with two GPUs): a production split key warmed on card A, then run on
    /// card B, then on A again; a whole-grid key entered cold on both cards at
    /// once. Every run makes its own card's forced-interpreter sums and
    /// partials and the other card's, with successful high, low and round
    /// compiled launches (or full and round) on each card.
    #[test]
    #[ignore = "two physical cards: LAMBDA_VM_CARDS=0,1"]
    fn compiled_walks_on_two_physical_cards() {
        use crate::device::{card_set, in_indexed_card, indexed_card_ready};
        assert!(native_walks(), "a native build");
        let registry = card_set();
        assert_eq!(registry.configured_indices().unwrap(), Some(vec![0, 1]));
        assert!(indexed_card_ready(0) && indexed_card_ready(1));
        let (a, b) = (registry.started(0).unwrap(), registry.started(1).unwrap());
        assert_ne!(a.ordinal(), b.ordinal(), "two CUDA ordinals");
        assert_ne!(
            format!("{:?}", a.ctx.uuid().unwrap().bytes),
            format!("{:?}", b.ctx.uuid().unwrap().bytes),
            "two physical devices"
        );
        assert!(!Arc::ptr_eq(&a.ctx, &b.ctx));
        let split = PROGRAMS
            .iter()
            .find(|p| p.split.is_some() && p.round)
            .expect("a split program");
        let full = PROGRAMS
            .iter()
            .find(|p| p.grid_full && p.round)
            .expect("a whole-grid program");
        let on = |card: usize, p: &CompiledProgram, rows, stride, mode| {
            let arm = in_indexed_card(card, || case(p, rows, stride, 0x5EED ^ rows as u64, mode));
            let be = registry.started(card).unwrap();
            assert_eq!(arm.ordinal, be.ordinal(), "card {card}: ran elsewhere");
            arm
        };
        let mut lines = Vec::new();
        for (rows, stride) in [(1usize << 11, EXT_DEGREE as u64), (1 << 13, 1)] {
            let warm = on(0, split, rows, stride, Rows::Random);
            let other = on(1, split, rows, stride, Rows::Random);
            let again = on(0, split, rows, stride, Rows::Random);
            same(&warm, &other, "split: card A vs card B");
            same(&warm, &again, "split: card A twice");
            assert_ne!(warm.ordinal, other.ordinal);
            for (arm, card) in [(&warm, "A"), (&other, "B"), (&again, "A")] {
                let l = arm.launches;
                assert!(
                    l[Kind::High as usize][1] == 1
                        && l[Kind::Low as usize][1] == 1
                        && l[Kind::Round as usize][1] > 0,
                    "split on card {card}: {l:?}"
                );
                lines.push(format!(
                    "split {:016x} rows {rows} card {card} (ordinal {}): high {} low {} round {} compiled",
                    split.key,
                    arm.ordinal,
                    l[Kind::High as usize][1],
                    l[Kind::Low as usize][1],
                    l[Kind::Round as usize][1]
                ));
            }
            // Cold on both cards at once (the first rows only: later ones are warm).
            let [x, y] = std::thread::scope(|s| {
                [0usize, 1]
                    .map(|card| s.spawn(move || on(card, full, rows, stride, Rows::LateViolation)))
                    .map(|h| h.join().unwrap())
            });
            same(&x, &y, "whole grid: card A vs card B");
            assert_ne!(x.ordinal, y.ordinal);
            for (arm, card) in [(&x, "A"), (&y, "B")] {
                let l = arm.launches;
                assert!(l[Kind::Full as usize][1] == 1 && l[Kind::Round as usize][1] > 0);
                lines.push(format!(
                    "full {:016x} rows {rows} card {card} (ordinal {}): full {} round {} compiled, first violation {:?}",
                    full.key,
                    arm.ordinal,
                    l[Kind::Full as usize][1],
                    l[Kind::Round as usize][1],
                    arm.violation
                ));
            }
        }
        for line in lines {
            eprintln!("two-card: {line}");
        }
        eprintln!(
            "two-card compiled zerocheck: PASS (cards {} and {})",
            a.ordinal(),
            b.ordinal()
        );
    }

    /// ★ A session keeps the backend it resolved at setup: the thread's role
    /// moves to another healthy backend inside the reservation callback (after
    /// the stream check) and stays there, yet every weight expansion and every
    /// launch of the session is its owner's, and its sums are the reference's.
    /// Two backends, aliases of one card suffice:
    /// `LAMBDA_VM_CARDS=0,0 LAMBDA_VM_CARD_ALIASES=1` (or `0,1`).
    #[test]
    #[ignore = "two backends: LAMBDA_VM_CARDS=0,0 LAMBDA_VM_CARD_ALIASES=1"]
    fn a_role_change_during_setup_keeps_the_sessions_owner() {
        use crate::device::{card_set, in_indexed_card, indexed_card_ready, owner_probe};
        assert!(native_walks(), "a native build");
        let registry = card_set();
        assert_eq!(registry.configured_indices().unwrap(), Some(vec![0, 1]));
        assert!(indexed_card_ready(0) && indexed_card_ready(1));
        let p = PROGRAMS
            .iter()
            .find(|p| p.split.is_some() && p.round)
            .expect("a split program");
        for (owner, other) in [(0usize, 1usize), (1, 0)] {
            let (rows, stride, seed) = (1usize << 11, EXT_DEGREE as u64, 0xA11A5 ^ owner as u64);
            in_indexed_card(owner, || {
                owner_probe::take();
                let switched =
                    run_arm_switching(false, p, rows, stride, seed, Rows::Random, Some(other));
                let seen = owner_probe::take();
                assert_eq!(
                    crate::device::current_role(),
                    crate::device::DeviceRole::Card(crate::device::CardId::of(
                        registry.started(owner).unwrap()
                    )),
                    "the role restored"
                );
                // r, rho and the second bus's rho: three expansions, all the owner's.
                assert!(seen.len() >= 3, "the weight expansions: {seen:?}");
                assert!(seen.iter().all(|&i| i == owner), "owner {owner}: {seen:?}");
                let reference = run_arm(true, p, rows, stride, seed, Rows::Random);
                expect_launches(p, &switched, true, true, "switched");
                expect_launches(p, &reference, false, true, "reference");
                same(&switched, &reference, "a role change during setup");
            });
        }
        eprintln!("role change during setup: the session kept its owner on both backends");
    }
}
