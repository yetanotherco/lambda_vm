//! The fused zerocheck compiled per table (`zc_codegen.rs`, `zc_programs/`):
//! a session whose live program equals an exported one word for word launches
//! that table's straight-line walks (grid pass and later rounds) instead of the
//! interpreter's. Every other session stays on the interpreter.
//!
//! Measurement words (PoC, to be deleted once the A/B is read):
//! - `LAMBDA_VM_ZC_COMPILED=0` keeps every session on the interpreter.
//! - `LAMBDA_VM_ZC_XCHECK=1` runs the interpreter and then the compiled walk on
//!   each compiled launch and compares the sums limb for limb.
//! - `LAMBDA_VM_ZC_EXPORT=<dir>` writes every distinct live program to `<dir>`
//!   (the generator's input) and, per session, its launches' event-timed
//!   kernel seconds to `<dir>/stats-<pid>.tsv`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaEvent, CudaFunction, CudaModule, CudaStream};

use crate::Result;

/// FNV-1a over the program words: the export's file name and the census key.
pub(crate) fn key(nodes: &[u64], consts: &[u64], slots: usize) -> u64 {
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

pub(super) fn export_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var_os("LAMBDA_VM_ZC_EXPORT").map(|d| {
            let d = PathBuf::from(d);
            std::fs::create_dir_all(&d).ok();
            d
        })
    })
    .as_ref()
}

/// Writes a program as `<key>.zc` (slots, node words, constant words) once.
pub(super) fn export(nodes: &[u64], consts: &[u64], slots: usize) -> u64 {
    let k = key(nodes, consts, slots);
    if let Some(dir) = export_dir() {
        let path = dir.join(format!("{k:016x}.zc"));
        if !path.exists() {
            let mut text = format!("{slots}\n");
            for w in nodes {
                write!(text, "{w:x} ").unwrap();
            }
            text.push('\n');
            for w in consts {
                write!(text, "{w:x} ").unwrap();
            }
            text.push('\n');
            let tmp = dir.join(format!("{k:016x}.zc.{}", std::process::id()));
            if std::fs::write(&tmp, text).is_ok() {
                std::fs::rename(&tmp, &path).ok();
            }
        }
    }
    k
}

/// The split parts of a full program, recorded once.
pub(super) fn export_split(full: u64, low: u64, high: u64) {
    if let Some(dir) = export_dir() {
        let path = dir.join(format!("{full:016x}.split"));
        if !path.exists() {
            std::fs::write(&path, format!("{low:016x} {high:016x}\n")).ok();
        }
    }
}

/// Launch kinds the census tells apart.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Kind {
    GridFull,
    GridLow,
    GridHigh,
    Round,
}

/// One session's timed launches, resolved once its stream is idle.
#[derive(Default)]
pub(super) struct Timing {
    pending: Vec<(CudaEvent, CudaEvent, u64, Kind, u64, bool)>,
    /// `(key, kind, compiled)` → (launches, work = indices × rows × steps, seconds).
    done: HashMap<(u64, Kind, bool), (u64, u64, f64)>,
}

impl Timing {
    pub(super) fn on() -> bool {
        export_dir().is_some()
    }

    pub(super) fn start(stream: &Arc<CudaStream>) -> Option<CudaEvent> {
        Self::on()
            .then(|| {
                stream
                    .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .ok()
            })
            .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn end(
        &mut self,
        stream: &Arc<CudaStream>,
        start: Option<CudaEvent>,
        key: u64,
        kind: Kind,
        work: u64,
        compiled: bool,
    ) {
        let Some(start) = start else { return };
        if let Ok(end) = stream.record_event(Some(
            cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
        )) {
            self.pending.push((start, end, key, kind, work, compiled));
        }
    }

    /// Reads the pending events; the caller has synchronized the stream.
    pub(super) fn resolve(&mut self) {
        for (start, end, key, kind, work, compiled) in self.pending.drain(..) {
            let ms = start.elapsed_ms(&end).unwrap_or(0.0) as f64;
            let e = self.done.entry((key, kind, compiled)).or_default();
            e.0 += 1;
            e.1 += work;
            e.2 += ms / 1e3;
        }
    }

    /// Appends the session's rows to `stats-<pid>.tsv`.
    pub(super) fn flush(&mut self, rows: usize, width: usize) {
        let Some(dir) = export_dir() else { return };
        if self.done.is_empty() {
            return;
        }
        static FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);
        let mut text = String::new();
        for ((key, kind, compiled), (n, work, s)) in &self.done {
            writeln!(
                text,
                "{key:016x}\t{kind:?}\t{}\t{rows}\t{width}\t{n}\t{work}\t{s:.9}",
                u8::from(*compiled)
            )
            .unwrap();
        }
        self.done.clear();
        let mut file = FILE.lock().unwrap();
        if file.is_none() {
            *file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join(format!("stats-{}.tsv", std::process::id())))
                .ok();
        }
        if let Some(f) = file.as_mut() {
            f.write_all(text.as_bytes()).ok();
        }
    }
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAMBDA_VM_ZC_COMPILED").map_or(true, |v| v.trim() != "0"))
}

pub(super) fn xcheck() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAMBDA_VM_ZC_XCHECK").is_ok_and(|v| v.trim() == "1"))
}

pub(super) static SESSIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static CHECKED: AtomicU64 = AtomicU64::new(0);
pub(super) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

/// A generated table: its program key, the exact words it was made from, and
/// which walks exist (`zc_codegen.rs` writes `PROGRAMS`).
pub(crate) struct CompiledProgram {
    pub key: u64,
    pub module: usize,
    pub nodes: &'static [u64],
    pub consts: &'static [u64],
    pub slots: usize,
    /// `(low, high)` part programs: `(key, nodes, consts, slots)` each.
    pub split: Option<[(u64, &'static [u64], &'static [u64], usize); 2]>,
    pub grid_full: bool,
    pub round: bool,
}

include!(concat!(env!("OUT_DIR"), "/zc_programs.rs"));

/// Every generated module, loaded on first use.
fn modules() -> &'static Vec<Option<Arc<CudaModule>>> {
    static MODULES: OnceLock<Vec<Option<Arc<CudaModule>>>> = OnceLock::new();
    MODULES.get_or_init(|| {
        let Ok(be) = crate::device::backend() else {
            return Vec::new();
        };
        CUBINS
            .iter()
            .map(|bytes| {
                if bytes.is_empty() {
                    return None;
                }
                be.ctx
                    .load_module(cudarc::nvrtc::Ptx::from_binary(bytes.to_vec()))
                    .ok()
            })
            .collect()
    })
}

/// A session's compiled walks.
pub(super) struct Kernels {
    pub grid_full: Option<CudaFunction>,
    pub grid_split: Option<[CudaFunction; 2]>,
    pub round: Option<CudaFunction>,
    program: &'static CompiledProgram,
}

impl Kernels {
    pub(super) fn load(
        nodes: &[u64],
        consts: &[u64],
        slots: usize,
        key: u64,
    ) -> Result<Option<Self>> {
        if !enabled() {
            return Ok(None);
        }
        let Some(program) = PROGRAMS.iter().find(|p| {
            p.key == key && p.slots == slots && p.nodes == nodes && p.consts == consts
        }) else {
            return Ok(None);
        };
        let Some(Some(module)) = modules().get(program.module) else {
            return Ok(None);
        };
        let name = format!("{:016x}", program.key);
        let grid_full = if program.grid_full {
            Some(module.load_function(&format!("zcg_{name}_full"))?)
        } else {
            None
        };
        let grid_split = match program.split {
            Some(_) => Some([
                module.load_function(&format!("zcg_{name}_low"))?,
                module.load_function(&format!("zcg_{name}_high"))?,
            ]),
            None => None,
        };
        let round = if program.round {
            Some(module.load_function(&format!("zcr_{name}"))?)
        } else {
            None
        };
        if SESSIONS.fetch_add(1, Ordering::Relaxed) == 0 {
            eprintln!("ZC COMPILED: first session on {name}");
        }
        Ok(Some(Self {
            grid_full,
            grid_split,
            round,
            program,
        }))
    }

    /// Whether the uploaded split parts are the generated ones.
    pub(super) fn matches_split(&self, parts: &[(&[u64], &[u64], usize); 2]) -> bool {
        self.grid_split.is_some()
            && self.program.split.is_some_and(|walks| {
                walks
                    .iter()
                    .zip(parts)
                    .all(|(w, p)| w.1 == p.0 && w.2 == p.1 && w.3 == p.2)
            })
    }
}

/// `LAMBDA_VM_ZC_XCHECK`: the interpreter's sums against the compiled walk's,
/// canonically (both are sums mod p), counted and logged.
pub(super) fn compare(what: &str, interp: &[u64], comp: &[u64], same_violation: bool) {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    let canon = |v: &[u64]| v.iter().map(|&x| if x >= P { x - P } else { x }).collect::<Vec<_>>();
    let same = canon(interp) == canon(comp) && same_violation;
    let n = CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    let bad = MISMATCHED.fetch_add(u64::from(!same), Ordering::Relaxed) + u64::from(!same);
    if !same || n.is_power_of_two() {
        eprintln!("ZC XCHECK {what} same={same} checked={n} mismatched={bad}");
    }
}
