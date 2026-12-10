//! The grid pass compiled per exported table (`zc_codegen.rs`): a session
//! whose live program equals an exported one word for word launches that
//! table's straight-line walk instead of `zc_grid01`'s interpreter. Every
//! other session, and every later round, stays on the interpreter.
//! `LAMBDA_VM_ZC_GRID_COMPILED=0` keeps every session on the interpreter;
//! `LAMBDA_VM_ZC_GRID_XCHECK=1` runs both on each compiled launch and
//! compares the sums limb for limb.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::driver::CudaFunction;

use super::FusedProgram;
use crate::Result;

#[derive(Clone, Copy)]
struct Walk {
    nodes: &'static [u64],
    constants: &'static [u64],
    slots: usize,
}

impl Walk {
    fn matches(self, live: &FusedProgram<'_>) -> bool {
        self.slots == live.num_slots
            && self.nodes == live.nodes
            && self.constants == live.base_consts
    }
}

struct CompiledProgram {
    name: &'static str,
    full: Walk,
    split: Option<[Walk; 2]>,
}

include!(concat!(env!("OUT_DIR"), "/zc_programs.rs"));

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LAMBDA_VM_ZC_GRID_COMPILED").map_or(true, |v| v.trim() != "0")
    })
}

pub(super) fn xcheck() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAMBDA_VM_ZC_GRID_XCHECK").is_ok_and(|v| v.trim() == "1"))
}

pub(super) static SESSIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static CHECKED: AtomicU64 = AtomicU64::new(0);
pub(super) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

pub(super) struct Kernels {
    full: CudaFunction,
    split: Option<[CudaFunction; 2]>,
    program: &'static CompiledProgram,
}

impl Kernels {
    pub(super) fn load(live: &FusedProgram<'_>) -> Result<Option<Self>> {
        if !enabled() {
            return Ok(None);
        }
        let Some(module) = crate::device::backend()?.zc_grid_compiled.as_ref() else {
            return Ok(None);
        };
        let Some(program) = PROGRAMS.iter().find(|p| p.full.matches(live)) else {
            return Ok(None);
        };
        let name = program.name;
        let split = match program.split {
            Some(_) => Some([
                module.load_function(&format!("zc_grid_{name}_low"))?,
                module.load_function(&format!("zc_grid_{name}_high"))?,
            ]),
            None => None,
        };
        if SESSIONS.fetch_add(1, Ordering::Relaxed) == 0 {
            eprintln!("ZC GRID COMPILED: first session on {name}");
        }
        Ok(Some(Self {
            full: module.load_function(&format!("zc_grid_{name}"))?,
            split,
            program,
        }))
    }

    /// Whether the uploaded split parts are the exported ones.
    pub(super) fn matches_split(&self, parts: &[FusedProgram<'_>; 2]) -> bool {
        self.program
            .split
            .is_some_and(|walks| walks.iter().zip(parts).all(|(w, p)| w.matches(p)))
    }

    pub(super) fn function(&self, part: Option<usize>) -> &CudaFunction {
        match part {
            None => &self.full,
            Some(i) => &self.split.as_ref().expect("split compiled")[i],
        }
    }
}
