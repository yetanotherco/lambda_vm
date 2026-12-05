//! The bn254 G1 scalar multiplication call: `R = [K]P` for a finite point `P`
//! on `y² = x³ + 3` and a 256-bit scalar `K` (multiplied as `K mod r`).
//!
//! ## The call
//!
//! `ECALL` with `a7` = [`BN254_SYSCALL_NUMBER`] (`−17`):
//! - `a0` (x10): the address the 64-byte result is written to;
//! - `a1` (x11): the address of the 64-byte point `P`;
//! - `a2` (x12): the address of the 32-byte scalar `K`;
//! - `a3` (x13): the operation, [`OP_MUL`] (1); every other value is refused
//!   (the add is reserved for a later, separately reviewed contract).
//!
//! A point is `x` then `y`, each four little-endian 64-bit words; a scalar is
//! four little-endian words, any value. The call reads `P` at the call's
//! timestamp `T`, `K` at `T + 1` and writes `R` at `T + 2`, so its three
//! places may alias in any way. It changes no register.
//!
//! ## What the executor refuses
//!
//! A call the tables cannot lay out stops the VM with [`Bn254Refusal`]
//! before anything is written:
//! - an address that is not 8-aligned, or an operand whose bytes cross a
//!   `2^32` boundary of its low address word (the word memory's rule);
//! - an operation other than [`OP_MUL`];
//! - a coordinate of `P` at or above `p`, or `P` off the curve (`(0, 0)`,
//!   the EVM's infinity, is off it);
//! - `K ≡ 0 (mod r)`, whose product is the point at infinity;
//! - a call that takes the run past what a block's tables hold
//!   ([`MAX_CALLS`] calls, [`MAX_STEPS`] steps; [`Bn254Budget`]).
//!
//! The EVM adapter in the guest checks the point and the six multiples of `r`
//! below `2^256` before it calls, so an EVM input reaches none of these.

use crate::vm::memory::GuestMemory;
pub use ecsm::bn254::{Affine, InputError, U256};

/// The call's number in `a7`: `−17` as a 64-bit two's complement.
pub const BN254_SYSCALL_NUMBER: u64 = u64::MAX - 16;

/// The multiply operation, the one value `a3` may hold.
pub const OP_MUL: u64 = 1;

/// The calls a run may make: what a block's call tables hold (64 tables of
/// `2^16` rows, the prover's caps for its BN254 kind).
pub const MAX_CALLS: u64 = 64 << 16;
/// The steps a run's calls may take: what a block's step tables hold at the
/// prover's cut (256 tables of `2^17` rows).
pub const MAX_STEPS: u64 = 256 << 17;

/// Bytes of a point operand (`P` and `R`).
pub const POINT_BYTES: u64 = 64;
/// Bytes of the scalar operand.
pub const SCALAR_BYTES: u64 = 32;

/// Why the executor refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Bn254Refusal {
    #[error("bn254 call: operation {0} is not 1 (multiply)")]
    UnknownOp(u64),
    #[error("bn254 call: the operand at {0:#x} is not 8-aligned")]
    Misaligned(u64),
    #[error("bn254 call: the operand at {0:#x} crosses a 2^32 boundary of its low address word")]
    CrossesBoundary(u64),
    #[error("bn254 call: the doubleword access at {0:#x} failed")]
    Memory(u64),
    #[error("bn254 call: {0}")]
    Input(InputError),
    #[error(
        "bn254 call: the run's {calls} calls and {steps} steps would pass a block's \
         {max_calls} calls or {max_steps} steps"
    )]
    OverBudget {
        calls: u64,
        steps: u64,
        max_calls: u64,
        max_steps: u64,
    },
}

/// A run's bn254 calls and their steps so far, against its caps (a block's,
/// [`MAX_CALLS`] and [`MAX_STEPS`], unless a test or a direct VM program
/// sets others). Each engine takes a call into it before the call runs
/// ([`Bn254Budget::take`]), so a run over the caps stops at the call that
/// crosses them, nothing of it read or written, before any bn254 table is
/// built (only the finish builds them; a streamed prove may have built other
/// tables of earlier windows by then).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bn254Budget {
    calls: u64,
    steps: u64,
    max_calls: u64,
    max_steps: u64,
}

impl Default for Bn254Budget {
    fn default() -> Self {
        Self::with_caps(MAX_CALLS, MAX_STEPS)
    }
}

impl Bn254Budget {
    /// No call or step yet, under these caps.
    pub const fn with_caps(max_calls: u64, max_steps: u64) -> Self {
        Self {
            calls: 0,
            steps: 0,
            max_calls,
            max_steps,
        }
    }

    /// No cap: for a replay of cycles a run has already taken.
    pub const fn unlimited() -> Self {
        Self::with_caps(u64::MAX, u64::MAX)
    }

    /// The calls and steps taken so far.
    pub const fn taken(&self) -> (u64, u64) {
        (self.calls, self.steps)
    }

    /// These counts as taken so far (a budget moved under new caps).
    pub fn restore(&mut self, calls: u64, steps: u64) {
        (self.calls, self.steps) = (calls, steps);
    }

    /// Takes the call at hand (its scalar at `k_addr`) into the count before
    /// it runs: its steps from `K mod r` (`ecsm::bn254::step_count`).
    /// Refused, nothing counted, when either count would pass its cap. A
    /// scalar the memory cannot read is not counted: the call refuses it.
    pub fn take<M: GuestMemory>(&mut self, memory: &M, k_addr: u64) -> Result<(), Bn254Refusal> {
        let mut k = [0u64; 4];
        for (i, w) in k.iter_mut().enumerate() {
            let Some(value) = k_addr
                .checked_add(8 * i as u64)
                .and_then(|at| memory.load_doubleword(at).ok())
            else {
                return Ok(());
            };
            *w = value;
        }
        let (_, reduced) = ecsm::bn254::reduce_scalar(&k);
        let steps = ecsm::bn254::step_count(&reduced) as u64;
        let (calls, steps) = (self.calls + 1, self.steps.saturating_add(steps));
        if calls > self.max_calls || steps > self.max_steps {
            return Err(Bn254Refusal::OverBudget {
                calls,
                steps,
                max_calls: self.max_calls,
                max_steps: self.max_steps,
            });
        }
        (self.calls, self.steps) = (calls, steps);
        Ok(())
    }
}

/// The address rule: each operand 8-aligned, its bytes below one `2^32`
/// boundary of its low address word. `[R, P, K]` in that order.
pub fn operands_ok(addresses: [u64; 3]) -> Result<(), Bn254Refusal> {
    const TOP: u64 = 1 << 32;
    for (a, bytes) in addresses
        .into_iter()
        .zip([POINT_BYTES, POINT_BYTES, SCALAR_BYTES])
    {
        if !a.is_multiple_of(8) {
            return Err(Bn254Refusal::Misaligned(a));
        }
        if (a % TOP) + (bytes - 1) >= TOP {
            return Err(Bn254Refusal::CrossesBoundary(a));
        }
    }
    Ok(())
}

/// One call's operands (as read) and result: what its call row holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bn254Call {
    pub p: Affine,
    pub k: U256,
    pub r: Affine,
}

/// The point's eight words as a value: `x` then `y`.
pub fn point_of_words(w: &[u64; 8]) -> Affine {
    Affine {
        x: [w[0], w[1], w[2], w[3]],
        y: [w[4], w[5], w[6], w[7]],
    }
}

/// A point's eight words: `x` then `y`.
pub fn words_of_point(p: &Affine) -> [u64; 8] {
    [
        p.x[0], p.x[1], p.x[2], p.x[3], p.y[0], p.y[1], p.y[2], p.y[3],
    ]
}

/// The call on guest memory: `P` at `p_addr`, `K` at `k_addr`, the operation
/// register `op`, the result written at `dst_addr`. Both inputs are read
/// before the result is written; nothing is written on a refusal.
pub fn run_call<M: GuestMemory>(
    memory: &mut M,
    dst_addr: u64,
    p_addr: u64,
    k_addr: u64,
    op: u64,
) -> Result<Bn254Call, Bn254Refusal> {
    operands_ok([dst_addr, p_addr, k_addr])?;
    if op != OP_MUL {
        return Err(Bn254Refusal::UnknownOp(op));
    }
    let load = |memory: &M, addr: u64, i: usize| -> Result<u64, Bn254Refusal> {
        let at = addr + 8 * i as u64;
        memory
            .load_doubleword(at)
            .map_err(|_| Bn254Refusal::Memory(at))
    };
    let mut p = [0u64; 8];
    for (i, w) in p.iter_mut().enumerate() {
        *w = load(memory, p_addr, i)?;
    }
    let mut k = [0u64; 4];
    for (i, w) in k.iter_mut().enumerate() {
        *w = load(memory, k_addr, i)?;
    }
    let p = point_of_words(&p);
    let r = ecsm::bn254::mul(&p, &k).map_err(Bn254Refusal::Input)?;
    for (i, w) in words_of_point(&r).into_iter().enumerate() {
        let at = dst_addr + 8 * i as u64;
        memory
            .store_doubleword(at, w)
            .map_err(|_| Bn254Refusal::Memory(at))?;
    }
    Ok(Bn254Call { p, k, r })
}
