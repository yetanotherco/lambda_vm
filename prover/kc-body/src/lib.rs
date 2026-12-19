//! Design B's K / C group body, value-blind by construction.
//!
//! Every emitter here is generic over a builder `B:` [`KcBuild`]. A wire (`B::Felt`, `B::Ext`)
//! and a literal (`B::LitExt`) are associated types with no bound but `Copy`: generic code can
//! neither compare, print, convert nor read them, so a body cannot branch on an instance value,
//! a concrete address or a pool's contents. Every structural decision the emitter used to take
//! from a value is an input here, computed before the body runs (the classifier's key), and
//! every builder operation returns an opaque wire, never a `bool`, a count or a `Result`.
//!
//! The crate has no features, no dependencies, no `cfg`, no `static` and no `unsafe` (checked by
//! the prover's `lfm::kc_gates_tests`, with a snapshot of the public API in `API.txt`).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod air;
pub mod bus;
pub mod cap;
pub mod fold;
pub mod poly;
pub mod pre;

/// A constant the code itself fixes (never instance data): its pool resolution is a function of
/// the value and the release prologue alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Code {
    Zero,
    One,
    /// The base value `v` (as an extension element when asked for one).
    Value(u64),
    /// A Newton step's scale `1 / (j + 1)` (the sumcheck's `u_j = (r − j) / (j + 1)`).
    NewtonScale(u64),
    /// A Newton step's shift `−j / (j + 1)`.
    NewtonShift(u64),
    /// `1 / 2` in the base field.
    TwoInv,
}

/// A pooled constant request, resolved before the body runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstUse<L> {
    /// The closed prologue holds the value: its row at this address.
    Release(u64, L),
    /// The closed pool lacks it: a fresh row.
    Fresh(L),
    /// An open pool (a program outside the closed level 1): interned by value.
    Interned(L),
}

/// The builder a body emits through. Wires and literals are opaque; every operation returns a
/// wire.
pub trait KcBuild {
    /// A base-field wire.
    type Felt: Copy;
    /// An extension-field wire.
    type Ext: Copy;
    /// A word cell (four lanes).
    type Cell: Copy;
    /// An extension literal: an instance value the body passes through, never reads.
    type LitExt: Copy;

    fn eadd(&mut self, a: Self::Ext, b: Self::Ext) -> Self::Ext;
    fn esub(&mut self, a: Self::Ext, b: Self::Ext) -> Self::Ext;
    fn emul(&mut self, a: Self::Ext, b: Self::Ext) -> Self::Ext;
    /// `a·b + c`.
    fn emul_add(&mut self, a: Self::Ext, b: Self::Ext, c: Self::Ext) -> Self::Ext;
    /// A per-instance extension value as its literal row (fresh under the uniform literal form).
    fn ext_lit(&mut self, v: Self::LitExt) -> Self::Ext;
    /// A pooled extension constant, resolved as `c` says.
    fn ext_const_use(&mut self, c: ConstUse<Self::LitExt>) -> Self::Ext;
    /// A code constant as an extension element (pooled).
    fn ext_code(&mut self, c: Code) -> Self::Ext;
    /// `a·b + c` in the base field.
    fn mul_add(&mut self, a: Self::Felt, b: Self::Felt, c: Self::Felt) -> Self::Felt;
    /// An extension wire times a base wire.
    fn emul_base(&mut self, a: Self::Ext, b: Self::Felt) -> Self::Ext;
    /// A code constant as a base element (pooled).
    fn felt_code(&mut self, c: Code) -> Self::Felt;
    /// A word's four lanes.
    fn unpack(&mut self, w: Self::Cell) -> [Self::Felt; 4];
    /// Four lanes as one word.
    fn pack_word(&mut self, lanes: [Self::Felt; 4]) -> Self::Cell;
    /// Enter the scope `label`. The design B walk cuts leaves at scope marks, so a scope is
    /// structure; it returns nothing.
    fn enter(&mut self, label: &'static str);
    /// Leave the scope `label` (the innermost one entered).
    fn leave(&mut self, label: &'static str);
}
