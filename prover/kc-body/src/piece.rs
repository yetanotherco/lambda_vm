//! Pieces: a pinned loop body (a query's openings and fold, a counted ladder round) that the
//! builder runs, or replays from the template an earlier run of the same key recorded.
//!
//! A piece is [`KcBuild::piece`]`(key, ports, body)`. The key is plan data only (the round's
//! structure, its pooled constants as opaque literals); the ports are every wire the body reads,
//! listed in a fixed order ([`Wires`]); the body's outputs cross back as [`PieceOut`]. The body
//! captures no wire: whatever it reads below its own rows is a port, a release constant or the
//! zero cell (the builder's recorder refuses anything else), so its instructions are a function
//! of the key and of the pattern of its port addresses (which are equal, which adjacent), both of
//! which the builder takes into its lookup. Nothing flows back to the body but opaque wires: a
//! replayed call returns the template's out-wires, rebuilt in the shape the body's own outputs
//! had (their structure words are part of the template, as a run's length is part of
//! [`KcBuild::hint_run`]'s count).

use alloc::vec::Vec;

use crate::{ConstUse, KcBuild};

/// A piece's structure: its label, its plan words, its pooled constants and its extension
/// literals (opaque literals the builder keys by value: a constraint's constants, a bus id, an
/// affine coefficient; a bare literal, [`KcBuild::ext_lit`], as [`ConstUse::Pool`]). Never a
/// wire, never an instance value.
#[derive(Clone, Debug)]
pub struct PieceKey<L, E> {
    pub label: &'static str,
    pub words: Vec<u64>,
    pub lits: Vec<ConstUse<L>>,
    pub elits: Vec<ConstUse<E>>,
}

/// A typed list of wires (a piece's ports, or its outputs) with the structure words that shape
/// them (lengths, variants, emit-time cursors; never values). The body neither reads nor counts
/// it: the builder reads the wires' addresses, the body only pushes and takes.
pub struct Wires<B: KcBuild> {
    pub felts: Vec<B::Felt>,
    pub exts: Vec<B::Ext>,
    pub bits: Vec<B::Bit>,
    pub cells: Vec<B::Cell>,
    pub caps: Vec<B::CapTable>,
    pub shape: Vec<u64>,
    at: [usize; 6],
}

/// A piece's ports.
pub type Ports<B> = Wires<B>;

impl<B: KcBuild> Default for Wires<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: KcBuild> Wires<B> {
    pub fn new() -> Self {
        Wires {
            felts: Vec::new(),
            exts: Vec::new(),
            bits: Vec::new(),
            cells: Vec::new(),
            caps: Vec::new(),
            shape: Vec::new(),
            at: [0; 6],
        }
    }

    /// Empty again (its buffers kept), the take cursors back at the start.
    pub fn clear(&mut self) {
        self.felts.clear();
        self.exts.clear();
        self.bits.clear();
        self.cells.clear();
        self.caps.clear();
        self.shape.clear();
        self.at = [0; 6];
    }

    /// A run of base wires (its length is structure).
    pub fn felt_run(&mut self, xs: &[B::Felt]) {
        self.shape.push(xs.len() as u64);
        self.felts.extend_from_slice(xs);
    }

    /// A run of extension wires.
    pub fn ext_run(&mut self, xs: &[B::Ext]) {
        self.shape.push(xs.len() as u64);
        self.exts.extend_from_slice(xs);
    }

    /// A run of boolean wires.
    pub fn bit_run(&mut self, xs: &[B::Bit]) {
        self.shape.push(xs.len() as u64);
        self.bits.extend_from_slice(xs);
    }

    /// A run of word cells.
    pub fn cell_run(&mut self, xs: &[B::Cell]) {
        self.shape.push(xs.len() as u64);
        self.cells.extend_from_slice(xs);
    }

    /// A run of nodes: their words. Structure: the count, then the nodes' common word count, or
    /// `u64::MAX` and each node's word count when they differ.
    pub fn digest_run(&mut self, xs: &[B::Digest]) {
        self.shape.push(xs.len() as u64);
        let first = xs.first().map_or(0, |d| d.as_ref().len());
        if xs.iter().all(|d| d.as_ref().len() == first) {
            self.shape.push(first as u64);
        } else {
            self.shape.push(u64::MAX);
            self.shape
                .extend(xs.iter().map(|d| d.as_ref().len() as u64));
        }
        for d in xs {
            self.cells.extend_from_slice(d.as_ref());
        }
    }

    /// A cap table.
    pub fn cap(&mut self, t: B::CapTable) {
        self.caps.push(t);
    }

    /// A structure word (a variant, a cursor): plan data, never a value.
    pub fn tag(&mut self, w: u64) {
        self.shape.push(w);
    }

    /// The next structure word, in push order.
    pub fn take_tag(&mut self) -> u64 {
        let w = self.shape[self.at[5]];
        self.at[5] += 1;
        w
    }

    pub fn take_felt(&mut self) -> B::Felt {
        let x = self.felts[self.at[0]];
        self.at[0] += 1;
        x
    }

    pub fn take_ext(&mut self) -> B::Ext {
        let x = self.exts[self.at[1]];
        self.at[1] += 1;
        x
    }

    pub fn take_bit(&mut self) -> B::Bit {
        let x = self.bits[self.at[2]];
        self.at[2] += 1;
        x
    }

    pub fn take_cell(&mut self) -> B::Cell {
        let x = self.cells[self.at[3]];
        self.at[3] += 1;
        x
    }
}

/// What a piece hands back: its wires appended in a fixed order (with their structure words) and
/// rebuilt from them. `take` reads exactly what `put` of the same structure appended.
pub trait PieceOut<B: KcBuild>: Sized {
    fn put(&self, w: &mut Wires<B>);
    fn take(w: &mut Wires<B>) -> Self;
}

impl<B: KcBuild> PieceOut<B> for () {
    fn put(&self, _: &mut Wires<B>) {}
    fn take(_: &mut Wires<B>) -> Self {}
}

/// An extension wire (its own type parameter: `B::Ext` itself cannot carry an impl).
pub struct OutExt<E>(pub E);

impl<B: KcBuild> PieceOut<B> for OutExt<B::Ext> {
    fn put(&self, w: &mut Wires<B>) {
        w.exts.push(self.0);
    }
    fn take(w: &mut Wires<B>) -> Self {
        OutExt(w.take_ext())
    }
}

/// A base wire.
pub struct OutFelt<F>(pub F);

impl<B: KcBuild> PieceOut<B> for OutFelt<B::Felt> {
    fn put(&self, w: &mut Wires<B>) {
        w.felts.push(self.0);
    }
    fn take(w: &mut Wires<B>) -> Self {
        OutFelt(w.take_felt())
    }
}

/// A word cell.
pub struct OutWord<C>(pub C);

impl<B: KcBuild> PieceOut<B> for OutWord<B::Cell> {
    fn put(&self, w: &mut Wires<B>) {
        w.cells.push(self.0);
    }
    fn take(w: &mut Wires<B>) -> Self {
        OutWord(w.take_cell())
    }
}

/// A run of outputs: its length is a structure word (the count the body's plan fixed).
impl<B: KcBuild, X: PieceOut<B>> PieceOut<B> for Vec<X> {
    fn put(&self, w: &mut Wires<B>) {
        w.tag(self.len() as u64);
        for x in self {
            x.put(w);
        }
    }
    fn take(w: &mut Wires<B>) -> Self {
        let n = w.take_tag() as usize;
        (0..n).map(|_| X::take(w)).collect()
    }
}

impl<B: KcBuild, X: PieceOut<B>, Y: PieceOut<B>> PieceOut<B> for (X, Y) {
    fn put(&self, w: &mut Wires<B>) {
        self.0.put(w);
        self.1.put(w);
    }
    fn take(w: &mut Wires<B>) -> Self {
        let x = X::take(w);
        (x, Y::take(w))
    }
}
