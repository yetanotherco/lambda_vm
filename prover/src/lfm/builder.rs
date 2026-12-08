//! The LFM eDSL: typed SSA handles over write-once cells.
//!
//! The builder is an ordinary Rust API that *emits instructions*; host-side
//! `for` loops unroll and nothing loop-shaped reaches the machine. Every
//! emitted destination gets the next dense address (SSA — uniqueness and
//! acyclicity by construction), every operand use bumps that cell's read
//! count, and the compiler later backfills the counts as the static
//! multiplicities the write-once memory argument needs.

use std::collections::HashMap;

use math::field::traits::IsPrimeField;

use crate::tables::types::{FE, FEE, GoldilocksField};

use super::edsl::WrapHash;
use super::instr::{Addr, ArenaId, BaseOp, ExtOp, Instr};
use super::layout;
use super::word::{LfmWord, base_word, ext_word};

/// A cell holding a base field value `(v, 0, 0, 0)`.
#[derive(Debug, Clone, Copy)]
pub struct Felt(pub(crate) Addr);
/// A cell holding an Fp3 value `(a0, a1, a2, 0)`.
#[derive(Debug, Clone, Copy)]
pub struct Ext(pub(crate) Addr);
/// A cell holding a digest (all four lanes).
#[derive(Debug, Clone, Copy)]
pub struct DigestVal(pub(crate) Addr);
/// An untyped word cell.
#[derive(Debug, Clone, Copy)]
pub struct Cell(pub(crate) Addr);
/// A cell holding a boolean `(b, 0, 0, 0)`, `b ∈ {0, 1}`.
#[derive(Debug, Clone, Copy)]
pub struct Bit(pub(crate) Addr);

/// A cap table's handle ([`LfmBuilder::cap_table`]): the cell its reads take
/// the table's tag from, and the table's node count.
#[derive(Debug, Clone, Copy)]
pub struct CapHandle {
    cell: Felt,
    nodes: usize,
}

impl CapHandle {
    /// The table's node count.
    pub fn nodes(&self) -> usize {
        self.nodes
    }
}

/// The chaining value of a [`LfmBuilder::b3_compress`].
#[derive(Debug, Clone, Copy)]
pub enum B3Cv {
    /// BLAKE3's IV: nothing read.
    Iv,
    /// Two words of four `u32` lanes: `h[0..4]`, then `h[4..8]` (a digest,
    /// or a midstate constant).
    Words([Cell; layout::b3l::DIGEST_WORDS]),
}

/// The 64-byte block of a [`LfmBuilder::b3_compress`].
#[derive(Debug, Clone, Copy)]
pub enum B3Block {
    /// Four words of four `u32` lanes: `m[0..16]`, each little-endian in the
    /// block.
    Lanes([Cell; layout::b3l::LANE_WORDS]),
    /// Two words of four field elements: eight felts, each its canonical
    /// value's eight big-endian bytes in the block.
    Felts([Cell; layout::b3l::FELT_WORDS]),
}

macro_rules! handle_addr {
    ($($t:ty),*) => {$(
        impl $t {
            /// The underlying cell address.
            pub fn addr(&self) -> Addr { self.0 }
            /// Erase the type: any handle is a word cell.
            pub fn as_cell(&self) -> Cell { Cell(self.0) }
        }
    )*};
}
handle_addr!(Felt, Ext, DigestVal, Cell, Bit);

impl Bit {
    /// A bit is a valid base felt.
    pub fn as_felt(&self) -> Felt {
        Felt(self.0)
    }
}

impl Cell {
    /// Reinterpret as a digest cell.
    pub fn as_digest(&self) -> DigestVal {
        DigestVal(self.0)
    }

    /// Reinterpret as an ext value. Sound by construction: every ext-typed
    /// bus receive carries a constant zero in lane 3, so a word whose lane 3
    /// is nonzero makes the program unprovable (and the executor errors).
    pub fn as_ext(&self) -> Ext {
        Ext(self.0)
    }
}

impl Felt {
    /// A base cell `(v, 0, 0, 0)` is a valid ext cell `(v, 0, 0)`.
    pub fn as_ext(&self) -> Ext {
        Ext(self.0)
    }
}

/// Declared arena lengths (in words), fixed at build time. The executor
/// checks supplied arenas against this schema; the admission validator checks
/// every `Hint` lands inside it.
#[derive(Debug, Clone, Default)]
pub struct ArenaSchema {
    pub lens: Vec<u32>,
}

/// Everything the compiler needs: the emitted instructions plus the builder's
/// bookkeeping. Fields are public so tests can hand-build malformed sources
/// to exercise the compiler's invariant panics.
#[derive(Debug)]
pub struct LfmProgramSource {
    pub instrs: Vec<Instr>,
    pub num_addrs: u64,
    /// Count reads in a dense array because [`LfmBuilder::alloc`] assigns contiguous addresses.
    pub read_counts: Vec<u64>,
    pub arena_schema: ArenaSchema,
    pub public_len: u32,
}

#[cfg(all(test, feature = "parallel"))]
thread_local! {
    pub(super) static SEED_INSERT_TIME: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

#[derive(Default)]
pub struct LfmBuilder {
    instrs: Vec<Instr>,
    next_addr: u64,
    const_pool: HashMap<[u64; 4], Addr>,
    /// Parallel to the address space; see [`LfmProgramSource::read_counts`].
    read_counts: Vec<u64>,
    arena_schema: ArenaSchema,
    public_len: u32,
    /// The wrap hash belongs to the whole program. Every Merkle and transcript emitter reads this
    /// choice so commitments and replay stay aligned.
    wrap_hash: WrapHash,
    /// Whether the program takes the lean tables' one-output selects and
    /// indexed cap reads ([`Self::with_b3_lean`]). Every BLAKE3 compression is
    /// a lean table's ([`Self::b3_compress`]) either way. Off by default.
    b3_lean: bool,
    /// How a BLAKE3 opening is checked against its tree's cap, when the
    /// program's deriver names it ([`Self::with_cap_mux`]); `None` takes the
    /// packed check ([`super::merkle_cap::CapMux::Packed`]).
    cap_mux: Option<super::merkle_cap::CapMux>,
    /// Cap tables emitted so far ([`Self::cap_table`]): the next one's tag.
    cap_tables: u32,
    /// The first address [`Self::read_counts`] counts: 0, or where the last
    /// [`Self::seal`] left off. Reads below it are counted in `outside`.
    base: u64,
    /// Reads, since the last seal, of addresses below `base`, by address.
    outside: HashMap<u64, u64>,
    /// Instructions handed over by seals so far.
    sealed: usize,
    /// A count pass's counter, when the builder counts instead of holding
    /// ([`Self::count_from_here`]).
    #[cfg(feature = "parallel")]
    counting: Option<Box<super::pieces::ChunkCounter>>,
    /// A part's folder, when the builder folds instead of holding
    /// ([`Self::fold_from_here`]).
    #[cfg(feature = "parallel")]
    folding: Option<Box<super::pieces::PartFolder<std::sync::Arc<super::pieces::LevelFrame>>>>,
    /// PoC A: constants by address, while the routine layout is on.
    const_addrs: HashMap<u64, [u64; 4]>,
    /// PoC A: the routine layout's state.
    pub(crate) rt: Option<Box<super::routines::Rt>>,
    /// PoC A: routine loops emit plainly (a scratch builder, or a body).
    plain: bool,
    /// PoC A: a scratch builder's parent's constant pool (an address; 0:
    /// none), read where its own has no entry. The parent outlives it.
    parent_pool: usize,
}

/// A builder's part folder ([`LfmBuilder::fold_from_here`]).
#[cfg(feature = "parallel")]
pub(crate) type BuilderFolder =
    Box<super::pieces::PartFolder<std::sync::Arc<super::pieces::LevelFrame>>>;

/// [`LfmBuilder::finish`]'s select pass over `instrs`, a whole program or a
/// part of one: each select of which exactly one output is `unread` becomes
/// the one-output select of the other ([`Instr::Mux`]). The caller decides
/// that the pass applies (a lean program with lean compressions).
pub(crate) fn one_output_selects(instrs: &mut [Instr], unread: impl Fn(Addr) -> bool) {
    for instr in instrs {
        if let Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            ..
        } = *instr
        {
            *instr = match (unread(out_l), unread(out_r)) {
                (false, true) => Instr::Mux {
                    bit,
                    out: out_l,
                    in_l,
                    in_r,
                    mult: 0,
                },
                // `out_r = bit ? in_l : in_r`: the same mux, arms swapped.
                (true, false) => Instr::Mux {
                    bit,
                    out: out_r,
                    in_l: in_r,
                    in_r: in_l,
                    mult: 0,
                },
                _ => continue,
            };
        }
    }
}

impl LfmBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Choose the program's wrap hash before emitting instructions. Its leaf, parent and transcript
    /// constructions must use the same configuration.
    pub fn with_wrap_hash(mut self, wrap_hash: WrapHash) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the wrap hash is program shape and must be chosen before emission"
        );
        self.wrap_hash = wrap_hash;
        self
    }

    /// Take the lean tables' one-output selects and indexed cap reads.
    pub fn with_b3_lean(mut self, lean: bool) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the lean tables are program shape and must be chosen before emission"
        );
        self.b3_lean = lean;
        self
    }

    /// Check BLAKE3 openings against their caps in `mode`: a verifier's
    /// derivation names it, so nothing outside the derivation chooses the
    /// program a proof is checked against.
    /// Program shape, so chosen before emission like the wrap hash.
    pub fn with_cap_mux(mut self, mode: super::merkle_cap::CapMux) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the cap check is program shape and must be chosen before emission"
        );
        self.cap_mux = Some(mode);
        self
    }

    /// The cap check this program's deriver named ([`Self::with_cap_mux`]).
    pub fn cap_mux(&self) -> Option<super::merkle_cap::CapMux> {
        self.cap_mux
    }

    /// Whether this program takes the lean tables' one-output selects and
    /// indexed cap reads: a program built [`Self::with_b3_lean`].
    pub fn b3_lean(&self) -> bool {
        self.b3_lean
    }

    /// The byte hash this program's commitment layer runs.
    pub fn wrap_hash(&self) -> WrapHash {
        self.wrap_hash
    }

    /// The instructions emitted so far (since the last [`Self::seal`], when
    /// the builder seals), in program order: what a part of the program
    /// spends by chip is the slice it emitted.
    pub fn instrs(&self) -> &[Instr] {
        &self.instrs
    }

    /// Pushes one instruction; a counting builder ([`Self::count_from_here`])
    /// seals and counts what it holds whenever it holds a chunk's worth.
    fn push_instr(&mut self, instr: Instr) {
        self.instrs.push(instr);
        #[cfg(feature = "parallel")]
        if self
            .counting
            .as_ref()
            .is_some_and(|c| self.instrs.len() >= c.every())
        {
            let piece = self.seal();
            if let Some(c) = self.counting.as_mut() {
                c.absorb(piece);
            }
        }
        #[cfg(feature = "parallel")]
        if let Some(folder) = self.folding.as_mut()
            && self.instrs.len() >= folder.every()
        {
            folder.absorb(&self.instrs);
            self.sealed += self.instrs.len();
            self.instrs.clear();
        }
    }

    /// From here on, hands every `every` instructions emitted ([`super::pieces::PartFolder::every`])
    /// to `folder`, which checks and folds them, and drops them; the read
    /// counts and the reads below the part are kept for the part's end
    /// ([`Self::finish_folding`]). The emission is the same instruction for
    /// instruction. Refused unless the builder holds no instruction and
    /// neither counts nor folds.
    #[cfg(feature = "parallel")]
    pub(crate) fn fold_from_here(&mut self, folder: BuilderFolder) -> Result<(), String> {
        if !self.instrs.is_empty() || self.counting.is_some() || self.folding.is_some() {
            return Err("a builder folds a part from a seal, once".into());
        }
        self.folding = Some(folder);
        Ok(())
    }

    /// The folder, with what is still held handed to it, and the part sealed:
    /// its addresses, the builder's read counts of its cells and of the cells
    /// below it (no instruction).
    #[cfg(feature = "parallel")]
    pub(crate) fn finish_folding(&mut self) -> Option<(BuilderFolder, super::pieces::SealedPiece)> {
        let mut folder = self.folding.take()?;
        folder.absorb(&self.instrs);
        self.sealed += self.instrs.len();
        self.instrs.clear();
        Some((folder, self.seal()))
    }

    /// From here on, counts what is emitted instead of holding it: what is
    /// held now (the front, counted apart) is sealed and dropped, then
    /// every `every` instructions are sealed and handed to a counter of the
    /// part from the next address on, after a front of `front_end`
    /// addresses ([`super::pieces::ChunkCounter`]): it keeps the part's
    /// counts and, a select, its outputs' reads so far, and drops the
    /// instructions. The emission is the same instruction for instruction
    /// (a seal only moves buffers). Once a builder.
    #[cfg(feature = "parallel")]
    pub(crate) fn count_from_here(&mut self, every: usize, front_end: u64) {
        assert!(
            self.counting.is_none(),
            "a builder counts one part: its counter is set once"
        );
        drop(self.seal());
        self.counting = Some(Box::new(super::pieces::ChunkCounter::new(
            every,
            front_end,
            self.next_addr,
        )));
    }

    /// The counter, with what is still held sealed and counted.
    #[cfg(feature = "parallel")]
    pub(crate) fn finish_counting(&mut self) -> Option<super::pieces::ChunkCounter> {
        let mut counter = self.counting.take()?;
        let piece = self.seal();
        counter.absorb(piece);
        Some(*counter)
    }

    /// Every instruction emitted, sealed or not.
    pub fn emitted(&self) -> usize {
        self.sealed + self.instrs.len()
    }

    /// The next address the builder hands out: the addresses so far.
    #[cfg(feature = "parallel")]
    pub(crate) fn next_addr(&self) -> u64 {
        self.next_addr
    }

    /// How often each address from the last seal on was read so far, by
    /// address from there.
    #[cfg(feature = "parallel")]
    pub(crate) fn read_counts(&self) -> &[u64] {
        &self.read_counts
    }

    /// The arenas declared so far, with their lengths.
    #[cfg(feature = "parallel")]
    pub(crate) fn arena_schema(&self) -> &ArenaSchema {
        &self.arena_schema
    }

    /// Seal the current instruction and address range, with its own reads and its reads below the
    /// range. Keep later reads of sealed outputs available for the final multiplicity recount.
    #[cfg(feature = "parallel")]
    pub(crate) fn seal(&mut self) -> super::pieces::SealedPiece {
        let first = self.base;
        let end = self.next_addr;
        let instrs = std::mem::take(&mut self.instrs);
        let reads = std::mem::take(&mut self.read_counts);
        let mut outside: Vec<(u64, u64)> = self.outside.drain().collect();
        outside.sort_unstable();
        self.sealed += instrs.len();
        self.base = end;
        super::pieces::SealedPiece {
            first_addr: first,
            end_addr: end,
            instrs,
            reads,
            outside,
        }
    }

    /// Moves a builder that just sealed (it holds no instruction) to where a
    /// later part of the program starts, for that part to be emitted on it
    /// alone: its first address `first` (at or past where the builder
    /// stands), the cap tables before it `cap_tables`, and the constants the
    /// parts between made `consts`, each `(value, address)`
    /// ([`super::pieces::const_seats`]), taken into its pool so the part
    /// reads them as the whole program's builder would. Refused when the
    /// builder holds instructions, `first` lies behind it, or a constant is
    /// already in its pool.
    #[cfg(feature = "parallel")]
    pub(crate) fn resume_at(
        &mut self,
        first: u64,
        cap_tables: u64,
        consts: &[([u64; 4], u64)],
    ) -> Result<(), String> {
        if !self.instrs.is_empty() || !self.read_counts.is_empty() || !self.outside.is_empty() {
            return Err("a builder resumes only right after a seal".into());
        }
        if first < self.next_addr {
            return Err(format!(
                "a builder at address {} cannot resume at {first}",
                self.next_addr
            ));
        }
        #[cfg(test)]
        let seed_start = std::time::Instant::now();
        for &(value, addr) in consts {
            if addr >= first {
                return Err(format!(
                    "a constant at {addr} is not before the part's first address {first}"
                ));
            }
            if self.const_pool.insert(value, Addr(addr)).is_some() {
                return Err(format!("the constant at {addr} is in the pool twice"));
            }
        }
        #[cfg(test)]
        SEED_INSERT_TIME.with(|time| time.set(seed_start.elapsed()));
        self.cap_tables =
            u32::try_from(cap_tables).map_err(|_| "a cap table count out of range".to_string())?;
        self.next_addr = first;
        self.base = first;
        Ok(())
    }

    fn alloc(&mut self) -> Addr {
        let addr = Addr(self.next_addr);
        self.next_addr += 1;
        // Keeps `read_counts` exactly as long as the address space, which is
        // what lets `read` index instead of hash.
        self.read_counts.push(0);
        addr
    }

    fn read(&mut self, addr: Addr) {
        match addr.0.checked_sub(self.base) {
            Some(k) => self.read_counts[k as usize] += 1,
            None => *self.outside.entry(addr.0).or_insert(0) += 1,
        }
    }

    // ---- constants (interned; one LFM_CONST row per distinct word) ----

    fn word_const(&mut self, value: LfmWord) -> Addr {
        let key: [u64; 4] = core::array::from_fn(|i| GoldilocksField::canonical(value[i].value()));
        if let Some(&addr) = self.const_pool.get(&key) {
            return addr;
        }
        if self.parent_pool != 0 {
            // SAFETY: a scratch builder lives inside its parent's routine call,
            // which does not touch the parent's pool while the scratch runs.
            let parent = unsafe { &*(self.parent_pool as *const HashMap<[u64; 4], Addr>) };
            if let Some(&addr) = parent.get(&key) {
                return addr;
            }
        }
        let out = self.alloc();
        self.push_instr(Instr::Const {
            out,
            value,
            mult: 0,
        });
        self.const_pool.insert(key, out);
        if super::routines::layout_on() {
            self.const_addrs.insert(out.0, key);
        }
        if super::routines::armed() {
            super::routines::note_const(out, &key);
        }
        out
    }

    /// A routine instance (PoC A): `body` emitted as today; under an armed
    /// census ([`super::routines::arm`]) its instructions are recorded under
    /// `key` with addresses relative to the cells it allocated.
    pub fn routine<R>(&mut self, key: impl FnOnce() -> String, body: impl FnOnce(&mut Self) -> R) -> R {
        if !super::routines::armed() {
            return body(self);
        }
        let start_i = self.instrs.len();
        let sealed = self.sealed;
        let first = self.next_addr;
        let out = body(self);
        assert_eq!(sealed, self.sealed, "a census routine never straddles a seal");
        super::routines::record(&key(), first, self.next_addr, &self.instrs[start_i..]);
        out
    }

    /// PoC A: the constant pool, to start each group from (the layout's
    /// per-group pools).
    pub(crate) fn pool_snapshot(&self) -> HashMap<[u64; 4], Addr> {
        self.const_pool.clone()
    }

    /// PoC A: back to `pool` (its constants only), single-call templates
    /// forgotten: a group starts as every group starts.
    pub(crate) fn reset_pool(&mut self, pool: &HashMap<[u64; 4], Addr>) {
        self.const_pool = pool.clone();
        self.const_addrs = pool.iter().map(|(v, a)| (a.0, *v)).collect();
        if let Some(rt) = self.rt.as_mut() {
            rt.calls.clear();
        }
    }

    /// PoC A: a part walked alone on a skipping builder from virtual address
    /// `v` (arena positions from 0), appended here: its addresses moved to
    /// this builder's next address, its arena positions by `arena`.
    pub(crate) fn absorb_part(&mut self, mut part: LfmBuilder, v: u64, arena: u32) {
        let real = self.next_addr;
        let rebase = |a: Addr| if a.0 >= v { Addr(real + a.0 - v) } else { a };
        let pos0 = self.instrs.len();
        self.instrs.extend(
            part.instrs
                .iter()
                .map(|i| super::routines::map_instr_h(i, &mut |a| rebase(a), &mut |h| h + arena)),
        );
        assert_eq!(self.read_counts.len() as u64, real - self.base);
        self.read_counts.extend_from_slice(&part.read_counts);
        for (&a, &n) in &part.outside {
            assert!(a < v, "a part's outside read above its base");
            match a.checked_sub(self.base) {
                Some(k) => self.read_counts[k as usize] += n,
                None => *self.outside.entry(a).or_insert(0) += n,
            }
        }
        self.next_addr = real + (part.next_addr - v);
        assert_eq!(part.cap_tables, self.cap_tables, "a part with cap tables");
        if let Some(prt) = part.rt.take() {
            let rt = self.rt.get_or_insert_with(Default::default);
            let super::routines::Rt {
                templates,
                loops,
                sinst,
                fallbacks,
                ..
            } = *prt;
            let ids: Vec<u32> = templates.into_iter().map(|t| rt.intern(t)).collect();
            let lp0 = rt.loops.len() as u32;
            for mut l in loops {
                l.tmpl = ids[l.tmpl as usize];
                for x in &mut l.abs {
                    *x = rebase(Addr(*x)).0;
                }
                for x in &mut l.consts {
                    *x = rebase(Addr(*x)).0;
                }
                rt.loops.push(l);
            }
            for mut si in sinst {
                si.pos += pos0;
                si.lp += lp0;
                si.fb = rebase(Addr(si.fb)).0;
                let t = &rt.templates[rt.loops[si.lp as usize].tmpl as usize];
                for (c, x) in si.bases.iter_mut().enumerate() {
                    *x = if t.hint_comps.get(c).copied().unwrap_or(false) {
                        *x + u64::from(arena)
                    } else {
                        rebase(Addr(*x)).0
                    };
                }
                rt.sinst.push(si);
            }
            rt.fallbacks.extend(fallbacks);
        }
        let _ = &mut part;
    }

    /// PoC A: the verifier's walk does not emit routine bodies.
    pub(crate) fn set_routine_skip(&mut self) {
        self.rt.get_or_insert_with(Default::default).skip = true;
    }

    /// A builder for one trial run of a body at this builder's next address,
    /// with its constants.
    fn scratch(&self) -> Self {
        LfmBuilder {
            next_addr: self.next_addr,
            base: self.next_addr,
            parent_pool: if self.parent_pool != 0 {
                self.parent_pool
            } else {
                &self.const_pool as *const HashMap<[u64; 4], Addr> as usize
            },
            arena_schema: self.arena_schema.clone(),
            public_len: self.public_len,
            wrap_hash: self.wrap_hash,
            b3_lean: self.b3_lean,
            cap_mux: self.cap_mux,
            cap_tables: self.cap_tables,
            plain: true,
            ..Default::default()
        }
    }

    fn scratch_run<R>(&self, body: &impl Fn(&mut Self, usize) -> R, q: usize) -> (super::routines::Run, R) {
        let mut s = self.scratch();
        let first = s.next_addr;
        let r = body(&mut s, q);
        let end = s.next_addr;
        let run = super::routines::Run {
            instrs: std::mem::take(&mut s.instrs),
            first,
            end,
            reads: std::mem::take(&mut s.read_counts),
        };
        (run, r)
    }

    /// PoC A: `count` instances of one routine (`body` at index `q`), each
    /// reading its varying cells through `anchors(q)`. Under the routine
    /// layout the body's constants are hoisted before the loop, and the
    /// verifier's walk ([`Self::set_routine_skip`]) emits no instance;
    /// otherwise the bodies are emitted as before.
    pub fn routine_loop<R: super::routines::Relocate>(
        &mut self,
        key: impl Fn() -> String,
        count: usize,
        anchors: impl Fn(usize) -> Vec<Addr>,
        body: impl Fn(&mut Self, usize) -> R,
    ) -> Vec<R> {
        self.routine_loop_ext(key, count, anchors, 0, false, body)
    }

    /// [`Self::routine_loop`] whose cells nobody inside reads are each read
    /// `ext_reads` times from outside (the multiplicity it lays out).
    pub fn routine_loop_ext<R: super::routines::Relocate>(
        &mut self,
        key: impl Fn() -> String,
        count: usize,
        anchors: impl Fn(usize) -> Vec<Addr>,
        ext_reads: u64,
        pow2: bool,
        body: impl Fn(&mut Self, usize) -> R,
    ) -> Vec<R> {
        let t = std::time::Instant::now();
        let out = self.routine_loop_ext_inner(key, count, anchors, ext_reads, pow2, body);
        super::routines::add_time(5, t.elapsed());
        out
    }

    fn routine_loop_ext_inner<R: super::routines::Relocate>(
        &mut self,
        key: impl Fn() -> String,
        count: usize,
        anchors: impl Fn(usize) -> Vec<Addr>,
        ext_reads: u64,
        pow2: bool,
        body: impl Fn(&mut Self, usize) -> R,
    ) -> Vec<R> {
        if self.plain || count == 0 || !super::routines::layout_on() {
            return (0..count).map(|q| body(self, q)).collect();
        }
        assert!(
            self.rt.as_ref().is_some_and(|r| r.skip) || (self.base == 0 && self.sealed == 0),
            "a routine loop on a whole-program builder"
        );
        let t_scr = std::time::Instant::now();
        // The body's first-use constants, then the pads' zero, made here.
        let (probe, _) = self.scratch_run(&body, 0);
        for i in &probe.instrs {
            if let Instr::Const { value, .. } = i {
                self.word_const(*value);
            }
        }
        let zero = self.word_const(base_word(FE::zero()));
        let (r0, ret0) = self.scratch_run(&body, 0);
        let run1 = (count >= 2).then(|| self.scratch_run(&body, 1).0);
        let a0 = anchors(0);
        let a1 = if count >= 2 { anchors(1) } else { a0.clone() };
        let t_scr2 = std::time::Instant::now();
        let made = super::routines::make_template(
            key(),
            &r0,
            run1.as_ref(),
            &a0,
            &a1,
            &self.const_addrs,
            zero,
            ext_reads,
            pow2,
        );
        let (tmpl, comp_anchor, abs) = match made {
            Ok(m) => m,
            Err(why) => {
                self.rt
                    .get_or_insert_with(Default::default)
                    .fallbacks
                    .push(format!("{}: {why}", key()));
                self.plain = true;
                let out = (0..count).map(|q| body(self, q)).collect();
                self.plain = false;
                return out;
            }
        };
        super::routines::add_time(3, t_scr.elapsed());
        let _ = t_scr2;
        let frame_len = tmpl.frame_len;
        let consts: Vec<u64> = tmpl
            .consts
            .iter()
            .map(|v| self.const_pool[v].0)
            .collect();
        let outside = tmpl.outside_reads.clone();
        let rt = self.rt.get_or_insert_with(Default::default);
        let tid = rt.intern(tmpl);
        let skip = rt.skip;
        let lp = rt.loops.len() as u32;
        rt.loops.push(super::routines::Loop {
            seq: pow2,
            tmpl: tid,
            comp_anchor: comp_anchor.clone(),
            abs: abs.clone(),
            consts: consts.clone(),
        });
        let mut out = Vec::with_capacity(count);
        if !skip {
            for q in 0..count {
                let start = self.instrs.len();
                let fb = self.next_addr;
                self.plain = true;
                let r = body(self, q);
                self.plain = false;
                assert_eq!(self.next_addr - fb, frame_len, "an instance's frame");
                let end = self.instrs.len();
                self.rt.as_mut().unwrap().pinst.push((start, end, tid));
                out.push(r);
            }
            return out;
        }
        let t_sk = std::time::Instant::now();
        for q in 0..count {
            let fb = self.next_addr;
            self.next_addr += frame_len;
            self.read_counts
                .resize(self.read_counts.len() + frame_len as usize, 0);
            let aq = match q {
                0 => a0.clone(),
                1 => a1.clone(),
                _ => anchors(q),
            };
            let bases: Vec<u64> = comp_anchor.iter().map(|&i| aq[i].0).collect();
            let ctx = super::routines::Ctx {
                fb,
                bases: &bases,
                pad: 0,
                abs: &abs,
                consts: &consts,
            };
            for &a in &outside {
                let a = ctx.decode(a);
                self.read(a);
            }
            let pos = self.instrs.len();
            self.rt.as_mut().unwrap().sinst.push(super::routines::SInst {
                pos,
                lp,
                fb,
                bases,
            });
            let first = r0.first;
            let end = r0.end;
            out.push(ret0.relocate(&|a: Addr| {
                if (first..end).contains(&a.0) {
                    Addr(fb + a.0 - first)
                } else {
                    a
                }
            }));
        }
        super::routines::add_time(4, t_sk.elapsed());
        out
    }

    /// PoC A: `count` instances of one routine that carry `state` from one
    /// to the next (the transcript, a running claim). Instance 0 is emitted
    /// as it stands; the rest are one template, recorded from instances 1
    /// and 2 (reads of the previous instance's cells move with the frame),
    /// each chip padded to a power of two, so the verifier sums the loop in
    /// closed form. Under the verifier's walk only instance 0 is emitted.
    pub fn routine_seq<S: super::routines::RoutineState, R: super::routines::Relocate>(
        &mut self,
        key: impl Fn() -> String,
        count: usize,
        state: &mut S,
        anchors: impl Fn(usize) -> Vec<Addr>,
        body: impl Fn(&mut Self, &mut S, usize) -> R,
    ) -> Vec<R> {
        let t = std::time::Instant::now();
        let out = self.routine_seq_inner(key, count, state, anchors, body);
        super::routines::add_time(6, t.elapsed());
        out
    }

    fn routine_seq_inner<S: super::routines::RoutineState, R: super::routines::Relocate>(
        &mut self,
        key: impl Fn() -> String,
        count: usize,
        state: &mut S,
        anchors: impl Fn(usize) -> Vec<Addr>,
        body: impl Fn(&mut Self, &mut S, usize) -> R,
    ) -> Vec<R> {
        if self.plain || count < 4 || !super::routines::layout_on() {
            return (0..count).map(|q| body(self, state, q)).collect();
        }
        assert!(
            self.rt.as_ref().is_some_and(|r| r.skip) || (self.base == 0 && self.sealed == 0),
            "a routine loop on a whole-program builder"
        );
        {
            let mut s = self.scratch();
            let mut st = state.clone();
            let _ = body(&mut s, &mut st, 0);
            for i in &s.instrs {
                if let Instr::Const { value, .. } = i {
                    self.word_const(*value);
                }
            }
        }
        let zero = self.word_const(base_word(FE::zero()));
        let mut out = Vec::with_capacity(count);
        let mut lead = 0usize;
        let mut f0 = self.next_addr;
        self.plain = true;
        out.push(body(self, state, 0));
        self.plain = false;
        lead += 1;
        let mut t_scratch;
        let (first, frame, entry, st1, ret1, a1, a2, made) = loop {
            let first = self.next_addr;
            let entry = state.shape_key();
            t_scratch = std::time::Instant::now();
            let mut s1 = self.scratch();
            let mut st1 = state.clone();
            let ret1 = body(&mut s1, &mut st1, lead);
            let run1 = super::routines::Run {
                first,
                end: s1.next_addr,
                instrs: std::mem::take(&mut s1.instrs),
                reads: std::mem::take(&mut s1.read_counts),
            };
            let frame = run1.end - run1.first;
            let mut s2 = self.scratch();
            s2.next_addr = first + frame;
            s2.base = first + frame;
            let mut st2 = st1.clone();
            let _ = body(&mut s2, &mut st2, lead + 1);
            let run2 = super::routines::Run {
                first: first + frame,
                end: s2.next_addr,
                instrs: std::mem::take(&mut s2.instrs),
                reads: std::mem::take(&mut s2.read_counts),
            };
            super::routines::add_time(0, t_scratch.elapsed());
            let mut a1 = anchors(lead);
            a1.push(Addr(first));
            let mut a2 = anchors(lead + 1);
            a2.push(Addr(first + frame));
            let made = if st1.shape_key() != entry || st2.shape_key() != entry {
                Err("the carried state changes shape".to_string())
            } else {
                super::routines::make_template(
                    key(),
                    &run1,
                    Some(&run2),
                    &a1,
                    &a2,
                    &self.const_addrs,
                    zero,
                    0,
                    true,
                )
            };
            if made.is_err() && lead == 1 && count >= 6 {
                // Instance 1 may still read what only instance 0 had: emit
                // it too and record from instances 2 and 3.
                f0 = self.next_addr;
                self.plain = true;
                out.push(body(self, state, 1));
                self.plain = false;
                lead = 2;
                continue;
            }
            break (first, frame, entry, st1, ret1, a1, a2, made);
        };
        let _ = (&entry, f0);
        let (tmpl, comp_anchor, abs) = match made {
            Ok(m) => m,
            Err(why) => {
                self.rt
                    .get_or_insert_with(Default::default)
                    .fallbacks
                    .push(format!("{}: {why}", key()));
                self.plain = true;
                for q in lead..count {
                    out.push(body(self, state, q));
                }
                self.plain = false;
                return out;
            }
        };
        let consts: Vec<u64> = tmpl.consts.iter().map(|v| self.const_pool[v].0).collect();
        let outside = tmpl.outside_reads.clone();
        let rt = self.rt.get_or_insert_with(Default::default);
        let tid = rt.intern(tmpl);
        let skip = rt.skip;
        let lp = rt.loops.len() as u32;
        rt.loops.push(super::routines::Loop {
            seq: true,
            tmpl: tid,
            comp_anchor: comp_anchor.clone(),
            abs: abs.clone(),
            consts: consts.clone(),
        });
        if !skip {
            for q in lead..count {
                let start = self.instrs.len();
                let fb = self.next_addr;
                self.plain = true;
                let r = body(self, state, q);
                self.plain = false;
                assert_eq!(self.next_addr - fb, frame, "an instance's frame");
                let end = self.instrs.len();
                self.rt.as_mut().unwrap().pinst.push((start, end, tid));
                out.push(r);
            }
            return out;
        }
        let t_skip = std::time::Instant::now();
        for q in lead..count {
            let fb = self.next_addr;
            self.next_addr += frame;
            self.read_counts.resize(self.read_counts.len() + frame as usize, 0);
            let mut aq = match q - lead {
                0 => a1.clone(),
                1 => a2.clone(),
                _ => {
                    let mut a = anchors(q);
                    a.push(Addr(fb));
                    a
                }
            };
            if let Some(last) = aq.last_mut() {
                *last = Addr(fb);
            }
            let bases: Vec<u64> = comp_anchor.iter().map(|&i| aq[i].0).collect();
            let ctx = super::routines::Ctx {
                fb,
                bases: &bases,
                pad: 0,
                abs: &abs,
                consts: &consts,
            };
            for &a in &outside {
                let a = ctx.decode(a);
                self.read(a);
            }
            let pos = self.instrs.len();
            self.rt.as_mut().unwrap().sinst.push(super::routines::SInst { pos, lp, fb, bases });
            // The template's own cells move with the frame; the previous
            // instance's, read from the frame's start back.
            let map = |a: Addr| {
                if (first..first + frame).contains(&a.0) {
                    Addr(fb + a.0 - first)
                } else if (f0..first).contains(&a.0) {
                    Addr(fb - (first - a.0))
                } else {
                    a
                }
            };
            out.push(ret1.relocate(&map));
            *state = st1.map_cells(&map);
        }
        super::routines::add_time(1, t_skip.elapsed());
        super::routines::add_count((count - lead) as u64);
        out
    }

    /// PoC A: one instance of a routine whose every outside read is one of
    /// `inputs` (or a constant), its template recorded at its key's first
    /// call and reused for every later call of that key.
    pub fn routine_call<R: super::routines::Relocate + Clone + Send + 'static>(
        &mut self,
        key: impl FnOnce() -> String,
        inputs: &[Addr],
        body: impl Fn(&mut Self) -> R,
    ) -> R {
        let t = std::time::Instant::now();
        let out = self.routine_call_inner(key, inputs, body);
        super::routines::add_time(7, t.elapsed());
        out
    }

    fn routine_call_inner<R: super::routines::Relocate + Clone + Send + 'static>(
        &mut self,
        key: impl FnOnce() -> String,
        inputs: &[Addr],
        body: impl Fn(&mut Self) -> R,
    ) -> R {
        if self.plain || !super::routines::layout_on() {
            return body(self);
        }
        let key = key();
        let known = self
            .rt
            .get_or_insert_with(Default::default)
            .calls
            .contains_key(&key);
        if !known {
            let t0 = std::time::Instant::now();
            let (probe, _) = self.scratch_run(&|b: &mut Self, _| body(b), 0);
            for i in &probe.instrs {
                if let Instr::Const { value, .. } = i {
                    self.word_const(*value);
                }
            }
            let zero = self.word_const(base_word(FE::zero()));
            let (run, r0) = self.scratch_run(&|b: &mut Self, _| body(b), 0);
            let made = super::routines::make_template_x(
                key.clone(),
                &run,
                None,
                inputs,
                inputs,
                &self.const_addrs,
                zero,
                0,
                false,
                true,
            );
            let entry = match made {
                Err(why) => {
                    let rt = self.rt.as_mut().unwrap();
                    rt.fallbacks.push(format!("{key}: {why}"));
                    None
                }
                Ok((tmpl, comp_input, _)) => {
                    let consts: Vec<u64> =
                        tmpl.consts.iter().map(|v| self.const_pool[v].0).collect();
                    let frame = tmpl.frame_len;
                    let rt = self.rt.as_mut().unwrap();
                    let tid = rt.intern(tmpl);
                    let mut inputs0 = HashMap::new();
                    for (i, a) in inputs.iter().enumerate() {
                        inputs0.entry(a.0).or_insert(i);
                    }
                    Some(super::routines::CallT {
                        tid,
                        comp_input,
                        consts,
                        first: run.first,
                        frame,
                        inputs0,
                        ret: Box::new(r0),
                    })
                }
            };
            self.rt.as_mut().unwrap().calls.insert(key.clone(), entry);
            super::routines::add_time(3, t0.elapsed());
        }
        let rt = self.rt.as_mut().unwrap();
        let skip = rt.skip;
        let Some(ct) = rt.calls.get(&key).unwrap() else {
            self.plain = true;
            let r = body(self);
            self.plain = false;
            return r;
        };
        let (tid, frame) = (ct.tid, ct.frame);
        if !skip {
            let start = self.instrs.len();
            let fb = self.next_addr;
            self.plain = true;
            let r = body(self);
            self.plain = false;
            assert_eq!(self.next_addr - fb, frame, "a call's frame ({key})");
            let end = self.instrs.len();
            if end > start {
                self.rt.as_mut().unwrap().pinst.push((start, end, tid));
            }
            return r;
        }
        let t_sk = std::time::Instant::now();
        let bases: Vec<u64> = ct.comp_input.iter().map(|&i| inputs[i].0).collect();
        let consts = ct.consts.clone();
        let comp_input = ct.comp_input.clone();
        let first = ct.first;
        let r0: R = ct.ret.downcast_ref::<R>().expect("a call's return type").clone();
        let inputs0 = ct.inputs0.clone();
        let outside = rt.templates[tid as usize].outside_reads.clone();
        let fb = self.next_addr;
        self.next_addr += frame;
        self.read_counts.resize(self.read_counts.len() + frame as usize, 0);
        let ctx = super::routines::Ctx {
            fb,
            bases: &bases,
            pad: 0,
            abs: &[],
            consts: &consts,
        };
        for &a in &outside {
            let a = ctx.decode(a);
            self.read(a);
        }
        let pos = self.instrs.len();
        let rt = self.rt.as_mut().unwrap();
        let lp = rt.loops.len() as u32;
        rt.loops.push(super::routines::Loop {
            seq: false,
            tmpl: tid,
            comp_anchor: comp_input,
            abs: Vec::new(),
            consts,
        });
        rt.sinst.push(super::routines::SInst { pos, lp, fb, bases });
        let r = r0.relocate(&|a: Addr| {
            if (first..first + frame).contains(&a.0) {
                Addr(fb + a.0 - first)
            } else if let Some(&i) = inputs0.get(&a.0) {
                inputs[i]
            } else {
                a
            }
        });
        super::routines::add_time(4, t_sk.elapsed());
        r
    }

    /// PoC A, the verifier's walk handed over: the residue (its selects
    /// passed), its read counts, the next address, the routine state.
    pub(crate) fn finish_skipped(mut self) -> (Vec<Instr>, Vec<u64>, u64, Box<super::routines::Rt>, Addr) {
        if self.b3_lean() && self.instrs.iter().any(|i| matches!(i, Instr::B3l(_))) {
            let reads = &self.read_counts;
            one_output_selects(&mut self.instrs, |a| {
                reads.get(a.0 as usize).is_none_or(|&n| n == 0)
            });
        }
        let zero = self.const_pool[&[0u64; 4]];
        (
            self.instrs,
            self.read_counts,
            self.next_addr,
            self.rt.unwrap_or_default(),
            zero,
        )
    }

    pub fn felt_const(&mut self, v: FE) -> Felt {
        Felt(self.word_const(base_word(v)))
    }

    pub fn ext_const(&mut self, v: &FEE) -> Ext {
        Ext(self.word_const(ext_word(v)))
    }

    pub fn digest_const(&mut self, v: LfmWord) -> DigestVal {
        DigestVal(self.word_const(v))
    }

    pub fn bit_const(&mut self, b: bool) -> Bit {
        Bit(self.word_const(base_word(if b { FE::one() } else { FE::zero() })))
    }

    // ---- base ALU ----

    fn balu(&mut self, op: BaseOp, a: Felt, b: Felt, c: Option<Felt>) -> Felt {
        self.read(a.0);
        self.read(b.0);
        if let Some(c) = c {
            self.read(c.0);
        }
        let out = self.alloc();
        self.push_instr(Instr::BaseAlu {
            op,
            out,
            a: a.0,
            b: b.0,
            c: c.map_or(Addr(0), |c| c.0),
            mult: 0,
        });
        Felt(out)
    }

    pub fn add(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Add, a, b, None)
    }
    pub fn sub(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Sub, a, b, None)
    }
    pub fn mul(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Mul, a, b, None)
    }
    /// `a / b`, constrained as `b · out = a`: `x/0` (x ≠ 0) has no proof, and at
    /// `0/0` the proof leaves `out` free (the executor writes 1, a convention
    /// the proof does not enforce). Never divide by a value that can be 0
    /// where `0/0` could be read.
    pub fn div(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Div, a, b, None)
    }
    /// `a·b + c` — the Horner step, first-class.
    pub fn mul_add(&mut self, a: Felt, b: Felt, c: Felt) -> Felt {
        self.balu(BaseOp::MulAdd, a, b, Some(c))
    }

    // ---- Fp3 ALU (lanes 0–2, w³ = 2) ----

    fn xalu(&mut self, op: ExtOp, a: Addr, b: Addr, c: Option<Addr>) -> Ext {
        self.read(a);
        self.read(b);
        if let Some(c) = c {
            self.read(c);
        }
        let out = self.alloc();
        self.push_instr(Instr::ExtAlu {
            op,
            out,
            a,
            b,
            c: c.unwrap_or(Addr(0)),
            mult: 0,
        });
        Ext(out)
    }

    pub fn eadd(&mut self, a: Ext, b: Ext) -> Ext {
        self.xalu(ExtOp::Add, a.0, b.0, None)
    }
    pub fn esub(&mut self, a: Ext, b: Ext) -> Ext {
        self.xalu(ExtOp::Sub, a.0, b.0, None)
    }
    pub fn emul(&mut self, a: Ext, b: Ext) -> Ext {
        self.xalu(ExtOp::Mul, a.0, b.0, None)
    }
    /// `a / b`, constrained as `b · out = a`: `x/0` (x ≠ 0) has no proof, and at
    /// `0/0` the proof leaves `out` free (the executor writes `(1, 0, 0)`, a
    /// convention the proof does not enforce). A divisor that can be 0 takes
    /// `a · ediv(1, b)` instead (`whir_block::emit_share`).
    pub fn ediv(&mut self, a: Ext, b: Ext) -> Ext {
        self.xalu(ExtOp::Div, a.0, b.0, None)
    }
    pub fn emul_add(&mut self, a: Ext, b: Ext, c: Ext) -> Ext {
        self.xalu(ExtOp::MulAdd, a.0, b.0, Some(c.0))
    }
    /// Extension × base — 3 base multiplies instead of 9.
    pub fn emul_base(&mut self, a: Ext, b: Felt) -> Ext {
        self.xalu(ExtOp::MulBase, a.0, b.0, None)
    }

    // ---- assertions (lowered, no chip) ----

    /// `assert_eq` lowers to `diff = a − b; _ = diff / ZERO`: provable (and
    /// executable) iff `diff = 0` under the `0/0 = 1` convention.
    pub fn assert_eq(&mut self, a: Felt, b: Felt) {
        let diff = self.sub(a, b);
        let zero = self.felt_const(FE::zero());
        let _ = self.div(diff, zero);
    }

    pub fn assert_eq_ext(&mut self, a: Ext, b: Ext) {
        let diff = self.esub(a, b);
        let zero = self.ext_const(&FEE::zero());
        let _ = self.ediv(diff, zero);
    }

    // ---- select / bitdec ----

    /// Conditional swap: `bit = 0 ⇒ (l, r)`; `bit = 1 ⇒ (r, l)`.
    pub fn select(&mut self, bit: Bit, l: Cell, r: Cell) -> (Cell, Cell) {
        self.read(bit.0);
        self.read(l.0);
        self.read(r.0);
        let out_l = self.alloc();
        let out_r = self.alloc();
        self.push_instr(Instr::Select {
            bit: bit.0,
            out_l,
            out_r,
            in_l: l.0,
            in_r: r.0,
            mult_l: 0,
            mult_r: 0,
        });
        (Cell(out_l), Cell(out_r))
    }

    /// Canonical 64-bit decomposition; returns the low `nbits` bits as cells
    /// (low-to-high). Only these become memory cells; all 64 bits exist as
    /// constrained witness columns either way.
    pub fn bit_dec(&mut self, x: Felt, nbits: usize) -> Vec<Bit> {
        assert!(nbits <= 64, "bit_dec: at most 64 bits");
        self.read(x.0);
        let bits: Vec<(Addr, u64)> = (0..nbits).map(|_| (self.alloc(), 0)).collect();
        let handles = bits.iter().map(|(a, _)| Bit(*a)).collect();
        self.push_instr(Instr::BitDec {
            input: x.0,
            bits,
            halves: None,
        });
        handles
    }

    /// Emit `byteswap32(hi)` and `byteswap32(lo)` via linear forms in the `BitDec` bus sends. This
    /// produces the felt's big-endian bytes without separate ALU rows.
    pub fn bit_dec_be_halves(&mut self, x: Felt) -> [Felt; 2] {
        self.read(x.0);
        let halves = [(self.alloc(), 0), (self.alloc(), 0)];
        self.push_instr(Instr::BitDec {
            input: x.0,
            bits: Vec::new(),
            halves: Some(halves),
        });
        [Felt(halves[0].0), Felt(halves[1].0)]
    }

    // ---- lane conversion (LFM_LANES) ----

    /// Split a word into its four lanes as base cells — the only route from
    /// a hash-state/digest cell into the ALU.
    pub fn unpack(&mut self, c: Cell) -> [Felt; 4] {
        self.read(c.0);
        let outs = [self.alloc(), self.alloc(), self.alloc(), self.alloc()];
        self.push_instr(Instr::Unpack {
            input: c.0,
            outs,
            mults: [0; 4],
        });
        outs.map(Felt)
    }

    /// Assemble a word from four base cells.
    pub fn pack_word(&mut self, lanes: [Felt; 4]) -> Cell {
        for l in &lanes {
            self.read(l.0);
        }
        let out = self.alloc();
        self.push_instr(Instr::Pack {
            lanes: lanes.map(|f| f.0),
            out,
            mult: 0,
        });
        Cell(out)
    }

    /// Assemble an ext cell `(a0, a1, a2, 0)` from three base cells (lane 3
    /// is the shared zero constant).
    pub fn pack_ext(&mut self, a0: Felt, a1: Felt, a2: Felt) -> Ext {
        let zero = self.felt_const(FE::zero());
        Ext(self.pack_word([a0, a1, a2, zero]).0)
    }

    // ---- standard BLAKE3 on the lean tables (B3L) ----

    /// One standard 7-round BLAKE3 compression at counter 0, on the lean
    /// tables: `compress(h, m, 0, block_len, flags)`, returning the 256-bit
    /// digest `out[0..8]` as two words of four `u32` lanes — also the
    /// chaining value of a next block.
    ///
    /// `cv` is BLAKE3's IV or two words of `u32` lanes (a digest, a midstate
    /// constant); `block` is 16 `u32` lanes in four words, or 8 field elements
    /// in two words, each felt its canonical value's eight big-endian bytes.
    /// Every `u32` lane read must be below `2^32` (the executor refuses one
    /// that is not: the head recomposes each lane from range-checked bytes).
    ///
    /// Only the block prover (W-LFM) proves this instruction; the STARK path
    /// refuses a program that carries one.
    ///
    /// # Panics
    ///
    /// When `block_len` exceeds 64, a BLAKE3 block's length.
    pub fn b3_compress(
        &mut self,
        cv: B3Cv,
        block: B3Block,
        block_len: u8,
        flags: u8,
    ) -> [Cell; layout::b3l::DIGEST_WORDS] {
        self.emit_b3l(cv, block, block_len, flags, false).0
    }

    /// [`LfmBuilder::b3_compress`], additionally writing the byte-REVERSED
    /// digest as two more words — the transcript's `sample()`, which returns
    /// those bytes and re-absorbs them. Free on the bus.
    pub fn b3_compress_rev(
        &mut self,
        cv: B3Cv,
        block: B3Block,
        block_len: u8,
        flags: u8,
    ) -> (
        [Cell; layout::b3l::DIGEST_WORDS],
        [Cell; layout::b3l::DIGEST_WORDS],
    ) {
        let (digest, rev) = self.emit_b3l(cv, block, block_len, flags, true);
        (digest, rev.expect("requested"))
    }

    fn emit_b3l(
        &mut self,
        cv: B3Cv,
        block: B3Block,
        block_len: u8,
        flags: u8,
        want_rev: bool,
    ) -> (
        [Cell; layout::b3l::DIGEST_WORDS],
        Option<[Cell; layout::b3l::DIGEST_WORDS]>,
    ) {
        assert!(
            usize::from(block_len) <= crypto::hash::blake3::chain::BLOCK_LEN,
            "a BLAKE3 block holds at most 64 bytes, not {block_len}"
        );
        let cv = match cv {
            B3Cv::Iv => super::instr::B3lCv::Iv,
            B3Cv::Words(w) => super::instr::B3lCv::Words(w.map(|c| c.0)),
        };
        let block = match block {
            B3Block::Lanes(w) => super::instr::B3lBlock::Lanes(w.map(|c| c.0)),
            B3Block::Felts(w) => super::instr::B3lBlock::Felts(w.map(|c| c.0)),
        };
        let mut op = super::instr::B3lOperands {
            cv,
            block,
            block_len,
            flags,
            outs: [Addr(0); layout::b3l::DIGEST_WORDS],
            mults: [0; layout::b3l::DIGEST_WORDS],
            rev: None,
        };
        let reads: Vec<Addr> = op.read_words().collect();
        for a in reads {
            self.read(a);
        }
        op.outs = core::array::from_fn(|_| self.alloc());
        if want_rev {
            op.rev = Some(super::instr::B3lReversed {
                outs: core::array::from_fn(|_| self.alloc()),
                mults: [0; layout::b3l::DIGEST_WORDS],
            });
        }
        let outs = op.outs.map(Cell);
        let rev = op.rev.as_ref().map(|r| r.outs.map(Cell));
        self.push_instr(Instr::B3l(Box::new(op)));
        (outs, rev)
    }

    // ---- hints / public ----

    pub fn declare_arena(&mut self, len: u32) -> ArenaId {
        self.arena_schema.lens.push(len);
        (self.arena_schema.lens.len() - 1) as ArenaId
    }

    /// Sets a declared arena's length: for an emitter whose hint count is known
    /// only once it has hinted everything from its shapes.
    pub fn set_arena_len(&mut self, arena: ArenaId, len: u32) {
        self.arena_schema.lens[arena as usize] = len;
    }

    /// One arena word → one memory cell. Arena values are unconstrained by
    /// the reading chip; the arena rule (transitively hash-authenticate
    /// everything hinted; never derive challenges from arenas) is what makes
    /// this sound.
    pub fn hint_word(&mut self, arena: ArenaId, index: u32) -> Cell {
        let out = self.alloc();
        self.push_instr(Instr::Hint {
            arena,
            index,
            out,
            mult: 0,
        });
        Cell(out)
    }

    pub fn hint_felt(&mut self, arena: ArenaId, index: u32) -> Felt {
        Felt(self.hint_word(arena, index).0)
    }

    /// Expose a cell on the public-output bus (auto-incrementing index).
    pub fn public(&mut self, c: Cell) {
        self.read(c.0);
        let index = self.public_len;
        self.public_len += 1;
        self.push_instr(Instr::Public { addr: c.0, index });
    }

    // ---- an authenticated cap read at a computed index (lean programs) ----

    /// Create cap table rows from the same packed nodes authenticated against the root. A separate
    /// node hint could decouple cap reads from authentication.
    pub fn cap_table(&mut self, nodes: &[Cell]) -> CapHandle {
        assert!(
            self.b3_lean(),
            "a cap table is a lean table: a lean BLAKE3 program only"
        );
        assert!(
            !nodes.is_empty() && nodes.len() <= 1 << 32,
            "a cap table holds 1..=2^32 nodes, got {}",
            nodes.len()
        );
        for node in nodes {
            self.read(node.0);
        }
        let handle = self.alloc();
        let tag = self.cap_tables;
        self.cap_tables += 1;
        self.push_instr(Instr::CapTable(Box::new(super::instr::CapTableOperands {
            tag,
            nodes: nodes.iter().map(|n| n.0).collect(),
            handle,
            handle_mult: 0,
        })));
        CapHandle {
            cell: Felt(handle),
            nodes: nodes.len(),
        }
    }

    /// ★ `nodes[index]` of `handle`'s table, the index from `bits` (LOW
    /// first, `log2(nodes)` of them, so it cannot pass the table's last
    /// node): one `LEAN_CAP_READ` row and `bits.len() − 1` `mul_add` rows for
    /// the index, whatever the table's size.
    pub fn cap_read(&mut self, handle: CapHandle, bits: &[Bit]) -> Cell {
        assert!(
            handle.nodes.is_power_of_two() && 1usize << bits.len() == handle.nodes,
            "{} index bits for a {}-node cap table",
            bits.len(),
            handle.nodes
        );
        let index = match bits.split_last() {
            None => self.felt_const(FE::zero()),
            Some((top, rest)) => {
                let two = self.felt_const(FE::from(2u64));
                rest.iter().rev().fold(top.as_felt(), |acc, bit| {
                    self.mul_add(acc, two, bit.as_felt())
                })
            }
        };
        self.cap_read_at(handle, index)
    }

    /// [`Self::cap_read`] at an index cell the caller built (a base felt). An
    /// index with no node makes the program unexecutable, and unprovable.
    pub fn cap_read_at(&mut self, handle: CapHandle, index: Felt) -> Cell {
        self.read(handle.cell.0);
        self.read(index.0);
        let out = self.alloc();
        self.push_instr(Instr::CapRead {
            handle: handle.cell.0,
            index: index.0,
            out,
            mult: 0,
        });
        Cell(out)
    }

    pub fn finish(mut self) -> LfmProgramSource {
        assert!(
            self.base == 0 && self.sealed == 0,
            "a builder that sealed pieces hands its program over by its seals"
        );
        #[cfg(feature = "parallel")]
        assert!(
            self.counting.is_none(),
            "a counting builder hands its part over by its counter"
        );
        // A lean program's selects of which one output nothing reads become
        // one-output selects (`Instr::Mux`, the lean `LEAN_MUX` table): the
        // cap's and a slot's muxes keep one arm of each pair. Only in a
        // program with lean compressions, whose lean tables carry it.
        if self.b3_lean() && self.instrs.iter().any(|i| matches!(i, Instr::B3l(_))) {
            let reads = &self.read_counts;
            one_output_selects(&mut self.instrs, |a| {
                reads.get(a.0 as usize).is_none_or(|&n| n == 0)
            });
        }
        if let Some(rt) = self.rt.take()
            && !rt.pinst.is_empty()
        {
            let zero = self.const_pool[&[0u64; 4]];
            let instrs = std::mem::take(&mut self.instrs);
            let (instrs, next) = super::routines::lay_out_prover(
                instrs,
                &rt,
                zero,
                &mut self.read_counts,
                self.next_addr,
            );
            self.instrs = instrs;
            self.next_addr = next;
        }
        LfmProgramSource {
            instrs: self.instrs,
            num_addrs: self.next_addr,
            read_counts: self.read_counts,
            arena_schema: self.arena_schema,
            public_len: self.public_len,
        }
    }
}
