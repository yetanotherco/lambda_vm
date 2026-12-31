//! The concrete lowering of the value-blind K / C body: [`kc_body::KcBuild`] for
//! [`LfmBuilder`]. Wires are the builder's handles, an extension literal is its field element;
//! each operation is the builder's own, so a body emitted through this impl is the legacy
//! emitter's instruction for instruction (the stage-2 gate checks it on real blocks).

use kc_body::{Code, ConstUse, KcBuild};

use crate::tables::types::{FE, FEE, GoldilocksExtension};

use super::builder::{B3Block, B3Cv, Bit, CapHandle, Cell, Ext, Felt, LfmBuilder};
use super::edsl::WrapDigest;

/// The build's node hash as the K / C body names it: BLAKE3, or BLAKE2b at the base proof's
/// node width under a BLAKE2b suite.
pub(crate) const KC_HASH: kc_body::NodeHash =
    if cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) {
        kc_body::NodeHash::Blake2b(super::edsl::B2_OUTLEN)
    } else {
        kc_body::NodeHash::Blake3
    };

/// Words in one node of the build's hash, as the body reads them.
pub(crate) const KC_NODE_WORDS: usize = KC_HASH.node_words();
const _: () = assert!(KC_NODE_WORDS == super::edsl::NODE_WORDS);

/// Whether this build's groups and openings take the K / C body: BLAKE3, or BLAKE2b-320 in design
/// B's 160-bit build (`canon-tiers`). The live 160-bit build (no `canon-tiers`) and `blake2b-256`
/// keep the pre-port emitters.
pub(crate) const KC_BODY_HASH_OK: bool = !cfg!(feature = "blake2b-256")
    && (!cfg!(feature = "blake2b-320") || cfg!(feature = "canon-tiers"));

fn code_fee(c: Code) -> FEE {
    match c {
        Code::Zero => FEE::zero(),
        Code::One => FEE::one(),
        Code::Value(v) => FE::from(v).to_extension::<GoldilocksExtension>(),
        Code::NewtonScale(j) => super::whir_poly::newton_step_constants(j as usize)[0],
        Code::NewtonShift(j) => super::whir_poly::newton_step_constants(j as usize)[1],
        Code::TwoInv => code_fe(Code::TwoInv).to_extension::<GoldilocksExtension>(),
    }
}

/// ★ The fixed code constants a K / C body takes ([`KcBuild::ext_code`], [`KcBuild::felt_code`]),
/// as canonical words, ascending and distinct: the codes of the crate's sites (zero, one, a half,
/// two, the timestamp stride, the byte and half-word shifts, the high half's maximum, and the
/// Newton nest's constants for the round degrees up to 5). With the joint leaves' midstates
/// ([`KcBuild::word_code`], [`super::whir_block::kc_code_words`]) they are every code constant of
/// the body. The admission takes a K / C group only when the closed prologue holds every one
/// ([`super::whir_block::KcRows::admit`]), and its body then reads each from its key's rows; a code
/// outside them inside such a body is an internal error ([`LfmBuilder::kc_code`]). Every word
/// here is a release constant (checked by `kc_code_catalog_is_released`).
pub(crate) fn kc_code_catalog() -> &'static [[u64; 4]] {
    static CATALOG: std::sync::OnceLock<Vec<[u64; 4]>> = std::sync::OnceLock::new();
    CATALOG.get_or_init(|| {
        let mut codes = vec![
            Code::Zero,
            Code::One,
            Code::TwoInv,
            Code::Value(2),
            Code::Value(crate::tables::cpu::TIMESTAMP_STRIDE),
            Code::Value(1 << 8),
            Code::Value(1 << 16),
            Code::Value(1 << 24),
            Code::Value(1 << 32),
            Code::Value(0xFFFF_FFFF),
        ];
        for j in 1..=4 {
            codes.push(Code::NewtonScale(j));
            codes.push(Code::NewtonShift(j));
        }
        let mut words: Vec<[u64; 4]> = codes
            .into_iter()
            .map(|c| canonical(super::word::ext_word(&code_fee(c))))
            .collect();
        words.sort_unstable();
        words.dedup();
        words
    })
}

/// A word's canonical lanes.
pub(crate) fn canonical(w: super::word::LfmWord) -> [u64; 4] {
    use math::field::traits::IsPrimeField;
    core::array::from_fn(|i| crate::tables::types::GoldilocksField::canonical(w[i].value()))
}

fn b2_args(
    cv: kc_body::b2::Cv<Cell>,
    halves: [kc_body::b2::Half<Cell>; 2],
    count: kc_body::b2::Count<Cell>,
) -> (
    super::builder::B2Cv,
    [super::builder::B2Half; 2],
    super::builder::B2Count,
) {
    use super::builder::{B2Count, B2Cv, B2Half};
    let cv = match cv {
        kc_body::b2::Cv::Iv => B2Cv::Iv,
        kc_body::b2::Cv::Words(w) => B2Cv::Words(w),
    };
    let halves = halves.map(|h| match h {
        kc_body::b2::Half::Lanes(w) => B2Half::Lanes(w),
        kc_body::b2::Half::Felts(w) => B2Half::Felts(w),
    });
    let count = match count {
        kc_body::b2::Count::Imm(t) => B2Count::Imm(t),
        kc_body::b2::Count::Word { base, delta } => B2Count::Word { base, delta },
    };
    (cv, halves, count)
}

fn b3_cv(cv: kc_body::b3::Cv<Cell>) -> B3Cv {
    match cv {
        kc_body::b3::Cv::Iv => B3Cv::Iv,
        kc_body::b3::Cv::Words(w) => B3Cv::Words(w),
    }
}

fn b3_block(block: kc_body::b3::Block<Cell>) -> B3Block {
    match block {
        kc_body::b3::Block::Lanes(w) => B3Block::Lanes(w),
        kc_body::b3::Block::Felts(w) => B3Block::Felts(w),
    }
}

/// An arena read position: the arena and its next word's index ([`KcBuild::Cursor`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaAt {
    pub(crate) arena: super::instr::ArenaId,
    pub(crate) at: u32,
}

impl ArenaAt {
    pub(crate) fn new(arena: super::instr::ArenaId, at: u32) -> Self {
        Self { arena, at }
    }
}

#[cfg(test)]
thread_local! {
    /// Test only (`lfm::kc_gates_tests`): the pooled requests lowered on this thread, by form:
    /// `Pool`, `Release`, `Fresh`, then the code constants the pool held and lacked (closed pool),
    /// then the code constants taken from a key's rows.
    pub(crate) static CONST_ASKS: std::cell::Cell<[u64; 6]> = const { std::cell::Cell::new([0; 6]) };
}

#[cfg(test)]
fn note_ask(form: usize) {
    CONST_ASKS.with(|c| {
        let mut n = c.get();
        n[form] += 1;
        c.set(n);
    });
}

#[cfg(test)]
fn note_code(b: &LfmBuilder, word: super::word::LfmWord) {
    match b.closed_row(word) {
        Some(Some(_)) => note_ask(3),
        Some(None) => note_ask(4),
        None => {}
    }
}

fn code_fe(c: Code) -> FE {
    match c {
        Code::Zero => FE::zero(),
        Code::One => FE::one(),
        Code::Value(v) => FE::from(v),
        Code::TwoInv => super::whir_fold::two_inv(),
        Code::NewtonScale(_) | Code::NewtonShift(_) => {
            panic!("a Newton constant is an extension constant")
        }
    }
}

impl KcBuild for LfmBuilder {
    const HASH: kc_body::NodeHash = KC_HASH;
    type Felt = Felt;
    type Ext = Ext;
    type Cell = Cell;
    type Bit = Bit;
    type LitFelt = FE;
    type LitExt = FEE;
    type LitByte = u8;
    type Digest = WrapDigest;
    type CapTable = CapHandle;
    type Cursor = ArenaAt;

    fn eadd(&mut self, a: Ext, b: Ext) -> Ext {
        LfmBuilder::eadd(self, a, b)
    }
    fn esub(&mut self, a: Ext, b: Ext) -> Ext {
        LfmBuilder::esub(self, a, b)
    }
    fn emul(&mut self, a: Ext, b: Ext) -> Ext {
        LfmBuilder::emul(self, a, b)
    }
    fn emul_add(&mut self, a: Ext, b: Ext, c: Ext) -> Ext {
        LfmBuilder::emul_add(self, a, b, c)
    }
    fn ediv(&mut self, a: Ext, b: Ext) -> Ext {
        LfmBuilder::ediv(self, a, b)
    }
    fn assert_eq_ext(&mut self, a: Ext, b: Ext) {
        LfmBuilder::assert_eq_ext(self, a, b)
    }
    #[track_caller]
    fn ext_lit(&mut self, v: FEE) -> Ext {
        LfmBuilder::ext_lit(self, &v)
    }
    /// A release row is read at its decided address, checked to hold the value
    /// ([`LfmBuilder::release_row`]); a fresh or undecided request goes through the pool as before
    /// (its census and its layout unchanged). A decision the pool contradicts is an internal
    /// error, not an accepted program.
    #[track_caller]
    fn ext_const_use(&mut self, c: ConstUse<FEE>) -> Ext {
        #[cfg(test)]
        note_ask(match c {
            ConstUse::Pool(_) => 0,
            ConstUse::Release(..) => 1,
            ConstUse::Fresh(_) => 2,
        });
        match c {
            ConstUse::Release(addr, v) => Ext(self.release_row(addr, super::word::ext_word(&v))),
            ConstUse::Fresh(v) => {
                let first = self.next_addr();
                let e = self.ext_const(&v);
                assert!(
                    e.addr().0 >= first,
                    "a pooled request resolved off its decision (fresh row)"
                );
                e
            }
            ConstUse::Pool(v) => {
                self.no_undecided_request();
                self.ext_const(&v)
            }
        }
    }
    /// Inside an admitted K / C body the code's row is its key's ([`LfmBuilder::kc_code`], each
    /// row checked against the pool when the body starts); elsewhere the pool resolves it.
    #[track_caller]
    fn ext_code(&mut self, c: Code) -> Ext {
        let v = code_fee(c);
        let word = super::word::ext_word(&v);
        #[cfg(test)]
        note_code(self, word);
        match self.kc_code(word) {
            Some(addr) => {
                #[cfg(test)]
                note_ask(5);
                Ext(addr)
            }
            None => self.ext_const(&v),
        }
    }
    fn mul(&mut self, a: Felt, b: Felt) -> Felt {
        LfmBuilder::mul(self, a, b)
    }
    /// As [`KcBuild::ext_const_use`], in the base field.
    #[track_caller]
    fn felt_const_use(&mut self, c: ConstUse<FE>) -> Felt {
        #[cfg(test)]
        note_ask(match c {
            ConstUse::Pool(_) => 0,
            ConstUse::Release(..) => 1,
            ConstUse::Fresh(_) => 2,
        });
        match c {
            ConstUse::Release(addr, v) => Felt(self.release_row(addr, super::word::base_word(v))),
            ConstUse::Fresh(v) => {
                let first = self.next_addr();
                let f = self.felt_const(v);
                assert!(
                    f.addr().0 >= first,
                    "a pooled request resolved off its decision (fresh row)"
                );
                f
            }
            ConstUse::Pool(v) => {
                self.no_undecided_request();
                self.felt_const(v)
            }
        }
    }
    /// As [`KcBuild::ext_code`].
    #[track_caller]
    fn word_code(&mut self, lanes: [u64; 4]) -> Cell {
        let word = core::array::from_fn(|l| FE::from(lanes[l]));
        #[cfg(test)]
        note_code(self, word);
        match self.kc_code(word) {
            Some(addr) => {
                #[cfg(test)]
                note_ask(5);
                super::builder::DigestVal(addr).as_cell()
            }
            None => self.digest_const(word).as_cell(),
        }
    }
    fn felt_cell(&mut self, f: Felt) -> Cell {
        f.as_cell()
    }
    fn add(&mut self, a: Felt, b: Felt) -> Felt {
        LfmBuilder::add(self, a, b)
    }
    fn sub(&mut self, a: Felt, b: Felt) -> Felt {
        LfmBuilder::sub(self, a, b)
    }
    fn div(&mut self, a: Felt, b: Felt) -> Felt {
        LfmBuilder::div(self, a, b)
    }
    fn assert_eq(&mut self, a: Felt, b: Felt) {
        LfmBuilder::assert_eq(self, a, b)
    }
    #[track_caller]
    fn felt_lit(&mut self, v: FE) -> Felt {
        LfmBuilder::felt_lit(self, v)
    }
    fn lit_le(&mut self, bytes: &[u8], shift: u32) -> FE {
        assert!(bytes.len() <= 4, "a literal half holds at most four bytes");
        let v = bytes
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &v)| acc | (u64::from(v) << (8 * i)));
        FE::from(v << (8 * shift))
    }
    fn bit_dec32(&mut self, x: Felt) -> [Bit; 32] {
        let bits = LfmBuilder::bit_dec(self, x, 32);
        bits.try_into().expect("a 32-bit decomposition")
    }
    fn be_halves(&mut self, v: Felt) -> [Felt; 2] {
        LfmBuilder::bit_dec_be_halves(self, v)
    }
    fn bit_felt(&mut self, bit: Bit) -> Felt {
        bit.as_felt()
    }
    fn felt_bit(&mut self, f: Felt) -> Bit {
        Bit(f.addr())
    }
    fn felt_ext(&mut self, f: Felt) -> Ext {
        f.as_ext()
    }
    fn cell_felt(&mut self, c: Cell) -> Felt {
        Felt(c.addr())
    }
    fn ext_cell(&mut self, e: Ext) -> Cell {
        e.as_cell()
    }
    fn digest_of(&mut self, words: &[Cell]) -> WrapDigest {
        assert_eq!(
            words.len(),
            KC_NODE_WORDS,
            "a node is the build's hash's words"
        );
        WrapDigest::from_cells(words)
    }
    fn pack_ext(&mut self, coords: &[Felt]) -> Ext {
        let coords: [Felt; crate::tables::types::EXT_DEGREE] = coords
            .try_into()
            .expect("an extension wire has the field's coordinates");
        LfmBuilder::pack_ext(self, coords)
    }
    fn cap_table(&mut self, words: &[Cell]) -> CapHandle {
        LfmBuilder::cap_table(self, words)
    }
    fn cap_read(&mut self, table: CapHandle, bits: &[Bit]) -> Cell {
        LfmBuilder::cap_read(self, table, bits)
    }
    fn select(&mut self, bit: Bit, l: Cell, r: Cell) -> [Cell; 2] {
        let (a, b) = LfmBuilder::select(self, bit, l, r);
        [a, b]
    }
    fn b3_compress(
        &mut self,
        cv: kc_body::b3::Cv<Cell>,
        block: kc_body::b3::Block<Cell>,
        block_len: u8,
        flags: u8,
    ) -> [Cell; 2] {
        LfmBuilder::b3_compress(self, b3_cv(cv), b3_block(block), block_len, flags)
    }
    fn b3_compress_rev(
        &mut self,
        cv: kc_body::b3::Cv<Cell>,
        block: kc_body::b3::Block<Cell>,
        block_len: u8,
        flags: u8,
    ) -> [Cell; 4] {
        let ([d0, d1], [r0, r1]) =
            LfmBuilder::b3_compress_rev(self, b3_cv(cv), b3_block(block), block_len, flags);
        [d0, d1, r0, r1]
    }
    fn b2_compress(
        &mut self,
        outlen: u8,
        cv: kc_body::b2::Cv<Cell>,
        halves: [kc_body::b2::Half<Cell>; 2],
        count: kc_body::b2::Count<Cell>,
        last: bool,
    ) -> [Cell; 4] {
        let (cv, halves, count) = b2_args(cv, halves, count);
        LfmBuilder::b2_compress_at(self, outlen, cv, halves, count, last, false, false).words
    }
    fn b2_compress_tail(
        &mut self,
        outlen: u8,
        cv: kc_body::b2::Cv<Cell>,
        halves: [kc_body::b2::Half<Cell>; 2],
        count: kc_body::b2::Count<Cell>,
        last: bool,
    ) -> [Cell; 5] {
        let (cv, halves, count) = b2_args(cv, halves, count);
        let o = LfmBuilder::b2_compress_at(self, outlen, cv, halves, count, last, true, false);
        let [w0, w1, w2, w3] = o.words;
        [w0, w1, w2, w3, o.tail.expect("asked for its tail word")]
    }
    fn mul_add(&mut self, a: Felt, b: Felt, c: Felt) -> Felt {
        LfmBuilder::mul_add(self, a, b, c)
    }
    fn emul_base(&mut self, a: Ext, b: Felt) -> Ext {
        LfmBuilder::emul_base(self, a, b)
    }
    /// As [`KcBuild::ext_code`].
    #[track_caller]
    fn felt_code(&mut self, c: Code) -> Felt {
        let v = code_fe(c);
        let word = super::word::base_word(v);
        #[cfg(test)]
        note_code(self, word);
        match self.kc_code(word) {
            Some(addr) => {
                #[cfg(test)]
                note_ask(5);
                Felt(addr)
            }
            None => self.felt_const(v),
        }
    }
    fn unpack(&mut self, w: Cell) -> [Felt; 4] {
        LfmBuilder::unpack(self, w)
    }
    fn pack_word(&mut self, lanes: [Felt; 4]) -> Cell {
        LfmBuilder::pack_word(self, lanes)
    }
    fn hint_run(&mut self, at: &mut ArenaAt, count: usize) -> Vec<Ext> {
        let run = LfmBuilder::hint_run(self, at.arena, &mut at.at, count);
        assert_eq!(run.len(), count, "a run is its count's words");
        run
    }
    #[track_caller]
    fn hint_word(&mut self, at: &mut ArenaAt) -> Cell {
        let c = LfmBuilder::hint_word(self, at.arena, at.at);
        at.at += 1;
        c
    }
    fn cell_ext(&mut self, c: Cell) -> Ext {
        c.as_ext()
    }
    fn mux(&mut self, bit: Bit, l: Cell, r: Cell) -> Cell {
        LfmBuilder::mux(self, bit, l, r)
    }
    fn bit_dec(&mut self, x: Felt, n: usize) -> Vec<Bit> {
        let bits = LfmBuilder::bit_dec(self, x, n);
        assert_eq!(bits.len(), n, "a decomposition is its count's bits");
        bits
    }
    fn enter(&mut self, label: &'static str) {
        super::builder::census_hook::mark(label, true);
    }
    fn leave(&mut self, label: &'static str) {
        super::builder::census_hook::mark(label, false);
    }
    /// A builder with a release library takes pieces ([`LfmBuilder::kc_piece`]); any other runs
    /// the body (today's emission).
    fn piece<O: kc_body::piece::PieceOut<Self>>(
        &mut self,
        key: &kc_body::piece::PieceKey<FE, FEE>,
        ports: &kc_body::piece::Ports<Self>,
        body: impl FnOnce(&mut Self, &kc_body::piece::Ports<Self>) -> O,
    ) -> O {
        #[cfg(any(test, feature = "canon-tiers"))]
        {
            use super::builder::kc_piece::BOUNDARY_LABEL;
            let mark = self.piece_boundary(key.label);
            if mark {
                super::builder::census_hook::mark(BOUNDARY_LABEL, true);
            }
            let out = self.kc_piece(key, ports, body);
            if mark {
                super::builder::census_hook::mark(BOUNDARY_LABEL, false);
            }
            out
        }
        #[cfg(not(any(test, feature = "canon-tiers")))]
        {
            let _ = key;
            body(self, ports)
        }
    }
}

#[cfg(test)]
mod tests {
    use kc_body::{ConstUse, KcBuild};

    use super::super::builder::LfmBuilder;
    use super::super::word::ext_word;
    use crate::tables::types::{FE, FEE, GoldilocksExtension};

    fn fee(x: u64) -> FEE {
        FE::from(x).to_extension::<GoldilocksExtension>()
    }

    /// A closed pool holding 11, and 11's release row.
    fn closed() -> (LfmBuilder, u64) {
        let mut b = LfmBuilder::new().with_uniform_literals(true);
        b.intern_release(&[ext_word(&fee(11))]);
        b.close_pool();
        let addr = b.ext_const(&fee(11)).addr().0;
        (b, addr)
    }

    /// ★ Inside an admitted K / C body (its key's code rows set) a request left to the pool is an error,
    /// in the base field and in the extension; outside one the pool answers it.
    #[test]
    fn an_undecided_request_in_an_admitted_body_is_an_error() {
        let (mut b, addr) = closed();
        let felt = |b: &mut LfmBuilder| {
            KcBuild::felt_const_use(b, ConstUse::Pool(FE::from(11)));
        };
        let ext = |b: &mut LfmBuilder| {
            assert_eq!(
                KcBuild::ext_const_use(b, ConstUse::Pool(fee(11))).addr().0,
                addr
            );
        };
        let asks: [&dyn Fn(&mut LfmBuilder); 2] = [&felt, &ext];
        asks.iter().for_each(|ask| ask(&mut b));
        b.set_kc_codes(Some(&[]));
        for ask in asks {
            let asked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ask(&mut b)));
            let why = asked.expect_err("an undecided request");
            let why = why.downcast_ref::<&str>().expect("its message");
            assert!(why.contains("no decided row"), "{why}");
        }
        b.set_kc_codes(None);
        asks.iter().for_each(|ask| ask(&mut b));
    }

    /// A decided pooled request lowers where the pool reads it (the release row, a fresh row);
    /// the undecided form is the pool's own request; a decision the pool contradicts is refused.
    #[test]
    fn const_use_lowers_as_decided_or_refuses() {
        let (mut b, addr) = closed();
        let r = KcBuild::ext_const_use(&mut b, ConstUse::Release(addr, fee(11)));
        assert_eq!(r.addr().0, addr);
        let first = b.next_addr();
        let f = KcBuild::ext_const_use(&mut b, ConstUse::Fresh(fee(12)));
        assert!(f.addr().0 >= first);
        let p = KcBuild::ext_const_use(&mut b, ConstUse::Pool(fee(11)));
        assert_eq!(p.addr().0, addr);
        for (wrong, why) in [
            (ConstUse::Release(addr + 1, fee(11)), "release row"),
            (ConstUse::Fresh(fee(11)), "fresh row"),
        ] {
            let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let (mut b, _) = closed();
                let _ = KcBuild::ext_const_use(&mut b, wrong);
            }));
            assert!(refused.is_err(), "a wrong {why} decision was lowered");
        }
    }

    /// A release row is checked by address while the closed pool is unchanged (its index) and by
    /// the pool after a change: either way a row of another pooled word is refused.
    #[cfg(feature = "parallel")]
    #[test]
    fn release_row_refuses_another_words_row() {
        let pooled = || {
            let mut b = LfmBuilder::new().with_uniform_literals(true);
            b.intern_release(&[11, 12, 13].map(|x| ext_word(&fee(x))));
            b.close_pool();
            let rows = [11, 12, 13].map(|x| b.ext_const(&fee(x)).addr().0);
            (b, rows)
        };
        for changed in [false, true] {
            // The pool changed after the close: a part's constant taken in (`resume_at`).
            let take = |b: &mut LfmBuilder| {
                if changed {
                    let _ = b.seal();
                    let at = b.next_addr() + 10;
                    b.resume_at(at, 0, &[([7, 0, 0, 0], at - 5)]).unwrap();
                }
            };
            let (mut b, rows) = pooled();
            take(&mut b);
            for (i, &row) in rows.iter().enumerate() {
                let r = KcBuild::ext_const_use(&mut b, ConstUse::Release(row, fee(11 + i as u64)));
                assert_eq!(r.addr().0, row);
            }
            for (row, x) in [(rows[2], 11), (rows[0], 12), (rows[1], 13)] {
                let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let (mut b, _) = pooled();
                    take(&mut b);
                    let _ = KcBuild::ext_const_use(&mut b, ConstUse::Release(row, fee(x)));
                }));
                assert!(
                    refused.is_err(),
                    "{x}'s request lowered on another word's row"
                );
            }
        }
    }
}
