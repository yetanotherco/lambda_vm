//! Design B's K / C groups, stage 1 of the replay plan: the canonical
//! structural key of a K or C group ([`KcShape`]) and the decisions the emitter used to take from
//! values, lifted into it.
//!
//! The key is bytes, never a `Debug` rendering: a domain tag, then fields in a fixed order, each
//! integer eight little-endian bytes, each byte string its length then its bytes, each sequence
//! its count then its items, each optional value a presence byte first. Under that grammar two
//! keys are equal exactly when every field is, so an equal key means an equal input to the body
//! as far as the key reaches. What the key holds is the classifier's
//! ([`super::whir_block::WhirBlockPlan::kc_classify`]).
//!
//! The value-dependent emission branches, each now a classifier output in the key:
//! * a unit coefficient is read directly, any other is a fresh literal multiplied in
//!   (`whir_bus::emit_affine`): [`TermOp`];
//! * a zero constant after a term is skipped, a nonzero one is a fresh literal added, a termless
//!   affine is one fresh literal whatever its value: [`Tail`];
//! * a pooled constant request (a bus id) reads the closed prologue's row when it holds the word,
//!   and is a fresh row otherwise: [`ConstUse`];
//! * a preprocessed column folded entry by entry, zero entries skipped
//!   (`preprocessed::emit_const_mle_at`): not reachable from an admitted group, whose tables route
//!   only as `None`, `LocalBytes` or `Timestamp` (the admission refuses every other route).

// Stage 1 holds the key next to today's string key: the walk reads the admission alone, the
// differential harness the key; the replay (stage 4) reads the rest.
#![cfg_attr(not(test), allow(dead_code))]

use multilinear::logup::Affine;
use stark::multilinear_logup::InteractionShape;

use crate::tables::types::{FEE, GoldilocksExtension};

use super::word::ext_word;

type Aff = Affine<GoldilocksExtension>;
type Shape = InteractionShape<GoldilocksExtension>;

/// The key's domain tag and version.
pub(crate) const KC_SHAPE_DOMAIN: &[u8; 8] = b"KCSHAPE1";

/// The canonical key writer ([`KcShape`]'s grammar).
pub(crate) struct KeyW {
    buf: Vec<u8>,
}

impl Default for KeyW {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyW {
    pub(crate) fn new() -> Self {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(KC_SHAPE_DOMAIN);
        Self { buf }
    }
    /// A field tag (one byte).
    pub(crate) fn tag(&mut self, t: u8) {
        self.buf.push(t);
    }
    pub(crate) fn u64(&mut self, x: u64) {
        self.buf.extend_from_slice(&x.to_le_bytes());
    }
    pub(crate) fn usize(&mut self, x: usize) {
        self.u64(x as u64);
    }
    pub(crate) fn bool(&mut self, x: bool) {
        self.buf.push(u8::from(x));
    }
    /// A byte string: its length, then its bytes.
    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.usize(b.len());
        self.buf.extend_from_slice(b);
    }
    pub(crate) fn opt_usize(&mut self, x: Option<usize>) {
        match x {
            None => self.bool(false),
            Some(v) => {
                self.bool(true);
                self.usize(v);
            }
        }
    }
    pub(crate) fn finish(self) -> KcShape {
        KcShape(self.buf)
    }
    /// Bytes written so far (the domain tag included).
    pub(crate) fn written(&self) -> usize {
        self.buf.len()
    }
}

/// A reader over [`KeyW`]'s grammar. Every read is `None` past the end.
pub(crate) struct KeyR<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> KeyR<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let out = self.bytes.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(out)
    }
    pub(crate) fn tag(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    /// Bytes read so far.
    pub(crate) fn at(&self) -> usize {
        self.at
    }
    /// `n` raw bytes (the domain tag).
    pub(crate) fn raw(&mut self, n: usize) -> Option<&'a [u8]> {
        self.take(n)
    }
    pub(crate) fn u64(&mut self) -> Option<u64> {
        self.take(8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("eight bytes")))
    }
    pub(crate) fn usize(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }
    pub(crate) fn bool(&mut self) -> Option<bool> {
        match self.tag()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    pub(crate) fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.usize()?;
        self.take(n)
    }
    pub(crate) fn opt_usize(&mut self) -> Option<Option<usize>> {
        Some(if self.bool()? {
            Some(self.usize()?)
        } else {
            None
        })
    }
    /// Whether every byte was read.
    pub(crate) fn done(&self) -> bool {
        self.at == self.bytes.len()
    }
}

/// A K or C group's canonical structural key ([`KeyW`]'s bytes).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub(crate) struct KcShape(Vec<u8>);

impl KcShape {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    /// The section ending right before the eight-byte length at `end` (the classifier writes each
    /// tail section's length after it), when it starts with `tag`: the section and its start.
    fn section_before(&self, end: usize, tag: u8) -> Option<(&[u8], usize)> {
        let at = end.checked_sub(8)?;
        let len =
            usize::try_from(u64::from_le_bytes(self.0.get(at..end)?.try_into().ok()?)).ok()?;
        let start = at.checked_sub(len)?;
        let section = self.0.get(start..at)?;
        (section.first() == Some(&tag)).then_some((section, start))
    }
    /// The key's last section (its body's format and frame inputs, tag 11 first). The key's tail
    /// is three sections, each followed by its length (eight little-endian bytes): the tables' DAG
    /// digests (tag 12), the pooled-request rows (tag 13), then this one.
    pub(crate) fn config_section(&self) -> Option<&[u8]> {
        self.section_before(self.0.len(), 11).map(|(s, _)| s)
    }
    /// The key's pooled-request rows (tag 13 first), ahead of [`Self::config_section`].
    pub(crate) fn rows_section(&self) -> Option<&[u8]> {
        let (_, config) = self.section_before(self.0.len(), 11)?;
        self.section_before(config, 13).map(|(s, _)| s)
    }
    /// The key's tables' DAG digests (tag 12 first), ahead of [`Self::rows_section`].
    pub(crate) fn irs_section(&self) -> Option<&[u8]> {
        let (_, config) = self.section_before(self.0.len(), 11)?;
        let (_, rows) = self.section_before(config, 13)?;
        self.section_before(rows, 12).map(|(s, _)| s)
    }
    /// BLAKE3 of the key (a report and a name; equality is on the bytes).
    pub(crate) fn digest(&self) -> [u8; 32] {
        *blake3::hash(&self.0).as_bytes()
    }
}

/// How the emitter folds one affine term ([`super::whir_bus::emit_affine`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TermOp {
    /// Coefficient one: the factor read directly (copied first, added after).
    Unit,
    /// Any other coefficient: a fresh literal, multiplied (first) or multiply-added (after).
    Scaled,
}

/// The affine's constant, as the emitter treats it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tail {
    /// A termless affine: one fresh literal, zero included (the wire must exist).
    Literal,
    /// A zero constant after at least one term: nothing emitted.
    Skip,
    /// A nonzero constant after at least one term: a fresh literal added.
    Add,
}

/// A pooled constant request resolved against the closed prologue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConstUse {
    /// The prologue holds the word: its row at this address.
    Release(u64),
    /// The prologue lacks it: a fresh row (the pool is closed).
    Fresh,
}

/// The decisions [`super::whir_bus::emit_affine`] takes on `a`: per term its factor slot and its
/// [`TermOp`], then its [`Tail`].
pub(crate) fn affine_decisions(a: &Aff) -> (Vec<(usize, TermOp)>, Tail) {
    let terms = a
        .terms()
        .iter()
        .map(|(slot, c)| {
            (
                *slot,
                if *c == FEE::one() {
                    TermOp::Unit
                } else {
                    TermOp::Scaled
                },
            )
        })
        .collect();
    let tail = if a.terms().is_empty() {
        Tail::Literal
    } else if *a.constant_term() == FEE::zero() {
        Tail::Skip
    } else {
        Tail::Add
    };
    (terms, tail)
}

/// One affine's decisions into the key.
pub(crate) fn put_affine(w: &mut KeyW, a: &Aff) {
    let (terms, tail) = affine_decisions(a);
    w.usize(terms.len());
    for (slot, op) in terms {
        w.usize(slot);
        w.bool(op == TermOp::Unit);
    }
    w.tag(match tail {
        Tail::Literal => 0,
        Tail::Skip => 1,
        Tail::Add => 2,
    });
}

/// One interaction's decisions into the key: its bus id's pool resolution (`pool` looks a word up
/// in the closed prologue), its numerator, its element count and each element.
pub(crate) fn put_shape(w: &mut KeyW, s: &Shape, pool: &dyn Fn(&[u64; 4]) -> Option<u64>) {
    match bus_id_use(s, pool) {
        ConstUse::Fresh => w.tag(0),
        ConstUse::Release(addr) => {
            w.tag(1);
            w.u64(addr);
        }
    }
    put_affine(w, &s.numerator);
    w.usize(s.elements.len());
    for e in &s.elements {
        put_affine(w, e);
    }
}

/// The interaction's bus id request (`ext_const`, interned): the closed prologue's row or fresh.
pub(crate) fn bus_id_use(s: &Shape, pool: &dyn Fn(&[u64; 4]) -> Option<u64>) -> ConstUse {
    let word = ext_word(&s.bus_id);
    let key: [u64; 4] = core::array::from_fn(|i| {
        use math::field::traits::IsPrimeField;
        crate::tables::types::GoldilocksField::canonical(word[i].value())
    });
    pool(&key).map_or(ConstUse::Fresh, ConstUse::Release)
}

/// Where an affine literal source sits in a group's shapes (the form [`affine_lanes`] gives): the shape set
/// (0 the group's own buses, 1 its global class, 2 its local class), the table (its position in
/// the group, or among the class members), the interaction, the component (0 the numerator,
/// `1 + e` element `e`) and the part (`j < terms` the `j`-th coefficient, `terms` the constant).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct AffId {
    pub(crate) set: u8,
    pub(crate) table: u32,
    pub(crate) interaction: u32,
    pub(crate) component: u32,
    pub(crate) part: u32,
}

/// Every affine literal source of `shapes` (one table's interactions), each coefficient and each
/// constant whatever its decision, in a structural order (the key fixes it), as canonical lanes.
pub(crate) fn affine_lanes(
    set: u8,
    table: u32,
    shapes: &[Shape],
    out: &mut Vec<(AffId, [u64; 4])>,
) {
    let canon = |v: &FEE| -> [u64; 4] {
        let word = ext_word(v);
        core::array::from_fn(|i| {
            use math::field::traits::IsPrimeField;
            crate::tables::types::GoldilocksField::canonical(word[i].value())
        })
    };
    for (i, s) in shapes.iter().enumerate() {
        for (c, a) in core::iter::once(&s.numerator)
            .chain(&s.elements)
            .enumerate()
        {
            let id = |part: usize| AffId {
                set,
                table,
                interaction: i as u32,
                component: c as u32,
                part: part as u32,
            };
            for (j, (_, coef)) in a.terms().iter().enumerate() {
                out.push((id(j), canon(coef)));
            }
            out.push((id(a.terms().len()), canon(a.constant_term())));
        }
    }
}

/// The release generation's marker for component `c` of the affine source `id` (a canonical
/// Goldilocks value, below `2^63`, never 0 or 1; distinct per `(id, c)` up to a 64-bit mix's
/// collisions, which the generation checks: [`super::kc_bundle::GenRec`]).
#[cfg_attr(not(any(test, feature = "canon-tiers")), allow(dead_code))]
pub(crate) fn aff_marker(id: AffId, c: usize) -> u64 {
    let mut x = 0x4b43_4d41_524b_4552u64; // "KCMARKER"
    for v in [
        u64::from(id.set),
        u64::from(id.table),
        u64::from(id.interaction),
        u64::from(id.component),
        u64::from(id.part),
        c as u64,
    ] {
        // splitmix64 over each field.
        x = x.wrapping_add(v).wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x = z ^ (z >> 31);
    }
    (x >> 1).max(2)
}

/// Review R-KCREPLAY-RO F3: the release generation's second, independent marker for component `c`
/// of the affine source `id`, in `[2^63, p)` (the upper half of the canonical words, where
/// [`aff_marker`] never lands): a lane that a non-injective function of its source would leave
/// unmoved at the low marker (a wrapped-negative test, a sign or a top bit) moves here, and the
/// generation then refuses its key ([`super::kc_bundle::GenRec`] requires both runs to agree).
#[cfg_attr(not(any(test, feature = "canon-tiers")), allow(dead_code))]
pub(crate) fn aff_marker_hi(id: AffId, c: usize) -> u64 {
    let mut x = 0x4b43_4849_4d41_524bu64; // "KCHIMARK"
    for v in [
        u64::from(id.set),
        u64::from(id.table),
        u64::from(id.interaction),
        u64::from(id.component),
        u64::from(id.part),
        c as u64,
    ] {
        x = x.wrapping_add(v).wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x = z ^ (z >> 31);
    }
    // 2^63 + (below 2^62): canonical (below p = 2^64 - 2^32 + 1) and in the upper half.
    (1u64 << 63) | (x >> 2)
}

#[cfg(any(test, feature = "canon-tiers"))]
thread_local! {
    /// While set (with `census_hook::OVR_AFF`), [`marked_bus`] takes the second marker set
    /// ([`aff_marker_hi`]); the release generation's second marker run. Set by code only, never
    /// by a proof or env.
    pub(crate) static MARK_HI: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// `shapes` (one table's interactions, set `set`, table `table` as [`affine_lanes`] names them)
/// with every coefficient and every constant [`affine_lanes`] reads replaced by its marker
/// ([`aff_marker`], one per lane component; [`aff_marker_hi`] while [`MARK_HI`] is set); bus ids
/// and term slots unchanged. The release generation runs the value-blind body on it to locate
/// each literal lane's affine source.
#[cfg_attr(not(any(test, feature = "canon-tiers")), allow(dead_code))]
pub(crate) fn marked_bus(set: u8, table: u32, shapes: &[Shape]) -> Vec<Shape> {
    use crate::tables::types::FE;
    #[cfg(any(test, feature = "canon-tiers"))]
    let hi = MARK_HI.with(core::cell::Cell::get);
    #[cfg(not(any(test, feature = "canon-tiers")))]
    let hi = false;
    let marker = if hi { aff_marker_hi } else { aff_marker };
    let mark = |id: AffId| -> FEE { FEE::new(core::array::from_fn(|c| FE::from(marker(id, c)))) };
    shapes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let affine = |c: usize, a: &Aff| {
                let id = |part: usize| AffId {
                    set,
                    table,
                    interaction: i as u32,
                    component: c as u32,
                    part: part as u32,
                };
                let terms = a
                    .terms()
                    .iter()
                    .enumerate()
                    .map(|(j, (slot, _))| (*slot, mark(id(j))))
                    .collect();
                Aff::new(terms, mark(id(a.terms().len())))
            };
            Shape {
                numerator: affine(0, &s.numerator),
                bus_id: s.bus_id,
                elements: s
                    .elements
                    .iter()
                    .enumerate()
                    .map(|(e, a)| affine(1 + e, a))
                    .collect(),
            }
        })
        .collect()
}

/// The admission facts of a group, gathered by the classifier: a group is replay-eligible exactly
/// when [`kc_admit`] accepts them. Each refusal names its fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KcFacts {
    /// The plan's own class of the group.
    pub(crate) class: Option<char>,
    /// Each table's kind, in group order.
    pub(crate) kinds: Vec<String>,
    /// Each table's route tag ([`RouteTag`]), in group order.
    pub(crate) routes: Vec<RouteTag>,
    /// Route 2 anywhere: a route-2 leaf, a routed group, or any route-2 cell in the front.
    pub(crate) route2: bool,
    /// A gate is set on the builder.
    pub(crate) gated: bool,
    /// The builder's literal form: uniform literals, closed pool.
    pub(crate) uniform: bool,
    pub(crate) pool_closed: bool,
    /// A prepared opening settles one of the group's tables.
    pub(crate) prepared: bool,
    /// Review R-KCREPLAY-RO N1: the fork's entry transcript holds a plan value the key reduces to
    /// a length or a flag (constant or conditional bytes pending, a bounded tail, a live cell or a
    /// seed; [`super::transcript_replay::TranscriptReplay::kc_holds_values`]).
    pub(crate) entry_values: bool,
}

/// A table's route, as the key and the admission read it (`whir_block::Route` without its
/// columns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteTag {
    None,
    Bitwise,
    ConstMle,
    Page,
    Prepared,
    Timestamp,
    LocalBytes,
    JumpdestStep,
}

impl RouteTag {
    pub(crate) fn byte(self) -> u8 {
        match self {
            RouteTag::None => 0,
            RouteTag::Bitwise => 1,
            RouteTag::ConstMle => 2,
            RouteTag::Page => 3,
            RouteTag::Prepared => 4,
            RouteTag::Timestamp => 5,
            RouteTag::LocalBytes => 6,
            RouteTag::JumpdestStep => 7,
        }
    }
}

/// ★ Replay admission: `Ok(class)` for a K or C group whose body the key can determine, else the
/// first fact that excludes it (the group then takes today's checked emission). K: every table
/// KECCAK_RND or LOCAL_BYTES; C: every table CPU. Every table routes `None`, `LocalBytes` or
/// `Timestamp`: never `ConstMle` (whose fold skips zero entries and pools the others by value),
/// `Page`, `Prepared`, `Bitwise` or `JumpdestStep`. No route 2, no gate, uniform literals over a
/// closed pool, no prepared opening.
pub(crate) fn kc_admit(f: &KcFacts) -> Result<char, &'static str> {
    let class = match f.class {
        Some(c @ ('K' | 'C')) => c,
        _ => return Err("not a K or C group"),
    };
    if f.kinds.is_empty() || f.kinds.len() != f.routes.len() {
        return Err("no tables");
    }
    let kinds_ok = f.kinds.iter().all(|k| match class {
        'K' => k == "KECCAK_RND" || k == "LOCAL_BYTES",
        _ => k == "CPU",
    });
    if !kinds_ok {
        return Err("a table outside the class's kinds");
    }
    if !f.routes.iter().all(|r| {
        matches!(
            r,
            RouteTag::None | RouteTag::LocalBytes | RouteTag::Timestamp
        )
    }) {
        return Err("a table on a value-folding route");
    }
    if f.route2 {
        return Err("route 2");
    }
    if f.gated {
        return Err("gated");
    }
    if !f.uniform || !f.pool_closed {
        return Err("not the uniform literal form over a closed pool");
    }
    if f.prepared {
        return Err("a prepared opening");
    }
    if f.entry_values {
        return Err("constant bytes pending at the fork");
    }
    Ok(class)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::types::FE;

    fn fee(x: u64) -> FEE {
        FE::from(x).to_extension::<GoldilocksExtension>()
    }

    fn good(class: char) -> KcFacts {
        let (kinds, routes) = match class {
            'K' => (
                vec!["KECCAK_RND".to_string(), "LOCAL_BYTES".to_string()],
                vec![RouteTag::None, RouteTag::LocalBytes],
            ),
            _ => (vec!["CPU".to_string()], vec![RouteTag::Timestamp]),
        };
        KcFacts {
            class: Some(class),
            kinds,
            routes,
            route2: false,
            gated: false,
            uniform: true,
            pool_closed: true,
            prepared: false,
            entry_values: false,
        }
    }

    /// Each admission fact, flipped alone, excludes an otherwise admitted K and C group.
    #[test]
    fn kc_admission_refuses_each_fact() {
        assert_eq!(kc_admit(&good('K')), Ok('K'));
        assert_eq!(kc_admit(&good('C')), Ok('C'));
        type Flip = (&'static str, Box<dyn Fn(&mut KcFacts)>);
        let flips: Vec<Flip> = vec![
            ("class F", Box::new(|f: &mut KcFacts| f.class = Some('F'))),
            ("no class", Box::new(|f: &mut KcFacts| f.class = None)),
            (
                "no tables",
                Box::new(|f: &mut KcFacts| {
                    f.kinds.clear();
                    f.routes.clear();
                }),
            ),
            (
                "foreign kind",
                Box::new(|f: &mut KcFacts| f.kinds[0] = "REGISTER".into()),
            ),
            (
                "ConstMle",
                Box::new(|f: &mut KcFacts| f.routes[0] = RouteTag::ConstMle),
            ),
            (
                "Page",
                Box::new(|f: &mut KcFacts| f.routes[0] = RouteTag::Page),
            ),
            (
                "Prepared route",
                Box::new(|f: &mut KcFacts| f.routes[0] = RouteTag::Prepared),
            ),
            (
                "Bitwise",
                Box::new(|f: &mut KcFacts| f.routes[0] = RouteTag::Bitwise),
            ),
            (
                "JumpdestStep",
                Box::new(|f: &mut KcFacts| f.routes[0] = RouteTag::JumpdestStep),
            ),
            ("route 2", Box::new(|f: &mut KcFacts| f.route2 = true)),
            ("gated", Box::new(|f: &mut KcFacts| f.gated = true)),
            (
                "interned literals",
                Box::new(|f: &mut KcFacts| f.uniform = false),
            ),
            (
                "open pool",
                Box::new(|f: &mut KcFacts| f.pool_closed = false),
            ),
            ("prepared", Box::new(|f: &mut KcFacts| f.prepared = true)),
            (
                "entry values (N1)",
                Box::new(|f: &mut KcFacts| f.entry_values = true),
            ),
        ];
        for class in ['K', 'C'] {
            for (name, flip) in &flips {
                let mut f = good(class);
                flip(&mut f);
                assert!(kc_admit(&f).is_err(), "{class}: {name} admitted");
            }
        }
        // A C table in a K group and the converse.
        let mut f = good('K');
        f.kinds[0] = "CPU".into();
        assert!(kc_admit(&f).is_err());
        let mut f = good('C');
        f.kinds[0] = "KECCAK_RND".into();
        assert!(kc_admit(&f).is_err());
    }

    /// The lifted decisions are `emit_affine`'s: a unit coefficient (and only it) is read
    /// directly; the tail is a literal for a termless affine (zero included), skipped for a zero
    /// constant after a term, added otherwise. Checked against the emitter's own branch census on
    /// a builder (`coef1` / `const0` counts) over every case.
    #[test]
    fn affine_decisions_match_the_emitter() {
        use super::super::builder::{LfmBuilder, census_hook};
        let cases: Vec<Aff> = vec![
            Aff::constant(FEE::zero()),
            Aff::constant(fee(7)),
            Aff::factor(0),
            Aff::new(vec![(0, FEE::one()), (1, fee(3))], FEE::zero()),
            Aff::new(vec![(1, fee(3)), (0, FEE::one())], fee(5)),
            Aff::new(vec![(2, fee(2))], FEE::zero()),
            Aff::new(vec![(0, FEE::one()), (1, FEE::one())], fee(1)),
        ];
        for a in &cases {
            let (terms, tail) = affine_decisions(a);
            census_hook::BRANCHES.with(|b| *b.borrow_mut() = Some(Default::default()));
            let mut b = LfmBuilder::new().with_uniform_literals(true);
            let values: Vec<_> = (0..3).map(|i| b.ext_lit(&fee(100 + i))).collect();
            let _ = super::super::whir_bus::emit_affine(&mut b, a, &values);
            let m = census_hook::BRANCHES
                .with(|b| b.borrow_mut().take())
                .unwrap_or_default();
            let count = |kind: &str, fired: bool| -> u64 {
                m.iter()
                    .filter(|((k, _, f), _)| *k == kind && *f == fired)
                    .map(|(_, n)| *n)
                    .sum()
            };
            let units = terms.iter().filter(|t| t.1 == TermOp::Unit).count() as u64;
            assert_eq!(count("coef1", true), units, "{a:?}");
            assert_eq!(count("coef1", false), terms.len() as u64 - units, "{a:?}");
            match tail {
                Tail::Literal => assert_eq!(count("const0", true) + count("const0", false), 0),
                Tail::Skip => assert_eq!((count("const0", true), count("const0", false)), (1, 0)),
                Tail::Add => assert_eq!((count("const0", true), count("const0", false)), (0, 1)),
            }
        }
    }

    /// The key grammar is injective on the cases that break naive concatenation, and every
    /// lifted decision moves the key.
    #[test]
    fn kc_key_is_canonical() {
        let key = |f: &dyn Fn(&mut KeyW)| {
            let mut w = KeyW::new();
            f(&mut w);
            w.finish()
        };
        assert_ne!(
            key(&|w| {
                w.bytes(b"ab");
                w.bytes(b"c")
            }),
            key(&|w| {
                w.bytes(b"a");
                w.bytes(b"bc")
            })
        );
        assert_ne!(key(&|w| w.opt_usize(None)), key(&|w| w.opt_usize(Some(0))));
        let aff = |a: Aff| key(&|w| put_affine(w, &a));
        let base = aff(Aff::new(vec![(0, fee(3))], fee(5)));
        assert_ne!(
            base,
            aff(Aff::new(vec![(0, FEE::one())], fee(5))),
            "unit vs scaled"
        );
        assert_ne!(
            base,
            aff(Aff::new(vec![(0, fee(3))], FEE::zero())),
            "skip vs add"
        );
        assert_ne!(
            base,
            aff(Aff::new(vec![(1, fee(3))], fee(5))),
            "factor slot"
        );
        assert_ne!(base, aff(Aff::constant(fee(5))), "termless");
        // Values that keep every decision keep the key (they are literal lanes, not structure).
        assert_eq!(base, aff(Aff::new(vec![(0, fee(4))], fee(9))));
        // The bus id's pool resolution.
        let shape = Shape {
            numerator: Aff::factor(0),
            bus_id: fee(11),
            elements: vec![Aff::factor(1)],
        };
        let none = |_: &[u64; 4]| None;
        let at = |_: &[u64; 4]| Some(40u64);
        let at2 = |_: &[u64; 4]| Some(41u64);
        let k = |p: &dyn Fn(&[u64; 4]) -> Option<u64>| key(&|w| put_shape(w, &shape, p));
        assert_ne!(k(&none), k(&at));
        assert_ne!(k(&at), k(&at2));
        assert!(k(&at).as_bytes().starts_with(KC_SHAPE_DOMAIN));
    }
}
