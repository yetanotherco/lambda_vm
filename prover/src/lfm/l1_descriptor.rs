//! Route 2, piece B1 (7b′ / T2 slice 2): the slot descriptor, bound by one digest.
//!
//! A level-1 program shared by every statement of one tuple cannot take a statement's slots as
//! program constants. It takes them as prover-supplied cells, and this module binds those cells:
//!
//! - **Host.** The verifier admits the statement, governance (`whir_block::r2_leaf_governs`,
//!   D14) runs route 2's statement rules, the verifier derives its slot schedule
//!   ([`slot_plan::slot_schedule`]: kind, presence, log height, class, first stacked cell and page
//!   base of every slot, in canonical class order and class-list order) and from it the descriptor
//!   `D(S)`: the records as words and their BLAKE3 digest under a versioned prefix that also names
//!   the tuple (the class sequence's counts) and the record count ([`descriptor_of`]).
//! - **Level 1.** [`emit_descriptor`] reads every record as hinted arena cells, fixes what the tuple
//!   fixes (each slot's kind and class are program constants of its position), holds presence
//!   boolean, an absent slot all zero, and the height in unary cells (boolean, non-increasing, summing
//!   to the height cell, at most [`HEIGHT_CAP`]), hashes the very cells it hands to its consumers, and
//!   publishes the digest.
//! - **Verifier.** [`check_descriptor`] compares the published digest with `D(S)`. A prover that
//!   hints another statement's records (two equal-height members swapped, an offset or a page base
//!   moved) executes, and is refused here: the comparison is the binding.
//!
//! The program depends on the class sequence alone ([`emit_descriptor`] reads nothing else), so every
//! statement of one tuple runs the same descriptor code. The base statement encoding and its
//! transcript are unchanged: the digest is published by level 1 and compared by the verifier, it is
//! not absorbed into the base transcript (D-ROUTE2-PIECE8-astra, piece 7b′).
#![cfg_attr(feature = "blake2b-320", allow(dead_code))]
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]
#![cfg_attr(not(test), allow(unused_imports))]
use super::builder::{Felt, LfmBuilder};
use super::edsl::{self, Blake3Digest};
use super::mask;
use crate::block_whir::slot_plan::{self, CLASS_ORDER, RECORD_BYTES, RECORD_KINDS, class_list};
use crate::tables::types::FE;

/// The domain bytes of a descriptor's prefix (bytes `8..32`).
#[cfg(test)]
pub(crate) const DESCRIPTOR_DOMAIN: [u8; 24] = *b"LAMBDAVM_ROUTE2_DESCRIPT";

/// The descriptor encoding's version (prefix bytes `32..40`). A verifier constant.
#[cfg(test)]
pub(crate) const DESCRIPTOR_VERSION: u64 = 1;

/// Words a slot record takes: kind, presence, log height, class, first stacked cell, page base.
#[cfg(test)]
pub(crate) const RECORD_WORDS: usize = 6;

/// The tallest log height a slot may state: a table's rows are at most `2^`[`HEIGHT_CAP`] (the
/// product format's stack, `2^27` cells a polynomial). A verifier constant; the per-slot profile
/// bound (piece C1) is at most this.
pub(crate) const HEIGHT_CAP: usize = 27;

/// One statement's descriptor: its class sequence, its records as words and their digest.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub(crate) struct Descriptor {
    pub classes: String,
    pub words: Vec<u64>,
    pub digest: DescDigest,
}

// ======================= the descriptor's hash, at the build's width =======================
//
// Every descriptor version (B1, v2..v5) and the statement identity hash under ONE pair of
// functions, the host's [`desc_hash`] and level 1's [`emit_desc_hash`], so the two cannot part.
// At 32-byte nodes the hash is `Blake3Std` with the 64-byte prefix compressed into a program
// constant ([`prefix_midstate`]): today's digests and programs. Under a BLAKE2b build it is
// RFC 7693 BLAKE2b at the node width (40 bytes under `blake2b-320`: a descriptor binds two freely
// varying inputs, the statement and the program's cells, so a 32-byte digest would cap it at a
// 2^128 collision): the prefix is the first half of the first 128-byte block, the words follow as
// their eight big-endian bytes, and every counter is a program constant (a descriptor's length
// is the tuple's).

/// A descriptor digest, a statement identity: one node wide (32 bytes; 40 under `blake2b-320`).
#[cfg(test)]
pub(crate) type DescDigest = multilinear::whir_commit::Commitment;

/// The node-width BLAKE2b the descriptors hash under in a BLAKE2b build.
#[cfg(feature = "blake2b-320")]
pub(crate) type DescB2 = crypto::hash::blake2b::Blake2b320;
#[cfg(all(feature = "blake2b-256", not(feature = "blake2b-320")))]
pub(crate) type DescB2 = crypto::hash::blake2b::Blake2b256;

/// The host's descriptor hash: `H(prefix ‖ each word's eight big-endian bytes)`, `H` the build's
/// (module section above).
#[cfg(test)]
pub(crate) fn desc_hash(prefix: &[u8; 64], words: &[u64]) -> DescDigest {
    let mut bytes = Vec::with_capacity(64 + 8 * words.len());
    bytes.extend_from_slice(prefix);
    for w in words {
        bytes.extend_from_slice(&w.to_be_bytes());
    }
    desc_hash_bytes(&bytes)
}

/// The build's descriptor hash of a byte string (the statement identity's framed calls too).
#[cfg(test)]
pub(crate) fn desc_hash_bytes(bytes: &[u8]) -> DescDigest {
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        let mut h = <DescB2 as digest::Digest>::new();
        digest::Digest::update(&mut h, bytes);
        digest::Digest::finalize(h).into()
    }
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    {
        use crypto::hash::blake3::Blake3Std;
        use digest::Update;
        let mut h = Blake3Std::new();
        h.update(bytes);
        h.finalize_digest()
    }
}

/// Level 1's [`desc_hash`] of `prefix` (a program constant) and the cells `values`, each value its
/// canonical eight big-endian bytes: a node-width digest ([`super::edsl::NODE_WORDS`] words; under
/// `blake2b-320` the third is the tail `(h8, h9, 0, 0)`).
#[cfg(test)]
pub(crate) fn emit_desc_hash(
    b: &mut LfmBuilder,
    prefix: &[u8; 64],
    values: &[Felt],
) -> edsl::WrapDigest {
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        let lanes: [super::builder::Cell; 4] = core::array::from_fn(|w| {
            let word: [FE; 4] = core::array::from_fn(|l| {
                let at = 16 * w + 4 * l;
                let v = u32::from_le_bytes(prefix[at..at + 4].try_into().expect("four bytes"));
                FE::from(u64::from(v))
            });
            b.digest_const(word).as_cell()
        });
        let o = edsl::blake2b_felts(b, edsl::B2_OUTLEN, Some(lanes), values);
        edsl::b2_digest(&o)
    }
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    {
        edsl::blake3_felts_resumed(b, &prefix_midstate(prefix), 1, values)
    }
}

/// A node-width digest's `u32` lanes as [`super::edsl::NODE_WORDS`] words of four, the bytes
/// little-endian in each lane; a 40-byte digest's last word is `(h8, h9, 0, 0)`: its two spare
/// lanes are zero, as the B2L head writes the tail word.
#[cfg(test)]
pub(crate) fn desc_lanes(d: &DescDigest) -> [[u32; 4]; edsl::NODE_WORDS] {
    core::array::from_fn(|w| {
        core::array::from_fn(|l| {
            let at = 4 * (4 * w + l);
            d.get(at..at + 4)
                .map_or(0, |c| u32::from_le_bytes(c.try_into().expect("four bytes")))
        })
    })
}

/// `u32` limbs of a node-width digest (8; 10 under `blake2b-320`): each its own word, so no limb
/// can alias another value modulo `p` the way a `u64` chunk can.
#[cfg(test)]
pub(crate) const DIGEST_LIMBS: usize = edsl::NODE_HALVES;

/// A node-width digest as [`DIGEST_LIMBS`] little-endian `u32` limbs, one word each.
#[cfg(test)]
pub(crate) fn digest_limbs(d: &DescDigest) -> [u64; DIGEST_LIMBS] {
    core::array::from_fn(|i| {
        u64::from(u32::from_le_bytes(
            d[4 * i..4 * i + 4].try_into().expect("four bytes"),
        ))
    })
}

/// The identity words descriptors v2..v4 open with: the identity's four big-endian `u64` words at
/// 32-byte nodes (today's encoding); its [`DIGEST_LIMBS`] limbs in a 40-byte build (a `u64` chunk
/// of a digest can exceed `p`, and the circuit's cell would then not be the hashed word).
#[cfg(test)]
pub(crate) fn identity_words(id: &DescDigest) -> Vec<u64> {
    if cfg!(feature = "blake2b-320") {
        digest_limbs(id).to_vec()
    } else {
        id.chunks_exact(8)
            .map(|c| u64::from_be_bytes(c.try_into().expect("8 bytes")))
            .collect()
    }
}

/// [`identity_words`]' count: 4, or [`DIGEST_LIMBS`] in a 40-byte build.
#[cfg(test)]
pub(crate) const IDENTITY_WORDS: usize = if cfg!(feature = "blake2b-320") {
    DIGEST_LIMBS
} else {
    4
};

/// A descriptor version as the build's prefix carries it: today's number at 32-byte nodes; under
/// `blake2b-320` the number in a 160-bit space (`0xA0_0000 | v`), so no 160 descriptor prefix
/// equals a 128 one whatever the hash.
#[cfg(test)]
pub(crate) const fn suite_version(v: u64) -> u64 {
    if cfg!(feature = "blake2b-320") {
        0x00A0_0000 | v
    } else {
        v
    }
}

/// The tuple a class sequence states: its groups of each class in [`CLASS_ORDER`]. Refuses a
/// sequence that is not canonical (classes sorted, one page group, last) or a count past 255.
#[cfg(test)]
pub(crate) fn tuple_of(classes: &str) -> Result<[u8; 6], String> {
    let rank = |c: char| CLASS_ORDER.iter().position(|&k| k == c);
    let ranks: Vec<usize> = classes
        .chars()
        .map(|c| rank(c).ok_or_else(|| format!("{c} is not a slot class")))
        .collect::<Result<_, _>>()?;
    if ranks.windows(2).any(|w| w[0] > w[1]) {
        return Err(format!("the classes {classes} are not in canonical order"));
    }
    if classes.matches('P').count() != 1 || !classes.ends_with('P') {
        return Err(format!("the classes {classes}: not one page group, last"));
    }
    let mut tuple = [0u8; 6];
    for r in ranks {
        tuple[r] = tuple[r]
            .checked_add(1)
            .ok_or_else(|| format!("the classes {classes}: over 255 groups of one class"))?;
    }
    Ok(tuple)
}

/// The slots of a class sequence in record order: (class, kind id) for each.
#[cfg(test)]
pub(crate) fn slots_of(classes: &str) -> Result<Vec<(char, u8)>, String> {
    let mut slots = Vec::new();
    for class in classes.chars() {
        let list = class_list(class);
        if list.is_empty() {
            return Err(format!("{class} has no slot list"));
        }
        for (kind, n) in list {
            let id = RECORD_KINDS
                .iter()
                .position(|k| *k == kind)
                .ok_or_else(|| format!("{kind} has no record kind"))?;
            slots.extend(std::iter::repeat_n((class, id as u8), n));
        }
    }
    Ok(slots)
}

/// The descriptor's one-block prefix: `0xFF × 8` (no canonical value's big-endian bytes), the
/// domain, the version, the record count and the tuple.
#[cfg(test)]
pub(crate) fn descriptor_prefix(classes: &str) -> Result<[u8; 64], String> {
    let tuple = tuple_of(classes)?;
    let records = slots_of(classes)?.len() as u64;
    let mut prefix = [0u8; 64];
    prefix[..8].fill(0xFF);
    prefix[8..32].copy_from_slice(&DESCRIPTOR_DOMAIN);
    prefix[32..40].copy_from_slice(&suite_version(DESCRIPTOR_VERSION).to_be_bytes());
    prefix[40..48].copy_from_slice(&records.to_be_bytes());
    prefix[48..54].copy_from_slice(&tuple);
    Ok(prefix)
}

/// [`desc_hash`]`(prefix, words)`: what level 1 hashes ([`emit_desc_hash`]). At 32-byte nodes
/// `Blake3Std`, the 7-round one-chunk chain (standard BLAKE3 up to 1,024 bytes, its own framing
/// past one chunk), the hash level 1's compressions compute.
#[cfg(test)]
pub(crate) fn descriptor_digest(classes: &str, words: &[u64]) -> Result<DescDigest, String> {
    Ok(desc_hash(&descriptor_prefix(classes)?, words))
}

/// The descriptor of an admitted statement's slot schedule.
#[cfg(test)]
pub(crate) fn descriptor_of(schedule: &slot_plan::SlotSchedule) -> Result<Descriptor, String> {
    let slots = slots_of(&schedule.classes)?;
    if schedule.records.len() != slots.len() * RECORD_BYTES {
        return Err(format!(
            "{} record bytes for {} slots",
            schedule.records.len(),
            slots.len()
        ));
    }
    let mut words = Vec::with_capacity(slots.len() * RECORD_WORDS);
    for r in schedule.records.chunks_exact(RECORD_BYTES) {
        let u32_at = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]) as u64;
        words.extend_from_slice(&[
            r[0] as u64,
            r[1] as u64,
            r[2] as u64,
            r[3] as u64,
            u32_at(4),
            u32_at(8),
        ]);
    }
    let digest = descriptor_digest(&schedule.classes, &words)?;
    Ok(Descriptor {
        classes: schedule.classes.clone(),
        words,
        digest,
    })
}

/// The verifier's comparison: the digest level 1 published (its [`edsl::NODE_WORDS`] words of four
/// `u32` lanes) against the admitted statement's, every lane: a 40-byte digest's two spare lanes
/// must be zero.
#[cfg(test)]
pub(crate) fn check_descriptor(
    published: &[[u64; 4]; edsl::NODE_WORDS],
    expected: &Descriptor,
) -> Result<(), String> {
    let want = desc_lanes(&expected.digest);
    let mut equal = true;
    for (word, want) in published.iter().zip(&want) {
        for (&lane, &want) in word.iter().zip(want) {
            u32::try_from(lane).map_err(|_| "a digest lane past 32 bits".to_string())?;
            equal &= lane == u64::from(want);
        }
    }
    if !equal {
        return Err(format!(
            "the published slot descriptor is not the statement's ({} slots of {})",
            expected.words.len() / RECORD_WORDS,
            expected.classes
        ));
    }
    Ok(())
}

/// One slot's cells, as level 1's consumers read them: the cells the digest hashed.
#[derive(Clone, Debug)]
#[cfg(test)]
pub(crate) struct SlotCells {
    pub presence: Felt,
    pub height: Felt,
    /// The height in unary: `u_k = [height >= k]`, `k = 1..=`[`HEIGHT_CAP`].
    pub unary: Vec<Felt>,
    #[allow(dead_code)]
    pub offset: Felt,
    pub aux: Felt,
}

/// Where a descriptor's hinted cells sit in the arena: each slot's six record words, then its
/// [`HEIGHT_CAP`] unary bits.
#[cfg(test)]
pub(crate) const SLOT_ARENA_WORDS: usize = RECORD_WORDS + HEIGHT_CAP;

/// The arena values for `words` (a descriptor's records): each record, then its unary height.
/// A height past [`HEIGHT_CAP`] gets all-ones bits (the program refuses it).
#[cfg(test)]
pub(crate) fn descriptor_arena(words: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(words.len() / RECORD_WORDS * SLOT_ARENA_WORDS);
    for r in words.chunks_exact(RECORD_WORDS) {
        out.extend_from_slice(r);
        out.extend((1..=HEIGHT_CAP as u64).map(|k| u64::from(r[2] >= k)));
    }
    out
}

/// Level 1's descriptor for the class sequence `classes`, from `arena` words `base..`: every slot's
/// cells checked as the module header says, the records hashed under the descriptor prefix, and the
/// digest published. Emits the same code for every statement of the tuple.
#[cfg(test)]
pub(crate) fn emit_descriptor(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
) -> Result<(Vec<SlotCells>, Blake3Digest), String> {
    let prefix = descriptor_prefix(classes)?;
    let (cells, hashed) = read_slot_cells(b, arena, base, classes)?;
    let digest = emit_desc_hash(b, &prefix, &hashed);
    for &cell in digest.cells() {
        b.public(cell);
    }
    Ok((cells, digest))
}

/// [`emit_descriptor`]'s cells without the hash: every slot's record words checked as the module
/// header says, and the words to hash in order (route 2, B4b: descriptor v2 hashes them too).
#[cfg(test)]
pub(crate) fn read_slot_cells(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
) -> Result<(Vec<SlotCells>, Vec<Felt>), String> {
    let slots = slots_of(classes)?;
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    let mut hashed = Vec::with_capacity(slots.len() * RECORD_WORDS);
    let mut cells = Vec::with_capacity(slots.len());
    for (s, &(class, kind)) in slots.iter().enumerate() {
        let at = base + (s * SLOT_ARENA_WORDS) as u32;
        let w: Vec<Felt> = (0..RECORD_WORDS as u32)
            .map(|i| b.hint_felt(arena, at + i))
            .collect();
        let (k, p, h, c, offset, aux) = (w[0], w[1], w[2], w[3], w[4], w[5]);
        // The tuple fixes each position's kind and class.
        let kind_c = b.felt_const(FE::from(u64::from(kind)));
        b.assert_eq(k, kind_c);
        let class_c = b.felt_const(FE::from(class as u64));
        b.assert_eq(c, class_c);
        // Presence boolean; an absent slot states nothing.
        let presence = match mask::presence_cell(b, p) {
            mask::Presence::Cell(p) => p,
            mask::Presence::Const(_) => unreachable!("a cell"),
        };
        let absent = b.sub(one, presence);
        for v in [h, offset, aux] {
            let stated = b.mul(absent, v);
            b.assert_eq(stated, zero);
        }
        // The height in unary, at most HEIGHT_CAP, equal to the height cell.
        let bits: Vec<Felt> = (0..HEIGHT_CAP as u32)
            .map(|i| b.hint_felt(arena, at + RECORD_WORDS as u32 + i))
            .collect();
        let unary = match mask::height_cells(b, bits) {
            mask::Height::Cell(bits) => bits,
            mask::Height::Const { .. } => unreachable!("cells"),
        };
        let mut sum = zero;
        for &u in &unary {
            sum = b.add(sum, u);
        }
        b.assert_eq(sum, h);
        hashed.extend_from_slice(&w);
        cells.push(SlotCells {
            presence,
            height: h,
            unary,
            offset,
            aux,
        });
    }
    Ok((cells, hashed))
}

/// The chaining value after the descriptor's prefix block: the IV compressed over its 16
/// little-endian words, counter 0, `block_len` 64, `CHUNK_START` (the first block of a longer
/// message). A program constant: a hinted midstate would leave the prefix unbound.
#[cfg(test)]
pub(crate) fn prefix_midstate(prefix: &[u8; 64]) -> [u32; 8] {
    use crypto::hash::blake3::chain::{BLOCK_LEN, block_flags};
    use crypto::hash::blake3::{BLAKE3_IV, BLAKE3_STANDARD_ROUNDS, blake3_compress_rounds};
    let mut m = [0u32; 16];
    for (word, bytes) in m.iter_mut().zip(prefix.chunks_exact(4)) {
        *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
    let out = blake3_compress_rounds(
        &BLAKE3_IV,
        &m,
        0,
        BLOCK_LEN as u32,
        block_flags(0, 2),
        BLAKE3_STANDARD_ROUNDS,
    );
    core::array::from_fn(|i| out[i])
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, word_as_base};

    /// The fixture's tuple: one KECCAK group, one finish group, the page group.
    const CLASSES: &str = "KFP";

    /// A record: (kind, presence, log height, class, first cell, page base).
    type Rec = [u64; RECORD_WORDS];

    /// A statement's records over [`CLASSES`]: every slot absent, then `present` filled in (slot
    /// index → (log height, first cell, page base)).
    fn records(present: &[(usize, u64, u64, u64)]) -> Vec<u64> {
        let slots = slots_of(CLASSES).expect("slots");
        let mut recs: Vec<Rec> = slots
            .iter()
            .map(|&(class, kind)| [u64::from(kind), 0, 0, class as u64, 0, 0])
            .collect();
        for &(s, h, off, aux) in present {
            recs[s][1] = 1;
            recs[s][2] = h;
            recs[s][4] = off;
            recs[s][5] = aux;
        }
        recs.concat()
    }

    /// Two statements of the one tuple: different members present, heights, offsets and pages.
    fn statement_a() -> Vec<u64> {
        // K: five round tables at 16 and the closer; F: three tables; P: two pages.
        let slots = slots_of(CLASSES).expect("slots");
        let f0 = slots.iter().position(|s| s.0 == 'F').unwrap();
        let p0 = slots.iter().position(|s| s.0 == 'P').unwrap();
        records(&[
            (0, 16, 0, 0),
            (1, 16, 1 << 16, 0),
            (2, 16, 2 << 16, 0),
            (3, 16, 3 << 16, 0),
            (4, 16, 4 << 16, 0),
            (5, 16, 5 << 16, 0),
            (f0, 20, 0, 0),
            (f0 + 3, 18, 1 << 20, 0),
            (f0 + 4, 18, (1 << 20) + (1 << 18), 0),
            (p0, 15, 0, 0x581),
            (p0 + 1, 15, 1 << 15, 0x582),
        ])
    }

    fn statement_b() -> Vec<u64> {
        let slots = slots_of(CLASSES).expect("slots");
        let f0 = slots.iter().position(|s| s.0 == 'F').unwrap();
        let p0 = slots.iter().position(|s| s.0 == 'P').unwrap();
        records(&[
            (0, 16, 0, 0),
            (1, 16, 1 << 16, 0),
            (2, 16, 2 << 16, 0),
            (5, 16, 3 << 16, 0),
            (f0 + 1, 21, 0, 0),
            (f0 + 2, 0, 1 << 21, 0),
            (f0 + 7, 17, (1 << 21) + 1, 0),
            (p0 + 2, 19, 0, 0x600),
        ])
    }

    struct Run {
        program_digest: String,
        digest: Option<[[u64; 4]; edsl::NODE_WORDS]>,
        rows: Option<u64>,
    }

    /// Build the tuple's program (one consumer: the present rows `Σ p·2^h`, read from the hashed
    /// cells, published after the digest), execute it on `arena`.
    fn run(arena_words: &[u64]) -> Run {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(0);
        let (cells, _) = emit_descriptor(&mut b, arena, 0, CLASSES).expect("the tuple's program");
        // The consumer: Σ_slots p · Σ_k e_k 2^k, e the one-hot of the unary height.
        let zero = b.felt_const(FE::zero());
        let mut rows = zero;
        for c in &cells {
            let e = mask::one_hot(&mut b, &c.unary);
            let mut at = zero;
            for (k, &ek) in e.iter().enumerate() {
                let pow = b.felt_const(FE::from(1u64 << k));
                let t = b.mul(ek, pow);
                at = b.add(at, t);
            }
            let live = b.mul(c.presence, at);
            rows = b.add(rows, live);
        }
        b.public(rows.as_cell());
        let slots = slots_of(CLASSES).unwrap().len();
        b.set_arena_len(arena, (slots * SLOT_ARENA_WORDS) as u32);
        let program = compile(b.finish());
        let program_digest = crate::lfm::whir_chain_tests::program_digest(&program);
        let words: Vec<_> = arena_words
            .iter()
            .map(|&v| base_word(FE::from(v)))
            .collect();
        match execute(&program, &[words]) {
            Err(_) => Run {
                program_digest,
                digest: None,
                rows: None,
            },
            Ok(exec) => {
                let pubs: Vec<_> = exec.public_words.iter().map(|(_, w)| *w).collect();
                assert_eq!(
                    pubs.len(),
                    edsl::NODE_WORDS + 1,
                    "the digest's words and the rows"
                );
                let lanes = |w: &crate::lfm::word::LfmWord| -> [u64; 4] {
                    core::array::from_fn(|l| w[l].canonical())
                };
                Run {
                    program_digest,
                    digest: Some(core::array::from_fn(|w| lanes(&pubs[w]))),
                    rows: Some(
                        word_as_base(&pubs[edsl::NODE_WORDS])
                            .expect("a base word")
                            .canonical(),
                    ),
                }
            }
        }
    }

    fn descriptor(words: &[u64]) -> Descriptor {
        Descriptor {
            classes: CLASSES.to_string(),
            words: words.to_vec(),
            digest: descriptor_digest(CLASSES, words).expect("digest"),
        }
    }

    fn host_rows(words: &[u64]) -> u64 {
        words.chunks_exact(RECORD_WORDS).map(|r| r[1] << r[2]).sum()
    }

    /// ★ One tuple, one program: two statements with different members, heights, offsets and pages
    /// run the same descriptor code; each publishes its own `D(S)` (equal to the host's) and its
    /// consumer reads the hashed cells (the present rows equal the host's).
    #[test]
    fn one_program_binds_two_statements_of_a_tuple() {
        let (a, b) = (statement_a(), statement_b());
        assert_ne!(a, b);
        let (ra, rb) = (run(&descriptor_arena(&a)), run(&descriptor_arena(&b)));
        assert_eq!(ra.program_digest, rb.program_digest, "one program a tuple");
        for (words, r) in [(&a, &ra), (&b, &rb)] {
            let d = descriptor(words);
            check_descriptor(r.digest.as_ref().expect("executes"), &d)
                .expect("the published descriptor is the statement's");
            assert_eq!(
                r.rows,
                Some(host_rows(words)),
                "the consumer reads the records"
            );
        }
        assert_ne!(descriptor(&a).digest, descriptor(&b).digest);
        // Each statement's proof under the other's descriptor: refused.
        assert!(check_descriptor(ra.digest.as_ref().unwrap(), &descriptor(&b)).is_err());
        println!(
            "R2B1 {} slots, {} arena words a statement, program {}",
            slots_of(CLASSES).unwrap().len(),
            descriptor_arena(&a).len(),
            &ra.program_digest[..16]
        );
    }

    /// Forged hints that keep the program's own checks: they execute, and only the verifier's
    /// comparison with the admitted statement refuses them (the comparison is load-bearing).
    #[test]
    fn a_forged_record_executes_and_the_comparison_refuses_it() {
        let honest = statement_a();
        let d = descriptor(&honest);
        let slots = slots_of(CLASSES).unwrap();
        let p0 = slots.iter().position(|s| s.0 == 'P').unwrap();
        let mut forgeries: Vec<(&str, Vec<u64>)> = Vec::new();
        // Two equal-height members of one group swapped (their first cells exchanged).
        let mut swap = honest.clone();
        swap.swap(RECORD_WORDS + 4, 2 * RECORD_WORDS + 4);
        forgeries.push(("equal-height members swapped", swap));
        // A first stacked cell moved.
        let mut moved = honest.clone();
        moved[3 * RECORD_WORDS + 4] += 1;
        forgeries.push(("an offset moved", moved));
        // A page's base changed.
        let mut page = honest.clone();
        page[p0 * RECORD_WORDS + 5] += 1;
        forgeries.push(("a page base changed", page));
        // A present table dropped from the statement (presence 0, all zeros).
        let mut dropped = honest.clone();
        for i in 1..RECORD_WORDS {
            if i != 3 {
                dropped[4 * RECORD_WORDS + i] = 0;
            }
        }
        forgeries.push(("a table dropped", dropped));
        // A height changed within the cap.
        let mut taller = honest.clone();
        taller[2] += 1;
        forgeries.push(("a height changed", taller));
        for (what, words) in forgeries {
            let r = run(&descriptor_arena(&words));
            let published = r.digest.unwrap_or_else(|| panic!("{what}: executes"));
            assert!(
                check_descriptor(&published, &d).is_err(),
                "{what}: refused by the comparison"
            );
            // Its own descriptor would accept it: without the comparison the forgery passes.
            check_descriptor(&published, &descriptor(&words)).expect("self-consistent");
        }
    }

    /// Hints the program itself refuses: no execution.
    #[test]
    fn the_program_refuses_an_out_of_language_record() {
        let honest = statement_a();
        let slots = slots_of(CLASSES).unwrap();
        let f0 = slots.iter().position(|s| s.0 == 'F').unwrap();
        let rec = |s: usize, i: usize| s * RECORD_WORDS + i;
        let mut cases: Vec<(&str, Vec<u64>, Option<Vec<u64>>)> = Vec::new();
        let mut v = honest.clone();
        v[rec(0, 3)] = 'F' as u64;
        cases.push(("a K slot misclassified as F", v, None));
        let mut v = honest.clone();
        v[rec(f0, 0)] = v[rec(f0 + 1, 0)];
        cases.push(("a slot of another kind", v, None));
        let mut v = honest.clone();
        v[rec(f0, 1)] = 2;
        cases.push(("presence 2", v, None));
        let mut v = honest.clone();
        v[rec(f0, 2)] = HEIGHT_CAP as u64 + 1;
        cases.push(("a height past the cap", v, None));
        let mut v = honest.clone();
        v[rec(f0 + 2, 2)] = 3;
        cases.push(("an absent slot with a height", v, None));
        let mut v = honest.clone();
        v[rec(f0 + 2, 4)] = 7;
        cases.push(("an absent slot with an offset", v, None));
        let mut v = honest.clone();
        v[rec(f0 + 2, 5)] = 9;
        cases.push(("an absent slot with a page base", v, None));
        // Unary bits that do not sum to the height cell (the record keeps the honest height).
        let mut arena = descriptor_arena(&honest);
        arena[f0 * SLOT_ARENA_WORDS + RECORD_WORDS + 20] = 1;
        cases.push(("unary bits past the height", honest.clone(), Some(arena)));
        // Non-monotone unary bits with the honest sum.
        let mut arena = descriptor_arena(&honest);
        let at = f0 * SLOT_ARENA_WORDS + RECORD_WORDS;
        arena[at + 19] = 0;
        arena[at + 20] = 1;
        cases.push(("non-monotone unary bits", honest.clone(), Some(arena)));
        for (what, words, arena) in cases {
            let arena = arena.unwrap_or_else(|| descriptor_arena(&words));
            assert!(run(&arena).digest.is_none(), "{what}: no execution");
        }
        assert!(run(&descriptor_arena(&honest)).digest.is_some());
    }

    /// An absent slot and a present slot of height zero are two statements: both execute, with
    /// different digests and rows.
    #[test]
    fn an_absent_slot_and_a_live_height_zero_slot_differ() {
        let slots = slots_of(CLASSES).unwrap();
        let f0 = slots.iter().position(|s| s.0 == 'F').unwrap();
        let absent = statement_b();
        let mut live = absent.clone();
        live[f0 * RECORD_WORDS + 1] = 1;
        let (ra, rl) = (
            run(&descriptor_arena(&absent)),
            run(&descriptor_arena(&live)),
        );
        check_descriptor(ra.digest.as_ref().unwrap(), &descriptor(&absent)).expect("absent");
        check_descriptor(rl.digest.as_ref().unwrap(), &descriptor(&live)).expect("live");
        assert_ne!(descriptor(&absent).digest, descriptor(&live).digest);
        assert_eq!(
            rl.rows.unwrap(),
            ra.rows.unwrap() + 1,
            "a live height-zero table has a row"
        );
    }

    /// ★ Real statements (run 5, census-gated): each admitted statement's slot schedule gives its
    /// descriptor; its tuple's program executes on those records and publishes `D(S)`; the
    /// verifier's comparison accepts it, and refuses the same program run on another block's
    /// records padded into this tuple (when the class sequences differ, the records do not fit and
    /// the program is another).
    #[test]
    #[ignore = "route-2 B1: needs CENSUS_ELF + CENSUS_FILES (run-5 proofs)"]
    fn real_statements_bind_their_descriptors() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let canon = slot_plan::canonical_order(&slot_plan::frame_labels(&frame));
            st.groups = slot_plan::stated_groups(
                &st.groups,
                &canon,
                frame.local_base.unwrap_or(usize::MAX),
            );
            crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                .expect("admitted");
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let sched = slot_plan::slot_schedule(&frame).expect("schedule");
            let d = descriptor_of(&sched).expect("descriptor");
            let mut b = LfmBuilder::new()
                .with_wrap_hash(edsl::WrapHash::Blake3)
                .with_b3_lean(true);
            let arena = b.declare_arena(0);
            let t = std::time::Instant::now();
            emit_descriptor(&mut b, arena, 0, &d.classes).expect("program");
            let slots = slots_of(&d.classes).unwrap().len();
            b.set_arena_len(arena, (slots * SLOT_ARENA_WORDS) as u32);
            let program = compile(b.finish());
            let emit = t.elapsed().as_secs_f64();
            let words: Vec<_> = descriptor_arena(&d.words)
                .iter()
                .map(|&v| base_word(FE::from(v)))
                .collect();
            let exec = execute(&program, &[words]).expect("the honest records execute");
            let pubs: Vec<_> = exec.public_words.iter().map(|(_, w)| *w).collect();
            let lanes = |w: &crate::lfm::word::LfmWord| -> [u64; 4] {
                core::array::from_fn(|l| w[l].canonical())
            };
            let published: [[u64; 4]; edsl::NODE_WORDS] = core::array::from_fn(|w| lanes(&pubs[w]));
            check_descriptor(&published, &d).expect("the published descriptor is the statement's");
            // A forged record (the first present slot's first cell moved): executes, refused.
            let mut forged = d.words.clone();
            let first = forged
                .chunks_exact(RECORD_WORDS)
                .position(|r| r[1] == 1)
                .expect("a present slot");
            forged[first * RECORD_WORDS + 4] += 1;
            let words: Vec<_> = descriptor_arena(&forged)
                .iter()
                .map(|&v| base_word(FE::from(v)))
                .collect();
            let exec = execute(&program, &[words]).expect("a self-consistent forgery executes");
            let pubs: Vec<_> = exec.public_words.iter().map(|(_, w)| *w).collect();
            let published: [[u64; 4]; edsl::NODE_WORDS] = core::array::from_fn(|w| lanes(&pubs[w]));
            assert!(check_descriptor(&published, &d).is_err());
            println!(
                "R2B1 {path}: classes {} tuple {:?} slots {} present {} arena {} words, \
                 {} instructions, emit+compile {:.3} s, digest {:02x?}",
                d.classes,
                tuple_of(&d.classes).unwrap(),
                slots,
                d.words
                    .chunks_exact(RECORD_WORDS)
                    .filter(|r| r[1] == 1)
                    .count(),
                slots * SLOT_ARENA_WORDS,
                program.instrs.len(),
                emit,
                &d.digest[..8]
            );
        }
    }

    /// The host side: the tuple must be canonical; another tuple is another prefix (and program).
    #[test]
    fn the_tuple_names_the_descriptor() {
        assert_eq!(tuple_of("KKCFP").unwrap(), [2, 1, 0, 0, 1, 1]);
        assert!(tuple_of("FKP").is_err(), "unsorted");
        assert!(tuple_of("KF").is_err(), "no page group");
        assert!(tuple_of("KPP").is_err(), "two page groups");
        assert!(tuple_of("KPF").is_err(), "page not last");
        assert_ne!(
            descriptor_prefix("KFP").unwrap(),
            descriptor_prefix("KFFP").unwrap()
        );
        // The digest is the chain over the prefix block and the words' big-endian bytes.
        let words = statement_a();
        let mut msg = descriptor_prefix(CLASSES).unwrap().to_vec();
        for w in &words {
            msg.extend_from_slice(&w.to_be_bytes());
        }
        assert_eq!(
            crypto::hash::blake3::chain::blake3_chain_rounds(
                &msg,
                crypto::hash::blake3::BLAKE3_STANDARD_ROUNDS
            ),
            descriptor(&words).digest
        );
    }
}
