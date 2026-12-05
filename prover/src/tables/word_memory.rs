//! Aligned 8-byte RAM under [`MemoryFormat::Words`](super::fused_memory::MemoryFormat::Words).
//!
//! ## Tokens
//!
//! [`BusId::MemWord`] carries `(address_lo, address_hi, timestamp, lo, hi)`. Keep the address
//! split: packing 64 bits into one field element aliases high and low addresses. PAGE_W alone mints
//! tokens, using an aligned base and preprocessed offset, so unaligned or noncanonical keys cannot
//! balance.
//!
//! An access consumes and produces one token at the same key and boolean multiplicity. The two
//! IsHalfword-checked step limbs make the consumed timestamp strictly earlier than the produced
//! timestamp, which comes from the clock. This rules out cycles, so each access needs a chain back
//! to PAGE_W.
//!
//! The word halves are canonical. PAGE_W supplies checked or verifier-derived init halves. Loads
//! pass them through, stores write checked halves or checked bytes, and other chips write checked
//! words. Preserve the store checks because register words can be noncanonical. A byte
//! decomposition uses all eight checked bytes ([`byte_pair_checks`], [`word_of_bytes`]).
//!
//! ## MEMW_W messages
//!
//! [`BusId::MemWordMsg`] writes ([`MESSAGE_WRITE`]) provide the new word, with MEMW_W binding the
//! old word from its consumed token. Accesses ([`MESSAGE_ACCESS`]) provide both, equal for a read.
//! Keep distinct kind constants: the fingerprint has no arity term, so a write would otherwise
//! alias an access with a zero new word.

use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};

use super::types::BusId;

/// The kind constant that leads a chip's access message (old and new word).
pub(crate) const MESSAGE_ACCESS: u64 = 0;
/// The kind constant that leads a chip's write message (new word only).
pub(crate) const MESSAGE_WRITE: u64 = 1;

/// A word's bytes: one word token covers this many.
pub const WORD_BYTES: u64 = 8;

pub(crate) fn column(c: usize) -> BusValue {
    BusValue::Packed {
        start_column: c,
        packing: Packing::Direct,
    }
}

pub(crate) fn term(coefficient: i64, column: usize) -> LinearTerm {
    LinearTerm::Column {
        coefficient,
        column,
    }
}

/// A word token's five values: the key's two elements, the timestamp, the
/// word's two halves.
pub(crate) fn token(
    address: [BusValue; 2],
    timestamp: BusValue,
    word: [BusValue; 2],
) -> Vec<BusValue> {
    let [address_lo, address_hi] = address;
    let [lo, hi] = word;
    vec![address_lo, address_hi, timestamp, lo, hi]
}

/// A chip's write message: the kind [`MESSAGE_WRITE`], the address, the
/// timestamp, the new word.
pub(crate) fn write_message(
    address: [BusValue; 2],
    timestamp: BusValue,
    new: [BusValue; 2],
) -> Vec<BusValue> {
    let [address_lo, address_hi] = address;
    let [new_lo, new_hi] = new;
    vec![
        BusValue::constant(MESSAGE_WRITE),
        address_lo,
        address_hi,
        timestamp,
        new_lo,
        new_hi,
    ]
}

/// A chip's access message: the kind [`MESSAGE_ACCESS`], the address, the
/// timestamp, the old word and the new one (equal for a read).
pub(crate) fn access_message(
    address: [BusValue; 2],
    timestamp: BusValue,
    old: [BusValue; 2],
    new: [BusValue; 2],
) -> Vec<BusValue> {
    let [address_lo, address_hi] = address;
    let [old_lo, old_hi] = old;
    let [new_lo, new_hi] = new;
    vec![
        BusValue::constant(MESSAGE_ACCESS),
        address_lo,
        address_hi,
        timestamp,
        old_lo,
        old_hi,
        new_lo,
        new_hi,
    ]
}

/// The columns a pass-through word check reads ([`word_check_interactions`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WordCheck {
    /// The word's address: its low and its high 32-bit word.
    pub(crate) address: [usize; 2],
    /// The access's timestamp.
    pub(crate) timestamp: usize,
    /// The word the consumed token carries.
    pub(crate) old: [usize; 2],
    /// The word the produced token carries.
    pub(crate) new: [usize; 2],
    /// `timestamp − old_timestamp − 1`, as two 16-bit limbs.
    pub(crate) step: [usize; 2],
}

/// At `mu`, range-check the step limbs and consume the old token at `timestamp - 1 - STEP_0 -
/// 2^16·STEP_1`. The new token uses `timestamp` and the same key and multiplicity, so this check
/// cannot mint a word.
pub(crate) fn word_check_interactions(c: &WordCheck, mu: Multiplicity) -> Vec<BusInteraction> {
    word_check_of(
        [column(c.address[0]), column(c.address[1])],
        c.timestamp,
        [column(c.old[0]), column(c.old[1])],
        [column(c.new[0]), column(c.new[1])],
        c.step,
        mu,
    )
}

/// [`word_check_interactions`] over expressions: the key `address`, the
/// consumed word `old` and the produced word `new` each any linear form (a
/// CPU word table's key is its dispatched address less a one-hot offset, and
/// its words are byte sums), the timestamp and the limbs columns.
pub(crate) fn word_check_of(
    address: [BusValue; 2],
    timestamp: usize,
    old: [BusValue; 2],
    new: [BusValue; 2],
    step: [usize; 2],
    mu: Multiplicity,
) -> Vec<BusInteraction> {
    let old_timestamp = BusValue::linear(vec![
        term(1, timestamp),
        term(-1, step[0]),
        term(-(1 << 16), step[1]),
        LinearTerm::Constant(-1),
    ]);
    let mut interactions = Vec::with_capacity(4);
    for limb in step {
        interactions.push(BusInteraction::sender(
            BusId::IsHalfword,
            mu.clone(),
            vec![column(limb)],
        ));
    }
    interactions.push(BusInteraction::sender(
        BusId::MemWord,
        mu.clone(),
        token(address.clone(), old_timestamp, old),
    ));
    interactions.push(BusInteraction::receiver(
        BusId::MemWord,
        mu,
        token(address, column(timestamp), new),
    ));
    interactions
}

/// `timestamp − old_timestamp − 1` of a word access, which two 16-bit limbs
/// hold: the old timestamp strictly earlier and at most `2^32` before. Anything
/// else is refused with the reason, never laid out with wrapped limbs.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn step_less_one(old_timestamp: u64, timestamp: u64) -> Result<u32, String> {
    if old_timestamp >= timestamp {
        return Err(format!(
            "a word access consumes an earlier token: {old_timestamp} → {timestamp}"
        ));
    }
    u32::try_from(timestamp - old_timestamp - 1).map_err(|_| {
        format!("a word access steps at most 2^32 timestamps: {old_timestamp} → {timestamp}")
    })
}

/// The limbs `(STEP_0, STEP_1)` of a step less one.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn step_limbs(step: u32) -> (u16, u16) {
    (step as u16, (step >> 16) as u16)
}

/// A word's half from four byte columns, little-endian:
/// `b[0] + 2^8·b[1] + 2^16·b[2] + 2^24·b[3]`.
pub(crate) fn word_of_bytes(bytes: &[usize]) -> BusValue {
    debug_assert_eq!(bytes.len(), 4, "a half is four bytes");
    BusValue::linear(
        bytes
            .iter()
            .enumerate()
            .map(|(k, &b)| term(1 << (8 * k), b))
            .collect(),
    )
}

/// `ARE_BYTES` on byte columns (an even count: a word's eight, or a
/// register's bytes a table places), two a lookup, all at `mu`: with all eight
/// of a word's bytes checked, their sum is the word's one decomposition.
pub(crate) fn byte_pair_checks(bytes: &[usize], mu: Multiplicity) -> Vec<BusInteraction> {
    debug_assert!(bytes.len().is_multiple_of(2), "bytes in pairs");
    bytes
        .chunks_exact(2)
        .map(|pair| {
            BusInteraction::sender(
                BusId::AreBytes,
                mu.clone(),
                vec![column(pair[0]), column(pair[1])],
            )
        })
        .collect()
}

/// A word held as eight byte columns: its two 32-bit halves
/// ([`word_of_bytes`]) and the four `ARE_BYTES` pairs on the same columns
/// ([`byte_pair_checks`]) at `mu`, from one list so the halves are sums of
/// checked bytes only.
pub(crate) fn checked_word(
    bytes: &[usize],
    mu: Multiplicity,
) -> ([BusValue; 2], Vec<BusInteraction>) {
    debug_assert_eq!(bytes.len(), 8, "a word is eight bytes");
    (
        [word_of_bytes(&bytes[..4]), word_of_bytes(&bytes[4..])],
        byte_pair_checks(bytes, mu),
    )
}

/// A 64-bit word's two 32-bit halves, low first.
#[inline]
pub(crate) fn halves(word: u64) -> (u32, u32) {
    (word as u32, (word >> 32) as u32)
}
