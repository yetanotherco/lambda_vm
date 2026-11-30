//! The call tables: the accelerator tables of the calls the word memory format
//! takes beyond the COPY chip's, keccak256 and ECREC, each a kind a block
//! statement names by its id.
//!
//! # What a statement says about them
//!
//! A block statement under the word memory format closes its counts with the
//! call tables it holds ([`statement_words`]): [`CALL_TABLES_WORD`], the number
//! of kinds it states, then for each kind its id and its number of tables, the
//! kinds in increasing order of id and every number at least one. A block that
//! makes no such call states `[CALL_TABLES_WORD, 0]`. Under any other memory
//! format the statement absorbs nothing of them, and the verifier refuses any
//! stated kind, since a value absorbed nowhere may ride in no proof.
//!
//! # What the verifier takes
//!
//! [`call_tables_under`] reads the list against the verifier's own constants:
//! each id one of [`CallTable::ALL`], the list in increasing order, each kind
//! with at least one table, at most its cap, and only a kind whose table has
//! landed in this build ([`CallTable::caps`]). Until a kind's table lands, a
//! statement naming it is refused by name, before any AIR is built.
//!
//! A kind keeps its id for good: a later kind takes a new id, so a block that
//! makes no call of it states exactly what it stated before the kind existed.
//! Only the kinds a block names are in its statement, so adding a kind changes
//! no statement of a block that does not use it.
//!
//! # Why a kind with no table is sound to leave out
//!
//! The argument the accelerators' counts rest on (`TableCounts::blake3`): each
//! call table receives its call on the Ecall bus with its own call number as a
//! constant, and no other table receives that number, so a block that made the
//! call and states no table for it leaves the CPU's send unmatched and its bus
//! sum nonzero. A kind's tables are counted, not fixed, so a block that makes no
//! such call carries none of them. Each kind's table pins this argument when it
//! lands.

use crate::Error;
use crate::tables::fused_memory::MemoryFormat;

/// The word a block statement under the word memory format absorbs right after
/// its word tables' counts, before the call tables it states: the list named in
/// the transcript, as `MEMWORDS` names the word tables.
pub const CALL_TABLES_WORD: u64 = u64::from_le_bytes(*b"CALLTABS");

/// A kind of call table, by the id a statement names it with. The ids are
/// constants of the format: never reused, never renumbered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CallTable {
    /// SHA-256 compression: one row a call (ECALL -1).
    Sha256 = 1,
    /// SHA-256's 64 rounds a compression.
    Sha256Round = 2,
    /// SHA-256's message schedule, 48 rows a compression.
    Sha256Schedule = 3,
    /// SHA-256's 64 round constants, a constant table.
    Sha256K = 4,
    /// 256-bit multiply-, add- or subtract-mod: one row a call (ECALL -13).
    Arith256 = 5,
    /// 256-bit wide multiply-add: one row a call (ECALL -14).
    Arith256Wide = 6,
    /// The double/add step table over bn254's base field.
    Bn254Steps = 7,
    /// bn254 G1 add and scalar multiplication: one row a call (ECALL -17).
    Bn254 = 8,
    /// The double/add step table over P-256's base field.
    P256Steps = 9,
    /// P-256 signature verification: one row a call (ECALL -18).
    P256Verify = 10,
    /// BLAKE2b compression: one row a call (ECALL -6).
    Blake2b = 11,
    /// BLAKE2b's rounds, one row a round.
    Blake2bRound = 12,
}

/// What a landed kind's tables may be, as the verifier holds it: at most
/// `max_tables` tables, each at most `2^max_vars` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallCaps {
    pub max_tables: usize,
    pub max_vars: usize,
}

impl CallTable {
    /// Every kind, in increasing order of id.
    pub const ALL: [CallTable; 12] = [
        CallTable::Sha256,
        CallTable::Sha256Round,
        CallTable::Sha256Schedule,
        CallTable::Sha256K,
        CallTable::Arith256,
        CallTable::Arith256Wide,
        CallTable::Bn254Steps,
        CallTable::Bn254,
        CallTable::P256Steps,
        CallTable::P256Verify,
        CallTable::Blake2b,
        CallTable::Blake2bRound,
    ];

    /// The id a statement names this kind with.
    pub const fn id(self) -> u64 {
        self as u64
    }

    /// The kind of id `id`, if this build knows it.
    pub fn from_id(id: u64) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.id() == id)
    }

    /// The kind's table name, which its tables carry as `<NAME>[i]`.
    pub const fn name(self) -> &'static str {
        match self {
            CallTable::Sha256 => "SHA256",
            CallTable::Sha256Round => "SHA256_ROUND",
            CallTable::Sha256Schedule => "SHA256_SCHEDULE",
            CallTable::Sha256K => "SHA256_K",
            CallTable::Arith256 => "ARITH256",
            CallTable::Arith256Wide => "ARITH256_WIDE",
            CallTable::Bn254Steps => "ECDAS_BN254",
            CallTable::Bn254 => "BN254",
            CallTable::P256Steps => "ECDAS_P256",
            CallTable::P256Verify => "P256V",
            CallTable::Blake2b => "BLAKE2B",
            CallTable::Blake2bRound => "BLAKE2B_ROUND",
        }
    }

    /// The kind's caps once its table has landed in this build; `None` until
    /// then, and a statement naming it is refused ([`call_tables_under`]).
    /// Each kind's table sets its own when it lands.
    pub const fn caps(self) -> Option<CallCaps> {
        match self {
            CallTable::Sha256
            | CallTable::Sha256Round
            | CallTable::Sha256Schedule
            | CallTable::Sha256K
            | CallTable::Arith256
            | CallTable::Arith256Wide
            | CallTable::Bn254Steps
            | CallTable::Bn254
            | CallTable::P256Steps
            | CallTable::P256Verify
            | CallTable::Blake2b
            | CallTable::Blake2bRound => None,
        }
    }
}

/// How many bus interactions a table of `kind` has (its aux columns' count,
/// for the trace-size accounting): none for a kind whose table has not landed,
/// which no trace holds.
pub fn bus_interactions_of(kind: CallTable) -> usize {
    match kind {
        CallTable::Sha256
        | CallTable::Sha256Round
        | CallTable::Sha256Schedule
        | CallTable::Sha256K
        | CallTable::Arith256
        | CallTable::Arith256Wide
        | CallTable::Bn254Steps
        | CallTable::Bn254
        | CallTable::P256Steps
        | CallTable::P256Verify
        | CallTable::Blake2b
        | CallTable::Blake2bRound => 0,
    }
}

// The ids are 1, 2, … in `ALL`'s order: none skipped, none twice, so the
// increasing-order rule and `from_id` read the same list.
const _: () = {
    let mut k = 0;
    while k < CallTable::ALL.len() {
        assert!(CallTable::ALL[k].id() == k as u64 + 1);
        k += 1;
    }
};

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, a kind whose table has not landed is taken
    /// as if it had, at a cap of one table of `2^21` rows, and its AIR is a
    /// stand-in ([`stand_in_air`]): [`call_tables_under`]'s landed rule taken
    /// out, a control mutant.
    pub(crate) static CALL_TABLES_UNCHECKED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// `kind`'s caps as the verifier reads them: [`CallTable::caps`], or under
/// the test-only control mutant a stand-in's for a kind that has none.
pub(crate) fn caps_of(kind: CallTable) -> Option<CallCaps> {
    #[cfg(test)]
    if kind.caps().is_none() && CALL_TABLES_UNCHECKED.with(std::cell::Cell::get) {
        return Some(CallCaps {
            max_tables: 1,
            max_vars: 21,
        });
    }
    kind.caps()
}

/// The call tables a block statement states, `stated` as its pairs
/// `[id, tables]`, read under the verifier's `memory` format: under the word
/// memory format each kind and its number of tables, in increasing order of
/// id; under any other format none, and any stated kind is refused (the
/// statement absorbs none there). Refuses, by name: an id this build does not
/// know, a list out of increasing order or naming a kind twice, a kind stated
/// with no table, a kind whose table has not landed, and more tables of a kind
/// than its cap.
pub fn call_tables_under(
    memory: MemoryFormat,
    stated: &[[u64; 2]],
) -> Result<Vec<(CallTable, usize)>, Error> {
    if memory != MemoryFormat::Words {
        return if stated.is_empty() {
            Ok(Vec::new())
        } else {
            Err(Error::InvalidTableCounts(format!(
                "the {memory:?} memory format states no call table, not {stated:?}"
            )))
        };
    }
    let mut tables = Vec::with_capacity(stated.len());
    let mut last: Option<CallTable> = None;
    for &[id, count] in stated {
        let kind = CallTable::from_id(id).ok_or_else(|| {
            Error::InvalidTableCounts(format!("call table kind {id} is none this build knows"))
        })?;
        if let Some(prev) = last
            && kind <= prev
        {
            return Err(Error::InvalidTableCounts(format!(
                "the call tables name {} after {}: each kind once, in increasing order",
                kind.name(),
                prev.name()
            )));
        }
        last = Some(kind);
        let name = kind.name();
        if count == 0 {
            return Err(Error::InvalidTableCounts(format!(
                "{name} is stated with no table: a kind with none is left out"
            )));
        }
        let Some(caps) = caps_of(kind) else {
            return Err(Error::InvalidTableCounts(format!(
                "the word memory format takes no {name} call yet: no {name} table, not {count}"
            )));
        };
        let count = usize::try_from(count)
            .ok()
            .filter(|&n| n <= caps.max_tables)
            .ok_or_else(|| {
                Error::InvalidTableCounts(format!(
                    "{name} count is {count} — a block takes at most {}",
                    caps.max_tables
                ))
            })?;
        tables.push((kind, count));
    }
    Ok(tables)
}

/// The words a block statement under the word memory format absorbs for its
/// call tables, after its word tables' counts: [`CALL_TABLES_WORD`], the
/// number of kinds, then each kind's id and its number of tables, as stated.
pub fn statement_words(stated: &[[u64; 2]]) -> impl Iterator<Item = u64> + '_ {
    [CALL_TABLES_WORD, stated.len() as u64]
        .into_iter()
        .chain(stated.iter().flatten().copied())
}

/// The statement's pairs for `tables` (kinds in increasing order, each with at
/// least one table): what a prover states for the call tables it built.
pub fn stated_pairs(tables: &[(CallTable, usize)]) -> Vec<[u64; 2]> {
    tables
        .iter()
        .filter(|&&(_, n)| n > 0)
        .map(|&(kind, n)| [kind.id(), n as u64])
        .collect()
}

/// The AIR of `kind`'s `i`-th table, named `<NAME>[i]`, or a refusal for a
/// kind whose table has not landed in this build (each kind's AIR arrives with
/// its table).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn call_table_air(
    kind: CallTable,
    i: usize,
    opts: &stark::proof::options::ProofOptions,
) -> Result<crate::test_utils::VmAir, Error> {
    #[cfg(test)]
    if kind.caps().is_none() && CALL_TABLES_UNCHECKED.with(std::cell::Cell::get) {
        return Ok(stand_in_air(kind, i, opts));
    }
    let _ = (i, opts);
    let name = kind.name();
    Err(Error::InvalidTableCounts(format!(
        "the word memory format takes no {name} call yet: this build has no {name} table"
    )))
}

/// The test-only stand-in AIR for `kind`'s `i`-th table under the control
/// mutant ([`CALL_TABLES_UNCHECKED`]): HINT's AIR under the kind's name, so a
/// table of padding rows alone proves, every interaction at multiplicity zero.
#[cfg(test)]
pub(crate) fn stand_in_air(
    kind: CallTable,
    i: usize,
    opts: &stark::proof::options::ProofOptions,
) -> crate::test_utils::VmAir {
    Box::new(crate::test_utils::create_hint_air(opts).with_name(&format!("{}[{i}]", kind.name())))
}
