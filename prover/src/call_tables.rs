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
//! [`call_tables_of`] reads the list against the verifier's own constants:
//! each id one of [`CallTable::ALL`], the list in increasing order, each kind
//! with at least one table, at most its cap, and only a kind whose table has
//! landed in this build ([`CallTable::caps`]). Until a kind's table lands, a
//! statement naming it is refused by name, before any AIR is built.
//!
//! A kind keeps its id for good once a statement naming it has been accepted:
//! a later kind takes the next free id (never one between two others, never a
//! retired one), so a block that makes no call of it states exactly what it
//! stated before the kind existed. Only the kinds a block names are in its
//! statement, so adding a kind changes no statement of a block that does not
//! use it. The order a statement lists kinds in is the order of their ids, not
//! of their families.
//!
//! # The encoding is canonical
//!
//! The list is always present under the word memory format (`K = 0` is the one
//! encoding of none), every field a little-endian `u64`, `K` at most the number
//! of kinds this build knows, the kinds strictly increasing and every count at
//! least one and at most its kind's cap. So one list has one encoding and two
//! lists never share one: [`parse_statement_words`], the reference reader of the
//! encoding, accepts exactly the encodings [`statement_words`] makes of the lists
//! [`call_tables_of`] accepts, and refuses trailing or missing words. The
//! verifier never parses statement bytes (it holds the list as the proof states
//! it and absorbs its encoding); the reader pins that the encoding is
//! injective. Rules between two kinds' counts ([`KIND_RELATIONS`]) are checked
//! on every list.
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
use crate::tables::{arith256, arith256_div, arith256_wide};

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
    /// bn254 G1 scalar multiplication: one row a call (ECALL -17).
    Bn254 = 8,
    /// The double/add step table over P-256's base field.
    P256Steps = 9,
    /// P-256 signature verification: one row a call (ECALL -18).
    P256Verify = 10,
    /// BLAKE2b compression: one row a call (ECALL -6).
    Blake2b = 11,
    /// BLAKE2b's rounds, one row a round.
    Blake2bRound = 12,
    /// 512-by-256-bit division, `N_hi·2^256 + N_lo = Q·M + D`: one row a call
    /// (ECALL -15).
    Arith256Div = 13,
    /// One multiply, add, subtract or invert in BLS12-381's base field: one row a call
    /// (ECALL -19).
    Fp381 = 14,
    /// The same in the field's quadratic extension: one row a call (ECALL -20).
    Fp2Bls381 = 15,
    /// One multiply, add, subtract or invert in BN254's base field (ECALL -21).
    Fp254 = 16,
    /// The same in BN254's quadratic extension (ECALL -22).
    Fp2Bn254 = 17,
    /// The JUMPDEST bitmap of an EVM code: one row a 64 code bytes (ECALL
    /// -23).
    Jumpdest = 18,
    /// What each code byte does to the JUMPDEST walk, a constant table.
    JumpdestStep = 19,
    /// `x10`'s bytes reversed: one row a call (ECALL -24).
    Bswap64 = 20,
}

/// What a landed kind's tables may be, as the verifier holds it: at most
/// `max_tables` tables, each at most `2^max_vars` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallCaps {
    pub max_tables: usize,
    pub max_vars: usize,
}

/// Arithmetic tables have one row per call. The cap admits as many calls of
/// any one kind as the CPU clock can hold.
const ARITHMETIC_MAX_VARS: usize = 19;
pub(crate) const ARITHMETIC_ROWS_PER_TABLE: usize = 1 << ARITHMETIC_MAX_VARS;
const ARITHMETIC_CAPS: CallCaps = CallCaps {
    max_tables: (crate::tables::cpu::MAX_CPU_ROWS as usize).div_ceil(ARITHMETIC_ROWS_PER_TABLE),
    max_vars: ARITHMETIC_MAX_VARS,
};

impl CallTable {
    /// Every kind, in increasing order of id.
    pub const ALL: [CallTable; 20] = [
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
        CallTable::Arith256Div,
        CallTable::Fp381,
        CallTable::Fp2Bls381,
        CallTable::Fp254,
        CallTable::Fp2Bn254,
        CallTable::Jumpdest,
        CallTable::JumpdestStep,
        CallTable::Bswap64,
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
            CallTable::Arith256Div => "ARITH256_DIV",
            CallTable::Fp381 => crate::tables::fp381::name(executor::fp381::Field::Fp),
            CallTable::Fp2Bls381 => crate::tables::fp381::name(executor::fp381::Field::Fp2),
            CallTable::Fp254 => crate::tables::fp381::name(executor::fp381::Field::Fp254),
            CallTable::Fp2Bn254 => crate::tables::fp381::name(executor::fp381::Field::Fp2Bn254),
            CallTable::Jumpdest => crate::tables::jumpdest::NAME,
            CallTable::JumpdestStep => crate::tables::jumpdest_step::NAME,
            CallTable::Bswap64 => crate::tables::bswap64::NAME,
        }
    }

    /// The kind's caps once its table has landed in this build; `None` until
    /// then, and a statement naming it is refused ([`call_tables_of`]).
    /// Each kind's table sets its own when it lands.
    pub const fn caps(self) -> Option<CallCaps> {
        use crate::tables::sha256::{
            CUT_LOG2, MAX_CORE_TABLES, MAX_ROUND_TABLES, MAX_SCHEDULE_TABLES,
        };
        match self {
            // SHA-256: each of its three counted tables cut at 2^17 rows, as
            // many as a block of 8.4 M compressions makes; the constant
            // table once, 64 rows.
            CallTable::Sha256 => Some(CallCaps {
                max_tables: MAX_CORE_TABLES,
                max_vars: CUT_LOG2,
            }),
            CallTable::Sha256Round => Some(CallCaps {
                max_tables: MAX_ROUND_TABLES,
                max_vars: CUT_LOG2,
            }),
            CallTable::Sha256Schedule => Some(CallCaps {
                max_tables: MAX_SCHEDULE_TABLES,
                max_vars: CUT_LOG2,
            }),
            CallTable::Sha256K => Some(CallCaps {
                max_tables: 1,
                max_vars: crate::tables::sha256_k::NUM_ROWS.trailing_zeros() as usize,
            }),
            // BSWAP64 too: one row a call, at most one call a CPU row.
            CallTable::Arith256
            | CallTable::Arith256Wide
            | CallTable::Arith256Div
            | CallTable::Bswap64 => Some(ARITHMETIC_CAPS),
            // bn254 G1 multiplication: a block of 200 M gas makes at most
            // 33,334 calls (6,000 gas each) and 505 steps a call, 16.8 M
            // steps; the producer cuts the steps at 2^17 rows
            // ([`BN254_STEPS_CUT`]), and each range of a cluster pads its own
            // last tables, so the caps leave room for both.
            CallTable::Bn254Steps => Some(CallCaps {
                max_tables: BN254_STEPS_MAX_TABLES,
                max_vars: BN254_STEPS_MAX_VARS,
            }),
            CallTable::Bn254 => Some(CallCaps {
                max_tables: BN254_CALL_MAX_TABLES,
                max_vars: BN254_CALL_MAX_VARS,
            }),
            CallTable::P256Steps | CallTable::P256Verify => None,
            // BLAKE2b: the calls cut at 2^16 rows and the rounds at 2^18, as many
            // as the executor's budget lets a block make (4.2 M calls, 268 M
            // rounds: past what a block of 268 M gas can pay for).
            CallTable::Blake2b => Some(CallCaps {
                max_tables: crate::tables::blake2b::MAX_CALL_TABLES,
                max_vars: crate::tables::blake2b::CALL_CUT_LOG2,
            }),
            CallTable::Blake2bRound => Some(CallCaps {
                max_tables: crate::tables::blake2b::MAX_ROUND_TABLES,
                max_vars: crate::tables::blake2b::ROUND_CUT_LOG2,
            }),
            // A KZG point evaluation is about 14,700 base-field and 20,400
            // extension calls; a block of nothing else at 60 M gas (1,200
            // of them) is 17.6 M and 24.5 M rows. A dense bn254 multiply is
            // at most 3,296 FP254 rows, 32.96 M at 60 M gas (10,000 of them,
            // the CALL and transaction gas left out).
            CallTable::Fp381 | CallTable::Fp2Bls381 | CallTable::Fp254 | CallTable::Fp2Bn254 => {
                Some(CallCaps {
                    max_tables: FIELD_CALL_MAX_TABLES,
                    max_vars: FIELD_CALL_MAX_VARS,
                })
            }
            // JUMPDEST: 2^24 rows (128 tables of 2^17), 1.07 GB of analysed
            // code; a 60 M gas block of cold calls to distinct 24 KiB codes is
            // about 567 MB. The step table: one a range that makes calls,
            // never more than the core tables ([`KIND_RELATIONS`]).
            CallTable::Jumpdest => Some(CallCaps {
                max_tables: JUMPDEST_MAX_TABLES,
                max_vars: JUMPDEST_MAX_VARS,
            }),
            CallTable::JumpdestStep => Some(CallCaps {
                max_tables: JUMPDEST_MAX_TABLES,
                max_vars: crate::tables::jumpdest_step::NUM_ROWS.trailing_zeros() as usize,
            }),
        }
    }

    /// The field a field-call kind computes in; `None` for any other kind.
    pub const fn field(self) -> Option<executor::fp381::Field> {
        match self {
            CallTable::Fp381 => Some(executor::fp381::Field::Fp),
            CallTable::Fp2Bls381 => Some(executor::fp381::Field::Fp2),
            CallTable::Fp254 => Some(executor::fp381::Field::Fp254),
            CallTable::Fp2Bn254 => Some(executor::fp381::Field::Fp2Bn254),
            _ => None,
        }
    }

    /// The kind of `field`'s calls.
    pub const fn of_field(field: executor::fp381::Field) -> Self {
        match field {
            executor::fp381::Field::Fp => CallTable::Fp381,
            executor::fp381::Field::Fp2 => CallTable::Fp2Bls381,
            executor::fp381::Field::Fp254 => CallTable::Fp254,
            executor::fp381::Field::Fp2Bn254 => CallTable::Fp2Bn254,
        }
    }

    /// Whether the kind's table has landed in this build: it has caps (and an
    /// AIR, [`call_table_air`]).
    pub const fn landed(self) -> bool {
        self.caps().is_some()
    }
}

/// A field-call table holds at most `2^18` rows: the wider
/// one is then 116 M cells, inside one group of the block format.
pub const FIELD_CALL_MAX_VARS: usize = 18;
pub(crate) const FIELD_CALL_MAX_ROWS: usize = 1 << FIELD_CALL_MAX_VARS;
/// Each field kind can serve 33,554,432 rows per block.
pub const FIELD_CALL_MAX_TABLES: usize = 128;

/// A JUMPDEST table holds at most `2^17` rows (one a 64 code bytes); the
/// producer cuts the rows there.
pub const JUMPDEST_MAX_VARS: usize = 17;
pub(crate) const JUMPDEST_ROWS: usize = 1 << JUMPDEST_MAX_VARS;
/// JUMPDEST tables a block may state: 2^24 rows.
pub const JUMPDEST_MAX_TABLES: usize = 128;

// The executor stops a run at the call that would pass what these tables hold
// (`executor::jumpdest::JumpdestBudget`): its cap is this, one machine's. A
// cluster's ranges each pad their own last table, so a run within `R - 1`
// tables of the cap is refused at assembly by name.
const _: () = assert!((JUMPDEST_MAX_TABLES * JUMPDEST_ROWS) as u64 == executor::jumpdest::MAX_ROWS);

/// A bn254 call table holds at most `2^16` rows (one a call).
pub const BN254_CALL_MAX_VARS: usize = 16;
pub(crate) const BN254_CALL_ROWS: usize = 1 << BN254_CALL_MAX_VARS;
/// bn254 call tables a block may state: 4.2 M calls.
pub const BN254_CALL_MAX_TABLES: usize = 64;
/// A bn254 step table holds at most `2^18` rows.
pub const BN254_STEPS_MAX_VARS: usize = 18;
/// Where the producer cuts the bn254 steps: tables of `2^17` rows.
pub(crate) const BN254_STEPS_CUT: usize = 1 << 17;
/// bn254 step tables a block may state: 33.5 M steps at the producer's cut.
pub const BN254_STEPS_MAX_TABLES: usize = 256;

// The executor stops a run at the call that would pass what these tables
// hold (`executor::bn254::Bn254Budget`): its caps are these, one machine's.
// A cluster's ranges each pad their own last table of a kind, so a run within
// `R - 1` tables of a cap is refused at assembly by name
// (`cluster::range::block_calls_under`).
const _: () = assert!(
    (BN254_CALL_MAX_TABLES * BN254_CALL_ROWS) as u64 == executor::bn254::MAX_CALLS
        && (BN254_STEPS_MAX_TABLES * BN254_STEPS_CUT) as u64 == executor::bn254::MAX_STEPS
);

/// A rule between two kinds' table counts, checked by the verifier on every
/// list it takes ([`call_tables_of`]), after each kind's own rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindRelation {
    /// `table` holds exactly one table when `of` holds any, none otherwise:
    /// a constant table the calls of `of` look up.
    OneWhenAny { table: CallTable, of: CallTable },
    /// `needs` holds a table whenever `table` holds one: a step table and
    /// the call table its rows chain from (every step row is a call's, while
    /// a call may make no step, so the rule goes this way only).
    Needs { table: CallTable, needs: CallTable },
    /// `table` holds at least one table and at most as many as `of` when `of`
    /// holds any, none otherwise: a constant table the calls of `of` look up,
    /// one a range of a cluster that makes such calls (every range that makes
    /// one holds a table of `of`).
    SomeWhenAny { table: CallTable, of: CallTable },
}

/// The rules between kinds' counts, the verifier's constants: SHA256_K, the
/// round constants SHA256's rounds look up, is one table when SHA256 holds
/// any and none otherwise; the bn254 steps are stated only with the bn254
/// calls they chain from (not the other way: a block whose calls all have
/// `k = 1` makes no step). Each kind's wiring adds its own.
pub const KIND_RELATIONS: &[KindRelation] = &[
    KindRelation::OneWhenAny {
        table: CallTable::Sha256K,
        of: CallTable::Sha256,
    },
    KindRelation::Needs {
        table: CallTable::Bn254Steps,
        needs: CallTable::Bn254,
    },
    KindRelation::SomeWhenAny {
        table: CallTable::JumpdestStep,
        of: CallTable::Jumpdest,
    },
    // BLAKE2b's rounds are stated only with the calls they chain from (a
    // block of zero-round calls makes no round).
    KindRelation::Needs {
        table: CallTable::Blake2bRound,
        needs: CallTable::Blake2b,
    },
];

/// Refuses, by name, a list (as [`call_tables_of`] read it) that breaks one
/// of `relations`.
pub(crate) fn check_kind_relations(
    tables: &[(CallTable, usize)],
    relations: &[KindRelation],
) -> Result<(), Error> {
    let count = |kind: CallTable| {
        tables
            .iter()
            .find(|(k, _)| *k == kind)
            .map_or(0, |&(_, n)| n)
    };
    for relation in relations {
        match *relation {
            KindRelation::OneWhenAny { table, of } => {
                let want = usize::from(count(of) > 0);
                if count(table) != want {
                    return Err(Error::InvalidTableCounts(format!(
                        "{} holds {want} table{} when {} holds {}, not {}",
                        table.name(),
                        if want == 1 { "" } else { "s" },
                        of.name(),
                        if want == 1 { "any" } else { "none" },
                        count(table)
                    )));
                }
            }
            KindRelation::Needs { table, needs } => {
                if count(table) > 0 && count(needs) == 0 {
                    return Err(Error::InvalidTableCounts(format!(
                        "{} is stated without {}: its rows chain from its calls",
                        table.name(),
                        needs.name()
                    )));
                }
            }
            KindRelation::SomeWhenAny { table, of } => {
                let (n, calls) = (count(table), count(of));
                if (calls == 0) != (n == 0) || n > calls {
                    return Err(Error::InvalidTableCounts(format!(
                        "{} holds {n} tables when {} holds {calls}: one to as many when it \
                         holds any, none otherwise",
                        table.name(),
                        of.name()
                    )));
                }
            }
        }
    }
    Ok(())
}

/// How many bus interactions a table of `kind` has (its aux columns' count,
/// for the trace-size accounting): none for a kind whose table has not landed,
/// which no trace holds.
pub fn bus_interactions_of(kind: CallTable) -> usize {
    use crate::tables::{sha256, sha256_k, sha256_round, sha256_schedule};
    match kind {
        CallTable::Sha256 => sha256::bus_interactions().len(),
        CallTable::Sha256Round => sha256_round::bus_interactions().len(),
        CallTable::Sha256Schedule => sha256_schedule::bus_interactions().len(),
        CallTable::Sha256K => sha256_k::bus_interactions().len(),
        CallTable::Arith256 => arith256::bus_interactions().len(),
        CallTable::Arith256Wide => arith256_wide::bus_interactions().len(),
        CallTable::Arith256Div => arith256_div::bus_interactions().len(),
        CallTable::Bn254Steps => crate::tables::bn254_steps::NUM_INTERACTIONS,
        CallTable::Bn254 => crate::tables::bn254::NUM_INTERACTIONS,
        CallTable::P256Steps | CallTable::P256Verify => 0,
        CallTable::Blake2b => crate::tables::blake2b::NUM_INTERACTIONS,
        CallTable::Blake2bRound => crate::tables::blake2b_round::NUM_INTERACTIONS,
        CallTable::Fp381 | CallTable::Fp2Bls381 | CallTable::Fp254 | CallTable::Fp2Bn254 => {
            kind.field().map_or(0, |field| {
                crate::tables::fp381::Layout::of(field).num_interactions()
            })
        }
        CallTable::Jumpdest => crate::tables::jumpdest::NUM_INTERACTIONS,
        CallTable::JumpdestStep => crate::tables::jumpdest_step::bus_interactions().len(),
        CallTable::Bswap64 => crate::tables::bswap64::NUM_INTERACTIONS,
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

/// Test only: how a stand-in names a kind's `i`-th table ([`STAND_IN_NAME`]).
#[cfg(test)]
pub(crate) type StandInName = fn(CallTable, usize) -> String;

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, a kind whose table has not landed is taken
    /// as if it had, at a cap of one table of `2^21` rows, and its AIR is a
    /// stand-in ([`stand_in_air`]): [`call_tables_of`]'s landed rule taken
    /// out, a control mutant.
    pub(crate) static CALL_TABLES_UNCHECKED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Test only: on this thread, the stand-in AIR of a kind's `i`-th table
    /// is named by this function instead of `<NAME>[i]`: a kind's AIR named
    /// otherwise, which [`crate::VmAirs::with_call_tables`] refuses.
    pub(crate) static STAND_IN_NAME: std::cell::Cell<Option<StandInName>> =
        const { std::cell::Cell::new(None) };
    /// Test only: on this thread, the stand-in AIR declares this many leading
    /// preprocessed columns by count alone, with no column builder: an AIR
    /// whose declared count and handed columns disagree, which the block
    /// verifier refuses (`multilinear_prove::verifier_preprocessed_mles`).
    pub(crate) static STAND_IN_DECLARED: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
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
/// `[id, tables]`: each kind and its number of tables, in increasing order of
/// id. Refuses, by name: more kinds than this build
/// knows, an id it does not know, a list out of increasing order or naming a
/// kind twice, a kind stated with no table, a kind whose table has not landed,
/// more tables of a kind than its cap, and a list that breaks a rule between
/// kinds ([`KIND_RELATIONS`]).
pub fn call_tables_of(stated: &[[u64; 2]]) -> Result<Vec<(CallTable, usize)>, Error> {
    if stated.len() > CallTable::ALL.len() {
        return Err(Error::InvalidTableCounts(format!(
            "the statement states {} call-table kinds, this build knows {}",
            stated.len(),
            CallTable::ALL.len()
        )));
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
    check_kind_relations(&tables, KIND_RELATIONS)?;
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

/// [`statement_words`] as the bytes the transcript absorbs, little-endian.
pub fn statement_bytes(stated: &[[u64; 2]]) -> Vec<u8> {
    statement_words(stated).flat_map(u64::to_le_bytes).collect()
}

/// The reference reader of the encoding: the list `words` encodes (all of
/// them, [`CALL_TABLES_WORD`] first), read as the word memory format's
/// verifier reads a stated list ([`call_tables_of`]). Refuses, by name, a
/// first word that is not [`CALL_TABLES_WORD`], more kinds than this build
/// knows, and words missing or left over after the `K` pairs.
pub fn parse_statement_words(words: &[u64]) -> Result<Vec<(CallTable, usize)>, Error> {
    let refused = |why: String| Err(Error::InvalidTableCounts(why));
    let [first, k, pairs @ ..] = words else {
        return refused(format!(
            "the call-table list is {} words: its word and its count come first",
            words.len()
        ));
    };
    if *first != CALL_TABLES_WORD {
        return refused(format!(
            "the call-table list opens with {first:#018x}, not CALLTABS"
        ));
    }
    if *k > CallTable::ALL.len() as u64 {
        return refused(format!(
            "the statement states {k} call-table kinds, this build knows {}",
            CallTable::ALL.len()
        ));
    }
    let want = 2 * *k as usize;
    if pairs.len() != want {
        return refused(format!(
            "the call-table list states {k} kinds in {} words after its count, not {want}",
            pairs.len()
        ));
    }
    let stated: Vec<[u64; 2]> = pairs.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
    call_tables_of(&stated)
}

/// [`parse_statement_words`] over bytes: refuses a length that is no whole
/// number of `u64` words.
pub fn parse_statement_bytes(bytes: &[u8]) -> Result<Vec<(CallTable, usize)>, Error> {
    if !bytes.len().is_multiple_of(8) {
        return Err(Error::InvalidTableCounts(format!(
            "the call-table list is {} bytes: no whole number of words",
            bytes.len()
        )));
    }
    let words: Vec<u64> = bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().expect("eight bytes")))
        .collect();
    parse_statement_words(&words)
}

/// The call tables made by `calls` SHA-256 compressions, in kind order.
pub(crate) fn sha256_tables(calls: usize) -> Vec<(CallTable, usize)> {
    [
        CallTable::Sha256,
        CallTable::Sha256Round,
        CallTable::Sha256Schedule,
        CallTable::Sha256K,
    ]
    .into_iter()
    .zip(crate::tables::sha256::table_counts(calls))
    .filter(|&(_, count)| count > 0)
    .collect()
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
) -> Result<crate::table_airs::VmAir, Error> {
    #[cfg(test)]
    if kind.caps().is_none() && CALL_TABLES_UNCHECKED.with(std::cell::Cell::get) {
        return Ok(stand_in_air(kind, i, opts));
    }
    use crate::table_airs::{
        create_arith256_air, create_arith256_div_air, create_arith256_wide_air,
    };
    use crate::tables::sha256;
    if let Some(field) = kind.field() {
        return Ok(Box::new(
            crate::table_airs::create_fp381_air(opts, field)
                .with_name(&format!("{}[{i}]", kind.name())),
        ));
    }
    let name = kind.name();
    let indexed = format!("{name}[{i}]");
    match kind {
        CallTable::Sha256 => return Ok(Box::new(sha256::air(opts).with_name(&indexed))),
        CallTable::Sha256Round => {
            return Ok(Box::new(sha256::round_air(opts).with_name(&indexed)));
        }
        CallTable::Sha256Schedule => {
            return Ok(Box::new(sha256::schedule_air(opts).with_name(&indexed)));
        }
        CallTable::Sha256K => return Ok(Box::new(sha256::k_air(opts).with_name(&indexed))),
        CallTable::Arith256 => return Ok(Box::new(create_arith256_air(opts).with_name(&indexed))),
        CallTable::Arith256Wide => {
            return Ok(Box::new(create_arith256_wide_air(opts).with_name(&indexed)));
        }
        CallTable::Arith256Div => {
            return Ok(Box::new(create_arith256_div_air(opts).with_name(&indexed)));
        }
        CallTable::Bn254Steps => {
            return Ok(Box::new(
                crate::table_airs::create_bn254_steps_air(opts).with_name(&indexed),
            ));
        }
        CallTable::Bn254 => {
            return Ok(Box::new(
                crate::table_airs::create_bn254_air(opts).with_name(&indexed),
            ));
        }
        CallTable::Jumpdest => {
            return Ok(Box::new(
                crate::table_airs::create_jumpdest_air(opts).with_name(&indexed),
            ));
        }
        CallTable::JumpdestStep => {
            return Ok(Box::new(
                crate::tables::jumpdest_step::air(opts).with_name(&indexed),
            ));
        }
        CallTable::Bswap64 => {
            return Ok(Box::new(
                crate::table_airs::create_bswap64_air(opts).with_name(&indexed),
            ));
        }
        CallTable::Blake2b => {
            return Ok(Box::new(
                crate::tables::blake2b::air(opts).with_name(&indexed),
            ));
        }
        CallTable::Blake2bRound => {
            return Ok(Box::new(
                crate::tables::blake2b_round::air(opts).with_name(&indexed),
            ));
        }
        _ => {}
    }
    Err(Error::InvalidTableCounts(format!(
        "the word memory format takes no {name} call yet: this build has no {name} table"
    )))
}

/// The test-only stand-in AIR for `kind`'s `i`-th table under the control
/// mutant ([`CALL_TABLES_UNCHECKED`]): a table of padding rows alone proves,
/// every interaction at multiplicity zero (`create_stand_in_air`).
#[cfg(test)]
pub(crate) fn stand_in_air(
    kind: CallTable,
    i: usize,
    opts: &stark::proof::options::ProofOptions,
) -> crate::table_airs::VmAir {
    let name = match STAND_IN_NAME.with(std::cell::Cell::get) {
        Some(named) => named(kind, i),
        None => format!("{}[{i}]", kind.name()),
    };
    let air = crate::table_airs::create_stand_in_air(opts, &name);
    match STAND_IN_DECLARED.with(std::cell::Cell::get) {
        Some(count) => Box::new(air.with_preprocessed(count)),
        None => Box::new(air),
    }
}
