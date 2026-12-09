//! JUMPDEST_STEP: what one code byte does to the JUMPDEST walk, a fixed table
//! (call-table kind 19) the JUMPDEST rows look up on [`BusId::JumpDestStep`]
//! as `(state, byte, next, hit)` ([`super::jumpdest`]).
//!
//! Row `256·state + byte`, for every state `0 … 63` and byte `0 … 255`
//! (`2^14` rows, no padding row): `next` and `hit` are
//! `executor::jumpdest::step(state, byte)`. A state above 0 is PUSH data
//! pending, so the byte is data whatever it is (`state − 1`, no hit); from
//! state 0 an opcode `0x60 … 0x7f` makes `op − 0x5f` bytes pending, `0x5b` is
//! a hit, and every other byte (PUSH0 included) is one opcode. A walk never
//! holds more than 32 pending bytes; the states past 32 only make the table a
//! whole power of two with no special row.
//!
//! The four columns are preprocessed: the verifier holds their values
//! ([`preprocessed_columns`]) and checks the proof's openings against its
//! own, so the only column that is the prover's is the multiplicity. The
//! table has no constraint: a receiver whose values are fixed columns
//! balances only lookups of its own rows, whatever the multiplicities (as
//! SHA256_K's). A block's every range that makes calls states one.

use stark::lookup::{BusInteraction, Multiplicity};
use stark::trace::TraceTable;

use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField};
use super::word_memory::column;

/// The table's name, before its index is appended.
pub const NAME: &str = "JUMPDEST_STEP";
/// Every state and byte: `2^14` rows.
pub const NUM_ROWS: usize = 64 * 256;
/// The preprocessed columns: state, byte, next, hit.
pub const NUM_PRECOMPUTED_COLS: usize = 4;
/// The multiplicity column.
pub const MU: usize = 4;
pub const WIDTH: usize = 5;
/// The JUMPDEST opcode: the one byte that is a hit from state 0.
pub const JUMPDEST: u8 = executor::jumpdest::JUMPDEST;

/// Row `i`'s `(state, byte, next, hit)`.
pub fn tuple(i: usize) -> [u64; 4] {
    let (state, byte) = ((i / 256) as u8, (i % 256) as u8);
    let (next, hit) = executor::jumpdest::step(state, byte);
    [
        u64::from(state),
        u64::from(byte),
        u64::from(next),
        u64::from(hit),
    ]
}

/// The verifier's four columns, [`NUM_ROWS`] tall.
pub fn preprocessed_columns() -> Vec<Vec<FE>> {
    (0..NUM_PRECOMPUTED_COLS)
        .map(|c| (0..NUM_ROWS).map(|i| FE::from(tuple(i)[c])).collect())
        .collect()
}

/// The table with each row's multiplicity from `counts` (`NUM_ROWS` of them,
/// [`super::jumpdest::step_counts`]).
pub fn generate(counts: &[u64]) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    debug_assert_eq!(counts.len(), NUM_ROWS);
    let mut data = super::types::zeroed_fe_vec(NUM_ROWS * WIDTH);
    for i in 0..NUM_ROWS {
        let row = &mut data[i * WIDTH..(i + 1) * WIDTH];
        for (c, v) in tuple(i).into_iter().enumerate() {
            row[c] = FE::from(v);
        }
        row[MU] = FE::from(counts[i]);
    }
    TraceTable::new_main(data, WIDTH, 1)
}

/// The one receive: each row's tuple at its multiplicity.
pub fn bus_interactions() -> Vec<BusInteraction> {
    vec![BusInteraction::receiver(
        BusId::JumpDestStep,
        Multiplicity::Column(MU),
        (0..NUM_PRECOMPUTED_COLS).map(column).collect(),
    )]
}

/// The JUMPDEST_STEP AIR, its four leading columns preprocessed.
pub fn air(
    options: &stark::proof::options::ProofOptions,
) -> crate::table_airs::ConcreteVmAir<stark::constraints::builder::EmptyConstraints> {
    stark::lookup::AirWithBuses::new(
        WIDTH,
        stark::lookup::AuxiliaryTraceBuildData {
            interactions: bus_interactions(),
        },
        options,
        1,
        stark::constraints::builder::EmptyConstraints,
    )
    .with_name(NAME)
    .with_preprocessed_columns(
        NUM_PRECOMPUTED_COLS,
        std::sync::Arc::new(preprocessed_columns),
    )
}
