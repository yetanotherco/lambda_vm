//! A child's public word reaches the statement transcript as hinted `u32`
//! halves (`per_table_aggregator::hint_public_words`), and the balance and
//! binding legs use each lane `hi·2^32 + lo` under `assert_canonical`, which
//! is only meaningful for halves below `2^32`. Each transcript arm must force
//! that bound where it absorbs the halves; otherwise `(lo, hi) = (0, 2^32)`
//! binds the lane `2^64 mod p = 2^32 − 1` while the transcript absorbs the
//! bytes of `(0, 0)`. The algebraic arms (Poseidon1, the algebraic sponge)
//! assert each half equal to its bytes in `cells_from_halves_be`; the byte
//! arms (Keccak, lean BLAKE3) take the halves into the hash chip's input,
//! whose bytes are range-checked.

use crate::tables::types::FE;

use super::builder::LfmBuilder;
use super::compiler::compile;
use super::edsl::WrapHash;
use super::executor::{LfmExecError, LfmExecution, execute_serial};
use super::hash::HasherKind;
use super::per_table_aggregator::{emit_lfm_statement_tagged, hint_public_words};
use super::transcript_replay::TranscriptReplay;
use super::validator::validate;
use super::word::{LfmWord, base_word};

const P: u64 = 0xFFFF_FFFF_0000_0001;
const TWO_32: u64 = 1 << 32;

/// One public word's statement under `wrap` (lean BLAKE3 when `Blake3`): the
/// word's eight halves hinted, absorbed as `emit_lfm_statement_tagged` does
/// under `tag`, a challenge squeezed after it; the challenge and lane 0
/// published. The seed (16 bytes) and the statement's fixed fields (48 bytes)
/// put the word's first half at byte `64 + tag.len()`: on a 4-byte boundary
/// for a 4-byte tag, off one for a 3-byte tag.
fn statement_program(wrap: WrapHash, tag: &[u8]) -> super::compiler::LfmProgram {
    let mut b = LfmBuilder::new()
        .with_wrap_hash(wrap)
        .with_b3_lean(wrap == WrapHash::Blake3);
    let arena = b.declare_arena(8);
    let words = hint_public_words(&mut b, arena, 1);
    let mut t = TranscriptReplay::new(b"statement halves");
    emit_lfm_statement_tagged(&mut t, tag, &[7u8; 32], &words, 3);
    let challenge = t.sample_felt(&mut b);
    b.public(challenge.as_cell());
    b.public(words[0].lanes[0].as_cell());
    let program = compile(b.finish());
    validate(&program).expect("admissible");
    program
}

/// The arena of one word whose lane 0 is `(lo, hi)` and other lanes zero.
fn word_arena(lo: u64, hi: u64) -> Vec<LfmWord> {
    let mut halves = [0u64; 8];
    halves[0] = lo;
    halves[1] = hi;
    halves.iter().map(|&v| base_word(FE::from(v))).collect()
}

fn hasher(wrap: WrapHash) -> HasherKind {
    match wrap {
        WrapHash::Poseidon1 => HasherKind::Poseidon1W16,
        WrapHash::Algebraic => HasherKind::Rpx,
        WrapHash::Keccak | WrapHash::Blake3 => HasherKind::Test,
    }
}

const ALIGNED: &[u8] = b"TAGS";
const MISALIGNED: &[u8] = b"TAG";

fn run_tagged(wrap: WrapHash, tag: &[u8], lo: u64, hi: u64) -> Result<LfmExecution, LfmExecError> {
    execute_serial(
        &statement_program(wrap, tag),
        &[word_arena(lo, hi)],
        &hasher(wrap),
    )
}

fn run(wrap: WrapHash, lo: u64, hi: u64) -> Result<LfmExecution, LfmExecError> {
    run_tagged(wrap, MISALIGNED, lo, hi)
}

fn lane0(exec: &LfmExecution) -> u64 {
    exec.public_words[1].1[0].canonical()
}

/// The forged pair binds the honest pair's lane: `2^32·2^32 ≡ 2^32 − 1`.
#[test]
fn the_forged_pair_binds_the_honest_lane() {
    let wide = (u128::from(TWO_32) * u128::from(TWO_32) % u128::from(P)) as u64;
    assert_eq!(wide, TWO_32 - 1);
}

/// ★ The algebraic arms: a hinted lane `(lo, hi) = (0, 2^32)` passes
/// `assert_canonical` and would bind lane `2^32 − 1`, but
/// `cells_from_halves_be` asserts the half `2^32` equal to its four bytes
/// (`0`): the assert's division by zero has no witness, so the program does
/// not execute. Controls: the honest `(2^32 − 1, 0)`, the same lane, executes
/// and publishes it, and `(0, 0)`, the bytes the forgery would absorb,
/// executes with lane 0, and their challenges differ.
#[test]
fn a_hinted_half_at_two_to_the_32_is_refused_on_the_algebraic_arms() {
    for wrap in [WrapHash::Poseidon1, WrapHash::Algebraic] {
        let honest = run(wrap, TWO_32 - 1, 0).unwrap_or_else(|e| panic!("{wrap:?}: honest: {e:?}"));
        assert_eq!(lane0(&honest), TWO_32 - 1, "{wrap:?}: the honest lane");
        let zero = run(wrap, 0, 0).unwrap_or_else(|e| panic!("{wrap:?}: zero: {e:?}"));
        assert_eq!(lane0(&zero), 0, "{wrap:?}: the zero lane");
        assert_ne!(
            honest.public_words[0].1, zero.public_words[0].1,
            "{wrap:?}: the two statements draw different challenges"
        );
        let forged = run(wrap, 0, TWO_32);
        assert!(
            matches!(forged, Err(LfmExecError::DivByZero { .. })),
            "{wrap:?}: the recomposition assert refuses the half 2^32: {:?}",
            forged.as_ref().map(lane0)
        );
    }
}

/// ★ The byte arms: the same forged lane is refused where the halves enter
/// the byte stream. On a 4-byte boundary a half is a hash chip's input lane
/// as it stands (Keccak's and lean BLAKE3's lanes are recomposed from
/// range-checked bytes on the AIR side; the executor refuses a lane at or
/// above `2^32`, `NotU32Half`); off one, the packer splices it with
/// `split_half`, whose recomposition assert has no witness for `2^32`
/// (`DivByZero`). Controls: the honest pair executes under both tags.
#[test]
fn a_hinted_half_at_two_to_the_32_is_refused_on_the_byte_arms() {
    for wrap in [WrapHash::Keccak, WrapHash::Blake3] {
        for tag in [ALIGNED, MISALIGNED] {
            let what = format!("{wrap:?}, {}-byte tag", tag.len());
            let honest = run_tagged(wrap, tag, TWO_32 - 1, 0)
                .unwrap_or_else(|e| panic!("{what}: honest: {e:?}"));
            assert_eq!(lane0(&honest), TWO_32 - 1, "{what}: the honest lane");
            let forged = run_tagged(wrap, tag, 0, TWO_32);
            println!(
                "{what}: forged half refused with {:?}",
                forged.as_ref().map(lane0)
            );
            let refused = if tag == ALIGNED {
                matches!(forged, Err(LfmExecError::NotU32Half { .. }))
            } else {
                matches!(forged, Err(LfmExecError::DivByZero { .. }))
            };
            assert!(
                refused,
                "{what}: the forged half must be refused where it enters the stream: {:?}",
                forged.as_ref().map(lane0)
            );
        }
    }
}
