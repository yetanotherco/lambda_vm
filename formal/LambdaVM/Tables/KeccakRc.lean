module

public import LambdaVM.Field
public import LambdaVM.StaticLookup

@[expose] public section

/-!
# KECCAK_RC (`spec/src/keccak_rc.toml`)

Preprocessed table with one row per Keccak-f[1600] round: the round index and the eight
little-endian bytes of that round's constant, exactly as `generate_row` in
`prover/src/tables/keccak_rc.rs`. Twenty-four rounds, padded to 32 rows, and the padding is
part of the table: see "The padding rows serve too" below.

This is a **static lookup channel**, not a chip. Like `ARE_BYTES` or `BYTE_ALU` it has no
constraints of its own: the table is committed as preprocessed columns, its correctness is
`guarantees_iff`, and the only thing a prover can do with it is answer. `Tables/Bitwise.lean`
is the pattern; the difference is that BITWISE serves seven buses from one row and this serves
one, and that 32 rows fit in the export whole, so the differential check needs no sampling.

## Which spec this is

The vendored `spec/src/keccak_rc.toml` and `spec/main` agree here, down to everything but a
`code = "KCC"` the branch adds. That is unlike `keccak_round.toml`, which the two disagree
about in substance -- the branch drops the `["-", "μ"]` sign on that chip's `KECCAK_RC` pull,
which is what makes the pair balance, adds `IS_BIT` on the multiplicity, and types the
`timestamp` `Word` rather than `DWordWL`. The chip that pulls this channel has to follow the
branch; this table does not care.

## The padding rows serve too

`keccak_rc.rs` commits all 32 rows as preprocessed columns. A padding row holds its own index
in `ROUND` and a zero constant (`generate_row` reads `KECCAK_RC[round]` only for `round < 24`),
and it answers through the same `Multiplicity::Column(cols::MU)` as a real row. Nothing
constrains that `μ` to zero: an honest trace leaves it at zero, but `μ` is witness, so a prover
may set it. The messages `(24, 0, …, 0)` through `(31, 0, …, 0)` are therefore on the bus, and
the table here has all 32 rows. A puller learns `round < 32` and that the bytes are `rcOf
round`'s, which is `0` past the last round; that some other check rejects a 25th round is not
this table's to claim.

## The multiplicity is unbounded, and that is the prover's problem, not this table's

`μ` is a `BaseField` with no range check, in both specs, and `keccak_rc.rs` sends
`Multiplicity::Column(cols::MU)` without one either. A static channel is only ever pulled, so
the counted treatment that LT and BRANCH need on the pull side has no counterpart here: this
file states which messages are legal, and the bound on how often one may be asked for belongs
to whoever pulls. See README, "Counted pulls".
-/

namespace LambdaVM.KeccakRc

/-- The round constants of Keccak-f[1600], `executor/src/vm/instruction/execution.rs:1315`. -/
def rcConst : List ℕ :=
  [ 0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000
  , 0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009
  , 0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A
  , 0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003
  , 0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A
  , 0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008 ]

/-- Number of Keccak-f[1600] rounds, the rows with a constant. -/
def numRounds : ℕ := 24

/-- Number of rows, padding included: `NUM_ROWS` in `keccak_rc.rs`. Every one of them can
answer, because `μ` is unconstrained on all of them. -/
def numRows : ℕ := 32

theorem rcConst_length : rcConst.length = numRounds := by decide

/-- The constant of a round, `0` outside the 24 rounds, as `generate_row` reads it. -/
def rcOf (r : ℕ) : ℕ := rcConst.getD r 0

/-- Byte `i` of round `r`'s constant, little-endian: `(rc >> 8i) & 0xFF`. -/
def rcByte (r i : ℕ) : ℕ := rcOf r / 2 ^ (8 * i) % 2 ^ 8

theorem rcByte_lt (r i : ℕ) : rcByte r i < 2 ^ 8 := Nat.mod_lt _ (by norm_num)

/-- A `KECCAK_RC` message: the round, then its constant's eight bytes, in the field order
`keccak_rc.rs` sends (`ROUND` at column 0, `RC + i` after it). -/
structure Msg (F : Type) where
  round : F
  rc0 : F
  rc1 : F
  rc2 : F
  rc3 : F
  rc4 : F
  rc5 : F
  rc6 : F
  rc7 : F
deriving ProvableStruct

/-- Row `r` of the table, as naturals. -/
def rowOf (r : ℕ) : Msg ℕ :=
  ⟨r, rcByte r 0, rcByte r 1, rcByte r 2, rcByte r 3,
      rcByte r 4, rcByte r 5, rcByte r 6, rcByte r 7⟩

def rows : List (Msg ℕ) := (List.range numRows).map rowOf

theorem mem_rows_iff {m : Msg ℕ} : m ∈ rows ↔ ∃ r < numRows, rowOf r = m := by
  simp [rows, List.mem_map, List.mem_range]

/-- `KECCAK_RC[round] -> RC[8]` (`BusId::KeccakRc`): the round is one of the 32 rows, and the
eight values are `rcOf round`'s bytes, little-endian -- the round's constant for the 24 rounds,
zero for the eight padding rows. -/
def table : StaticLookupChannel (F p) Msg where
  name := "KECCAK_RC"
  table := rows.map fun m =>
    ⟨(m.round : F p), (m.rc0 : F p), (m.rc1 : F p), (m.rc2 : F p), (m.rc3 : F p),
     (m.rc4 : F p), (m.rc5 : F p), (m.rc6 : F p), (m.rc7 : F p)⟩
  Guarantees m :=
    ∃ r < numRows,
      m.round.val = r ∧
      m.rc0.val = rcByte r 0 ∧ m.rc1.val = rcByte r 1 ∧
      m.rc2.val = rcByte r 2 ∧ m.rc3.val = rcByte r 3 ∧
      m.rc4.val = rcByte r 4 ∧ m.rc5.val = rcByte r 5 ∧
      m.rc6.val = rcByte r 6 ∧ m.rc7.val = rcByte r 7
  guarantees_iff := by
    rintro ⟨round, rc0, rc1, rc2, rc3, rc4, rc5, rc6, rc7⟩
    simp only [List.mem_map, mem_rows_iff, Msg.mk.injEq]
    constructor
    · rintro ⟨r, hr, hround, h0, h1, h2, h3, h4, h5, h6, h7⟩
      refine ⟨rowOf r, ⟨r, hr, rfl⟩, ?_⟩
      simp only [rowOf]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [← hround]; exact ZMod.natCast_zmod_val round
      · rw [← h0]; exact ZMod.natCast_zmod_val rc0
      · rw [← h1]; exact ZMod.natCast_zmod_val rc1
      · rw [← h2]; exact ZMod.natCast_zmod_val rc2
      · rw [← h3]; exact ZMod.natCast_zmod_val rc3
      · rw [← h4]; exact ZMod.natCast_zmod_val rc4
      · rw [← h5]; exact ZMod.natCast_zmod_val rc5
      · rw [← h6]; exact ZMod.natCast_zmod_val rc6
      · rw [← h7]; exact ZMod.natCast_zmod_val rc7
    · rintro ⟨m, ⟨r, hr, rfl⟩, hround, h0, h1, h2, h3, h4, h5, h6, h7⟩
      subst hround; subst h0; subst h1; subst h2; subst h3
      subst h4; subst h5; subst h6; subst h7
      refine ⟨r, hr, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · exact val_natCast_of_lt_two_pow_40
          (by simp only [rowOf]; simp only [numRows] at hr; omega)
      all_goals
        exact val_natCast_of_lt_two_pow_40
          (by simp only [rowOf]; exact lt_of_lt_of_le (rcByte_lt r _) (by norm_num))

/-- The channel a puller names. One bus in this namespace, so it is `KeccakRc.channel`,
the way `Branch.channel` is -- not the `areBytesTable`/`AreBytes` pairing of
`Bitwise.lean`, which needs distinct names because seven buses share its namespace. -/
abbrev channel : Channel (F p) Msg := table.toChannel

end LambdaVM.KeccakRc
