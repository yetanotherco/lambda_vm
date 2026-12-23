module

public import LambdaVM.Field
public import LambdaVM.Mu
public import LambdaVM.Buses.Reg

@[expose] public section

/-!
# REGISTER (`prover/src/tables/register.rs`, `spec/src/register.toml`)

One row a register -- `x0`-`x31`, `x254` (the synthetic commit index) and `x255` (the PC) --
padded from 34 rows to 64. Six of its seven columns are **preprocessed**: the register number,
the 64-bit initial and final values as two 32-bit limbs each, and the PC flag. Only the final
timestamp is committed.

## The AIR is empty, and that is the whole shape of this chip

`create_register_air` in `prover/src/table_airs.rs` builds REGISTER with `EmptyConstraints`. There is no polynomial to satisfy:
what this chip does is open and close the `REG` chain. It pushes `(reg, 1, init)` -- the
register's value at timestamp 1, before anything ran -- and pulls `(reg, t, fini)` for the
value at the end, where `t` is the committed timestamp on every row but the PC's, and the
constant `final_pc_ts` on the PC's.

So there is no `circuit` here, for the same reason as in `Tables/Decode.lean`: soundness over
an empty constraint set is `True`, and writing it would assert nothing. What the model states
is the table's shape and the three interactions, and `lean_diff_register` differentiates the
interactions against `register::inrow::bus_interactions`, and `traceRow` against
`generate_trace`, cell by cell, on the register file `Export.lean` builds.

## What binds INIT and FINI

Nothing in the AIR. The preprocessed columns are checked by the verifier against the values
the program implies (`stark::multilinear_table::check_preprocessed`, read through
`AIR::precomputed_columns`), and their roots enter the transcript before any challenge. That
is what makes the register files binding, and it is outside anything modelled here.

## Which spec this is

`zf/spec-update` at `402ad9389` (PR #1049), and **only** that revision: `register.toml` exists
nowhere else. The vendored `spec/` copy has `memw_register.toml`, and `spec/main` at
`eb00ee1f1` has `reg_read.toml` and `reg_write.toml` -- an architecture the prover no longer
has. The PR's file cites `register.rs:182, :220, :244, :279` and matches it field for field.

Its names are used here: `reg`, `init`, `fini`, `is_pc`, `T`, `final_pc_ts`. The `.rs` column
names are `OFFSET`, `INIT_0/1`, `FINI_0/1`, `IS_PC`, `TS`, in that order, which is the field
order of `Row` and so the column order of the export.
-/

namespace LambdaVM.REGISTER

/-- The 34 logical registers: `x0`-`x31`, `x254`, `x255`. -/
def numRegisters : ℕ := 34

/-- The table's height: 34 rows padded to the next power of two. -/
def numRows : ℕ := 64

/-- Each register is two 32-bit words. -/
def wordsPerRegister : ℕ := 2

/-- `register_of_row`: rows 0-31 are `x0`-`x31`, row 32 is `x254`, row 33 is `x255`. -/
def registerOfRow (row : ℕ) : ℕ :=
  if row = 32 then 254 else if row = 33 then 255 else row

/-- `register_base_address`: where a register's two words start. The Rust spells out `x254` and
`x255` as their own cases, 508 and 510, but those are `2 * 254` and `2 * 255`: the function is
`2 * reg` on every register (`registerBaseAddress_eq`). `lean_diff_register` compares it with
`register_base_address` on the 34 registers. -/
def registerBaseAddress (reg : ℕ) : ℕ :=
  if reg = 254 then 508 else if reg = 255 then 510 else 2 * reg

/-- The row the PC lives on. `preprocessed_columns` writes `IS_PC = (row == 33)`. -/
def pcRow : ℕ := 33

theorem registerBaseAddress_eq (reg : ℕ) : registerBaseAddress reg = 2 * reg := by
  simp only [registerBaseAddress]
  split_ifs <;> omega

theorem registerOfRow_lt {row : ℕ} (h : row < numRegisters) : registerOfRow row < 256 := by
  simp only [registerOfRow, numRegisters] at *
  split_ifs <;> omega

/-- Distinct rows name distinct registers: the row-to-register map is injective on the 34
register rows, so each register has one initial and one final token among them. The padding
rows past those add tokens of their own, all for `x0`; see `padding_tokens`. -/
theorem registerOfRow_injective {a b : ℕ} (ha : a < numRegisters) (hb : b < numRegisters)
    (h : registerOfRow a = registerOfRow b) : a = b := by
  simp only [registerOfRow, numRegisters] at *
  split_ifs at h <;> omega

/-- Distinct registers start at distinct addresses, for every register and not only the 34 this
table holds; with every base even (`registerBaseAddress_eq`), their two words do not overlap. -/
theorem registerBaseAddress_injective {a b : ℕ}
    (h : registerBaseAddress a = registerBaseAddress b) : a = b := by
  rw [registerBaseAddress_eq, registerBaseAddress_eq] at h
  omega

/-- Every register word sits below 512. Note that `NUM_REGISTER_ADDRESSES` is `34 * 2 = 68`,
the *count* of addresses, not the span: `x0`-`x31` take 0-63 and `x254`, `x255` take 508-511,
with a gap between. A reader who takes that constant for a bound gets the wrong answer, which
is why this is stated against 512. -/
theorem registerBaseAddress_lt {row : ℕ} (h : row < numRegisters) :
    registerBaseAddress (registerOfRow row) + 1 < 512 := by
  simp only [registerBaseAddress, registerOfRow, numRegisters] at *
  split_ifs <;> omega

/-- A row, in the `.rs` column order: `OFFSET, INIT_0, INIT_1, FINI_0, FINI_1, IS_PC, TS`. -/
structure Row (F : Type) where
  offset : F
  init0 : F
  init1 : F
  fini0 : F
  fini1 : F
  isPc : F
  ts : F
deriving ProvableStruct

/-- `REG[reg, 1, init]`, the token this row pushes: the register's value at timestamp 1,
before anything ran. Named so that `padding_cancels` can speak of the same message `main`
pushes rather than of a copy of it. -/
def initMsg {F : Type} [One F] (r : Row F) : Reg.Msg F :=
  ⟨r.offset, 1, ⟨r.init0, r.init1⟩⟩

/-- `REG[reg, T, fini]`, the token every row but the PC's pulls. -/
def finalMsg {F : Type} (r : Row F) : Reg.Msg F :=
  ⟨r.offset, r.ts, ⟨r.fini0, r.fini1⟩⟩

/-- `REG[reg, final_pc_ts, fini]`, the token the PC row pulls instead. -/
def finalPcMsg {F : Type} (finalPcTs : F) (r : Row F) : Reg.Msg F :=
  ⟨r.offset, finalPcTs, ⟨r.fini0, r.fini1⟩⟩

/-- The chip's interactions (`register::inrow::bus_interactions`). `finalPcTs` is the constant the AIR is built
with: where the last CPU row produces its `next_pc` token (`cpu::final_pc_timestamp`). It
changes with every proof's CPU row count, which is why `create_register_air` is never cached.

The initial token is pushed once a row; the final one is pulled once, at `finalPcTs` on the PC
row and at the committed `TS` everywhere else. The two multiplicities `is_pc` and `1 - is_pc`
are complementary by construction, not by a constraint: `IS_PC` is preprocessed. -/
def main (finalPcTs : F p) (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- REG[reg, 1, init], the value before anything ran
  Reg.channel.emitUpTo muMax 1 (initMsg r)
  -- REG[reg, final_pc_ts, fini] on the PC row
  Reg.channel.pullUpTo muMax r.isPc (finalPcMsg (finalPcTs : Expression (F p)) r)
  -- REG[reg, T, fini] on every other row
  Reg.channel.pullUpTo muMax (1 - r.isPc) (finalMsg r)

/-- A register's row: the preprocessed columns of `preprocessed_columns` and the committed
timestamp -- the register's `final_ts`, or `1` when it was never accessed.

`init` and `fini` are the word-ordered register files, indexed as `register.rs` indexes them:
a register's two words at `2 * row` and `2 * row + 1`. Nothing in the AIR binds them; see the
header. They are functions rather than lists because what is stated below does not depend on
their length. -/
def realRow (init fini : ℕ → ℕ) (finalTs : ℕ → Option ℕ) (row : ℕ) : Row (F p) where
  offset := ((registerOfRow row : ℕ) : F p)
  init0 := ((init (2 * row) : ℕ) : F p)
  init1 := ((init (2 * row + 1) : ℕ) : F p)
  fini0 := ((fini (2 * row) : ℕ) : F p)
  fini1 := ((fini (2 * row + 1) : ℕ) : F p)
  isPc := if row = pcRow then 1 else 0
  ts := (((finalTs (registerOfRow row)).getD 1 : ℕ) : F p)

/-- A padding row: every preprocessed column zero, `TS = 1`. `generate_trace` writes these
past the 34 registers, out to the 64 the table is padded to. -/
def padRow : Row (F p) where
  offset := 0
  init0 := 0
  init1 := 0
  fini0 := 0
  fini1 := 0
  isPc := 0
  ts := 1

/-- What `generate_trace` writes at row `row`. -/
def traceRow (init fini : ℕ → ℕ) (finalTs : ℕ → Option ℕ) (row : ℕ) : Row (F p) :=
  if row < numRegisters then realRow init fini finalTs row else padRow

/-- The two branches of `traceRow`, as rewrites. `if_pos` and `if_neg` are deprecated and
their replacements have another shape, so the branches are opened here once rather than at
each use. -/
theorem traceRow_of_lt {init fini : ℕ → ℕ} {finalTs : ℕ → Option ℕ} {row : ℕ}
    (h : row < numRegisters) : traceRow init fini finalTs row = realRow init fini finalTs row := by
  simp only [traceRow, h, reduceIte]

theorem traceRow_of_ge {init fini : ℕ → ℕ} {finalTs : ℕ → Option ℕ} {row : ℕ}
    (h : numRegisters ≤ row) : traceRow init fini finalTs row = padRow := by
  have : ¬ row < numRegisters := by omega
  simp only [traceRow, this, reduceIte]

/-- `is_pc` is a `Bit`, as `register.toml` types it, and **no constraint enforces** that: the
column is preprocessed, and `preprocessed_columns` writes `row == 33`. The two multiplicities
`is_pc` and `1 - is_pc` are complementary because of this, not because the AIR says so. -/
theorem traceRow_isPc_isBool (init fini : ℕ → ℕ) (finalTs : ℕ → Option ℕ) (row : ℕ) :
    IsBool (traceRow init fini finalTs row).isPc := by
  simp only [traceRow, realRow, padRow, IsBool]
  split_ifs <;> simp

/-- And it is one exactly on the PC's row, so exactly one row of the table pulls at
`final_pc_ts`. -/
theorem traceRow_isPc_eq_one_iff (init fini : ℕ → ℕ) (finalTs : ℕ → Option ℕ) {row : ℕ} :
    (traceRow init fini finalTs row).isPc = 1 ↔ row = pcRow := by
  by_cases hpc : row = pcRow
  · subst hpc
    simp [traceRow, realRow, numRegisters, pcRow]
  · have hz : (traceRow init fini finalTs row).isPc = 0 := by
      simp only [traceRow, realRow, padRow]
      split_ifs <;> simp_all
    rw [hz]
    simp [hpc, (zero_ne_one : (0 : F p) ≠ 1)]

/-- `reg` is a `Byte`, as `register.toml` types it, and no constraint enforces that either. -/
theorem traceRow_offset_lt (init fini : ℕ → ℕ) (finalTs : ℕ → Option ℕ) (row : ℕ) :
    (traceRow init fini finalTs row).offset.val < 256 := by
  by_cases h : row < numRegisters
  · have hlt := registerOfRow_lt h
    rw [traceRow_of_lt h]
    simp only [realRow]
    rw [val_natCast_of_lt_two_pow_40 (by omega)]
    exact hlt
  · rw [traceRow_of_ge (by omega)]
    simp [padRow, ZMod.val_zero]

/-- **The honest padding rows cancel.** Past the 34 registers `generate_trace` writes every
preprocessed column zero and `TS = 1`, so the token the row pushes, `(0, 1, 0, 0)`, is the
very token it pulls: `is_pc` is zero there, so the `final_pc_ts` pull has multiplicity `0` and
the `T` pull has `1`, the same as the push. The honest trace's padding adds nothing to the
`REG` balance.

The doc of `register::inrow` states this in prose. Here it is both halves: the multiplicities (`is_pc` is
zero, so the push and the `T` pull both count once and the PC pull not at all) and the
messages (the pushed and the pulled token are equal).

This is a statement about `traceRow`, the honest trace, and so a completeness fact: it is
**not** what makes the padding sound. `TS` is the one committed column, nothing constrains it,
and a prover may write any value there on a padding row. What holds for every value is
`padding_tokens`. -/
theorem padding_cancels (init fini : ℕ → ℕ) (finalTs : ℕ → Option ℕ) {row : ℕ}
    (h : numRegisters ≤ row) :
    (traceRow init fini finalTs row).isPc = 0 ∧
    initMsg (traceRow init fini finalTs row) = finalMsg (traceRow init fini finalTs row) := by
  rw [traceRow_of_ge h]
  simp [padRow, initMsg, finalMsg]

/-- **What any padding row puts on the bus, whatever its `TS`.** The verifier fixes the six
preprocessed columns, so a padding row has `reg`, `init`, `fini` and `is_pc` zero, but `TS` is
committed and unconstrained. With `is_pc` zero the `final_pc_ts` pull has multiplicity `0` and
the `T` pull `1 - is_pc = 1`, and the two tokens the row does move -- the push at timestamp `1`
and the pull at `TS` -- are both for `x0` and both carry the value zero.

When `TS ≠ 1` the two do not cancel: the row opens a token for `x0` at timestamp `1` and closes
one at `TS`, both of value zero. Why that is harmless is an argument about the `REG` chain as a
whole -- what the other users of the bus may put on it for `x0` -- and it is neither proven nor
checked here; it is left for when that chain is modelled. -/
theorem padding_tokens (r : Row (F p))
    (hoff : r.offset = 0) (hinit0 : r.init0 = 0) (hinit1 : r.init1 = 0)
    (hfini0 : r.fini0 = 0) (hfini1 : r.fini1 = 0) (hpc : r.isPc = 0) :
    1 - r.isPc = 1 ∧ initMsg r = ⟨0, 1, ⟨0, 0⟩⟩ ∧ finalMsg r = ⟨0, r.ts, ⟨0, 0⟩⟩ := by
  simp [initMsg, finalMsg, hoff, hinit0, hinit1, hfini0, hfini1, hpc]

/-- The `final_pc_ts` the export is taken at. The AIR's constant changes with every proof, so
the differential has to agree on one value; `register_trace.json` carries this one and
`lean_diff_register` calls `register::inrow::bus_interactions` with it. It is deliberately neither `0` nor `1`,
the two values a model is most likely to have written in place of the parameter: `1` is the
initial token's timestamp. At either, such a model would match the export; at `1234567` it
does not. -/
def exportFinalPcTs : ℕ := 1234567

end LambdaVM.REGISTER
