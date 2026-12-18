module

public import LambdaVM.Buses.MemWord

@[expose] public section

/-!
# PAGE_W (`prover/src/tables/page_w.rs`)

The bookends of RAM. Each row is one aligned word of a page table: it mints the word's token
at timestamp 0 with the initial value, and consumes the last one. No constraints; the three
kinds differ in where the initial value comes from.

- A page of the program: four preprocessed 16-bit halves.
- A private-input block: four committed halves, each range-checked by `IS_HALF`.
- A zero block: the constant 0.

The row's address is `base + 8·OFFSET`, with `OFFSET` preprocessed. A table's base is aligned
to its span and the offsets stay below its rows, so every key is an aligned word address whose
low half is below `2^32`: this is where `MemWord.KeyOk` comes from.
-/

namespace LambdaVM.PAGE_W

open LambdaVM.Bitwise (IsHalf)
open LambdaVM.MemWord (IsHalfC)

/-- A page table's place: its base address as two 32-bit halves, and its rows. -/
structure Base where
  lo : ℕ
  hi : ℕ
  rows : ℕ

/-- The table's words stay inside one low range and are aligned (`check_page_table`). -/
structure Base.Ok (b : Base) : Prop where
  fits : b.lo + 8 * b.rows ≤ 2^32
  aligned : 8 ∣ b.lo
  hi : b.hi < 2^32

/-- `page_w::cols`. -/
structure Row (F : Type) where
  offset : F
  i0 : F
  i1 : F
  i2 : F
  i3 : F
  finiLo : F
  finiHi : F
  ts : F
deriving ProvableStruct

/-- `page_w::zero_cols`. -/
structure ZeroRow (F : Type) where
  offset : F
  finiLo : F
  finiHi : F
  ts : F
deriving ProvableStruct

/-- The row's key, low half: `base_lo + 8·OFFSET`. -/
def keyLo (b : Base) (offset : Expression (F p)) : Expression (F p) :=
  ((b.lo : F p) : Expression (F p)) + 8 * offset

def keyHi (b : Base) : Expression (F p) := ((b.hi : F p) : Expression (F p))

/-- A page of the program. -/
def main (b : Base) (r : Var Row (F p)) : Circuit (F p) Unit := do
  MemWord.channel.emitUpTo muMax 1
    ⟨keyLo b r.offset, keyHi b, 0, r.i0 + 65536 * r.i1, r.i2 + 65536 * r.i3⟩
  MemWord.channel.pullUpTo muMax 1 ⟨keyLo b r.offset, keyHi b, r.ts, r.finiLo, r.finiHi⟩

/-- A private-input page or block. -/
def mainPrivate (b : Base) (r : Var Row (F p)) : Circuit (F p) Unit := do
  MemWord.channel.emitUpTo muMax 1
    ⟨keyLo b r.offset, keyHi b, 0, r.i0 + 65536 * r.i1, r.i2 + 65536 * r.i3⟩
  MemWord.channel.pullUpTo muMax 1 ⟨keyLo b r.offset, keyHi b, r.ts, r.finiLo, r.finiHi⟩
  IsHalf.pullUpTo muMax 1 r.i0
  IsHalf.pullUpTo muMax 1 r.i1
  IsHalf.pullUpTo muMax 1 r.i2
  IsHalf.pullUpTo muMax 1 r.i3

/-- A zero block. -/
def mainZero (b : Base) (r : Var ZeroRow (F p)) : Circuit (F p) Unit := do
  MemWord.channel.emitUpTo muMax 1 ⟨keyLo b r.offset, keyHi b, 0, 0, 0⟩
  MemWord.channel.pullUpTo muMax 1 ⟨keyLo b r.offset, keyHi b, r.ts, r.finiLo, r.finiHi⟩

/-- Every key a table mints is an aligned word address. -/
theorem key_ok {b : Base} (hb : b.Ok) {offset : F p} (ho : offset.val < b.rows) :
    MemWord.KeyOk ((b.lo : F p) + 8 * offset) (b.hi : F p) := by
  have hf := hb.fits
  have e : (b.lo : F p) + 8 * offset = ((b.lo + 8 * offset.val : ℕ) : F p) := by
    push_cast; rw [ZMod.natCast_zmod_val]
  have hv : ((b.lo : F p) + 8 * offset).val = b.lo + 8 * offset.val := by
    rw [e]; exact val_natCast_of_lt_two_pow_40 (by omega)
  refine ⟨by omega, ?_, ?_⟩
  · rw [hv]; exact Dvd.dvd.add hb.aligned (Dvd.intro _ rfl)
  · rw [val_natCast_of_lt_two_pow_40 (by have := hb.hi; omega)]; exact hb.hi

/-- `OFFSET` is preprocessed: the row's index in its table. -/
def OffsetInRange (b : Base) (offset : F p) : Prop := offset.val < b.rows

/-- The four initial halves are 16 bits each. Preprocessed on a page of the program. -/
def InitIsHalves (r : Row (F p)) : Prop :=
  r.i0.val < 2^16 ∧ r.i1.val < 2^16 ∧ r.i2.val < 2^16 ∧ r.i3.val < 2^16

def circuit (name : String) (b : Base) (hb : b.Ok) : GeneralFormalCircuit (F p) Row unit where
  name
  main := main b
  Assumptions r _ := OffsetInRange b r.offset ∧ InitIsHalves r
  Spec r _ _ := MemWord.KeyOk ((b.lo : F p) + 8 * r.offset) (b.hi : F p)
  ProverAssumptions r _ _ := OffsetInRange b r.offset ∧ InitIsHalves r ∧
    MemWord.IsWord r.finiLo r.finiHi
  channelsWithRequirements := [MemWord.channelC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨offset, i0, i1, i2, i3, finiLo, finiHi, ts⟩ := input_var
    simp only [circuit_norm, main, MemWord.channelC, MemWord.channel]

  soundness := by
    circuit_proof_start [main, keyLo, keyHi, OffsetInRange, InitIsHalves, MemWord.channel,
      MemWord.Guarantees]
    obtain ⟨ho, h0, h1, h2, h3⟩ := h_assumptions
    have hk := key_ok hb ho
    exact ⟨hk, fun _ => ⟨hk, MemWord.half_of_limbs h0 h1, MemWord.half_of_limbs h2 h3⟩,
      countUpTo_one⟩

  completeness := by
    circuit_proof_start [main, keyLo, keyHi, OffsetInRange, InitIsHalves, MemWord.channel,
      MemWord.Guarantees]
    exact fun _ => ⟨key_ok hb h_assumptions.1, h_assumptions.2.2⟩

/-- A private-input table: the initial halves are the prover's, checked by `IS_HALF`. -/
def privateCircuit (name : String) (b : Base) (hb : b.Ok) :
    GeneralFormalCircuit (F p) Row unit where
  name
  main := mainPrivate b
  Assumptions r _ := OffsetInRange b r.offset
  Spec r _ _ := MemWord.KeyOk ((b.lo : F p) + 8 * r.offset) (b.hi : F p) ∧ InitIsHalves r
  ProverAssumptions r _ _ := OffsetInRange b r.offset ∧ InitIsHalves r ∧
    MemWord.IsWord r.finiLo r.finiHi
  channelsWithRequirements := [MemWord.channelC, IsHalfC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨offset, i0, i1, i2, i3, finiLo, finiHi, ts⟩ := input_var
    simp only [circuit_norm, mainPrivate, MemWord.channelC, MemWord.channel, IsHalfC,
      Bitwise.IsHalf]
    intro channel h
    tauto

  soundness := by
    circuit_proof_start [mainPrivate, keyLo, keyHi, OffsetInRange, InitIsHalves,
      MemWord.channel, MemWord.Guarantees, Bitwise.isHalfTable]
    obtain ⟨-, g0, g1, g2, g3⟩ := h_holds
    have h0 := g0 countUpTo_one
    have h1 := g1 countUpTo_one
    have h2 := g2 countUpTo_one
    have h3 := g3 countUpTo_one
    have hk := key_ok hb h_assumptions
    exact ⟨⟨hk, h0, h1, h2, h3⟩,
      fun _ => ⟨hk, MemWord.half_of_limbs h0 h1, MemWord.half_of_limbs h2 h3⟩, countUpTo_one⟩

  completeness := by
    circuit_proof_start [mainPrivate, keyLo, keyHi, OffsetInRange, InitIsHalves,
      MemWord.channel, MemWord.Guarantees, Bitwise.isHalfTable]
    obtain ⟨ho, ⟨h0, h1, h2, h3⟩, hw⟩ := h_assumptions
    exact ⟨fun _ => ⟨key_ok hb ho, hw⟩, fun _ => h0, fun _ => h1, fun _ => h2, fun _ => h3⟩

/-- A zero block: every word it mints is 0. -/
def zeroCircuit (name : String) (b : Base) (hb : b.Ok) :
    GeneralFormalCircuit (F p) ZeroRow unit where
  name
  main := mainZero b
  Assumptions r _ := OffsetInRange b r.offset
  Spec r _ _ := MemWord.KeyOk ((b.lo : F p) + 8 * r.offset) (b.hi : F p)
  ProverAssumptions r _ _ := OffsetInRange b r.offset ∧ MemWord.IsWord r.finiLo r.finiHi
  channelsWithRequirements := [MemWord.channelC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨offset, finiLo, finiHi, ts⟩ := input_var
    simp only [circuit_norm, mainZero, MemWord.channelC, MemWord.channel]

  soundness := by
    circuit_proof_start [mainZero, keyLo, keyHi, OffsetInRange, MemWord.channel,
      MemWord.Guarantees]
    have hk := key_ok hb h_assumptions
    exact ⟨hk, fun _ => ⟨hk, by simp [MemWord.IsWord]⟩, countUpTo_one⟩

  completeness := by
    circuit_proof_start [mainZero, keyLo, keyHi, OffsetInRange, MemWord.channel,
      MemWord.Guarantees]
    exact fun _ => ⟨key_ok hb h_assumptions.1, h_assumptions.2⟩

/-- The table the differential check exports: a base whose high half is not zero and whose
low half is the last page of a low range. -/
def exportBase : Base := ⟨2^32 - 2^18, 3, 2^15⟩

/-- The private block and the zero block the differential check exports: two pages. -/
def exportBlock : Base := ⟨2^32 - 2^19, 5, 2^16⟩

end LambdaVM.PAGE_W
