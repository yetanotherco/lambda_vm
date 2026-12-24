module

public import LambdaVM.Field
public import LambdaVM.Tables.BytewiseCore

@[expose] public section

/-!
# `packed_decode`, the field element DECODE serves and CPU takes apart

`ShrunkDecode::pack` (`prover/src/tables/types.rs`) folds sixteen fields of a decoded
instruction into one 58-bit value, and `unpack` reads them back. The DECODE table commits the
packed form; the CPU table unpacks it with constraints. This file is the arithmetic of that
pair, on naturals, so both ends can be proved against the same definition.

## Why this is the content

`decode.rs` has **no constraints**. Its five value columns are preprocessed: the verifier
holds them and checks a proof's openings against its own copy, which is what binds a proof to
the program it claims to run. The binding happens outside the AIR, so the chip itself asserts
nothing, and `spec/src/decode.toml` is 45 lines that only name the columns.

What a proof *can* establish, and what CPU needs, is that the packing is **unambiguous**: a
`packed_decode` value determines its sixteen fields, and no two distinct instructions pack to
the same element. Without that, CPU's unpacking constraints would pin nothing.

## Which spec this is

The bit layout is `packed_decode_shrunk` (`types.rs`), and the list in `spec/src/decode.toml`
gives the same positions; it only does not name the interior of `alu_flags`. Which spec
revisions are in play, and which consumers they change, is in `Decode.lean`.
-/

namespace LambdaVM.DecodeCore

/-! ## The bit layout

The ten flags are one bit each, the six byte fields eight bits each: `10 + 6·8 = 58` bits in
all, which is why the value fits a Goldilocks element with room to spare. -/

/-- Bit position of each byte field: `rs1`, `rs2`, `rd`, `half_instruction_length`,
`alu_flags`, `mem_flags`. -/
def bytePos (i : ℕ) : ℕ := 10 + 8 * i

/-- A decoded instruction as DECODE commits it: ten flags and six bytes. The names are
`ShrunkDecode`'s, in `pack`'s order. -/
structure Fields where
  readRegister1 : ℕ
  readRegister2 : ℕ
  writeRegister : ℕ
  wordInstr : ℕ
  alu : ℕ
  add : ℕ
  sub : ℕ
  memory : ℕ
  branch : ℕ
  ecall : ℕ
  rs1 : ℕ
  rs2 : ℕ
  rd : ℕ
  halfInstructionLength : ℕ
  aluFlags : ℕ
  memFlags : ℕ

namespace Fields

/-- The ten flags, by `pack`'s bit position. -/
def flag (f : Fields) : ℕ → ℕ
  | 0 => f.readRegister1
  | 1 => f.readRegister2
  | 2 => f.writeRegister
  | 3 => f.wordInstr
  | 4 => f.alu
  | 5 => f.add
  | 6 => f.sub
  | 7 => f.memory
  | 8 => f.branch
  | 9 => f.ecall
  | _ => 0

/-- The six byte fields, by index into `bytePos`. -/
def byte (f : Fields) : ℕ → ℕ
  | 0 => f.rs1
  | 1 => f.rs2
  | 2 => f.rd
  | 3 => f.halfInstructionLength
  | 4 => f.aluFlags
  | 5 => f.memFlags
  | _ => 0

/-- What the generator writes: every flag a bit and every byte field a byte. -/
structure WellFormed (f : Fields) : Prop where
  flagBit : ∀ i < 10, f.flag i < 2
  byteLt : ∀ i < 6, f.byte i < 2 ^ 8

end Fields

/-- `ShrunkDecode::pack`, on naturals: each flag at its own bit, each byte at its own
eight. The Rust folds its sixteen shifted fields with `|` and this folds them with
`+`; the two agree only because no field reaches into another's bits, which is not
assumed here but is what `unpackFlag_pack` and `unpackByte_pack` say. -/
def pack (f : Fields) : ℕ :=
  (((((((((f.flag 0
    + 2 * f.flag 1) + 4 * f.flag 2) + 8 * f.flag 3) + 16 * f.flag 4) + 32 * f.flag 5)
    + 64 * f.flag 6) + 128 * f.flag 7) + 256 * f.flag 8) + 512 * f.flag 9)
    + 2 ^ 10 * f.byte 0 + 2 ^ 18 * f.byte 1 + 2 ^ 26 * f.byte 2
    + 2 ^ 34 * f.byte 3 + 2 ^ 42 * f.byte 4 + 2 ^ 50 * f.byte 5

/-- `ShrunkDecode::unpack`'s `bit`. -/
def unpackFlag (p : ℕ) (i : ℕ) : ℕ := p / 2 ^ i % 2

/-- `ShrunkDecode::unpack`'s `byte`. -/
def unpackByte (p : ℕ) (i : ℕ) : ℕ := p / 2 ^ bytePos i % 2 ^ 8

/-! ## `unpack` undoes `pack`

The two are inverse on well-formed fields, and that is the whole content: a `packed_decode`
value determines the sixteen fields CPU reads out of it. Each proof is the same shape -- the
field sits in a window of the base-2 expansion that nothing else reaches -- so `omega` settles
them once the bounds are in hand. -/

/-- The sixteen bounds of `WellFormed`, at each index, in one conjunction `omega` can use. -/
theorem Fields.WellFormed.bounds {f : Fields} (h : f.WellFormed) :
    f.flag 0 < 2 ∧ f.flag 1 < 2 ∧ f.flag 2 < 2 ∧ f.flag 3 < 2 ∧ f.flag 4 < 2 ∧
    f.flag 5 < 2 ∧ f.flag 6 < 2 ∧ f.flag 7 < 2 ∧ f.flag 8 < 2 ∧ f.flag 9 < 2 ∧
    f.byte 0 < 2 ^ 8 ∧ f.byte 1 < 2 ^ 8 ∧ f.byte 2 < 2 ^ 8 ∧ f.byte 3 < 2 ^ 8 ∧
    f.byte 4 < 2 ^ 8 ∧ f.byte 5 < 2 ^ 8 :=
  ⟨h.flagBit 0 (by norm_num), h.flagBit 1 (by norm_num), h.flagBit 2 (by norm_num),
    h.flagBit 3 (by norm_num), h.flagBit 4 (by norm_num), h.flagBit 5 (by norm_num),
    h.flagBit 6 (by norm_num), h.flagBit 7 (by norm_num), h.flagBit 8 (by norm_num),
    h.flagBit 9 (by norm_num), h.byteLt 0 (by norm_num), h.byteLt 1 (by norm_num),
    h.byteLt 2 (by norm_num), h.byteLt 3 (by norm_num), h.byteLt 4 (by norm_num),
    h.byteLt 5 (by norm_num)⟩

theorem pack_lt {f : Fields} (h : f.WellFormed) : pack f < 2 ^ 58 := by
  have := h.bounds
  simp only [pack]
  omega

theorem unpackFlag_pack {f : Fields} (h : f.WellFormed) :
    ∀ i < 10, unpackFlag (pack f) i = f.flag i := by
  have := h.bounds
  intro i hi
  simp only [unpackFlag, pack]
  interval_cases i <;> norm_num <;> omega

theorem unpackByte_pack {f : Fields} (h : f.WellFormed) :
    ∀ i < 6, unpackByte (pack f) i = f.byte i := by
  have := h.bounds
  intro i hi
  simp only [unpackByte, bytePos, pack]
  interval_cases i <;> norm_num <;> omega

/-- **The packing is unambiguous.** Two well-formed field sets that pack to the same element
are the same field set. This is what lets CPU's unpacking constraints pin anything: the
`packed_decode` it pulls out of DECODE names one instruction and no other. -/
theorem pack_inj {f g : Fields} (hf : f.WellFormed) (hg : g.WellFormed) (h : pack f = pack g) :
    f = g := by
  have hF : ∀ i < 10, f.flag i = g.flag i := fun i hi => by
    rw [← unpackFlag_pack hf i hi, ← unpackFlag_pack hg i hi, h]
  have hB : ∀ i < 6, f.byte i = g.byte i := fun i hi => by
    rw [← unpackByte_pack hf i hi, ← unpackByte_pack hg i hi, h]
  cases f; cases g
  simp only [Fields.mk.injEq]
  exact ⟨hF 0 (by norm_num), hF 1 (by norm_num), hF 2 (by norm_num), hF 3 (by norm_num),
    hF 4 (by norm_num), hF 5 (by norm_num), hF 6 (by norm_num), hF 7 (by norm_num),
    hF 8 (by norm_num), hF 9 (by norm_num), hB 0 (by norm_num), hB 1 (by norm_num),
    hB 2 (by norm_num), hB 3 (by norm_num), hB 4 (by norm_num), hB 5 (by norm_num)⟩

end LambdaVM.DecodeCore
