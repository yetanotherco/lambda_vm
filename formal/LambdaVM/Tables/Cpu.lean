module

public import LambdaVM.Tables.Bitwise
public import Clean.Air.CountedChannel
public import LambdaVM.Buses.Alu
public import LambdaVM.Buses.Branch
public import LambdaVM.Buses.Reg
public import LambdaVM.Buses.RegChain
public import LambdaVM.Buses.Cpu32
public import LambdaVM.Buses.MemoryOp
public import LambdaVM.Buses.Ecall
public import LambdaVM.Tables.Decode
public import LambdaVM.Tables.Dvrm
public import LambdaVM.Mu
public import LambdaVM.Templates.IsBit
public import LambdaVM.Templates.IsByte
public import LambdaVM.Templates.Add
public import Mathlib.Tactic.LinearCombination

@[expose] public section

/-!
# CPU (`prover/src/tables/cpu.rs`, `prover/src/constraints/cpu.rs`)

One row per executed instruction. The row fetches its instruction from `DECODE`, dispatches
the work over `ALU`, `MEMORY`, `BRANCH`, `CPU32` and `ECALL`, and threads the register file
and the `pc` through `REG` tokens. Columns, the 41 constraints and the 24 interactions follow
the Rust; `spec/src/cpu.toml` differs between `main` and `spec/main`, and the Rust is the one
the prover runs.

`timestamp` is preprocessed (`4·(i + 1)`), and a table adds the verifier-known `tsBase` to
every timestamp it sends.
-/

namespace LambdaVM.CPU
open Bitwise (IsHalf)

/-- Columns 0–20: the timestamp and what `DECODE` binds. -/
structure Fetch (F : Type) where
  timestamp : F
  pc0 : F
  pc1 : F
  rs1 : F
  rs2 : F
  rd : F
  readRegister1 : F
  readRegister2 : F
  writeRegister : F
  imm0 : F
  imm1 : F
  halfLen : F
  wordInstr : F
  alu : F
  aluFlags : F
  add : F
  sub : F
  memory : F
  memFlags : F
  branch : F
  ecall : F
deriving ProvableStruct

/-- Columns 21–36: outputs and auxiliary values. -/
structure Exec (F : Type) where
  nextPc0 : F
  nextPc1 : F
  rvd0 : F
  rvd1 : F
  pcDoubleRead : F
  rv1_0 : F
  rv1_1 : F
  rv2_0 : F
  rv2_1 : F
  arg2_0 : F
  arg2_1 : F
  res0 : F
  res1 : F
  res2 : F
  res3 : F
  branchCond : F
deriving ProvableStruct

/-- Columns 37–41 (`inrow_cols`): each register slot's previous timestamp and `rd`'s old value. -/
structure Tokens (F : Type) where
  prevTs1 : F
  prevTs2 : F
  prevTsD : F
  oldRd0 : F
  oldRd1 : F
deriving ProvableStruct

/-- One CPU row, fields in the column order of `cpu.rs` (`cols`, then `inrow_cols`). A flat
structure of 42 fields is past what `deriving ProvableStruct` elaborates, hence the three parts. -/
structure Row (F : Type) where
  f : Fetch F
  x : Exec F
  t : Tokens F
deriving ProvableStruct

/-- `IS_HALF` with pulls counted up to `muMax`, the spelling `Buses/Canonical.lean` records. -/
abbrev IsHalfC : RawChannel (F p) := IsHalf.counted muMax

/-- `cast(res, DWordWL)`: the two words of the four `res` halves. -/
def resLo (r : Var Row (F p)) : Expression (F p) := r.x.res0 + 65536 * r.x.res1
def resHi (r : Var Row (F p)) : Expression (F p) := r.x.res2 + 65536 * r.x.res3

/-- `packed_decode`, rebuilt from the sixteen decode columns at `packed_decode_shrunk`'s bit
positions (`DecodeCore.pack`). -/
def packed (r : Var Row (F p)) : Expression (F p) :=
  r.f.readRegister1 + 2 * r.f.readRegister2 + 4 * r.f.writeRegister + 8 * r.f.wordInstr
    + 16 * r.f.alu + 32 * r.f.add + 64 * r.f.sub + 128 * r.f.memory + 256 * r.f.branch + 512 * r.f.ecall
    + 1024 * r.f.rs1 + 262144 * r.f.rs2 + 67108864 * r.f.rd + 17179869184 * r.f.halfLen
    + 4398046511104 * r.f.aluFlags + 1125899906842624 * r.f.memFlags

/-- `timestamp + tsBase + k`: slot `k` of this row's four timestamps. -/
def slot (tsBase : F p) (r : Var Row (F p)) (k : F p) : Expression (F p) :=
  r.f.timestamp + ((tsBase + k : F p) : Expression (F p))

def main (prog : DECODE.Program) (tsBase : F p) (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- IS_BIT on the eleven flags
  isBit r.f.readRegister1
  isBit r.f.readRegister2
  isBit r.f.writeRegister
  isBit r.f.wordInstr
  isBit r.f.alu
  isBit r.f.add
  isBit r.f.sub
  isBit r.f.memory
  isBit r.f.branch
  isBit r.f.ecall
  isBit r.x.pcDoubleRead
  -- ADD: rv1 + arg2 = cast(res); SUB: arg2 + cast(res) = rv1
  addIf r.f.add ⟨r.x.rv1_0, r.x.rv1_1⟩ ⟨r.x.arg2_0, r.x.arg2_1⟩ ⟨resLo r, resHi r⟩
  addIf r.f.sub ⟨r.x.arg2_0, r.x.arg2_1⟩ ⟨resLo r, resHi r⟩ ⟨r.x.rv1_0, r.x.rv1_1⟩
  -- a word row is a pure CPU32 delegate
  assertZero (r.f.wordInstr * r.f.memory)
  assertZero (r.f.wordInstr * r.f.branch)
  assertZero (r.f.wordInstr * r.f.ecall)
  assertZero (r.f.wordInstr * r.f.writeRegister)
  assertZero (r.f.wordInstr * r.f.readRegister1)
  assertZero (r.f.wordInstr * r.f.readRegister2)
  -- arg2 = MEMORY ? imm : BRANCH ? rv2 : rv2 + imm
  assertZero (r.x.arg2_0 - (r.f.memory * r.f.imm0 + r.f.branch * r.x.rv2_0
    + (1 - r.f.memory - r.f.branch) * (r.x.rv2_0 + r.f.imm0)))
  assertZero (r.x.arg2_1 - (r.f.memory * r.f.imm1 + r.f.branch * r.x.rv2_1
    + (1 - r.f.memory - r.f.branch) * (r.x.rv2_1 + r.f.imm1)))
  -- a register that is not read is zero
  assertZero ((1 - r.f.readRegister1) * r.x.rv1_0)
  assertZero ((1 - r.f.readRegister1) * r.x.rv1_1)
  assertZero ((1 - r.f.readRegister2) * r.x.rv2_0)
  assertZero ((1 - r.f.readRegister2) * r.x.rv2_1)
  -- off MEMORY and BRANCH, rvd = cast(res)
  assertZero ((1 - r.f.memory - r.f.branch) * (r.x.rvd0 - resLo r))
  assertZero ((1 - r.f.memory - r.f.branch) * (r.x.rvd1 - resHi r))
  -- BRANCH: rvd = pc + instruction_length
  addIf r.f.branch ⟨r.f.pc0, r.f.pc1⟩ ⟨r.f.halfLen + r.f.halfLen, 0⟩ ⟨r.x.rvd0, r.x.rvd1⟩
  -- branch_cond = BRANCH·JALR + BRANCH·(1 − JALR)·res[0]; JALR is `mem_flags` under BRANCH
  assertZero (r.x.branchCond
    - (r.f.branch * r.f.memFlags + r.f.branch * (1 - r.f.memFlags) * r.x.res0))
  -- not taken: next_pc = pc + instruction_length
  addIf (1 - r.x.branchCond) ⟨r.f.pc0, r.f.pc1⟩ ⟨r.f.halfLen + r.f.halfLen, 0⟩ ⟨r.x.nextPc0, r.x.nextPc1⟩
  assertZero (r.f.memory * r.f.branch)
  -- off MEMORY and BRANCH, arg2 is rv2 or imm, never their sum
  assertZero ((1 - r.f.memory - r.f.branch) * r.f.readRegister2 * r.f.imm0)
  assertZero ((1 - r.f.memory - r.f.branch) * r.f.readRegister2 * r.f.imm1)
  -- off MEMORY, mem_flags is a bit
  assertZero ((1 - r.f.memory) * r.f.memFlags * (1 - r.f.memFlags))
  -- JAL/JALR: the link is cast(res), four checked halves
  assertZero (r.f.branch * r.f.memFlags * (r.x.rvd0 - resLo r))
  assertZero (r.f.branch * r.f.memFlags * (r.x.rvd1 - resHi r))
  assertZero (r.f.wordInstr * r.f.alu)
  -- DECODE[pc, imm, packed_decode], unless the row is a word delegate
  (DECODE.channel prog).pullUpTo muMax (1 - r.f.wordInstr)
    ⟨r.f.pc0, r.f.pc1, r.f.imm0, r.f.imm1, packed r⟩
  -- ALU[rv1, arg2, alu_flags] -> cast(res)
  Alu.channel.pullUpTo muMax r.f.alu
    ⟨r.x.rv1_0, r.x.rv1_1, r.x.arg2_0, r.x.arg2_1, r.f.aluFlags, resLo r, resHi r⟩
  -- CPU32[timestamp, pc, half_instruction_length]
  Cpu32.channel.pullUpTo muMax r.f.wordInstr
    ⟨slot tsBase r 0, 0, r.f.pc0, r.f.pc1, r.f.halfLen⟩
  -- MEMORY[timestamp, address = cast(res), rv2, mem_flags] -> rvd
  MemoryOp.channel.pullUpTo muMax r.f.memory
    ⟨slot tsBase r 0, 0, resLo r, resHi r, r.x.rv2_0, r.x.rv2_1, r.f.memFlags, r.x.rvd0, r.x.rvd1⟩
  -- BRANCH[next_pc; pc, imm, rv1, JALR]
  Branch.channel.pullUpTo muMax r.x.branchCond
    ⟨r.x.nextPc0, r.x.nextPc1, r.f.pc0, r.f.pc1, r.f.imm0, r.f.imm1, r.x.rv1_0, r.x.rv1_1, r.f.memFlags⟩
  -- range checks, on every row
  areBytes r.f.rs1 r.f.rs2
  areBytes r.f.rd r.f.halfLen
  areBytes r.f.aluFlags r.f.memFlags
  IsHalf.pullUpTo muMax 1 r.x.res0
  IsHalf.pullUpTo muMax 1 r.x.res1
  IsHalf.pullUpTo muMax 1 r.x.res2
  IsHalf.pullUpTo muMax 1 r.x.res3
  -- ECALL[timestamp, rv1]
  Ecall.channel.pullUpTo muMax r.f.ecall ⟨slot tsBase r 0, 0, r.x.rv1_0, r.x.rv1_1⟩
  -- register slots: consume the old token, produce the new one, range-check the step
  Reg.channel.pullUpTo muMax r.f.readRegister1 ⟨r.f.rs1, r.t.prevTs1, ⟨r.x.rv1_0, r.x.rv1_1⟩⟩
  Reg.channel.emitUpTo muMax r.f.readRegister1 ⟨r.f.rs1, slot tsBase r 0, ⟨r.x.rv1_0, r.x.rv1_1⟩⟩
  IsHalf.pullUpTo muMax r.f.readRegister1 (slot tsBase r (-1) - r.t.prevTs1)
  Reg.channel.pullUpTo muMax r.f.readRegister2 ⟨r.f.rs2, r.t.prevTs2, ⟨r.x.rv2_0, r.x.rv2_1⟩⟩
  Reg.channel.emitUpTo muMax r.f.readRegister2 ⟨r.f.rs2, slot tsBase r 1, ⟨r.x.rv2_0, r.x.rv2_1⟩⟩
  IsHalf.pullUpTo muMax r.f.readRegister2 (slot tsBase r 0 - r.t.prevTs2)
  Reg.channel.pullUpTo muMax r.f.writeRegister ⟨r.f.rd, r.t.prevTsD, ⟨r.t.oldRd0, r.t.oldRd1⟩⟩
  Reg.channel.emitUpTo muMax r.f.writeRegister ⟨r.f.rd, slot tsBase r 2, ⟨r.x.rvd0, r.x.rvd1⟩⟩
  IsHalf.pullUpTo muMax r.f.writeRegister (slot tsBase r 1 - r.t.prevTsD)
  -- the pc token (x255): consumed at ts − 3 + 3·pc_double_read, produced at ts + 1
  Reg.channel.pullUpTo muMax 1
    ⟨255, slot tsBase r (-3) + 3 * r.x.pcDoubleRead, ⟨r.f.pc0, r.f.pc1⟩⟩
  Reg.channel.emitUpTo muMax 1 ⟨255, slot tsBase r 1, ⟨r.x.nextPc0, r.x.nextPc1⟩⟩

/-! ## The row on naturals -/

/-- The sixteen decode columns as `DecodeCore.Fields`, in `pack`'s order. -/
def Row.fields (r : Row (F p)) : DecodeCore.Fields :=
  ⟨r.f.readRegister1.val, r.f.readRegister2.val, r.f.writeRegister.val, r.f.wordInstr.val,
    r.f.alu.val, r.f.add.val, r.f.sub.val, r.f.memory.val, r.f.branch.val, r.f.ecall.val,
    r.f.rs1.val, r.f.rs2.val, r.f.rd.val, r.f.halfLen.val, r.f.aluFlags.val, r.f.memFlags.val⟩

/-- `cast(res, DWordWL)` on a row. -/
def Row.resLo (r : Row (F p)) : F p := r.x.res0 + 65536 * r.x.res1
def Row.resHi (r : Row (F p)) : F p := r.x.res2 + 65536 * r.x.res3

def Row.pcVal (r : Row (F p)) : ℕ := dword r.f.pc0 r.f.pc1
def Row.rv1Val (r : Row (F p)) : ℕ := dword r.x.rv1_0 r.x.rv1_1
def Row.arg2Val (r : Row (F p)) : ℕ := dword r.x.arg2_0 r.x.arg2_1
def Row.resVal (r : Row (F p)) : ℕ := dword r.resLo r.resHi
def Row.rvdVal (r : Row (F p)) : ℕ := dword r.x.rvd0 r.x.rvd1
def Row.nextPcVal (r : Row (F p)) : ℕ := dword r.x.nextPc0 r.x.nextPc1

/-- The `packed_decode` expression of a row, read on naturals: with the ten flags bits and the
six fields bytes, nothing wraps and the value is `DecodeCore.pack` of the columns. -/
lemma packed_val {b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 y0 y1 y2 y3 y4 y5 : F p}
    (h0 : IsBool b0) (h1 : IsBool b1) (h2 : IsBool b2) (h3 : IsBool b3) (h4 : IsBool b4)
    (h5 : IsBool b5) (h6 : IsBool b6) (h7 : IsBool b7) (h8 : IsBool b8) (h9 : IsBool b9)
    (k0 : y0.val < 2^8) (k1 : y1.val < 2^8) (k2 : y2.val < 2^8) (k3 : y3.val < 2^8)
    (k4 : y4.val < 2^8) (k5 : y5.val < 2^8) :
    (⟨b0.val, b1.val, b2.val, b3.val, b4.val, b5.val, b6.val, b7.val, b8.val, b9.val,
        y0.val, y1.val, y2.val, y3.val, y4.val, y5.val⟩ : DecodeCore.Fields).WellFormed ∧
    (b0 + 2 * b1 + 4 * b2 + 8 * b3 + 16 * b4 + 32 * b5 + 64 * b6 + 128 * b7 + 256 * b8
        + 512 * b9 + 1024 * y0 + 262144 * y1 + 67108864 * y2 + 17179869184 * y3
        + 4398046511104 * y4 + 1125899906842624 * y5).val
      = DecodeCore.pack ⟨b0.val, b1.val, b2.val, b3.val, b4.val, b5.val, b6.val, b7.val,
          b8.val, b9.val, y0.val, y1.val, y2.val, y3.val, y4.val, y5.val⟩ := by
  have v0 := IsBool.val_lt_two h0
  have v1 := IsBool.val_lt_two h1
  have v2 := IsBool.val_lt_two h2
  have v3 := IsBool.val_lt_two h3
  have v4 := IsBool.val_lt_two h4
  have v5 := IsBool.val_lt_two h5
  have v6 := IsBool.val_lt_two h6
  have v7 := IsBool.val_lt_two h7
  have v8 := IsBool.val_lt_two h8
  have v9 := IsBool.val_lt_two h9
  have wf : (⟨b0.val, b1.val, b2.val, b3.val, b4.val, b5.val, b6.val, b7.val, b8.val, b9.val,
      y0.val, y1.val, y2.val, y3.val, y4.val, y5.val⟩ : DecodeCore.Fields).WellFormed :=
    ⟨fun i hi => by interval_cases i <;> simpa only [DecodeCore.Fields.flag],
      fun i hi => by interval_cases i <;> simpa only [DecodeCore.Fields.byte]⟩
  refine ⟨wf, ?_⟩
  have hlt := DecodeCore.pack_lt wf
  rw [← ZMod.val_natCast_of_lt (lt_trans hlt (by decide : 2 ^ 58 < p))]
  congr 1
  simp only [DecodeCore.pack, DecodeCore.Fields.flag, DecodeCore.Fields.byte]
  push_cast
  simp only [ZMod.natCast_zmod_val]

/-- Sixteen fields that agree flag by flag and byte by byte are equal: `DecodeCore.pack_inj`'s
conclusion, as an equation. -/
lemma fields_eq {f g : DecodeCore.Fields}
    (h : (∀ i < 10, f.flag i = g.flag i) ∧ ∀ i < 6, f.byte i = g.byte i) : f = g := by
  obtain ⟨hf, hb⟩ := h
  cases f; cases g
  have f0 := hf 0 (by norm_num)
  have f1 := hf 1 (by norm_num)
  have f2 := hf 2 (by norm_num)
  have f3 := hf 3 (by norm_num)
  have f4 := hf 4 (by norm_num)
  have f5 := hf 5 (by norm_num)
  have f6 := hf 6 (by norm_num)
  have f7 := hf 7 (by norm_num)
  have f8 := hf 8 (by norm_num)
  have f9 := hf 9 (by norm_num)
  have b0 := hb 0 (by norm_num)
  have b1 := hb 1 (by norm_num)
  have b2 := hb 2 (by norm_num)
  have b3 := hb 3 (by norm_num)
  have b4 := hb 4 (by norm_num)
  have b5 := hb 5 (by norm_num)
  simp only [DecodeCore.Fields.flag] at f0 f1 f2 f3 f4 f5 f6 f7 f8 f9
  simp only [DecodeCore.Fields.byte] at b0 b1 b2 b3 b4 b5
  simp only [DecodeCore.Fields.mk.injEq]
  exact ⟨f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, b0, b1, b2, b3, b4, b5⟩

/-- Two halves that repack to a bit: the low one is the bit and the high one is zero. -/
lemma half_pair_bit {a b : F p} {n : ℕ} (ha : a.val < 2^16) (hb : b.val < 2^16) (hn : n < 2)
    (h : a + 65536 * b = (n : F p)) : IsBool a := by
  have hv : (a + 65536 * b).val = a.val + 65536 * b.val := val_limb (by omega)
  rw [h, val_natCast_of_lt_two_pow_40 (by omega)] at hv
  exact isBool_of_val_lt_two (by omega)

/-- `dst = pc + instruction_length (mod 2⁶⁴)` from its two carry bits, the length being twice
the half length column. -/
lemma pc_len {pc0 pc1 hl d0 d1 : F p} (hp0 : pc0.val < 2^32) (hp1 : pc1.val < 2^32)
    (hhl : hl.val < 2^8) (hd0 : d0.val < 2^32) (hd1 : d1.val < 2^32)
    (hb0 : IsBool ((pc0 + (hl + hl) - d0) * inv32))
    (hb1 : IsBool ((pc1 + (pc0 + (hl + hl) - d0) * inv32 - d1) * inv32)) :
    dword d0 d1 = (dword pc0 pc1 + 2 * hl.val) % 2^64 := by
  have hlen : (hl + hl).val = 2 * hl.val :=
    val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]; ring) (by omega)
  obtain ⟨e0, e1⟩ := Add.carries_lift (r0 := hl + hl) (r1 := 0) hp0 hp1 (by omega)
    (by simp) hd0 hd1 rfl (by ring) hb0 hb1
  rw [hlen] at e0
  rw [ZMod.val_zero] at e1
  have := IsBool.val_lt_two hb1
  simp only [dword]
  omega

/-- A guarded `ADD` holds on the honest sum: nothing to show when the guard is `0`, and the
carries are the bits of the limb-wise addition when it is `1`. -/
lemma add_pair_holds {cond l0 l1 r0 r1 s0 s1 : F p} (hc : IsBool cond)
    (hl0 : l0.val < 2^32) (hl1 : l1.val < 2^32) (hr0 : r0.val < 2^32) (hr1 : r1.val < 2^32)
    (hs0 : s0.val < 2^32) (hs1 : s1.val < 2^32)
    (hs : cond = 1 → (dword l0 l1 + dword r0 r1) % 2^64 = dword s0 s1) :
    cond * ((l0 + r0 - s0) * inv32) * (1 - (l0 + r0 - s0) * inv32) = 0 ∧
    cond * ((l1 + r1 + (l0 + r0 - s0) * inv32 - s1) * inv32)
      * (1 - (l1 + r1 + (l0 + r0 - s0) * inv32 - s1) * inv32) = 0 := by
  rcases hc with h | h
  · simp [h]
  obtain ⟨k0, k1, hk0, hk1, -, -, hc0, hc1⟩ :=
    Add.carries_of_sum hl0 hl1 hr0 hr1 hs0 hs1 (hs h)
  refine ⟨?_, ?_⟩
  · rw [hc0]; rcases (by omega : k0 = 0 ∨ k0 = 1) with rfl | rfl <;> simp
  · rw [hc1]; rcases (by omega : k1 = 0 ∨ k1 = 1) with rfl | rfl <;> simp

/-- The same for `dst = pc + instruction_length`, in the shape the row writes it. -/
lemma pc_len_holds {cond pc0 pc1 hl d0 d1 : F p} (hc : IsBool cond)
    (hp0 : pc0.val < 2^32) (hp1 : pc1.val < 2^32) (hhl : hl.val < 2^8)
    (hd0 : d0.val < 2^32) (hd1 : d1.val < 2^32)
    (hs : cond = 1 → dword d0 d1 = (dword pc0 pc1 + 2 * hl.val) % 2^64) :
    cond * ((pc0 + (hl + hl) - d0) * inv32) * (1 - (pc0 + (hl + hl) - d0) * inv32) = 0 ∧
    cond * ((pc1 + (pc0 + (hl + hl) - d0) * inv32 - d1) * inv32)
      * (1 - (pc1 + (pc0 + (hl + hl) - d0) * inv32 - d1) * inv32) = 0 := by
  have hlen : (hl + hl).val = 2 * hl.val :=
    val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]; ring) (by omega)
  have h := add_pair_holds (r0 := hl + hl) (r1 := 0) hc hp0 hp1 (by omega) (by simp) hd0 hd1
    (fun h1 => by rw [hs h1]; simp only [dword, hlen, ZMod.val_zero]; omega)
  simpa only [add_zero] using h

/-! ## What a row establishes -/

/-- What the decoder guarantees of a branch entry (`DecodeEntry::from_instruction`): a jump
(`JAL`, `JALR`) carries the JALR bit alone in `mem_flags`; a conditional branch carries none
and compares through `ALU` with an `EQ` or `LT` opsel. It is what makes `branch_cond` a bit.
The decoder is not modelled, so this is a hypothesis on the program. -/
def BranchShape (prog : DECODE.Program) : Prop :=
  ∀ e ∈ prog.entries, e.fields.branch = 1 →
    e.fields.memFlags = 1 ∨
    (e.fields.memFlags = 0 ∧ e.fields.alu = 1 ∧
      ((∃ i < 2, e.fields.aluFlags = opselEQ + 64 * i) ∨
       (∃ s < 2, ∃ i < 2, e.fields.aluFlags = opselLT + 32 * s + 64 * i)))

/-- What the decoder guarantees of the registers an entry names. Slot 2 never reads the
`pc`'s register; slot 1 does on `AUIPC` and `JAL` only, so not on a conditional branch, which
also writes no register. A hypothesis on the program, like `BranchShape`. -/
def RegisterShape (prog : DECODE.Program) : Prop :=
  ∀ e ∈ prog.entries,
    (e.fields.readRegister2 = 1 → e.fields.rs2 ≠ 255) ∧
    (e.fields.branch = 1 → e.fields.memFlags = 0 →
      e.fields.writeRegister = 0 ∧ (e.fields.readRegister1 = 1 → e.fields.rs1 ≠ 255))

/-- The two hypotheses on the program. -/
structure Shape (prog : DECODE.Program) : Prop where
  branch : BranchShape prog
  regs : RegisterShape prog

lemma val_255 : (255 : F p).val = 255 := by
  rw [show (255 : F p) = ((255 : ℕ) : F p) by norm_num]
  exact val_natCast_of_lt_two_pow_40 (by norm_num)

/-- What a CPU row establishes. `MEMORY` grants a word and nothing else, `CPU32` and `ECALL`
nothing yet, so the row says nothing about a loaded value, a `*W` result or a call. -/
structure RowSpec (prog : DECODE.Program) (tsBase : F p) (r : Row (F p)) : Prop where
  readRegister1 : IsBool r.f.readRegister1
  readRegister2 : IsBool r.f.readRegister2
  writeRegister : IsBool r.f.writeRegister
  wordInstr : IsBool r.f.wordInstr
  alu : IsBool r.f.alu
  add : IsBool r.f.add
  sub : IsBool r.f.sub
  memory : IsBool r.f.memory
  branch : IsBool r.f.branch
  ecall : IsBool r.f.ecall
  pcDoubleRead : IsBool r.x.pcDoubleRead
  bytes : r.f.rs1.val < 2^8 ∧ r.f.rs2.val < 2^8 ∧ r.f.rd.val < 2^8 ∧ r.f.halfLen.val < 2^8 ∧
    r.f.aluFlags.val < 2^8 ∧ r.f.memFlags.val < 2^8
  halves : r.x.res0.val < 2^16 ∧ r.x.res1.val < 2^16 ∧ r.x.res2.val < 2^16 ∧
    r.x.res3.val < 2^16
  /-- A word row is a pure delegate. -/
  wordRow : r.f.wordInstr = 1 → r.f.memory = 0 ∧ r.f.branch = 0 ∧ r.f.ecall = 0 ∧
    r.f.writeRegister = 0 ∧ r.f.readRegister1 = 0 ∧ r.f.readRegister2 = 0 ∧ r.f.alu = 0
  memoryBranch : r.f.memory = 0 ∨ r.f.branch = 0
  /-- Any other row runs the program's instruction at its `pc`. -/
  fetched : r.f.wordInstr = 0 → ∃ e ∈ prog.entries,
    r.f.pc0.val = e.pcLo ∧ r.f.pc1.val = e.pcHi ∧ r.f.imm0.val = e.immLo ∧
    r.f.imm1.val = e.immHi ∧ r.fields = e.fields
  unread1 : r.f.readRegister1 = 0 → r.x.rv1_0 = 0 ∧ r.x.rv1_1 = 0
  unread2 : r.f.readRegister2 = 0 → r.x.rv2_0 = 0 ∧ r.x.rv2_1 = 0
  /-- What a slot reads is two words: `REG` says so of every token but the `pc`'s. Slot 1
  reads the `pc` on `AUIPC` and `JAL`; that it then holds the row's `pc` is a fact about the
  chain, not about the row. -/
  rv1Words : (r.f.readRegister1 = 1 → r.f.rs1 ≠ 255) →
    r.x.rv1_0.val < 2^32 ∧ r.x.rv1_1.val < 2^32
  rv2Words : r.x.rv2_0.val < 2^32 ∧ r.x.rv2_1.val < 2^32
  rvdWords : r.f.writeRegister = 1 → r.x.rvd0.val < 2^32 ∧ r.x.rvd1.val < 2^32
  arg2Memory : r.f.memory = 1 → r.x.arg2_0 = r.f.imm0 ∧ r.x.arg2_1 = r.f.imm1
  arg2Branch : r.f.branch = 1 → r.x.arg2_0 = r.x.rv2_0 ∧ r.x.arg2_1 = r.x.rv2_1
  arg2Register : r.f.memory = 0 → r.f.readRegister2 = 1 →
    r.x.arg2_0 = r.x.rv2_0 ∧ r.x.arg2_1 = r.x.rv2_1
  arg2Immediate : r.f.memory = 0 → r.f.branch = 0 → r.f.readRegister2 = 0 →
    r.x.arg2_0 = r.f.imm0 ∧ r.x.arg2_1 = r.f.imm1
  addResult : r.f.add = 1 → r.f.wordInstr = 0 → r.x.rv1_0.val < 2^32 → r.x.rv1_1.val < 2^32 →
    r.resVal = (r.rv1Val + r.arg2Val) % 2^64
  subResult : r.f.sub = 1 → r.f.wordInstr = 0 → r.x.rv1_0.val < 2^32 → r.x.rv1_1.val < 2^32 →
    (r.arg2Val + r.resVal) % 2^64 = r.rv1Val
  aluResult : r.f.alu = 1 → Alu.Guarantees
    ⟨r.x.rv1_0, r.x.rv1_1, r.x.arg2_0, r.x.arg2_1, r.f.aluFlags, r.resLo, r.resHi⟩
  rvd : r.f.memory = 0 → r.f.branch = 0 → r.x.rvd0 = r.resLo ∧ r.x.rvd1 = r.resHi
  /-- Off `MEMORY`, `mem_flags` is the `JALR` bit. -/
  jalr : r.f.memory = 0 → IsBool r.f.memFlags
  /-- `JAL`/`JALR`: the link is `cast(res)` and it is the address after the instruction. -/
  link : r.f.branch = 1 → r.f.memFlags = 1 → r.x.rvd0 = r.resLo ∧ r.x.rvd1 = r.resHi ∧
    r.rvdVal = (r.pcVal + 2 * r.f.halfLen.val) % 2^64
  branchCond : IsBool r.x.branchCond
  notBranch : r.f.branch = 0 → r.x.branchCond = 0
  jump : r.f.branch = 1 → r.f.memFlags = 1 → r.x.branchCond = 1
  conditional : r.f.branch = 1 → r.f.memFlags = 0 → r.x.branchCond = r.x.res0
  /-- Taken: `next_pc` is the BRANCH chip's target. -/
  taken : r.x.branchCond = 1 → Branch.Guarantees
    ⟨r.x.nextPc0, r.x.nextPc1, r.f.pc0, r.f.pc1, r.f.imm0, r.f.imm1, r.x.rv1_0, r.x.rv1_1,
      r.f.memFlags⟩
  /-- Not taken: `next_pc` follows the instruction. Its words are held by the carry pair
  alone, so their range is a premise; the `pc` token is where it comes from. -/
  fallthrough : r.x.branchCond = 0 → r.f.pc0.val < 2^32 → r.f.pc1.val < 2^32 →
    r.x.nextPc0.val < 2^32 → r.x.nextPc1.val < 2^32 →
    r.nextPcVal = (r.pcVal + 2 * r.f.halfLen.val) % 2^64
  /-- Each register slot's step, less one, is a halfword: the token it consumes is older than
  the one it produces (`Buses/RegChain.lean`). -/
  step1 : r.f.readRegister1 = 1 → (r.f.timestamp + (tsBase - 1) - r.t.prevTs1).val < 2^16
  step2 : r.f.readRegister2 = 1 → (r.f.timestamp + tsBase - r.t.prevTs2).val < 2^16
  stepD : r.f.writeRegister = 1 → (r.f.timestamp + (tsBase + 1) - r.t.prevTsD).val < 2^16

-- Without the precomputed instance the proofs below elaborate with metavariables and time out.
@[reducible]
instance elaborated (prog : DECODE.Program) (tsBase : F p) :
    ElaboratedCircuit (F p) Row unit (main prog tsBase) := by elaborate_circuit

/-- The channels a CPU row leaves to its ensemble: every bus it pulls with a flag or pushes on.
`ARE_BYTES` is not one of them; its three pulls have multiplicity `1`. -/
def requirements (prog : DECODE.Program) : List (RawChannel (F p)) :=
  [(DECODE.channel prog).counted muMax, Alu.channelC, Cpu32.channelC, MemoryOp.channelC,
    Branch.channelC, IsHalfC, Ecall.channelC, Reg.channelC]

theorem requirementsChannelsLawful (prog : DECODE.Program) (tsBase : F p) :
    ∀ (input : Var Row (F p)) (offset : ℕ),
      ((main prog tsBase input).operations offset).RequirementsChannelsLawful
        (elaborated prog tsBase).channelsWithGuarantees (requirements prog) := by
  intro input offset
  obtain ⟨⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩,
    ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩, ⟨_, _, _, _, _⟩⟩ := input
  apply DVRM.requirementsChannelsLawful_of_cover
  · simp only [circuit_norm, main]
  · simp only [circuit_norm, main, requirements]
    intro channel h
    tauto
  · intro env _
    simp only [circuit_norm, main, List.not_mem_nil]
    intro i hi
    repeat' rcases hi with rfl | hi
    all_goals intro hne
    all_goals try (revert hne; simp only [circuit_norm, requirements, Alu.channelC,
      Cpu32.channelC, MemoryOp.channelC, Branch.channelC, IsHalfC, Ecall.channelC, Reg.channelC,
      Alu.channel, Branch.channel, Reg.channel, Cpu32.channel, MemoryOp.channel, Ecall.channel,
      DECODE.channel, Bitwise.IsHalf, StaticLookupChannel.toChannel])

set_option maxHeartbeats 1000000 in
theorem soundness (prog : DECODE.Program) (hprog : Shape prog) (tsBase : F p) :
    GeneralFormalCircuit.Soundness (F p) (Input := Row) (Output := unit) (main prog tsBase)
      (fun _ _ => True) (fun r _ _ => RowSpec prog tsBase r) := by
  circuit_proof_start [main, areBytes, isBit, addIf, isBitIf, Add.carry0, Add.carry1,
    resLo, resHi, packed, slot, Alu.channel, Branch.channel, Reg.channel,
    Reg.Guarantees, Reg.pcReg, Cpu32.channel, MemoryOp.channel, MemoryOp.Guarantees,
    Ecall.channel, DECODE.channel, DECODE.table, Bitwise.isHalfTable, Bitwise.areBytesTable]
  clear h_input
  obtain ⟨c_rr1, c_rr2, c_wr, c_w, c_alu, c_add, c_sub, c_mem, c_br, c_ec, c_pdr,
    c_add0, c_add1, c_sub0, c_sub1, c_wm, c_wb, c_we, c_ww, c_wr1, c_wr2, c_arg0, c_arg1,
    c_u10, c_u11, c_u20, c_u21, c_rvd0, c_rvd1, c_lk0, c_lk1, c_bc, c_np0, c_np1, c_mb,
    c_ex0, c_ex1, c_mf, c_l0, c_l1, c_wa, g_dec, g_alu, g_mem, g_br, ⟨b_rs1, b_rs2⟩,
    ⟨b_rd, b_hl⟩, ⟨b_af, b_mf⟩, g_r0, g_r1, g_r2, g_r3, g_p1, g_s1, g_p2, g_s2, g_pD, g_sd⟩ :=
    h_holds
  -- the eleven flags
  have hrr1 := mul_one_sub_eq_zero_iff.mp c_rr1
  have hrr2 := mul_one_sub_eq_zero_iff.mp c_rr2
  have hwr := mul_one_sub_eq_zero_iff.mp c_wr
  have hw := mul_one_sub_eq_zero_iff.mp c_w
  have halu := mul_one_sub_eq_zero_iff.mp c_alu
  have hadd := mul_one_sub_eq_zero_iff.mp c_add
  have hsub := mul_one_sub_eq_zero_iff.mp c_sub
  have hmem := mul_one_sub_eq_zero_iff.mp c_mem
  have hbr := mul_one_sub_eq_zero_iff.mp c_br
  have hec := mul_one_sub_eq_zero_iff.mp c_ec
  have hpdr := mul_one_sub_eq_zero_iff.mp c_pdr
  -- the four halves of `res`, and its two words
  have r0 := g_r0 countUpTo_one
  have r1 := g_r1 countUpTo_one
  have r2 := g_r2 countUpTo_one
  have r3 := g_r3 countUpTo_one
  have vlo : (input_x_res0 + 65536 * input_x_res1).val
      = input_x_res0.val + 65536 * input_x_res1.val := val_limb (by omega)
  have vhi : (input_x_res2 + 65536 * input_x_res3).val
      = input_x_res2.val + 65536 * input_x_res3.val := val_limb (by omega)
  -- a word row sends nothing but its delegation
  have hword : input_f_wordInstr = 1 → input_f_memory = 0 ∧ input_f_branch = 0 ∧
      input_f_ecall = 0 ∧ input_f_writeRegister = 0 ∧ input_f_readRegister1 = 0 ∧
      input_f_readRegister2 = 0 ∧ input_f_alu = 0 := by
    intro h
    rw [h, one_mul] at c_wm c_wb c_we c_ww c_wr1 c_wr2 c_wa
    exact ⟨c_wm, c_wb, c_we, c_ww, c_wr1, c_wr2, c_wa⟩
  have hw_of_branch : input_f_branch = 1 → input_f_wordInstr = 0 := by
    intro h; rw [h, mul_one] at c_wb; exact c_wb
  -- DECODE: the row's columns are the program's entry at `pc`
  have hfetch : input_f_wordInstr = 0 → ∃ e ∈ prog.entries,
      input_f_pc0.val = e.pcLo ∧ input_f_pc1.val = e.pcHi ∧ input_f_imm0.val = e.immLo ∧
      input_f_imm1.val = e.immHi ∧
      (⟨input_f_readRegister1.val, input_f_readRegister2.val, input_f_writeRegister.val,
        input_f_wordInstr.val, input_f_alu.val, input_f_add.val, input_f_sub.val,
        input_f_memory.val, input_f_branch.val, input_f_ecall.val, input_f_rs1.val,
        input_f_rs2.val, input_f_rd.val, input_f_halfLen.val, input_f_aluFlags.val,
        input_f_memFlags.val⟩ : DecodeCore.Fields) = e.fields := by
    intro h
    obtain ⟨e, he, e0, e1, e2, e3, ep⟩ := g_dec (by rw [h, sub_zero]; exact countUpTo_one)
    obtain ⟨wf, hv⟩ := packed_val hrr1 hrr2 hwr hw halu hadd hsub hmem hbr hec
      b_rs1 b_rs2 b_rd b_hl b_af b_mf
    exact ⟨e, he, e0, e1, e2, e3,
      fields_eq (DecodeCore.pack_inj wf (prog.wellFormed e he).fieldsWf (hv.symm.trans ep))⟩
  have himm : input_f_wordInstr = 0 → input_f_imm0.val < 2^32 ∧ input_f_imm1.val < 2^32 := by
    intro h
    obtain ⟨e, he, -, -, e2, e3, -⟩ := hfetch h
    have wf := prog.wellFormed e he
    exact ⟨e2 ▸ wf.immLoLt, e3 ▸ wf.immHiLt⟩
  have hpc : input_f_wordInstr = 0 → input_f_pc0.val < 2^32 ∧ input_f_pc1.val < 2^32 := by
    intro h
    obtain ⟨e, he, e0, e1, -, -, -⟩ := hfetch h
    have wf := prog.wellFormed e he
    exact ⟨e0 ▸ wf.pcLoLt, e1 ▸ wf.pcHiLt⟩
  -- registers that are not read are zero
  have hu1 : input_f_readRegister1 = 0 → input_x_rv1_0 = 0 ∧ input_x_rv1_1 = 0 := by
    intro h; rw [h, sub_zero, one_mul] at c_u10 c_u11; exact ⟨c_u10, c_u11⟩
  have hu2 : input_f_readRegister2 = 0 → input_x_rv2_0 = 0 ∧ input_x_rv2_1 = 0 := by
    intro h; rw [h, sub_zero, one_mul] at c_u20 c_u21; exact ⟨c_u20, c_u21⟩
  -- what a slot reads is two words: `REG` says so of every token but the `pc`'s
  have hw_of : ∀ {x : F p}, x = 1 → (input_f_wordInstr = 1 → x = 0) → input_f_wordInstr = 0 := by
    intro x hx h
    rcases hw with h0 | h1
    · exact h0
    · rw [h h1] at hx; exact absurd hx zero_ne_one
  have a2 : input_x_rv2_0.val < 2^32 ∧ input_x_rv2_1.val < 2^32 := by
    rcases hrr2 with h | h
    · obtain ⟨z0, z1⟩ := hu2 h; rw [z0, z1]; simp
    · obtain ⟨e, he, -, -, -, -, ef⟩ := hfetch (hw_of h fun h1 => (hword h1).2.2.2.2.2.1)
      refine g_p2 (countUpTo_of_eq_one h) fun h255 => ?_
      refine (hprog.regs e he).1 (by rw [← ef]; simp [h, val_one_eq]) ?_
      rw [← ef]; simp only [h255, val_255]
  obtain ⟨a20, a21⟩ := a2
  have a1 : (input_f_readRegister1 = 1 → input_f_rs1 ≠ 255) →
      input_x_rv1_0.val < 2^32 ∧ input_x_rv1_1.val < 2^32 := by
    intro hne
    rcases hrr1 with h | h
    · obtain ⟨z0, z1⟩ := hu1 h; rw [z0, z1]; simp
    · exact g_p1 (countUpTo_of_eq_one h) (hne h)
  -- `arg2`, case by case
  have e_arg0 := sub_eq_zero.mp c_arg0
  have e_arg1 := sub_eq_zero.mp c_arg1
  have hmb := mul_eq_zero.mp c_mb
  have hargM : input_f_memory = 1 →
      input_x_arg2_0 = input_f_imm0 ∧ input_x_arg2_1 = input_f_imm1 := by
    intro h
    have hb : input_f_branch = 0 := by rw [h, one_mul] at c_mb; exact c_mb
    exact ⟨by rw [e_arg0, h, hb]; ring, by rw [e_arg1, h, hb]; ring⟩
  have hargB : input_f_branch = 1 →
      input_x_arg2_0 = input_x_rv2_0 ∧ input_x_arg2_1 = input_x_rv2_1 := by
    intro h
    have hm : input_f_memory = 0 := by rw [h, mul_one] at c_mb; exact c_mb
    exact ⟨by rw [e_arg0, h, hm]; ring, by rw [e_arg1, h, hm]; ring⟩
  have hargR : input_f_memory = 0 → input_f_readRegister2 = 1 →
      input_x_arg2_0 = input_x_rv2_0 ∧ input_x_arg2_1 = input_x_rv2_1 := by
    intro hm h
    rcases hbr with hb | hb
    · rw [hm, hb, h] at c_ex0 c_ex1
      have i0 : input_f_imm0 = 0 := by linear_combination c_ex0
      have i1 : input_f_imm1 = 0 := by linear_combination c_ex1
      exact ⟨by rw [e_arg0, hm, hb, i0]; ring, by rw [e_arg1, hm, hb, i1]; ring⟩
    · exact hargB hb
  have hargI : input_f_memory = 0 → input_f_branch = 0 → input_f_readRegister2 = 0 →
      input_x_arg2_0 = input_f_imm0 ∧ input_x_arg2_1 = input_f_imm1 := by
    intro hm hb h
    obtain ⟨z0, z1⟩ := hu2 h
    exact ⟨by rw [e_arg0, hm, hb, z0]; ring, by rw [e_arg1, hm, hb, z1]; ring⟩
  have harg : input_f_wordInstr = 0 → input_x_arg2_0.val < 2^32 ∧ input_x_arg2_1.val < 2^32 := by
    intro h
    obtain ⟨i0, i1⟩ := himm h
    rcases hmem with hm | hm
    · rcases hrr2 with h2 | h2
      · rcases hbr with hb | hb
        · obtain ⟨q0, q1⟩ := hargI hm hb h2; rw [q0, q1]; exact ⟨i0, i1⟩
        · obtain ⟨q0, q1⟩ := hargB hb; rw [q0, q1]; exact ⟨a20, a21⟩
      · obtain ⟨q0, q1⟩ := hargR hm h2; rw [q0, q1]; exact ⟨a20, a21⟩
    · obtain ⟨q0, q1⟩ := hargM hm; rw [q0, q1]; exact ⟨i0, i1⟩
  -- `branch_cond` is a bit: a jump takes it from the JALR bit, a conditional branch from
  -- the `EQ`/`LT` answer of `ALU`, which the decoder's shape puts on the row
  have e_bc := sub_eq_zero.mp c_bc
  have hnb : input_f_branch = 0 → input_x_branchCond = 0 := by
    intro h; rw [e_bc, h]; ring
  have hjump : input_f_branch = 1 → input_f_memFlags = 1 → input_x_branchCond = 1 := by
    intro h hj; rw [e_bc, h, hj]; ring
  have hcond : input_f_branch = 1 → input_f_memFlags = 0 → input_x_branchCond = input_x_res0 := by
    intro h hj; rw [e_bc, h, hj]; ring
  have hbc : IsBool input_x_branchCond := by
    rcases hbr with hb | hb
    · exact .inl (hnb hb)
    obtain ⟨e, he, -, -, -, -, ef⟩ := hfetch (hw_of_branch hb)
    have fb : e.fields.branch = 1 := by rw [← ef]; simp [hb, val_one_eq]
    have fmf : e.fields.memFlags = input_f_memFlags.val := by rw [← ef]
    have fal : e.fields.alu = input_f_alu.val := by rw [← ef]
    have faf : e.fields.aluFlags = input_f_aluFlags.val := by rw [← ef]
    rcases hprog.branch e he fb with hj | ⟨hj, ha, hop⟩
    · exact .inr (hjump hb (by rw [fmf] at hj; exact (eq_natCast_of_val hj).trans (by simp)))
    obtain ⟨a10, a11⟩ := a1 fun h1 h255 =>
      ((hprog.regs e he).2 fb hj).2 (by rw [← ef]; simp [h1, val_one_eq])
        (by rw [← ef]; simp only [h255, val_255])
    have hmf0 : input_f_memFlags = 0 := by
      rw [fmf] at hj; exact (eq_natCast_of_val hj).trans (by simp)
    have ha1 : input_f_alu = 1 := by
      rw [fal] at ha; exact (eq_natCast_of_val ha).trans (by simp)
    rw [hcond hb hmf0]
    have g := g_alu (countUpTo_of_eq_one ha1)
    obtain ⟨q0, q1⟩ := hargB hb
    rcases hop with ⟨i, hi, hf⟩ | ⟨s, hs, i, hi, hf⟩
    · obtain ⟨-, hout⟩ := g.eq hi (by rw [← faf]; exact hf) a10 a11 (q0 ▸ a20) (q1 ▸ a21)
      exact half_pair_bit r0 r1 (by unfold Alu.eqBit; split_ifs <;> omega) hout
    · obtain ⟨-, hout⟩ := g.lt hs hi (by rw [← faf]; exact hf) a10 (q0 ▸ a20)
      exact half_pair_bit r0 r1 (by unfold Alu.ltBit; split_ifs <;> omega) hout
  -- ADD: rv1 + arg2 = cast(res); SUB: arg2 + cast(res) = rv1
  have haddR : input_f_add = 1 → input_f_wordInstr = 0 →
      input_x_rv1_0.val < 2^32 → input_x_rv1_1.val < 2^32 →
      dword (input_x_res0 + 65536 * input_x_res1) (input_x_res2 + 65536 * input_x_res3)
        = (dword input_x_rv1_0 input_x_rv1_1 + dword input_x_arg2_0 input_x_arg2_1) % 2^64 := by
    intro h hw0 a10 a11
    obtain ⟨q0, q1⟩ := harg hw0
    rw [h, one_mul] at c_add0 c_add1
    obtain ⟨e0, e1⟩ := Add.carries_lift a10 a11 q0 q1 (by rw [vlo]; omega) (by rw [vhi]; omega)
      rfl rfl (mul_one_sub_eq_zero_iff.mp c_add0) (mul_one_sub_eq_zero_iff.mp c_add1)
    have := IsBool.val_lt_two (mul_one_sub_eq_zero_iff.mp c_add1)
    simp only [dword]
    omega
  have hsubR : input_f_sub = 1 → input_f_wordInstr = 0 →
      input_x_rv1_0.val < 2^32 → input_x_rv1_1.val < 2^32 →
      (dword input_x_arg2_0 input_x_arg2_1
          + dword (input_x_res0 + 65536 * input_x_res1) (input_x_res2 + 65536 * input_x_res3))
        % 2^64 = dword input_x_rv1_0 input_x_rv1_1 := by
    intro h hw0 a10 a11
    obtain ⟨q0, q1⟩ := harg hw0
    rw [h, one_mul] at c_sub0 c_sub1
    obtain ⟨e0, e1⟩ := Add.carries_lift q0 q1 (by rw [vlo]; omega) (by rw [vhi]; omega) a10 a11
      rfl rfl (mul_one_sub_eq_zero_iff.mp c_sub0) (mul_one_sub_eq_zero_iff.mp c_sub1)
    have := IsBool.val_lt_two (mul_one_sub_eq_zero_iff.mp c_sub1)
    simp only [dword]
    omega
  have hrvd : input_f_memory = 0 → input_f_branch = 0 →
      input_x_rvd0 = input_x_res0 + 65536 * input_x_res1 ∧
      input_x_rvd1 = input_x_res2 + 65536 * input_x_res3 := by
    intro hm hb
    rw [hm, hb] at c_rvd0 c_rvd1
    exact ⟨by linear_combination c_rvd0, by linear_combination c_rvd1⟩
  have hjalr : input_f_memory = 0 → IsBool input_f_memFlags := by
    intro hm
    rw [hm] at c_mf
    exact mul_one_sub_eq_zero_iff.mp (by linear_combination c_mf)
  have hlink : input_f_branch = 1 → input_f_memFlags = 1 →
      input_x_rvd0 = input_x_res0 + 65536 * input_x_res1 ∧
      input_x_rvd1 = input_x_res2 + 65536 * input_x_res3 ∧
      dword input_x_rvd0 input_x_rvd1
        = (dword input_f_pc0 input_f_pc1 + 2 * input_f_halfLen.val) % 2^64 := by
    intro hb hj
    rw [hb, hj] at c_l0 c_l1
    have l0 : input_x_rvd0 = input_x_res0 + 65536 * input_x_res1 := by linear_combination c_l0
    have l1 : input_x_rvd1 = input_x_res2 + 65536 * input_x_res3 := by linear_combination c_l1
    obtain ⟨p0, p1⟩ := hpc (hw_of_branch hb)
    rw [hb, one_mul] at c_lk0 c_lk1
    exact ⟨l0, l1, pc_len p0 p1 b_hl (by rw [l0, vlo]; omega) (by rw [l1, vhi]; omega)
      (mul_one_sub_eq_zero_iff.mp c_lk0) (mul_one_sub_eq_zero_iff.mp c_lk1)⟩
  -- what the row writes is two words: checked halves, or `MEMORY`'s answer
  have hrvdW : input_f_writeRegister = 1 →
      input_x_rvd0.val < 2^32 ∧ input_x_rvd1.val < 2^32 := by
    intro hwr1
    have hres : ∀ {x y : F p}, x = input_x_res0 + 65536 * input_x_res1 →
        y = input_x_res2 + 65536 * input_x_res3 → x.val < 2^32 ∧ y.val < 2^32 := by
      intro x y hx hy; rw [hx, hy, vlo, vhi]; omega
    rcases hmem with hm | hm
    · rcases hbr with hb | hb
      · exact hres (hrvd hm hb).1 (hrvd hm hb).2
      · rcases hjalr hm with hj | hj
        · obtain ⟨e, he, -, -, -, -, ef⟩ := hfetch (hw_of_branch hb)
          have h0 := ((hprog.regs e he).2 (by rw [← ef]; simp [hb, val_one_eq])
            (by rw [← ef]; simp [hj])).1
          rw [← ef] at h0
          simp [hwr1, val_one_eq] at h0
        · exact hres (hlink hb hj).1 (hlink hb hj).2.1
    · exact g_mem (countUpTo_of_eq_one hm)
  have hfall : input_x_branchCond = 0 → input_f_pc0.val < 2^32 → input_f_pc1.val < 2^32 →
      input_x_nextPc0.val < 2^32 → input_x_nextPc1.val < 2^32 →
      dword input_x_nextPc0 input_x_nextPc1
        = (dword input_f_pc0 input_f_pc1 + 2 * input_f_halfLen.val) % 2^64 := by
    intro h p0 p1 n0 n1
    rw [h, sub_zero, one_mul] at c_np0 c_np1
    exact pc_len p0 p1 b_hl n0 n1 (mul_one_sub_eq_zero_iff.mp c_np0)
      (mul_one_sub_eq_zero_iff.mp c_np1)
  -- every multiplicity is a bit or `1`
  have hnw : 1 - input_f_wordInstr = 0 ∨ CountUpTo muMax (1 - input_f_wordInstr) := by
    rcases hw with h | h
    · exact .inr (by rw [h, sub_zero]; exact countUpTo_one)
    · exact .inl (by rw [h]; ring)
  exact ⟨{
    readRegister1 := hrr1, readRegister2 := hrr2, writeRegister := hwr, wordInstr := hw,
    alu := halu, add := hadd, sub := hsub, memory := hmem, branch := hbr, ecall := hec,
    pcDoubleRead := hpdr,
    bytes := ⟨b_rs1, b_rs2, b_rd, b_hl, b_af, b_mf⟩,
    halves := ⟨r0, r1, r2, r3⟩,
    wordRow := hword, memoryBranch := hmb, fetched := hfetch, unread1 := hu1, unread2 := hu2,
    rv1Words := a1, rv2Words := ⟨a20, a21⟩, rvdWords := hrvdW,
    arg2Memory := hargM, arg2Branch := hargB, arg2Register := hargR, arg2Immediate := hargI,
    addResult := haddR, subResult := hsubR,
    aluResult := fun h => g_alu (countUpTo_of_eq_one h),
    rvd := hrvd, jalr := hjalr, link := hlink,
    branchCond := hbc, notBranch := hnb, jump := hjump, conditional := hcond,
    taken := fun h => g_br (countUpTo_of_eq_one h),
    fallthrough := hfall,
    step1 := fun h => g_s1 (countUpTo_of_eq_one h),
    step2 := fun h => g_s2 (countUpTo_of_eq_one h),
    stepD := fun h => g_sd (countUpTo_of_eq_one h) },
    hnw, eq_zero_or_countUpTo halu, eq_zero_or_countUpTo hw, eq_zero_or_countUpTo hmem,
    eq_zero_or_countUpTo hbc, countUpTo_one, countUpTo_one, countUpTo_one, countUpTo_one,
    eq_zero_or_countUpTo hec, eq_zero_or_countUpTo hrr1,
    fun h0 => g_p1 (countUpTo_of_eq_one (hrr1.resolve_left h0)),
    eq_zero_or_countUpTo hrr1, eq_zero_or_countUpTo hrr2,
    fun _ _ => ⟨a20, a21⟩,
    eq_zero_or_countUpTo hrr2, eq_zero_or_countUpTo hwr,
    fun h0 _ => hrvdW (hwr.resolve_left h0),
    eq_zero_or_countUpTo hwr, countUpTo_one⟩

/-- The honest prover's row, as `fill_cpu_rows` writes it for a program entry at `pc`, with
the answers `DECODE`, `ALU` and `BRANCH` give and the three timestamp steps in range. Padding
rows are inside it: they sit on the program's padding entry with every flag zero. -/
structure Honest (prog : DECODE.Program) (tsBase : F p) (r : Row (F p)) : Prop where
  readRegister1 : IsBool r.f.readRegister1
  readRegister2 : IsBool r.f.readRegister2
  writeRegister : IsBool r.f.writeRegister
  wordInstr : IsBool r.f.wordInstr
  alu : IsBool r.f.alu
  add : IsBool r.f.add
  sub : IsBool r.f.sub
  memory : IsBool r.f.memory
  branch : IsBool r.f.branch
  ecall : IsBool r.f.ecall
  pcDoubleRead : IsBool r.x.pcDoubleRead
  bytes : r.f.rs1.val < 2^8 ∧ r.f.rs2.val < 2^8 ∧ r.f.rd.val < 2^8 ∧ r.f.halfLen.val < 2^8 ∧
    r.f.aluFlags.val < 2^8 ∧ r.f.memFlags.val < 2^8
  halves : r.x.res0.val < 2^16 ∧ r.x.res1.val < 2^16 ∧ r.x.res2.val < 2^16 ∧
    r.x.res3.val < 2^16
  words : r.f.pc0.val < 2^32 ∧ r.f.pc1.val < 2^32 ∧ r.x.rv1_0.val < 2^32 ∧
    r.x.rv1_1.val < 2^32 ∧ r.x.arg2_0.val < 2^32 ∧ r.x.arg2_1.val < 2^32 ∧
    r.x.rvd0.val < 2^32 ∧ r.x.rvd1.val < 2^32 ∧ r.x.nextPc0.val < 2^32 ∧
    r.x.nextPc1.val < 2^32
  /-- The other two values the row takes off `REG`. -/
  regs : r.x.rv2_0.val < 2^32 ∧ r.x.rv2_1.val < 2^32 ∧ r.t.oldRd0.val < 2^32 ∧
    r.t.oldRd1.val < 2^32
  wordRow : r.f.wordInstr = 1 → r.f.memory = 0 ∧ r.f.branch = 0 ∧ r.f.ecall = 0 ∧
    r.f.writeRegister = 0 ∧ r.f.readRegister1 = 0 ∧ r.f.readRegister2 = 0 ∧ r.f.alu = 0
  memoryBranch : r.f.memory = 0 ∨ r.f.branch = 0
  unread1 : r.f.readRegister1 = 0 → r.x.rv1_0 = 0 ∧ r.x.rv1_1 = 0
  unread2 : r.f.readRegister2 = 0 → r.x.rv2_0 = 0 ∧ r.x.rv2_1 = 0
  arg2Memory : r.f.memory = 1 → r.x.arg2_0 = r.f.imm0 ∧ r.x.arg2_1 = r.f.imm1
  arg2Branch : r.f.branch = 1 → r.x.arg2_0 = r.x.rv2_0 ∧ r.x.arg2_1 = r.x.rv2_1
  /-- Off `MEMORY` and `BRANCH`, an instruction that reads `rs2` has no immediate. -/
  arg2Register : r.f.memory = 0 → r.f.branch = 0 → r.f.readRegister2 = 1 →
    r.x.arg2_0 = r.x.rv2_0 ∧ r.x.arg2_1 = r.x.rv2_1 ∧ r.f.imm0 = 0 ∧ r.f.imm1 = 0
  arg2Immediate : r.f.memory = 0 → r.f.branch = 0 → r.f.readRegister2 = 0 →
    r.x.arg2_0 = r.f.imm0 ∧ r.x.arg2_1 = r.f.imm1
  addResult : r.f.add = 1 → r.resVal = (r.rv1Val + r.arg2Val) % 2^64
  subResult : r.f.sub = 1 → (r.arg2Val + r.resVal) % 2^64 = r.rv1Val
  rvd : r.f.memory = 0 → r.f.branch = 0 → r.x.rvd0 = r.resLo ∧ r.x.rvd1 = r.resHi
  jalr : r.f.memory = 0 → IsBool r.f.memFlags
  link : r.f.branch = 1 → r.rvdVal = (r.pcVal + 2 * r.f.halfLen.val) % 2^64 ∧
    (r.f.memFlags = 1 → r.x.rvd0 = r.resLo ∧ r.x.rvd1 = r.resHi)
  branchCond : IsBool r.x.branchCond
  notBranch : r.f.branch = 0 → r.x.branchCond = 0
  jump : r.f.branch = 1 → r.f.memFlags = 1 → r.x.branchCond = 1
  conditional : r.f.branch = 1 → r.f.memFlags = 0 → r.x.branchCond = r.x.res0
  fallthrough : r.x.branchCond = 0 → r.nextPcVal = (r.pcVal + 2 * r.f.halfLen.val) % 2^64
  fetched : r.f.wordInstr = 0 → ∃ e ∈ prog.entries,
    r.f.pc0.val = e.pcLo ∧ r.f.pc1.val = e.pcHi ∧ r.f.imm0.val = e.immLo ∧
    r.f.imm1.val = e.immHi ∧ r.fields = e.fields
  aluAnswer : r.f.alu = 1 → Alu.Guarantees
    ⟨r.x.rv1_0, r.x.rv1_1, r.x.arg2_0, r.x.arg2_1, r.f.aluFlags, r.resLo, r.resHi⟩
  branchAnswer : r.x.branchCond = 1 → Branch.Guarantees
    ⟨r.x.nextPc0, r.x.nextPc1, r.f.pc0, r.f.pc1, r.f.imm0, r.f.imm1, r.x.rv1_0, r.x.rv1_1,
      r.f.memFlags⟩
  /-- Each register slot's step, less one, is a halfword. -/
  step1 : r.f.readRegister1 = 1 → (r.f.timestamp + (tsBase - 1) - r.t.prevTs1).val < 2^16
  step2 : r.f.readRegister2 = 1 → (r.f.timestamp + tsBase - r.t.prevTs2).val < 2^16
  stepD : r.f.writeRegister = 1 → (r.f.timestamp + (tsBase + 1) - r.t.prevTsD).val < 2^16

theorem completeness (prog : DECODE.Program) (tsBase : F p) :
    GeneralFormalCircuit.Completeness (F p) (Input := Row) (Output := unit) (main prog tsBase)
      (fun r _ _ => Honest prog tsBase r) (fun _ _ _ => True) := by
  circuit_proof_start [main, areBytes, isBit, addIf, isBitIf, Add.carry0, Add.carry1,
    resLo, resHi, packed, slot, Alu.channel, Branch.channel, Reg.channel,
    Reg.Guarantees, Reg.pcReg, Cpu32.channel, MemoryOp.channel, MemoryOp.Guarantees,
    Ecall.channel, DECODE.channel, DECODE.table, Bitwise.isHalfTable, Bitwise.areBytesTable]
  clear h_input
  have H := h_assumptions
  have hrr1 : IsBool input_f_readRegister1 := H.readRegister1
  have hrr2 : IsBool input_f_readRegister2 := H.readRegister2
  have hwr : IsBool input_f_writeRegister := H.writeRegister
  have hw : IsBool input_f_wordInstr := H.wordInstr
  have halu : IsBool input_f_alu := H.alu
  have hadd : IsBool input_f_add := H.add
  have hsub : IsBool input_f_sub := H.sub
  have hmem : IsBool input_f_memory := H.memory
  have hbr : IsBool input_f_branch := H.branch
  have hec : IsBool input_f_ecall := H.ecall
  have hpdr : IsBool input_x_pcDoubleRead := H.pcDoubleRead
  have hbc : IsBool input_x_branchCond := H.branchCond
  obtain ⟨b_rs1, b_rs2, b_rd, b_hl, b_af, b_mf⟩ :
      input_f_rs1.val < 2^8 ∧ input_f_rs2.val < 2^8 ∧ input_f_rd.val < 2^8 ∧
      input_f_halfLen.val < 2^8 ∧ input_f_aluFlags.val < 2^8 ∧ input_f_memFlags.val < 2^8 :=
    H.bytes
  obtain ⟨r0, r1, r2, r3⟩ : input_x_res0.val < 2^16 ∧ input_x_res1.val < 2^16 ∧
      input_x_res2.val < 2^16 ∧ input_x_res3.val < 2^16 := H.halves
  obtain ⟨p0, p1, a10, a11, q0, q1, d0, d1, n0, n1⟩ :
      input_f_pc0.val < 2^32 ∧ input_f_pc1.val < 2^32 ∧ input_x_rv1_0.val < 2^32 ∧
      input_x_rv1_1.val < 2^32 ∧ input_x_arg2_0.val < 2^32 ∧ input_x_arg2_1.val < 2^32 ∧
      input_x_rvd0.val < 2^32 ∧ input_x_rvd1.val < 2^32 ∧ input_x_nextPc0.val < 2^32 ∧
      input_x_nextPc1.val < 2^32 := H.words
  have hword : input_f_wordInstr = 1 → input_f_memory = 0 ∧ input_f_branch = 0 ∧
      input_f_ecall = 0 ∧ input_f_writeRegister = 0 ∧ input_f_readRegister1 = 0 ∧
      input_f_readRegister2 = 0 ∧ input_f_alu = 0 := H.wordRow
  have hmb : input_f_memory = 0 ∨ input_f_branch = 0 := H.memoryBranch
  have hu1 : input_f_readRegister1 = 0 → input_x_rv1_0 = 0 ∧ input_x_rv1_1 = 0 := H.unread1
  have hu2 : input_f_readRegister2 = 0 → input_x_rv2_0 = 0 ∧ input_x_rv2_1 = 0 := H.unread2
  have hargM : input_f_memory = 1 →
      input_x_arg2_0 = input_f_imm0 ∧ input_x_arg2_1 = input_f_imm1 := H.arg2Memory
  have hargB : input_f_branch = 1 →
      input_x_arg2_0 = input_x_rv2_0 ∧ input_x_arg2_1 = input_x_rv2_1 := H.arg2Branch
  have hargR : input_f_memory = 0 → input_f_branch = 0 → input_f_readRegister2 = 1 →
      input_x_arg2_0 = input_x_rv2_0 ∧ input_x_arg2_1 = input_x_rv2_1 ∧ input_f_imm0 = 0 ∧
      input_f_imm1 = 0 := H.arg2Register
  have hargI : input_f_memory = 0 → input_f_branch = 0 → input_f_readRegister2 = 0 →
      input_x_arg2_0 = input_f_imm0 ∧ input_x_arg2_1 = input_f_imm1 := H.arg2Immediate
  have vlo : (input_x_res0 + 65536 * input_x_res1).val
      = input_x_res0.val + 65536 * input_x_res1.val := val_limb (by omega)
  have vhi : (input_x_res2 + 65536 * input_x_res3).val
      = input_x_res2.val + 65536 * input_x_res3.val := val_limb (by omega)
  have haddR : input_f_add = 1 →
      (dword input_x_rv1_0 input_x_rv1_1 + dword input_x_arg2_0 input_x_arg2_1) % 2^64
        = dword (input_x_res0 + 65536 * input_x_res1) (input_x_res2 + 65536 * input_x_res3) :=
    fun h => (H.addResult h).symm
  have hsubR : input_f_sub = 1 →
      (dword input_x_arg2_0 input_x_arg2_1
          + dword (input_x_res0 + 65536 * input_x_res1) (input_x_res2 + 65536 * input_x_res3))
        % 2^64 = dword input_x_rv1_0 input_x_rv1_1 := H.subResult
  have hrvd : input_f_memory = 0 → input_f_branch = 0 →
      input_x_rvd0 = input_x_res0 + 65536 * input_x_res1 ∧
      input_x_rvd1 = input_x_res2 + 65536 * input_x_res3 := H.rvd
  have hjalr : input_f_memory = 0 → IsBool input_f_memFlags := H.jalr
  have hlink : input_f_branch = 1 →
      dword input_x_rvd0 input_x_rvd1
        = (dword input_f_pc0 input_f_pc1 + 2 * input_f_halfLen.val) % 2^64 ∧
      (input_f_memFlags = 1 → input_x_rvd0 = input_x_res0 + 65536 * input_x_res1 ∧
        input_x_rvd1 = input_x_res2 + 65536 * input_x_res3) := H.link
  have hnb : input_f_branch = 0 → input_x_branchCond = 0 := H.notBranch
  have hjump : input_f_branch = 1 → input_f_memFlags = 1 → input_x_branchCond = 1 := H.jump
  have hcond : input_f_branch = 1 → input_f_memFlags = 0 → input_x_branchCond = input_x_res0 :=
    H.conditional
  have hfall : input_x_branchCond = 0 →
      dword input_x_nextPc0 input_x_nextPc1
        = (dword input_f_pc0 input_f_pc1 + 2 * input_f_halfLen.val) % 2^64 := H.fallthrough
  have hfetch : input_f_wordInstr = 0 → ∃ e ∈ prog.entries,
      input_f_pc0.val = e.pcLo ∧ input_f_pc1.val = e.pcHi ∧ input_f_imm0.val = e.immLo ∧
      input_f_imm1.val = e.immHi ∧
      (⟨input_f_readRegister1.val, input_f_readRegister2.val, input_f_writeRegister.val,
        input_f_wordInstr.val, input_f_alu.val, input_f_add.val, input_f_sub.val,
        input_f_memory.val, input_f_branch.val, input_f_ecall.val, input_f_rs1.val,
        input_f_rs2.val, input_f_rd.val, input_f_halfLen.val, input_f_aluFlags.val,
        input_f_memFlags.val⟩ : DecodeCore.Fields) = e.fields := H.fetched
  have hmB : input_f_branch = 1 → input_f_memory = 0 := fun h => by
    rcases hmb with h' | h'
    · exact h'
    · rw [h] at h'; exact absurd h' one_ne_zero
  -- the two guarded additions, the two `pc + length` pairs
  obtain ⟨k_add0, k_add1⟩ := add_pair_holds hadd a10 a11 q0 q1 (by rw [vlo]; omega)
    (by rw [vhi]; omega) haddR
  obtain ⟨k_sub0, k_sub1⟩ := add_pair_holds hsub q0 q1 (by rw [vlo]; omega)
    (by rw [vhi]; omega) a10 a11 hsubR
  obtain ⟨k_lk0, k_lk1⟩ := pc_len_holds hbr p0 p1 b_hl d0 d1 (fun h => (hlink h).1)
  have hnbc : IsBool (1 - input_x_branchCond) := by
    rcases hbc with h | h
    · exact .inr (by rw [h]; ring)
    · exact .inl (by rw [h]; ring)
  obtain ⟨k_np0, k_np1⟩ := pc_len_holds hnbc p0 p1 b_hl n0 n1
    (fun h => hfall (by linear_combination -h))
  refine ⟨mul_one_sub_eq_zero_iff.mpr hrr1, mul_one_sub_eq_zero_iff.mpr hrr2,
    mul_one_sub_eq_zero_iff.mpr hwr, mul_one_sub_eq_zero_iff.mpr hw,
    mul_one_sub_eq_zero_iff.mpr halu, mul_one_sub_eq_zero_iff.mpr hadd,
    mul_one_sub_eq_zero_iff.mpr hsub, mul_one_sub_eq_zero_iff.mpr hmem,
    mul_one_sub_eq_zero_iff.mpr hbr, mul_one_sub_eq_zero_iff.mpr hec,
    mul_one_sub_eq_zero_iff.mpr hpdr, k_add0, k_add1, k_sub0, k_sub1,
    ?k_wm, ?k_wb, ?k_we, ?k_ww, ?k_wr1, ?k_wr2, ?k_arg0, ?k_arg1, ?k_u10, ?k_u11, ?k_u20, ?k_u21, ?k_rvd0, ?k_rvd1,
    k_lk0, k_lk1, ?k_bc, k_np0, k_np1, ?k_mb, ?k_ex0, ?k_ex1, ?k_mf, ?k_l0, ?k_l1, ?k_wa, ?k_dec, ?k_alu,
    fun _ => ⟨d0, d1⟩, ?k_br,
    ⟨b_rs1, b_rs2⟩, ⟨b_rd, b_hl⟩, ⟨b_af, b_mf⟩, fun _ => r0, fun _ => r1, fun _ => r2,
    fun _ => r3, fun _ _ => ⟨a10, a11⟩, fun h => H.step1 (eq_one_of_countUpTo hrr1 h),
    fun _ _ => ⟨H.regs.1, H.regs.2.1⟩, fun h => H.step2 (eq_one_of_countUpTo hrr2 h),
    fun _ _ => ⟨H.regs.2.2.1, H.regs.2.2.2⟩, fun h => H.stepD (eq_one_of_countUpTo hwr h)⟩
  -- a word row is a pure delegate
  case k_wm =>
    rcases hw with h | h
    · simp [h]
    · simp [(hword h).1]
  case k_wb =>
    rcases hw with h | h
    · simp [h]
    · simp [(hword h).2.1]
  case k_we =>
    rcases hw with h | h
    · simp [h]
    · simp [(hword h).2.2.1]
  case k_ww =>
    rcases hw with h | h
    · simp [h]
    · simp [(hword h).2.2.2.1]
  case k_wr1 =>
    rcases hw with h | h
    · simp [h]
    · simp [(hword h).2.2.2.2.1]
  case k_wr2 =>
    rcases hw with h | h
    · simp [h]
    · simp [(hword h).2.2.2.2.2.1]
  case k_wa =>
    rcases hw with h | h
    · simp [h]
    · simp [(hword h).2.2.2.2.2.2]
  -- `arg2`
  case k_arg0 =>
    rcases hmem with hm | hm
    · rcases hbr with hb | hb
      · rcases hrr2 with h2 | h2
        · rw [(hargI hm hb h2).1, (hu2 h2).1, hm, hb]; ring
        · obtain ⟨e, -, i, -⟩ := hargR hm hb h2; rw [e, i, hm, hb]; ring
      · rw [(hargB hb).1, hm, hb]; ring
    · have hb : input_f_branch = 0 := by
        rcases hmb with h | h
        · rw [hm] at h; exact absurd h one_ne_zero
        · exact h
      rw [(hargM hm).1, hm, hb]; ring
  case k_arg1 =>
    rcases hmem with hm | hm
    · rcases hbr with hb | hb
      · rcases hrr2 with h2 | h2
        · rw [(hargI hm hb h2).2, (hu2 h2).2, hm, hb]; ring
        · obtain ⟨-, e, -, i⟩ := hargR hm hb h2; rw [e, i, hm, hb]; ring
      · rw [(hargB hb).2, hm, hb]; ring
    · have hb : input_f_branch = 0 := by
        rcases hmb with h | h
        · rw [hm] at h; exact absurd h one_ne_zero
        · exact h
      rw [(hargM hm).2, hm, hb]; ring
  case k_u10 =>
    rcases hrr1 with h | h
    · simp [(hu1 h).1]
    · simp [h]
  case k_u11 =>
    rcases hrr1 with h | h
    · simp [(hu1 h).2]
    · simp [h]
  case k_u20 =>
    rcases hrr2 with h | h
    · simp [(hu2 h).1]
    · simp [h]
  case k_u21 =>
    rcases hrr2 with h | h
    · simp [(hu2 h).2]
    · simp [h]
  case k_rvd0 =>
    rcases hmem with hm | hm
    · rcases hbr with hb | hb
      · rw [(hrvd hm hb).1]; ring
      · rw [hm, hb]; ring
    · rw [hm, (by rcases hmb with h | h
                  · rw [hm] at h; exact absurd h one_ne_zero
                  · exact h : input_f_branch = 0)]; ring
  case k_rvd1 =>
    rcases hmem with hm | hm
    · rcases hbr with hb | hb
      · rw [(hrvd hm hb).2]; ring
      · rw [hm, hb]; ring
    · rw [hm, (by rcases hmb with h | h
                  · rw [hm] at h; exact absurd h one_ne_zero
                  · exact h : input_f_branch = 0)]; ring
  case k_bc =>
    rcases hbr with hb | hb
    · rw [hnb hb, hb]; ring
    · rcases hjalr (hmB hb) with hj | hj
      · rw [hcond hb hj, hb, hj]; ring
      · rw [hjump hb hj, hb, hj]; ring
  case k_mb => rcases hmb with h | h <;> simp [h]
  case k_ex0 =>
    rcases hmem with hm | hm
    · rcases hbr with hb | hb
      · rcases hrr2 with h2 | h2
        · simp [h2]
        · simp [(hargR hm hb h2).2.2.1]
      · rw [hm, hb]; ring
    · rw [hm, (by rcases hmb with h | h
                  · rw [hm] at h; exact absurd h one_ne_zero
                  · exact h : input_f_branch = 0)]; ring
  case k_ex1 =>
    rcases hmem with hm | hm
    · rcases hbr with hb | hb
      · rcases hrr2 with h2 | h2
        · simp [h2]
        · simp [(hargR hm hb h2).2.2.2]
      · rw [hm, hb]; ring
    · rw [hm, (by rcases hmb with h | h
                  · rw [hm] at h; exact absurd h one_ne_zero
                  · exact h : input_f_branch = 0)]; ring
  case k_mf =>
    rcases hmem with hm | hm
    · rw [hm, sub_zero, one_mul]; exact mul_one_sub_eq_zero_iff.mpr (hjalr hm)
    · rw [hm]; ring
  case k_l0 =>
    rcases hbr with hb | hb
    · simp [hb]
    · rcases hjalr (hmB hb) with hj | hj
      · simp [hj]
      · rw [((hlink hb).2 hj).1]; ring
  case k_l1 =>
    rcases hbr with hb | hb
    · simp [hb]
    · rcases hjalr (hmB hb) with hj | hj
      · simp [hj]
      · rw [((hlink hb).2 hj).2]; ring
  -- the three lookups that answer
  case k_dec =>
    intro hc
    have hw0 : input_f_wordInstr = 0 := by
      rcases hw with h | h
      · exact h
      · rw [h, sub_self] at hc; exact absurd hc not_countUpTo_zero
    obtain ⟨e, he, e0, e1, e2, e3, ef⟩ := hfetch hw0
    obtain ⟨-, hv⟩ := packed_val hrr1 hrr2 hwr hw halu hadd hsub hmem hbr hec
      b_rs1 b_rs2 b_rd b_hl b_af b_mf
    exact ⟨e, he, e0, e1, e2, e3, by rw [hv, ef]⟩
  case k_alu => exact fun hc => H.aluAnswer (eq_one_of_countUpTo halu hc)
  case k_br => exact fun hc => H.branchAnswer (eq_one_of_countUpTo hbc hc)

/-- The CPU row of the table whose timestamps start at `tsBase`, for a program whose entries
have the decoder's shape. -/
def circuit (prog : DECODE.Program) (hprog : Shape prog) (tsBase : F p) :
    GeneralFormalCircuit (F p) Row unit where
  name := "CPU"
  main := main prog tsBase
  elaborated := elaborated prog tsBase
  Spec r _ _ := RowSpec prog tsBase r
  channelsWithRequirements := requirements prog
  requirementsChannelsLawful := requirementsChannelsLawful prog tsBase
  soundness := soundness prog hprog tsBase
  ProverAssumptions r _ _ := Honest prog tsBase r
  completeness := completeness prog tsBase

/-! ## The row on the `REG` chain

Each register slot the row uses, and its `pc` token, is a lawful access of
`Buses/TokenChain.lean`: same register, later token. The consumed timestamp's bound is a
premise; it holds because a consumed token is a produced one. -/

section Chain
open TokenChain RegChain

variable {prog : DECODE.Program} {tsBase : F p} {r : Row (F p)}

theorem slot1_lawful (h : RowSpec prog tsBase r) (hr : r.f.readRegister1 = 1)
    (ho : r.t.prevTs1.val < 2^61) :
    Lawful reg clock ⟨⟨r.f.rs1, r.t.prevTs1, ⟨r.x.rv1_0, r.x.rv1_1⟩⟩,
      ⟨r.f.rs1, r.f.timestamp + (tsBase + 0), ⟨r.x.rv1_0, r.x.rv1_1⟩⟩⟩ :=
  lawful_of_step rfl ho (by
    have := h.step1 hr
    rw [show r.f.timestamp + (tsBase + 0) - 1 - r.t.prevTs1
      = r.f.timestamp + (tsBase - 1) - r.t.prevTs1 by ring]
    omega)

theorem slot2_lawful (h : RowSpec prog tsBase r) (hr : r.f.readRegister2 = 1)
    (ho : r.t.prevTs2.val < 2^61) :
    Lawful reg clock ⟨⟨r.f.rs2, r.t.prevTs2, ⟨r.x.rv2_0, r.x.rv2_1⟩⟩,
      ⟨r.f.rs2, r.f.timestamp + (tsBase + 1), ⟨r.x.rv2_0, r.x.rv2_1⟩⟩⟩ :=
  lawful_of_step rfl ho (by
    have := h.step2 hr
    rw [show r.f.timestamp + (tsBase + 1) - 1 - r.t.prevTs2
      = r.f.timestamp + tsBase - r.t.prevTs2 by ring]
    omega)

theorem slotD_lawful (h : RowSpec prog tsBase r) (hr : r.f.writeRegister = 1)
    (ho : r.t.prevTsD.val < 2^61) :
    Lawful reg clock ⟨⟨r.f.rd, r.t.prevTsD, ⟨r.t.oldRd0, r.t.oldRd1⟩⟩,
      ⟨r.f.rd, r.f.timestamp + (tsBase + 2), ⟨r.x.rvd0, r.x.rvd1⟩⟩⟩ :=
  lawful_of_step rfl ho (by
    have := h.stepD hr
    rw [show r.f.timestamp + (tsBase + 2) - 1 - r.t.prevTsD
      = r.f.timestamp + (tsBase + 1) - r.t.prevTsD by ring]
    omega)

/-- The `pc` token: consumed three slots back, or at this row's own slot `0` when the row
also reads the `pc` as `rs1`. -/
theorem pc_lawful (h : RowSpec prog tsBase r)
    (ho : (r.f.timestamp + (tsBase + -3) + 3 * r.x.pcDoubleRead).val < 2^61) :
    Lawful reg clock
      ⟨⟨255, r.f.timestamp + (tsBase + -3) + 3 * r.x.pcDoubleRead, ⟨r.f.pc0, r.f.pc1⟩⟩,
       ⟨255, r.f.timestamp + (tsBase + 1), ⟨r.x.nextPc0, r.x.nextPc1⟩⟩⟩ :=
  lawful_of_step rfl ho (by
    rcases h.pcDoubleRead with hp | hp
    · rw [show r.f.timestamp + (tsBase + 1) - 1
        - (r.f.timestamp + (tsBase + -3) + 3 * r.x.pcDoubleRead) = 3 by rw [hp]; ring,
        val_ofNat 3 (by norm_num)]
      norm_num
    · rw [show r.f.timestamp + (tsBase + 1) - 1
        - (r.f.timestamp + (tsBase + -3) + 3 * r.x.pcDoubleRead) = 0 by rw [hp]; ring,
        ZMod.val_zero]
      norm_num)

/-- The accesses a row makes on `REG`, in the order it writes them: a slot is there when its
flag is set, the `pc` token always. -/
def Row.regAccesses (tsBase : F p) (r : Row (F p)) : List (Access (Reg.Msg (F p))) :=
  (if r.f.readRegister1 = 1 then
      [⟨⟨r.f.rs1, r.t.prevTs1, ⟨r.x.rv1_0, r.x.rv1_1⟩⟩,
        ⟨r.f.rs1, r.f.timestamp + (tsBase + 0), ⟨r.x.rv1_0, r.x.rv1_1⟩⟩⟩] else [])
  ++ (if r.f.readRegister2 = 1 then
      [⟨⟨r.f.rs2, r.t.prevTs2, ⟨r.x.rv2_0, r.x.rv2_1⟩⟩,
        ⟨r.f.rs2, r.f.timestamp + (tsBase + 1), ⟨r.x.rv2_0, r.x.rv2_1⟩⟩⟩] else [])
  ++ (if r.f.writeRegister = 1 then
      [⟨⟨r.f.rd, r.t.prevTsD, ⟨r.t.oldRd0, r.t.oldRd1⟩⟩,
        ⟨r.f.rd, r.f.timestamp + (tsBase + 2), ⟨r.x.rvd0, r.x.rvd1⟩⟩⟩] else [])
  ++ [⟨⟨255, r.f.timestamp + (tsBase + -3) + 3 * r.x.pcDoubleRead, ⟨r.f.pc0, r.f.pc1⟩⟩,
        ⟨255, r.f.timestamp + (tsBase + 1), ⟨r.x.nextPc0, r.x.nextPc1⟩⟩⟩]

/-- Channels with different names are different channels. -/
lemma ne_of_name {a b : RawChannel (F p)} (h : a.name ≠ b.name) : a ≠ b :=
  fun e => h (congrArg RawChannel.name e)

/-- Reads the row's `REG` interactions off `main`: every other bus is filtered out by name. -/
local macro "reg_interactions" : tactic => `(tactic| (
  have n1 : (DECODE.channel prog).counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, DECODE.channel, DECODE.table, Reg.channel,
      StaticLookupChannel.toChannel])
  have n2 : Alu.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Alu.channel, Reg.channel])
  have n3 : Cpu32.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Cpu32.channel, Reg.channel])
  have n4 : MemoryOp.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, MemoryOp.channel, Reg.channel])
  have n5 : Branch.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Branch.channel, Reg.channel])
  have n6 : Bitwise.IsHalf.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Bitwise.IsHalf, Bitwise.isHalfTable, Reg.channel,
      StaticLookupChannel.toChannel])
  have n7 : Ecall.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Ecall.channel, Reg.channel])
  have n8 : (Bitwise.AreBytes : Channel (F p) _).toRaw ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Channel.toRaw, Bitwise.AreBytes,
      Bitwise.areBytesTable, Reg.channel, StaticLookupChannel.toChannel])
  simp only [DECODE.channel, Bitwise.IsHalf, Bitwise.AreBytes,
    StaticLookupChannel.toChannel] at n1 n6 n8
  simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf] at *
  simp only [n1, n2, n3, n4, n5, n6, n7, n8, Reg.channelC, ite_false, ↓reduceIte,
    List.map_cons, List.map_nil, slot]))

variable (prog) (tsBase) in
/-- **A row's `REG` tokens.** With the three slot flags bits, the messages the row pushes are
its accesses' new tokens, the ones it pulls are their old tokens, and every multiplicity is
a bit. This is what sorts the row's interactions for `RegChain.read_sees_last_write`. -/
theorem reg_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (h1 : IsBool (eval env rv : Row (F p)).f.readRegister1)
    (h2 : IsBool (eval env rv : Row (F p)).f.readRegister2)
    (hD : IsBool (eval env rv : Row (F p)).f.writeRegister) :
    let I := ((main prog tsBase rv).operations n).interactionValuesWith Reg.channelC env
    activeMessages I .push = (((eval env rv : Row (F p)).regAccesses tsBase).map (·.new)).map ofMsg ∧
    activeMessages I .pull = (((eval env rv : Row (F p)).regAccesses tsBase).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  obtain ⟨⟨_, _, _, _, _, _, rr1, rr2, wr, _, _, _, _, _, _, _, _, _, _, _, _⟩,
    ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩, ⟨_, _, _, _, _⟩⟩ := rv
  reg_interactions
  simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
    Row.regAccesses]
  rcases h1 with e1 | e1 <;> rcases h2 with e2 | e2 <;> rcases hD with eD | eD <;>
    simp [e1, e2, eD, circuit_norm, explicit_provable_type, IsBool, ofMsg]

/-- Every access of a row is lawful, given that the tokens it consumes are not near `p`. -/
theorem regAccesses_lawful (h : RowSpec prog tsBase r)
    (ho : ∀ a ∈ r.regAccesses tsBase, a.old.ts.val < 2^61) :
    ∀ a ∈ r.regAccesses tsBase, Lawful reg clock a := by
  intro a ha
  have hb := ho a ha
  simp only [Row.regAccesses, List.mem_append, List.mem_singleton] at ha
  rcases ha with ((ha | ha) | ha) | rfl
  · split_ifs at ha with hf
    · rw [List.mem_singleton] at ha; subst ha; exact slot1_lawful h hf hb
    · simp at ha
  · split_ifs at ha with hf
    · rw [List.mem_singleton] at ha; subst ha; exact slot2_lawful h hf hb
    · simp at ha
  · split_ifs at ha with hf
    · rw [List.mem_singleton] at ha; subst ha; exact slotD_lawful h hf hb
    · simp at ha
  · exact pc_lawful h hb

end Chain

/-- The `tsBase` the export is taken at: a second CPU table after one of `2^21` rows. -/
def exportTsBase : ℕ := 4 * 2 ^ 21

/-- The export does not depend on the program: `DECODE`'s message is the row's columns. -/
def exportProgram : DECODE.Program := ⟨[], by simp, by simp⟩

end LambdaVM.CPU
