module

public import LambdaVM.Tables.Bitwise
public import Clean.Air.CountedChannel
public import LambdaVM.Buses.Branch
public import LambdaVM.Mu
public import LambdaVM.Templates.IsBit
public import LambdaVM.Templates.IsByte
public import LambdaVM.Templates.Add
public import Mathlib.Tactic.LinearCombination

@[expose] public section

/-!
# BRANCH (`spec/main` at `eb00ee1f1`, `spec/src/branch.toml`)

One row per `(pc, offset, register, JALR)` jump target. Columns follow
`prover/src/tables/branch.rs`: `pc`, `offset` and `register` as `DWordWL` word pairs, the
`JALR` selector, the target split as three halves and two bytes, the unmasked low byte, and
the multiplicity `μ`.

The chip computes `next_pc = ((JALR ? register : pc) + offset mod 2⁶⁴)` with the least
significant bit cleared. The addition is written **twice**, once per base, each guarded by the
selector, and its carries are virtual: `carry = (…)·2⁻³²`. The repacked sum
`next_pc_unmasked` is virtual too, and it is where the low byte still has its LSB.

The bit is cleared by a `BYTE_ALU[AND, unmasked_low_byte, 254]` lookup, so `next_pc_low[0]`
has **no constraint of its own**: both its value and its byte-ness come from that guarantee.

## Why the vendored spec is not the one this follows

`spec/src/branch.toml` in this repository types `μ` as a `Bit` and guards the check on
`next_pc_low[1]` by `μ`. `spec/main` types `μ` as a `Byte`, adds an unconditional `IS_BYTE[μ]`,
and drops that guard — which is what lets the two checks share one `ARE_BYTES` message, as
`branch.rs` sends them. The older shape is not merely stale: with it a BRANCH row can carry a
negative `ARE_BYTES` weight and cancel another table's `μ` bound, the forgery
`prover/src/tests/branch_carrier_poc.rs` rejects. See `Buses/Branch.lean`.

## The asymmetry that holds the chip up

`ARE_BYTES` fires with multiplicity **1** on every row, so `μ ≤ 255` and
`next_pc_low[1] ≤ 255` hold unconditionally. `BYTE_ALU` and the three `IS_HALF` fire with `μ`,
so the other five columns are bounded only once `μ ≠ 0` turns the pulls into facts. That is
deliberate (`branch.rs:238-242`) and it is what the forgery above attacks.
-/

namespace LambdaVM.BRANCH
open Bitwise (ByteAlu IsHalf)

/-- One BRANCH row, fields in the column order of `branch.rs`. -/
structure Row (F : Type) where
  pc0 : F
  pc1 : F
  offset0 : F
  offset1 : F
  register0 : F
  register1 : F
  jalr : F
  nextPcHigh0 : F
  nextPcHigh1 : F
  nextPcHigh2 : F
  nextPcLow0 : F
  nextPcLow1 : F
  unmaskedLowByte : F
  mu : F
deriving ProvableStruct

/-- The operands as 64-bit values. -/
def Row.pcVal (r : Row (F p)) : ℕ := dword r.pc0 r.pc1
def Row.offsetVal (r : Row (F p)) : ℕ := dword r.offset0 r.offset1
def Row.registerVal (r : Row (F p)) : ℕ := dword r.register0 r.register1

/-- The base the `JALR` selector picks. -/
def Row.baseVal (r : Row (F p)) : ℕ := if r.jalr.val = 1 then r.registerVal else r.pcVal

/-- The target, repacked from the three halves and the two bytes exactly as the `BRANCH`
message carries it. -/
def Row.nextPcLoVal (r : Row (F p)) : ℕ :=
  r.nextPcLow0.val + 2^8 * r.nextPcLow1.val + 2^16 * r.nextPcHigh0.val
def Row.nextPcHiVal (r : Row (F p)) : ℕ := r.nextPcHigh1.val + 2^16 * r.nextPcHigh2.val
def Row.nextPcVal (r : Row (F p)) : ℕ := r.nextPcLoVal + 2^32 * r.nextPcHiVal

/-- Clearing the least significant bit of a byte, as the `BYTE_ALU[AND, ·, 254]` lookup does
it and as `branchResult` says it. 256 cases, the way `ShiftCore.and48` and `and16` settle the
same shape. -/
theorem and254 {x : ℕ} (hx : x < 256) : x &&& 254 = x / 2 * 2 := by
  interval_cases x <;> decide

/-- The three `opsel` values do not collide in the field, so a `BYTE_ALU` answer to an `AND`
query cannot be the `OR` or `XOR` branch of the table's disjunction. The same fact
`Bytewise.opsel_val_of_eq` rests on, in the form this chip needs. -/
theorem opsel_collision {a b : ℕ} (ha : a < 2^40) (hb : b < 2^40) (hne : a ≠ b)
    (h : ((a : ℕ) : F p) = ((b : ℕ) : F p)) : False :=
  hne (by rw [← val_natCast_of_lt_two_pow_40 (n := a) ha, h,
    val_natCast_of_lt_two_pow_40 (n := b) hb])

/-- The BRANCH chip's arithmetic on naturals: the two carries of `base + offset = unmasked`
make the repacked columns the sum modulo `2⁶⁴`, and clearing the low bit of the low byte
clears it of the whole value. -/
theorem core
    {b0 b1 o0 o1 ulb low0 low1 high0 high1 high2 c0 c1 : ℕ}
    (hulb : ulb < 2^8) (hlow1 : low1 < 2^8)
    (hhigh0 : high0 < 2^16) (hhigh1 : high1 < 2^16) (hhigh2 : high2 < 2^16)
    (hlow0 : low0 = ulb / 2 * 2)
    (e0 : b0 + o0 = ulb + 2^8 * low1 + 2^16 * high0 + c0 * 2^32)
    (e1 : b1 + o1 + c0 = high1 + 2^16 * high2 + c1 * 2^32) :
    low0 + 2^8 * low1 + 2^16 * high0 + 2^32 * (high1 + 2^16 * high2)
      = ((b0 + 2^32 * b1) + (o0 + 2^32 * o1)) % 2^64 / 2 * 2 := by
  -- the unmasked target, below `2^64`, is the sum modulo `2^64`
  have hsum : (b0 + 2^32 * b1) + (o0 + 2^32 * o1)
      = (ulb + 2^8 * low1 + 2^16 * high0 + 2^32 * (high1 + 2^16 * high2)) + c1 * 2^64 := by
    have e1' : 2^32 * (b1 + o1 + c0) = 2^32 * (high1 + 2^16 * high2 + c1 * 2^32) := by rw [e1]
    omega
  rw [hsum]
  omega

/-- `BYTE_ALU` and `IS_HALF` with pulls of multiplicity up to `muMax`. -/
abbrev ByteAluC : RawChannel (F p) := ByteAlu.counted muMax
abbrev IsHalfC : RawChannel (F p) := IsHalf.counted muMax

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- ARE_BYTES[μ, next_pc_low[1]] | 1: the two unconditional `IS_BYTE` templates of the `all`
  -- group, batched into one message as `branch.rs` sends them. This is what makes the pulls
  -- below counted pulls of at most `muMax`, and it is the only bound that holds when `μ = 0`.
  areBytes r.mu r.nextPcLow1
  -- assumptions: IS_BIT<JALR>
  isBit r.jalr
  -- virtual: next_pc_unmasked, the raw sum before the low bit is cleared
  let unmaskedLo := r.unmaskedLowByte + 256 * r.nextPcLow1 + 65536 * r.nextPcHigh0
  let unmaskedHi := r.nextPcHigh1 + 65536 * r.nextPcHigh2
  -- all: ADD<¬JALR; pc, offset> = next_pc_unmasked
  addIf (1 - r.jalr) ⟨r.pc0, r.pc1⟩ ⟨r.offset0, r.offset1⟩ ⟨unmaskedLo, unmaskedHi⟩
  -- all: ADD<JALR; register, offset> = next_pc_unmasked
  addIf r.jalr ⟨r.register0, r.register1⟩ ⟨r.offset0, r.offset1⟩ ⟨unmaskedLo, unmaskedHi⟩
  -- all: BYTE_ALU[AND, unmasked_low_byte, 254] -> next_pc_low[0], μ times. `next_pc_low[0]`
  -- has no constraint of its own: this guarantee is where its value and its byte-ness come from
  ByteAlu.pullUpTo muMax r.mu ⟨(opselAND : F p), r.unmaskedLowByte, 254, r.nextPcLow0⟩
  -- all: IS_HALF[next_pc_high[i]], μ times, for i = 0, 1, 2
  IsHalf.pullUpTo muMax r.mu r.nextPcHigh0
  IsHalf.pullUpTo muMax r.mu r.nextPcHigh1
  IsHalf.pullUpTo muMax r.mu r.nextPcHigh2
  -- output: BRANCH[next_pc; pc, offset, register, JALR], pushed μ times, the target first
  Branch.channel.emitUpTo muMax r.mu
    ⟨r.nextPcLow0 + 256 * r.nextPcLow1 + 65536 * r.nextPcHigh0,
     r.nextPcHigh1 + 65536 * r.nextPcHigh2,
     r.pc0, r.pc1, r.offset0, r.offset1, r.register0, r.register1, r.jalr⟩

/-- The honest prover's row, as `generate_branch_trace` fills it, for any byte multiplicity
`μ ∈ [0, 255]`: a deduplicated row answering the same query several times is inside this
model, and so is the padding row, which `zeroed_fe_vec` leaves all zero — and an all-zero row
is honest here, since `pc = offset = register = 0` makes every derived column zero. -/
def Honest (r : Row (F p)) : Prop :=
  r.mu.val < 2^8 ∧ IsBool r.jalr ∧
  r.pc0.val < 2^32 ∧ r.pc1.val < 2^32 ∧
  r.offset0.val < 2^32 ∧ r.offset1.val < 2^32 ∧
  r.register0.val < 2^32 ∧ r.register1.val < 2^32 ∧
  r.nextPcHigh0.val < 2^16 ∧ r.nextPcHigh1.val < 2^16 ∧ r.nextPcHigh2.val < 2^16 ∧
  r.nextPcLow1.val < 2^8 ∧ r.unmaskedLowByte.val < 2^8 ∧
  -- the unmasked target is the sum modulo `2^64`, split the way the generator splits it
  r.unmaskedLowByte.val + 2^8 * r.nextPcLow1.val + 2^16 * r.nextPcHigh0.val
      + 2^32 * (r.nextPcHigh1.val + 2^16 * r.nextPcHigh2.val)
    = (r.baseVal + r.offsetVal) % 2^64 ∧
  -- and the stored low byte is that byte with its low bit cleared
  r.nextPcLow0.val = r.unmaskedLowByte.val / 2 * 2

/-- What an active row establishes: with range-checked operands, the repacked target is the
jump target. -/
def RowSpec (r : Row (F p)) : Prop :=
  r.mu ≠ 0 →
    r.pc0.val < 2^32 → r.pc1.val < 2^32 →
    r.offset0.val < 2^32 → r.offset1.val < 2^32 →
    r.register0.val < 2^32 → r.register1.val < 2^32 →
      r.nextPcVal = Branch.branchResult r.jalr.val r.pcVal r.offsetVal r.registerVal

/-- The BRANCH row with a byte multiplicity `μ ∈ [0, 255]`: soundness and completeness cover
the deduplicated rows (`μ ≥ 2`) that `branch.rs` produces, with the bound coming from the
`ARE_BYTES[μ, next_pc_low[1]]` pull rather than from an `isBit` constraint. See README,
"Counted pulls". -/
def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "BRANCH"
  main
  Spec r _ _ := RowSpec r
  channelsWithRequirements := [Branch.channelC, ByteAluC, IsHalfC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨pc0, pc1, offset0, offset1, register0, register1, jalr, nextPcHigh0, nextPcHigh1,
      nextPcHigh2, nextPcLow0, nextPcLow1, unmaskedLowByte, mu⟩ := input_var
    simp only [circuit_norm, main, Branch.channelC, areBytes, isBit, addIf, isBitIf,
      Add.carry0, Add.carry1, ByteAluC, IsHalfC, Bitwise.ByteAlu, Bitwise.IsHalf,
      Bitwise.AreBytes, Branch.channel]
    intro channel h
    tauto

  soundness := by
    circuit_proof_start [main, areBytes, isBit, addIf, isBitIf, Add.carry0, Add.carry1,
      RowSpec, Row.pcVal, Row.offsetVal, Row.registerVal, Row.nextPcVal, Row.nextPcLoVal,
      Row.nextPcHiVal, dword, Branch.channel, Branch.Guarantees, Branch.branchResult,
      Bitwise.byteAluTable, Bitwise.isHalfTable, Bitwise.areBytesTable]
    obtain ⟨⟨h_mu, h_low1⟩, h_jalr, h_c0pc, h_c1pc, h_c0reg, h_c1reg, h_balu, h_h0, h_h1, h_h2⟩ :=
      h_holds
    -- `JALR` is a bit by the chip's own constraint, so a puller gets it rather than owing it
    have hjb : IsBool input_jalr := mul_one_sub_eq_zero_iff.mp h_jalr
    -- with μ = 0 every pull is inactive and both conclusions are guarded by it
    by_cases h0 : input_mu = 0
    · simp [h0]
    -- otherwise ARE_BYTES makes μ a count of at most 255 and the four pulls become facts
    have hcount : CountUpTo muMax input_mu :=
      countUpTo_of_ne_zero_of_val_le h0 (by simp only [muMax]; omega)
    obtain ⟨hulb, -, hand⟩ := h_balu hcount
    have hh0 := h_h0 hcount
    have hh1 := h_h1 hcount
    have hh2 := h_h2 hcount
    -- the lookup answered an AND query, so the stored low byte is the unmasked one with its
    -- low bit cleared. `next_pc_low[0]` has no constraint of its own; this is all it gets.
    have h254 : (254 : F p).val = 254 := val_ofNat 254 (by norm_num)
    have hlow0 : input_nextPcLow0.val = input_unmaskedLowByte.val / 2 * 2 := by
      rcases hand with h | ⟨hc, -⟩ | ⟨hc, -⟩
      · rw [h, h254, and254 hulb]
      · exact (opsel_collision (by norm_num [opselAND]) (by norm_num [opselOR])
          (by norm_num [opselAND, opselOR]) hc).elim
      · exact (opsel_collision (by norm_num [opselAND]) (by norm_num [opselXOR])
          (by norm_num [opselAND, opselXOR]) hc).elim
    have hlow0_lt : input_nextPcLow0.val < 2^8 := by omega
    -- the virtual `next_pc_unmasked`, read on naturals
    have hval_uLo :
        (input_unmaskedLowByte + 256 * input_nextPcLow1 + 65536 * input_nextPcHigh0).val
          = input_unmaskedLowByte.val + 256 * input_nextPcLow1.val
            + 65536 * input_nextPcHigh0.val :=
      val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]) (by omega)
    have hval_uHi : (input_nextPcHigh1 + 65536 * input_nextPcHigh2).val
        = input_nextPcHigh1.val + 65536 * input_nextPcHigh2.val :=
      val_limb (by omega)
    -- and the repacked target, which is the same columns with the masked byte
    have hval_nLo :
        (input_nextPcLow0 + 256 * input_nextPcLow1 + 65536 * input_nextPcHigh0).val
          = input_nextPcLow0.val + 256 * input_nextPcLow1.val + 65536 * input_nextPcHigh0.val :=
      val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]) (by omega)
    -- One addition, whichever base `JALR` selects. The two guarded `ADD`s differ only in the
    -- base, so the argument is stated once and used on the active one.
    have key : ∀ b0 b1 : F p, b0.val < 2^32 → b1.val < 2^32 →
        IsBool ((b0 + input_offset0
          - (input_unmaskedLowByte + 256 * input_nextPcLow1 + 65536 * input_nextPcHigh0)) * inv32) →
        IsBool ((b1 + input_offset1
          + (b0 + input_offset0
            - (input_unmaskedLowByte + 256 * input_nextPcLow1 + 65536 * input_nextPcHigh0)) * inv32
          - (input_nextPcHigh1 + 65536 * input_nextPcHigh2)) * inv32) →
        input_offset0.val < 2^32 → input_offset1.val < 2^32 →
        input_nextPcLow0.val + 2^8 * input_nextPcLow1.val + 2^16 * input_nextPcHigh0.val
            + 2^32 * (input_nextPcHigh1.val + 2^16 * input_nextPcHigh2.val)
          = ((b0.val + 2^32 * b1.val) + (input_offset0.val + 2^32 * input_offset1.val))
              % 2^64 / 2 * 2 := by
      intro b0 b1 hb0 hb1 hc0 hc1 hoff0 hoff1
      obtain ⟨e0, e1⟩ :=
        Add.carries_lift hb0 hb1 hoff0 hoff1 (by omega) (by omega) rfl rfl hc0 hc1
      rw [hval_uLo] at e0
      rw [hval_uHi] at e1
      exact core hulb h_low1 hh0 hh1 hh2 hlow0 (by omega) (by omega)
    -- the active addition, by the selector
    have main_eq : input_pc0.val < 2^32 → input_pc1.val < 2^32 →
        input_offset0.val < 2^32 → input_offset1.val < 2^32 →
        input_register0.val < 2^32 → input_register1.val < 2^32 →
        input_nextPcLow0.val + 2^8 * input_nextPcLow1.val + 2^16 * input_nextPcHigh0.val
            + 2^32 * (input_nextPcHigh1.val + 2^16 * input_nextPcHigh2.val)
          = ((if input_jalr.val = 1 then input_register0.val + 2^32 * input_register1.val
                else input_pc0.val + 2^32 * input_pc1.val)
              + (input_offset0.val + 2^32 * input_offset1.val)) % 2^64 / 2 * 2 := by
      intro hp0 hp1 hoff0 hoff1 hr0 hr1
      rcases hjb with hj | hj
      · -- JALR = 0: the `pc` addition is the active one, the `register` one is vacuous
        rw [hj, ZMod.val_zero, ite_eq_right_of_eq_false _ _ (by simp)]
        refine key _ _ hp0 hp1 ?_ ?_ hoff0 hoff1
        · exact mul_one_sub_eq_zero_iff.mp (by rw [hj] at h_c0pc; linear_combination h_c0pc)
        · exact mul_one_sub_eq_zero_iff.mp (by rw [hj] at h_c1pc; linear_combination h_c1pc)
      · -- JALR = 1: the `register` addition is the active one
        rw [hj, val_one_eq, ite_eq_left_of_eq_true _ _ (by simp)]
        refine key _ _ hr0 hr1 ?_ ?_ hoff0 hoff1
        · exact mul_one_sub_eq_zero_iff.mp (by rw [hj] at h_c0reg; linear_combination h_c0reg)
        · exact mul_one_sub_eq_zero_iff.mp (by rw [hj] at h_c1reg; linear_combination h_c1reg)
    refine ⟨fun _ hp0 hp1 hoff0 hoff1 hr0 hr1 => main_eq hp0 hp1 hoff0 hoff1 hr0 hr1,
      .inr hcount, .inr hcount, .inr hcount, .inr hcount,
      fun _ hp0 hp1 hoff0 hoff1 hr0 hr1 => ⟨hjb, ?_, ?_, ?_⟩⟩
    · rw [hval_nLo]; omega
    · rw [hval_uHi]; omega
    · rw [hval_nLo, hval_uHi]
      have := main_eq hp0 hp1 hoff0 hoff1 hr0 hr1
      omega

  ProverAssumptions r _ _ := Honest r

  completeness := by
    circuit_proof_start [main, areBytes, isBit, addIf, isBitIf, Add.carry0, Add.carry1,
      Honest, Row.pcVal, Row.offsetVal, Row.registerVal, Row.baseVal, Branch.channel,
      Bitwise.byteAluTable, Bitwise.isHalfTable, Bitwise.areBytesTable]
    obtain ⟨hmu, hjb, hp0, hp1, hoff0, hoff1, hr0, hr1, hh0, hh1, hh2, hlow1, hulb, hsum,
      hlow0⟩ := h_assumptions
    have h254 : (254 : F p).val = 254 := val_ofNat 254 (by norm_num)
    -- the virtual `next_pc_unmasked`, read on naturals
    have hval_uLo :
        (input_unmaskedLowByte + 256 * input_nextPcLow1 + 65536 * input_nextPcHigh0).val
          = input_unmaskedLowByte.val + 256 * input_nextPcLow1.val
            + 65536 * input_nextPcHigh0.val :=
      val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]) (by omega)
    have hval_uHi : (input_nextPcHigh1 + 65536 * input_nextPcHigh2).val
        = input_nextPcHigh1.val + 65536 * input_nextPcHigh2.val :=
      val_limb (by omega)
    -- the `BYTE_ALU` answer and the three `IS_HALF` answers do not depend on the selector
    have hbalu : input_nextPcLow0.val = input_unmaskedLowByte.val &&& (254 : F p).val := by
      rw [h254, and254 hulb]; exact hlow0
    -- the selector splits the proof: each branch has one active `ADD`, and the other's
    -- constraints hold because their guard is zero
    rcases hjb with hj | hj
    · -- JALR = 0: `pc` is the base
      rw [hj, ZMod.val_zero] at hsum
      norm_num at hsum
      obtain ⟨k0, k1, hk0, hk1, -, -, hc0k, hc1k⟩ :=
        Add.carries_of_sum
          (s0 := input_unmaskedLowByte + 256 * input_nextPcLow1 + 65536 * input_nextPcHigh0)
          (s1 := input_nextPcHigh1 + 65536 * input_nextPcHigh2)
          hp0 hp1 hoff0 hoff1 (by rw [hval_uLo]; omega) (by rw [hval_uHi]; omega)
          (by simp only [dword] at hsum; simp only [dword, hval_uLo, hval_uHi]; omega)
      refine ⟨⟨hmu, hlow1⟩, mul_one_sub_eq_zero_iff.mpr (Or.inl hj), ?_, ?_,
        by rw [hj]; ring, by rw [hj]; ring,
        fun _ => ⟨hulb, by rw [h254]; norm_num, Or.inl hbalu⟩,
        fun _ => hh0, fun _ => hh1, fun _ => hh2⟩
      · rw [hj, hc0k]; rcases (by omega : k0 = 0 ∨ k0 = 1) with rfl | rfl <;> simp
      · rw [hj, hc1k]; rcases (by omega : k1 = 0 ∨ k1 = 1) with rfl | rfl <;> simp
    · -- JALR = 1: `register` is the base
      rw [hj, val_one_eq] at hsum
      norm_num at hsum
      obtain ⟨k0, k1, hk0, hk1, -, -, hc0k, hc1k⟩ :=
        Add.carries_of_sum
          (s0 := input_unmaskedLowByte + 256 * input_nextPcLow1 + 65536 * input_nextPcHigh0)
          (s1 := input_nextPcHigh1 + 65536 * input_nextPcHigh2)
          hr0 hr1 hoff0 hoff1 (by rw [hval_uLo]; omega) (by rw [hval_uHi]; omega)
          (by simp only [dword] at hsum; simp only [dword, hval_uLo, hval_uHi]; omega)
      refine ⟨⟨hmu, hlow1⟩, mul_one_sub_eq_zero_iff.mpr (Or.inr hj),
        by rw [hj]; ring, by rw [hj]; ring, ?_, ?_,
        fun _ => ⟨hulb, by rw [h254]; norm_num, Or.inl hbalu⟩,
        fun _ => hh0, fun _ => hh1, fun _ => hh2⟩
      · rw [hj, hc0k]; rcases (by omega : k0 = 0 ∨ k0 = 1) with rfl | rfl <;> simp
      · rw [hj, hc1k]; rcases (by omega : k1 = 0 ∨ k1 = 1) with rfl | rfl <;> simp

end LambdaVM.BRANCH
