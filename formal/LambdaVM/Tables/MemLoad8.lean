module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.MemoryOp
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEM_LOAD8 (`prover/src/tables/mem_load8.rs`)

An aligned 8-byte load. The row answers the CPU's `MEMORY` dispatch with the word of the token
it consumes, and produces the same word at the dispatch's timestamp.
-/

namespace LambdaVM.MEM_LOAD8

open LambdaVM.MemWord (IsHalfC StepsForward)

structure Row (F : Type) where
  addrLo : F
  addrHi : F
  ts : F
  lo : F
  hi : F
  d0 : F
  d1 : F
  mu : F
deriving ProvableStruct

/-- `FLAG_W8`. -/
def flags : ℕ := 16

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  isBit r.mu
  MemWord.check r.mu r.addrLo r.addrHi r.ts r.lo r.hi r.lo r.hi r.d0 r.d1
  MemoryOp.channel.emitUpTo muMax r.mu
    ⟨r.ts, 0, r.addrLo, r.addrHi, 0, 0, ((flags : F p) : Expression (F p)), r.lo, r.hi⟩

/-- The honest prover's row: a bit, and on a load two step limbs and a token PAGE_W could have
minted. -/
def Honest (r : Row (F p)) : Prop :=
  IsBool r.mu ∧ (r.mu ≠ 0 → r.d0.val < 2^16 ∧ r.d1.val < 2^16 ∧
    MemWord.KeyOk r.addrLo r.addrHi ∧ MemWord.IsWord r.lo r.hi)

/-- `mu` is a bit, and a load consumes a strictly earlier token. What is loaded is in the
messages: the `MEMORY` result is the consumed token's word. -/
def RowSpec (r : Row (F p)) : Prop :=
  IsBool r.mu ∧ (r.mu ≠ 0 → StepsForward r.ts r.d0 r.d1)

def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEM_LOAD8"
  main
  Assumptions _ _ := True
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements := [IsHalfC, MemWord.channelC, MemoryOp.channelC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨addrLo, addrHi, ts, lo, hi, d0, d1, mu⟩ := input_var
    simp only [circuit_norm, main, MemWord.check, MemWord.channelC, IsHalfC, MemoryOp.channelC,
      isBit, MemWord.channel, MemoryOp.channel, Bitwise.IsHalf]
    intro channel h
    tauto

  soundness := by
    circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, RowSpec,
      MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
      Bitwise.isHalfTable]
    obtain ⟨hmu, h_d0, h_d1, h_tok⟩ := h_holds
    have hb : IsBool input_mu := mul_one_sub_eq_zero_iff.mp hmu
    have hcount := eq_zero_or_countUpTo hb
    have hc : ¬input_mu = 0 → CountUpTo muMax input_mu := fun h => hcount.resolve_left h
    exact ⟨⟨hb, fun h => MemWord.stepsForward (h_d0 (hc h)) (h_d1 (hc h))⟩, hcount, hcount,
      hcount, fun h => h_tok (hc h), fun h => (h_tok (hc h)).2⟩

  completeness := by
    circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, Honest,
      MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
      Bitwise.isHalfTable]
    obtain ⟨hb, h⟩ := h_assumptions
    have hne : CountUpTo muMax input_mu → ¬input_mu = 0 :=
      fun hc h0 => not_countUpTo_zero (h0 ▸ hc)
    exact ⟨mul_one_sub_eq_zero_iff.mpr hb, fun hc => (h (hne hc)).1,
      fun hc => (h (hne hc)).2.1, fun hc => (h (hne hc)).2.2⟩

end LambdaVM.MEM_LOAD8
