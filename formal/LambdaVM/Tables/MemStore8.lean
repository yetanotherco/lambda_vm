module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.MemoryOp
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEM_STORE8 (`prover/src/tables/mem_store8.rs`)

An aligned 8-byte store. The row consumes the word's token and produces one carrying the
dispatched value, which it holds as four range-checked halfwords: a register's packed words
need not be canonical, memory's are.
-/

namespace LambdaVM.MEM_STORE8

open LambdaVM.Bitwise (IsHalf)
open LambdaVM.MemWord (IsHalfC StepsForward)

structure Row (F : Type) where
  addrLo : F
  addrHi : F
  ts : F
  oldLo : F
  oldHi : F
  n0 : F
  n1 : F
  n2 : F
  n3 : F
  d0 : F
  d1 : F
  mu : F
deriving ProvableStruct

/-- `FLAG_STORE + FLAG_W8`. -/
def flags : ℕ := 17

def newLo (r : Var Row (F p)) : Expression (F p) := r.n0 + 65536 * r.n1
def newHi (r : Var Row (F p)) : Expression (F p) := r.n2 + 65536 * r.n3

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  isBit r.mu
  MemWord.check r.mu r.addrLo r.addrHi r.ts r.oldLo r.oldHi (newLo r) (newHi r) r.d0 r.d1
  IsHalf.pullUpTo muMax r.mu r.n0
  IsHalf.pullUpTo muMax r.mu r.n1
  IsHalf.pullUpTo muMax r.mu r.n2
  IsHalf.pullUpTo muMax r.mu r.n3
  MemoryOp.channel.emitUpTo muMax r.mu
    ⟨r.ts, 0, r.addrLo, r.addrHi, newLo r, newHi r, ((flags : F p) : Expression (F p)), 0, 0⟩

def Honest (r : Row (F p)) : Prop :=
  IsBool r.mu ∧ (r.mu ≠ 0 → r.d0.val < 2^16 ∧ r.d1.val < 2^16 ∧
    r.n0.val < 2^16 ∧ r.n1.val < 2^16 ∧ r.n2.val < 2^16 ∧ r.n3.val < 2^16 ∧
    MemWord.KeyOk r.addrLo r.addrHi ∧ MemWord.IsWord r.oldLo r.oldHi)

/-- `mu` is a bit; a store consumes a strictly earlier token and the word it writes is two
32-bit halves. -/
def RowSpec (r : Row (F p)) : Prop :=
  IsBool r.mu ∧ (r.mu ≠ 0 → StepsForward r.ts r.d0 r.d1 ∧
    MemWord.IsWord (r.n0 + 65536 * r.n1) (r.n2 + 65536 * r.n3))

def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEM_STORE8"
  main
  Assumptions _ _ := True
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements := [IsHalfC, MemWord.channelC, MemoryOp.channelC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, n0, n1, n2, n3, d0, d1, mu⟩ := input_var
    simp only [circuit_norm, main, MemWord.check, MemWord.channelC, IsHalfC, MemoryOp.channelC,
      isBit, MemWord.channel, MemoryOp.channel, Bitwise.IsHalf]
    intro channel h
    tauto

  soundness := by
    circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, RowSpec, newLo, newHi,
      MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
      Bitwise.isHalfTable]
    obtain ⟨hmu, h_d0, h_d1, h_tok, h0, h1, h2, h3⟩ := h_holds
    have hb : IsBool input_mu := mul_one_sub_eq_zero_iff.mp hmu
    have hcount := eq_zero_or_countUpTo hb
    have hc : ¬input_mu = 0 → CountUpTo muMax input_mu := fun h => hcount.resolve_left h
    have hnew : ¬input_mu = 0 →
        MemWord.IsWord (input_n0 + 65536 * input_n1) (input_n2 + 65536 * input_n3) := fun h =>
      ⟨MemWord.half_of_limbs (h0 (hc h)) (h1 (hc h)), MemWord.half_of_limbs (h2 (hc h)) (h3 (hc h))⟩
    exact ⟨⟨hb, fun h => ⟨MemWord.stepsForward (h_d0 (hc h)) (h_d1 (hc h)), hnew h⟩⟩,
      hcount, hcount, hcount, fun h => ⟨(h_tok (hc h)).1, hnew h⟩, hcount, hcount, hcount, hcount,
      fun _ => by simp⟩

  completeness := by
    circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, Honest, newLo, newHi,
      MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
      Bitwise.isHalfTable]
    obtain ⟨hb, h⟩ := h_assumptions
    have hne : CountUpTo muMax input_mu → ¬input_mu = 0 :=
      fun hc h0 => not_countUpTo_zero (h0 ▸ hc)
    exact ⟨mul_one_sub_eq_zero_iff.mpr hb, fun hc => (h (hne hc)).1,
      fun hc => (h (hne hc)).2.1, fun hc => (h (hne hc)).2.2.2.2.2.2,
      fun hc => (h (hne hc)).2.2.1, fun hc => (h (hne hc)).2.2.2.1,
      fun hc => (h (hne hc)).2.2.2.2.1, fun hc => (h (hne hc)).2.2.2.2.2.1⟩

end LambdaVM.MEM_STORE8
