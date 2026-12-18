module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.MemWordMsg
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEMW_W (`prover/src/tables/memw_w.rs`)

The word accesses of the chips that are not the CPU. A row takes one message, a write or an
access, consumes the word's token and produces one with the new word. An access is also told
the old word; on a write the old word is bound by the token alone.
-/

namespace LambdaVM.MEMW_W

open LambdaVM.MemWord (IsHalfC StepsForward)

structure Row (F : Type) where
  addrLo : F
  addrHi : F
  ts : F
  oldLo : F
  oldHi : F
  newLo : F
  newHi : F
  d0 : F
  d1 : F
  muWrite : F
  muAccess : F
deriving ProvableStruct

def mu {F : Type} [Add F] (r : Row F) : F := r.muWrite + r.muAccess

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  isBit r.muWrite
  isBit r.muAccess
  isBit (mu r)
  MemWord.check (mu r) r.addrLo r.addrHi r.ts r.oldLo r.oldHi r.newLo r.newHi r.d0 r.d1
  MemWordMsg.writeChannel.emitUpTo muMax r.muWrite
    ⟨((MemWordMsg.kindWrite : F p) : Expression (F p)), r.addrLo, r.addrHi, r.ts,
      r.newLo, r.newHi⟩
  MemWordMsg.accessChannel.emitUpTo muMax r.muAccess
    ⟨((MemWordMsg.kindAccess : F p) : Expression (F p)), r.addrLo, r.addrHi, r.ts,
      r.oldLo, r.oldHi, r.newLo, r.newHi⟩

def Honest (r : Row (F p)) : Prop :=
  IsBool r.muWrite ∧ IsBool r.muAccess ∧ IsBool (mu r) ∧
  (mu r ≠ 0 → r.d0.val < 2^16 ∧ r.d1.val < 2^16 ∧
    MemWord.KeyOk r.addrLo r.addrHi ∧ MemWord.IsWord r.oldLo r.oldHi)

/-- What the chip cannot check and its requester must: the word it is asked to store is two
32-bit halves. The requesters are not modelled, so this is assumed of the row. -/
def RequestIsWords (r : Row (F p)) : Prop := mu r ≠ 0 → MemWord.IsWord r.newLo r.newHi

/-- A row takes at most one message, and an active row consumes a strictly earlier token. -/
def RowSpec (r : Row (F p)) : Prop :=
  IsBool r.muWrite ∧ IsBool r.muAccess ∧ IsBool (mu r) ∧
  (mu r ≠ 0 → StepsForward r.ts r.d0 r.d1)

def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEMW_W"
  main
  Assumptions r _ := RequestIsWords r
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements :=
    [IsHalfC, MemWord.channelC, MemWordMsg.writeChannelC, MemWordMsg.accessChannelC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, newLo, newHi, d0, d1, muWrite, muAccess⟩ :=
      input_var
    simp only [circuit_norm, main, MemWord.check, MemWord.channelC, IsHalfC,
      MemWordMsg.writeChannelC, MemWordMsg.accessChannelC, isBit, MemWord.channel,
      MemWordMsg.writeChannel, MemWordMsg.accessChannel, Bitwise.IsHalf, mu]
    intro channel h
    tauto

  soundness := by
    circuit_proof_start [main, isBit, mu, MemWord.check, MemWord.prevTs, RowSpec, RequestIsWords,
      MemWord.channel, MemWord.Guarantees, MemWordMsg.writeChannel, MemWordMsg.accessChannel,
      Bitwise.isHalfTable]
    obtain ⟨hw, ha, hs, h_d0, h_d1, h_tok⟩ := h_holds
    have hwb : IsBool input_muWrite := mul_one_sub_eq_zero_iff.mp hw
    have hab : IsBool input_muAccess := mul_one_sub_eq_zero_iff.mp ha
    have hsb : IsBool (input_muWrite + input_muAccess) := mul_one_sub_eq_zero_iff.mp hs
    have hcount := eq_zero_or_countUpTo hsb
    have hc : ¬input_muWrite + input_muAccess = 0 →
        CountUpTo muMax (input_muWrite + input_muAccess) := fun h => hcount.resolve_left h
    have hacc : ¬input_muAccess = 0 → ¬input_muWrite + input_muAccess = 0 := by
      intro h1 h0
      have e : input_muWrite = 0 := by
        rcases hwb with e | e
        · exact e
        · rcases hab with e' | e'
          · exact absurd e' h1
          · rw [e, e'] at h0
            exact absurd h0 MemWord.one_add_one_ne_zero
      rw [e, zero_add] at h0
      exact h1 h0
    exact ⟨⟨hwb, hab, hsb, fun h => MemWord.stepsForward (h_d0 (hc h)) (h_d1 (hc h))⟩,
      hcount, hcount, hcount, fun h => ⟨(h_tok (hc h)).1, h_assumptions h⟩,
      fun h => (h_tok (hc (hacc h))).2⟩

  completeness := by
    circuit_proof_start [main, isBit, mu, MemWord.check, MemWord.prevTs, Honest,
      MemWord.channel, MemWord.Guarantees, MemWordMsg.writeChannel, MemWordMsg.accessChannel,
      Bitwise.isHalfTable]
    obtain ⟨hwb, hab, hsb, h⟩ := h_assumptions
    have hne : CountUpTo muMax (input_muWrite + input_muAccess) →
        ¬input_muWrite + input_muAccess = 0 := fun hc h0 => not_countUpTo_zero (h0 ▸ hc)
    exact ⟨mul_one_sub_eq_zero_iff.mpr hwb, mul_one_sub_eq_zero_iff.mpr hab,
      mul_one_sub_eq_zero_iff.mpr hsb, fun hc => (h (hne hc)).1, fun hc => (h (hne hc)).2.1,
      fun hc => (h (hne hc)).2.2⟩

end LambdaVM.MEMW_W
