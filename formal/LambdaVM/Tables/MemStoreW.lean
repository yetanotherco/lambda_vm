module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.MemoryOp
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEM_STOREW (`prover/src/tables/mem_storew.rs`)

A 1-, 2- or 4-byte store inside one word. The row splits the old word and the register's low
half into checked bytes, and the new word is the old one with the bytes from the offset
replaced.
-/

namespace LambdaVM.MEM_STOREW

open LambdaVM.Bitwise (AreBytes)
open LambdaVM.MemWord (IsHalfC StepsForward)

structure Row (F : Type) where
  addrLo : F
  addrHi : F
  ts : F
  off0 : F
  off1 : F
  off2 : F
  off3 : F
  off4 : F
  off5 : F
  off6 : F
  off7 : F
  write2 : F
  write4 : F
  o0 : F
  o1 : F
  o2 : F
  o3 : F
  o4 : F
  o5 : F
  o6 : F
  o7 : F
  v0 : F
  v1 : F
  v2 : F
  v3 : F
  valueHi : F
  newLo : F
  newHi : F
  d0 : F
  d1 : F
  mu : F
deriving ProvableStruct

abbrev AreBytesC : RawChannel (F p) := AreBytes.counted muMax

section
variable (r : Var Row (F p))

def keyLo : Expression (F p) :=
  r.addrLo - r.off1 - 2 * r.off2 - 3 * r.off3 - 4 * r.off4 - 5 * r.off5 - 6 * r.off6 - 7 * r.off7

def oldLo : Expression (F p) := r.o0 + 256 * r.o1 + 65536 * r.o2 + 16777216 * r.o3
def oldHi : Expression (F p) := r.o4 + 256 * r.o5 + 65536 * r.o6 + 16777216 * r.o7
def valueLo : Expression (F p) := r.v0 + 256 * r.v1 + 65536 * r.v2 + 16777216 * r.v3

def main : Circuit (F p) Unit := do
  isBit r.off0
  isBit r.off1
  isBit r.off2
  isBit r.off3
  isBit r.off4
  isBit r.off5
  isBit r.off6
  isBit r.off7
  assertZero (r.off0 + r.off1 + r.off2 + r.off3 + r.off4 + r.off5 + r.off6 + r.off7 - r.mu)
  isBit r.write2
  isBit r.write4
  isBit (r.write2 + r.write4)
  assertZero ((r.write2 + r.write4) * (1 - r.mu))
  -- the bytes written stay inside the word
  assertZero (r.write2 * r.off7)
  assertZero (r.write4 * (r.off5 + r.off6 + r.off7))
  -- each new half: the old half with the written bytes replaced
  assertZero (r.newLo - (r.o0 + 256 * r.o1 + 65536 * r.o2 + 16777216 * r.o3)
    - ((r.off0 * (r.v0 - r.o0) + 256 * r.off1 * (r.v0 - r.o1) + 65536 * r.off2 * (r.v0 - r.o2) + 16777216 * r.off3 * (r.v0 - r.o3))
      + (r.write2 + r.write4) * (256 * r.off0 * (r.v1 - r.o1) + 65536 * r.off1 * (r.v1 - r.o2) + 16777216 * r.off2 * (r.v1 - r.o3))
      + r.write4 * (65536 * r.off0 * (r.v2 - r.o2) + 16777216 * r.off1 * (r.v2 - r.o3))
      + r.write4 * (16777216 * r.off0 * (r.v3 - r.o3))))
  assertZero (r.newHi - (r.o4 + 256 * r.o5 + 65536 * r.o6 + 16777216 * r.o7)
    - ((r.off4 * (r.v0 - r.o4) + 256 * r.off5 * (r.v0 - r.o5) + 65536 * r.off6 * (r.v0 - r.o6) + 16777216 * r.off7 * (r.v0 - r.o7))
      + (r.write2 + r.write4) * (r.off3 * (r.v1 - r.o4) + 256 * r.off4 * (r.v1 - r.o5) + 65536 * r.off5 * (r.v1 - r.o6) + 16777216 * r.off6 * (r.v1 - r.o7))
      + r.write4 * (r.off2 * (r.v2 - r.o4) + 256 * r.off3 * (r.v2 - r.o5) + 65536 * r.off4 * (r.v2 - r.o6) + 16777216 * r.off5 * (r.v2 - r.o7))
      + r.write4 * (r.off1 * (r.v3 - r.o4) + 256 * r.off2 * (r.v3 - r.o5) + 65536 * r.off3 * (r.v3 - r.o6) + 16777216 * r.off4 * (r.v3 - r.o7))))
  isBit r.mu
  MemWord.check r.mu (keyLo r) r.addrHi r.ts (oldLo r) (oldHi r) r.newLo r.newHi r.d0 r.d1
  AreBytes.pullUpTo muMax r.mu (r.o0, r.o1)
  AreBytes.pullUpTo muMax r.mu (r.o2, r.o3)
  AreBytes.pullUpTo muMax r.mu (r.o4, r.o5)
  AreBytes.pullUpTo muMax r.mu (r.o6, r.o7)
  AreBytes.pullUpTo muMax r.mu (r.v0, r.v1)
  AreBytes.pullUpTo muMax r.mu (r.v2, r.v3)
  MemoryOp.channel.emitUpTo muMax r.mu
    ⟨r.ts, 0, r.addrLo, r.addrHi, valueLo r, r.valueHi, 1 + 4 * r.write2 + 8 * r.write4, 0, 0⟩

end

/-- The address's offset in its word. -/
def offset (r : Row (F p)) : ℕ := r.addrLo.val % 8

/-- The bytes written: 1, 2 or 4. -/
def width (r : Row (F p)) : ℕ := 1 + r.write2.val + 3 * r.write4.val

def old (r : Row (F p)) : List (F p) := [r.o0, r.o1, r.o2, r.o3, r.o4, r.o5, r.o6, r.o7]

def value (r : Row (F p)) : List (F p) := [r.v0, r.v1, r.v2, r.v3]

/-- Byte `i` of the word after `w` bytes of `value` are written at offset `o`. -/
def storedAt (o w : ℕ) (old value : List (F p)) (i : ℕ) : F p :=
  if o ≤ i ∧ i < o + w then value.getD (i - o) 0 else old.getD i 0

lemma storedAt_lt {o w : ℕ} {old value : List (F p)} (ho : ∀ b ∈ old, b.val < 2^8)
    (hv : ∀ b ∈ value, b.val < 2^8) (i : ℕ) : (storedAt o w old value i).val < 2^8 := by
  unfold storedAt
  split
  · exact MemWord.getD_lt hv _
  · exact MemWord.getD_lt ho _

/-- What a store writes: the old word with `width` bytes from `offset` replaced by the low
bytes of the dispatched value. -/
structure Stores (r : Row (F p)) (o w : ℕ) : Prop where
  steps : StepsForward r.ts r.d0 r.d1
  write2 : IsBool r.write2
  write4 : IsBool r.write4
  widths : IsBool (r.write2 + r.write4)
  inside : o + w ≤ 8
  oldBytes : ∀ b ∈ old r, b.val < 2^8
  valueBytes : ∀ b ∈ value r, b.val < 2^8
  newLo : r.newLo = storedAt o w (old r) (value r) 0 + 256 * storedAt o w (old r) (value r) 1
    + 65536 * storedAt o w (old r) (value r) 2 + 16777216 * storedAt o w (old r) (value r) 3
  newHi : r.newHi = storedAt o w (old r) (value r) 4 + 256 * storedAt o w (old r) (value r) 5
    + 65536 * storedAt o w (old r) (value r) 6 + 16777216 * storedAt o w (old r) (value r) 7

/-- The word a store writes is two 32-bit halves. -/
lemma Stores.isWord {r : Row (F p)} {o w : ℕ} (h : Stores r o w) :
    MemWord.IsWord r.newLo r.newHi := by
  have hs := storedAt_lt (o := o) (w := w) h.oldBytes h.valueBytes
  rw [MemWord.IsWord, h.newLo, h.newHi]
  exact ⟨MemWord.half_of_bytes (hs 0) (hs 1) (hs 2) (hs 3),
    MemWord.half_of_bytes (hs 4) (hs 5) (hs 6) (hs 7)⟩

def RowSpec (r : Row (F p)) : Prop :=
  IsBool r.mu ∧ (r.mu ≠ 0 → Stores r (offset r) (width r))

/-- An honest store at offset `o`. -/
structure HonestStore (r : Row (F p)) (o : ℕ) : Prop where
  ho : o < 8
  off0 : r.off0 = if o = 0 then 1 else 0
  off1 : r.off1 = if o = 1 then 1 else 0
  off2 : r.off2 = if o = 2 then 1 else 0
  off3 : r.off3 = if o = 3 then 1 else 0
  off4 : r.off4 = if o = 4 then 1 else 0
  off5 : r.off5 = if o = 5 then 1 else 0
  off6 : r.off6 = if o = 6 then 1 else 0
  off7 : r.off7 = if o = 7 then 1 else 0
  d0 : r.d0.val < 2^16
  d1 : r.d1.val < 2^16
  key : MemWord.KeyOk (r.addrLo - (o : F p)) r.addrHi
  stores : Stores r o (width r)

/-- The honest prover's row: all-zero padding, or an honest store. -/
def Honest (r : Row (F p)) : Prop :=
  IsBool r.mu ∧
  (r.mu = 0 → r.off0 = 0 ∧ r.off1 = 0 ∧ r.off2 = 0 ∧ r.off3 = 0 ∧ r.off4 = 0 ∧ r.off5 = 0 ∧
    r.off6 = 0 ∧ r.off7 = 0 ∧ r.write2 = 0 ∧ r.write4 = 0 ∧ r.o0 = 0 ∧ r.o1 = 0 ∧ r.o2 = 0 ∧
    r.o3 = 0 ∧ r.o4 = 0 ∧ r.o5 = 0 ∧ r.o6 = 0 ∧ r.o7 = 0 ∧ r.newLo = 0 ∧ r.newHi = 0) ∧
  (r.mu ≠ 0 → ∃ o, HonestStore r o)

@[reducible]
instance elaborated : ElaboratedCircuit (F p) Row unit main := by elaborate_circuit

def requirements : List (RawChannel (F p)) :=
  [IsHalfC, AreBytesC, MemWord.channelC, MemoryOp.channelC]

theorem requirementsChannelsLawful (input : Var Row (F p)) (offset : ℕ) :
    ((main input).operations offset).RequirementsChannelsLawful
      elaborated.channelsWithGuarantees requirements := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, o0, o1,
    o2, o3, o4, o5, o6, o7, v0, v1, v2, v3, valueHi, newLo, newHi, d0, d1, mu⟩ := input
  simp only [circuit_norm, main, requirements, MemWord.check, MemWord.channelC, IsHalfC,
    AreBytesC, MemoryOp.channelC, isBit, MemWord.channel, MemoryOp.channel,
    Bitwise.IsHalf, Bitwise.AreBytes]
  intro channel h
  tauto

set_option maxHeartbeats 2000000 in
theorem soundness :
    GeneralFormalCircuit.Soundness (F p) (Input := Row) (Output := unit) main
      (fun _ _ => True) (fun r _ _ => RowSpec r) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, RowSpec, keyLo, oldLo,
    oldHi, valueLo, MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
    Bitwise.isHalfTable, Bitwise.areBytesTable]
  clear h_input
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cw2, cw4, cw, cwm, cwin2, cwin4, clo, chi, cmu,
    g_d0, g_d1, g_tok, g_o01, g_o23, g_o45, g_o67, g_v01, g_v23⟩ := h_holds
  have hb : IsBool input_mu := mul_one_sub_eq_zero_iff.mp cmu
  have hw2 : IsBool input_write2 := mul_one_sub_eq_zero_iff.mp cw2
  have hw4 : IsBool input_write4 := mul_one_sub_eq_zero_iff.mp cw4
  have hw : IsBool (input_write2 + input_write4) := mul_one_sub_eq_zero_iff.mp cw
  rcases hb with rfl | rfl
  · simp [IsBool]
  have hc1 : CountUpTo muMax (1 : F p) := countUpTo_one
  have hd0 := g_d0 hc1
  have hd1 := g_d1 hc1
  obtain ⟨hkey, -⟩ := g_tok hc1
  obtain ⟨ho0, ho1⟩ := g_o01 hc1
  obtain ⟨ho2, ho3⟩ := g_o23 hc1
  obtain ⟨ho4, ho5⟩ := g_o45 hc1
  obtain ⟨ho6, ho7⟩ := g_o67 hc1
  obtain ⟨hv0, hv1⟩ := g_v01 hc1
  obtain ⟨hv2, hv3⟩ := g_v23 hc1
  clear g_d0 g_d1 g_tok g_o01 g_o23 g_o45 g_o67 g_v01 g_v23
  have hold : ∀ b ∈ [input_o0, input_o1, input_o2, input_o3, input_o4, input_o5, input_o6,
      input_o7], b.val < 2^8 := by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) <;> assumption
  have hval : ∀ b ∈ [input_v0, input_v1, input_v2, input_v3], b.val < 2^8 := by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro b (rfl | rfl | rfl | rfl) <;> assumption
  have hsteps := MemWord.stepsForward (ts := input_ts) hd0 hd1
  obtain ⟨o, ho, ekey, eoff⟩ : ∃ o : ℕ, o < 8 ∧
      input_addrLo - input_off1 - 2 * input_off2 - 3 * input_off3 - 4 * input_off4
        - 5 * input_off5 - 6 * input_off6 - 7 * input_off7 = input_addrLo - (o : F p) ∧
      (input_off0 = (if o = 0 then 1 else 0) ∧ input_off1 = (if o = 1 then 1 else 0) ∧ input_off2 = (if o = 2 then 1 else 0) ∧ input_off3 = (if o = 3 then 1 else 0) ∧ input_off4 = (if o = 4 then 1 else 0) ∧ input_off5 = (if o = 5 then 1 else 0) ∧ input_off6 = (if o = 6 then 1 else 0) ∧ input_off7 = (if o = 7 then 1 else 0)) := by
    have hs : input_off0 + input_off1 + input_off2 + input_off3 + input_off4 + input_off5
        + input_off6 + input_off7 = 1 := sub_eq_zero.mp csum
    rcases MemWord.onehot8 (mul_one_sub_eq_zero_iff.mp c0) (mul_one_sub_eq_zero_iff.mp c1)
      (mul_one_sub_eq_zero_iff.mp c2) (mul_one_sub_eq_zero_iff.mp c3)
      (mul_one_sub_eq_zero_iff.mp c4) (mul_one_sub_eq_zero_iff.mp c5)
      (mul_one_sub_eq_zero_iff.mp c6) (mul_one_sub_eq_zero_iff.mp c7) hs with
      h | h | h | h | h | h | h | h <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ := h
    · exact ⟨0, by norm_num, by simp, by simp⟩
    · exact ⟨1, by norm_num, by simp, by simp⟩
    · exact ⟨2, by norm_num, by simp, by simp⟩
    · exact ⟨3, by norm_num, by simp, by simp⟩
    · exact ⟨4, by norm_num, by simp, by simp⟩
    · exact ⟨5, by norm_num, by simp, by simp⟩
    · exact ⟨6, by norm_num, by simp, by simp⟩
    · exact ⟨7, by norm_num, by simp, by simp⟩
  rw [ekey] at hkey ⊢
  have hoff : input_addrLo.val % 8 = o := MemWord.offset_of_key ho hkey.1 hkey.2.1
  clear ekey c0 c1 c2 c3 c4 c5 c6 c7 csum cwm cmu cw2 cw4 cw
  suffices h : ∃ w, 1 + input_write2.val + 3 * input_write4.val = w ∧ Stores
      (⟨input_addrLo, input_addrHi, input_ts, input_off0, input_off1, input_off2, input_off3,
      input_off4, input_off5, input_off6, input_off7, input_write2, input_write4, input_o0,
      input_o1, input_o2, input_o3, input_o4, input_o5, input_o6, input_o7, input_v0, input_v1,
      input_v2, input_v3, input_valueHi, input_newLo, input_newHi, input_d0, input_d1, 1⟩ :
      Row (F p)) o w by
    obtain ⟨w, hwd, hS⟩ := h
    have hS' : Stores (⟨input_addrLo, input_addrHi, input_ts, input_off0, input_off1, input_off2, input_off3,
      input_off4, input_off5, input_off6, input_off7, input_write2, input_write4, input_o0,
      input_o1, input_o2, input_o3, input_o4, input_o5, input_o6, input_o7, input_v0, input_v1,
      input_v2, input_v3, input_valueHi, input_newLo, input_newHi, input_d0, input_d1, 1⟩ :
      Row (F p))
        (offset (⟨input_addrLo, input_addrHi, input_ts, input_off0, input_off1, input_off2, input_off3,
      input_off4, input_off5, input_off6, input_off7, input_write2, input_write4, input_o0,
      input_o1, input_o2, input_o3, input_o4, input_o5, input_o6, input_o7, input_v0, input_v1,
      input_v2, input_v3, input_valueHi, input_newLo, input_newHi, input_d0, input_d1, 1⟩ :
      Row (F p)))
        (width (⟨input_addrLo, input_addrHi, input_ts, input_off0, input_off1, input_off2, input_off3,
      input_off4, input_off5, input_off6, input_off7, input_write2, input_write4, input_o0,
      input_o1, input_o2, input_o3, input_o4, input_o5, input_o6, input_o7, input_v0, input_v1,
      input_v2, input_v3, input_valueHi, input_newLo, input_newHi, input_d0, input_d1, 1⟩ :
      Row (F p))) := by
      rw [show offset (⟨input_addrLo, input_addrHi, input_ts, input_off0, input_off1, input_off2, input_off3,
      input_off4, input_off5, input_off6, input_off7, input_write2, input_write4, input_o0,
      input_o1, input_o2, input_o3, input_o4, input_o5, input_o6, input_o7, input_v0, input_v1,
      input_v2, input_v3, input_valueHi, input_newLo, input_newHi, input_d0, input_d1, 1⟩ :
      Row (F p)) = o from hoff,
        show width (⟨input_addrLo, input_addrHi, input_ts, input_off0, input_off1, input_off2, input_off3,
      input_off4, input_off5, input_off6, input_off7, input_write2, input_write4, input_o0,
      input_o1, input_o2, input_o3, input_o4, input_o5, input_o6, input_o7, input_v0, input_v1,
      input_v2, input_v3, input_valueHi, input_newLo, input_newHi, input_d0, input_d1, 1⟩ :
      Row (F p)) = w from hwd]
      exact hS
    exact ⟨⟨Or.inr rfl, fun _ => hS'⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      fun _ => ⟨hkey, hS.isWord⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      Or.inr hc1, by simp⟩
  obtain ⟨e0, e1, e2, e3, e4, e5, e6, e7⟩ := eoff
  rcases MemWord.not_both hw2 hw4 hw with h | h | h <;> obtain ⟨rfl, rfl⟩ := h
  · refine ⟨1, by simp, ?_⟩
    interval_cases o <;> simp at e0 e1 e2 e3 e4 e5 e6 e7 <;> subst_vars <;>
      exact ⟨hsteps, hw2, hw4, hw, by norm_num, hold, hval,
        by simp [storedAt, old, value]; linear_combination clo,
        by simp [storedAt, old, value]; linear_combination chi⟩
  · refine ⟨2, by simp [val_one_eq], ?_⟩
    interval_cases o <;> simp at e0 e1 e2 e3 e4 e5 e6 e7 <;> subst_vars <;>
      first
      | (simp at cwin2; done)
      | exact ⟨hsteps, hw2, hw4, hw, by norm_num, hold, hval,
          by simp [storedAt, old, value]; linear_combination clo,
          by simp [storedAt, old, value]; linear_combination chi⟩
  · refine ⟨4, by simp [val_one_eq], ?_⟩
    interval_cases o <;> simp at e0 e1 e2 e3 e4 e5 e6 e7 <;> subst_vars <;>
      first
      | (simp at cwin4; done)
      | exact ⟨hsteps, hw2, hw4, hw, by norm_num, hold, hval,
          by simp [storedAt, old, value]; linear_combination clo,
          by simp [storedAt, old, value]; linear_combination chi⟩

set_option maxHeartbeats 2000000 in
theorem completeness :
    GeneralFormalCircuit.Completeness (F p) (Input := Row) (Output := unit) main
      (fun r _ _ => Honest r) (fun _ _ _ => True) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, Honest, keyLo, oldLo,
    oldHi, valueLo, MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
    Bitwise.isHalfTable, Bitwise.areBytesTable]
  clear h_input
  obtain ⟨hb, hpad, hstore⟩ := h_assumptions
  rcases hb with rfl | rfl
  · obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
      rfl, rfl, rfl⟩ := hpad rfl
    simp [not_countUpTo_zero]
  obtain ⟨o, ho, e0, e1, e2, e3, e4, e5, e6, e7, hd0, hd1, hkey,
    ⟨-, hw2, hw4, hw, hin, hold, hval, hlo, hhi⟩⟩ := hstore one_ne_zero
  clear hpad
  dsimp only [width, old, value] at e0 e1 e2 e3 e4 e5 e6 e7 hd0 hd1 hkey hw2 hw4 hw
  dsimp only [width, old, value] at hin hold hval hlo hhi
  have ho0 := hold input_o0 (by simp)
  have ho1 := hold input_o1 (by simp)
  have ho2 := hold input_o2 (by simp)
  have ho3 := hold input_o3 (by simp)
  have ho4 := hold input_o4 (by simp)
  have ho5 := hold input_o5 (by simp)
  have ho6 := hold input_o6 (by simp)
  have ho7 := hold input_o7 (by simp)
  have hv0 := hval input_v0 (by simp)
  have hv1 := hval input_v1 (by simp)
  have hv2 := hval input_v2 (by simp)
  have hv3 := hval input_v3 (by simp)
  have hword : MemWord.IsWord (input_o0 + 256 * input_o1 + 65536 * input_o2 + 16777216 * input_o3)
      (input_o4 + 256 * input_o5 + 65536 * input_o6 + 16777216 * input_o7) :=
    ⟨MemWord.half_of_bytes ho0 ho1 ho2 ho3, MemWord.half_of_bytes ho4 ho5 ho6 ho7⟩
  clear hold hval
  norm_num at hd0 hd1 ho0 ho1 ho2 ho3 ho4 ho5 ho6 ho7 hv0 hv1 hv2 hv3
  rcases MemWord.not_both hw2 hw4 hw with h | h | h <;> obtain ⟨rfl, rfl⟩ := h <;>
    interval_cases o
  all_goals simp [val_one_eq, storedAt] at e0 e1 e2 e3 e4 e5 e6 e7 hin hlo hhi hkey
  all_goals subst_vars
  all_goals simp [countUpTo_one, *]
  all_goals first | (refine ⟨?_, ?_⟩ <;> ring) | ring

def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEM_STOREW"
  main
  elaborated
  Assumptions _ _ := True
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements := requirements
  requirementsChannelsLawful
  soundness
  completeness

end LambdaVM.MEM_STOREW
