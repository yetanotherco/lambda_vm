module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.MemoryOp
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEM_STORE2W (`prover/src/tables/mem_store2w.rs`)

A 2-, 4- or 8-byte store across a word boundary. The row splits both old words and the
register into checked bytes; each new word is the old one with the bytes from the offset
replaced. The second word's key is the first plus 8, as in MEM_LOAD2W.
-/

namespace LambdaVM.MEM_STORE2W

open LambdaVM.Bitwise (AreBytes)
open LambdaVM.MemWord (IsHalfC StepsForward)

/-- The address, the timestamp, the one-hot offset and the width flags. -/
structure Access (F : Type) where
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
  write8 : F
deriving ProvableStruct

/-- The two words' sixteen bytes before the store, the first word's first. -/
structure Words (F : Type) where
  o0 : F
  o1 : F
  o2 : F
  o3 : F
  o4 : F
  o5 : F
  o6 : F
  o7 : F
  o8 : F
  o9 : F
  o10 : F
  o11 : F
  o12 : F
  o13 : F
  o14 : F
  o15 : F
deriving ProvableStruct

/-- The register's bytes, the two new words, the two steps, and the flags. -/
structure Written (F : Type) where
  v0 : F
  v1 : F
  v2 : F
  v3 : F
  v4 : F
  v5 : F
  v6 : F
  v7 : F
  new1Lo : F
  new1Hi : F
  new2Lo : F
  new2Hi : F
  d0 : F
  d1 : F
  e0 : F
  e1 : F
  mu : F
  carry : F
deriving ProvableStruct

structure Row (F : Type) where
  a : Access F
  w : Words F
  x : Written F
deriving ProvableStruct

abbrev AreBytesC : RawChannel (F p) := AreBytes.counted muMax

section
variable (r : Var Row (F p))

def keyLo : Expression (F p) :=
  r.a.addrLo - r.a.off1 - 2 * r.a.off2 - 3 * r.a.off3 - 4 * r.a.off4 - 5 * r.a.off5
    - 6 * r.a.off6 - 7 * r.a.off7

def keyLo2 : Expression (F p) := keyLo r + 8 - 4294967296 * r.x.carry

def old0Lo : Expression (F p) := r.w.o0 + 256 * r.w.o1 + 65536 * r.w.o2 + 16777216 * r.w.o3
def old0Hi : Expression (F p) := r.w.o4 + 256 * r.w.o5 + 65536 * r.w.o6 + 16777216 * r.w.o7
def old1Lo : Expression (F p) := r.w.o8 + 256 * r.w.o9 + 65536 * r.w.o10 + 16777216 * r.w.o11
def old1Hi : Expression (F p) :=
  r.w.o12 + 256 * r.w.o13 + 65536 * r.w.o14 + 16777216 * r.w.o15
def valueLo : Expression (F p) := r.x.v0 + 256 * r.x.v1 + 65536 * r.x.v2 + 16777216 * r.x.v3
def valueHi : Expression (F p) := r.x.v4 + 256 * r.x.v5 + 65536 * r.x.v6 + 16777216 * r.x.v7

def main : Circuit (F p) Unit := do
  isBit r.a.off0
  isBit r.a.off1
  isBit r.a.off2
  isBit r.a.off3
  isBit r.a.off4
  isBit r.a.off5
  isBit r.a.off6
  isBit r.a.off7
  assertZero (r.a.off0 + r.a.off1 + r.a.off2 + r.a.off3 + r.a.off4 + r.a.off5 + r.a.off6
    + r.a.off7 - r.x.mu)
  isBit r.a.write2
  isBit r.a.write4
  isBit r.a.write8
  assertZero (r.a.write2 + r.a.write4 + r.a.write8 - r.x.mu)
  -- the access crosses into the second word
  assertZero (r.a.write2
    * (r.a.off0 + r.a.off1 + r.a.off2 + r.a.off3 + r.a.off4 + r.a.off5 + r.a.off6))
  assertZero (r.a.write4 * (r.a.off0 + r.a.off1 + r.a.off2 + r.a.off3 + r.a.off4))
  assertZero (r.a.write8 * r.a.off0)
  -- each new half: the old half with the written bytes replaced
  assertZero (r.x.new1Lo - (r.w.o0 + 256 * r.w.o1 + 65536 * r.w.o2 + 16777216 * r.w.o3)
    - ((r.a.off0 * (r.x.v0 - r.w.o0) + 256 * r.a.off1 * (r.x.v0 - r.w.o1) +
        65536 * r.a.off2 * (r.x.v0 - r.w.o2) + 16777216 * r.a.off3 * (r.x.v0 - r.w.o3) +
        256 * r.a.off0 * (r.x.v1 - r.w.o1) + 65536 * r.a.off1 * (r.x.v1 - r.w.o2) +
        16777216 * r.a.off2 * (r.x.v1 - r.w.o3))
      + (r.a.write4 + r.a.write8) * (65536 * r.a.off0 * (r.x.v2 - r.w.o2) + 16777216 * r.a.off1 * (r.x.v2 - r.w.o3) +
        16777216 * r.a.off0 * (r.x.v3 - r.w.o3))))
  assertZero (r.x.new1Hi - (r.w.o4 + 256 * r.w.o5 + 65536 * r.w.o6 + 16777216 * r.w.o7)
    - ((r.a.off4 * (r.x.v0 - r.w.o4) + 256 * r.a.off5 * (r.x.v0 - r.w.o5) +
        65536 * r.a.off6 * (r.x.v0 - r.w.o6) + 16777216 * r.a.off7 * (r.x.v0 - r.w.o7) +
        r.a.off3 * (r.x.v1 - r.w.o4) + 256 * r.a.off4 * (r.x.v1 - r.w.o5) +
        65536 * r.a.off5 * (r.x.v1 - r.w.o6) + 16777216 * r.a.off6 * (r.x.v1 - r.w.o7))
      + (r.a.write4 + r.a.write8) * (r.a.off2 * (r.x.v2 - r.w.o4) + 256 * r.a.off3 * (r.x.v2 - r.w.o5) +
        65536 * r.a.off4 * (r.x.v2 - r.w.o6) + 16777216 * r.a.off5 * (r.x.v2 - r.w.o7) +
        r.a.off1 * (r.x.v3 - r.w.o4) + 256 * r.a.off2 * (r.x.v3 - r.w.o5) +
        65536 * r.a.off3 * (r.x.v3 - r.w.o6) + 16777216 * r.a.off4 * (r.x.v3 - r.w.o7))
      + r.a.write8 * (r.a.off0 * (r.x.v4 - r.w.o4) + 256 * r.a.off1 * (r.x.v4 - r.w.o5) +
        65536 * r.a.off2 * (r.x.v4 - r.w.o6) + 16777216 * r.a.off3 * (r.x.v4 - r.w.o7) +
        256 * r.a.off0 * (r.x.v5 - r.w.o5) + 65536 * r.a.off1 * (r.x.v5 - r.w.o6) +
        16777216 * r.a.off2 * (r.x.v5 - r.w.o7) + 65536 * r.a.off0 * (r.x.v6 - r.w.o6) +
        16777216 * r.a.off1 * (r.x.v6 - r.w.o7) + 16777216 * r.a.off0 * (r.x.v7 - r.w.o7))))
  assertZero (r.x.new2Lo - (r.w.o8 + 256 * r.w.o9 + 65536 * r.w.o10 + 16777216 * r.w.o11)
    - ((r.a.off7 * (r.x.v1 - r.w.o8))
      + (r.a.write4 + r.a.write8) * (r.a.off6 * (r.x.v2 - r.w.o8) + 256 * r.a.off7 * (r.x.v2 - r.w.o9) +
        r.a.off5 * (r.x.v3 - r.w.o8) + 256 * r.a.off6 * (r.x.v3 - r.w.o9) +
        65536 * r.a.off7 * (r.x.v3 - r.w.o10))
      + r.a.write8 * (r.a.off4 * (r.x.v4 - r.w.o8) + 256 * r.a.off5 * (r.x.v4 - r.w.o9) +
        65536 * r.a.off6 * (r.x.v4 - r.w.o10) + 16777216 * r.a.off7 * (r.x.v4 - r.w.o11) +
        r.a.off3 * (r.x.v5 - r.w.o8) + 256 * r.a.off4 * (r.x.v5 - r.w.o9) +
        65536 * r.a.off5 * (r.x.v5 - r.w.o10) + 16777216 * r.a.off6 * (r.x.v5 - r.w.o11) +
        r.a.off2 * (r.x.v6 - r.w.o8) + 256 * r.a.off3 * (r.x.v6 - r.w.o9) +
        65536 * r.a.off4 * (r.x.v6 - r.w.o10) + 16777216 * r.a.off5 * (r.x.v6 - r.w.o11) +
        r.a.off1 * (r.x.v7 - r.w.o8) + 256 * r.a.off2 * (r.x.v7 - r.w.o9) +
        65536 * r.a.off3 * (r.x.v7 - r.w.o10) + 16777216 * r.a.off4 * (r.x.v7 - r.w.o11))))
  assertZero (r.x.new2Hi - (r.w.o12 + 256 * r.w.o13 + 65536 * r.w.o14 + 16777216 * r.w.o15)
    - (r.a.write8 * (r.a.off7 * (r.x.v5 - r.w.o12) + r.a.off6 * (r.x.v6 - r.w.o12) +
        256 * r.a.off7 * (r.x.v6 - r.w.o13) + r.a.off5 * (r.x.v7 - r.w.o12) +
        256 * r.a.off6 * (r.x.v7 - r.w.o13) + 65536 * r.a.off7 * (r.x.v7 - r.w.o14))))
  isBit r.x.mu
  isBit r.x.carry
  assertZero (r.x.carry * (keyLo r - 4294967288))
  MemWord.check r.x.mu (keyLo r) r.a.addrHi r.a.ts (old0Lo r) (old0Hi r) r.x.new1Lo r.x.new1Hi
    r.x.d0 r.x.d1
  MemWord.check r.x.mu (keyLo2 r) (r.a.addrHi + r.x.carry) r.a.ts (old1Lo r) (old1Hi r)
    r.x.new2Lo r.x.new2Hi r.x.e0 r.x.e1
  AreBytes.pullUpTo muMax r.x.mu (r.w.o0, r.w.o1)
  AreBytes.pullUpTo muMax r.x.mu (r.w.o2, r.w.o3)
  AreBytes.pullUpTo muMax r.x.mu (r.w.o4, r.w.o5)
  AreBytes.pullUpTo muMax r.x.mu (r.w.o6, r.w.o7)
  AreBytes.pullUpTo muMax r.x.mu (r.w.o8, r.w.o9)
  AreBytes.pullUpTo muMax r.x.mu (r.w.o10, r.w.o11)
  AreBytes.pullUpTo muMax r.x.mu (r.w.o12, r.w.o13)
  AreBytes.pullUpTo muMax r.x.mu (r.w.o14, r.w.o15)
  AreBytes.pullUpTo muMax r.x.mu (r.x.v0, r.x.v1)
  AreBytes.pullUpTo muMax r.x.mu (r.x.v2, r.x.v3)
  AreBytes.pullUpTo muMax r.x.mu (r.x.v4, r.x.v5)
  AreBytes.pullUpTo muMax r.x.mu (r.x.v6, r.x.v7)
  MemoryOp.channel.emitUpTo muMax r.x.mu
    ⟨r.a.ts, 0, r.a.addrLo, r.a.addrHi, valueLo r, valueHi r,
      1 + 4 * r.a.write2 + 8 * r.a.write4 + 16 * r.a.write8, 0, 0⟩

end

/-- The address's offset in its first word. -/
def offset (r : Row (F p)) : ℕ := r.a.addrLo.val % 8

/-- The bytes written: 2, 4 or 8. -/
def width (r : Row (F p)) : ℕ := 2 * r.a.write2.val + 4 * r.a.write4.val + 8 * r.a.write8.val

def old (r : Row (F p)) : List (F p) :=
  [r.w.o0, r.w.o1, r.w.o2, r.w.o3, r.w.o4, r.w.o5, r.w.o6, r.w.o7, r.w.o8, r.w.o9, r.w.o10,
    r.w.o11, r.w.o12, r.w.o13, r.w.o14, r.w.o15]

def value (r : Row (F p)) : List (F p) :=
  [r.x.v0, r.x.v1, r.x.v2, r.x.v3, r.x.v4, r.x.v5, r.x.v6, r.x.v7]

/-- Byte `i` of the two words after `w` bytes of `value` are written at offset `o`. -/
def storedAt (o w : ℕ) (old value : List (F p)) (i : ℕ) : F p :=
  if o ≤ i ∧ i < o + w then value.getD (i - o) 0 else old.getD i 0

lemma storedAt_lt {o w : ℕ} {old value : List (F p)} (ho : ∀ b ∈ old, b.val < 2^8)
    (hv : ∀ b ∈ value, b.val < 2^8) (i : ℕ) : (storedAt o w old value i).val < 2^8 := by
  unfold storedAt
  split
  · exact MemWord.getD_lt hv _
  · exact MemWord.getD_lt ho _

/-- What a crossing store of `w` bytes at offset `o` writes: the two old words with the
bytes from the offset replaced by the register's; and the second word is the next one. -/
structure Stores (r : Row (F p)) (o w : ℕ) : Prop where
  steps1 : StepsForward r.a.ts r.x.d0 r.x.d1
  steps2 : StepsForward r.a.ts r.x.e0 r.x.e1
  crosses : 8 < o + w
  wle : w ≤ 8
  oldBytes : ∀ b ∈ old r, b.val < 2^8
  valueBytes : ∀ b ∈ value r, b.val < 2^8
  new1Lo : r.x.new1Lo = storedAt o w (old r) (value r) 0 + 256 * storedAt o w (old r) (value r) 1 + 65536 * storedAt o w (old r) (value r) 2 + 16777216 * storedAt o w (old r) (value r) 3
  new1Hi : r.x.new1Hi = storedAt o w (old r) (value r) 4 + 256 * storedAt o w (old r) (value r) 5 + 65536 * storedAt o w (old r) (value r) 6 + 16777216 * storedAt o w (old r) (value r) 7
  new2Lo : r.x.new2Lo = storedAt o w (old r) (value r) 8 + 256 * storedAt o w (old r) (value r) 9 + 65536 * storedAt o w (old r) (value r) 10 + 16777216 * storedAt o w (old r) (value r) 11
  new2Hi : r.x.new2Hi = storedAt o w (old r) (value r) 12 + 256 * storedAt o w (old r) (value r) 13 + 65536 * storedAt o w (old r) (value r) 14 + 16777216 * storedAt o w (old r) (value r) 15
  carry : IsBool r.x.carry
  next : (r.a.addrLo - (o : F p) + 8 - 4294967296 * r.x.carry).val
      + 2^32 * (r.a.addrHi + r.x.carry).val
    = (r.a.addrLo - (o : F p)).val + 2^32 * r.a.addrHi.val + 8

/-- Both words a store writes are two 32-bit halves. -/
lemma Stores.isWord {r : Row (F p)} {o w : ℕ} (h : Stores r o w) :
    MemWord.IsWord r.x.new1Lo r.x.new1Hi ∧ MemWord.IsWord r.x.new2Lo r.x.new2Hi := by
  have hs := storedAt_lt (o := o) (w := w) h.oldBytes h.valueBytes
  rw [MemWord.IsWord, MemWord.IsWord, h.new1Lo, h.new1Hi, h.new2Lo, h.new2Hi]
  exact ⟨⟨MemWord.half_of_bytes (hs 0) (hs 1) (hs 2) (hs 3),
    MemWord.half_of_bytes (hs 4) (hs 5) (hs 6) (hs 7)⟩,
    MemWord.half_of_bytes (hs 8) (hs 9) (hs 10) (hs 11),
    MemWord.half_of_bytes (hs 12) (hs 13) (hs 14) (hs 15)⟩

def RowSpec (r : Row (F p)) : Prop :=
  IsBool r.x.mu ∧ (r.x.mu ≠ 0 → Stores r (offset r) (width r))

/-- An honest store at offset `o`. -/
structure HonestStore (r : Row (F p)) (o : ℕ) : Prop where
  ho : o < 8
  off0 : r.a.off0 = if o = 0 then 1 else 0
  off1 : r.a.off1 = if o = 1 then 1 else 0
  off2 : r.a.off2 = if o = 2 then 1 else 0
  off3 : r.a.off3 = if o = 3 then 1 else 0
  off4 : r.a.off4 = if o = 4 then 1 else 0
  off5 : r.a.off5 = if o = 5 then 1 else 0
  off6 : r.a.off6 = if o = 6 then 1 else 0
  off7 : r.a.off7 = if o = 7 then 1 else 0
  d0 : r.x.d0.val < 2^16
  d1 : r.x.d1.val < 2^16
  e0 : r.x.e0.val < 2^16
  e1 : r.x.e1.val < 2^16
  key1 : MemWord.KeyOk (r.a.addrLo - (o : F p)) r.a.addrHi
  key2 : MemWord.KeyOk (r.a.addrLo - (o : F p) + 8 - 4294967296 * r.x.carry)
    (r.a.addrHi + r.x.carry)
  carryAt : r.x.carry * (r.a.addrLo - (o : F p) - 4294967288) = 0
  write2 : IsBool r.a.write2
  write4 : IsBool r.a.write4
  write8 : IsBool r.a.write8
  one : r.a.write2 + r.a.write4 + r.a.write8 = 1
  stores : Stores r o (width r)

/-- The honest prover's row: all-zero padding, or an honest store. -/
def Honest (r : Row (F p)) : Prop :=
  IsBool r.x.mu ∧
  (r.x.mu = 0 → r.a.off0 = 0 ∧ r.a.off1 = 0 ∧ r.a.off2 = 0 ∧ r.a.off3 = 0 ∧ r.a.off4 = 0 ∧
    r.a.off5 = 0 ∧ r.a.off6 = 0 ∧ r.a.off7 = 0 ∧ r.a.write2 = 0 ∧ r.a.write4 = 0 ∧
    r.a.write8 = 0 ∧ old r = List.replicate 16 0 ∧ r.x.new1Lo = 0 ∧ r.x.new1Hi = 0 ∧
    r.x.new2Lo = 0 ∧ r.x.new2Hi = 0 ∧ r.x.carry = 0) ∧
  (r.x.mu ≠ 0 → ∃ o, HonestStore r o)

@[reducible]
instance elaborated : ElaboratedCircuit (F p) Row unit main := by elaborate_circuit

def requirements : List (RawChannel (F p)) :=
  [IsHalfC, AreBytesC, MemWord.channelC, MemoryOp.channelC]

theorem requirementsChannelsLawful (input : Var Row (F p)) (offset : ℕ) :
    ((main input).operations offset).RequirementsChannelsLawful
      elaborated.channelsWithGuarantees requirements := by
  obtain ⟨⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _⟩,
    ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩,
    ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩⟩ := input
  simp only [circuit_norm, main, requirements, MemWord.check, MemWord.channelC, IsHalfC,
    AreBytesC, MemoryOp.channelC, isBit, MemWord.channel, MemoryOp.channel,
    Bitwise.IsHalf, Bitwise.AreBytes]
  intro channel h
  tauto

set_option linter.unusedSimpArgs false in
set_option maxHeartbeats 4000000 in
theorem soundness :
    GeneralFormalCircuit.Soundness (F p) (Input := Row) (Output := unit) main
      (fun _ _ => True) (fun r _ _ => RowSpec r) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, RowSpec, keyLo, keyLo2,
    old0Lo, old0Hi, old1Lo, old1Hi, valueLo, valueHi, MemWord.channel, MemWord.Guarantees,
    MemoryOp.channel, MemoryOp.Guarantees, Bitwise.isHalfTable, Bitwise.areBytesTable]
  clear h_input
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cw2, cw4, cw8, cws, cx2, cx4, cx8, cn0, cn1, cn2,
    cn3, cmu, ccb, ccar, g_d0, g_d1, g_tok1, g_e0, g_e1, g_tok2, g_o0, g_o2, g_o4, g_o6, g_o8,
    g_o10, g_o12, g_o14, g_v0, g_v2, g_v4, g_v6⟩ := h_holds
  have hb : IsBool input_x_mu := mul_one_sub_eq_zero_iff.mp cmu
  have hw2 : IsBool input_a_write2 := mul_one_sub_eq_zero_iff.mp cw2
  have hw4 : IsBool input_a_write4 := mul_one_sub_eq_zero_iff.mp cw4
  have hw8 : IsBool input_a_write8 := mul_one_sub_eq_zero_iff.mp cw8
  have hcb : IsBool input_x_carry := mul_one_sub_eq_zero_iff.mp ccb
  rcases hb with rfl | rfl
  · simp [IsBool]
  have hc1 : CountUpTo muMax (1 : F p) := countUpTo_one
  have hs1 := MemWord.stepsForward (ts := input_a_ts) (g_d0 hc1) (g_d1 hc1)
  have hs2 := MemWord.stepsForward (ts := input_a_ts) (g_e0 hc1) (g_e1 hc1)
  obtain ⟨hkey1, -⟩ := g_tok1 hc1
  obtain ⟨hkey2, -⟩ := g_tok2 hc1
  obtain ⟨ho0, ho1⟩ := g_o0 hc1
  obtain ⟨ho2, ho3⟩ := g_o2 hc1
  obtain ⟨ho4, ho5⟩ := g_o4 hc1
  obtain ⟨ho6, ho7⟩ := g_o6 hc1
  obtain ⟨ho8, ho9⟩ := g_o8 hc1
  obtain ⟨ho10, ho11⟩ := g_o10 hc1
  obtain ⟨ho12, ho13⟩ := g_o12 hc1
  obtain ⟨ho14, ho15⟩ := g_o14 hc1
  obtain ⟨hv0, hv1⟩ := g_v0 hc1
  obtain ⟨hv2, hv3⟩ := g_v2 hc1
  obtain ⟨hv4, hv5⟩ := g_v4 hc1
  obtain ⟨hv6, hv7⟩ := g_v6 hc1
  clear g_d0 g_d1 g_e0 g_e1 g_tok1 g_tok2 g_o0 g_o2 g_o4 g_o6 g_o8 g_o10 g_o12 g_o14 g_v0 g_v2
    g_v4 g_v6
  have hold : ∀ b ∈ [input_w_o0, input_w_o1, input_w_o2, input_w_o3, input_w_o4, input_w_o5, input_w_o6,
      input_w_o7, input_w_o8, input_w_o9, input_w_o10, input_w_o11, input_w_o12, input_w_o13,
      input_w_o14, input_w_o15], b.val < 2^8 := by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      | rfl | rfl) <;> assumption
  have hval : ∀ b ∈ [input_x_v0, input_x_v1, input_x_v2, input_x_v3, input_x_v4, input_x_v5,
      input_x_v6, input_x_v7], b.val < 2^8 := by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) <;> assumption
  obtain ⟨o, ho, ekey, eoff⟩ : ∃ o : ℕ, o < 8 ∧
      input_a_addrLo - input_a_off1 - 2 * input_a_off2 - 3 * input_a_off3 - 4 * input_a_off4
        - 5 * input_a_off5 - 6 * input_a_off6 - 7 * input_a_off7 = input_a_addrLo - (o : F p) ∧
      (input_a_off0 = (if o = 0 then 1 else 0) ∧
      input_a_off1 = (if o = 1 then 1 else 0) ∧
      input_a_off2 = (if o = 2 then 1 else 0) ∧
      input_a_off3 = (if o = 3 then 1 else 0) ∧
      input_a_off4 = (if o = 4 then 1 else 0) ∧
      input_a_off5 = (if o = 5 then 1 else 0) ∧
      input_a_off6 = (if o = 6 then 1 else 0) ∧
      input_a_off7 = (if o = 7 then 1 else 0)) := by
    have hs : input_a_off0 + input_a_off1 + input_a_off2 + input_a_off3 + input_a_off4 + input_a_off5
        + input_a_off6 + input_a_off7 = 1 := sub_eq_zero.mp csum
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
  rw [ekey] at hkey1 hkey2 ccar ⊢
  have hoff : input_a_addrLo.val % 8 = o := MemWord.offset_of_key ho hkey1.1 hkey1.2.1
  have hnext := MemWord.next_key hkey1.1 hkey1.2.2 hcb ccar hkey2.1
  have hone : input_a_write2 + input_a_write4 + input_a_write8 = 1 := sub_eq_zero.mp cws
  clear ekey c0 c1 c2 c3 c4 c5 c6 c7 csum cmu cw2 cw4 cw8 cws ccb ccar
  suffices h : ∃ w, 2 * input_a_write2.val + 4 * input_a_write4.val + 8 * input_a_write8.val = w ∧
      Stores
      (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_write2,
      input_a_write4, input_a_write8⟩,
      ⟨input_w_o0, input_w_o1, input_w_o2, input_w_o3, input_w_o4, input_w_o5, input_w_o6,
      input_w_o7, input_w_o8, input_w_o9, input_w_o10, input_w_o11, input_w_o12, input_w_o13,
      input_w_o14, input_w_o15⟩,
      ⟨input_x_v0, input_x_v1, input_x_v2, input_x_v3, input_x_v4, input_x_v5, input_x_v6,
      input_x_v7, input_x_new1Lo, input_x_new1Hi, input_x_new2Lo, input_x_new2Hi, input_x_d0,
      input_x_d1, input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)) o w by
    obtain ⟨w, hwd, hS⟩ := h
    have hS' : Stores
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_write2,
      input_a_write4, input_a_write8⟩,
      ⟨input_w_o0, input_w_o1, input_w_o2, input_w_o3, input_w_o4, input_w_o5, input_w_o6,
      input_w_o7, input_w_o8, input_w_o9, input_w_o10, input_w_o11, input_w_o12, input_w_o13,
      input_w_o14, input_w_o15⟩,
      ⟨input_x_v0, input_x_v1, input_x_v2, input_x_v3, input_x_v4, input_x_v5, input_x_v6,
      input_x_v7, input_x_new1Lo, input_x_new1Hi, input_x_new2Lo, input_x_new2Hi, input_x_d0,
      input_x_d1, input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p))
        (offset
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_write2,
      input_a_write4, input_a_write8⟩,
      ⟨input_w_o0, input_w_o1, input_w_o2, input_w_o3, input_w_o4, input_w_o5, input_w_o6,
      input_w_o7, input_w_o8, input_w_o9, input_w_o10, input_w_o11, input_w_o12, input_w_o13,
      input_w_o14, input_w_o15⟩,
      ⟨input_x_v0, input_x_v1, input_x_v2, input_x_v3, input_x_v4, input_x_v5, input_x_v6,
      input_x_v7, input_x_new1Lo, input_x_new1Hi, input_x_new2Lo, input_x_new2Hi, input_x_d0,
      input_x_d1, input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)))
        (width
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_write2,
      input_a_write4, input_a_write8⟩,
      ⟨input_w_o0, input_w_o1, input_w_o2, input_w_o3, input_w_o4, input_w_o5, input_w_o6,
      input_w_o7, input_w_o8, input_w_o9, input_w_o10, input_w_o11, input_w_o12, input_w_o13,
      input_w_o14, input_w_o15⟩,
      ⟨input_x_v0, input_x_v1, input_x_v2, input_x_v3, input_x_v4, input_x_v5, input_x_v6,
      input_x_v7, input_x_new1Lo, input_x_new1Hi, input_x_new2Lo, input_x_new2Hi, input_x_d0,
      input_x_d1, input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p))) := by
      rw [show offset
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_write2,
      input_a_write4, input_a_write8⟩,
      ⟨input_w_o0, input_w_o1, input_w_o2, input_w_o3, input_w_o4, input_w_o5, input_w_o6,
      input_w_o7, input_w_o8, input_w_o9, input_w_o10, input_w_o11, input_w_o12, input_w_o13,
      input_w_o14, input_w_o15⟩,
      ⟨input_x_v0, input_x_v1, input_x_v2, input_x_v3, input_x_v4, input_x_v5, input_x_v6,
      input_x_v7, input_x_new1Lo, input_x_new1Hi, input_x_new2Lo, input_x_new2Hi, input_x_d0,
      input_x_d1, input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)) = o from hoff,
        show width
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_write2,
      input_a_write4, input_a_write8⟩,
      ⟨input_w_o0, input_w_o1, input_w_o2, input_w_o3, input_w_o4, input_w_o5, input_w_o6,
      input_w_o7, input_w_o8, input_w_o9, input_w_o10, input_w_o11, input_w_o12, input_w_o13,
      input_w_o14, input_w_o15⟩,
      ⟨input_x_v0, input_x_v1, input_x_v2, input_x_v3, input_x_v4, input_x_v5, input_x_v6,
      input_x_v7, input_x_new1Lo, input_x_new1Hi, input_x_new2Lo, input_x_new2Hi, input_x_d0,
      input_x_d1, input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)) = w from hwd]
      exact hS
    exact ⟨⟨Or.inr rfl, fun _ => hS'⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      fun _ => ⟨hkey1, hS.isWord.1⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      fun _ => ⟨hkey2, hS.isWord.2⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      by simp⟩
  obtain ⟨e0, e1, e2, e3, e4, e5, e6, e7⟩ := eoff
  rcases MemWord.onehot3 hw2 hw4 hw8 hone with h | h | h <;> obtain ⟨rfl, rfl, rfl⟩ := h
  · refine ⟨2, by simp [val_one_eq], ?_⟩
    interval_cases o <;> simp at e0 e1 e2 e3 e4 e5 e6 e7 <;> subst_vars <;>
      first
      | (simp at cx2; done)
      | exact ⟨hs1, hs2, by norm_num, by norm_num, hold, hval,
          by simp [storedAt, old, value]; linear_combination cn0,
          by simp [storedAt, old, value]; linear_combination cn1,
          by simp [storedAt, old, value]; linear_combination cn2,
          by simp [storedAt, old, value]; linear_combination cn3, hcb, hnext⟩
  · refine ⟨4, by simp [val_one_eq], ?_⟩
    interval_cases o <;> simp at e0 e1 e2 e3 e4 e5 e6 e7 <;> subst_vars <;>
      first
      | (simp at cx4; done)
      | exact ⟨hs1, hs2, by norm_num, by norm_num, hold, hval,
          by simp [storedAt, old, value]; linear_combination cn0,
          by simp [storedAt, old, value]; linear_combination cn1,
          by simp [storedAt, old, value]; linear_combination cn2,
          by simp [storedAt, old, value]; linear_combination cn3, hcb, hnext⟩
  · refine ⟨8, by simp [val_one_eq], ?_⟩
    interval_cases o <;> simp at e0 e1 e2 e3 e4 e5 e6 e7 <;> subst_vars <;>
      first
      | (simp at cx8; done)
      | exact ⟨hs1, hs2, by norm_num, by norm_num, hold, hval,
          by simp [storedAt, old, value]; linear_combination cn0,
          by simp [storedAt, old, value]; linear_combination cn1,
          by simp [storedAt, old, value]; linear_combination cn2,
          by simp [storedAt, old, value]; linear_combination cn3, hcb, hnext⟩

set_option linter.unusedSimpArgs false in
set_option maxHeartbeats 4000000 in
theorem completeness :
    GeneralFormalCircuit.Completeness (F p) (Input := Row) (Output := unit) main
      (fun r _ _ => Honest r) (fun _ _ _ => True) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, Honest, keyLo, keyLo2,
    old0Lo, old0Hi, old1Lo, old1Hi, valueLo, valueHi, MemWord.channel, MemWord.Guarantees,
    MemoryOp.channel, MemoryOp.Guarantees, Bitwise.isHalfTable, Bitwise.areBytesTable]
  clear h_input
  obtain ⟨hb, hpad, hstore⟩ := h_assumptions
  rcases hb with rfl | rfl
  · obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hzero, rfl, rfl, rfl, rfl,
      rfl⟩ := hpad rfl
    simp only [old, List.replicate, List.cons.injEq, and_true] at hzero
    obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ :=
      hzero
    simp [not_countUpTo_zero]
  obtain ⟨o, ho, e0, e1, e2, e3, e4, e5, e6, e7, hd0, hd1, he0, he1, hkey1, hkey2, hcar, hw2, hw4,
    hw8, hone, ⟨-, -, hin, -, hold, hval, hn0, hn1, hn2, hn3, hcb, -⟩⟩ := hstore one_ne_zero
  clear hpad
  dsimp only [width, old, value] at e0 e1 e2 e3 e4 e5 e6 e7 hd0 hd1 he0 he1 hkey1 hkey2 hcar
  dsimp only [width, old, value] at hw2 hw4 hw8 hone hin hold hval hn0 hn1 hn2 hn3 hcb
  have ho0 := hold input_w_o0 (by simp)
  have ho1 := hold input_w_o1 (by simp)
  have ho2 := hold input_w_o2 (by simp)
  have ho3 := hold input_w_o3 (by simp)
  have ho4 := hold input_w_o4 (by simp)
  have ho5 := hold input_w_o5 (by simp)
  have ho6 := hold input_w_o6 (by simp)
  have ho7 := hold input_w_o7 (by simp)
  have ho8 := hold input_w_o8 (by simp)
  have ho9 := hold input_w_o9 (by simp)
  have ho10 := hold input_w_o10 (by simp)
  have ho11 := hold input_w_o11 (by simp)
  have ho12 := hold input_w_o12 (by simp)
  have ho13 := hold input_w_o13 (by simp)
  have ho14 := hold input_w_o14 (by simp)
  have ho15 := hold input_w_o15 (by simp)
  have hv0 := hval input_x_v0 (by simp)
  have hv1 := hval input_x_v1 (by simp)
  have hv2 := hval input_x_v2 (by simp)
  have hv3 := hval input_x_v3 (by simp)
  have hv4 := hval input_x_v4 (by simp)
  have hv5 := hval input_x_v5 (by simp)
  have hv6 := hval input_x_v6 (by simp)
  have hv7 := hval input_x_v7 (by simp)
  have hword1 : MemWord.IsWord (input_w_o0 + 256 * input_w_o1 + 65536 * input_w_o2 + 16777216 * input_w_o3)
      (input_w_o4 + 256 * input_w_o5 + 65536 * input_w_o6 + 16777216 * input_w_o7) :=
    ⟨MemWord.half_of_bytes ho0 ho1 ho2 ho3, MemWord.half_of_bytes ho4 ho5 ho6 ho7⟩
  have hword2 : MemWord.IsWord (input_w_o8 + 256 * input_w_o9 + 65536 * input_w_o10 + 16777216 * input_w_o11)
      (input_w_o12 + 256 * input_w_o13 + 65536 * input_w_o14 + 16777216 * input_w_o15) :=
    ⟨MemWord.half_of_bytes ho8 ho9 ho10 ho11, MemWord.half_of_bytes ho12 ho13 ho14 ho15⟩
  clear hold hval
  have hcb' : input_x_carry = 0 ∨ 1 - input_x_carry = 0 := by
    rcases hcb with h | h <;> simp [h]
  norm_num at hd0 hd1 he0 he1 ho0 ho1 ho2 ho3 ho4 ho5 ho6 ho7 ho8 ho9 ho10 ho11 ho12 ho13 ho14 ho15 hv0 hv1 hv2 hv3 hv4 hv5 hv6 hv7
  rcases MemWord.onehot3 hw2 hw4 hw8 hone with h | h | h <;> obtain ⟨rfl, rfl, rfl⟩ := h <;>
    interval_cases o
  all_goals simp [val_one_eq, storedAt] at e0 e1 e2 e3 e4 e5 e6 e7 hin hn0 hn1 hn2 hn3
  all_goals simp at hkey1 hkey2 hcar
  all_goals subst_vars
  all_goals simp [countUpTo_one, *]
  all_goals repeat' apply And.intro
  all_goals ring

def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEM_STORE2W"
  main
  elaborated
  Assumptions _ _ := True
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements := requirements
  requirementsChannelsLawful
  soundness
  completeness

end LambdaVM.MEM_STORE2W
