module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.MemoryOp
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEM_LOAD2W (`prover/src/tables/mem_load2w.rs`)

A 2-, 4- or 8-byte load across a word boundary. The row passes both words' tokens through,
splits both into checked bytes, and picks the bytes read from the sixteen with a one-hot
offset. The second word's key is the first plus 8, with a carry into the high half from the
last word of a low range.
-/

namespace LambdaVM.MEM_LOAD2W

open LambdaVM.Bitwise (AreBytes Msb8)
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
  read2 : F
  read4 : F
  read8 : F
  signed : F
deriving ProvableStruct

/-- The two words' sixteen bytes, the first word's first. -/
structure Words (F : Type) where
  b0 : F
  b1 : F
  b2 : F
  b3 : F
  b4 : F
  b5 : F
  b6 : F
  b7 : F
  b8 : F
  b9 : F
  b10 : F
  b11 : F
  b12 : F
  b13 : F
  b14 : F
  b15 : F
deriving ProvableStruct

/-- The result bytes, the sign, the two steps, and the flags. -/
structure Result (F : Type) where
  res0 : F
  res1 : F
  res2 : F
  res3 : F
  res4 : F
  res5 : F
  res6 : F
  res7 : F
  signBit : F
  ext : F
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
  x : Result F
deriving ProvableStruct

abbrev AreBytesC : RawChannel (F p) := AreBytes.counted muMax
abbrev Msb8C : RawChannel (F p) := Msb8.counted muMax

section
variable (r : Var Row (F p))

/-- The first word's key: the address less its offset. -/
def keyLo : Expression (F p) :=
  r.a.addrLo - r.a.off1 - 2 * r.a.off2 - 3 * r.a.off3 - 4 * r.a.off4 - 5 * r.a.off5 - 6 * r.a.off6 - 7 * r.a.off7

/-- The second word's key, low half. -/
def keyLo2 : Expression (F p) := keyLo r + 8 - 4294967296 * r.x.carry

def word0Lo : Expression (F p) := r.w.b0 + 256 * r.w.b1 + 65536 * r.w.b2 + 16777216 * r.w.b3
def word0Hi : Expression (F p) := r.w.b4 + 256 * r.w.b5 + 65536 * r.w.b6 + 16777216 * r.w.b7
def word1Lo : Expression (F p) := r.w.b8 + 256 * r.w.b9 + 65536 * r.w.b10 + 16777216 * r.w.b11
def word1Hi : Expression (F p) := r.w.b12 + 256 * r.w.b13 + 65536 * r.w.b14 + 16777216 * r.w.b15

def placed0 : Expression (F p) :=
  r.a.off0 * r.w.b0 + r.a.off1 * r.w.b1 + r.a.off2 * r.w.b2 + r.a.off3 * r.w.b3 + r.a.off4 * r.w.b4 + r.a.off5 * r.w.b5 +
  r.a.off6 * r.w.b6 + r.a.off7 * r.w.b7 
def placed1 : Expression (F p) :=
  r.a.off0 * r.w.b1 + r.a.off1 * r.w.b2 + r.a.off2 * r.w.b3 + r.a.off3 * r.w.b4 + r.a.off4 * r.w.b5 + r.a.off5 * r.w.b6 +
  r.a.off6 * r.w.b7 + r.a.off7 * r.w.b8 
def placed2 : Expression (F p) :=
  r.a.off0 * r.w.b2 + r.a.off1 * r.w.b3 + r.a.off2 * r.w.b4 + r.a.off3 * r.w.b5 + r.a.off4 * r.w.b6 + r.a.off5 * r.w.b7 +
  r.a.off6 * r.w.b8 + r.a.off7 * r.w.b9 
def placed3 : Expression (F p) :=
  r.a.off0 * r.w.b3 + r.a.off1 * r.w.b4 + r.a.off2 * r.w.b5 + r.a.off3 * r.w.b6 + r.a.off4 * r.w.b7 + r.a.off5 * r.w.b8 +
  r.a.off6 * r.w.b9 + r.a.off7 * r.w.b10 
def placed4 : Expression (F p) :=
  r.a.off0 * r.w.b4 + r.a.off1 * r.w.b5 + r.a.off2 * r.w.b6 + r.a.off3 * r.w.b7 + r.a.off4 * r.w.b8 + r.a.off5 * r.w.b9 +
  r.a.off6 * r.w.b10 + r.a.off7 * r.w.b11 
def placed5 : Expression (F p) :=
  r.a.off0 * r.w.b5 + r.a.off1 * r.w.b6 + r.a.off2 * r.w.b7 + r.a.off3 * r.w.b8 + r.a.off4 * r.w.b9 +
  r.a.off5 * r.w.b10 + r.a.off6 * r.w.b11 + r.a.off7 * r.w.b12 
def placed6 : Expression (F p) :=
  r.a.off0 * r.w.b6 + r.a.off1 * r.w.b7 + r.a.off2 * r.w.b8 + r.a.off3 * r.w.b9 + r.a.off4 * r.w.b10 +
  r.a.off5 * r.w.b11 + r.a.off6 * r.w.b12 + r.a.off7 * r.w.b13 
def placed7 : Expression (F p) :=
  r.a.off0 * r.w.b7 + r.a.off1 * r.w.b8 + r.a.off2 * r.w.b9 + r.a.off3 * r.w.b10 + r.a.off4 * r.w.b11 +
  r.a.off5 * r.w.b12 + r.a.off6 * r.w.b13 + r.a.off7 * r.w.b14 

def resLo : Expression (F p) := r.x.res0 + 256 * r.x.res1 + 65536 * r.x.res2 + 16777216 * r.x.res3
def resHi : Expression (F p) := r.x.res4 + 256 * r.x.res5 + 65536 * r.x.res6 + 16777216 * r.x.res7

def main : Circuit (F p) Unit := do
  isBit r.a.off0
  isBit r.a.off1
  isBit r.a.off2
  isBit r.a.off3
  isBit r.a.off4
  isBit r.a.off5
  isBit r.a.off6
  isBit r.a.off7
  assertZero (r.a.off0 + r.a.off1 + r.a.off2 + r.a.off3 + r.a.off4 + r.a.off5 + r.a.off6 + r.a.off7 - r.x.mu)
  isBit r.a.read2
  isBit r.a.read4
  isBit r.a.read8
  isBit r.a.signed
  assertZero (r.a.read2 + r.a.read4 + r.a.read8 - r.x.mu)
  -- the access crosses into the second word
  assertZero (r.a.read2 * (r.a.off0 + r.a.off1 + r.a.off2 + r.a.off3 + r.a.off4 + r.a.off5 + r.a.off6))
  assertZero (r.a.read4 * (r.a.off0 + r.a.off1 + r.a.off2 + r.a.off3 + r.a.off4))
  assertZero (r.a.read8 * r.a.off0)
  -- the bytes read, then the extension
  assertZero (r.x.res0 - placed0 r)
  assertZero (r.x.res1 - placed1 r)
  assertZero ((r.a.read4 + r.a.read8) * (r.x.res2 - placed2 r))
  assertZero ((r.a.read4 + r.a.read8) * (r.x.res3 - placed3 r))
  assertZero (r.a.read8 * (r.x.res4 - placed4 r))
  assertZero (r.a.read8 * (r.x.res5 - placed5 r))
  assertZero (r.a.read8 * (r.x.res6 - placed6 r))
  assertZero (r.a.read8 * (r.x.res7 - placed7 r))
  assertZero ((1 - (r.a.read4 + r.a.read8)) * (r.x.res2 - 255 * r.x.ext))
  assertZero ((1 - (r.a.read4 + r.a.read8)) * (r.x.res3 - 255 * r.x.ext))
  assertZero ((1 - r.a.read8) * (r.x.res4 - 255 * r.x.ext))
  assertZero ((1 - r.a.read8) * (r.x.res5 - 255 * r.x.ext))
  assertZero ((1 - r.a.read8) * (r.x.res6 - 255 * r.x.ext))
  assertZero ((1 - r.a.read8) * (r.x.res7 - 255 * r.x.ext))
  assertZero (r.x.ext - r.a.signed * r.x.signBit)
  isBit r.x.mu
  isBit r.x.carry
  assertZero (r.x.carry * (keyLo r - 4294967288))
  MemWord.check r.x.mu (keyLo r) r.a.addrHi r.a.ts (word0Lo r) (word0Hi r) (word0Lo r) (word0Hi r)
    r.x.d0 r.x.d1
  MemWord.check r.x.mu (keyLo2 r) (r.a.addrHi + r.x.carry) r.a.ts (word1Lo r) (word1Hi r) (word1Lo r)
    (word1Hi r) r.x.e0 r.x.e1
  AreBytes.pullUpTo muMax r.x.mu (r.w.b0, r.w.b1)
  AreBytes.pullUpTo muMax r.x.mu (r.w.b2, r.w.b3)
  AreBytes.pullUpTo muMax r.x.mu (r.w.b4, r.w.b5)
  AreBytes.pullUpTo muMax r.x.mu (r.w.b6, r.w.b7)
  AreBytes.pullUpTo muMax r.x.mu (r.w.b8, r.w.b9)
  AreBytes.pullUpTo muMax r.x.mu (r.w.b10, r.w.b11)
  AreBytes.pullUpTo muMax r.x.mu (r.w.b12, r.w.b13)
  AreBytes.pullUpTo muMax r.x.mu (r.w.b14, r.w.b15)
  Msb8.pullUpTo muMax r.a.read2 (r.x.res1, r.x.signBit)
  Msb8.pullUpTo muMax r.a.read4 (r.x.res3, r.x.signBit)
  MemoryOp.channel.emitUpTo muMax r.x.mu
    ⟨r.a.ts, 0, r.a.addrLo, r.a.addrHi, 0, 0, 2 * r.a.signed + 4 * r.a.read2 + 8 * r.a.read4 + 16 * r.a.read8,
      resLo r, resHi r⟩

end

/-- The address's offset in its first word. -/
def offset (r : Row (F p)) : ℕ := r.a.addrLo.val % 8

/-- The bytes read: 2, 4 or 8. -/
def width (r : Row (F p)) : ℕ := 2 * r.a.read2.val + 4 * r.a.read4.val + 8 * r.a.read8.val

def bytes (r : Row (F p)) : List (F p) :=
  [r.w.b0, r.w.b1, r.w.b2, r.w.b3, r.w.b4, r.w.b5, r.w.b6, r.w.b7, r.w.b8, r.w.b9, r.w.b10,
    r.w.b11, r.w.b12, r.w.b13, r.w.b14, r.w.b15]

def res (r : Row (F p)) : List (F p) :=
  [r.x.res0, r.x.res1, r.x.res2, r.x.res3, r.x.res4, r.x.res5, r.x.res6, r.x.res7]

/-- What a crossing load of `w` bytes at offset `o` reads: the bytes from the offset, running
into the second word, then the extension; and the second word is the next one. -/
structure Loads (r : Row (F p)) (o w : ℕ) : Prop where
  steps1 : StepsForward r.a.ts r.x.d0 r.x.d1
  steps2 : StepsForward r.a.ts r.x.e0 r.x.e1
  signed : IsBool r.a.signed
  crosses : 8 < o + w
  wle : w ≤ 8
  isBytes : ∀ b ∈ bytes r, b.val < 2^8
  signBit : w < 8 → r.x.signBit.val = ((bytes r).getD (o + w - 1) 0).val / 2^7
  ext : r.x.ext = r.a.signed * r.x.signBit
  result : ∀ j < 8, (res r).getD j 0 =
    if j < w then (bytes r).getD (o + j) 0 else 255 * r.x.ext
  carry : IsBool r.x.carry
  next : (r.a.addrLo - (o : F p) + 8 - 4294967296 * r.x.carry).val
      + 2^32 * (r.a.addrHi + r.x.carry).val
    = (r.a.addrLo - (o : F p)).val + 2^32 * r.a.addrHi.val + 8

def RowSpec (r : Row (F p)) : Prop :=
  IsBool r.x.mu ∧ (r.x.mu ≠ 0 → Loads r (offset r) (width r))

/-- An honest load at offset `o`. -/
structure HonestLoad (r : Row (F p)) (o : ℕ) : Prop where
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
  read2 : IsBool r.a.read2
  read4 : IsBool r.a.read4
  read8 : IsBool r.a.read8
  one : r.a.read2 + r.a.read4 + r.a.read8 = 1
  loads : Loads r o (width r)

/-- The honest prover's row: all-zero padding, or an honest load. -/
def Honest (r : Row (F p)) : Prop :=
  IsBool r.x.mu ∧
  (r.x.mu = 0 → r.a.off0 = 0 ∧ r.a.off1 = 0 ∧ r.a.off2 = 0 ∧ r.a.off3 = 0 ∧ r.a.off4 = 0 ∧
    r.a.off5 = 0 ∧ r.a.off6 = 0 ∧ r.a.off7 = 0 ∧ r.a.read2 = 0 ∧ r.a.read4 = 0 ∧ r.a.read8 = 0 ∧
    r.a.signed = 0 ∧ r.x.res0 = 0 ∧ r.x.res1 = 0 ∧ r.x.res2 = 0 ∧ r.x.res3 = 0 ∧ r.x.res4 = 0 ∧
    r.x.res5 = 0 ∧ r.x.res6 = 0 ∧ r.x.res7 = 0 ∧ r.x.ext = 0 ∧ r.x.carry = 0) ∧
  (r.x.mu ≠ 0 → ∃ o, HonestLoad r o)

lemma isBool_mul {a b : F p} (ha : IsBool a) (hb : IsBool b) : IsBool (a * b) := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp [IsBool]

@[reducible]
instance elaborated : ElaboratedCircuit (F p) Row unit main := by elaborate_circuit

def requirements : List (RawChannel (F p)) :=
  [IsHalfC, AreBytesC, Msb8C, MemWord.channelC, MemoryOp.channelC]

theorem requirementsChannelsLawful (input : Var Row (F p)) (offset : ℕ) :
    ((main input).operations offset).RequirementsChannelsLawful
      elaborated.channelsWithGuarantees requirements := by
  obtain ⟨⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩,
    ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩,
    ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩⟩ := input
  simp only [circuit_norm, main, requirements, MemWord.check, MemWord.channelC, IsHalfC,
    AreBytesC, Msb8C, MemoryOp.channelC, isBit, MemWord.channel, MemoryOp.channel,
    Bitwise.IsHalf, Bitwise.AreBytes, Bitwise.Msb8]
  intro channel h
  tauto

set_option maxHeartbeats 2000000 in
theorem soundness :
    GeneralFormalCircuit.Soundness (F p) (Input := Row) (Output := unit) main
      (fun _ _ => True) (fun r _ _ => RowSpec r) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, RowSpec, keyLo, keyLo2,
    word0Lo, word0Hi, word1Lo, word1Hi, placed0, placed1, placed2, placed3, placed4, placed5,
    placed6, placed7, resLo, resHi, MemWord.channel, MemWord.Guarantees, MemoryOp.channel,
    MemoryOp.Guarantees, Bitwise.isHalfTable, Bitwise.areBytesTable, Bitwise.msb8Table]
  clear h_input
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cr2, cr4, cr8, csg, cws, cx2, cx4, cx8, cp0, cp1,
    cp2, cp3, cp4, cp5, cp6, cp7, ce2, ce3, ce4, ce5, ce6, ce7, cext, cmu, ccb, ccar, g_d0, g_d1,
    g_tok1, g_e0, g_e1, g_tok2, g_b0, g_b2, g_b4, g_b6, g_b8, g_b10, g_b12, g_b14, g_m2, g_m4⟩ :=
    h_holds
  have hb : IsBool input_x_mu := mul_one_sub_eq_zero_iff.mp cmu
  have hr2 : IsBool input_a_read2 := mul_one_sub_eq_zero_iff.mp cr2
  have hr4 : IsBool input_a_read4 := mul_one_sub_eq_zero_iff.mp cr4
  have hr8 : IsBool input_a_read8 := mul_one_sub_eq_zero_iff.mp cr8
  have hsg : IsBool input_a_signed := mul_one_sub_eq_zero_iff.mp csg
  have hcb : IsBool input_x_carry := mul_one_sub_eq_zero_iff.mp ccb
  rcases hb with rfl | rfl
  · obtain ⟨rfl, rfl, rfl⟩ := MemWord.zero3 hr2 hr4 hr8 (by simpa using cws)
    simp [IsBool]
  have hc1 : CountUpTo muMax (1 : F p) := countUpTo_one
  have hs1 := MemWord.stepsForward (ts := input_a_ts) (g_d0 hc1) (g_d1 hc1)
  have hs2 := MemWord.stepsForward (ts := input_a_ts) (g_e0 hc1) (g_e1 hc1)
  obtain ⟨hkey1, hword1⟩ := g_tok1 hc1
  obtain ⟨hkey2, hword2⟩ := g_tok2 hc1
  obtain ⟨hb0, hb1⟩ := g_b0 hc1
  obtain ⟨hb2, hb3⟩ := g_b2 hc1
  obtain ⟨hb4, hb5⟩ := g_b4 hc1
  obtain ⟨hb6, hb7⟩ := g_b6 hc1
  obtain ⟨hb8, hb9⟩ := g_b8 hc1
  obtain ⟨hb10, hb11⟩ := g_b10 hc1
  obtain ⟨hb12, hb13⟩ := g_b12 hc1
  obtain ⟨hb14, hb15⟩ := g_b14 hc1
  clear g_d0 g_d1 g_e0 g_e1 g_tok1 g_tok2 g_b0 g_b2 g_b4 g_b6 g_b8 g_b10 g_b12 g_b14
  set bs := [input_w_b0, input_w_b1, input_w_b2, input_w_b3, input_w_b4, input_w_b5, input_w_b6,
        input_w_b7, input_w_b8, input_w_b9, input_w_b10, input_w_b11, input_w_b12, input_w_b13,
        input_w_b14, input_w_b15]
    with hbs
  have hbytes : ∀ b ∈ bs, b.val < 2^8 := by
    simp only [hbs, List.mem_cons, List.not_mem_nil, or_false]
    rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      | rfl | rfl) <;> assumption
  obtain ⟨o, ho, ekey, e0, e1, e2, e3, e4, e5, e6, e7, x7, x5, x0⟩ : ∃ o : ℕ, o < 8 ∧
      input_a_addrLo - input_a_off1 - 2 * input_a_off2 - 3 * input_a_off3 - 4 * input_a_off4
        - 5 * input_a_off5 - 6 * input_a_off6 - 7 * input_a_off7 = input_a_addrLo - (o : F p) ∧
      input_a_off0 * input_w_b0 + input_a_off1 * input_w_b1 + input_a_off2 * input_w_b2 + input_a_off3 * input_w_b3 + input_a_off4 * input_w_b4 + input_a_off5 * input_w_b5 + input_a_off6 * input_w_b6 + input_a_off7 * input_w_b7
        = bs.getD (o + 0) 0 ∧
      input_a_off0 * input_w_b1 + input_a_off1 * input_w_b2 + input_a_off2 * input_w_b3 + input_a_off3 * input_w_b4 + input_a_off4 * input_w_b5 + input_a_off5 * input_w_b6 + input_a_off6 * input_w_b7 + input_a_off7 * input_w_b8
        = bs.getD (o + 1) 0 ∧
      input_a_off0 * input_w_b2 + input_a_off1 * input_w_b3 + input_a_off2 * input_w_b4 + input_a_off3 * input_w_b5 + input_a_off4 * input_w_b6 + input_a_off5 * input_w_b7 + input_a_off6 * input_w_b8 + input_a_off7 * input_w_b9
        = bs.getD (o + 2) 0 ∧
      input_a_off0 * input_w_b3 + input_a_off1 * input_w_b4 + input_a_off2 * input_w_b5 + input_a_off3 * input_w_b6 + input_a_off4 * input_w_b7 + input_a_off5 * input_w_b8 + input_a_off6 * input_w_b9 + input_a_off7 * input_w_b10
        = bs.getD (o + 3) 0 ∧
      input_a_off0 * input_w_b4 + input_a_off1 * input_w_b5 + input_a_off2 * input_w_b6 + input_a_off3 * input_w_b7 + input_a_off4 * input_w_b8 + input_a_off5 * input_w_b9 + input_a_off6 * input_w_b10 + input_a_off7 * input_w_b11
        = bs.getD (o + 4) 0 ∧
      input_a_off0 * input_w_b5 + input_a_off1 * input_w_b6 + input_a_off2 * input_w_b7 + input_a_off3 * input_w_b8 + input_a_off4 * input_w_b9 + input_a_off5 * input_w_b10 + input_a_off6 * input_w_b11 + input_a_off7 * input_w_b12
        = bs.getD (o + 5) 0 ∧
      input_a_off0 * input_w_b6 + input_a_off1 * input_w_b7 + input_a_off2 * input_w_b8 + input_a_off3 * input_w_b9 + input_a_off4 * input_w_b10 + input_a_off5 * input_w_b11 + input_a_off6 * input_w_b12 + input_a_off7 * input_w_b13
        = bs.getD (o + 6) 0 ∧
      input_a_off0 * input_w_b7 + input_a_off1 * input_w_b8 + input_a_off2 * input_w_b9 + input_a_off3 * input_w_b10 + input_a_off4 * input_w_b11 + input_a_off5 * input_w_b12 + input_a_off6 * input_w_b13 + input_a_off7 * input_w_b14
        = bs.getD (o + 7) 0 ∧
      (o ≠ 7 → input_a_off0 + input_a_off1 + input_a_off2 + input_a_off3 + input_a_off4 + input_a_off5 + input_a_off6 = 1) ∧
      (o < 5 → input_a_off0 + input_a_off1 + input_a_off2 + input_a_off3 + input_a_off4 = 1) ∧
      (o = 0 → input_a_off0 = 1) := by
    have hs : input_a_off0 + input_a_off1 + input_a_off2 + input_a_off3 + input_a_off4 + input_a_off5
        + input_a_off6 + input_a_off7 = 1 := sub_eq_zero.mp csum
    rcases MemWord.onehot8 (mul_one_sub_eq_zero_iff.mp c0) (mul_one_sub_eq_zero_iff.mp c1)
      (mul_one_sub_eq_zero_iff.mp c2) (mul_one_sub_eq_zero_iff.mp c3)
      (mul_one_sub_eq_zero_iff.mp c4) (mul_one_sub_eq_zero_iff.mp c5)
      (mul_one_sub_eq_zero_iff.mp c6) (mul_one_sub_eq_zero_iff.mp c7) hs with
      h | h | h | h | h | h | h | h <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ := h
    · exact ⟨0, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
    · exact ⟨1, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
    · exact ⟨2, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
    · exact ⟨3, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
    · exact ⟨4, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
    · exact ⟨5, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
    · exact ⟨6, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
    · exact ⟨7, by norm_num, by simp, by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs],
        by simp [hbs], by simp [hbs], by simp [hbs], by simp [hbs], by simp, by simp, by simp⟩
  rw [e0] at cp0
  rw [e1] at cp1
  rw [e2] at cp2
  rw [e3] at cp3
  rw [e4] at cp4
  rw [e5] at cp5
  rw [e6] at cp6
  rw [e7] at cp7
  rw [ekey] at hkey1 hkey2 ccar ⊢
  have hoff : input_a_addrLo.val % 8 = o := MemWord.offset_of_key ho hkey1.1 hkey1.2.1
  have hnext := MemWord.next_key hkey1.1 hkey1.2.2 hcb ccar hkey2.1
  have hres0 := sub_eq_zero.mp cp0
  have hres1 := sub_eq_zero.mp cp1
  have hext := sub_eq_zero.mp cext
  have hget := fun i => MemWord.getD_lt hbytes i
  have q0 : input_x_res0.val < 2^8 := hres0 ▸ hget _
  have q1 : input_x_res1.val < 2^8 := hres1 ▸ hget _
  have hone : input_a_read2 + input_a_read4 + input_a_read8 = 1 := sub_eq_zero.mp cws
  clear e0 e1 e2 e3 e4 e5 e6 e7 ekey c0 c1 c2 c3 c4 c5 c6 c7 csum cmu cp0 cp1 cext cr2 cr4 cr8 csg
    cws ccb
  suffices h : ∃ w, 2 * input_a_read2.val + 4 * input_a_read4.val + 8 * input_a_read8.val = w ∧
      Loads
      (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_read2,
      input_a_read4, input_a_read8, input_a_signed⟩,
      ⟨input_w_b0, input_w_b1, input_w_b2, input_w_b3, input_w_b4, input_w_b5, input_w_b6,
      input_w_b7, input_w_b8, input_w_b9, input_w_b10, input_w_b11, input_w_b12, input_w_b13,
      input_w_b14, input_w_b15⟩,
      ⟨input_x_res0, input_x_res1, input_x_res2, input_x_res3, input_x_res4, input_x_res5,
      input_x_res6, input_x_res7, input_x_signBit, input_x_ext, input_x_d0, input_x_d1,
      input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)) o w ∧
      (input_a_read2 = 0 ∨ CountUpTo muMax input_a_read2) ∧
      (input_a_read4 = 0 ∨ CountUpTo muMax input_a_read4) ∧
      (∀ b ∈ [input_x_res0, input_x_res1, input_x_res2, input_x_res3, input_x_res4, input_x_res5, input_x_res6, input_x_res7], b.val < 2^8) by
    obtain ⟨w, hwd, hS, m2, m4, hq⟩ := h
    have hS' : Loads
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_read2,
      input_a_read4, input_a_read8, input_a_signed⟩,
      ⟨input_w_b0, input_w_b1, input_w_b2, input_w_b3, input_w_b4, input_w_b5, input_w_b6,
      input_w_b7, input_w_b8, input_w_b9, input_w_b10, input_w_b11, input_w_b12, input_w_b13,
      input_w_b14, input_w_b15⟩,
      ⟨input_x_res0, input_x_res1, input_x_res2, input_x_res3, input_x_res4, input_x_res5,
      input_x_res6, input_x_res7, input_x_signBit, input_x_ext, input_x_d0, input_x_d1,
      input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p))
        (offset
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_read2,
      input_a_read4, input_a_read8, input_a_signed⟩,
      ⟨input_w_b0, input_w_b1, input_w_b2, input_w_b3, input_w_b4, input_w_b5, input_w_b6,
      input_w_b7, input_w_b8, input_w_b9, input_w_b10, input_w_b11, input_w_b12, input_w_b13,
      input_w_b14, input_w_b15⟩,
      ⟨input_x_res0, input_x_res1, input_x_res2, input_x_res3, input_x_res4, input_x_res5,
      input_x_res6, input_x_res7, input_x_signBit, input_x_ext, input_x_d0, input_x_d1,
      input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)))
        (width
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_read2,
      input_a_read4, input_a_read8, input_a_signed⟩,
      ⟨input_w_b0, input_w_b1, input_w_b2, input_w_b3, input_w_b4, input_w_b5, input_w_b6,
      input_w_b7, input_w_b8, input_w_b9, input_w_b10, input_w_b11, input_w_b12, input_w_b13,
      input_w_b14, input_w_b15⟩,
      ⟨input_x_res0, input_x_res1, input_x_res2, input_x_res3, input_x_res4, input_x_res5,
      input_x_res6, input_x_res7, input_x_signBit, input_x_ext, input_x_d0, input_x_d1,
      input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p))) := by
      rw [show offset
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_read2,
      input_a_read4, input_a_read8, input_a_signed⟩,
      ⟨input_w_b0, input_w_b1, input_w_b2, input_w_b3, input_w_b4, input_w_b5, input_w_b6,
      input_w_b7, input_w_b8, input_w_b9, input_w_b10, input_w_b11, input_w_b12, input_w_b13,
      input_w_b14, input_w_b15⟩,
      ⟨input_x_res0, input_x_res1, input_x_res2, input_x_res3, input_x_res4, input_x_res5,
      input_x_res6, input_x_res7, input_x_signBit, input_x_ext, input_x_d0, input_x_d1,
      input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)) = o from hoff,
        show width
        (⟨⟨input_a_addrLo, input_a_addrHi, input_a_ts, input_a_off0, input_a_off1, input_a_off2,
      input_a_off3, input_a_off4, input_a_off5, input_a_off6, input_a_off7, input_a_read2,
      input_a_read4, input_a_read8, input_a_signed⟩,
      ⟨input_w_b0, input_w_b1, input_w_b2, input_w_b3, input_w_b4, input_w_b5, input_w_b6,
      input_w_b7, input_w_b8, input_w_b9, input_w_b10, input_w_b11, input_w_b12, input_w_b13,
      input_w_b14, input_w_b15⟩,
      ⟨input_x_res0, input_x_res1, input_x_res2, input_x_res3, input_x_res4, input_x_res5,
      input_x_res6, input_x_res7, input_x_signBit, input_x_ext, input_x_d0, input_x_d1,
      input_x_e0, input_x_e1, 1, input_x_carry⟩⟩ : Row (F p)) = w from hwd]
      exact hS
    exact ⟨⟨Or.inr rfl, fun _ => hS'⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      fun _ => ⟨hkey1, hword1⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1, fun _ => ⟨hkey2, hword2⟩,
      Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      Or.inr hc1, m2, m4,
      fun _ => ⟨MemWord.half_of_bytes (hq _ (by simp)) (hq _ (by simp)) (hq _ (by simp))
        (hq _ (by simp)), MemWord.half_of_bytes (hq _ (by simp)) (hq _ (by simp))
        (hq _ (by simp)) (hq _ (by simp))⟩⟩
  rcases MemWord.onehot3 hr2 hr4 hr8 hone with h | h | h <;> obtain ⟨rfl, rfl, rfl⟩ := h
  -- two bytes: the offset is 7
  · have hsum0 : input_a_off0 + input_a_off1 + input_a_off2 + input_a_off3 + input_a_off4 + input_a_off5 + input_a_off6 = 0 := by simpa using cx2
    have ho7 : o = 7 := by
      by_contra h
      exact one_ne_zero ((x7 h).symm.trans hsum0)
    obtain ⟨-, hsb⟩ := g_m2 hc1
    have he : IsBool input_x_ext := hext ▸ isBool_mul hsg (MemWord.isBool_of_msb q1 hsb)
    have h2 : input_x_res2 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce2)
    have h3 : input_x_res3 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce3)
    have h4 : input_x_res4 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce4)
    have h5 : input_x_res5 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce5)
    have h6 : input_x_res6 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce6)
    have h7 : input_x_res7 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce7)
    refine ⟨2, by simp [val_one_eq], ⟨hs1, hs2, hsg, by omega, by norm_num, hbytes, fun _ => ?_,
      hext, ?_, hcb, hnext⟩, Or.inr hc1, Or.inl rfl, ?_⟩
    · show input_x_signBit.val = (bs.getD (o + 1) 0).val / 2^7
      rw [← hres1]; exact hsb
    · intro j hj
      interval_cases j
      exacts [hres0, hres1, h2, h3, h4, h5, h6, h7]
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl)
      exacts [q0, q1, h2 ▸ MemWord.fill_lt he, h3 ▸ MemWord.fill_lt he, h4 ▸ MemWord.fill_lt he,
        h5 ▸ MemWord.fill_lt he, h6 ▸ MemWord.fill_lt he, h7 ▸ MemWord.fill_lt he]
  -- four bytes: the offset is at least 5
  · have hsum0 : input_a_off0 + input_a_off1 + input_a_off2 + input_a_off3 + input_a_off4 = 0 := by simpa using cx4
    have ho5 : ¬ o < 5 := fun h => one_ne_zero ((x5 h).symm.trans hsum0)
    obtain ⟨q3, hsb⟩ := g_m4 hc1
    have he : IsBool input_x_ext := hext ▸ isBool_mul hsg (MemWord.isBool_of_msb q3 hsb)
    have h2 : input_x_res2 = bs.getD (o + 2) 0 := sub_eq_zero.mp (by simpa using cp2)
    have h3 : input_x_res3 = bs.getD (o + 3) 0 := sub_eq_zero.mp (by simpa using cp3)
    have h4 : input_x_res4 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce4)
    have h5 : input_x_res5 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce5)
    have h6 : input_x_res6 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce6)
    have h7 : input_x_res7 = 255 * input_x_ext := sub_eq_zero.mp (by simpa using ce7)
    refine ⟨4, by simp [val_one_eq], ⟨hs1, hs2, hsg, by omega, by norm_num, hbytes, fun _ => ?_,
      hext, ?_, hcb, hnext⟩, Or.inl rfl, Or.inr hc1, ?_⟩
    · show input_x_signBit.val = (bs.getD (o + 3) 0).val / 2^7
      rw [← h3]; exact hsb
    · intro j hj
      interval_cases j
      exacts [hres0, hres1, h2, h3, h4, h5, h6, h7]
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl)
      exacts [q0, q1, h2 ▸ hget _, q3, h4 ▸ MemWord.fill_lt he,
        h5 ▸ MemWord.fill_lt he, h6 ▸ MemWord.fill_lt he, h7 ▸ MemWord.fill_lt he]
  -- eight bytes: the offset is not 0
  · have h00 : input_a_off0 = 0 := by simpa using cx8
    have ho0 : o ≠ 0 := fun h => one_ne_zero ((x0 h).symm.trans h00)
    have h2 : input_x_res2 = bs.getD (o + 2) 0 := sub_eq_zero.mp (by simpa using cp2)
    have h3 : input_x_res3 = bs.getD (o + 3) 0 := sub_eq_zero.mp (by simpa using cp3)
    have h4 : input_x_res4 = bs.getD (o + 4) 0 := sub_eq_zero.mp (by simpa using cp4)
    have h5 : input_x_res5 = bs.getD (o + 5) 0 := sub_eq_zero.mp (by simpa using cp5)
    have h6 : input_x_res6 = bs.getD (o + 6) 0 := sub_eq_zero.mp (by simpa using cp6)
    have h7 : input_x_res7 = bs.getD (o + 7) 0 := sub_eq_zero.mp (by simpa using cp7)
    refine ⟨8, by simp [val_one_eq], ⟨hs1, hs2, hsg, by omega, by norm_num, hbytes,
      fun h => absurd h (by norm_num), hext, ?_, hcb, hnext⟩, Or.inl rfl, Or.inl rfl, ?_⟩
    · intro j hj
      interval_cases j
      exacts [hres0, hres1, h2, h3, h4, h5, h6, h7]
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl)
      exacts [q0, q1, h2 ▸ hget _, h3 ▸ hget _, h4 ▸ hget _, h5 ▸ hget _, h6 ▸ hget _,
        h7 ▸ hget _]

set_option maxHeartbeats 4000000 in
theorem completeness :
    GeneralFormalCircuit.Completeness (F p) (Input := Row) (Output := unit) main
      (fun r _ _ => Honest r) (fun _ _ _ => True) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, Honest, keyLo, keyLo2,
    word0Lo, word0Hi, word1Lo, word1Hi, placed0, placed1, placed2, placed3, placed4, placed5,
    placed6, placed7, resLo, resHi, MemWord.channel, MemWord.Guarantees, MemoryOp.channel,
    MemoryOp.Guarantees, Bitwise.isHalfTable, Bitwise.areBytesTable, Bitwise.msb8Table]
  clear h_input
  obtain ⟨hb, hpad, hload⟩ := h_assumptions
  rcases hb with rfl | rfl
  · obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
      rfl, rfl, rfl, rfl, rfl⟩ := hpad rfl
    simp [not_countUpTo_zero]
  obtain ⟨o, ho, o0, o1, o2, o3, o4, o5, o6, o7, hd0, hd1, he0, he1, hkey1, hkey2, hcar, hr2, hr4,
    hr8, hone, ⟨-, -, hsg, hin, -, hby, hsb, hext, hres, hcb, -⟩⟩ := hload one_ne_zero
  clear hpad
  dsimp only [width, bytes, res] at o0 o1 o2 o3 o4 o5 o6 o7 hd0 hd1 he0 he1 hkey1 hkey2 hcar
  dsimp only [width, bytes, res] at hr2 hr4 hr8 hone hsg hin hby hsb hext hres hcb
  have hb0 := hby input_w_b0 (by simp)
  have hb1 := hby input_w_b1 (by simp)
  have hb2 := hby input_w_b2 (by simp)
  have hb3 := hby input_w_b3 (by simp)
  have hb4 := hby input_w_b4 (by simp)
  have hb5 := hby input_w_b5 (by simp)
  have hb6 := hby input_w_b6 (by simp)
  have hb7 := hby input_w_b7 (by simp)
  have hb8 := hby input_w_b8 (by simp)
  have hb9 := hby input_w_b9 (by simp)
  have hb10 := hby input_w_b10 (by simp)
  have hb11 := hby input_w_b11 (by simp)
  have hb12 := hby input_w_b12 (by simp)
  have hb13 := hby input_w_b13 (by simp)
  have hb14 := hby input_w_b14 (by simp)
  have hb15 := hby input_w_b15 (by simp)
  have hword1 : MemWord.IsWord (input_w_b0 + 256 * input_w_b1 + 65536 * input_w_b2 + 16777216 * input_w_b3)
      (input_w_b4 + 256 * input_w_b5 + 65536 * input_w_b6 + 16777216 * input_w_b7) :=
    ⟨MemWord.half_of_bytes hb0 hb1 hb2 hb3, MemWord.half_of_bytes hb4 hb5 hb6 hb7⟩
  have hword2 : MemWord.IsWord (input_w_b8 + 256 * input_w_b9 + 65536 * input_w_b10 + 16777216 * input_w_b11)
      (input_w_b12 + 256 * input_w_b13 + 65536 * input_w_b14 + 16777216 * input_w_b15) :=
    ⟨MemWord.half_of_bytes hb8 hb9 hb10 hb11, MemWord.half_of_bytes hb12 hb13 hb14 hb15⟩
  have r0 := hres 0 (by norm_num)
  have r1 := hres 1 (by norm_num)
  have r2 := hres 2 (by norm_num)
  have r3 := hres 3 (by norm_num)
  have r4 := hres 4 (by norm_num)
  have r5 := hres 5 (by norm_num)
  have r6 := hres 6 (by norm_num)
  have r7 := hres 7 (by norm_num)
  clear hby hres
  have hsg' : input_a_signed = 0 ∨ 1 - input_a_signed = 0 := by
    rcases hsg with h | h <;> simp [h]
  have hcb' : input_x_carry = 0 ∨ 1 - input_x_carry = 0 := by
    rcases hcb with h | h <;> simp [h]
  norm_num at hd0 hd1 he0 he1 hb0 hb1 hb2 hb3 hb4 hb5 hb6 hb7 hb8 hb9 hb10 hb11 hb12 hb13 hb14 hb15
  rcases MemWord.onehot3 hr2 hr4 hr8 hone with h | h | h <;> obtain ⟨rfl, rfl, rfl⟩ := h <;>
    interval_cases o
  all_goals simp [val_one_eq] at o0 o1 o2 o3 o4 o5 o6 o7 hin hsb r0 r1 r2 r3 r4 r5 r6 r7
  all_goals simp at hkey1 hkey2 hcar
  all_goals subst_vars
  all_goals simp [not_countUpTo_zero, countUpTo_one, *]

def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEM_LOAD2W"
  main
  elaborated
  Assumptions _ _ := True
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements := requirements
  requirementsChannelsLawful
  soundness
  completeness

end LambdaVM.MEM_LOAD2W
