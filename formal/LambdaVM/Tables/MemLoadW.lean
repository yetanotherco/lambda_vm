module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.MemoryOp
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEM_LOADW (`prover/src/tables/mem_loadw.rs`)

A 1-, 2- or 4-byte load inside one word. The row splits the word of the token it consumes
into eight checked bytes, picks the bytes read with a one-hot offset, and extends them with
the sign bit of the highest one when the load is signed.
-/

namespace LambdaVM.MEM_LOADW

open LambdaVM.Bitwise (AreBytes Msb8)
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
  read2 : F
  read4 : F
  signed : F
  b0 : F
  b1 : F
  b2 : F
  b3 : F
  b4 : F
  b5 : F
  b6 : F
  b7 : F
  res0 : F
  res1 : F
  res2 : F
  res3 : F
  signBit : F
  ext : F
  d0 : F
  d1 : F
  mu : F
deriving ProvableStruct

abbrev AreBytesC : RawChannel (F p) := AreBytes.counted muMax
abbrev Msb8C : RawChannel (F p) := Msb8.counted muMax

section
variable (r : Var Row (F p))

/-- The word's key: the address less its offset. -/
def keyLo : Expression (F p) :=
  r.addrLo - r.off1 - 2 * r.off2 - 3 * r.off3 - 4 * r.off4 - 5 * r.off5 - 6 * r.off6 - 7 * r.off7

def wordLo : Expression (F p) := r.b0 + 256 * r.b1 + 65536 * r.b2 + 16777216 * r.b3
def wordHi : Expression (F p) := r.b4 + 256 * r.b5 + 65536 * r.b6 + 16777216 * r.b7

/-- The byte `j` places from the offset. -/
def placed0 : Expression (F p) :=
  r.off0 * r.b0 + r.off1 * r.b1 + r.off2 * r.b2 + r.off3 * r.b3 + r.off4 * r.b4 + r.off5 * r.b5
    + r.off6 * r.b6 + r.off7 * r.b7
def placed1 : Expression (F p) :=
  r.off0 * r.b1 + r.off1 * r.b2 + r.off2 * r.b3 + r.off3 * r.b4 + r.off4 * r.b5 + r.off5 * r.b6
    + r.off6 * r.b7
def placed2 : Expression (F p) :=
  r.off0 * r.b2 + r.off1 * r.b3 + r.off2 * r.b4 + r.off3 * r.b5 + r.off4 * r.b6 + r.off5 * r.b7
def placed3 : Expression (F p) :=
  r.off0 * r.b3 + r.off1 * r.b4 + r.off2 * r.b5 + r.off3 * r.b6 + r.off4 * r.b7

def resLo : Expression (F p) := r.res0 + 256 * r.res1 + 65536 * r.res2 + 16777216 * r.res3

def main : Circuit (F p) Unit := do
  -- the offset is one-hot
  isBit r.off0
  isBit r.off1
  isBit r.off2
  isBit r.off3
  isBit r.off4
  isBit r.off5
  isBit r.off6
  isBit r.off7
  assertZero (r.off0 + r.off1 + r.off2 + r.off3 + r.off4 + r.off5 + r.off6 + r.off7 - r.mu)
  isBit r.read2
  isBit r.read4
  isBit r.signed
  isBit (r.read2 + r.read4)
  assertZero ((r.read2 + r.read4) * (1 - r.mu))
  -- the bytes read stay inside the word
  assertZero (r.read2 * r.off7)
  assertZero (r.read4 * (r.off5 + r.off6 + r.off7))
  -- the bytes read
  assertZero (r.res0 - placed0 r)
  assertZero ((r.read2 + r.read4) * (r.res1 - placed1 r))
  assertZero (r.read4 * (r.res2 - placed2 r))
  assertZero (r.read4 * (r.res3 - placed3 r))
  -- the extension
  assertZero ((1 - (r.read2 + r.read4)) * (r.res1 - 255 * r.ext))
  assertZero ((1 - r.read4) * (r.res2 - 255 * r.ext))
  assertZero ((1 - r.read4) * (r.res3 - 255 * r.ext))
  assertZero (r.ext - r.signed * r.signBit)
  isBit r.mu
  MemWord.check r.mu (keyLo r) r.addrHi r.ts (wordLo r) (wordHi r) (wordLo r) (wordHi r)
    r.d0 r.d1
  AreBytes.pullUpTo muMax r.mu (r.b0, r.b1)
  AreBytes.pullUpTo muMax r.mu (r.b2, r.b3)
  AreBytes.pullUpTo muMax r.mu (r.b4, r.b5)
  AreBytes.pullUpTo muMax r.mu (r.b6, r.b7)
  -- the sign bit of the highest byte read
  Msb8.pullUpTo muMax (r.mu - r.read2 - r.read4) (r.res0, r.signBit)
  Msb8.pullUpTo muMax r.read2 (r.res1, r.signBit)
  Msb8.pullUpTo muMax r.read4 (r.res3, r.signBit)
  MemoryOp.channel.emitUpTo muMax r.mu
    ⟨r.ts, 0, r.addrLo, r.addrHi, 0, 0, 2 * r.signed + 4 * r.read2 + 8 * r.read4,
      resLo r, 4294967295 * r.ext⟩

end

/-- The address's offset in its word. -/
def offset (r : Row (F p)) : ℕ := r.addrLo.val % 8

/-- The bytes read: 1, 2 or 4. -/
def width (r : Row (F p)) : ℕ := 1 + r.read2.val + 3 * r.read4.val

def bytes (r : Row (F p)) : List (F p) := [r.b0, r.b1, r.b2, r.b3, r.b4, r.b5, r.b6, r.b7]

def res (r : Row (F p)) : List (F p) := [r.res0, r.res1, r.res2, r.res3]

/-- What a load reads: the bytes from the offset, inside the word, then the extension, which
is `255` on a signed load whose highest byte has its top bit set. -/
structure Loads (r : Row (F p)) : Prop where
  steps : StepsForward r.ts r.d0 r.d1
  read2 : IsBool r.read2
  read4 : IsBool r.read4
  widths : IsBool (r.read2 + r.read4)
  signed : IsBool r.signed
  inside : offset r + width r ≤ 8
  isBytes : ∀ b ∈ bytes r, b.val < 2^8
  signBit : r.signBit.val = ((bytes r).getD (offset r + width r - 1) 0).val / 2^7
  ext : r.ext = r.signed * r.signBit
  result : ∀ j < 4, (res r).getD j 0 =
    if j < width r then (bytes r).getD (offset r + j) 0 else 255 * r.ext

def RowSpec (r : Row (F p)) : Prop := IsBool r.mu ∧ (r.mu ≠ 0 → Loads r)

/-- An honest load at offset `o`: the flags are one-hot at `o`, the token is one PAGE_W could
have minted, and the result columns are what `Loads` says. -/
structure HonestLoad (r : Row (F p)) (o : ℕ) : Prop where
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
  read2 : IsBool r.read2
  read4 : IsBool r.read4
  widths : IsBool (r.read2 + r.read4)
  signed : IsBool r.signed
  inside : o + width r ≤ 8
  isBytes : ∀ b ∈ bytes r, b.val < 2^8
  signBit : r.signBit.val = ((bytes r).getD (o + width r - 1) 0).val / 2^7
  ext : r.ext = r.signed * r.signBit
  result : ∀ j < 4, (res r).getD j 0 =
    if j < width r then (bytes r).getD (o + j) 0 else 255 * r.ext

/-- The honest prover's row: all-zero padding, or an honest load. -/
def Honest (r : Row (F p)) : Prop :=
  IsBool r.mu ∧
  (r.mu = 0 → r.off0 = 0 ∧ r.off1 = 0 ∧ r.off2 = 0 ∧ r.off3 = 0 ∧ r.off4 = 0 ∧ r.off5 = 0 ∧
    r.off6 = 0 ∧ r.off7 = 0 ∧ r.read2 = 0 ∧ r.read4 = 0 ∧ r.signed = 0 ∧ r.res0 = 0 ∧
    r.res1 = 0 ∧ r.res2 = 0 ∧ r.res3 = 0 ∧ r.ext = 0) ∧
  (r.mu ≠ 0 → ∃ o, HonestLoad r o)

lemma loads_mk {r : Row (F p)} {o w : ℕ} (hoff : offset r = o) (hw : width r = w)
    (steps : StepsForward r.ts r.d0 r.d1) (read2 : IsBool r.read2) (read4 : IsBool r.read4)
    (widths : IsBool (r.read2 + r.read4)) (signed : IsBool r.signed) (inside : o + w ≤ 8)
    (isBytes : ∀ b ∈ bytes r, b.val < 2^8)
    (signBit : r.signBit.val = ((bytes r).getD (o + w - 1) 0).val / 2^7)
    (ext : r.ext = r.signed * r.signBit)
    (result : ∀ j < 4, (res r).getD j 0 =
      if j < w then (bytes r).getD (o + j) 0 else 255 * r.ext) : Loads r := by
  subst hoff hw
  exact ⟨steps, read2, read4, widths, signed, inside, isBytes, signBit, ext, result⟩

lemma isBool_mul {a b : F p} (ha : IsBool a) (hb : IsBool b) : IsBool (a * b) := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp [IsBool]

@[reducible]
instance elaborated : ElaboratedCircuit (F p) Row unit main := by elaborate_circuit

def requirements : List (RawChannel (F p)) :=
  [IsHalfC, AreBytesC, Msb8C, MemWord.channelC, MemoryOp.channelC]

theorem requirementsChannelsLawful (input : Var Row (F p)) (offset : ℕ) :
    ((main input).operations offset).RequirementsChannelsLawful
      elaborated.channelsWithGuarantees requirements := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4,
    signed, b0, b1, b2, b3, b4, b5, b6, b7, res0, res1, res2, res3, signBit, ext, d0, d1, mu⟩ :=
    input
  simp only [circuit_norm, main, requirements, MemWord.check, MemWord.channelC, IsHalfC,
    AreBytesC, Msb8C, MemoryOp.channelC, isBit, MemWord.channel, MemoryOp.channel,
    Bitwise.IsHalf, Bitwise.AreBytes, Bitwise.Msb8]
  intro channel h
  tauto

set_option maxHeartbeats 1000000 in
theorem soundness :
    GeneralFormalCircuit.Soundness (F p) (Input := Row) (Output := unit) main
      (fun _ _ => True) (fun r _ _ => RowSpec r) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, RowSpec, keyLo, wordLo,
    wordHi, placed0, placed1, placed2, placed3, resLo,
    MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
    Bitwise.isHalfTable, Bitwise.areBytesTable, Bitwise.msb8Table]
  clear h_input
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cr2, cr4, csg, cw, cwm, cwin2, cwin4, cp0, cp1,
    cp2, cp3, ce1, ce2, ce3, cext, cmu, g_d0, g_d1, g_tok, g_b01, g_b23, g_b45, g_b67, g_m0,
    g_m1, g_m3⟩ := h_holds
  have hb : IsBool input_mu := mul_one_sub_eq_zero_iff.mp cmu
  have hr2 : IsBool input_read2 := mul_one_sub_eq_zero_iff.mp cr2
  have hr4 : IsBool input_read4 := mul_one_sub_eq_zero_iff.mp cr4
  have hsg : IsBool input_signed := mul_one_sub_eq_zero_iff.mp csg
  have hw : IsBool (input_read2 + input_read4) := mul_one_sub_eq_zero_iff.mp cw
  rcases hb with rfl | rfl
  -- padding: no width flag is set, so nothing is sent
  · have h0 : input_read2 + input_read4 = 0 := by simpa using cwm
    obtain ⟨rfl, rfl⟩ : input_read2 = 0 ∧ input_read4 = 0 := by
      rcases MemWord.not_both hr2 hr4 hw with h | h | h <;> obtain ⟨rfl, rfl⟩ := h <;> simp_all
    simp [IsBool]
  have hc1 : CountUpTo muMax (1 : F p) := countUpTo_one
  have hd0 := g_d0 hc1
  have hd1 := g_d1 hc1
  obtain ⟨hkey, hword⟩ := g_tok hc1
  obtain ⟨hb0, hb1⟩ := g_b01 hc1
  obtain ⟨hb2, hb3⟩ := g_b23 hc1
  obtain ⟨hb4, hb5⟩ := g_b45 hc1
  obtain ⟨hb6, hb7⟩ := g_b67 hc1
  clear g_d0 g_d1 g_tok g_b01 g_b23 g_b45 g_b67
  have hbytes : ∀ b ∈ [input_b0, input_b1, input_b2, input_b3, input_b4, input_b5, input_b6,
      input_b7], b.val < 2^8 := by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro b (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) <;> assumption
  -- the offset: the one-hot flags pick the bytes and the key
  obtain ⟨o, ho, ekey, e0, e1, e2, e3, e7, e5⟩ : ∃ o : ℕ, o < 8 ∧
      input_addrLo - input_off1 - 2 * input_off2 - 3 * input_off3 - 4 * input_off4
        - 5 * input_off5 - 6 * input_off6 - 7 * input_off7 = input_addrLo - (o : F p) ∧
      input_off0 * input_b0 + input_off1 * input_b1 + input_off2 * input_b2 + input_off3 * input_b3
        + input_off4 * input_b4 + input_off5 * input_b5 + input_off6 * input_b6
        + input_off7 * input_b7
        = [input_b0, input_b1, input_b2, input_b3, input_b4, input_b5, input_b6, input_b7].getD o 0 ∧
      input_off0 * input_b1 + input_off1 * input_b2 + input_off2 * input_b3 + input_off3 * input_b4
        + input_off4 * input_b5 + input_off5 * input_b6 + input_off6 * input_b7
        = [input_b0, input_b1, input_b2, input_b3, input_b4, input_b5, input_b6, input_b7].getD
          (o + 1) 0 ∧
      input_off0 * input_b2 + input_off1 * input_b3 + input_off2 * input_b4 + input_off3 * input_b5
        + input_off4 * input_b6 + input_off5 * input_b7
        = [input_b0, input_b1, input_b2, input_b3, input_b4, input_b5, input_b6, input_b7].getD
          (o + 2) 0 ∧
      input_off0 * input_b3 + input_off1 * input_b4 + input_off2 * input_b5 + input_off3 * input_b6
        + input_off4 * input_b7
        = [input_b0, input_b1, input_b2, input_b3, input_b4, input_b5, input_b6, input_b7].getD
          (o + 3) 0 ∧
      (o = 7 → input_off7 = 1) ∧ (5 ≤ o → input_off5 + input_off6 + input_off7 = 1) := by
    have hs : input_off0 + input_off1 + input_off2 + input_off3 + input_off4 + input_off5
        + input_off6 + input_off7 = 1 := sub_eq_zero.mp csum
    rcases MemWord.onehot8 (mul_one_sub_eq_zero_iff.mp c0) (mul_one_sub_eq_zero_iff.mp c1)
      (mul_one_sub_eq_zero_iff.mp c2) (mul_one_sub_eq_zero_iff.mp c3)
      (mul_one_sub_eq_zero_iff.mp c4) (mul_one_sub_eq_zero_iff.mp c5)
      (mul_one_sub_eq_zero_iff.mp c6) (mul_one_sub_eq_zero_iff.mp c7) hs with
      h | h | h | h | h | h | h | h <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ := h
    · exact ⟨0, by norm_num, by simp, by simp, by simp, by simp, by simp, by omega, by omega⟩
    · exact ⟨1, by norm_num, by simp, by simp, by simp, by simp, by simp, by omega, by omega⟩
    · exact ⟨2, by norm_num, by simp, by simp, by simp, by simp, by simp, by omega, by omega⟩
    · exact ⟨3, by norm_num, by simp, by simp, by simp, by simp, by simp, by omega, by omega⟩
    · exact ⟨4, by norm_num, by simp, by simp, by simp, by simp, by simp, by omega, by omega⟩
    · exact ⟨5, by norm_num, by simp, by simp, by simp, by simp, by simp, by omega, by simp⟩
    · exact ⟨6, by norm_num, by simp, by simp, by simp, by simp, by simp, by omega, by simp⟩
    · exact ⟨7, by norm_num, by simp, by simp, by simp, by simp, by simp, by simp, by simp⟩
  rw [e0] at cp0
  rw [e1] at cp1
  rw [e2] at cp2
  rw [e3] at cp3
  rw [ekey] at hkey ⊢
  have hoff : input_addrLo.val % 8 = o := MemWord.offset_of_key ho hkey.1 hkey.2.1
  have hres0 := sub_eq_zero.mp cp0
  have hext := sub_eq_zero.mp cext
  have hsteps := MemWord.stepsForward (ts := input_ts) hd0 hd1
  set bs := [input_b0, input_b1, input_b2, input_b3, input_b4, input_b5, input_b6, input_b7]
    with hbs
  have hget := fun i => MemWord.getD_lt hbytes i
  have q0 : input_res0.val < 2^8 := hres0 ▸ hget o
  clear e0 e1 e2 e3 ekey c0 c1 c2 c3 c4 c5 c6 c7 csum cwm cmu cp0 cext cr2 cr4 csg cw
  suffices h : Loads 
      (⟨input_addrLo, input_addrHi, input_ts, input_off0, input_off1, input_off2, input_off3,
      input_off4, input_off5, input_off6, input_off7, input_read2, input_read4, input_signed,
      input_b0, input_b1, input_b2, input_b3, input_b4, input_b5, input_b6, input_b7, input_res0,
      input_res1, input_res2, input_res3, input_signBit, input_ext, input_d0, input_d1, 1⟩ :
      Row (F p)) ∧
      (1 - input_read2 - input_read4 = 0 ∨ CountUpTo muMax (1 - input_read2 - input_read4)) ∧
      (input_read2 = 0 ∨ CountUpTo muMax input_read2) ∧
      (input_read4 = 0 ∨ CountUpTo muMax input_read4) ∧
      input_res1.val < 2^8 ∧ input_res2.val < 2^8 ∧ input_res3.val < 2^8 ∧ IsBool input_ext by
    obtain ⟨hL, m0, m1, m3, q1, q2, q3, he⟩ := h
    exact ⟨⟨Or.inr rfl, fun _ => hL⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1,
      fun _ => ⟨hkey, hword⟩, Or.inr hc1, Or.inr hc1, Or.inr hc1, Or.inr hc1, m0, m1, m3,
      fun _ => ⟨MemWord.half_of_bytes q0 q1 q2 q3, MemWord.fillHalf_lt he⟩⟩
  rcases MemWord.not_both hr2 hr4 hw with h | h | h <;> obtain ⟨rfl, rfl⟩ := h
  -- one byte
  · obtain ⟨-, hsb⟩ := g_m0 (by simpa using hc1)
    have he : IsBool input_ext := hext ▸ isBool_mul hsg (MemWord.isBool_of_msb q0 hsb)
    have h1 : input_res1 = 255 * input_ext := sub_eq_zero.mp (by simpa using ce1)
    have h2 : input_res2 = 255 * input_ext := sub_eq_zero.mp (by simpa using ce2)
    have h3 : input_res3 = 255 * input_ext := sub_eq_zero.mp (by simpa using ce3)
    refine ⟨loads_mk (o := o) (w := 1) hoff (by simp [width]) hsteps hr2 hr4 hw hsg
      (by omega) hbytes ?_ hext ?_, Or.inr (by simpa using hc1), Or.inl rfl, Or.inl rfl,
      h1 ▸ MemWord.fill_lt he, h2 ▸ MemWord.fill_lt he, h3 ▸ MemWord.fill_lt he, he⟩
    · show input_signBit.val = (bs.getD o 0).val / 2^7
      rw [← hres0]; exact hsb
    · intro j hj
      interval_cases j
      exacts [hres0, h1, h2, h3]
  -- two bytes
  · obtain ⟨q1, hsb⟩ := g_m1 hc1
    have he : IsBool input_ext := hext ▸ isBool_mul hsg (MemWord.isBool_of_msb q1 hsb)
    have h1 : input_res1 = bs.getD (o + 1) 0 := sub_eq_zero.mp (by simpa using cp1)
    have h2 : input_res2 = 255 * input_ext := sub_eq_zero.mp (by simpa using ce2)
    have h3 : input_res3 = 255 * input_ext := sub_eq_zero.mp (by simpa using ce3)
    have h7 : input_off7 = 0 := by simpa using cwin2
    have ho7 : o ≠ 7 := fun h => one_ne_zero ((e7 h).symm.trans h7)
    refine ⟨loads_mk (o := o) (w := 2) hoff (by simp [width, val_one_eq]) hsteps hr2 hr4 hw hsg
      (by omega) hbytes ?_ hext ?_, Or.inl (by ring), Or.inr hc1, Or.inl rfl,
      q1, h2 ▸ MemWord.fill_lt he, h3 ▸ MemWord.fill_lt he, he⟩
    · show input_signBit.val = (bs.getD (o + 1) 0).val / 2^7
      rw [← h1]; exact hsb
    · intro j hj
      interval_cases j
      exacts [hres0, h1, h2, h3]
  -- four bytes
  · obtain ⟨q3, hsb⟩ := g_m3 hc1
    have he : IsBool input_ext := hext ▸ isBool_mul hsg (MemWord.isBool_of_msb q3 hsb)
    have h1 : input_res1 = bs.getD (o + 1) 0 := sub_eq_zero.mp (by simpa using cp1)
    have h2 : input_res2 = bs.getD (o + 2) 0 := sub_eq_zero.mp (by simpa using cp2)
    have h3 : input_res3 = bs.getD (o + 3) 0 := sub_eq_zero.mp (by simpa using cp3)
    have h5 : input_off5 + input_off6 + input_off7 = 0 := by simpa using cwin4
    have ho5 : ¬ 5 ≤ o := fun h => one_ne_zero ((e5 h).symm.trans h5)
    refine ⟨loads_mk (o := o) (w := 4) hoff (by simp [width, val_one_eq]) hsteps hr2 hr4 hw hsg
      (by omega) hbytes ?_ hext ?_, Or.inl (by ring), Or.inl rfl, Or.inr hc1,
      h1 ▸ hget _, h2 ▸ hget _, q3, he⟩
    · show input_signBit.val = (bs.getD (o + 3) 0).val / 2^7
      rw [← h3]; exact hsb
    · intro j hj
      interval_cases j
      exacts [hres0, h1, h2, h3]

set_option maxHeartbeats 1000000 in
theorem completeness :
    GeneralFormalCircuit.Completeness (F p) (Input := Row) (Output := unit) main
      (fun r _ _ => Honest r) (fun _ _ _ => True) := by
  circuit_proof_start [main, isBit, MemWord.check, MemWord.prevTs, Honest, keyLo, wordLo,
    wordHi, placed0, placed1, placed2, placed3, resLo,
    MemWord.channel, MemWord.Guarantees, MemoryOp.channel, MemoryOp.Guarantees,
    Bitwise.isHalfTable, Bitwise.areBytesTable, Bitwise.msb8Table]
  clear h_input
  obtain ⟨hb, hpad, hload⟩ := h_assumptions
  rcases hb with rfl | rfl
  · obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ :=
      hpad rfl
    simp [not_countUpTo_zero]
  obtain ⟨o, ho, o0, o1, o2, o3, o4, o5, o6, o7, hd0, hd1, hkey, hr2, hr4, hw, hsg, hin, hby,
    hsb, hext, hres⟩ := hload one_ne_zero
  clear hpad
  dsimp only [width, bytes, res] at o0 o1 o2 o3 o4 o5 o6 o7 hd0 hd1 hkey hr2 hr4 hw hsg
  dsimp only [width, bytes, res] at hin hby hsb hext hres
  have hb0 := hby input_b0 (by simp)
  have hb1 := hby input_b1 (by simp)
  have hb2 := hby input_b2 (by simp)
  have hb3 := hby input_b3 (by simp)
  have hb4 := hby input_b4 (by simp)
  have hb5 := hby input_b5 (by simp)
  have hb6 := hby input_b6 (by simp)
  have hb7 := hby input_b7 (by simp)
  have hword : MemWord.IsWord (input_b0 + 256 * input_b1 + 65536 * input_b2 + 16777216 * input_b3)
      (input_b4 + 256 * input_b5 + 65536 * input_b6 + 16777216 * input_b7) :=
    ⟨MemWord.half_of_bytes hb0 hb1 hb2 hb3, MemWord.half_of_bytes hb4 hb5 hb6 hb7⟩
  have r0 := hres 0 (by norm_num)
  have r1 := hres 1 (by norm_num)
  have r2 := hres 2 (by norm_num)
  have r3 := hres 3 (by norm_num)
  clear hby hres
  have hsg' : input_signed = 0 ∨ 1 - input_signed = 0 := by rcases hsg with h | h <;> simp [h]
  norm_num at hd0 hd1 hb0 hb1 hb2 hb3 hb4 hb5 hb6 hb7
  rcases MemWord.not_both hr2 hr4 hw with h | h | h <;> obtain ⟨rfl, rfl⟩ := h <;>
    interval_cases o
  all_goals simp [val_one_eq] at o0 o1 o2 o3 o4 o5 o6 o7 hin hsb r0 r1 r2 r3 hkey
  all_goals subst_vars
  all_goals simp [not_countUpTo_zero, countUpTo_one, *]

def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEM_LOADW"
  main
  elaborated
  Assumptions _ _ := True
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements := requirements
  requirementsChannelsLawful
  soundness
  completeness

end LambdaVM.MEM_LOADW
