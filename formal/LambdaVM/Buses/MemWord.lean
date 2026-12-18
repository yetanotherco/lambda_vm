module

public import LambdaVM.Field
public import LambdaVM.Mu
public import LambdaVM.Tables.Bitwise
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# MEM_WORD bus (`BusId::MemWord`)

`(address_lo, address_hi, timestamp, lo, hi)`: one aligned 8-byte word of RAM as a timestamped
token (`prover/src/tables/word_memory.rs`). PAGE_W mints a token per word at timestamp 0 and
consumes the last one; every access consumes a token and produces one at the same key and a
later timestamp. Like `REG`, there is no table behind it: balance is the content.

`Guarantees` is what each pusher can vouch for: the key is aligned with both halves below
`2^32`, and the word's halves are below `2^32`. PAGE_W's keys are a page-aligned base plus a
preprocessed offset, and every access hands on the key it consumed.
-/

namespace LambdaVM.MemWord

open LambdaVM.Bitwise (IsHalf)

structure Msg (F : Type) where
  addrLo : F
  addrHi : F
  ts : F
  lo : F
  hi : F
deriving ProvableStruct

/-- The key is an aligned word address. -/
def KeyOk (addrLo addrHi : F p) : Prop :=
  addrLo.val < 2^32 ∧ 8 ∣ addrLo.val ∧ addrHi.val < 2^32

/-- A word's two halves are below `2^32`. -/
def IsWord (lo hi : F p) : Prop := lo.val < 2^32 ∧ hi.val < 2^32

def Guarantees (m : Msg (F p)) : Prop := KeyOk m.addrLo m.addrHi ∧ IsWord m.lo m.hi

def channel : Channel (F p) Msg where
  name := "MEM_WORD"
  Guarantees m _ := Guarantees m

abbrev channelC : RawChannel (F p) := channel.counted muMax

abbrev IsHalfC : RawChannel (F p) := IsHalf.counted muMax

/-! ## The timestamp of a message on the bus -/

/-- The timestamp of a `MEM_WORD` message, as a natural: its third element. -/
def tsOf (msg : Array (F p)) : ℕ := (msg.getD 2 0).val

lemma tsOf_emitted (env : Environment (F p)) (N : ℕ) (mult a b t l h : Expression (F p)) :
    tsOf (AbstractInteraction.eval env (Channel.emittedUpTo N channel mult ⟨a, b, t, l, h⟩)).msg
      = (Expression.eval env t).val := by
  simp [tsOf, AbstractInteraction.eval, Channel.emittedUpTo, circuit_norm, explicit_provable_type]
  rw [Vector.getElem_append_right (by omega) (by omega),
    Vector.getElem_append_right (by omega) (by omega), Vector.getElem_append_left (by omega)]
  simp

lemma tsOf_pulled (env : Environment (F p)) (N : ℕ) (mult a b t l h : Expression (F p)) :
    tsOf (AbstractInteraction.eval env (Channel.pulledUpTo N channel mult ⟨a, b, t, l, h⟩)).msg
      = (Expression.eval env t).val := by
  simp [tsOf, AbstractInteraction.eval, Channel.pulledUpTo, circuit_norm, explicit_provable_type]
  rw [Vector.getElem_append_right (by omega) (by omega),
    Vector.getElem_append_right (by omega) (by omega), Vector.getElem_append_left (by omega)]
  simp

/-- The timestamp of the token an access consumes: `T − 1 − step[0] − 2^16·step[1]`. -/
def prevTs (ts d0 d1 : Expression (F p)) : Expression (F p) := ts - 1 - d0 - 65536 * d1

def prevTsVal (ts d0 d1 : F p) : F p := ts - 1 - d0 - 65536 * d1

/-- `word_check_of`: both step limbs are halfwords, the old token is consumed at `prevTs` and
the new one produced at `ts`, all at `mu` and the same key. -/
@[circuit_norm]
def check (mu addrLo addrHi ts oldLo oldHi newLo newHi d0 d1 : Expression (F p)) :
    Circuit (F p) Unit := do
  IsHalf.pullUpTo muMax mu d0
  IsHalf.pullUpTo muMax mu d1
  channel.pullUpTo muMax mu ⟨addrLo, addrHi, prevTs ts d0 d1, oldLo, oldHi⟩
  channel.emitUpTo muMax mu ⟨addrLo, addrHi, ts, newLo, newHi⟩

/-- The consumed token is strictly earlier, by at most `2^32`. -/
def StepsForward (ts d0 d1 : F p) : Prop :=
  ∃ s : ℕ, 1 ≤ s ∧ s ≤ 2^32 ∧ ts = prevTsVal ts d0 d1 + (s : F p)

theorem stepsForward {ts d0 d1 : F p} (h0 : d0.val < 2^16) (h1 : d1.val < 2^16) :
    StepsForward ts d0 d1 := by
  refine ⟨1 + d0.val + 2 ^ 16 * d1.val, by omega, by omega, ?_⟩
  push_cast
  rw [ZMod.natCast_zmod_val, ZMod.natCast_zmod_val]
  simp only [prevTsVal]
  norm_num

/-- Two halfwords pack into one 32-bit half. -/
lemma half_of_limbs {a b : F p} (ha : a.val < 2^16) (hb : b.val < 2^16) :
    (a + 65536 * b).val < 2^32 := by
  rw [val_limb (by omega)]; omega

lemma val_eq_one_iff {x : F p} : x.val = 1 ↔ x = 1 :=
  ⟨fun h => by simpa using eq_natCast_of_val h, fun h => h ▸ val_one_eq⟩

/-- Eight bits that add to one: exactly one is set. -/
lemma onehot8 {x0 x1 x2 x3 x4 x5 x6 x7 : F p} (h0 : IsBool x0) (h1 : IsBool x1)
    (h2 : IsBool x2) (h3 : IsBool x3) (h4 : IsBool x4) (h5 : IsBool x5) (h6 : IsBool x6)
    (h7 : IsBool x7) (hs : x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 = 1) :
    (x0 = 1 ∧ x1 = 0 ∧ x2 = 0 ∧ x3 = 0 ∧ x4 = 0 ∧ x5 = 0 ∧ x6 = 0 ∧ x7 = 0) ∨
    (x0 = 0 ∧ x1 = 1 ∧ x2 = 0 ∧ x3 = 0 ∧ x4 = 0 ∧ x5 = 0 ∧ x6 = 0 ∧ x7 = 0) ∨
    (x0 = 0 ∧ x1 = 0 ∧ x2 = 1 ∧ x3 = 0 ∧ x4 = 0 ∧ x5 = 0 ∧ x6 = 0 ∧ x7 = 0) ∨
    (x0 = 0 ∧ x1 = 0 ∧ x2 = 0 ∧ x3 = 1 ∧ x4 = 0 ∧ x5 = 0 ∧ x6 = 0 ∧ x7 = 0) ∨
    (x0 = 0 ∧ x1 = 0 ∧ x2 = 0 ∧ x3 = 0 ∧ x4 = 1 ∧ x5 = 0 ∧ x6 = 0 ∧ x7 = 0) ∨
    (x0 = 0 ∧ x1 = 0 ∧ x2 = 0 ∧ x3 = 0 ∧ x4 = 0 ∧ x5 = 1 ∧ x6 = 0 ∧ x7 = 0) ∨
    (x0 = 0 ∧ x1 = 0 ∧ x2 = 0 ∧ x3 = 0 ∧ x4 = 0 ∧ x5 = 0 ∧ x6 = 1 ∧ x7 = 0) ∨
    (x0 = 0 ∧ x1 = 0 ∧ x2 = 0 ∧ x3 = 0 ∧ x4 = 0 ∧ x5 = 0 ∧ x6 = 0 ∧ x7 = 1) := by
  have b0 := IsBool.val_lt_two h0
  have b1 := IsBool.val_lt_two h1
  have b2 := IsBool.val_lt_two h2
  have b3 := IsBool.val_lt_two h3
  have b4 := IsBool.val_lt_two h4
  have b5 := IsBool.val_lt_two h5
  have b6 := IsBool.val_lt_two h6
  have b7 := IsBool.val_lt_two h7
  have hc : ((x0.val + x1.val + x2.val + x3.val + x4.val + x5.val + x6.val + x7.val : ℕ) : F p)
      = ((1 : ℕ) : F p) := by
    push_cast
    simp only [ZMod.natCast_zmod_val]
    exact hs
  have hsum : x0.val + x1.val + x2.val + x3.val + x4.val + x5.val + x6.val + x7.val = 1 :=
    natCast_inj_of_lt (lt_p_of_lt_two_pow_40 (by omega)) (lt_p_of_lt_two_pow_40 (by norm_num)) hc
  simp only [← val_eq_one_iff, ← ZMod.val_eq_zero]
  have hone : x0.val = 1 ∨ x1.val = 1 ∨ x2.val = 1 ∨ x3.val = 1 ∨ x4.val = 1 ∨ x5.val = 1 ∨
      x6.val = 1 ∨ x7.val = 1 := by omega
  rcases hone with h | h | h | h | h | h | h | h
  · left; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · right; left; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · right; right; left; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · right; right; right; left; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · right; right; right; right; left; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · right; right; right; right; right; left; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · right; right; right; right; right; right; left; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · right; right; right; right; right; right; right; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

lemma one_add_one_ne_zero : (1 + 1 : F p) ≠ 0 := by
  intro h
  have h2 : (2 : F p).val = 2 := val_ofNat 2 (by norm_num)
  rw [← one_add_one_eq_two, h] at h2
  simp at h2

/-- Two bits whose sum is a bit are not both set. -/
lemma not_both {a b : F p} (ha : IsBool a) (hb : IsBool b) (hs : IsBool (a + b)) :
    (a = 0 ∧ b = 0) ∨ (a = 1 ∧ b = 0) ∨ (a = 0 ∧ b = 1) := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
  · exact Or.inl ⟨rfl, rfl⟩
  · exact Or.inr (Or.inr ⟨rfl, rfl⟩)
  · exact Or.inr (Or.inl ⟨rfl, rfl⟩)
  · rcases hs with h | h
    · exact absurd h one_add_one_ne_zero
    · simp at h

/-- Four bytes pack into one 32-bit half. -/
lemma half_of_bytes {a b c d : F p} (ha : a.val < 2^8) (hb : b.val < 2^8) (hc : c.val < 2^8)
    (hd : d.val < 2^8) : (a + 256 * b + 65536 * c + 16777216 * d).val < 2^32 := by
  have e : a + 256 * b + 65536 * c + 16777216 * d
      = ((a.val + 256 * b.val + 65536 * c.val + 16777216 * d.val : ℕ) : F p) := by
    push_cast; simp only [ZMod.natCast_zmod_val]
  rw [e, val_natCast_of_lt_two_pow_40 (by omega)]; omega

lemma getD_lt {l : List (F p)} (h : ∀ b ∈ l, b.val < 2^8) (i : ℕ) : (l.getD i 0).val < 2^8 := by
  rw [List.getD_eq_getElem?_getD]
  by_cases hi : i < l.length
  · rw [List.getElem?_eq_getElem hi]; exact h _ (List.getElem_mem hi)
  · rw [List.getElem?_eq_none (by omega)]; simp

/-- The top bit of a byte, as a field element, is a bit. -/
lemma isBool_of_msb {x m : F p} (hx : x.val < 2^8) (hm : m.val = x.val / 2^7) : IsBool m :=
  isBool_of_val_lt_two (by omega)

/-- `255·e` is a byte when `e` is a bit. -/
lemma fill_lt {e : F p} (he : IsBool e) : (255 * e).val < 2^8 := by
  rcases he with rfl | rfl
  · simp
  · rw [mul_one, val_ofNat 255 (by norm_num)]; norm_num

/-- `(2^32 − 1)·e` is a 32-bit half when `e` is a bit. -/
lemma fillHalf_lt {e : F p} (he : IsBool e) : (4294967295 * e).val < 2^32 := by
  rcases he with rfl | rfl
  · simp
  · rw [mul_one, val_ofNat 4294967295 (by norm_num)]; norm_num

/-- An address a small offset past an aligned key: the offset is the address mod 8. -/
lemma offset_of_key {addr : F p} {o : ℕ} (ho : o < 8)
    (hk : (addr - (o : F p)).val < 2^32) (hd : 8 ∣ (addr - (o : F p)).val) :
    addr.val % 8 = o := by
  have e : addr = (((addr - (o : F p)).val + o : ℕ) : F p) := by
    push_cast; rw [ZMod.natCast_zmod_val]; ring
  have hv : addr.val = (addr - (o : F p)).val + o := by
    conv_lhs => rw [e]
    exact val_natCast_of_lt_two_pow_40 (by omega)
  omega

/-- Three bits that add to one: exactly one is set. -/
lemma onehot3 {a b c : F p} (ha : IsBool a) (hb : IsBool b) (hc : IsBool c) (hs : a + b + c = 1) :
    (a = 1 ∧ b = 0 ∧ c = 0) ∨ (a = 0 ∧ b = 1 ∧ c = 0) ∨ (a = 0 ∧ b = 0 ∧ c = 1) := by
  have b0 := IsBool.val_lt_two ha
  have b1 := IsBool.val_lt_two hb
  have b2 := IsBool.val_lt_two hc
  have hc' : ((a.val + b.val + c.val : ℕ) : F p) = ((1 : ℕ) : F p) := by
    push_cast
    simp only [ZMod.natCast_zmod_val]
    exact hs
  have hsum : a.val + b.val + c.val = 1 :=
    natCast_inj_of_lt (lt_p_of_lt_two_pow_40 (by omega)) (lt_p_of_lt_two_pow_40 (by norm_num)) hc'
  simp only [← val_eq_one_iff, ← ZMod.val_eq_zero]
  omega

/-- Three bits that add to zero are zero. -/
lemma zero3 {a b c : F p} (ha : IsBool a) (hb : IsBool b) (hc : IsBool c) (hs : a + b + c = 0) :
    a = 0 ∧ b = 0 ∧ c = 0 := by
  have b0 := IsBool.val_lt_two ha
  have b1 := IsBool.val_lt_two hb
  have b2 := IsBool.val_lt_two hc
  have hc' : ((a.val + b.val + c.val : ℕ) : F p) = ((0 : ℕ) : F p) := by
    push_cast
    simp only [ZMod.natCast_zmod_val]
    exact hs
  have hsum : a.val + b.val + c.val = 0 :=
    natCast_inj_of_lt (lt_p_of_lt_two_pow_40 (by omega)) (lt_p_of_lt_two_pow_40 (by norm_num)) hc'
  simp only [← ZMod.val_eq_zero]
  omega

/-- The second word of a crossing access is the next word: its key is the first key plus 8,
with the carry taken into the high half only from the last word of a low range. -/
lemma next_key {k hi c : F p} (hk : k.val < 2^32) (hhi : hi.val < 2^32) (hc : IsBool c)
    (hcar : c * (k - 4294967288) = 0) (h2 : (k + 8 - 4294967296 * c).val < 2^32) :
    (k + 8 - 4294967296 * c).val + 2^32 * (hi + c).val = k.val + 2^32 * hi.val + 8 := by
  rcases hc with rfl | rfl
  · have e : k + 8 = ((k.val + 8 : ℕ) : F p) := by push_cast; rw [ZMod.natCast_zmod_val]
    have hv : (k + 8).val = k.val + 8 := by
      rw [e]; exact val_natCast_of_lt_two_pow_40 (by omega)
    simp only [mul_zero, sub_zero, add_zero]
    omega
  · have hk' : k = 4294967288 := sub_eq_zero.mp (by simpa using hcar)
    subst hk'
    have e : hi + 1 = ((hi.val + 1 : ℕ) : F p) := by push_cast; rw [ZMod.natCast_zmod_val]
    have hv : (hi + 1).val = hi.val + 1 := by
      rw [e]; exact val_natCast_of_lt_two_pow_40 (by omega)
    have h0 : (4294967288 + 8 - 4294967296 * 1 : F p) = 0 := by norm_num
    rw [h0, hv, val_ofNat 4294967288 (by norm_num)]
    simp
    omega

end LambdaVM.MemWord
