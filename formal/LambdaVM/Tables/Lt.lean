module

public import LambdaVM.Tables.Bitwise
public import Clean.Air.CountedChannel
public import LambdaVM.Buses.Alu
public import LambdaVM.Mu
public import LambdaVM.Templates.IsBit
public import LambdaVM.Templates.Add
public import Mathlib.Tactic.LinearCombination

@[expose] public section

/-!
# LT (spec/src/lt.toml)

One row per `(lhs, rhs, signed, invert)` comparison. Columns follow `prover/src/tables/lt.rs`:
`lhs`/`rhs` as `DWordHHW` limbs (word, half, half), `lhs_sub_rhs` as four halves, the two
sign bits, `lt`, `res = lt xor invert` and the multiplicity `μ`.

The carries of `rhs + lhs_sub_rhs = lhs (mod 2⁶⁴)` are virtual: `carry = (…)·2⁻³²`.
-/

namespace LambdaVM.LT
open Alu (ltRaw ltBit)

/-- One LT row, fields in the column order of `lt.rs` and named as in `spec/src/lt.toml`:
`lhs`, `rhs` as `DWordHHW` limbs (`lhs0` a word, `lhs1`, `lhs2` halves), `lhs_sub_rhs` as
`DWordHL` halves. -/
structure Row (F : Type) where
  lhs0 : F
  lhs1 : F
  lhs2 : F
  rhs0 : F
  rhs1 : F
  rhs2 : F
  signed : F
  lt : F
  lhsSubRhs0 : F
  lhsSubRhs1 : F
  lhsSubRhs2 : F
  lhsSubRhs3 : F
  lhsMsb : F
  rhsMsb : F
  invert : F
  res : F
  mu : F
deriving ProvableStruct

/-- The operands as 64-bit values. -/
def Row.lhsVal (r : Row (F p)) : ℕ := r.lhs0.val + 2^32 * (r.lhs1.val + 65536 * r.lhs2.val)
def Row.rhsVal (r : Row (F p)) : ℕ := r.rhs0.val + 2^32 * (r.rhs1.val + 65536 * r.rhs2.val)

/-- The LT chip's arithmetic on naturals: the carries of the limb-wise identity
`rhs + (lhs − rhs mod 2⁶⁴) = lhs + c₁·2⁶⁴` decide `lhs < rhs`, and the top halves decide the signs. -/
theorem core
    {l0 l1 l2 r0 r1 r2 s0 s1 s2 s3 c0 c1 A B : ℕ}
    (hl0 : l0 < 2^32) (hl1 : l1 < 2^16) (hl2 : l2 < 2^16)
    (hr0 : r0 < 2^32) (hr1 : r1 < 2^16) (hr2 : r2 < 2^16)
    (hs0 : s0 < 2^16) (hs1 : s1 < 2^16) (hs2 : s2 < 2^16) (hs3 : s3 < 2^16)
    (hc0 : c0 < 2) (hc1 : c1 < 2)
    (hA : A = l2 / 32768) (hB : B = r2 / 32768)
    (e0 : r0 + (s0 + 65536 * s1) = l0 + c0 * 2^32)
    (e1 : r1 + 65536 * r2 + (s2 + 65536 * s3) + c0 = l1 + 65536 * l2 + c1 * 2^32) :
    let L := l0 + 2^32 * (l1 + 65536 * l2)
    let R := r0 + 2^32 * (r1 + 65536 * r2)
    (c1 = 1 ↔ L < R) ∧ (A = 1 ↔ 2^63 ≤ L) ∧ (B = 1 ↔ 2^63 ≤ R) ∧ A < 2 ∧ B < 2 ∧
    ((BitVec.ofNat 64 L).slt (BitVec.ofNat 64 R) = true ↔ ((A = 1 ∧ B = 0) ∨ (A = B ∧ L < R))) ∧
    ((BitVec.ofNat 64 L).ult (BitVec.ofNat 64 R) = true ↔ L < R) := by
  intro L R
  subst hA hB
  refine ⟨by omega, by omega, by omega, by omega, by omega, ?_, Alu.ult_ofNat_iff (by omega) (by omega)⟩
  rw [Alu.slt_ofNat_iff (by omega) (by omega)]
  split_ifs <;> omega


/-- `IS_HALF` and `MSB16` with pulls of multiplicity up to `muMax`. -/
abbrev IsHalfC : RawChannel (F p) := Bitwise.IsHalf.counted muMax
abbrev Msb16C : RawChannel (F p) := Bitwise.Msb16.counted muMax

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- μ : Byte, as in lt.rs: ARE_BYTES[μ, 0], and as `spec/src/lt.toml` declares it -- the spec
  -- types μ as a Byte and range-checks it with `IS_BYTE`, the first constraint of its `range`
  -- group, which carries no ref of its own to cite.
  Bitwise.AreBytes.pull (r.mu, 0)
  -- range: IS_HALF[lhs[1]], IS_HALF[rhs[1]], IS_BIT<signed>, IS_BIT<invert>
  Bitwise.IsHalf.pullUpTo muMax r.mu r.lhs1
  Bitwise.IsHalf.pullUpTo muMax r.mu r.rhs1
  isBit r.signed
  isBit r.invert
  -- defs: MSB16[lhs[2]] -> lhs_msb, MSB16[rhs[2]] -> rhs_msb
  Bitwise.Msb16.pullUpTo muMax r.mu (r.lhs2, r.lhsMsb)
  Bitwise.Msb16.pullUpTo muMax r.mu (r.rhs2, r.rhsMsb)
  let lhsHi := r.lhs1 + 65536 * r.lhs2
  let rhsHi := r.rhs1 + 65536 * r.rhs2
  let subLo := r.lhsSubRhs0 + 65536 * r.lhsSubRhs1
  let subHi := r.lhsSubRhs2 + 65536 * r.lhsSubRhs3
  -- virtual: carry = the ADD carries of rhs + lhs_sub_rhs = lhs, unsigned_lt = carry[1]
  let unsignedLt := Add.carry1 ⟨r.rhs0, rhsHi⟩ ⟨subLo, subHi⟩ ⟨r.lhs0, lhsHi⟩
  -- lt = signed·(A(1−B) + A·C + (1−B)·C) + (1−signed)·C, with C = unsigned_lt
  assertZero (r.lt - (r.signed * (r.lhsMsb * (1 - r.rhsMsb) + r.lhsMsb * unsignedLt
    + (1 - r.rhsMsb) * unsignedLt) + (1 - r.signed) * unsignedLt))
  -- res = lt xor invert
  assertZero (r.res + 2 * r.lt * r.invert - r.lt - r.invert)
  -- sub: IS_BIT<carry[i]>, IS_HALF[lhs_sub_rhs[i]]
  sub ⟨r.lhs0, lhsHi⟩ ⟨r.rhs0, rhsHi⟩ ⟨subLo, subHi⟩
  Bitwise.IsHalf.pullUpTo muMax r.mu r.lhsSubRhs0
  Bitwise.IsHalf.pullUpTo muMax r.mu r.lhsSubRhs1
  Bitwise.IsHalf.pullUpTo muMax r.mu r.lhsSubRhs2
  Bitwise.IsHalf.pullUpTo muMax r.mu r.lhsSubRhs3
  -- output: ALU[lhs, rhs, opsel(LT) + 32·signed + 64·invert] -> [res, 0], μ times
  Alu.channel.emitUpTo muMax r.mu
    ⟨r.lhs0, lhsHi, r.rhs0, rhsHi, 4 + 32 * r.signed + 64 * r.invert, r.res, 0⟩

lemma ltRaw_lt_two {s L R : ℕ} : ltRaw s L R < 2 := by
  unfold ltRaw; split_ifs <;> omega

/-- On an honest row the `lt` bit is the chip's polynomial `s·Q(A, B, C) + (1 − s)·C`. -/
lemma ltRaw_eq_poly {s A B k1 L R : ℕ} (hs : s < 2) (hA2 : A < 2) (hB2 : B < 2) (hk : k1 < 2)
    (hC : k1 = 1 ↔ L < R) (hA : A = 1 ↔ 2^63 ≤ L) (hB : B = 1 ↔ 2^63 ≤ R)
    (hS : (BitVec.ofNat 64 L).slt (BitVec.ofNat 64 R) = true ↔ ((A = 1 ∧ B = 0) ∨ (A = B ∧ L < R)))
    (hU : (BitVec.ofNat 64 L).ult (BitVec.ofNat 64 R) = true ↔ L < R) :
    ltRaw s L R = s * (A * (1 - B) + A * k1 + (1 - B) * k1) + (1 - s) * k1 := by
  unfold ltRaw
  simp only [hS, hU]
  rcases (by omega : s = 0 ∨ s = 1) with rfl | rfl <;>
  rcases (by omega : A = 0 ∨ A = 1) with rfl | rfl <;>
  rcases (by omega : B = 0 ∨ B = 1) with rfl | rfl <;>
  rcases (by omega : k1 = 0 ∨ k1 = 1) with rfl | rfl <;>
  norm_num at hC hA hB ⊢ <;> omega

lemma ltBit_eq {s i L R : ℕ} (hi : i < 2) :
    ltBit s i L R = ltRaw s L R + i - 2 * ltRaw s L R * i := by
  unfold ltBit
  have := ltRaw_lt_two (s := s) (L := L) (R := R)
  rcases (by omega : ltRaw s L R = 0 ∨ ltRaw s L R = 1) with h | h <;>
  rcases (by omega : i = 0 ∨ i = 1) with rfl | rfl <;> simp [h]

/-- The `lt` constraint, from the natural-number identity. -/
lemma lt_constraint {signed A B k1 lt : F p} {sv Av Bv kv : ℕ}
    (hs : signed = (sv : F p)) (hA : A = (Av : F p)) (hB : B = (Bv : F p)) (hk : k1 = (kv : F p))
    (hs2 : sv < 2) (hB2 : Bv < 2)
    (hlt : lt = ((sv * (Av * (1 - Bv) + Av * kv + (1 - Bv) * kv) + (1 - sv) * kv : ℕ) : F p)) :
    lt - (signed * (A * (1 - B) + A * k1 + (1 - B) * k1) + (1 - signed) * k1) = 0 := by
  subst hs hA hB hk hlt
  push_cast [Nat.cast_sub (by omega : Bv ≤ 1), Nat.cast_sub (by omega : sv ≤ 1)]
  ring

/-- The `res = lt xor invert` constraint, from the natural-number identity. -/
lemma res_constraint {lt invert res : F p} {ltv iv : ℕ}
    (hlt : lt = (ltv : F p)) (hi : invert = (iv : F p)) (hltv : ltv < 2) (hiv : iv < 2)
    (hres : res = ((ltv + iv - 2 * ltv * iv : ℕ) : F p)) :
    res + 2 * lt * invert - lt - invert = 0 := by
  subst hlt hi hres
  rcases (by omega : ltv = 0 ∨ ltv = 1) with rfl | rfl <;>
  rcases (by omega : iv = 0 ∨ iv = 1) with rfl | rfl <;> norm_num

/-- The honest prover's row, as `generate_lt_trace` fills it, for any byte multiplicity
`μ ∈ [0, 255]`: a deduplicated row answering the same query several times is inside this
model, and so is the padding row. This is completeness of the row circuit; the Rust
generator that fills the trace is not formalized. -/
def Honest (r : Row (F p)) : Prop :=
  r.mu.val < 2^8 ∧ IsBool r.signed ∧ IsBool r.invert ∧
  r.lhs0.val < 2^32 ∧ r.lhs1.val < 2^16 ∧ r.lhs2.val < 2^16 ∧
  r.rhs0.val < 2^32 ∧ r.rhs1.val < 2^16 ∧ r.rhs2.val < 2^16 ∧
  r.lhsSubRhs0.val < 2^16 ∧ r.lhsSubRhs1.val < 2^16 ∧ r.lhsSubRhs2.val < 2^16 ∧ r.lhsSubRhs3.val < 2^16 ∧
  -- lhs_sub_rhs = lhs − rhs (mod 2⁶⁴)
  (r.rhsVal + (r.lhsSubRhs0.val + 65536 * r.lhsSubRhs1.val
      + 2^32 * (r.lhsSubRhs2.val + 65536 * r.lhsSubRhs3.val))) % 2^64 = r.lhsVal ∧
  r.lhsMsb.val = r.lhs2.val / 32768 ∧ r.rhsMsb.val = r.rhs2.val / 32768 ∧
  r.lt.val = ltRaw r.signed.val r.lhsVal r.rhsVal ∧
  r.res.val = ltBit r.signed.val r.invert.val r.lhsVal r.rhsVal

/-- What an active row establishes: with range-checked low words, `res` is the comparison bit. -/
def RowSpec (r : Row (F p)) : Prop :=
  r.mu ≠ 0 → r.lhs0.val < 2^32 → r.rhs0.val < 2^32 →
    r.res = ((ltBit r.signed.val r.invert.val r.lhsVal r.rhsVal : ℕ) : F p)

/-- The LT row with a byte multiplicity `μ ∈ [0, 255]`: soundness and completeness below
cover the deduplicated rows (`μ ≥ 2`) that `lt.rs` produces, with the bound coming from the
`ARE_BYTES[μ, 0]` pull rather than from an `isBit` constraint. See README, "Counted pulls". -/
def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "LT"
  main
  Spec r _ _ := RowSpec r
  channelsWithRequirements := [Alu.channelC, IsHalfC, Msb16C]
  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨lhs0, lhs1, lhs2, rhs0, rhs1, rhs2, signed, lt, lhsSubRhs0, lhsSubRhs1, lhsSubRhs2,
      lhsSubRhs3, lhsMsb, rhsMsb, invert, res, mu⟩ := input_var
    simp only [circuit_norm, main, Alu.channelC, isBit, sub, add, Add.carry0, Add.carry1, IsHalfC, Msb16C,
      Bitwise.IsHalf, Bitwise.Msb16, Bitwise.AreBytes]
    intro channel h
    tauto

  soundness := by
    circuit_proof_start [main, isBit, sub, add, Add.carry0, Add.carry1, RowSpec, Row.lhsVal, Row.rhsVal,
      dword, Alu.channel, Alu.Guarantees, Bitwise.isHalfTable, Bitwise.msb16Table, Bitwise.areBytesTable]
    obtain ⟨⟨h_mu, -⟩, h_l1, h_r1, h_s, h_i, h_lm, h_rm, h_lt, h_res, h_c0, h_c1, h_s0, h_s1, h_s2,
      h_s3⟩ := h_holds
    -- with μ = 0 every requirement is vacuous
    by_cases h0 : input_mu = 0
    · simp [h0]
    -- otherwise ARE_BYTES[μ, 0] makes μ a count of at most 255, so the pulls get their guarantees
    have hcount : CountUpTo muMax input_mu :=
      countUpTo_of_ne_zero_of_val_le h0 (by simp only [muMax]; omega)
    have hsb : IsBool input_signed := mul_one_sub_eq_zero_iff.mp h_s
    have hib : IsBool input_invert := mul_one_sub_eq_zero_iff.mp h_i
    have hs_2 := IsBool.val_lt_two hsb
    have hi_2 := IsBool.val_lt_two hib
    -- the pulled guarantees are now unconditional
    have hl1 := h_l1 hcount
    have hr1 := h_r1 hcount
    obtain ⟨hl2, hlm⟩ := h_lm hcount
    obtain ⟨hr2, hrm⟩ := h_rm hcount
    have hs0 := h_s0 hcount
    have hs1 := h_s1 hcount
    have hs2 := h_s2 hcount
    have hs3 := h_s3 hcount
    -- values of the composite limbs
    have hval_lhsHi : (input_lhs1 + 65536 * input_lhs2).val = input_lhs1.val + 65536 * input_lhs2.val :=
      val_limb (by omega)
    have hval_rhsHi : (input_rhs1 + 65536 * input_rhs2).val = input_rhs1.val + 65536 * input_rhs2.val :=
      val_limb (by omega)
    -- the comparison bit, from the pulled guarantees and the SUB carries
    have key : ∀ s i : ℕ, input_signed.val = s → input_invert.val = i →
        input_lhs0.val < 2^32 → input_rhs0.val < 2^32 →
        input_res = ((ltBit s i (input_lhs0.val + 2^32 * (input_lhs1.val + 65536 * input_lhs2.val))
          (input_rhs0.val + 2^32 * (input_rhs1.val + 65536 * input_rhs2.val)) : ℕ) : F p) := by
      intro s i hsv hiv hl0 hr0
      -- the virtual carries
      set c0 := (input_rhs0 + (input_lhsSubRhs0 + 65536 * input_lhsSubRhs1) - input_lhs0) * inv32
        with hc0
      set c1 := (input_rhs1 + 65536 * input_rhs2 + (input_lhsSubRhs2 + 65536 * input_lhsSubRhs3) + c0
        - (input_lhs1 + 65536 * input_lhs2)) * inv32 with hc1
      have hc0b : IsBool c0 := mul_one_sub_eq_zero_iff.mp h_c0
      have hc1b : IsBool c1 := mul_one_sub_eq_zero_iff.mp h_c1
      have hc0_2 := IsBool.val_lt_two hc0b
      have hc1_2 := IsBool.val_lt_two hc1b
      -- the halves of lhs_sub_rhs as words
      have hval_subLo : (input_lhsSubRhs0 + 65536 * input_lhsSubRhs1).val
          = input_lhsSubRhs0.val + 65536 * input_lhsSubRhs1.val :=
        val_limb (by omega)
      have hval_subHi : (input_lhsSubRhs2 + 65536 * input_lhsSubRhs3).val
          = input_lhsSubRhs2.val + 65536 * input_lhsSubRhs3.val :=
        val_limb (by omega)
      -- the carry identities, on naturals
      obtain ⟨e0, e1⟩ := Add.carries_lift hr0 (by omega) (by omega) (by omega) hl0 (by omega)
        hc0 hc1 hc0b hc1b
      rw [hval_subLo] at e0
      rw [hval_rhsHi, hval_subHi, hval_lhsHi] at e1
      obtain ⟨hC, hA, hB, hA2, hB2, hS, hU⟩ :=
        core hl0 hl1 hl2 hr0 hr1 hr2 hs0 hs1 hs2 hs3 hc0_2 hc1_2 hlm hrm e0 e1
      -- lt and res as field identities in the boolean values
      have hlt' : input_lt = input_signed * (input_lhsMsb * (1 - input_rhsMsb) + input_lhsMsb * c1
          + (1 - input_rhsMsb) * c1) + (1 - input_signed) * c1 := by
        rw [← sub_eq_zero]; exact h_lt
      have hres' : input_res = input_lt + input_invert - 2 * input_lt * input_invert := by
        linear_combination h_res
      rw [← ZMod.natCast_zmod_val input_signed, ← ZMod.natCast_zmod_val input_lhsMsb,
        ← ZMod.natCast_zmod_val input_rhsMsb, ← ZMod.natCast_zmod_val c1, hsv] at hlt'
      rw [← ZMod.natCast_zmod_val input_invert, hiv] at hres'
      -- the comparisons, on naturals
      simp only [ltBit, ltRaw, hS, hU]
      rcases (by omega : s = 0 ∨ s = 1) with rfl | rfl <;>
      rcases (by omega : i = 0 ∨ i = 1) with rfl | rfl <;>
      rcases (by omega : input_lhsMsb.val = 0 ∨ input_lhsMsb.val = 1) with hAv | hAv <;>
      rcases (by omega : input_rhsMsb.val = 0 ∨ input_rhsMsb.val = 1) with hBv | hBv <;>
      rcases (by omega : c1.val = 0 ∨ c1.val = 1) with hcv | hcv <;>
      simp only [hAv, hBv, hcv, Nat.cast_zero, Nat.cast_one] at hlt' hA hB hC <;>
      norm_num at hlt' hA hB hC <;>
      first
      | (exfalso; omega)
      | (subst hlt'; norm_num at hres'; simp [hAv, hBv, hC, hres'])
    refine ⟨fun _ hl0 hr0 => key _ _ rfl rfl hl0 hr0, .inr hcount, .inr hcount, .inr hcount,
      .inr hcount, .inr hcount, .inr hcount, .inr hcount, .inr hcount, ?_⟩
    intro _
    -- the flag byte, read as a natural
    have hflagsV : (4 + 32 * input_signed + 64 * input_invert : F p).val
        = 4 + 32 * input_signed.val + 64 * input_invert.val :=
      val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]) (by omega)
    refine ⟨?_, ?_, ?_,
      -- nor the three BYTEWISE clauses: opsel(AND | OR | XOR) is below opsel(LT)
      fun hflags => by exfalso; rw [hflagsV] at hflags; simp only [opselAND] at hflags; omega,
      fun hflags => by exfalso; rw [hflagsV] at hflags; simp only [opselOR] at hflags; omega,
      fun hflags => by exfalso; rw [hflagsV] at hflags; simp only [opselXOR] at hflags; omega,
      -- nor MUL: opsel(MUL) + 32·ls + 64·rs + 128·h ≡ 7 (mod 32), opsel(LT) + 32·s + 64·i ≡ 4
      fun ls rs hg hls hrs hhg hflags => by
        exfalso; rw [hflagsV] at hflags; have : opselMUL = 7 := rfl; omega,
      fun s rm hs hrm hflags => by
        exfalso; rw [hflagsV] at hflags; have : opselDIVREM = 8 := rfl; omega⟩
    · intro s i hs hi hflags hl0 hr0
      rw [hflagsV] at hflags; simp only [opselLT] at hflags
      rw [key s i (by omega) (by omega) hl0 hr0, hval_lhsHi, hval_rhsHi]
    · -- the EQ clause does not apply: opsel(LT) + 32·s + 64·i ≠ opsel(EQ) + 64·i'
      intro i hi hflags
      exfalso; rw [hflagsV] at hflags; simp only [opselEQ] at hflags; omega
    · -- nor the SHIFT clause: opsel(SHIFT) + w + 32·s + 64·d ≡ 5 or 6 (mod 32)
      intro w s d hw hs hd hflags
      exfalso; rw [hflagsV] at hflags; simp only [opselSHIFT] at hflags; omega

  ProverAssumptions r _ _ := Honest r

  completeness := by
    circuit_proof_start [main, isBit, sub, add, Add.carry0, Add.carry1, Alu.channel, Alu.Guarantees,
      Bitwise.isHalfTable, Bitwise.msb16Table, Bitwise.areBytesTable, Honest, Row.lhsVal, Row.rhsVal]
    obtain ⟨hmu, hsb, hib, hl0, hl1, hl2, hr0, hr1, hr2, hs0, hs1, hs2, hs3, hsum, hlm, hrm, hlt, hres⟩ :=
      h_assumptions
    set L := input_lhs0.val + 2^32 * (input_lhs1.val + 65536 * input_lhs2.val) with hL
    set R := input_rhs0.val + 2^32 * (input_rhs1.val + 65536 * input_rhs2.val) with hR
    -- the composite limbs as words
    have hval_lhsHi : (input_lhs1 + 65536 * input_lhs2).val = input_lhs1.val + 65536 * input_lhs2.val :=
      val_limb (by omega)
    have hval_rhsHi : (input_rhs1 + 65536 * input_rhs2).val = input_rhs1.val + 65536 * input_rhs2.val :=
      val_limb (by omega)
    have hval_subLo : (input_lhsSubRhs0 + 65536 * input_lhsSubRhs1).val
        = input_lhsSubRhs0.val + 65536 * input_lhsSubRhs1.val :=
      val_limb (by omega)
    have hval_subHi : (input_lhsSubRhs2 + 65536 * input_lhsSubRhs3).val
        = input_lhsSubRhs2.val + 65536 * input_lhsSubRhs3.val :=
      val_limb (by omega)
    -- the honest carries
    have hl1' : (input_rhs1 + 65536 * input_rhs2).val < 2^32 := by omega
    have hr0' : (input_lhsSubRhs0 + 65536 * input_lhsSubRhs1).val < 2^32 := by omega
    have hr1' : (input_lhsSubRhs2 + 65536 * input_lhsSubRhs3).val < 2^32 := by omega
    have hs1' : (input_lhs1 + 65536 * input_lhs2).val < 2^32 := by omega
    obtain ⟨k0, k1, hk0, hk1, e0, e1, hc0k, hc1k⟩ :=
      Add.carries_of_sum hr0 hl1' hr0' hr1' hl0 hs1'
        (by simp only [dword, hval_lhsHi, hval_rhsHi, hval_subLo, hval_subHi]; omega)
    rw [hval_subLo] at e0
    rw [hval_rhsHi, hval_subHi, hval_lhsHi] at e1
    have hA2 : input_lhsMsb.val < 2 := by omega
    have hB2 : input_rhsMsb.val < 2 := by omega
    obtain ⟨hC, hA, hB, -, -, hS, hU⟩ :=
      core hl0 hl1 hl2 hr0 hr1 hr2 hs0 hs1 hs2 hs3 hk0 hk1 hlm hrm e0 e1
    have hpoly := ltRaw_eq_poly (IsBool.val_lt_two hsb) hA2 hB2 hk1 hC hA hB hS hU
    have hlt_raw : input_lt = ((ltRaw input_signed.val L R : ℕ) : F p) := by
      rw [← hlt, ZMod.natCast_zmod_val]
    have hres_cast : input_res = ((ltRaw input_signed.val L R + input_invert.val
        - 2 * ltRaw input_signed.val L R * input_invert.val : ℕ) : F p) := by
      rw [← ltBit_eq (IsBool.val_lt_two hib), ← hres, ZMod.natCast_zmod_val]
    refine ⟨⟨hmu, by simp⟩, fun _ => by omega, fun _ => by omega,
      mul_one_sub_eq_zero_iff.mpr hsb, mul_one_sub_eq_zero_iff.mpr hib,
      fun _ => ⟨by omega, hlm⟩, fun _ => ⟨by omega, hrm⟩, ?_, ?_, ?_, ?_,
      fun _ => by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega⟩
    · exact lt_constraint (ZMod.natCast_zmod_val input_signed).symm
        (ZMod.natCast_zmod_val input_lhsMsb).symm (ZMod.natCast_zmod_val input_rhsMsb).symm hc1k
        (IsBool.val_lt_two hsb) hB2 (by rw [hlt_raw, hpoly])
    · exact res_constraint hlt_raw (ZMod.natCast_zmod_val input_invert).symm ltRaw_lt_two
        (IsBool.val_lt_two hib) hres_cast
    · rw [hc0k]; rcases (by omega : k0 = 0 ∨ k0 = 1) with rfl | rfl <;> simp
    · rw [hc1k]; rcases (by omega : k1 = 0 ∨ k1 = 1) with rfl | rfl <;> simp

end LambdaVM.LT
