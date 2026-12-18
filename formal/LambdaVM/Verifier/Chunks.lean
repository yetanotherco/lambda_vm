module

public import LambdaVM.Verifier.Gkr

@[expose] public section

/-!
# A cut table's chunks

In the default format (`ArgueFormat::BATCHED`, `GkrPack::PRODUCTION` in
`crypto/multilinear/src/whir_chain.rs`) a large table's tree is cut into `c ≤ 2^ℓ` chunks of the
same height: the top `ℓ` slot bits of its leaves index the chunk. Each chunk is its own tree in
lockstep GKR (`GkrLockstep.lean`), and leaves a claim at the same point `P`. The verifier draws
`s' ∈ K^ℓ` and combines them into one claim of the whole tree at `s' ‖ P`
(`combine_chunk_claims` in `crypto/stark/src/multilinear_table/batched.rs`):

`p̃ = Σ_{j<c} eq(s', j) · p̃_j`, `q̃ = Σ_{j<c} eq(s', j) · q̃_j + Σ_{c≤j<2^ℓ} eq(s', j)`:

the chunks past the last are padding, `p ≡ 0` and `q ≡ 1`, and are never built. That claim is
the one the group's sumcheck checks (`Argue.lean`). Here the chunks that are built are any set
`real` of the `2^ℓ` indices; in Rust they are the first `c`. The tree here has `ℓ + m`
variables and `Argue`'s has `b + n`, with `b = ℓ + b'` slot variables: `ℓ + (b' + n)` and
`(ℓ + b') + n` are equal but not the same type, and `Block.combine_argue_holds` and
`Block.combine_argue_sound` join the two.

* `combine_holds` (completeness): if every chunk's claim is true, so is the combined one, at
  every `s'`; it is `Sumcheck.mle_append`.
* `sound`: if some chunk's claim is false, the combined one is true for at most `ℓ · |K|^(ℓ−1)`
  values of `s'`: its error is the extension of the chunks' errors at `s'`, a nonzero multilinear
  polynomial in `ℓ` variables (`Fixed.card_zeros_mul_le`).
-/

namespace LambdaVM.Verifier.Chunks

open Finset Fixed Sumcheck

variable {K : Type} [Field K] {ℓ m : ℕ}

/-- Chunk `j` of a layer: its leaves whose top `ℓ` bits are `j`. -/
def chunk (c : (Fin (ℓ + m) → Bool) → K) (j : Fin ℓ → Bool) : (Fin m → Bool) → K :=
  fun y => c (Fin.append j y)

/-- The chunks outside `real` are padding: numerators `0`, denominators `1`. -/
def Padded (real : Finset (Fin ℓ → Bool)) (num den : (Fin (ℓ + m) → Bool) → K) : Prop :=
  ∀ j ∉ real, ∀ y, chunk num j y = 0 ∧ chunk den j y = 1

/-- The chunks' claims `(P, p_j, q_j)`, `j ∈ real`, combined at `s'` (`combine_chunk_claims`). -/
def combine (real : Finset (Fin ℓ → Bool)) (P : Fin m → K) (p q : (Fin ℓ → Bool) → K)
    (s' : Fin ℓ → K) : Gkr.Claim K (ℓ + m) where
  point := Fin.append s' P
  p := ∑ j ∈ real, eqw ℓ s' (boolPoint j) * p j
  q := ∑ j ∈ real, eqw ℓ s' (boolPoint j) * q j + ∑ j ∈ univ \ real, eqw ℓ s' (boolPoint j)

/-- The claim of chunk `j`: `(P, p_j, q_j)`. -/
def chunkClaim (P : Fin m → K) (p q : (Fin ℓ → Bool) → K) (j : Fin ℓ → Bool) : Gkr.Claim K m :=
  ⟨P, p j, q j⟩

/-- The extension of the whole layer at `s' ‖ P`: the chunks' at `P`, weighted by `eq(s', j)`. -/
lemma mle_append_point (c : (Fin (ℓ + m) → Bool) → K) (s' : Fin ℓ → K) (P : Fin m → K) :
    mle (ℓ + m) c (Fin.append s' P) =
      ∑ j, eqw ℓ s' (boolPoint j) * mle m (chunk c j) P := by
  rw [mle_append]
  have hs : slotPt (Fin.append s' P) = s' := funext fun i => Fin.append_left _ _ _
  have hP : rowPt (Fin.append s' P) = P := funext fun i => Fin.append_right _ _ _
  rw [hs, hP]
  rfl

variable (real : Finset (Fin ℓ → Bool)) (P : Fin m → K) (p q : (Fin ℓ → Bool) → K)
  (num den : (Fin (ℓ + m) → Bool) → K)

/-- The error of chunk `j`'s numerator claim; `0` for a padding chunk. -/
def errP (j : Fin ℓ → Bool) : K := if j ∈ real then p j - mle m (chunk num j) P else 0

/-- The error of chunk `j`'s denominator claim; `0` for a padding chunk. -/
def errQ (j : Fin ℓ → Bool) : K := if j ∈ real then q j - mle m (chunk den j) P else 0

/-- The combined claim's errors are the extensions of the chunks' errors at `s'`. -/
lemma combine_errors (hpad : Padded real num den) (s' : Fin ℓ → K) :
    (combine real P p q s').p - mle (ℓ + m) num (Fin.append s' P) = mle ℓ (errP real P p num) s' ∧
      (combine real P p q s').q - mle (ℓ + m) den (Fin.append s' P) =
        mle ℓ (errQ real P q den) s' := by
  have hnum : ∀ j ∉ real, mle m (chunk num j) P = 0 := fun j hj => by
    rw [show chunk num j = fun _ => 0 from funext fun y => (hpad j hj y).1, mle_const]
  have hden : ∀ j ∉ real, mle m (chunk den j) P = 1 := fun j hj => by
    rw [show chunk den j = fun _ => 1 from funext fun y => (hpad j hj y).2, mle_const]
  have hsplit : ∀ f : (Fin ℓ → Bool) → K, ∑ j, f j = ∑ j ∈ real, f j + ∑ j ∈ univ \ real, f j :=
    fun f => by rw [add_comm, sum_sdiff (subset_univ real)]
  refine ⟨?_, ?_⟩
  · rw [mle_append_point, mle_eq_sum, hsplit,
      hsplit (fun j => eqw ℓ s' (boolPoint j) * errP real P p num j)]
    have h1 : ∑ j ∈ real, eqw ℓ s' (boolPoint j) * errP real P p num j =
        ∑ j ∈ real, eqw ℓ s' (boolPoint j) * (p j - mle m (chunk num j) P) :=
      sum_congr rfl fun j hj => by simp [errP, hj]
    have h2 : ∑ j ∈ univ \ real, eqw ℓ s' (boolPoint j) * errP real P p num j = 0 :=
      sum_eq_zero fun j hj => by simp [errP, (mem_sdiff.1 hj).2]
    have h3 : ∑ j ∈ univ \ real, eqw ℓ s' (boolPoint j) * mle m (chunk num j) P = 0 :=
      sum_eq_zero fun j hj => by rw [hnum j (mem_sdiff.1 hj).2, mul_zero]
    rw [h1, h2, h3]
    simp only [combine, mul_sub, sum_sub_distrib, add_zero]
  · rw [mle_append_point, mle_eq_sum, hsplit,
      hsplit (fun j => eqw ℓ s' (boolPoint j) * errQ real P q den j)]
    have h1 : ∑ j ∈ real, eqw ℓ s' (boolPoint j) * errQ real P q den j =
        ∑ j ∈ real, eqw ℓ s' (boolPoint j) * (q j - mle m (chunk den j) P) :=
      sum_congr rfl fun j hj => by simp [errQ, hj]
    have h2 : ∑ j ∈ univ \ real, eqw ℓ s' (boolPoint j) * errQ real P q den j = 0 :=
      sum_eq_zero fun j hj => by simp [errQ, (mem_sdiff.1 hj).2]
    have h3 : ∑ j ∈ univ \ real, eqw ℓ s' (boolPoint j) * mle m (chunk den j) P =
        ∑ j ∈ univ \ real, eqw ℓ s' (boolPoint j) :=
      sum_congr rfl fun j hj => by rw [hden j (mem_sdiff.1 hj).2, mul_one]
    rw [h1, h2, h3]
    simp only [combine, mul_sub, sum_sub_distrib, add_zero]
    ring

/-- **Completeness.** If the chunks outside `real` are padding and every chunk's claim is true,
the combined claim is true of the whole layer, at every `s'`. -/
theorem combine_holds (hpad : Padded real num den)
    (hholds : ∀ j ∈ real, (chunkClaim P p q j).Holds (chunk num j) (chunk den j))
    (s' : Fin ℓ → K) : (combine real P p q s').Holds num den := by
  have hp : errP real P p num = 0 := funext fun j => by
    by_cases hj : j ∈ real
    · have h := (hholds j hj).1
      simp only [chunkClaim] at h
      simp [errP, hj, h]
    · simp [errP, hj]
  have hq : errQ real P q den = 0 := funext fun j => by
    by_cases hj : j ∈ real
    · have h := (hholds j hj).2
      simp only [chunkClaim] at h
      simp [errQ, hj, h]
    · simp [errQ, hj]
  obtain ⟨h1, h2⟩ := combine_errors real P p q num den hpad s'
  rw [hp, show mle ℓ (0 : (Fin ℓ → Bool) → K) s' = 0 from mle_const ℓ 0 s'] at h1
  rw [hq, show mle ℓ (0 : (Fin ℓ → Bool) → K) s' = 0 from mle_const ℓ 0 s'] at h2
  exact ⟨sub_eq_zero.1 h1, sub_eq_zero.1 h2⟩

open scoped Classical in
/-- **Soundness.** If the chunks outside `real` are padding and some chunk's claim is false, the
combined claim is true for at most a fraction `ℓ / |K|` of the challenges `s'`. -/
theorem sound [Fintype K] (hpad : Padded real num den)
    (hbad : ∃ j ∈ real, ¬ (chunkClaim P p q j).Holds (chunk num j) (chunk den j)) :
    (univ.filter fun s' : Fin ℓ → K => (combine real P p q s').Holds num den).card *
        Fintype.card K ≤ ℓ * Fintype.card K ^ ℓ := by
  obtain ⟨j, hj, hnot⟩ := hbad
  have herr := combine_errors real P p q num den hpad
  by_cases hp : p j = mle m (chunk num j) P
  · have hq : q j ≠ mle m (chunk den j) P := fun hq => hnot ⟨hp, hq⟩
    have hne : errQ real P q den ≠ 0 := fun h0 => hq <| by
      have := congrFun h0 j
      simpa [errQ, hj, sub_eq_zero] using this
    refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun s' hs' => ?_))
      (card_zeros_mul_le ℓ _ hne)
    simp only [zeros, mem_filter, mem_univ, true_and] at hs' ⊢
    rw [← (herr s').2]
    exact sub_eq_zero.2 hs'.2
  · have hne : errP real P p num ≠ 0 := fun h0 => hp <| by
      have := congrFun h0 j
      simpa [errP, hj, sub_eq_zero] using this
    refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun s' hs' => ?_))
      (card_zeros_mul_le ℓ _ hne)
    simp only [zeros, mem_filter, mem_univ, true_and] at hs' ⊢
    rw [← (herr s').1]
    exact sub_eq_zero.2 hs'.1

end LambdaVM.Verifier.Chunks
