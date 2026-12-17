module

public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.BigOperators.Field

@[expose] public section

/-!
# Soundness of the verifier's LogUp check

The verifier never sees the bus messages: they live in the committed tables. What it checks is
one equation over the challenge field, at two challenges `α` and `z` drawn after the tables are
committed. Every interaction `i` is one leaf of the LogUp trees, a fraction with numerator the
signed multiplicity `nᵢ` and denominator

  `z − (b + α·v₁ + α²·v₂ + …)`

where `(b, v₁, v₂, …)` is the message with its bus ID in front
(`crypto/stark/src/multilinear_logup.rs`; `spec/logup.typ` in the spec update of PR #1049).
The verifier rejects a zero denominator and accepts only if the fractions add up to zero
(`Passes`). With the public COMMIT counterparty moved to the left-hand side, this is the check
`Σ global fractions = O` of `prover/src/block_whir/verifier.rs`; see `Commit.lean`.

What the model needs is balance message by message (`Balanced`): for every message, the
signed multiplicities of the interactions carrying it add up to zero. This file proves that the
one equation gives that, except for few challenges:

* `card_passes_le`: pick a message `m` that does not balance; once `α` maps no other message to
  `m`'s value, the check passes for at most `n` values of `z`, where `n` is the number of
  interactions;
* `card_collisions_le`: `α` fails to do so for at most `n · L` values, where `L` bounds the
  message length;
* `card_bad_challenges_le`: so an unbalanced bus passes for at most `(n · L + n) · |K|` of the
  `|K|²` challenge pairs, a fraction `(n · L + n) / |K|`;
* `passes_of_balanced` (completeness): a balanced bus passes at every challenge pair with no zero
  denominator.

How the verifier knows the leaf values (GKR, the constraint sumcheck, WHIR) and Fiat-Shamir are
not modelled: here the leaves are given, and the challenges are drawn after them.
-/

namespace LambdaVM.Verifier.LogUp

open Polynomial Finset

variable {K : Type} [Field K] [DecidableEq K]

/-! ## Compressing a message -/

/-- A message compressed with `α`: `(a₀, a₁, a₂, …) ↦ a₀ + α·a₁ + α²·a₂ + …`, by Horner's rule.
With the bus ID as `a₀` this is the tuple part of the verifier's denominator. -/
def compress (α : K) : List K → K
  | [] => 0
  | a :: m => a + α * compress α m

/-- The message as a polynomial in `α`, so that compressing is evaluating. -/
noncomputable def msgPoly : List K → K[X]
  | [] => 0
  | a :: m => C a + X * msgPoly m

omit [DecidableEq K] in
lemma eval_msgPoly (α : K) (m : List K) : (msgPoly m).eval α = compress α m := by
  induction m with
  | nil => simp [msgPoly, compress]
  | cons a m ih => simp [msgPoly, compress, ih]

omit [DecidableEq K] in
lemma natDegree_msgPoly_le (m : List K) : (msgPoly m).natDegree ≤ m.length := by
  induction m with
  | nil => simp [msgPoly]
  | cons a m ih =>
    simp only [msgPoly, List.length_cons]
    refine (natDegree_add_le _ _).trans (max_le (by simp) ?_)
    calc (X * msgPoly m).natDegree ≤ X.natDegree + (msgPoly m).natDegree := natDegree_mul_le
      _ ≤ 1 + m.length := add_le_add natDegree_X_le ih
      _ = m.length + 1 := by ring

omit [DecidableEq K] in
@[simp] lemma coeff_msgPoly_cons_zero (a : K) (m : List K) : (msgPoly (a :: m)).coeff 0 = a := by
  simp [msgPoly]

omit [DecidableEq K] in
/-- Two messages of the same length are the same message if their polynomials are equal. -/
lemma eq_of_msgPoly_eq {m m' : List K} (hlen : m.length = m'.length)
    (h : msgPoly m = msgPoly m') : m = m' := by
  induction m generalizing m' with
  | nil => cases m' <;> simp_all
  | cons a m ih =>
    cases m' with
    | nil => simp at hlen
    | cons b m' =>
      have hab : a = b := by simpa using congrArg (coeff · 0) h
      subst hab
      have hX : X * msgPoly m = X * msgPoly m' := by
        simp only [msgPoly] at h
        exact add_left_cancel h
      rw [ih (by simpa using hlen) (mul_left_cancel₀ X_ne_zero hX)]

/-! ## The check and what it should establish

The interactions are indexed by a finite type `ι`; interaction `i` has numerator `num i` and
message `msg i` (bus ID first). -/

variable {ι : Type} [Fintype ι]

/-- The verifier's check at the challenges `α, z`: no denominator vanishes, and the fractions
add up to zero. -/
def Passes (num : ι → K) (msg : ι → List K) (α z : K) : Prop :=
  (∀ i, z ≠ compress α (msg i)) ∧ ∑ i, num i / (z - compress α (msg i)) = 0

/-- Balance message by message: for every message, the numerators of the interactions that
carry it add up to zero. -/
def Balanced (num : ι → K) (msg : ι → List K) : Prop :=
  ∀ m : List K, ∑ i with msg i = m, num i = 0

/-- `α` tells the message `m` apart from the others: no other message compresses to the value
`m` compresses to. -/
def SeparatesFrom (msg : ι → List K) (m : List K) (α : K) : Prop :=
  ∀ i, compress α (msg i) = compress α m → msg i = m

/-! ## One challenge `z`, for a good `α`

Pick a message `m` that does not balance. If `α` separates it from the others, the group of
fractions with denominator `z − compress α m` adds up to `m`'s nonzero sum.

Group the fractions by denominator: with `D` the set of compressed messages and `c v` the sum of
the numerators compressing to `v`, the sum is `Σ_{v ∈ D} c v / (z − v)`. Multiplied by
`∏_{w ∈ D} (z − w)` it is the polynomial `P(z) = Σ_{v ∈ D} c v · ∏_{w ∈ D, w ≠ v} (z − w)`, of
degree below `|D|`. At `z = v` every term but one vanishes, so `P(v) = c v · ∏_{w ≠ v} (v − w)`:
if some `c v` is nonzero, `P` is not the zero polynomial and has fewer than `|D|` roots. -/

section OneZ

variable (num : ι → K) (msg : ι → List K) (α : K)

/-- The polynomial `P` above. -/
noncomputable def clearedPoly : K[X] :=
  let fp := fun i => compress α (msg i)
  let D := univ.image fp
  ∑ v ∈ D, C (∑ i with fp i = v, num i) * ∏ w ∈ D.erase v, (X - C w)

lemma natDegree_clearedPoly_le : (clearedPoly num msg α).natDegree ≤ Fintype.card ι := by
  set fp := fun i => compress α (msg i)
  set D := univ.image fp
  have hD : D.card ≤ Fintype.card ι := card_image_le
  refine natDegree_sum_le_of_forall_le _ _ fun v hv => ?_
  refine (natDegree_C_mul_le _ _).trans ((natDegree_prod_le _ _).trans ?_)
  simp only [natDegree_X_sub_C, sum_const, smul_eq_mul, mul_one]
  exact (card_erase_le).trans hD

/-- Away from the poles, `P(z)` is the fraction sum times `∏ (z − w)`. -/
lemma eval_clearedPoly {z : K} (hz : ∀ i, z ≠ compress α (msg i)) :
    (clearedPoly num msg α).eval z =
      (∑ i, num i / (z - compress α (msg i))) *
        ∏ w ∈ univ.image (fun i => compress α (msg i)), (z - w) := by
  set fp := fun i => compress α (msg i)
  set D := univ.image fp
  have hzD : ∀ w ∈ D, z - w ≠ 0 := by
    intro w hw
    obtain ⟨i, -, rfl⟩ := mem_image.1 hw
    exact sub_ne_zero.2 (hz i)
  -- regroup the fraction sum by denominator
  have hgroup : ∑ i, num i / (z - fp i) = ∑ v ∈ D, (∑ i with fp i = v, num i) / (z - v) := by
    rw [← sum_fiberwise_of_maps_to (g := fp) (t := D) (fun i _ => mem_image_of_mem fp (mem_univ i))]
    refine sum_congr rfl fun v _ => ?_
    rw [sum_div]
    exact sum_congr rfl fun i hi => by rw [(mem_filter.1 hi).2]
  simp only [clearedPoly, eval_finsetSum, eval_mul, eval_C, eval_prod, eval_sub, eval_X]
  change _ = (∑ i, num i / (z - fp i)) * ∏ w ∈ D, (z - w)
  rw [hgroup, sum_mul]
  refine sum_congr rfl fun v hv => ?_
  rw [← mul_prod_erase D (fun w => z - w) hv, ← mul_assoc, div_mul_cancel₀ _ (hzD v hv)]

/-- At a compressed message `v`, only the term of `v` survives. -/
lemma eval_clearedPoly_at {i₀ : ι} :
    (clearedPoly num msg α).eval (compress α (msg i₀)) =
      (∑ i with compress α (msg i) = compress α (msg i₀), num i) *
        ∏ w ∈ (univ.image (fun i => compress α (msg i))).erase (compress α (msg i₀)),
          (compress α (msg i₀) - w) := by
  set fp := fun i => compress α (msg i)
  set D := univ.image fp
  have hv₀ : fp i₀ ∈ D := mem_image_of_mem fp (mem_univ i₀)
  simp only [clearedPoly, eval_finsetSum, eval_mul, eval_C, eval_prod, eval_sub, eval_X]
  rw [sum_eq_single_of_mem (fp i₀) hv₀]
  intro v hv hne
  rw [prod_eq_zero (i := fp i₀) (mem_erase.2 ⟨fun h => hne h.symm, hv₀⟩) (sub_self _), mul_zero]

/-- **One challenge.** If the numerators carrying `m` do not add up to zero and `α` separates `m`
from the other messages, the check passes for at most `n` values of `z`. -/
theorem card_passes_le (m : List K) (hm : ∑ i with msg i = m, num i ≠ 0)
    (hsep : SeparatesFrom msg m α)
    (Z : Finset K) (hZ : ∀ z ∈ Z, Passes num msg α z) : Z.card ≤ Fintype.card ι := by
  set fp := fun i => compress α (msg i)
  set D := univ.image fp
  -- some interaction carries `m`
  obtain ⟨i₀, hi₀⟩ : ∃ i₀, msg i₀ = m := by
    by_contra hnone
    exact hm (sum_eq_zero fun i hi => absurd (mem_filter.1 hi).2 fun h => hnone ⟨i, h⟩)
  -- by separation, the group of `m`'s compressed value is the group of `m`
  have hc : ∑ i with fp i = fp i₀, num i ≠ 0 := by
    have : (univ.filter fun i => fp i = fp i₀) = univ.filter fun i => msg i = m := by
      ext i
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨fun h => hsep i (by simpa [fp, hi₀] using h), fun h => by simp only [fp, h, hi₀]⟩
    rwa [this]
  -- so the cleared polynomial is not zero
  have hP : clearedPoly num msg α ≠ 0 := by
    intro hzero
    have h := eval_clearedPoly_at num msg α (i₀ := i₀)
    rw [hzero, eval_zero] at h
    refine mul_ne_zero hc (prod_ne_zero_iff.2 fun w hw => sub_ne_zero.2 ?_) h.symm
    exact fun h' => (mem_erase.1 hw).1 h'.symm
  -- every passing `z` is one of its roots
  have hroots : Z.val ⊆ (clearedPoly num msg α).roots := by
    intro z hz
    have hpass := hZ z hz
    rw [mem_roots hP, IsRoot.def, eval_clearedPoly num msg α hpass.1, hpass.2, zero_mul]
  exact (card_le_degree_of_subset_roots hroots).trans (natDegree_clearedPoly_le num msg α)

end OneZ

/-! ## Completeness

The converse: a balanced bus passes the check at every pair of challenges where no denominator
vanishes. Grouped by message, every group's numerators add up to zero. -/

/-- **Completeness of the LogUp check.** If the bus is balanced, the check passes at every `α, z`
with no zero denominator. -/
theorem passes_of_balanced (num : ι → K) (msg : ι → List K) (hbal : Balanced num msg) (α z : K)
    (hz : ∀ i, z ≠ compress α (msg i)) : Passes num msg α z := by
  refine ⟨hz, ?_⟩
  rw [← sum_fiberwise_of_maps_to (g := msg) (t := univ.image msg)
    (fun i _ => mem_image_of_mem msg (mem_univ i))]
  refine sum_eq_zero fun m _ => ?_
  calc ∑ i with msg i = m, num i / (z - compress α (msg i))
      = ∑ i with msg i = m, num i / (z - compress α m) :=
        sum_congr rfl fun i hi => by rw [(mem_filter.1 hi).2]
    _ = (∑ i with msg i = m, num i) / (z - compress α m) := (sum_div _ _ _).symm
    _ = 0 := by rw [hbal m, zero_div]

/-! ## The challenge `α`

Another message compresses to the value of `m` only at a root of the difference of their
polynomials, which has at most `L` roots. One root set per interaction: at most `n · L` values. -/

/-- **Collisions.** If messages other than `m` have polynomials other than `m`'s (true for
messages of one bus, which have one length, and for messages of different buses, whose bus IDs
differ), and messages have at most `L` entries, at most `n · L` values of `α` fail to separate
`m` from the others. -/
theorem card_collisions_le (msg : ι → List K) (m : List K) (L : ℕ)
    (hlen : ∀ i, (msg i).length ≤ L) (hmlen : m.length ≤ L)
    (hpoly : ∀ i, msg i ≠ m → msgPoly (msg i) ≠ msgPoly m)
    (A : Finset K) (hA : ∀ α ∈ A, ¬ SeparatesFrom msg m α) :
    A.card ≤ Fintype.card ι * L := by
  let diff : ι → K[X] := fun i => msgPoly (msg i) - msgPoly m
  let others := (univ : Finset ι).filter fun i => msg i ≠ m
  have hsub : A ⊆ others.biUnion fun i => (diff i).roots.toFinset := by
    intro α hα
    obtain ⟨i, hi⟩ := not_forall.1 (hA α hα)
    obtain ⟨hcomp, hne⟩ := Classical.not_imp.1 hi
    refine mem_biUnion.2 ⟨i, mem_filter.2 ⟨mem_univ _, hne⟩, ?_⟩
    rw [Multiset.mem_toFinset, mem_roots (sub_ne_zero.2 (hpoly i hne)), IsRoot.def]
    simp [eval_msgPoly, hcomp]
  have hdeg : ∀ i ∈ others, ((diff i).roots.toFinset).card ≤ L := fun i _ =>
    (Multiset.toFinset_card_le _).trans <| (card_roots' _).trans <|
      (natDegree_sub_le _ _).trans <|
        max_le ((natDegree_msgPoly_le _).trans (hlen _)) ((natDegree_msgPoly_le _).trans hmlen)
  calc A.card ≤ _ := card_le_card hsub
    _ ≤ ∑ i ∈ others, ((diff i).roots.toFinset).card := card_biUnion_le
    _ ≤ ∑ _i ∈ others, L := sum_le_sum hdeg
    _ = others.card * L := by rw [sum_const, smul_eq_mul]
    _ ≤ Fintype.card ι * L := by
      gcongr
      exact card_filter_le _ _

/-! ## Both challenges -/

open scoped Classical in
/-- **Soundness of the LogUp check.** If the bus is not balanced, the check passes for at most
`(n · L + n) · |K|` of the `|K|²` pairs `(α, z)`: drawn uniformly, it passes with probability
at most `(n · L + n) / |K|`. -/
theorem card_bad_challenges_le [Fintype K] (num : ι → K) (msg : ι → List K) (L : ℕ)
    (hlen : ∀ i, (msg i).length ≤ L)
    (hpoly : ∀ i j, msg i ≠ msg j → msgPoly (msg i) ≠ msgPoly (msg j))
    (hbal : ¬ Balanced num msg) :
    (univ.filter fun αz : K × K => Passes num msg αz.1 αz.2).card ≤
      (Fintype.card ι * L + Fintype.card ι) * Fintype.card K := by
  classical
  -- a message that does not balance, carried by some interaction
  obtain ⟨m, hm⟩ := not_forall.1 hbal
  obtain ⟨i₀, hi₀⟩ : ∃ i₀, msg i₀ = m := by
    by_contra hnone
    exact hm (sum_eq_zero fun i hi => absurd (mem_filter.1 hi).2 fun h => hnone ⟨i, h⟩)
  let bad := univ.filter fun α : K => ¬ SeparatesFrom msg m α
  -- count the pairs one `α` at a time
  have hsplit : (univ.filter fun αz : K × K => Passes num msg αz.1 αz.2).card =
      ∑ α, (univ.filter fun z => Passes num msg α z).card := by
    simp only [card_filter, Fintype.sum_prod_type]
  have hpoint : ∀ α, (univ.filter fun z => Passes num msg α z).card ≤
      (if α ∈ bad then Fintype.card K else 0) + Fintype.card ι := by
    intro α
    by_cases hα : α ∈ bad
    · simp only [hα, ↓reduceIte]
      exact (card_le_univ _).trans (Nat.le_add_right _ _)
    · have hsep : SeparatesFrom msg m α := by simpa [bad] using hα
      simp only [hα, ↓reduceIte, zero_add]
      exact card_passes_le num msg α m hm hsep _ fun z hz => (mem_filter.1 hz).2
  have hbad : bad.card ≤ Fintype.card ι * L :=
    card_collisions_le msg m L hlen (hi₀ ▸ hlen i₀) (fun i hne => hi₀ ▸ hpoly i i₀ (hi₀ ▸ hne))
      bad fun α hα => (mem_filter.1 hα).2
  rw [hsplit]
  calc ∑ α, (univ.filter fun z => Passes num msg α z).card
      ≤ ∑ α, ((if α ∈ bad then Fintype.card K else 0) + Fintype.card ι) := sum_le_sum fun α _ => hpoint α
    _ = bad.card * Fintype.card K + Fintype.card K * Fintype.card ι := by
      rw [sum_add_distrib, sum_ite_mem, univ_inter, sum_const, sum_const, card_univ,
        smul_eq_mul, smul_eq_mul]
    _ ≤ Fintype.card ι * L * Fintype.card K + Fintype.card K * Fintype.card ι := by gcongr
    _ = (Fintype.card ι * L + Fintype.card ι) * Fintype.card K := by ring

end LambdaVM.Verifier.LogUp
