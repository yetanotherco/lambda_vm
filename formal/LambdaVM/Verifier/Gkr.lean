module

public import LambdaVM.Verifier.Sumcheck
public import LambdaVM.Verifier.Witness
public import LambdaVM.Verifier.Commit

@[expose] public section

/-!
# GKR on the LogUp fraction trees

This file models the plain GKR of `crypto/multilinear/src/gkr.rs`: one tree, one layer at a
time. The block verifier runs the batched form (`gkr_lockstep.rs`): the trees of a bin
together, weighted with powers of a challenge, and two layers at a time. That form is
`GkrLockstep.lean`, which reuses this file's tree, claims and lines.

`LogUp.lean` and `Witness.lean` take the leaves as given: the check there is
`Σᵢ numᵢ / (z − compress α msgᵢ) = 0`, one fraction per interaction. The verifier does not add
up the leaves. The prover sends, for each tree, a *root* `(P, Q)`; the verifier adds up the
ratios `P / Q` of the roots and uses GKR to be convinced that each root is the sum of the
tree's leaves ("From a row to a fraction" and "Fraction trees in lockstep" in `spec/logup.typ`
of PR #1049).

**The tree** (`root`). A layer is `2ⁿ` fractions, numerators `p` and denominators `q`, indexed
by `n` bits. The layer above adds them in pairs, on the first bit:
`(p₀, q₀), (p₁, q₁) ↦ (p₀ · q₁ + p₁ · q₀, q₀ · q₁)` (`foldP`, `foldQ`). After `n` steps one
fraction is left: its ratio is the sum of the leaves' ratios (`root_ratio`) and its denominator
their product (`root_snd`).

**One layer** (`layerAccepts`, `layerClaim`). The verifier holds a claim: the values `P, Q` of
the extensions of a layer of `k` variables at a point. It draws `λ` and runs a sumcheck for
`Σₓ eq(point, x) · (p₀(x) · q₁(x) + p₁(x) · q₀(x) + λ · q₀(x) · q₁(x)) = P + λ · Q`, where
`p₀, p₁, q₀, q₁` are the extensions of the halves of the layer below. At the sumcheck's point `r`
the prover sends those four values (`Halves`) and the verifier checks the relation with them. It
draws `c` and is left with a claim on the layer below at `(c, r)`: `(1 − c) · p₀ + c · p₁`, and
the same for `q`.

**The whole tree** (`Accepts`, `claim`). `n` layers, from the root down. The claim left at the
end is about the leaves.

* `layer_sound`: a false claim on a layer becomes a true claim on the layer below for a
  fraction at most `(3k + 2) / |K|` of the layer's challenges;
* `sound`: if the root the prover sent is not the tree's root, the verifier accepts and is left
  with a true claim on the leaves for a fraction at most `Σ_{k<n} (3k + 2) / |K|` of the
  challenges;
* `layer_complete`, `complete`: the honest prover, who sends the true root and in every layer
  the true four values, is accepted at every challenge and leaves a true claim on the leaves;
* `passes_iff_rootsCheck`, `witness_passes_iff_rootsCheck`: the verifier's check on the roots,
  made on the true roots (`RootsCheck`), is `LogUp.Passes` on the leaves, those of
  `Witness.lean` in particular;
* `check_iff_rootsCheck`: for the global trees, whose roots must add up to what the tables owe
  the COMMIT bus, `RootsCheck` is `Commit.Check` on the leaves.

What is assumed: the claim on the leaves is checked (`Argue.lean`: the group's constraint
sumcheck reduces it to the columns' values; WHIR, assumed, to the commitment), and the
challenges are drawn after the prover's messages (Fiat-Shamir).

`sound` is about the roots the prover sends and `RootsCheck` about the true ones. `Block.lean`
joins them: outside the bad challenges of the ladder, the chunks and the group's sumcheck, the
roots sent are the true ones, so the verifier's check on them is `RootsCheck`
(`Block.class_sound`, `Group.passes_of_check`, `EndToEnd.global_passes`).
-/

namespace LambdaVM.Verifier.Gkr

open Finset Fixed Sumcheck

variable {K : Type} [Field K]

/-! ## The tree -/

/-- The half of a layer where the first bit is `0`. -/
def lo {n : ℕ} (c : (Fin (n + 1) → Bool) → K) : (Fin n → Bool) → K := fun x => c (Fin.cons false x)

/-- The half of a layer where the first bit is `1`. -/
def hi {n : ℕ} (c : (Fin (n + 1) → Bool) → K) : (Fin n → Bool) → K := fun x => c (Fin.cons true x)

/-- The numerators of the layer above: `p₀ · q₁ + p₁ · q₀`. -/
def foldP {n : ℕ} (p q : (Fin (n + 1) → Bool) → K) : (Fin n → Bool) → K :=
  fun x => lo p x * hi q x + hi p x * lo q x

/-- The denominators of the layer above: `q₀ · q₁`. -/
def foldQ {n : ℕ} (q : (Fin (n + 1) → Bool) → K) : (Fin n → Bool) → K := fun x => lo q x * hi q x

/-- The root of the tree with leaves `p, q`: its numerator and denominator. -/
def root : (n : ℕ) → ((Fin n → Bool) → K) → ((Fin n → Bool) → K) → K × K
  | 0, p, q => (p Fin.elim0, q Fin.elim0)
  | n + 1, p, q => root n (foldP p q) (foldQ q)

lemma prod_bool_cons {n : ℕ} (F : (Fin (n + 1) → Bool) → K) :
    ∏ b, F b = ∏ x : Fin n → Bool, F (Fin.cons false x) * F (Fin.cons true x) := by
  rw [Fintype.prod_equiv (Fin.consEquiv fun _ => Bool).symm F (fun bx => F (Fin.cons bx.1 bx.2))
    (fun b => by simp [Fin.consEquiv]), Fintype.prod_prod_type, Fintype.prod_bool, mul_comm,
    prod_mul_distrib]

/-- The root's denominator is the product of the leaves' denominators. -/
theorem root_snd : ∀ (n : ℕ) (p q : (Fin n → Bool) → K), (root n p q).2 = ∏ x, q x
  | 0, p, q => by
    simp only [root, univ_unique, prod_singleton]
    congr 1
  | n + 1, p, q => by
    change (root n (foldP p q) (foldQ q)).2 = _
    rw [root_snd n, prod_bool_cons]
    rfl

/-- **The root is the sum of the leaves.** If no leaf has a zero denominator, the root's ratio
is the sum of the leaves' ratios. -/
theorem root_ratio : ∀ (n : ℕ) (p q : (Fin n → Bool) → K), (∀ x, q x ≠ 0) →
    (root n p q).1 / (root n p q).2 = ∑ x, p x / q x
  | 0, p, q, _ => by
    simp only [root, univ_unique, sum_singleton]
    congr
  | n + 1, p, q, hq => by
    have h0 : ∀ x, lo q x ≠ 0 := fun x => hq _
    have h1 : ∀ x, hi q x ≠ 0 := fun x => hq _
    change (root n (foldP p q) (foldQ q)).1 / (root n (foldP p q) (foldQ q)).2 = _
    rw [root_ratio n (foldP p q) (foldQ q) fun x => mul_ne_zero (h0 x) (h1 x), sum_bool_cons,
      ← sum_add_distrib]
    refine sum_congr rfl fun x _ => ?_
    have := h0 x
    have := h1 x
    simp only [foldP, foldQ]
    change _ = lo p x / lo q x + hi p x / hi q x
    field_simp

/-! ## Claims on a layer -/

/-- What the verifier holds between layers: the claimed values `p, q` of the extensions of a
layer's numerators and denominators at `point`. -/
structure Claim (K : Type) (n : ℕ) where
  point : Fin n → K
  p : K
  q : K

/-- The claim is true of the layer with numerators `p` and denominators `q`. -/
def Claim.Holds {n : ℕ} (cl : Claim K n) (p q : (Fin n → Bool) → K) : Prop :=
  cl.p = mle n p cl.point ∧ cl.q = mle n q cl.point

lemma mle_cons {n : ℕ} (c : (Fin (n + 1) → Bool) → K) (t : K) (r : Fin n → K) :
    mle (n + 1) c (Fin.cons t r) = (1 - t) * mle n (lo c) r + t * mle n (hi c) r := by
  simp only [mle, Fin.cons_zero, Fin.tail_cons]
  rfl

/-- The extension is linear in the column. -/
lemma mle_add_const_mul : ∀ (n : ℕ) (c c' : (Fin n → Bool) → K) (a : K) (r : Fin n → K),
    mle n (fun x => c x + a * c' x) r = mle n c r + a * mle n c' r
  | 0, _, _, _, _ => rfl
  | n + 1, c, c', a, r => by
    simp only [mle, mle_add_const_mul n]
    ring

open scoped Classical in
/-- Two different lines agree at one point at most. -/
lemma card_line_le [Fintype K] {a b a' b' : K} (h : ¬ (a = a' ∧ b = b')) :
    (univ.filter fun t : K => (1 - t) * a + t * b = (1 - t) * a' + t * b').card ≤ 1 := by
  refine le_trans (card_le_card fun t ht => ?_)
    (card_affine_roots_le (a := a - a') (b := (b - b') - (a - a')) fun h0 =>
      h ⟨sub_eq_zero.1 h0.1, sub_eq_zero.1 (by linear_combination h0.2 + h0.1)⟩)
  simp only [mem_filter, mem_univ, true_and] at ht ⊢
  linear_combination ht

/-! ## One layer -/

/-- The four values the prover sends at the end of a layer's sumcheck: the extensions of the two
halves of the numerators and of the denominators of the layer below, at the sumcheck's point. -/
structure Halves (K : Type) where
  pLo : K
  pHi : K
  qLo : K
  qHi : K

/-- The layer relation on the four values, with the weight `lam` on the denominator. -/
def Halves.rel (h : Halves K) (lam : K) : K :=
  h.pLo * h.qHi + h.pHi * h.qLo + lam * (h.qLo * h.qHi)

/-- What the prover does in the layer that starts from `k` variables: its sumcheck after `λ`,
and the four values after `λ` and the sumcheck's point. -/
structure LayerStrategy (K : Type) [Field K] (k : ℕ) where
  sumcheck : K → Strategy K k
  halves : K → (Fin k → K) → Halves K

/-- A layer's challenges: `λ`, the sumcheck's point `r`, and `c`. -/
abbrev LayerChal (K : Type) (k : ℕ) : Type := K × (Fin k → K) × K

/-- The verifier's check in one layer, from the claim `cl`: the sumcheck for `P + λ · Q`, of
degree three, ends in `eq(point, r)` times the layer relation on the values sent. -/
def layerAccepts {k : ℕ} (s : LayerStrategy K k) (cl : Claim K k) (c : LayerChal K k) : Prop :=
  Sumcheck.Accepts 3 (s.sumcheck c.1) (cl.p + c.1 * cl.q) c.2.1
    (eqw k cl.point c.2.1 * (s.halves c.1 c.2.1).rel c.1)

/-- The claim the layer leaves on the layer below: at `(c, r)`, the values sent interpolated
at `c`. -/
def layerClaim {k : ℕ} (s : LayerStrategy K k) (c : LayerChal K k) : Claim K (k + 1) where
  point := Fin.cons c.2.2 c.2.1
  p := (1 - c.2.2) * (s.halves c.1 c.2.1).pLo + c.2.2 * (s.halves c.1 c.2.1).pHi
  q := (1 - c.2.2) * (s.halves c.1 c.2.1).qLo + c.2.2 * (s.halves c.1 c.2.1).qHi

/-- The verifier accepts the layer and the claim it is left with is true of the layer below,
with numerators `p` and denominators `q`. -/
def LayerAcceptsTrue {k : ℕ} (s : LayerStrategy K k) (cl : Claim K k)
    (p q : (Fin (k + 1) → Bool) → K) (c : LayerChal K k) : Prop :=
  layerAccepts s cl c ∧ (layerClaim s c).Holds p q

/-- What a layer's sumcheck adds up, without the `eq` factor: the layer relation on the
extensions of the halves of the layer below, at `x`. -/
def layerPoly {k : ℕ} (p q : (Fin (k + 1) → Bool) → K) (lam : K) (x : Fin k → K) : K :=
  mle k (lo p) x * mle k (hi q) x + mle k (hi p) x * mle k (lo q) x +
    lam * (mle k (lo q) x * mle k (hi q) x)

lemma degreeLE_layerPoly {k : ℕ} (p q : (Fin (k + 1) → Bool) → K) (lam : K) (point : Fin k → K) :
    DegreeLE 3 k (fun x => eqw k point x * layerPoly p q lam x) :=
  (degreeLE_eqw k point).mul
    ((((DegreeLE.mle k _).mul (DegreeLE.mle k _)).add
      ((DegreeLE.mle k _).mul (DegreeLE.mle k _))).add
      (((DegreeLE.mle k _).mul (DegreeLE.mle k _)).const_mul lam))

/-- Over the rows it adds up to the claim on the layer above, combined with `λ`. -/
lemma cubeSum_layerPoly {k : ℕ} (p q : (Fin (k + 1) → Bool) → K) (lam : K) (point : Fin k → K) :
    cubeSum k (fun x => eqw k point x * layerPoly p q lam x) =
      mle k (foldP p q) point + lam * mle k (foldQ q) point := by
  rw [cubeSum_eqw_mul, ← mle_add_const_mul]
  congr 1
  funext b
  simp only [layerPoly, mle_bool, foldP, foldQ]

open scoped Classical in
/-- **Soundness of one layer.** If the claim `cl` is false of the layer above (`foldP`, `foldQ`),
the verifier accepts the layer and is left with a true claim on the layer below for at most a
fraction `(1 + 3k + 1) / |K|` of the challenges: one `λ`, the sumcheck, one `c`. -/
theorem layer_sound [Fintype K] {k : ℕ} (s : LayerStrategy K k) (cl : Claim K k)
    (p q : (Fin (k + 1) → Bool) → K) (hfalse : ¬ cl.Holds (foldP p q) (foldQ q)) :
    (univ.filter fun c : LayerChal K k => LayerAcceptsTrue s cl p q c).card * Fintype.card K ≤
      (1 + (k * 3 + 1)) * Fintype.card (LayerChal K k) := by
  have h := card_prod_mul_le (Fintype.card K) 1 (k * 3 + 1)
    (fun c : LayerChal K k => LayerAcceptsTrue s cl p q c)
    (fun lam => cl.p + lam * cl.q =
      mle k (foldP p q) cl.point + lam * mle k (foldQ q) cl.point) ?_ fun lam hlam => ?_
  · simpa only [Fintype.card_prod] using h
  · -- one `λ` makes the combined claim true
    refine Nat.mul_le_mul_right _ (le_trans (card_le_card fun lam hl => ?_)
      (card_affine_roots_le (a := cl.p - mle k (foldP p q) cl.point)
        (b := cl.q - mle k (foldQ q) cl.point) fun h0 =>
          hfalse ⟨sub_eq_zero.1 h0.1, sub_eq_zero.1 h0.2⟩))
    simp only [mem_filter, mem_univ, true_and] at hl ⊢
    linear_combination hl
  · -- the function the sumcheck is about
    have hdeg := degreeLE_layerPoly p q lam cl.point
    have hsum := cubeSum_layerPoly p q lam cl.point
    have h2 := card_prod_mul_le (Fintype.card K) (k * 3) 1
      (fun rc : (Fin k → K) × K => LayerAcceptsTrue s cl p q (lam, rc))
      (fun r => Sumcheck.Accepts 3 (s.sumcheck lam) (cl.p + lam * cl.q) r
        (eqw k cl.point r * layerPoly p q lam r)) ?_ fun r hr => ?_
    · simpa only [Fintype.card_prod] using h2
    · -- the sumcheck: its claim is false
      rw [card_point]
      exact Sumcheck.sound 3 _ _ _ hdeg fun h' => hlam (h'.symm.trans hsum)
    · -- the sumcheck ended in another value: one of the four values sent is wrong
      refine Nat.mul_le_mul_right _ ?_
      by_cases hp : (s.halves lam r).pLo = mle k (lo p) r ∧
          (s.halves lam r).pHi = mle k (hi p) r
      · by_cases hq : (s.halves lam r).qLo = mle k (lo q) r ∧
            (s.halves lam r).qHi = mle k (hi q) r
        · have hrel : (s.halves lam r).rel lam = layerPoly p q lam r := by
            simp only [Halves.rel, layerPoly, hp.1, hp.2, hq.1, hq.2]
          rw [filter_eq_empty_iff.2 fun c _ hc => hr (by rw [← hrel]; exact hc.1)]
          simp
        · refine le_trans (card_le_card fun c hc => ?_) (card_line_le hq)
          simp only [mem_filter, mem_univ, true_and] at hc ⊢
          simpa [layerClaim, mle_cons] using hc.2.2
      · refine le_trans (card_le_card fun c hc => ?_) (card_line_le hp)
        simp only [mem_filter, mem_univ, true_and] at hc ⊢
        simpa [layerClaim, mle_cons] using hc.2.1

/-- **Completeness of one layer.** If the claim `cl` is true of the layer above, the honest
prover (the honest sumcheck, then the true four values) is accepted at every challenge and
leaves a true claim on the layer below. -/
theorem layer_complete {k : ℕ} (cl : Claim K k) (p q : (Fin (k + 1) → Bool) → K)
    (h : cl.Holds (foldP p q) (foldQ q)) :
    ∃ s : LayerStrategy K k, ∀ c, LayerAcceptsTrue s cl p q c := by
  choose sc hsc using fun lam : K => Sumcheck.complete 3
    (fun x => eqw k cl.point x * layerPoly p q lam x) (degreeLE_layerPoly p q lam cl.point)
  refine ⟨⟨sc, fun _ r => ⟨mle k (lo p) r, mle k (hi p) r, mle k (lo q) r, mle k (hi q) r⟩⟩,
    fun c => ⟨?_, (mle_cons p _ _).symm, (mle_cons q _ _).symm⟩⟩
  have hc := hsc c.1 c.2.1
  rw [cubeSum_layerPoly, ← h.1, ← h.2] at hc
  exact hc

/-! ## The whole tree -/

/-- The challenges of the first `i` steps of a protocol, step `j` drawing `X j` after the steps
before. Shared with the ladder of `GkrLockstep.lean`. -/
def Chals (X : ℕ → Type) : ℕ → Type
  | 0 => Unit
  | i + 1 => Chals X i × X i

instance instFintypeChals (X : ℕ → Type) [∀ i, Fintype (X i)] : (i : ℕ) → Fintype (Chals X i)
  | 0 => inferInstanceAs (Fintype Unit)
  | i + 1 => letI := instFintypeChals X i; inferInstanceAs (Fintype (Chals X i × X i))

lemma card_chals_succ (X : ℕ → Type) [∀ i, Fintype (X i)] (i : ℕ) :
    Fintype.card (Chals X (i + 1)) = Fintype.card (Chals X i) * Fintype.card (X i) :=
  Fintype.card_prod (Chals X i) (X i)

/-- The challenges of the first `n` layers, from the root down. -/
abbrev Chal (K : Type) (n : ℕ) : Type := Chals (LayerChal K) n

/-- What the prover does in the first `n` layers: in each, a layer strategy that may depend on
the challenges of the layers before. -/
def TreeStrategy (K : Type) [Field K] : ℕ → Type
  | 0 => Unit
  | n + 1 => TreeStrategy K n × (Chal K n → LayerStrategy K n)

/-- The claim the verifier holds after `n` layers, starting from the root `(P, Q)`. -/
def claim : (n : ℕ) → TreeStrategy K n → K → K → Chal K n → Claim K n
  | 0, _, P, Q, _ => ⟨Fin.elim0, P, Q⟩
  | _ + 1, (_, l), _, _, (c, d) => layerClaim (l c) d

/-- The verifier accepts the first `n` layers. -/
def Accepts : (n : ℕ) → TreeStrategy K n → K → K → Chal K n → Prop
  | 0, _, _, _, _ => True
  | n + 1, (s, l), P, Q, (c, d) => Accepts n s P Q c ∧ layerAccepts (l c) (claim n s P Q c) d

/-- The verifier accepts the `n` layers and the claim it is left with is true of the leaves
`p, q`. -/
def AcceptsTrue (n : ℕ) (s : TreeStrategy K n) (P Q : K) (p q : (Fin n → Bool) → K)
    (c : Chal K n) : Prop :=
  Accepts n s P Q c ∧ (claim n s P Q c).Holds p q

omit [Field K] in
lemma card_chal_succ [Fintype K] (n : ℕ) :
    Fintype.card (Chal K (n + 1)) = Fintype.card (Chal K n) * Fintype.card (LayerChal K n) :=
  card_chals_succ _ n

open scoped Classical in
/-- **Soundness of GKR.** If `(P, Q)` is not the root of the tree with leaves `p, q`, the
verifier accepts the `n` layers and is left with a true claim on the leaves for at most a
fraction `Σ_{k<n} (3k + 2) / |K|` of the challenges, whatever the prover does. -/
theorem sound [Fintype K] : ∀ (n : ℕ) (s : TreeStrategy K n)
    (p q : (Fin n → Bool) → K) (P Q : K), (P, Q) ≠ root n p q →
    (univ.filter fun c : Chal K n => AcceptsTrue n s P Q p q c).card * Fintype.card K ≤
      (∑ k ∈ range n, (1 + (k * 3 + 1))) * Fintype.card (Chal K n)
  | 0, s, p, q, P, Q, hne => by
    rw [filter_eq_empty_iff.2 fun c _ hc => hne (by
      have h := hc.2
      simp only [Claim.Holds, claim, mle] at h
      rw [root, h.1, h.2])]
    simp
  | n + 1, (s, l), p, q, P, Q, hne => by
    have h := card_prod_mul_le (Fintype.card K) (∑ k ∈ range n, (1 + (k * 3 + 1)))
      (1 + (n * 3 + 1))
      (fun c : Chal K n × LayerChal K n => AcceptsTrue (n + 1) (s, l) P Q p q c)
      (fun c => AcceptsTrue n s P Q (foldP p q) (foldQ q) c)
      (sound n s _ _ P Q hne) fun c hc => ?_
    · rw [sum_range_succ, card_chal_succ]
      exact h
    · -- the claim after `n` layers is false: the last layer catches it
      by_cases hacc : Accepts n s P Q c
      · refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun d hd => ?_))
          (layer_sound (l c) (claim n s P Q c) p q fun hh => hc ⟨hacc, hh⟩)
        simp only [mem_filter, mem_univ, true_and] at hd ⊢
        exact ⟨hd.1.2, hd.2⟩
      · rw [filter_eq_empty_iff.2 fun d _ hd => hacc hd.1.1]
        simp

/-- **Completeness of GKR.** With the true root, the honest prover is accepted at every
challenge and the claim the verifier is left with is true of the leaves. -/
theorem complete : ∀ (n : ℕ) (p q : (Fin n → Bool) → K),
    ∃ s : TreeStrategy K n, ∀ c, AcceptsTrue n s (root n p q).1 (root n p q).2 p q c
  | 0, _, _ => ⟨(), fun _ => ⟨trivial, rfl, rfl⟩⟩
  | n + 1, p, q => by
    obtain ⟨s, hs⟩ := complete n (foldP p q) (foldQ q)
    choose l hl using fun c => layer_complete (claim n s _ _ c) p q (hs c).2
    exact ⟨(s, l), fun c => ⟨⟨(hs c.1).1, (hl c.1 c.2).1⟩, (hl c.1 c.2).2⟩⟩

/-! ## The roots and the leaves

The verifier has several trees, `t : T`, tree `t` with `2^(nv t)` leaves. On their roots it
checks that every denominator is invertible and that the ratios add up to `total`: zero for the
local buses, what the tables owe the COMMIT bus for the global ones (`Commit.lean`). Once GKR
has shown the roots are the trees' roots, that is a statement about the leaves. -/

section Roots

variable {T : Type} [Fintype T] (nv : T → ℕ) (p q : (t : T) → (Fin (nv t) → Bool) → K)

/-- The verifier's check on the roots (every denominator invertible, the ratios add up to
`total`), made on the true roots of the trees with leaves `p, q`, not on the ones the prover
sends: `sound` is what says they are the same outside few challenges. -/
def RootsCheck (total : K) : Prop :=
  (∀ t, (root (nv t) (p t) (q t)).2 ≠ 0) ∧
    ∑ t, (root (nv t) (p t) (q t)).1 / (root (nv t) (p t) (q t)).2 = total

/-- The fractions `num i / den i` are leaves of the trees: fraction `i` is the leaf `slot i`,
each at its own place, and every other leaf is `0 / 1` ("unused slots hold `(0, 1)`"). -/
structure Placed {ι : Type} (num den : ι → K) (slot : ι → (t : T) × (Fin (nv t) → Bool)) :
    Prop where
  inj : Function.Injective slot
  num_eq : ∀ i, p (slot i).1 (slot i).2 = num i
  den_eq : ∀ i, q (slot i).1 (slot i).2 = den i
  pad : ∀ t x, (∀ i, slot i ≠ ⟨t, x⟩) → p t x = 0 ∧ q t x = 1

variable {nv p q} {ι : Type} [Fintype ι] {num den : ι → K}
  {slot : ι → (t : T) × (Fin (nv t) → Bool)}

omit [Fintype T] in
lemma Placed.leaf_ne_zero (h : Placed nv p q num den slot) (hden : ∀ i, den i ≠ 0) (t : T)
    (x : Fin (nv t) → Bool) : q t x ≠ 0 := by
  by_cases hx : ∃ i, slot i = ⟨t, x⟩
  · obtain ⟨i, hi⟩ := hx
    have := h.den_eq i
    rw [hi] at this
    exact this ▸ hden i
  · rw [(h.pad t x (not_exists.1 hx)).2]
    exact one_ne_zero

omit [Fintype T] in
/-- Every root has a nonzero denominator exactly when every fraction has. -/
theorem Placed.root_ne_zero_iff (h : Placed nv p q num den slot) :
    (∀ t, (root (nv t) (p t) (q t)).2 ≠ 0) ↔ ∀ i, den i ≠ 0 := by
  simp only [root_snd, prod_ne_zero_iff, mem_univ, true_imp_iff]
  exact ⟨fun hq i => h.den_eq i ▸ hq _ _, fun hden t x => h.leaf_ne_zero hden t x⟩

/-- The ratios of the roots add up to the sum of the fractions. -/
theorem Placed.sum_roots (h : Placed nv p q num den slot) (hden : ∀ i, den i ≠ 0) :
    ∑ t, (root (nv t) (p t) (q t)).1 / (root (nv t) (p t) (q t)).2 = ∑ i, num i / den i := by
  classical
  calc ∑ t, (root (nv t) (p t) (q t)).1 / (root (nv t) (p t) (q t)).2
      = ∑ t, ∑ x, p t x / q t x :=
        sum_congr rfl fun t _ => root_ratio _ _ _ (h.leaf_ne_zero hden t)
    _ = ∑ σ : (t : T) × (Fin (nv t) → Bool), p σ.1 σ.2 / q σ.1 σ.2 :=
        (Fintype.sum_sigma fun σ : (t : T) × (Fin (nv t) → Bool) => p σ.1 σ.2 / q σ.1 σ.2).symm
    _ = ∑ σ ∈ univ.image slot, p σ.1 σ.2 / q σ.1 σ.2 :=
        (sum_subset (subset_univ _) fun σ _ hσ => by
          rw [(h.pad σ.1 σ.2 fun i hi => hσ (mem_image.2 ⟨i, mem_univ _, hi⟩)).1, zero_div]).symm
    _ = ∑ i, p (slot i).1 (slot i).2 / q (slot i).1 (slot i).2 :=
        sum_image fun i _ j _ hij => h.inj hij
    _ = ∑ i, num i / den i := by simp only [h.num_eq, h.den_eq]

/-- **The check on the roots is the LogUp check on the leaves.** If the leaves of the trees are
the fractions `num i / (z − compress α (msg i))` of `LogUp.lean`, the verifier's check on the
roots with total zero is `LogUp.Passes`. -/
theorem passes_iff_rootsCheck [DecidableEq K] {msg : ι → List K} {α z : K}
    (h : Placed nv p q num (fun i => z - LogUp.compress α (msg i)) slot) :
    LogUp.Passes num msg α z ↔ RootsCheck nv p q 0 := by
  have hden : (∀ i, z ≠ LogUp.compress α (msg i)) ↔ ∀ i, z - LogUp.compress α (msg i) ≠ 0 :=
    forall_congr' fun i => sub_ne_zero.symm
  rw [LogUp.Passes, RootsCheck, h.root_ne_zero_iff, hden]
  exact and_congr_right fun hd => by rw [h.sum_roots hd]

/-- **The check on the global roots is the COMMIT check on the leaves.** If the leaves of the
global trees are the tables' fractions, the verifier's check that `owed` is defined and that the
roots add up to it is `Commit.Check`. -/
theorem check_iff_rootsCheck [DecidableEq K] {m : ℕ} (s : ℕ) {msgs : ι → List K}
    (out : Fin m → K) {α z : K}
    (h : Placed nv p q num (fun i => z - LogUp.compress α (msgs i)) slot) :
    Commit.Check s num msgs out α z ↔
      (∀ j : Fin m, z ≠ LogUp.compress α (Commit.msg (s + j) (out j))) ∧
        RootsCheck nv p q (Commit.owed s α z out) := by
  have hden : (∀ i, z ≠ LogUp.compress α (msgs i)) ↔ ∀ i, z - LogUp.compress α (msgs i) ≠ 0 :=
    forall_congr' fun i => sub_ne_zero.symm
  rw [Commit.Check, RootsCheck, h.root_ne_zero_iff, hden]
  constructor
  · rintro ⟨a, b, c⟩
    exact ⟨b, a, by rw [h.sum_roots a]; exact c⟩
  · rintro ⟨b, a, c⟩
    exact ⟨a, b, by rw [← h.sum_roots a]; exact c⟩

end Roots

/-! ## The leaves of a Clean witness -/

open Air.Flat in
/-- `passes_iff_rootsCheck` for the leaves of `Witness.lean`: if the trees' leaves are the
fractions of the witness' interactions, the verifier's check on the roots is the check that
`Witness.card_bad_challenges_le` shows sound for `witness.Balanced`. -/
theorem witness_passes_iff_rootsCheck [DecidableEq K] {F : Type} [FiniteField F] [Algebra F K]
    [ComputableRingChar F] {PublicIO : TypeMap} [ProvableType PublicIO] {ens : Ensemble F PublicIO}
    (busId : String → F) (witness : EnsembleWitness ens) {T : Type} [Fintype T] {nv : T → ℕ}
    {p q : (t : T) → (Fin (nv t) → Bool) → K} {α z : K}
    {slot : Fin witness.interactions.length → (t : T) × (Fin (nv t) → Bool)}
    (h : Placed nv p q (witnessNum witness)
      (fun k => z - LogUp.compress α (witnessMsg busId witness k)) slot) :
    LogUp.Passes (witnessNum witness) (witnessMsg busId witness) α z ↔ RootsCheck nv p q 0 :=
  passes_iff_rootsCheck h

end LambdaVM.Verifier.Gkr
