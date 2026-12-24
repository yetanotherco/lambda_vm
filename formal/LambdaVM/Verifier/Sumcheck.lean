module

public import LambdaVM.Verifier.Fixed
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Logic.Equiv.Fin.Basic

@[expose] public section

/-!
# Soundness of the sumcheck

The verifier's zerocheck and GKR both end in a sumcheck (`crypto/multilinear/src/sumcheck.rs`;
"One constraint sumcheck per group" in `spec/logup.typ` of PR #1049). The prover claims that a
function `f` of `n` variables, a polynomial of degree at most `d` in each, adds up to `S` over
the `2ⁿ` Boolean points. One round per variable:

* the prover sends a polynomial `g` of degree at most `d`, which should be `f` with the first
  variable free and the others summed over the Boolean points;
* the verifier checks `g(0) + g(1) = S`, draws a challenge `t`, and goes on with the claim
  "`f(t, ·)` adds up to `g(t)`".

After the last round the claim is about one value of `f`, at the point `r` of the challenges.
The Rust `verify_rounds` returns it (`SumcheckClaim`) and its caller checks it; here it is the
last argument of `Accepts`. (The Rust proof carries `g(1), …, g(d)` and the verifier recovers
`g(0) = S − g(1)`: the same thing as sending `g` and checking the sum.)

* `sound`: if `f` does not add up to `S`, then whatever the prover sends, the verifier accepts
  with the true final value `f(r)` for at most `n · d · |K|^(n−1)` of the `|K|ⁿ` points `r`:
  with probability at most `n · d / |K|`.
* `complete`: if it does, the honest prover is accepted at every `r`.

As in `LogUp.lean` the theorems count challenges; Fiat-Shamir is not modelled. The prover is a
`Strategy`: its polynomial may depend on every challenge drawn before.

The file also has what `Zerocheck.lean` and `Gkr.lean` share: the counting lemma their
soundness proofs use (`card_prod_mul_le`: a bad first challenge, or a false claim for the rest),
`DegreeLE`, the degree bound in the form the sumcheck needs, and the equality polynomial `eqw`.
-/

namespace LambdaVM.Verifier.Sumcheck

open Polynomial Finset Fixed

/-! ## Counting challenges

Every protocol here draws a challenge `x`, then the rest `y`. The pattern is always the same:
for few `x` something bad happens (`B`); for the others the claim left for the rest is false, so
few `y` are accepted. Bounds are written `count · q ≤ e · total`, to be read as "a fraction
`e / q` of the challenges", with `q = |K|`. -/

open scoped Classical in
/-- If the bad `x` are a fraction `a / q`, and for every other `x` the accepted `y` are a
fraction `b / q`, the accepted pairs are a fraction `(a + b) / q`. -/
lemma card_prod_mul_le {α β : Type} [Fintype α] [Fintype β] (q a b : ℕ) (P : α × β → Prop)
    (B : α → Prop) (hB : (univ.filter B).card * q ≤ a * Fintype.card α)
    (hP : ∀ x, ¬ B x → (univ.filter fun y => P (x, y)).card * q ≤ b * Fintype.card β) :
    (univ.filter P).card * q ≤ (a + b) * (Fintype.card α * Fintype.card β) := by
  have hsplit : (univ.filter P).card = ∑ x, (univ.filter fun y => P (x, y)).card := by
    simp only [card_filter, Fintype.sum_prod_type]
  have hpoint : ∀ x, (univ.filter fun y => P (x, y)).card * q ≤
      (if B x then Fintype.card β * q else 0) + b * Fintype.card β := by
    intro x
    by_cases hx : B x
    · simp only [hx, ↓reduceIte]
      exact (Nat.mul_le_mul_right _ (card_le_univ _)).trans (Nat.le_add_right _ _)
    · simp only [hx, ↓reduceIte, zero_add]
      exact hP x hx
  rw [hsplit, sum_mul]
  calc ∑ x, (univ.filter fun y => P (x, y)).card * q
      ≤ ∑ x, ((if B x then Fintype.card β * q else 0) + b * Fintype.card β) :=
        sum_le_sum fun x _ => hpoint x
    _ = (univ.filter B).card * q * Fintype.card β + b * (Fintype.card α * Fintype.card β) := by
      rw [sum_add_distrib, ← sum_filter, sum_const, sum_const, card_univ, smul_eq_mul, smul_eq_mul]
      ring
    _ ≤ a * Fintype.card α * Fintype.card β + b * (Fintype.card α * Fintype.card β) := by gcongr
    _ = (a + b) * (Fintype.card α * Fintype.card β) := by ring

open scoped Classical in
/-- `card_prod_mul_le` for a point of `Kⁿ⁺¹`, its first coordinate drawn first. -/
lemma card_cons_mul_le {K : Type} [Fintype K] (n q a b : ℕ) (P : (Fin (n + 1) → K) → Prop)
    (B : K → Prop) (hB : (univ.filter B).card * q ≤ a * Fintype.card K)
    (hP : ∀ t, ¬ B t →
      (univ.filter fun r : Fin n → K => P (Fin.cons t r)).card * q ≤ b * Fintype.card K ^ n) :
    (univ.filter P).card * q ≤ (a + b) * Fintype.card K ^ (n + 1) := by
  have hcard : (univ.filter P).card =
      (univ.filter fun tr : K × (Fin n → K) => P (Fin.cons tr.1 tr.2)).card := by
    rw [card_filter, card_filter]
    exact Fintype.sum_equiv (Fin.consEquiv fun _ => K).symm _ _ fun r => by simp [Fin.consEquiv]
  have h := card_prod_mul_le q a b (fun tr : K × (Fin n → K) => P (Fin.cons tr.1 tr.2)) B hB
    (fun t ht => by simpa using hP t ht)
  rw [hcard]
  refine h.trans (le_of_eq ?_)
  rw [Fintype.card_fun, Fintype.card_fin]
  ring

variable {K : Type} [Field K]

open scoped Classical in
/-- Two different polynomials of degree at most `d` agree on at most `d` points. -/
lemma card_eval_eq_le [Fintype K] {p q : K[X]} {d : ℕ} (hne : p ≠ q) (hp : p.natDegree ≤ d)
    (hq : q.natDegree ≤ d) : (univ.filter fun t : K => p.eval t = q.eval t).card ≤ d := by
  have h0 : p - q ≠ 0 := sub_ne_zero.2 hne
  have hsub : (univ.filter fun t : K => p.eval t = q.eval t) ⊆ (p - q).roots.toFinset := by
    intro t ht
    rw [Multiset.mem_toFinset, mem_roots h0, IsRoot.def, eval_sub, sub_eq_zero]
    exact (mem_filter.1 ht).2
  exact (card_le_card hsub).trans <| (Multiset.toFinset_card_le _).trans <|
    (card_roots' _).trans <| (natDegree_sub_le _ _).trans (max_le hp hq)

/-! ## The sum and the degree -/

/-- The sum of `f` over the `2ⁿ` Boolean points. -/
def cubeSum (n : ℕ) (f : (Fin n → K) → K) : K := ∑ b : Fin n → Bool, f (boolPoint b)

lemma boolPoint_cons {n : ℕ} (b : Bool) (x : Fin n → Bool) :
    boolPoint (K := K) (Fin.cons b x) = Fin.cons (if b then 1 else 0) (boolPoint x) := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i <;> simp [boolPoint]

/-- A sum over `n + 1` bits, split on the first. -/
lemma sum_bool_cons {M : Type} [AddCommMonoid M] {n : ℕ} (F : (Fin (n + 1) → Bool) → M) :
    ∑ b, F b =
      ∑ x : Fin n → Bool, F (Fin.cons false x) + ∑ x : Fin n → Bool, F (Fin.cons true x) := by
  rw [Fintype.sum_equiv (Fin.consEquiv fun _ => Bool).symm F (fun bx => F (Fin.cons bx.1 bx.2))
    (fun b => by simp [Fin.consEquiv]), Fintype.sum_prod_type, Fintype.sum_bool, add_comm]

/-- The sum, split on the first variable. -/
lemma cubeSum_succ {n : ℕ} (f : (Fin (n + 1) → K) → K) :
    cubeSum (n + 1) f =
      cubeSum n (fun x => f (Fin.cons 0 x)) + cubeSum n (fun x => f (Fin.cons 1 x)) := by
  simp [cubeSum, sum_bool_cons, boolPoint_cons]

lemma cubeSum_zero (f : (Fin 0 → K) → K) (r : Fin 0 → K) : cubeSum 0 f = f r := by
  simp only [cubeSum, univ_unique, sum_singleton]
  congr 1
  exact Subsingleton.elim _ _

/-- `f` is a polynomial of degree at most `d` in each of its `n` variables: with the others
fixed anywhere in `K`, it is a polynomial of degree at most `d` in the first, and so on for the
next once the first is fixed. -/
def DegreeLE (d : ℕ) : (n : ℕ) → ((Fin n → K) → K) → Prop
  | 0, _ => True
  | n + 1, f =>
    (∀ x : Fin n → K, ∃ p : K[X], p.natDegree ≤ d ∧ ∀ t, p.eval t = f (Fin.cons t x)) ∧
      ∀ t, DegreeLE d n fun x => f (Fin.cons t x)

namespace DegreeLE

lemma mono {d d' : ℕ} (h : d ≤ d') {n : ℕ} {f : (Fin n → K) → K} (hf : DegreeLE d n f) :
    DegreeLE d' n f := by
  induction n with
  | zero => trivial
  | succ n ih =>
    refine ⟨fun x => ?_, fun t => ih (hf.2 t)⟩
    obtain ⟨p, hp, he⟩ := hf.1 x
    exact ⟨p, hp.trans h, he⟩

lemma const (a : K) (n : ℕ) : DegreeLE 0 n fun _ => a := by
  induction n with
  | zero => trivial
  | succ n ih => exact ⟨fun _ => ⟨C a, by simp, by simp⟩, fun _ => ih⟩

lemma add {d n : ℕ} {f g : (Fin n → K) → K} (hf : DegreeLE d n f) (hg : DegreeLE d n g) :
    DegreeLE d n fun x => f x + g x := by
  induction n with
  | zero => trivial
  | succ n ih =>
    refine ⟨fun x => ?_, fun t => ih (hf.2 t) (hg.2 t)⟩
    obtain ⟨p, hp, hpe⟩ := hf.1 x
    obtain ⟨q, hq, hqe⟩ := hg.1 x
    exact ⟨p + q, (natDegree_add_le _ _).trans (max_le hp hq), by simp [hpe, hqe]⟩

lemma mul {d e n : ℕ} {f g : (Fin n → K) → K} (hf : DegreeLE d n f) (hg : DegreeLE e n g) :
    DegreeLE (d + e) n fun x => f x * g x := by
  induction n with
  | zero => trivial
  | succ n ih =>
    refine ⟨fun x => ?_, fun t => ih (hf.2 t) (hg.2 t)⟩
    obtain ⟨p, hp, hpe⟩ := hf.1 x
    obtain ⟨q, hq, hqe⟩ := hg.1 x
    exact ⟨p * q, natDegree_mul_le.trans (add_le_add hp hq), by simp [hpe, hqe]⟩

lemma const_mul {d n : ℕ} {f : (Fin n → K) → K} (a : K) (hf : DegreeLE d n f) :
    DegreeLE d n fun x => a * f x := by
  simpa using (const a n).mul hf

lemma sum {ι : Type} (s : Finset ι) {d n : ℕ} {f : ι → (Fin n → K) → K}
    (hf : ∀ i ∈ s, DegreeLE d n (f i)) : DegreeLE d n fun x => ∑ i ∈ s, f i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (const (0 : K) n).mono (Nat.zero_le d)
  | insert i s hi ih =>
    simp only [sum_insert hi]
    exact (hf i (mem_insert_self i s)).add (ih fun j hj => hf j (mem_insert_of_mem hj))

/-- A multilinear extension has degree at most one in each variable. -/
lemma mle : ∀ (n : ℕ) (c : (Fin n → Bool) → K), DegreeLE 1 n (Fixed.mle n c)
  | 0, _ => trivial
  | n + 1, c => by
    refine ⟨fun x => ?_, fun t => ?_⟩
    · refine ⟨C (Fixed.mle n (fun y => c (Fin.cons false y)) x) +
        X * C (Fixed.mle n (fun y => c (Fin.cons true y)) x -
          Fixed.mle n (fun y => c (Fin.cons false y)) x), ?_, fun t => ?_⟩
      · refine (natDegree_add_le _ _).trans (max_le (by simp) ?_)
        exact natDegree_mul_le.trans (by simp)
      · simp only [Fixed.mle, Fin.cons_zero, Fin.tail_cons, eval_add, eval_mul, eval_C, eval_X]
        ring
    · simp only [Fixed.mle, Fin.cons_zero, Fin.tail_cons]
      exact ((mle n _).const_mul _).add ((mle n _).const_mul _)

end DegreeLE

/-- The polynomial the honest prover sends: `f` with the first variable free, summed over the
Boolean points of the others. -/
lemma exists_roundPoly {d n : ℕ} {f : (Fin (n + 1) → K) → K} (hf : DegreeLE d (n + 1) f) :
    ∃ h : K[X], h.natDegree ≤ d ∧ ∀ t, h.eval t = cubeSum n fun x => f (Fin.cons t x) := by
  choose p hp he using hf.1
  refine ⟨∑ b : Fin n → Bool, p (boolPoint b), natDegree_sum_le_of_forall_le _ _ fun b _ => hp _,
    fun t => ?_⟩
  simp [cubeSum, eval_finsetSum, he]

/-! ## The protocol -/

/-- What the prover does in `n` rounds: the polynomial it sends, and how it goes on after each
challenge. -/
inductive Strategy (K : Type) [Field K] : ℕ → Type
  | done : Strategy K 0
  | round {n : ℕ} (g : K[X]) (next : K → Strategy K n) : Strategy K (n + 1)

/-- The verifier's `n` rounds for the claimed sum `S`, at the challenges `r`: each polynomial has
degree at most `d` and adds up to the running claim, and the claim left at the end is `v`. -/
def Accepts (d : ℕ) : {n : ℕ} → Strategy K n → K → (Fin n → K) → K → Prop
  | 0, .done, S, _, v => S = v
  | _ + 1, .round g next, S, r, v =>
    g.natDegree ≤ d ∧ g.eval 0 + g.eval 1 = S ∧
      Accepts d (next (r 0)) (g.eval (r 0)) (Fin.tail r) v

open scoped Classical in
/-- **Soundness of the sumcheck.** If `f`, of degree at most `d` in each variable, does not add
up to `S`, the verifier accepts with final value `f(r)` for at most `n · d · |K|^(n−1)` of the
`|K|ⁿ` points `r`, whatever the prover does. -/
theorem sound [Fintype K] (d : ℕ) : ∀ {n : ℕ} (s : Strategy K n) (f : (Fin n → K) → K) (S : K),
    DegreeLE d n f → cubeSum n f ≠ S →
    (univ.filter fun r : Fin n → K => Accepts d s S r (f r)).card * Fintype.card K ≤
      n * d * Fintype.card K ^ n
  | 0, .done, f, S, _, hS => by
    have hempty : (univ.filter fun r : Fin 0 → K => Accepts d .done S r (f r)) = ∅ :=
      filter_eq_empty_iff.2 fun r _ h => hS ((cubeSum_zero f r).trans h.symm)
    rw [hempty, card_empty, zero_mul]
    exact Nat.zero_le _
  | n + 1, .round g next, f, S, hf, hS => by
    by_cases hg : g.natDegree ≤ d ∧ g.eval 0 + g.eval 1 = S
    · obtain ⟨h, hh, he⟩ := exists_roundPoly hf
      -- the prover's polynomial is not the honest one: they add up to different values
      have hne : g ≠ h := by
        rintro rfl
        exact hS (by rw [cubeSum_succ, ← he, ← he, hg.2])
      refine (card_cons_mul_le n _ d (n * d) _ (fun t => g.eval t = h.eval t)
        (Nat.mul_le_mul_right _ (card_eval_eq_le hne hg.1 hh)) fun t ht => ?_).trans
        (le_of_eq (by ring))
      -- at any other challenge the claim left is false
      refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun r hr => ?_))
        (sound d (next t) (fun x => f (Fin.cons t x)) (g.eval t) (hf.2 t) fun h' =>
          ht (by rw [he, h']))
      simp only [mem_filter, mem_univ, true_and, Accepts, Fin.cons_zero, Fin.tail_cons] at hr ⊢
      exact hr.2.2
    · have hempty : (univ.filter fun r : Fin (n + 1) → K =>
          Accepts d (.round g next) S r (f r)) = ∅ :=
        filter_eq_empty_iff.2 fun r _ h => hg ⟨h.1, h.2.1⟩
      rw [hempty, card_empty, zero_mul]
      exact Nat.zero_le _

/-- **Completeness of the sumcheck.** The honest prover is accepted at every `r`, with final
value `f(r)`. -/
theorem complete (d : ℕ) : ∀ {n : ℕ} (f : (Fin n → K) → K), DegreeLE d n f →
    ∃ s : Strategy K n, ∀ r, Accepts d s (cubeSum n f) r (f r)
  | 0, f, _ => ⟨.done, fun r => cubeSum_zero f r⟩
  | n + 1, f, hf => by
    obtain ⟨h, hh, he⟩ := exists_roundPoly hf
    choose next hnext using fun t => complete d (fun x => f (Fin.cons t x)) (hf.2 t)
    refine ⟨.round h next, fun r => ⟨hh, by rw [he, he, cubeSum_succ], ?_⟩⟩
    have := hnext (r 0) (Fin.tail r)
    rwa [← he, Fin.cons_self_tail] at this

/-! ## The equality polynomial

Both the zerocheck and GKR run their sumcheck on a function of the form `eq(a, x) · g(x)`. -/

/-- `eq(a, x) = ∏ᵢ (aᵢ · xᵢ + (1 − aᵢ) · (1 − xᵢ))`. -/
def eqw : (n : ℕ) → (Fin n → K) → (Fin n → K) → K
  | 0, _, _ => 1
  | n + 1, a, x => (a 0 * x 0 + (1 - a 0) * (1 - x 0)) * eqw n (Fin.tail a) (Fin.tail x)

/-- It has degree one in each variable of `x`. -/
lemma degreeLE_eqw : ∀ (n : ℕ) (a : Fin n → K), DegreeLE 1 n (eqw n a)
  | 0, _ => trivial
  | n + 1, a => by
    refine ⟨fun x => ⟨C (eqw n (Fin.tail a) x) * (C (2 * a 0 - 1) * X + C (1 - a 0)), ?_,
      fun t => ?_⟩, fun t => ?_⟩
    · exact (natDegree_C_mul_le _ _).trans (natDegree_linear_le)
    · simp only [eqw, Fin.cons_zero, Fin.tail_cons, Polynomial.eval_mul, eval_C,
        Polynomial.eval_add, eval_X]
      ring
    · simp only [eqw, Fin.cons_zero, Fin.tail_cons]
      exact (degreeLE_eqw n _).const_mul _

lemma cubeSum_const_mul (n : ℕ) (a : K) (f : (Fin n → K) → K) :
    cubeSum n (fun x => a * f x) = a * cubeSum n f := by
  simp [cubeSum, mul_sum]

/-- Summed against `eq(a, ·)` over the Boolean points, a function gives the multilinear
extension of its values there, at `a`. -/
lemma cubeSum_eqw_mul : ∀ (n : ℕ) (a : Fin n → K) (g : (Fin n → K) → K),
    cubeSum n (fun x => eqw n a x * g x) = mle n (fun b => g (boolPoint b)) a
  | 0, a, g => by
    rw [cubeSum_zero _ (boolPoint Fin.elim0)]
    simp [eqw, mle]
  | n + 1, a, g => by
    rw [cubeSum_succ]
    simp only [eqw, Fin.cons_zero, Fin.tail_cons, mul_assoc, cubeSum_const_mul, cubeSum_eqw_mul n,
      mle, boolPoint_cons]
    simp

omit [Field K] in
lemma card_point [Fintype K] (n : ℕ) : Fintype.card (Fin n → K) = Fintype.card K ^ n := by
  rw [Fintype.card_fun, Fintype.card_fin]

lemma cubeSum_sum {ι : Type} [Fintype ι] (n : ℕ) (g : ι → (Fin n → K) → K) :
    cubeSum n (fun x => ∑ t, g t x) = ∑ t, cubeSum n (g t) := by
  unfold cubeSum
  exact sum_comm

lemma eqw_eq_prod : ∀ (k : ℕ) (a x : Fin k → K),
    eqw k a x = ∏ j, (a j * x j + (1 - a j) * (1 - x j))
  | 0, _, _ => by simp [eqw]
  | k + 1, a, x => by
    rw [eqw, Fin.prod_univ_succ, eqw_eq_prod k]
    rfl

/-- The extension as a sum over the Boolean points. -/
lemma mle_eq_sum (k : ℕ) (c : (Fin k → Bool) → K) (a : Fin k → K) :
    mle k c a = ∑ w, eqw k a (boolPoint w) * c w := by
  calc mle k c a = mle k (fun w => mle k c (boolPoint w)) a := by simp only [mle_bool]
    _ = cubeSum k (fun x => eqw k a x * mle k c x) := (cubeSum_eqw_mul k a _).symm
    _ = ∑ w, eqw k a (boolPoint w) * c w := by simp only [cubeSum, mle_bool]

/-! ## Points split in two

A point of `K^{b+n}` is a prefix of `b` coordinates and a suffix of `n`: GKR's leaf points
(the interaction, then the row), and a cut table's (the chunk, then the chunk's leaf). -/

section Append

variable {b n : ℕ}

/-- The first `b` coordinates of a point. -/
def slotPt (pt : Fin (b + n) → K) : Fin b → K := fun i => pt (Fin.castAdd n i)

/-- The last `n` coordinates of a point (`claim_row_point`). -/
def rowPt (pt : Fin (b + n) → K) : Fin n → K := fun j => pt (Fin.natAdd b j)

lemma eqw_append (s : Fin b → K) (ρ : Fin n → K) (u : Fin b → K) (v : Fin n → K) :
    eqw (b + n) (Fin.append s ρ) (Fin.append u v) = eqw b s u * eqw n ρ v := by
  rw [eqw_eq_prod, eqw_eq_prod, eqw_eq_prod, Fin.prod_univ_add]
  simp only [Fin.append_left, Fin.append_right]

/-- The extension at `(s, ρ)`: the extensions of the slots at `ρ`, weighted by `eq(s, i)`. -/
lemma mle_append (c : (Fin (b + n) → Bool) → K) (pt : Fin (b + n) → K) :
    mle (b + n) c pt = ∑ i : Fin b → Bool,
      eqw b (slotPt pt) (boolPoint i) * mle n (fun y => c (Fin.append i y)) (rowPt pt) := by
  have hpt : pt = Fin.append (slotPt pt) (rowPt pt) := Fin.append_castAdd_natAdd.symm
  conv_lhs => rw [hpt, mle_eq_sum, ← (Fin.appendEquiv b n).sum_comp]
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => ?_
  rw [mle_eq_sum, mul_sum]
  refine sum_congr rfl fun y _ => ?_
  change eqw (b + n) _ (boolPoint (Fin.append i y)) * c (Fin.append i y) = _
  rw [boolPoint_append, eqw_append]
  ring

end Append

/-! ## Filters, whatever their decidability instance

The counting lemmas filter with classical decidability, the statements sometimes with the
instances of their predicates. These move between the two. -/

/-- Membership in a filter, whatever its decidability instance. -/
lemma of_mem_filter' {α : Type} {P : α → Prop} {inst : DecidablePred P} {s : Finset α} {a : α}
    (h : a ∈ @filter α P inst s) : P a :=
  ((@mem_filter α P inst s a).1 h).2

/-- Membership in a filter of `univ`, whatever its decidability instance. -/
lemma mem_filter' {α : Type} [Fintype α] {P : α → Prop} {inst : DecidablePred P} {a : α}
    (h : P a) : a ∈ @filter α P inst univ :=
  (@mem_filter α P inst univ a).2 ⟨mem_univ _, h⟩

/-- A filter of `univ` is no larger than another with a weaker predicate, whatever their
decidability instances. -/
lemma card_filter_mono' {α : Type} [Fintype α] {P Q : α → Prop} {i : DecidablePred P}
    {j : DecidablePred Q} (h : ∀ a, P a → Q a) :
    (@filter α P i univ).card ≤ (@filter α Q j univ).card :=
  card_le_card fun _ ha => mem_filter' (h _ (of_mem_filter' ha))

/-- A filter of `univ` whose predicate never holds is empty, whatever its decidability
instance. -/
lemma card_filter_none' {α : Type} [Fintype α] {P : α → Prop} {i : DecidablePred P}
    (h : ∀ a, ¬ P a) : (@filter α P i univ).card = 0 :=
  card_eq_zero.2 (eq_empty_of_forall_notMem fun _ ha => h _ (of_mem_filter' ha))

end LambdaVM.Verifier.Sumcheck
