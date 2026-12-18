module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.LinearCombination

@[expose] public section

/-!
# Fixed columns: the verifier's own evaluation

Some columns do not depend on the execution: BITWISE's eleven columns, REGISTER's address
columns, LOCAL_BYTES' byte columns (and DECODE and the initial pages, which are handled
differently, see below). The prover commits them with the rest of the trace, so nothing stops it
from committing other values: a BITWISE table where `3 AND 5 = 7` would let lookups balance
on wrong results. The Clean model rules this out by construction: a fixed table is a
`StaticLookupChannel`, a list of rows the verifier knows.

The verifier rules it out with one evaluation per column (`crypto/stark/src/multilinear_block.rs`;
"Phase B and prepared openings" in `spec/block_proof.typ` of PR #1049). The constraint sumcheck
ends at a random point `r`, where the proof claims a value for every column; WHIR shows the
claim is the committed column's multilinear extension at `r`. For a fixed column the verifier
also computes the extension of *its own* column at `r` and requires the two to be equal.

`card_agree_mul_le` is why that suffices (multilinear Schwartz-Zippel): two different columns of
`2^n` rows have extensions that agree on at most `n · |K|^(n−1)` of the `|K|^n` points, so at a
random `r` with probability at most `n / |K|`. With `n ≤ 27` and `|K| = p³ ≈ 2^192` that is below
`2^-187`. `fixed_columns_sound` is the same for all the fixed columns of a table at once.

This justifies, for these columns, the idealization of the Clean model, up to that probability
and given WHIR. It says nothing about *what* the verifier's columns contain: that they are
BITWISE's table is the Rust function that builds them, compared to the Lean table by `lean_diff`.

DECODE and the selected PAGE_W columns are *prepared*: the verifier commits its own columns
and compares Merkle roots instead (`commit_groups_on_host` in
`prover/src/block_whir/verifier.rs`). That rests on the hash being collision resistant and is
not modelled here.
-/

namespace LambdaVM.Verifier.Fixed

open Finset

variable {K : Type} [Field K]

/-- The multilinear extension of a column of `2^n` rows, rows indexed by `n` bits, at a point
`r ∈ Kⁿ`: interpolate linearly in the first variable between the halves of the column where it
is `0` and `1`. On Boolean points it is the column (`mle_bool`). -/
def mle : (n : ℕ) → ((Fin n → Bool) → K) → (Fin n → K) → K
  | 0, c, _ => c Fin.elim0
  | n + 1, c, r =>
    (1 - r 0) * mle n (fun x => c (Fin.cons false x)) (Fin.tail r) +
      r 0 * mle n (fun x => c (Fin.cons true x)) (Fin.tail r)

/-- A Boolean point as a point of `Kⁿ`. -/
def boolPoint {n : ℕ} (x : Fin n → Bool) : Fin n → K := fun i => if x i then 1 else 0

/-- The extension agrees with the column on the rows. -/
theorem mle_bool : ∀ (n : ℕ) (c : (Fin n → Bool) → K) (x : Fin n → Bool),
    mle n c (boolPoint x) = c x
  | 0, c, x => by simp only [mle]; congr; funext i; exact i.elim0
  | n + 1, c, x => by
    have htail : Fin.tail (boolPoint (K := K) x) = boolPoint (Fin.tail x) := rfl
    simp only [mle, htail, mle_bool]
    have hx : x = Fin.cons (x 0) (Fin.tail x) := (Fin.cons_self_tail x).symm
    cases h0 : x 0 <;> simp [boolPoint, h0] <;> conv_rhs => rw [hx, h0]

/-- The extension is linear in the column. -/
theorem mle_sub : ∀ (n : ℕ) (c c' : (Fin n → Bool) → K) (r : Fin n → K),
    mle n (fun x => c x - c' x) r = mle n c r - mle n c' r
  | 0, c, c', r => rfl
  | n + 1, c, c', r => by
    simp only [mle, mle_sub n]
    ring

open scoped Classical in
/-- The points where the extension of `d` vanishes. -/
noncomputable def zeros [Fintype K] (n : ℕ) (d : (Fin n → Bool) → K) :
    Finset (Fin n → K) :=
  univ.filter fun r => mle n d r = 0

open scoped Classical in
/-- An affine function `a + t · b` of `t`, not identically zero, has at most one root. -/
lemma card_affine_roots_le [Fintype K] {a b : K} (h : ¬ (a = 0 ∧ b = 0)) :
    (univ.filter fun t : K => a + t * b = 0).card ≤ 1 := by
  refine card_le_one.2 fun s hs t ht => ?_
  simp only [mem_filter, mem_univ, true_and] at hs ht
  by_cases hb : b = 0
  · subst hb
    exact absurd ⟨by simpa using hs, rfl⟩ h
  · exact mul_right_cancel₀ hb (by linear_combination hs - ht)

open scoped Classical in
/-- **Multilinear Schwartz-Zippel.** The extension of a nonzero column of `2^n` rows vanishes on
at most `n · |K|^(n−1)` points: `|zeros| · |K| ≤ n · |K|ⁿ`. -/
theorem card_zeros_mul_le [Fintype K] :
    ∀ (n : ℕ) (d : (Fin n → Bool) → K), d ≠ 0 →
      (zeros n d).card * Fintype.card K ≤ n * Fintype.card K ^ n
  | 0, d, hd => by
    have hval : d Fin.elim0 ≠ 0 := fun h0 => hd (funext fun x => by
      rw [show x = Fin.elim0 from funext fun i => i.elim0]; exact h0)
    have hempty : zeros 0 d = ∅ := by
      ext r
      simp [zeros, mle, hval]
    simp [hempty]
  | n + 1, d, hd => by
    set q := Fintype.card K
    -- the two halves of the column, and the extension as an affine function of `r 0`
    let d₀ : (Fin n → Bool) → K := fun x => d (Fin.cons false x)
    let d₁ : (Fin n → Bool) → K := fun x => d (Fin.cons true x)
    let A : (Fin n → K) → K := mle n d₀
    let B : (Fin n → K) → K := mle n d₁
    have hsplit : ∀ t (r' : Fin n → K), mle (n + 1) d (Fin.cons t r') = A r' + t * (B r' - A r') := by
      intro t r'
      simp only [mle, Fin.cons_zero, Fin.tail_cons, A, B, d₀, d₁]
      ring
    -- one half is nonzero
    obtain ⟨s, hs⟩ : ∃ s : (Fin n → Bool) → K, s ≠ 0 ∧ ∀ r', A r' = 0 ∧ B r' = 0 → mle n s r' = 0 := by
      by_cases h₀ : d₀ = 0
      · refine ⟨d₁, fun h₁ => hd (funext fun x => ?_), fun r' h => h.2⟩
        rw [← Fin.cons_self_tail x]
        cases x 0
        · exact congrFun h₀ (Fin.tail x)
        · exact congrFun h₁ (Fin.tail x)
      · exact ⟨d₀, h₀, fun r' h => h.1⟩
    have ih := card_zeros_mul_le n s hs.1
    -- count the zeros one `r'` at a time
    have hcount : (zeros (n + 1) d).card =
        ∑ r' : Fin n → K, (univ.filter fun t : K => A r' + t * (B r' - A r') = 0).card := by
      rw [zeros, card_filter, Fintype.sum_equiv (Fin.consEquiv fun _ => K).symm _
        (fun tr => if mle (n + 1) d (Fin.cons tr.1 tr.2) = 0 then 1 else 0)
        (fun r => by simp [Fin.consEquiv]), Fintype.sum_prod_type_right]
      refine sum_congr rfl fun r' _ => ?_
      rw [card_filter]
      exact sum_congr rfl fun t _ => by rw [hsplit]
    have hpoint : ∀ r' : Fin n → K,
        (univ.filter fun t : K => A r' + t * (B r' - A r') = 0).card ≤
          (if r' ∈ zeros n s then q else 0) + 1 := by
      intro r'
      by_cases hdead : A r' = 0 ∧ B r' = 0
      · have hz : r' ∈ zeros n s := by simp [zeros, hs.2 r' hdead]
        simp only [hz, ↓reduceIte]
        exact (card_le_univ _).trans (Nat.le_add_right _ _)
      · refine (card_affine_roots_le fun h => hdead ⟨h.1, ?_⟩).trans (Nat.le_add_left _ _)
        linear_combination h.2 + h.1
    have hsum : (zeros (n + 1) d).card ≤ (zeros n s).card * q + q ^ n := by
      rw [hcount]
      calc ∑ r' : Fin n → K, (univ.filter fun t : K => A r' + t * (B r' - A r') = 0).card
          ≤ ∑ r' : Fin n → K, ((if r' ∈ zeros n s then q else 0) + 1) := sum_le_sum fun r' _ => hpoint r'
        _ = (zeros n s).card * q + q ^ n := by
          rw [sum_add_distrib, sum_ite_mem, univ_inter, sum_const, sum_const, card_univ,
            Fintype.card_fun, Fintype.card_fin, smul_eq_mul, smul_eq_mul, mul_one]
    calc (zeros (n + 1) d).card * q ≤ ((zeros n s).card * q + q ^ n) * q := Nat.mul_le_mul_right _ hsum
      _ = (zeros n s).card * q * q + q ^ (n + 1) := by ring
      _ ≤ n * q ^ n * q + q ^ (n + 1) := by gcongr
      _ = (n + 1) * q ^ (n + 1) := by ring

open scoped Classical in
/-- **Two different columns agree at few points.** The extensions of two different columns of
`2^n` rows agree on at most `n · |K|^(n−1)` of the `|K|ⁿ` points: at a uniformly random point,
with probability at most `n / |K|`. -/
theorem card_agree_mul_le [Fintype K] (n : ℕ) (c c' : (Fin n → Bool) → K)
    (hne : c ≠ c') :
    (univ.filter fun r : Fin n → K => mle n c r = mle n c' r).card * Fintype.card K ≤
      n * Fintype.card K ^ n := by
  have hd : (fun x => c x - c' x) ≠ 0 := fun h =>
    hne (funext fun x => sub_eq_zero.1 (congrFun h x))
  have heq : (univ.filter fun r : Fin n → K => mle n c r = mle n c' r) =
      zeros n (fun x => c x - c' x) := by
    ext r
    simp [zeros, mle_sub, sub_eq_zero]
  rw [heq]
  exact card_zeros_mul_le n _ hd

open scoped Classical in
/-- **The verifier's check on a table's fixed columns.** A table of `2^n` rows has `k` fixed
columns; the committed ones are `committed`, the verifier's own are `own`, both over the base
field `F`. If any committed column differs from the verifier's, the verifier's check (every
committed extension equals its own at `r`) passes at no more than `n · |K|^(n−1)` points `r`. -/
theorem fixed_columns_sound [Fintype K] {F : Type} [Field F] [Algebra F K]
    (n k : ℕ) (committed own : Fin k → (Fin n → Bool) → F) (hne : committed ≠ own) :
    (univ.filter fun r : Fin n → K => ∀ i, mle n (fun x => algebraMap F K (committed i x)) r =
        mle n (fun x => algebraMap F K (own i x)) r).card * Fintype.card K ≤
      n * Fintype.card K ^ n := by
  obtain ⟨i, hi⟩ : ∃ i, committed i ≠ own i := by
    by_contra h
    push Not at h
    exact hne (funext h)
  have hcol : (fun x => algebraMap F K (committed i x)) ≠ fun x => algebraMap F K (own i x) :=
    fun h => hi (funext fun x => (algebraMap F K).injective (congrFun h x))
  refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun r hr => ?_))
    (card_agree_mul_le n _ _ hcol)
  simp only [mem_filter, mem_univ, true_and] at hr ⊢
  exact hr i

/-- The extension of a constant column is the constant. -/
lemma mle_const : ∀ (n : ℕ) (a : K) (r : Fin n → K), mle n (fun _ => a) r = a
  | 0, _, _ => rfl
  | n + 1, a, r => by
    simp only [mle, mle_const n]
    ring

/-- The extension is linear in the column. -/
lemma mle_lin : ∀ (n : ℕ) (c c' : (Fin n → Bool) → K) (a b : K) (r : Fin n → K),
    mle n (fun x => a * c x + b * c' x) r = a * mle n c r + b * mle n c' r
  | 0, _, _, _, _, _ => rfl
  | n + 1, c, c', a, b, r => by
    simp only [mle, mle_lin n]
    ring

lemma boolPoint_append {b n : ℕ} (u : Fin b → Bool) (v : Fin n → Bool) :
    boolPoint (K := K) (Fin.append u v) = Fin.append (boolPoint u) (boolPoint v) := by
  funext j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;>
    simp [boolPoint, Fin.append_left, Fin.append_right]

end LambdaVM.Verifier.Fixed
