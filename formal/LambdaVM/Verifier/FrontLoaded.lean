module

public import LambdaVM.Verifier.Batch

@[expose] public section

/-!
# The front-loaded sumcheck

The batched verifier runs one sumcheck for several functions of different arities
(`crypto/multilinear/src/front_loaded.rs`, SWIRL Protocol 2.7.3). Function `t` has `n_t`
variables and weight `w_t`; the sumcheck has `N = max_t n_t` rounds. Each function is padded to
`N` variables by the product of the variables it lacks (`pad`):

`f̃_t(x) = f_t(x_{<n_t}) · Π_{n_t ≤ j < N} x_j`.

Over the Boolean points only the corner where every padding variable is `1` survives, so `f̃_t`
adds up to what `f_t` does (`cubeSum_pad`), and the batched claim is `Σ_t w_t · S_t` with no
scaling. The sumcheck is the plain one of `Sumcheck.lean`, on `Σ_t w_t · f̃_t`. At its point `r`
the verifier checks `Σ_t w_t · f_t(r_{<n_t}) · Π_{j ≥ n_t} r_j` (`padding_product`): each function
at the *prefix* of the point, times the product of the rest. Both the prefix and the product
`Π x_j` (not `Π (1 − x_j)`) are what `front_loaded.rs` does.

* `cubeSum_pad`, `degreeLE_pad`: the padded function has the same sum, and degree at most
  `max(d, 1)` in each variable;
* `sound_weighted`: with fixed weights, if `Σ_t w_t · Σ f_t ≠ S` the verifier accepts with the
  true final value for at most `N · d · |K|^(N−1)` of the points `r`;
* `sound`: with weights `λ^{e t}` (distinct exponents at most `D`), if some `f_t` does not add up
  to its claim `S_t`, the verifier accepts for at most a fraction `(D + N · d) / |K|` of the
  challenges `(λ, r)`;
* `complete`: true claims are accepted at every `r`.

As elsewhere the final value is the true `f_t(r_{<n_t})`: the column values the verifier uses
are the committed columns' extensions (WHIR). Fiat-Shamir is not modelled.
-/

namespace LambdaVM.Verifier.FrontLoaded

open Polynomial Finset Fixed Sumcheck

variable {K : Type} [Field K]

/-! ## Padding a function -/

/-- The first `n` coordinates of a point of `K^N`. -/
def prefixPt {n N : ℕ} (h : n ≤ N) (x : Fin N → K) : Fin n → K := fun i => x (Fin.castLE h i)

/-- `Π_{n ≤ j < N} x_j`, what a function of `n` variables is padded by (`padding_product`). -/
def padProd (n N : ℕ) (x : Fin N → K) : K := ∏ j : Fin N, if n ≤ (j : ℕ) then x j else 1

/-- A function of `n` variables padded to `N`: `f(x_{<n}) · Π_{n ≤ j < N} x_j`. -/
def pad {n N : ℕ} (h : n ≤ N) (f : (Fin n → K) → K) (x : Fin N → K) : K :=
  f (prefixPt h x) * padProd n N x

omit [Field K] in
lemma prefixPt_cons {n N : ℕ} (h : n + 1 ≤ N + 1) (t : K) (x : Fin N → K) :
    prefixPt h (Fin.cons t x) = Fin.cons t (prefixPt (Nat.le_of_succ_le_succ h) x) := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · rfl
  · simp only [prefixPt, Fin.cons_succ]
    rw [show Fin.castLE h j.succ = (Fin.castLE (Nat.le_of_succ_le_succ h) j).succ from
      Fin.ext rfl, Fin.cons_succ]

lemma padProd_cons (n N : ℕ) (t : K) (x : Fin N → K) :
    padProd (n + 1) (N + 1) (Fin.cons t x) = padProd n N x := by
  simp [padProd, Fin.prod_univ_succ]

lemma padProd_zero_cons (N : ℕ) (t : K) (x : Fin N → K) :
    padProd 0 (N + 1) (Fin.cons t x) = t * padProd 0 N x := by
  simp [padProd, Fin.prod_univ_succ]

/-- With its first variable fixed, a padded function is the padding of `f` with its first
variable fixed. -/
lemma pad_cons {n N : ℕ} (h : n + 1 ≤ N + 1) (f : (Fin (n + 1) → K) → K) (t : K)
    (x : Fin N → K) :
    pad h f (Fin.cons t x) = pad (Nat.le_of_succ_le_succ h) (fun y => f (Fin.cons t y)) x := by
  simp only [pad, prefixPt_cons, padProd_cons]

/-- A function of no variable, padded: the first padding variable comes out. -/
lemma pad_zero_cons {N : ℕ} (f : (Fin 0 → K) → K) (t : K) (x : Fin N → K) :
    pad (Nat.zero_le (N + 1)) f (Fin.cons t x) = t * pad (Nat.zero_le N) f x := by
  simp only [pad, padProd_zero_cons]
  rw [show prefixPt (Nat.zero_le (N + 1)) (Fin.cons t x) = prefixPt (Nat.zero_le N) x from
    Subsingleton.elim _ _]
  ring

/-- **The padding keeps the sum.** Only the Boolean point where every padding variable is `1`
survives. -/
theorem cubeSum_pad : ∀ {n N : ℕ} (h : n ≤ N) (f : (Fin n → K) → K),
    cubeSum N (pad h f) = cubeSum n f
  | 0, 0, h, f => by
    rw [cubeSum_zero _ Fin.elim0, cubeSum_zero _ Fin.elim0]
    simp only [pad, padProd, univ_eq_empty, prod_empty, mul_one]
    exact congrArg f (Subsingleton.elim _ _)
  | n + 1, 0, h, _ => absurd h (by omega)
  | 0, N + 1, h, f => by
    rw [cubeSum_succ]
    have h0 : cubeSum N (fun _ : Fin N → K => (0 : K)) = 0 := by simp [cubeSum]
    simp only [pad_zero_cons, zero_mul, one_mul]
    rw [h0, zero_add]
    exact cubeSum_pad (Nat.zero_le N) f
  | n + 1, N + 1, h, f => by
    rw [cubeSum_succ, cubeSum_succ]
    simp only [pad_cons]
    rw [cubeSum_pad, cubeSum_pad]

/-- **The padding's degree.** A function of degree at most `d ≥ 1` in each variable, padded,
still has degree at most `d` in each: the padding is linear in each of its variables. -/
theorem degreeLE_pad {d : ℕ} (hd : 1 ≤ d) : ∀ {n N : ℕ} (h : n ≤ N) {f : (Fin n → K) → K},
    DegreeLE d n f → DegreeLE d N (pad h f)
  | 0, 0, _, _, _ => trivial
  | n + 1, 0, h, _, _ => absurd h (by omega)
  | 0, N + 1, h, f, hf => by
    refine ⟨fun x => ⟨X * C (pad (Nat.zero_le N) f x),
      (natDegree_mul_C_le _ _).trans (natDegree_X_le.trans hd), fun t => ?_⟩, fun t => ?_⟩
    · rw [pad_zero_cons]
      simp only [Polynomial.eval_mul, eval_X, eval_C]
    · simp only [pad_zero_cons]
      exact (degreeLE_pad hd (Nat.zero_le N) hf).const_mul t
  | n + 1, N + 1, h, f, hf => by
    refine ⟨fun x => ?_, fun t => ?_⟩
    · obtain ⟨p, hp, he⟩ := hf.1 (prefixPt (Nat.le_of_succ_le_succ h) x)
      refine ⟨p * C (padProd n N x), (natDegree_mul_C_le _ _).trans hp, fun t => ?_⟩
      rw [pad_cons]
      simp [pad, he]
    · simp only [pad_cons]
      exact degreeLE_pad hd _ (hf.2 t)

/-! ## The batch -/

section Batch

variable {ι : Type} [Fintype ι] {N : ℕ} (nv : ι → ℕ) (hnv : ∀ t, nv t ≤ N)

/-- The function the front-loaded sumcheck runs on: `Σ_t w_t · f̃_t`. At the sumcheck's point it
is the verifier's final check, each `f_t` at the prefix of the point. -/
def batched (w : ι → K) (f : (t : ι) → (Fin (nv t) → K) → K) (x : Fin N → K) : K :=
  ∑ t, w t * pad (hnv t) (f t) x

/-- The batch adds up to the weighted sum of the functions' sums. -/
theorem cubeSum_batched (w : ι → K) (f : (t : ι) → (Fin (nv t) → K) → K) :
    cubeSum N (batched nv hnv w f) = ∑ t, w t * cubeSum (nv t) (f t) := by
  unfold batched
  rw [cubeSum_sum]
  exact sum_congr rfl fun t _ => by rw [cubeSum_const_mul, cubeSum_pad]

theorem degreeLE_batched {d : ℕ} (hd : 1 ≤ d) (w : ι → K)
    {f : (t : ι) → (Fin (nv t) → K) → K} (hf : ∀ t, DegreeLE d (nv t) (f t)) :
    DegreeLE d N (batched nv hnv w f) :=
  DegreeLE.sum univ fun t _ => (degreeLE_pad hd (hnv t) (hf t)).const_mul _

/-- The verifier's `N` rounds of degree `d` for the claimed sum `S`, at the point `r`, ending in
`Σ_t w_t · f_t(r_{<n_t}) · Π_{j ≥ n_t} r_j`. -/
def Accepts (d : ℕ) (w : ι → K) (f : (t : ι) → (Fin (nv t) → K) → K) (s : Strategy K N)
    (S : K) (r : Fin N → K) : Prop :=
  Sumcheck.Accepts d s S r (batched nv hnv w f r)

open scoped Classical in
/-- **Soundness, fixed weights.** If the weighted sum of the functions' sums is not `S`, the
verifier accepts for at most `N · d · |K|^(N−1)` of the `|K|^N` points `r`. -/
theorem sound_weighted [Fintype K] {d : ℕ} (hd : 1 ≤ d) (w : ι → K)
    (f : (t : ι) → (Fin (nv t) → K) → K) (hf : ∀ t, DegreeLE d (nv t) (f t)) (s : Strategy K N)
    (S : K) (hS : ∑ t, w t * cubeSum (nv t) (f t) ≠ S) :
    (univ.filter fun r : Fin N → K => Accepts nv hnv d w f s S r).card * Fintype.card K ≤
      N * d * Fintype.card K ^ N :=
  Sumcheck.sound d s _ S (degreeLE_batched nv hnv hd w hf)
    (by rwa [cubeSum_batched])

/-- The challenges of a front-loaded sumcheck with weights `λ^{e t}`: `λ`, then the point. -/
abbrev Chal (K : Type) (N : ℕ) : Type := K × (Fin N → K)

open scoped Classical in
/-- **Soundness of the front-loaded sumcheck.** The weights are `λ^{e t}`, with distinct
exponents at most `D`. If some `f_t`, of degree at most `d ≥ 1` in each variable, does not add up
to its claim `S_t`, the verifier accepts for at most a fraction `(D + N · d) / |K|` of the
challenges `(λ, r)`, whatever the prover does after seeing `λ`. -/
theorem sound [Fintype K] {d : ℕ} (hd : 1 ≤ d) (e : ι → ℕ) (he : Function.Injective e)
    (D : ℕ) (hD : ∀ t, e t ≤ D) (f : (t : ι) → (Fin (nv t) → K) → K)
    (hf : ∀ t, DegreeLE d (nv t) (f t)) (S : ι → K) (hbad : ∃ t, cubeSum (nv t) (f t) ≠ S t)
    (s : K → Strategy K N) :
    (univ.filter fun c : Chal K N =>
        Accepts nv hnv d (fun t => c.1 ^ e t) f (s c.1) (∑ t, c.1 ^ e t * S t) c.2).card *
        Fintype.card K ≤
      (D + N * d) * (Fintype.card K * Fintype.card K ^ N) := by
  obtain ⟨t₀, ht₀⟩ := hbad
  have h := card_prod_mul_le (Fintype.card K) D (N * d)
    (fun c : Chal K N =>
      Accepts nv hnv d (fun t => c.1 ^ e t) f (s c.1) (∑ t, c.1 ^ e t * S t) c.2)
    (fun lam => ∑ t, lam ^ e t * (cubeSum (nv t) (f t) - S t) = 0)
    (Nat.mul_le_mul_right _ (Batch.card_sum_pow_zero_le e he D hD _ ⟨t₀, sub_ne_zero.2 ht₀⟩))
    fun lam hlam => ?_
  · simpa only [card_point] using h
  · rw [card_point]
    refine sound_weighted nv hnv hd (fun t => lam ^ e t) f hf (s lam) (∑ t, lam ^ e t * S t)
      fun h' => hlam ?_
    simp only [mul_sub, sum_sub_distrib, h', sub_self]

/-- **Completeness of the front-loaded sumcheck.** The honest prover is accepted at every `r`
for the claim `Σ_t w_t · Σ f_t`. -/
theorem complete {d : ℕ} (hd : 1 ≤ d) (w : ι → K) (f : (t : ι) → (Fin (nv t) → K) → K)
    (hf : ∀ t, DegreeLE d (nv t) (f t)) :
    ∃ s : Strategy K N, ∀ r, Accepts nv hnv d w f s (∑ t, w t * cubeSum (nv t) (f t)) r := by
  obtain ⟨s, hs⟩ := Sumcheck.complete d _ (degreeLE_batched nv hnv hd w hf)
  refine ⟨s, fun r => ?_⟩
  have := hs r
  rwa [cubeSum_batched] at this

end Batch

end LambdaVM.Verifier.FrontLoaded
