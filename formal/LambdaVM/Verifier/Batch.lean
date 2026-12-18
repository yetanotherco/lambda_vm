module

public import LambdaVM.Verifier.Sumcheck

@[expose] public section

/-!
# Random linear combinations

The batched verifier never checks a list of claims one by one. It draws one challenge and
checks a single combination with its powers: the tables of a group with `λ^{st}`, a table's
`s` rules with `1, λ, …, λ^{s−1}` (`crypto/stark/src/multilinear_table/batched.rs`), the trees of a
ladder step with `μ^{2a}, μ^{2a+1}` (`crypto/multilinear/src/gkr_lockstep.rs`). If one of the
claims is false, the combination of the errors is a nonzero polynomial in the challenge, so it
vanishes for few values.

* `card_sum_pow_zero_le`: values `vᵢ`, one nonzero, with distinct exponents `e i ≤ D`:
  `Σᵢ λ^{e i} · vᵢ = 0` for at most `D` values of `λ`;
* `card_powers_zero_le`: `k` values with the powers `λ⁰, …, λ^{k−1}`: at most `k − 1`;
* `card_pairs_zero_le`: the lockstep form, two values `p̄_a, q̄_a` per tree with `μ^{2a}`,
  `μ^{2a+1}`: at most `2A − 1` values of `μ` for `A` trees;
* `card_rules_zero_le`: the argue form, the rules of each table at `λ^{st+j}`, `j < s` (stride
  `s = 3`, or `5` with local lookups): at most `sT − 1` values of `λ` for `T` tables.

`Zerocheck.card_combine_zero_le` is the same fact with the cruder bound `m`.
-/

namespace LambdaVM.Verifier.Batch

open Polynomial Finset Sumcheck

variable {K : Type} [Field K]

open scoped Classical in
/-- **A random combination.** If one of the values `v i` is not zero and the exponents `e i` are
distinct and at most `D`, then `Σᵢ λ^{e i} · vᵢ` is zero for at most `D` values of `λ`. -/
theorem card_sum_pow_zero_le [Fintype K] {ι : Type} [Fintype ι] (e : ι → ℕ)
    (he : Function.Injective e) (D : ℕ) (hD : ∀ i, e i ≤ D) (v : ι → K) (hv : ∃ i, v i ≠ 0) :
    (univ.filter fun lam : K => ∑ i, lam ^ e i * v i = 0).card ≤ D := by
  obtain ⟨i₀, hi₀⟩ := hv
  let p : K[X] := ∑ i, C (v i) * X ^ e i
  have hp : p ≠ 0 := fun h => hi₀ <| by
    have hcoeff := congrArg (fun q : K[X] => q.coeff (e i₀)) h
    simp only [p, finsetSum_coeff, coeff_C_mul, coeff_X_pow, coeff_zero] at hcoeff
    rw [sum_eq_single i₀ (fun j _ hj => by simp [(he.ne hj).symm]) (by simp)] at hcoeff
    simpa using hcoeff
  have hdeg : p.natDegree ≤ D := natDegree_sum_le_of_forall_le _ _ fun i _ =>
    (natDegree_C_mul_X_pow_le _ _).trans (hD i)
  refine le_trans (card_le_card fun lam hlam => ?_) (card_eval_eq_le hp hdeg (by simp))
  simp only [mem_filter, mem_univ, true_and, eval_zero, p, eval_finsetSum, Polynomial.eval_mul,
    eval_C, eval_pow, eval_X] at hlam ⊢
  rw [← hlam]
  exact sum_congr rfl fun i _ => mul_comm _ _

open scoped Classical in
/-- `k` values combined with `λ⁰, …, λ^{k−1}`: if one is not zero, the combination is zero for
at most `k − 1` values of `λ`. -/
theorem card_powers_zero_le [Fintype K] {k : ℕ} (v : Fin k → K) (hv : ∃ i, v i ≠ 0) :
    (univ.filter fun lam : K => ∑ i : Fin k, lam ^ (i : ℕ) * v i = 0).card ≤ k - 1 :=
  card_sum_pow_zero_le (fun i : Fin k => (i : ℕ)) Fin.val_injective _
    (fun i => Nat.le_sub_one_of_lt i.2) v hv

open scoped Classical in
/-- **The lockstep combination.** `A` trees, each with two values `p̄_a, q̄_a` (the errors of its
claimed numerator and denominator), combined as `Σ_a μ^{2a} · p̄_a + μ^{2a+1} · q̄_a`: if one value
is not zero, the combination is zero for at most `2A − 1` values of `μ`. -/
theorem card_pairs_zero_le [Fintype K] {A : ℕ} (p q : Fin A → K)
    (h : ∃ a, p a ≠ 0 ∨ q a ≠ 0) :
    (univ.filter fun mu : K =>
      ∑ a : Fin A, (mu ^ (2 * (a : ℕ)) * p a + mu ^ (2 * (a : ℕ) + 1) * q a) = 0).card ≤
      2 * A - 1 := by
  let e : Fin A ⊕ Fin A → ℕ := Sum.elim (fun a => 2 * (a : ℕ)) (fun a => 2 * (a : ℕ) + 1)
  have he : Function.Injective e := by
    rintro (a | a) (b | b) hab <;> simp only [e, Sum.elim_inl, Sum.elim_inr] at hab
    · exact congrArg Sum.inl (Fin.ext (by omega))
    · omega
    · omega
    · exact congrArg Sum.inr (Fin.ext (by omega))
  obtain ⟨a, ha⟩ := h
  have hbound := card_sum_pow_zero_le e he (2 * A - 1)
    (by rintro (b | b) <;> simp only [e, Sum.elim_inl, Sum.elim_inr] <;> omega)
    (Sum.elim p q) (ha.elim (fun h => ⟨.inl a, h⟩) fun h => ⟨.inr a, h⟩)
  refine le_trans (card_le_card fun mu hmu => ?_) hbound
  simp only [mem_filter, mem_univ, true_and, Fintype.sum_sum_type, e, Sum.elim_inl,
    Sum.elim_inr] at hmu ⊢
  rw [← hmu, sum_add_distrib]

omit [Field K] in
/-- Table `t`'s rule `o` at the power `s · t + r o`: distinct rules of distinct tables get
distinct powers, if the rules' offsets `r` are distinct and below the stride `s`. -/
lemma stride_injective {T s : ℕ} {R : Type} (r : R → ℕ) (hr : Function.Injective r)
    (hrs : ∀ o, r o < s) : Function.Injective fun x : Fin T × R => s * (x.1 : ℕ) + r x.2 := by
  rintro ⟨t, o⟩ ⟨t', o'⟩ h
  simp only at h
  have hs : 0 < s := (Nat.zero_le _).trans_lt (hrs o)
  have hdiv : ∀ (t : Fin T) (o : R), (s * (t : ℕ) + r o) / s = t := fun t o => by
    rw [add_comm, Nat.add_mul_div_left _ _ hs, Nat.div_eq_of_lt (hrs o), zero_add]
  have htt : (t : ℕ) = t' := by rw [← hdiv t o, ← hdiv t' o', h]
  have hoo : r o = r o' := by rw [htt] at h; omega
  rw [Fin.ext htt, hr hoo]

omit [Field K] in
/-- The powers of `T` tables with stride `s` are at most `sT − 1`. -/
lemma stride_le {T s : ℕ} {R : Type} (r : R → ℕ) (hrs : ∀ o, r o < s) (t : Fin T) (o : R) :
    s * (t : ℕ) + r o ≤ s * T - 1 := by
  have h1 := hrs o
  have h2 : s * ((t : ℕ) + 1) ≤ s * T := Nat.mul_le_mul_left _ t.2
  rw [mul_add, mul_one] at h2
  omega

open scoped Classical in
/-- **The argue combination.** `T` tables with stride `s`: each has its rules `o`, at distinct
powers `r o < s`, and table `t`'s rule `o` has the value `v_{t,o}` (its constraints' sum or the
error of a leaf claim), combined as `Σ_t Σ_o λ^{s·t + r o} · v_{t,o}`: if one value is not zero,
the combination is zero for at most `sT − 1` values of `λ`. The group's argue has `s = 3`
(`[C, N, D]` at `λ⁰, λ¹, λ²`) or, with local lookups, `s = 5` (`N^L, D^L` at `λ³, λ⁴`). -/
theorem card_rules_zero_le [Fintype K] {T s : ℕ} {R : Type} [Fintype R] (r : R → ℕ)
    (hr : Function.Injective r) (hrs : ∀ o, r o < s) (v : Fin T → R → K)
    (h : ∃ t o, v t o ≠ 0) :
    (univ.filter fun lam : K =>
      ∑ t : Fin T, ∑ o, lam ^ (s * (t : ℕ) + r o) * v t o = 0).card ≤ s * T - 1 := by
  obtain ⟨t, o, hv⟩ := h
  have hbound := card_sum_pow_zero_le _ (stride_injective r hr hrs) (s * T - 1)
    (fun x => stride_le r hrs x.1 x.2) (fun x => v x.1 x.2) ⟨(t, o), hv⟩
  refine le_trans (card_le_card fun lam hlam => ?_) hbound
  simp only [mem_filter, mem_univ, true_and] at hlam ⊢
  rw [← hlam, Fintype.sum_prod_type]

end LambdaVM.Verifier.Batch
