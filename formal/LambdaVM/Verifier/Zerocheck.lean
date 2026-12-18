module

public import LambdaVM.Verifier.Sumcheck
public import Clean.Air.FlatEnsemble

@[expose] public section

/-!
# The zerocheck

This file models the plain zerocheck, one table at a time: `zerocheck::verify` of
`crypto/multilinear/src/zerocheck.rs`, which takes one constraint, on the combination of a
table's constraints with powers of `β` that `crypto/stark/src/multilinear_air.rs` builds
(`beta_powers`). In Rust `zerocheck::verify` is only called from tests. The block verifier
runs the batched form (`crypto/stark/src/multilinear_table/batched.rs`): one sumcheck for all
the tables of a group, with weights `λ`, together with their LogUp input claims. That form is
`Argue.lean`, which reuses this file's `combine` and Clean tables.

The Clean theorems assume `witness.Constraints`: on every row of every table, every constraint
of the component evaluates to zero. The verifier never sees the rows. It checks one sum ("One
constraint sumcheck per group" in `spec/logup.typ` of PR #1049):

* the table's `m` constraints are combined into one with a challenge `β`,
  `C(x) = Σⱼ βʲ · Cⱼ(x)` (`combine`);
* a point `ξ` is drawn, and a sumcheck shows `Σₓ eq(ξ, x) · C(x) = 0` over the rows `x`, where
  `eq(ξ, ·)` is the multilinear polynomial that is `1` at `ξ` and `0` at the other Boolean
  points (`eqw`);
* the sumcheck ends at a point `r`, where the verifier computes `eq(ξ, r)` itself and `C(r)`
  from the values of the columns at `r` (`Accepts`).

Why it works: as a function of `ξ`, the sum is the multilinear extension of the values of `C` on
the rows (`cubeSum_eqw_mul`). If some value is not zero, the extension vanishes at few `ξ`
(`Fixed.card_zeros_mul_le`), and elsewhere the sumcheck's claim is false (`Sumcheck.sound`).

* `sound`: one constraint of degree `d` that fails on some row passes for a fraction at most
  `(n + n · (d + 1)) / |K|` of the challenges `(ξ, r)`;
* `sound_combined`: `m` constraints, one of which fails on some row, pass for a fraction at most
  `(m + n + n · (d + 1)) / |K|` of the challenges `(β, ξ, r)`;
* `sound_table`: the same for a Clean table whose rows do not satisfy the component's
  constraints (`PolyConstraints`, the `assert` part of Clean's `Table.Constraints`);
* `sound_witness`: for a Clean witness whose components have no Clean lookups, if
  `witness.Constraints` fails, some table's zerocheck passes for few challenges;
* `complete`, `complete_table`, `complete_witness`: constraints that hold on every row pass at
  every challenge.

What is assumed, as in `Fixed.lean`: the values of the columns at `r` that the verifier uses are
those of the committed columns' multilinear extensions (WHIR), and the challenges are drawn
after the columns are committed (Fiat-Shamir).

What is left for the end-to-end theorem: `sound_witness` asks that no component uses Clean's
lookups, which no ensemble of the model proves yet.
-/

namespace LambdaVM.Verifier.Zerocheck

open Polynomial Finset Fixed Sumcheck

variable {K : Type} [Field K]

/-! ## One constraint -/

/-- The verifier's zerocheck of `C` at the challenges `ξ, r`: the sumcheck for the claimed sum
zero, of degree one more than `C`'s, ends in `eq(ξ, r) · C(r)`. -/
def Accepts (d : ℕ) {n : ℕ} (C : (Fin n → K) → K) (s : Strategy K n) (ξ r : Fin n → K) : Prop :=
  Sumcheck.Accepts (d + 1) s 0 r (eqw n ξ r * C r)

open scoped Classical in
/-- **Soundness of the zerocheck.** If `C`, of degree at most `d` in each variable, is not zero
on some row, the zerocheck passes for at most a fraction `(n + n · (d + 1)) / |K|` of the
challenges `(ξ, r)`, whatever the prover does after seeing `ξ`. -/
theorem sound [Fintype K] [DecidableEq K] (d n : ℕ) (C : (Fin n → K) → K) (hC : DegreeLE d n C)
    (hbad : ∃ b : Fin n → Bool, C (boolPoint b) ≠ 0) (s : (Fin n → K) → Strategy K n) :
    (univ.filter fun ξr : (Fin n → K) × (Fin n → K) => Accepts d C (s ξr.1) ξr.1 ξr.2).card *
        Fintype.card K ≤
      (n + n * (d + 1)) * (Fintype.card K ^ n * Fintype.card K ^ n) := by
  obtain ⟨b, hb⟩ := hbad
  have hne : (fun b => C (boolPoint b)) ≠ 0 := fun h => hb (congrFun h b)
  have h := card_prod_mul_le (Fintype.card K) n (n * (d + 1))
    (fun ξr : (Fin n → K) × (Fin n → K) => Accepts d C (s ξr.1) ξr.1 ξr.2)
    (fun ξ => mle n (fun b => C (boolPoint b)) ξ = 0) ?_ fun ξ hξ => ?_
  · simpa only [card_point] using h
  · -- few `ξ` where the sum is zero
    rw [card_point]
    refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun ξ hξ => ?_))
      (card_zeros_mul_le n _ hne)
    simpa [zeros] using hξ
  · -- elsewhere the sumcheck's claim is false
    rw [card_point]
    refine Sumcheck.sound (d + 1) (s ξ) (fun x => eqw n ξ x * C x) 0 ?_ ?_
    · simpa [add_comm] using (degreeLE_eqw n ξ).mul hC
    · rwa [cubeSum_eqw_mul]

/-- **Completeness of the zerocheck.** If `C` is zero on every row, the honest prover passes at
every `ξ, r`. -/
theorem complete (d n : ℕ) (C : (Fin n → K) → K) (hC : DegreeLE d n C)
    (hzero : ∀ b : Fin n → Bool, C (boolPoint b) = 0) :
    ∃ s : (Fin n → K) → Strategy K n, ∀ ξ r, Accepts d C (s ξ) ξ r := by
  have hsum : ∀ ξ, cubeSum n (fun x => eqw n ξ x * C x) = 0 := fun ξ => by
    simp [cubeSum, hzero]
  choose s hs using fun ξ => Sumcheck.complete (d + 1) (fun x => eqw n ξ x * C x)
    (by simpa [add_comm] using (degreeLE_eqw n ξ).mul hC)
  exact ⟨s, fun ξ r => by simpa [Accepts, hsum] using hs ξ r⟩

/-! ## Several constraints, combined with `β` -/

/-- The constraints `C₀, …, C_{m−1}` combined with powers of `β`. -/
def combine {m n : ℕ} (C : Fin m → (Fin n → K) → K) (β : K) (x : Fin n → K) : K :=
  ∑ j : Fin m, β ^ (j : ℕ) * C j x

lemma degreeLE_combine {d m n : ℕ} {C : Fin m → (Fin n → K) → K} (hC : ∀ j, DegreeLE d n (C j))
    (β : K) : DegreeLE d n (combine C β) :=
  DegreeLE.sum univ fun j _ => (hC j).const_mul _

open scoped Classical in
/-- If one of the values `c₀, …, c_{m−1}` is not zero, `Σⱼ βʲ · cⱼ` is zero for at most `m`
values of `β`. -/
lemma card_combine_zero_le [Fintype K] {m : ℕ} (c : Fin m → K) (hc : ∃ j, c j ≠ 0) :
    (univ.filter fun β : K => ∑ j : Fin m, β ^ (j : ℕ) * c j = 0).card ≤ m := by
  obtain ⟨j₀, hj₀⟩ := hc
  let p : K[X] := ∑ j : Fin m, C (c j) * X ^ (j : ℕ)
  have hp : p ≠ 0 := fun h => hj₀ <| by
    have hcoeff := congrArg (fun q : K[X] => q.coeff j₀) h
    simpa [p, finsetSum_coeff, coeff_C_mul, coeff_X_pow, Fin.val_inj] using hcoeff
  have hdeg : p.natDegree ≤ m := natDegree_sum_le_of_forall_le _ _ fun j _ =>
    (natDegree_C_mul_X_pow_le _ _).trans j.2.le
  refine le_trans (card_le_card fun β hβ => ?_) (card_eval_eq_le hp hdeg (by simp))
  simp only [mem_filter, mem_univ, true_and, eval_zero, p, eval_finsetSum, Polynomial.eval_mul,
    eval_C, eval_pow, eval_X] at hβ ⊢
  rw [← hβ]
  exact sum_congr rfl fun j _ => mul_comm _ _

/-- The zerocheck of the combination of the constraints `C` passes at the challenges
`c = (β, ξ, r)`, against a prover who plays `s β ξ`. -/
def AcceptsCombined (d : ℕ) {m n : ℕ} (C : Fin m → (Fin n → K) → K)
    (s : K → (Fin n → K) → Strategy K n) (c : K × (Fin n → K) × (Fin n → K)) : Prop :=
  Accepts d (combine C c.1) (s c.1 c.2.1) c.2.1 c.2.2

open scoped Classical in
/-- **Soundness of the zerocheck for a list of constraints.** If one of the `m` constraints, each
of degree at most `d`, is not zero on some row, the zerocheck of their combination passes for at
most a fraction `(m + n + n · (d + 1)) / |K|` of the challenges `(β, ξ, r)`. -/
theorem sound_combined [Fintype K] [DecidableEq K] (d m n : ℕ) (C : Fin m → (Fin n → K) → K)
    (hC : ∀ j, DegreeLE d n (C j)) (hbad : ∃ j, ∃ b : Fin n → Bool, C j (boolPoint b) ≠ 0)
    (s : K → (Fin n → K) → Strategy K n) :
    (univ.filter (AcceptsCombined d C s)).card * Fintype.card K ≤
      (m + (n + n * (d + 1))) * (Fintype.card K * (Fintype.card K ^ n * Fintype.card K ^ n)) := by
  obtain ⟨j₀, b, hb⟩ := hbad
  have h := card_prod_mul_le (Fintype.card K) m (n + n * (d + 1))
    (AcceptsCombined d C s)
    (fun β => combine C β (boolPoint b) = 0)
    (Nat.mul_le_mul_right _ (card_combine_zero_le (fun j => C j (boolPoint b)) ⟨j₀, hb⟩))
    fun β hβ => ?_
  · simpa only [Fintype.card_prod, card_point] using h
  · -- for any other `β` the combination is not zero on the row `b`
    rw [Fintype.card_prod, card_point]
    exact sound d n (combine C β) (degreeLE_combine hC β) ⟨b, hβ⟩ (s β)

/-! ## A Clean table

The table's `2ⁿ` rows are `rows b`, indexed by `n` bits. Column `j` is cell `j` of every row,
in the challenge field `K`; a constraint of the component, an `Expression` in the cells of one
row, becomes a function of a point `x ∈ Kⁿ` by reading every cell from the extension of its
column at `x`. That is what the verifier evaluates at `r`. -/

variable {F : Type} [FiniteField F] [Algebra F K]

/-- An expression evaluated on cell values in `K`. -/
def evalK (cell : ℕ → K) : Expression F → K
  | .var v => cell v.index
  | .const c => algebraMap F K c
  | .add x y => evalK cell x + evalK cell y
  | .mul x y => evalK cell x * evalK cell y

/-- The degree of an expression in the cells. -/
def degree : Expression F → ℕ
  | .var _ => 1
  | .const _ => 0
  | .add x y => max (degree x) (degree y)
  | .mul x y => degree x + degree y

variable {n : ℕ} (rows : (Fin n → Bool) → Array F)

/-- Column `j` of the trace, in `K`. -/
def column (j : ℕ) : (Fin n → Bool) → K := fun b => algebraMap F K ((rows b)[j]?.getD 0)

/-- The constraint `e` at a point `x ∈ Kⁿ`. -/
def constraintAt (e : Expression F) (x : Fin n → K) : K :=
  evalK (fun j => mle n (column rows j) x) e

/-- On a row it is the constraint Clean evaluates. -/
lemma constraintAt_bool (data : ProverData F) (e : Expression F) (b : Fin n → Bool) :
    constraintAt (K := K) rows e (boolPoint b) =
      algebraMap F K (e.eval (Environment.fromArray (rows b) data)) := by
  induction e with
  | var v => simp [constraintAt, evalK, Expression.eval, mle_bool, column]
  | const c => simp [constraintAt, evalK, Expression.eval]
  | add x y hx hy =>
    simp only [constraintAt, evalK, Expression.eval, map_add] at hx hy ⊢
    rw [hx, hy]
  | mul x y hx hy =>
    simp only [constraintAt, evalK, Expression.eval, map_mul] at hx hy ⊢
    rw [hx, hy]

lemma degreeLE_constraintAt (e : Expression F) :
    DegreeLE (degree e) n (constraintAt (K := K) rows e) := by
  induction e with
  | var v => exact DegreeLE.mle n _
  | const c => exact DegreeLE.const _ n
  | add x y hx hy => exact (hx.mono (le_max_left _ _)).add (hy.mono (le_max_right _ _))
  | mul x y hx hy => exact hx.mul hy

/-- The `assert` constraints of a Clean table: every constraint of the component is zero on
every row. -/
def PolyConstraints (table : Air.Flat.Table F) : Prop :=
  ∀ row ∈ table.table, ∀ e ∈ table.component.operations.constraints,
    e.eval (table.environment row) = 0

/-- Clean's `Table.Constraints` is these and the component's lookups. -/
lemma constraints_iff (table : Air.Flat.Table F) :
    table.Constraints ↔ PolyConstraints table ∧
      ∀ row ∈ table.table, ∀ l ∈ table.component.operations.lookups,
        l.Contains (table.environment row) :=
  ⟨fun h => ⟨fun row hr => (h row hr).1, fun row hr => (h row hr).2⟩,
    fun h row hr => ⟨h.1 row hr, h.2 row hr⟩⟩

/-- The components of LambdaVM do not use Clean's lookups (they use channels), so for them
Clean's `Table.Constraints` is `PolyConstraints`. -/
lemma constraints_iff_poly (table : Air.Flat.Table F)
    (h : table.component.operations.lookups = []) :
    table.Constraints ↔ PolyConstraints table := by
  rw [constraints_iff, h]
  simp

/-- The table's constraints as the verifier checks them: at a point of `Kⁿ`, one per
constraint of the component. -/
def tableConstraints (table : Air.Flat.Table F) :
    Fin table.component.operations.constraints.length → (Fin n → K) → K :=
  fun j => constraintAt rows table.component.operations.constraints[j]

open scoped Classical in
/-- **Soundness of the zerocheck for a Clean table.** The trace has every row of the table. If
the table does not satisfy the component's constraints, the zerocheck passes for at most a
fraction `(m + n + n · (d + 1)) / |K|` of the challenges `(β, ξ, r)`, where `m` is the number of
constraints and `d` bounds their degree. -/
theorem sound_table [Fintype K] [DecidableEq K] (table : Air.Flat.Table F)
    (hrows : ∀ row ∈ table.table, ∃ b, rows b = row) (d : ℕ)
    (hd : ∀ e ∈ table.component.operations.constraints, degree e ≤ d)
    (hbad : ¬ PolyConstraints table) (s : K → (Fin n → K) → Strategy K n) :
    (univ.filter (AcceptsCombined d (tableConstraints rows table) s)).card * Fintype.card K ≤
      (table.component.operations.constraints.length + (n + n * (d + 1))) *
        (Fintype.card K * (Fintype.card K ^ n * Fintype.card K ^ n)) := by
  refine sound_combined d _ n (tableConstraints rows table)
    (fun j => (degreeLE_constraintAt rows _).mono (hd _ (List.getElem_mem _))) ?_ s
  -- a row and a constraint that fail
  simp only [PolyConstraints, not_forall] at hbad
  obtain ⟨row, hrow, e, he, hne⟩ := hbad
  obtain ⟨b, rfl⟩ := hrows row hrow
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem he
  refine ⟨⟨j, hj⟩, b, ?_⟩
  rw [tableConstraints, constraintAt_bool rows table.data]
  exact fun h => hne ((algebraMap F K).injective (h.trans (map_zero _).symm))

/-- **Completeness of the zerocheck for a Clean table.** Every row of the trace is a row of the
table. If the table satisfies the component's constraints, the honest prover passes at every
challenge.

The hypothesis on the rows is the converse of `sound_table`'s: there every row of the table is
in the trace, here every row of the trace, its padding rows included, is in the table. So the
Clean table must have the padding rows; all that is used is that the constraints hold on
them. -/
theorem complete_table (table : Air.Flat.Table F) (hrows : ∀ b, rows b ∈ table.table) (d : ℕ)
    (hd : ∀ e ∈ table.component.operations.constraints, degree e ≤ d)
    (hgood : PolyConstraints table) (β : K) :
    ∃ s : (Fin n → K) → Strategy K n, ∀ ξ r,
      Accepts d (combine (tableConstraints rows table) β) (s ξ) ξ r := by
  refine complete d n _ (degreeLE_combine
    (fun j => (degreeLE_constraintAt rows _).mono (hd _ (List.getElem_mem _))) β) fun b => ?_
  refine sum_eq_zero fun j _ => ?_
  have h := hgood (rows b) (hrows b) _ (List.getElem_mem j.2)
  rw [tableConstraints, constraintAt_bool rows table.data]
  change Expression.eval (Environment.fromArray (rows b) table.data) _ = 0 at h
  rw [Fin.getElem_fin, h, map_zero, mul_zero]

/-! ## A Clean witness -/

section Witness

open Air.Flat

variable {PublicIO : TypeMap} [ProvableType PublicIO] {ens : Ensemble F PublicIO}

open scoped Classical in
/-- **Soundness of the zerocheck for a Clean witness.** No component uses Clean's lookups. If
the witness does not satisfy `witness.Constraints`, the hypothesis of every ensemble theorem,
there is a table whose zerocheck passes for few challenges: the bound of `sound_table`, for
any trace that has the table's rows. -/
theorem sound_witness [Fintype K] [DecidableEq K] (witness : EnsembleWitness ens)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    (hbad : ¬ witness.Constraints) :
    ∃ table ∈ witness.tables, ∀ (n : ℕ) (rows : (Fin n → Bool) → Array F),
      (∀ row ∈ table.table, ∃ b, rows b = row) → ∀ d : ℕ,
      (∀ e ∈ table.component.operations.constraints, degree e ≤ d) →
      ∀ s : K → (Fin n → K) → Strategy K n,
      (univ.filter (AcceptsCombined d (tableConstraints rows table) s)).card * Fintype.card K ≤
        (table.component.operations.constraints.length + (n + n * (d + 1))) *
          (Fintype.card K * (Fintype.card K ^ n * Fintype.card K ^ n)) := by
  simp only [EnsembleWitness.Constraints, not_forall] at hbad
  obtain ⟨table, htable, hnot⟩ := hbad
  rw [constraints_iff_poly table
    (hlookups _ (EnsembleWitness.component_mem_tables_of_mem htable))] at hnot
  exact ⟨table, htable, fun n rows hrows d hd s => sound_table rows table hrows d hd hnot s⟩

/-- **Completeness of the zerocheck for a Clean witness.** If the witness satisfies
`witness.Constraints`, the honest prover passes the zerocheck of every table at every
challenge, for any trace whose rows are rows of the table. -/
theorem complete_witness (witness : EnsembleWitness ens) (hgood : witness.Constraints)
    (table : Table F) (htable : table ∈ witness.tables) {n : ℕ}
    (rows : (Fin n → Bool) → Array F) (hrows : ∀ b, rows b ∈ table.table) (d : ℕ)
    (hd : ∀ e ∈ table.component.operations.constraints, degree e ≤ d) (β : K) :
    ∃ s : (Fin n → K) → Strategy K n, ∀ ξ r,
      Accepts d (combine (tableConstraints rows table) β) (s ξ) ξ r :=
  complete_table rows table hrows d hd ((constraints_iff table).1 (hgood table htable)).1 β

end Witness

end LambdaVM.Verifier.Zerocheck
