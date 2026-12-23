module

public import LambdaVM.Verifier.Sumcheck
public import LambdaVM.StaticLookup

@[expose] public section

/-!
# Fixed columns and static lookup channels

The Clean model idealizes BITWISE as `countedPushStatic slc` (`Ensembles/EqLookup.lean`): one
row of multiplicities, and entry `i` of the static table `slc.table` pushed with multiplicity
`mults[i]`. Rust commits a table of `2^n` rows instead: fixed columns that spell the entries,
and a multiplicity column. Row `x` is one leaf of the LogUp trees, with numerator `m x` and the
message the fixed columns spell at `x` (`committedMsg`). The prover commits the fixed columns
too; the verifier checks them against its own at the point `r` the constraint sumcheck ends at
(`check_preprocessed` in `crypto/stark/src/multilinear_table.rs`, called from
`multilinear_block.rs`; `Fixed.lean`).

Here the verifier's own columns spell the static table: row `e i` holds entry `i`, for an
enumeration `e` of the rows (`hown`). Then:

* `leafSum_eq_of_eq`: with the verifier's columns, the committed table's leaves add up, message
  by message, to those of `countedPushStatic` with multiplicities `m ∘ e`;
* `static_sound`: so if some message's sum differs from the static provider's, the fixed-column
  check passes for at most a fraction `n / |K|` of the points `r` (`Fixed.fixed_columns_sound`,
  which `EndToEnd.card_fixed_le` counts in the block's bound).

The sums message by message are all LogUp sees of a provider (`LogUp.Balanced`). So up to
`n / |K|`, and given WHIR (the values at `r` are the committed extensions), the committed table
is the idealized one. That the verifier's columns are BITWISE's (`hown`) is the Rust function
that builds them, which `lean_diff` compares to the Lean table; it is a hypothesis here. A
channel that serves several entries per row (BYTE_ALU, one per `opsel`) is one enumeration per
served entry, a provider each.
-/

namespace LambdaVM.Verifier.Static

open Finset Fixed

variable {F : Type} [Field F] {K : Type} [Field K] [Algebra F K] {M : TypeMap} [ProvableType M]

/-- The message row `x` of the committed table spells: the bus ID, then its fixed columns. -/
def committedMsg {n : ℕ} (busId : F) (cols : Fin (size M) → (Fin n → Bool) → F)
    (x : Fin n → Bool) : List K :=
  (busId :: List.ofFn fun j => cols j x).map (algebraMap F K)

/-- The message of entry `i` of the static table: the bus ID, then the entry's elements. -/
def staticMsg (busId : F) (slc : StaticLookupChannel F M) (i : Fin slc.table.length) :
    List K :=
  (busId :: (toElements slc.table[i]).toList).map (algebraMap F K)

/-- The verifier's columns spell the static table: row `e i` holds entry `i`. -/
def Spells {n : ℕ} (slc : StaticLookupChannel F M) (e : Fin slc.table.length ≃ (Fin n → Bool))
    (own : Fin (size M) → (Fin n → Bool) → F) : Prop :=
  ∀ i (j : Fin (size M)), own j (e i) = (toElements slc.table[i])[j]

variable [DecidableEq K]

/-- With the verifier's own columns, the committed table's leaves add up, message by message, to
the static provider's with multiplicities `m ∘ e`. -/
theorem leafSum_eq_of_eq {n : ℕ} (busId : F) (slc : StaticLookupChannel F M)
    (e : Fin slc.table.length ≃ (Fin n → Bool)) (own : Fin (size M) → (Fin n → Bool) → F)
    (hown : Spells slc e own) (m : (Fin n → Bool) → K) (msg : List K) :
    ∑ x with committedMsg (K := K) busId own x = msg, m x =
      ∑ i with staticMsg (K := K) busId slc i = msg, m (e i) := by
  have hmsg : ∀ i, committedMsg (K := K) busId own (e i) = staticMsg busId slc i := fun i => by
    simp only [committedMsg, staticMsg, hown i]
    congr 2
    exact List.ext_get (by simp) fun j _ _ => by simp
  rw [sum_filter, sum_filter, ← e.sum_comp]
  simp only [hmsg]

/-- **The fixed-column check pins the committed table to the static one.** If, for some message,
the committed table's leaves (multiplicity column `m`, fixed columns `committed`) add up to
something else than the static provider's with multiplicities `m ∘ e`, the verifier's check of
the fixed columns against its own, which spell the table, passes for at most `n · |K|^(n−1)` of
the points `r`. -/
theorem static_sound [Fintype K] {n : ℕ} (busId : F) (slc : StaticLookupChannel F M)
    (e : Fin slc.table.length ≃ (Fin n → Bool)) (committed own : Fin (size M) → (Fin n → Bool) → F)
    (hown : Spells slc e own) (m : (Fin n → Bool) → K)
    (hbad : ∃ msg, ∑ x with committedMsg (K := K) busId committed x = msg, m x ≠
      ∑ i with staticMsg (K := K) busId slc i = msg, m (e i)) :
    (univ.filter fun r : Fin n → K => ∀ j, mle n (fun x => algebraMap F K (committed j x)) r =
        mle n (fun x => algebraMap F K (own j x)) r).card * Fintype.card K ≤
      n * Fintype.card K ^ n := by
  refine le_trans (Nat.mul_le_mul_right _ (Sumcheck.card_filter_mono' fun r hr => hr))
    (fixed_columns_sound (K := K) n (size M) committed own fun h => ?_)
  subst h
  obtain ⟨msg, hmsg⟩ := hbad
  exact hmsg (leafSum_eq_of_eq busId slc e committed hown m msg)

end LambdaVM.Verifier.Static
