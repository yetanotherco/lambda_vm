module

public import Clean.Air.FlatEnsemble
public import LambdaVM.Field

@[expose] public section

/-!
# The statement checks: table heights bound the interactions

LogUp balance in the field says that pushes and pulls of a message agree *modulo `p`*. It says
they agree as numbers only if a channel has fewer than `p` interactions: `p` pulls of a message
with no push sum to `0` too. Clean asks for this as `InteractionsFit` (`Balance.logUp.fits`:
fewer interactions than the characteristic), and the ensemble theorems take it as a hypothesis.

The verifier never counts interactions. It bounds them through the statement, before reading a
single root (`block_frame` in `prover/src/block_whir/verifier.rs`):

* `check_table_count` (`prover/src/block_whir/format.rs`): at most `BLOCK_MAX_TABLES = 2^16`
  tables;
* `check_table_heights` (`prover/src/block_whir.rs`): every table has at most
  `2^BLOCK_MAX_TABLE_VARS = 2^27` rows.

`interactionsFit_of_checks` proves that these two checks give `InteractionsFit` for any ensemble
whose rows interact with a channel at most `B` times and whose verifier interacts with a channel
at most `V` times, as long as `V + 2^16 · 2^27 · B < p`. For Goldilocks that holds with
`B, V ≤ 2^20` (`goldilocks_fits`).

For `Balance.logUpUpTo N` (counted pulls, the LT ensembles) the condition is
`count · N < p`; `interactionsFit_upTo_of_checks` proves it from a per-table bound
(`TableBound`), and `goldilocks_fitsUpTo` does the arithmetic for `N ≤ 510`.

Heights are stated as numbers of variables, `n` meaning `2^n` rows (`table_num_vars`); Clean
counts rows, so the heights the model sees are `heightsOf numVars`.
-/

namespace LambdaVM.Verifier.Statement

open Air.Flat

/-- `BLOCK_MAX_TABLES`. -/
def maxTables : ℕ := 2 ^ 16

/-- `BLOCK_MAX_TABLE_VARS`. -/
def maxTableVars : ℕ := 27

/-- `check_table_count` and `check_table_heights`, on the stated table heights in variables. -/
def HeightChecks (numVars : List ℕ) : Prop :=
  numVars.length ≤ maxTables ∧ ∀ n ∈ numVars, n ≤ maxTableVars

instance (numVars : List ℕ) : Decidable (HeightChecks numVars) := by
  unfold HeightChecks; infer_instance

/-- The heights in rows: a table of `n` variables has `2^n` rows. -/
def heightsOf (numVars : List ℕ) : List ℕ := numVars.map (2 ^ ·)

section Generic

variable {F : Type} [FiniteField F] {PublicIO : TypeMap} [ProvableType PublicIO]

/-- Every row of every component interacts with each channel at most `B` times, and the
verifier at most `V` times. A property of the ensemble alone. -/
def RowBound (ens : Ensemble F PublicIO) (B V : ℕ) : Prop :=
  (∀ component ∈ ens.tables, ∀ name : String,
    component.operations.interactions.countP (·.channel.name == name) ≤ B) ∧
  ∀ name : String, ens.verifierOperations.interactions.countP (·.channel.name == name) ≤ V

/-- A sum over paired lists is at most the length of the second list times a bound on the terms. -/
lemma sum_zipWith_le {α β : Type*} (f : α → β → ℕ) (M : ℕ) :
    ∀ (as : List α) (bs : List β), (∀ a ∈ as, ∀ b ∈ bs, f a b ≤ M) →
      (List.zipWith f as bs).sum ≤ bs.length * M
  | [], _, _ => by simp
  | _ :: _, [], _ => by simp
  | a :: as, b :: bs, h => by
    simp only [List.zipWith_cons_cons, List.sum_cons, List.length_cons]
    have hab := h a List.mem_cons_self b List.mem_cons_self
    have ih := sum_zipWith_le f M as bs fun a' ha' b' hb' =>
      h a' (List.mem_cons_of_mem _ ha') b' (List.mem_cons_of_mem _ hb')
    calc f a b + (List.zipWith f as bs).sum ≤ M + bs.length * M := Nat.add_le_add hab ih
      _ = (bs.length + 1) * M := by ring

/-- Under the checks, every channel has at most `V + 2^16 · 2^27 · B` interactions. -/
theorem interactionCount_le {ens : Ensemble F PublicIO} {numVars : List ℕ} {B V : ℕ}
    (hchk : HeightChecks numVars) (hrow : RowBound ens B V) (name : String) :
    ens.interactionCount name (heightsOf numVars) ≤ V + maxTables * (2 ^ maxTableVars * B) := by
  unfold Ensemble.interactionCount
  refine Nat.add_le_add (hrow.2 name) ?_
  refine (sum_zipWith_le _ (2 ^ maxTableVars * B) _ _ fun component hc height hh => ?_).trans ?_
  · obtain ⟨n, hn, rfl⟩ := List.mem_map.1 hh
    exact Nat.mul_le_mul (Nat.pow_le_pow_right (by norm_num) (hchk.2 n hn)) (hrow.1 component hc name)
  · simpa [heightsOf] using Nat.mul_le_mul_right _ hchk.1

/-- **The statement checks give `InteractionsFit`.** If the stated heights pass
`check_table_count` and `check_table_heights`, and `V + 2^16 · 2^27 · B < p`, every channel of
the ensemble has fewer interactions than the characteristic. -/
theorem interactionsFit_of_checks [ComputableRingChar F] {ens : Ensemble F PublicIO}
    {numVars : List ℕ} {B V : ℕ} (hchk : HeightChecks numVars) (hrow : RowBound ens B V)
    (hp : V + maxTables * (2 ^ maxTableVars * B) < ringChar F) :
    ens.interactionsFit Balance.logUp (heightsOf numVars) = true := by
  refine List.all_eq_true.2 fun channel _ => ?_
  change decide (_ < ComputableRingChar.char F) = true
  rw [ComputableRingChar.char_eq, decide_eq_true_eq]
  exact (interactionCount_le hchk hrow channel.name).trans_lt hp

/-- The same for a witness whose heights are the stated ones. -/
theorem witness_interactionsFit [ComputableRingChar F] {ens : Ensemble F PublicIO}
    {numVars : List ℕ} {B V : ℕ} (hchk : HeightChecks numVars) (hrow : RowBound ens B V)
    (hp : V + maxTables * (2 ^ maxTableVars * B) < ringChar F)
    (witness : EnsembleWitness ens) (hheights : witness.heights = heightsOf numVars) :
    witness.InteractionsFit Balance.logUp :=
  EnsembleWitness.interactionsFit_of_heights (hheights ▸ interactionsFit_of_checks hchk hrow hp)

/-! ## Counted pulls

`Balance.logUpUpTo N` (every ensemble since counted pulls, `N = muMax = 510`) also asks `count · N < p`, so that a pull of
multiplicity up to `N` is matched by a push. The uniform bound above, `2^16 · 2^27 · B`, is too
coarse for that: the idealized static providers interact `2^16` times in their one row. So here
each table gets its own bound `b component`, and only the tables of the ensemble count:
`count ≤ V + 2^27 · Σ b`. -/

/-- Every row of `component` interacts with each channel at most `b component` times, and the
verifier at most `V` times. -/
def TableBound (ens : Ensemble F PublicIO) (b : Component F → ℕ) (V : ℕ) : Prop :=
  (∀ component ∈ ens.tables, ∀ name : String,
    component.operations.interactions.countP (·.channel.name == name) ≤ b component) ∧
  ∀ name : String, ens.verifierOperations.interactions.countP (·.channel.name == name) ≤ V

/-- A sum over paired lists, bounded term by term by a function of the first list. -/
lemma sum_zipWith_le_map {α β : Type*} (f : α → β → ℕ) (g : α → ℕ) :
    ∀ (as : List α) (bs : List β), (∀ a ∈ as, ∀ b ∈ bs, f a b ≤ g a) →
      (List.zipWith f as bs).sum ≤ (as.map g).sum
  | [], _, _ => by simp
  | _ :: _, [], _ => by simp
  | a :: as, b :: bs, h => by
    simp only [List.zipWith_cons_cons, List.sum_cons, List.map_cons]
    exact Nat.add_le_add (h a List.mem_cons_self b List.mem_cons_self)
      (sum_zipWith_le_map f g as bs fun a' ha' b' hb' =>
        h a' (List.mem_cons_of_mem _ ha') b' (List.mem_cons_of_mem _ hb'))

/-- Under the height checks, every channel has at most `V + 2^27 · Σ b` interactions. -/
theorem interactionCount_le_tables {ens : Ensemble F PublicIO} {numVars : List ℕ}
    {b : Component F → ℕ} {V : ℕ} (hchk : HeightChecks numVars) (hrow : TableBound ens b V)
    (name : String) :
    ens.interactionCount name (heightsOf numVars) ≤
      V + 2 ^ maxTableVars * (ens.tables.map b).sum := by
  unfold Ensemble.interactionCount
  refine Nat.add_le_add (hrow.2 name) ?_
  rw [← List.sum_map_mul_left]
  refine sum_zipWith_le_map _ _ _ _ fun component hc height hh => ?_
  obtain ⟨n, hn, rfl⟩ := List.mem_map.1 hh
  exact Nat.mul_le_mul (Nat.pow_le_pow_right (by norm_num) (hchk.2 n hn)) (hrow.1 component hc name)

/-- **The statement checks give `InteractionsFit` for counted pulls.** If the stated heights
pass `check_table_heights` and `(V + 2^27 · Σ b) · N < p` with `N ≥ 1`, every channel has an
interaction count below the characteristic, also once multiplied by `N`. -/
theorem interactionsFit_upTo_of_checks [ComputableRingChar F] {ens : Ensemble F PublicIO}
    {numVars : List ℕ} {b : Component F → ℕ} {V N : ℕ} (hchk : HeightChecks numVars)
    (hrow : TableBound ens b V) (hN : 1 ≤ N)
    (hp : (V + 2 ^ maxTableVars * (ens.tables.map b).sum) * N < ringChar F) :
    ens.interactionsFit (Balance.logUpUpTo N) (heightsOf numVars) = true := by
  refine List.all_eq_true.2 fun channel _ => ?_
  have hc := interactionCount_le_tables hchk hrow channel.name
  have hmul := lt_of_le_of_lt (Nat.mul_le_mul_right N hc) hp
  change (decide (_ < ComputableRingChar.char F) && decide (_ * N < ComputableRingChar.char F))
    = true
  rw [ComputableRingChar.char_eq, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]
  exact ⟨lt_of_le_of_lt (Nat.le_mul_of_pos_right _ hN) hmul, hmul⟩

/-- The same for a witness whose heights are the stated ones. -/
theorem witness_fitsUpTo [ComputableRingChar F] {ens : Ensemble F PublicIO}
    {numVars : List ℕ} {b : Component F → ℕ} {V N : ℕ} (hchk : HeightChecks numVars)
    (hrow : TableBound ens b V) (hN : 1 ≤ N)
    (hp : (V + 2 ^ maxTableVars * (ens.tables.map b).sum) * N < ringChar F)
    (witness : EnsembleWitness ens) (hheights : witness.heights = heightsOf numVars) :
    witness.InteractionsFit (Balance.logUpUpTo N) :=
  EnsembleWitness.interactionsFit_of_heights
    (hheights ▸ interactionsFit_upTo_of_checks hchk hrow hN hp)

end Generic

/-- For Goldilocks and pulls counted up to `510`: a verifier interacting with a channel at most
`2^20` times and tables whose per-row bounds add up to at most `2^28` are within the bound:
`(2^20 + 2^55) · 510 < p`. -/
theorem goldilocks_fitsUpTo {S V N : ℕ} (hS : S ≤ 2 ^ 28) (hV : V ≤ 2 ^ 20) (hN : N ≤ 510) :
    (V + 2 ^ maxTableVars * S) * N < ringChar (F p) := by
  rw [ZMod.ringChar_zmod_n]
  calc (V + 2 ^ maxTableVars * S) * N
      ≤ (2 ^ 20 + 2 ^ maxTableVars * 2 ^ 28) * 510 := by gcongr
    _ < p := by decide

/-- For Goldilocks, rows that interact with a channel at most `2^20` times and a verifier that
does at most `2^20` times are well within the bound: `2^20 + 2^63 < p`. -/
theorem goldilocks_fits {B V : ℕ} (hB : B ≤ 2 ^ 20) (hV : V ≤ 2 ^ 20) :
    V + maxTables * (2 ^ maxTableVars * B) < ringChar (F p) := by
  rw [ZMod.ringChar_zmod_n]
  calc V + maxTables * (2 ^ maxTableVars * B)
      ≤ 2 ^ 20 + maxTables * (2 ^ maxTableVars * 2 ^ 20) := by gcongr
    _ < p := by decide

end LambdaVM.Verifier.Statement
