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

end Generic

/-- For Goldilocks, rows that interact with a channel at most `2^20` times and a verifier that
does at most `2^20` times are well within the bound: `2^20 + 2^63 < p`. -/
theorem goldilocks_fits {B V : ℕ} (hB : B ≤ 2 ^ 20) (hV : V ≤ 2 ^ 20) :
    V + maxTables * (2 ^ maxTableVars * B) < ringChar (F p) := by
  rw [ZMod.ringChar_zmod_n]
  calc V + maxTables * (2 ^ maxTableVars * B)
      ≤ 2 ^ 20 + maxTables * (2 ^ maxTableVars * 2 ^ 20) := by gcongr
    _ < p := by decide

end LambdaVM.Verifier.Statement
