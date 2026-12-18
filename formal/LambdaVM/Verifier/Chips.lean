module

public import LambdaVM.Ensembles.EqLookup
public import LambdaVM.Ensembles.LtStaged
public import LambdaVM.Verifier.Statement

@[expose] public section

/-!
# What the ensembles give the verifier theorems

The verifier theorems take two facts about an ensemble as hypotheses. This file proves both for
the two ensembles of the model, `eqLookup` and `LtStaged.ensemble`.

* **No Clean lookups** (`hlookups` of `Zerocheck.sound_witness` and `Argue.sound_witness`): the
  verifier knows only constraints and bus interactions, so the theorems ask that no component
  uses Clean's `lookup` operation. `Component.lookups_eq` turns the component's operations into
  its row circuit's, which reduce by `rfl`; the static providers emit one interaction per entry
  of their table (`interacts_nil`).
* **A per-table bound on interactions** (`Statement.TableBound`), which with the height checks
  gives `InteractionsFit` for counted pulls. `tableBound_length` takes as bound the number of
  interactions of each row, for any ensemble. For `eqLookup` the rows of the two BITWISE
  providers interact `2^20` times each and EQ's `6` times; for `LtStaged` the five rows interact
  `14` times in all. Neither verifier interacts. `eqLookup_fitsUpTo` and `ltStaged_fitsUpTo`
  close the arithmetic with `Statement.goldilocks_fitsUpTo`.
-/

namespace LambdaVM.Verifier.Chips

open LambdaVM.Ensembles Air.Flat Statement

/-! ## No Clean lookups -/

/-- Operations that are all interactions have no lookup, no constraint, and one interaction
each. -/
lemma interacts_nil (l : Operations (F p)) (h : ∀ o ∈ l, ∃ i, o = Operation.interact i) :
    Operations.lookups l = [] ∧ Operations.constraints l = [] ∧
      (Operations.interactions l).length = l.length := by
  induction l with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons a l ih =>
    obtain ⟨i, rfl⟩ := h a (by simp)
    obtain ⟨h1, h2, h3⟩ := ih fun o ho => h o (by simp [ho])
    exact ⟨h1, h2, by simp [Operations.interactions, h3]⟩

/-- A static provider has no lookup, and one interaction per entry of its table. -/
theorem countedPushStatic_ops {M : TypeMap} [ProvableType M]
    (slc : StaticLookupChannel (F p) M) [NeZero slc.table.length] :
    (countedPushStaticComponent slc).operations.lookups = [] ∧
      (countedPushStaticComponent slc).operations.interactions.length = slc.table.length := by
  rw [Component.lookups_eq, Component.interactions_eq]
  simp only [Component.rowOperations, countedPushStaticComponent, countedPushStatic, circuit_norm,
    Circuit.mapFinRange.operations_eq]
  refine ⟨(interacts_nil _ fun o ho => ?_).1,
    (interacts_nil _ fun o ho => ?_).2.2.trans List.length_ofFn⟩
  all_goals
    obtain ⟨i, rfl⟩ := List.mem_ofFn.1 ho
    exact ⟨_, rfl⟩

theorem eqLookup_tables : (eqLookup).ensemble.tables =
    [eqComponent, countedPushStaticComponent Bitwise.zeroTable,
      countedPushStaticComponent Bitwise.isHalfTable] := rfl

/-- **No component of `eqLookup` uses Clean's lookups.** -/
theorem eqLookup_hlookups :
    ∀ component ∈ (eqLookup).ensemble.tables, component.operations.lookups = [] := by
  intro c hc
  rw [eqLookup_tables] at hc
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl
  · rw [Component.lookups_eq]; rfl
  · exact (countedPushStatic_ops _).1
  · exact (countedPushStatic_ops _).1

/-- **No component of `LtStaged.ensemble` uses Clean's lookups.** -/
theorem ltStaged_hlookups :
    ∀ component ∈ LtStaged.ensemble.tables, component.operations.lookups = [] := by
  intro c hc
  simp only [LtStaged.ensemble, List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl <;> (rw [Component.lookups_eq]; rfl)

/-! ## Per-table bounds -/

section Generic

variable {F : Type} [FiniteField F] {PublicIO : TypeMap} [ProvableType PublicIO]

/-- Any ensemble is bounded by the number of interactions of each row and of the verifier. -/
theorem tableBound_length (ens : Ensemble F PublicIO) :
    TableBound ens (fun c => c.operations.interactions.length)
      ens.verifierOperations.interactions.length :=
  ⟨fun _ _ _ => List.countP_le_length, fun _ => List.countP_le_length⟩

end Generic

/-- The rows of `eqLookup` interact `6 + 2^20 + 2^20` times. -/
theorem eqLookup_sum : ((eqLookup).ensemble.tables.map
    fun c => c.operations.interactions.length).sum = 6 + 2 ^ 20 + 2 ^ 20 := by
  have heq : eqComponent.operations.interactions.length = 6 := by
    rw [Component.interactions_eq]; rfl
  have hz : Bitwise.zeroTable.table.length = 2 ^ 20 := by
    simp [Bitwise.zeroTable, Bitwise.rows, Bitwise.numRows]
  have hh : Bitwise.isHalfTable.table.length = 2 ^ 20 := by
    simp [Bitwise.isHalfTable, Bitwise.rows, Bitwise.numRows]
  rw [eqLookup_tables, List.map_cons, List.map_cons, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_cons, List.sum_cons, List.sum_nil, heq,
    (countedPushStatic_ops _).2, (countedPushStatic_ops _).2, hz, hh, add_zero, add_assoc]

/-- The rows of `LtStaged.ensemble` interact `14` times. -/
theorem ltStaged_sum :
    (LtStaged.ensemble.tables.map fun c => c.operations.interactions.length).sum = 14 := by
  simp only [LtStaged.ensemble, List.map_cons, List.map_nil, Component.interactions_eq]
  rfl

/-- **`eqLookup` fits under the statement checks.** A witness whose heights pass
`check_table_count` and `check_table_heights` has fewer interactions on every channel than `p`,
also counted up to `muMax`. -/
theorem eqLookup_fitsUpTo {numVars : List ℕ} (hchk : HeightChecks numVars)
    (witness : EnsembleWitness (eqLookup).ensemble)
    (hheights : witness.heights = heightsOf numVars) :
    witness.InteractionsFit (Balance.logUpUpTo muMax) :=
  witness_fitsUpTo hchk (tableBound_length _) (by decide)
    (goldilocks_fitsUpTo (by rw [eqLookup_sum]; norm_num) (by rw [show
      (eqLookup).ensemble.verifierOperations.interactions = [] from rfl]; norm_num) le_rfl)
    witness hheights

/-- **`LtStaged.ensemble` fits under the statement checks.** -/
theorem ltStaged_fitsUpTo {numVars : List ℕ} (hchk : HeightChecks numVars)
    (witness : EnsembleWitness LtStaged.ensemble)
    (hheights : witness.heights = heightsOf numVars) :
    witness.InteractionsFit (Balance.logUpUpTo muMax) :=
  witness_fitsUpTo hchk (tableBound_length _) (by decide)
    (goldilocks_fitsUpTo (by rw [ltStaged_sum]; norm_num) (by rw [show
      LtStaged.ensemble.verifierOperations.interactions = [] from rfl]; norm_num) le_rfl)
    witness hheights

end LambdaVM.Verifier.Chips
