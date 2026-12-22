module

public import LambdaVM.Verifier.Witness
public import LambdaVM.Verifier.Statement
public import LambdaVM.Ensembles.EqLookup

@[expose] public section

/-!
# Example: the EQ ensemble (integration test)

`eq_rows_correct` (`Ensembles/EqLookup.lean`) says that in a witness whose constraints hold,
whose interactions fit the balance check and whose channels balance, every EQ row computes the
equality bit. Here its hypotheses come from the verifier:

* balance, from the LogUp check (`Witness.card_bad_challenges_le`), with the bus IDs of the Rust
  code (`rustBusId`), which are distinct on this ensemble's channels (`eq_distinctBusIds`);
* `InteractionsFit`, from the statement's height checks (`Statement.witness_interactionsFit`).

So: **a witness with a wrong EQ row, whose constraints hold and whose heights are ones the
verifier accepts, passes the verifier's LogUp check for at most `(n · 8 + n) · |K|` challenge
pairs.** Left as hypotheses: `Constraints` (what the constraint sumcheck and WHIR establish) and
`RowBound` (each row interacts with a channel at most `2^20` times; a property of the ensemble,
not computed here).

This file checks that the verifier's results fit an ensemble theorem as stated. It is not a
guarantee about EQ itself: on `main` nothing pulls from the ALU channel, so `eq_rows_correct`
holds trivially. The final theorem, for the whole VM, would take its place.
-/

namespace LambdaVM.Verifier

open Finset Air.Flat LambdaVM.Ensembles

/-- The bus IDs of `BusId` (`prover/src/tables/types.rs`), by channel name. `Export.lean` writes
them to `export/bus_ids.json` and `lean_diff_bus_ids` (`prover/src/tests/lean_diff.rs`) checks
each against the Rust enum. Other names get `-1`; `DistinctBusIds` is proved per ensemble, so
the fallback only matters if an ensemble uses such a name. -/
def rustBusId (name : String) : F p :=
  match name with
  | "ARE_BYTES" => 0 | "IS_HALF" => 1 | "IS_B20" => 2 | "MSB8" => 6 | "MSB16" => 7
  | "ZERO" => 8 | "HWSL" => 9 | "MEMW" => 14 | "BRANCH" => 17 | "DECODE" => 18
  | "COMMIT" => 21 | "KECCAK" => 22 | "KECCAK_RC" => 23 | "BYTE_ALU" => 24 | "ALU" => 25
  | "CPU32" => 27 | "REG" => 39 | "LOCAL_ARE_BYTES" => 46 | "LOCAL_BYTE_ALU" => 47
  | _ => -1

/-- The channels of the EQ ensemble, with their arities. -/
lemma eq_channels : eqLookup.ensemble.channels.map (fun c => (c.name, c.arity)) =
    [("ALU", 7), ("ZERO", 2), ("IS_HALF", 1)] := by
  rfl

lemma eq_distinctBusIds : DistinctBusIds rustBusId eqLookup.ensemble.channels := by
  have h := congrArg (List.map fun nc : String × ℕ => rustBusId nc.1) eq_channels
  simp only [List.map_map, Function.comp_def] at h
  rw [DistinctBusIds, h]
  decide

lemma eq_arity_le : ∀ c ∈ eqLookup.ensemble.channels, c.arity + 1 ≤ 8 := by
  intro c hc
  have h : (c.name, c.arity) ∈ [("ALU", 7), ("ZERO", 2), ("IS_HALF", 1)] :=
    eq_channels ▸ List.mem_map_of_mem hc
  simp at h
  omega

variable {K : Type} [Field K] [DecidableEq K] [Fintype K] [Algebra (F p) K]

open scoped Classical in
/-- **A wrong EQ row is caught.** If the constraints hold, the heights pass the statement
checks, and some EQ row does not compute the equality bit, the verifier's LogUp check passes
for at most `(n · 8 + n) · |K|` of the `|K|²` challenge pairs. -/
theorem eq_wrong_row_few_challenges
    {b : Component (F p) → ℕ} {V : ℕ} (hrow : Statement.TableBound eqLookup.ensemble b V)
    (hS : (eqLookup.ensemble.tables.map b).sum ≤ 2 ^ 28) (hV : V ≤ 2 ^ 20) (numVars : List ℕ)
    (hchk : Statement.HeightChecks numVars)
    (witness : EnsembleWitness eqLookup.ensemble)
    (hheights : witness.heights = Statement.heightsOf numVars) (hc : witness.Constraints)
    (hwrong : ∃ table ∈ witness.tables, table.component = eqComponent ∧
      ∃ row ∈ table.table, ¬ EQ.RowSpec (valueFromOffset EQ.Row 0 (table.environment row))) :
    (univ.filter fun αz : K × K =>
        LogUp.Passes (witnessNum witness) (witnessMsg rustBusId witness) αz.1 αz.2).card ≤
      (witness.interactions.length * 8 + witness.interactions.length) * Fintype.card K := by
  have hfit := Statement.witness_fitsUpTo hchk hrow (by decide)
    (Statement.goldilocks_fitsUpTo hS hV le_rfl) witness hheights
  refine card_bad_upTo eq_distinctBusIds 8 muMax eq_arity_le witness fun hb => ?_
  obtain ⟨table, htable, hcomp, row, hrowmem, hspec⟩ := hwrong
  exact hspec (eq_rows_correct witness hc hfit hb table htable hcomp row hrowmem)

end LambdaVM.Verifier
