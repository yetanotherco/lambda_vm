module

public import LambdaVM

/-!
# Axiom check

Every circuit of the model and every ensemble theorem must rest on nothing beyond Lean's three
standard axioms: `propext`, `Classical.choice`, `Quot.sound`. In particular none of them may
depend on `sorryAx`.

`#print axioms` reports transitively, so a declaration reached by one already listed needs no
line of its own. The templates and the two static tables below are *not* reached by any of them,
which is why they are listed explicitly. The `sorry` check on `lake build` in the workflow is the
backstop for everything else in the library.

`.github/workflows/formal.yml` runs this file with `lake env lean` and fails if any report
names `sorryAx` or an axiom outside those three. It also counts the `#print axioms` lines
here and requires one report for each, so a declaration that stops existing fails the build
rather than silently dropping out of the check. Add a line for every new circuit, ensemble
soundness theorem or global row theorem.
-/

-- The modelled chips. Each `circuit` bundles its own soundness and completeness proofs.
#print axioms LambdaVM.LT.circuit
#print axioms LambdaVM.EQ.circuit
#print axioms LambdaVM.SHIFT.circuit
#print axioms LambdaVM.MinToy.circuit
#print axioms LambdaVM.CountedMin.circuit
#print axioms LambdaVM.Counted.Demo.circuit

-- The ensembles.
#print axioms LambdaVM.Ensembles.eq_rows_correct
#print axioms LambdaVM.Ensembles.LtStaged.tableSoundness
#print axioms LambdaVM.Ensembles.LtStaged.tableSoundness_withMin
#print axioms LambdaVM.CountedMin.tableSoundness

-- The templates the chips are built from. They are `FormalAssertion`s that nothing above
-- reaches, so without these lines a `sorry` in one of them would pass the check.
#print axioms LambdaVM.IsBit.circuit
#print axioms LambdaVM.Add.circuit
#print axioms LambdaVM.IsByteCheck.circuit
#print axioms LambdaVM.AreBytesCheck.circuit

-- The two static tables no modelled chip pulls; only `Export.lean` reads them. Printing the
-- table covers its `guarantees_iff`.
#print axioms LambdaVM.Bitwise.isB20Table
#print axioms LambdaVM.Bitwise.msb8Table

-- This model's own counted channel: the instance that closes the gap under a bounded balance,
-- and the counterexample showing the gap is real without one.
#print axioms LambdaVM.Counted.consistentUpTo
#print axioms LambdaVM.Counted.not_consistent

-- The verifier's checks (`Verifier/`). Each line covers the lemmas below it in its file.
#print axioms LambdaVM.Verifier.LogUp.card_bad_challenges_le
#print axioms LambdaVM.Verifier.LogUp.passes_of_balanced
#print axioms LambdaVM.Verifier.card_bad_challenges_le
#print axioms LambdaVM.Verifier.passes_of_witness_balanced
#print axioms LambdaVM.Verifier.card_bad_upTo
#print axioms LambdaVM.Verifier.passes_upTo
#print axioms LambdaVM.Verifier.Statement.witness_interactionsFit
#print axioms LambdaVM.Verifier.Statement.goldilocks_fits
#print axioms LambdaVM.Verifier.Statement.witness_fitsUpTo
#print axioms LambdaVM.Verifier.Statement.goldilocks_fitsUpTo
#print axioms LambdaVM.Verifier.Commit.card_bad_challenges_le
#print axioms LambdaVM.Verifier.Commit.check_of_balanced
#print axioms LambdaVM.Verifier.CommitWitness.check_of_balanced
#print axioms LambdaVM.Verifier.CommitWitness.card_bad_of_not_sent
#print axioms LambdaVM.Verifier.Fixed.fixed_columns_sound
#print axioms LambdaVM.Verifier.eq_wrong_row_few_challenges
#print axioms LambdaVM.Verifier.Sumcheck.sound
#print axioms LambdaVM.Verifier.Sumcheck.complete
#print axioms LambdaVM.Verifier.Zerocheck.sound_table
#print axioms LambdaVM.Verifier.Zerocheck.complete_table
#print axioms LambdaVM.Verifier.Zerocheck.sound_witness
#print axioms LambdaVM.Verifier.Zerocheck.complete_witness
#print axioms LambdaVM.Verifier.Gkr.sound
#print axioms LambdaVM.Verifier.Gkr.complete
#print axioms LambdaVM.Verifier.Gkr.root_ratio
#print axioms LambdaVM.Verifier.Gkr.witness_passes_iff_rootsCheck
#print axioms LambdaVM.Verifier.Gkr.check_iff_rootsCheck
