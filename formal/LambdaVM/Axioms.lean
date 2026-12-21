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
#print axioms LambdaVM.BYTEWISE.circuit
#print axioms LambdaVM.MUL.circuit
#print axioms LambdaVM.DVRM.circuit

-- One RawChannel per bus name, so a chip that moves a pull between spellings fails here
-- rather than at the next ensemble somebody writes.
#print axioms LambdaVM.Buses.model_channels_agree

-- The ensembles.
#print axioms LambdaVM.Ensembles.eq_rows_correct
#print axioms LambdaVM.Ensembles.LtStaged.tableSoundness
-- The templates the chips are built from. They are `FormalAssertion`s that nothing above
-- reaches, so without these lines a `sorry` in one of them would pass the check.
#print axioms LambdaVM.IsBit.circuit
#print axioms LambdaVM.Add.circuit
#print axioms LambdaVM.IsByteCheck.circuit
#print axioms LambdaVM.AreBytesCheck.circuit
#print axioms LambdaVM.SignCheck.circuit
#print axioms LambdaVM.NegCheck.circuit

-- The static tables. `msb8Table` is the one no modelled chip pulls, so without this line a
-- `sorry` in it would pass the check; `isB20Table` is pulled by MUL and reached anyway, and is
-- printed next to it so the pair reads as one list. Printing the table covers its
-- `guarantees_iff`.
#print axioms LambdaVM.Bitwise.isB20Table
#print axioms LambdaVM.Bitwise.msb8Table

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
#print axioms LambdaVM.Verifier.Batch.card_sum_pow_zero_le
#print axioms LambdaVM.Verifier.Batch.card_powers_zero_le
#print axioms LambdaVM.Verifier.Batch.card_pairs_zero_le
#print axioms LambdaVM.Verifier.Batch.card_rules_zero_le
#print axioms LambdaVM.Verifier.FrontLoaded.cubeSum_pad
#print axioms LambdaVM.Verifier.FrontLoaded.sound
#print axioms LambdaVM.Verifier.FrontLoaded.complete
#print axioms LambdaVM.Verifier.GkrLockstep.step_sound
#print axioms LambdaVM.Verifier.GkrLockstep.step_complete
#print axioms LambdaVM.Verifier.GkrLockstep.ladder_sound
#print axioms LambdaVM.Verifier.GkrLockstep.ladder_complete
#print axioms LambdaVM.Verifier.Argue.mle_leaves
#print axioms LambdaVM.Verifier.Argue.sound
#print axioms LambdaVM.Verifier.Argue.complete
#print axioms LambdaVM.Verifier.Argue.sound_witness
#print axioms LambdaVM.Verifier.Argue.complete_witness
#print axioms LambdaVM.Verifier.Chunks.combine_holds
#print axioms LambdaVM.Verifier.Chunks.sound
#print axioms LambdaVM.Verifier.Block.combine_argue_holds
#print axioms LambdaVM.Verifier.Block.combine_argue_sound
#print axioms LambdaVM.Verifier.Block.chunks_stage
#print axioms LambdaVM.Verifier.Block.pipeline_sound
#print axioms LambdaVM.Verifier.Block.class_sound
#print axioms LambdaVM.Verifier.Block.block_sound
#print axioms LambdaVM.Verifier.Static.static_sound
#print axioms LambdaVM.Verifier.Chips.eqLookup_hlookups
#print axioms LambdaVM.Verifier.Chips.ltStaged_hlookups
#print axioms LambdaVM.Verifier.Chips.eqLookup_fitsUpTo
#print axioms LambdaVM.Verifier.Chips.ltStaged_fitsUpTo
#print axioms LambdaVM.Verifier.BlockWitness.balanced_of_classes
#print axioms LambdaVM.Verifier.BlockWitness.hrows_of_covers
#print axioms LambdaVM.Verifier.BlockWitness.placed_leaves
#print axioms LambdaVM.Verifier.BlockWitness.witness_block_sound
#print axioms LambdaVM.Verifier.Ladder.bad_of_not_good
#print axioms LambdaVM.Verifier.Ladder.next_of_good
#print axioms LambdaVM.Verifier.Ladder.ofLeaves_root
#print axioms LambdaVM.Verifier.Ladder.ladder_steps_sound
#print axioms LambdaVM.Verifier.Block.card_slice_le
#print axioms LambdaVM.Verifier.Block.card_exists_le
#print axioms LambdaVM.Verifier.Group.bin_sound
#print axioms LambdaVM.Verifier.Group.rest_sound
#print axioms LambdaVM.Verifier.Group.outs_true
#print axioms LambdaVM.Verifier.Group.group_sound
#print axioms LambdaVM.Verifier.EndToEnd.global_passes
#print axioms LambdaVM.Verifier.Slots.placed_pull
#print axioms LambdaVM.Verifier.Slots.leafSlot_injective
#print axioms LambdaVM.Verifier.Slots.exists_leafSlot
#print axioms LambdaVM.Verifier.EndToEnd.Slotted.lplaced
#print axioms LambdaVM.Verifier.EndToEnd.Slotted.gplaced
#print axioms LambdaVM.Verifier.EndToEnd.Slotted.padded
#print axioms LambdaVM.Verifier.EndToEnd.card_fixed_le
#print axioms LambdaVM.Verifier.EndToEnd.length_le_leafCount
#print axioms LambdaVM.Verifier.EndToEnd.block_e2e
#print axioms LambdaVM.Verifier.EndToEnd.interactionsFit_of_length
#print axioms LambdaVM.Verifier.EndToEnd.goldilocks_leafCount
#print axioms LambdaVM.Verifier.EndToEnd.not_valid_of_not_spec
#print axioms LambdaVM.Verifier.EndToEnd.spec_e2e
