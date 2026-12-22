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
#print axioms LambdaVM.BRANCH.circuit

-- One RawChannel per bus name, so a chip that moves a pull between spellings fails here
-- rather than at the next ensemble somebody writes.
#print axioms LambdaVM.Buses.model_channels_agree

-- The ensembles.
#print axioms LambdaVM.Ensembles.eq_rows_correct
#print axioms LambdaVM.Ensembles.LtStaged.tableSoundness
#print axioms LambdaVM.Ensembles.DvrmStaged.tableSoundness
#print axioms LambdaVM.Ensembles.DvrmStaged.component_rows_correct
#print axioms LambdaVM.Ensembles.DvrmStaged.dvrm_rows_correct
#print axioms LambdaVM.Ensembles.DvrmStaged.lt_rows_correct
#print axioms LambdaVM.Ensembles.DvrmStaged.mul_rows_correct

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
-- `KeccakRc.table` is pulled by KECCAK_ROUND, whose `circuit` reaches it below; the line is
-- kept so the table stays covered if that chip ever stops pulling it.
#print axioms LambdaVM.KeccakRc.table

-- LOCAL_BYTES. No constraints and no `circuit`, like DECODE and KECCAK_RC: four preprocessed
-- columns and three receivers. The two tables are what the model asserts, and KECCAK_ROUND's
-- `circuit` reaches both, but a line each keeps them covered if it ever stops pulling them.
#print axioms LambdaVM.LocalBytes.localAreBytesTable
#print axioms LambdaVM.LocalBytes.localByteAluTable

-- KECCAK_ROUND. `circuit` carries soundness and completeness, so it reaches `main`, `RowSpec`,
-- `Honest` and the arithmetic those run through -- most of `KeccakRoundCore` included. The
-- lines that follow are the pieces it does **not** reach: the two π inverses and the table
-- check, which hold the index functions to `cols::pi_src_cols`; `rhoPi_piDst`, which ties the
-- chip's π to the reference's; and `laneIdx_inj`, `wireToLane_inj` and the two that tie
-- `laneIdx` and `wireToLane` to `Buses/Keccak.lean`'s indexings, which are about the push order
-- rather than the row. Without a line each, a `sorry` in them would pass the check, since
-- this chip is in no ensemble and nothing else uses them. `cxzLeft_byte_of_theta` is no longer
-- one of them -- now that the model is `LeanLocal`, soundness runs through it, which is the
-- whole point of that form -- but its line stays, the way `KeccakRc.table`'s does, so it keeps
-- its own cover if the proof ever stops reaching it.
#print axioms LambdaVM.KECCAK_ROUND.circuit
#print axioms LambdaVM.KeccakRoundCore.rho_two_steps
#print axioms LambdaVM.KeccakRoundCore.rhoPi_piDst
#print axioms LambdaVM.KeccakRoundCore.ofBytes_recombine_one
#print axioms LambdaVM.KeccakRoundCore.cxzLeft_byte_of_theta
#print axioms LambdaVM.KeccakRoundCore.piSrc_leftInverse
#print axioms LambdaVM.KeccakRoundCore.piSrc_rightInverse
#print axioms LambdaVM.KECCAK_ROUND.piSrcBytes_eq_table
#print axioms LambdaVM.KECCAK_ROUND.piSrcBytes_lt
#print axioms LambdaVM.KECCAK_ROUND.laneIdx_surj
#print axioms LambdaVM.KECCAK_ROUND.laneIdx_inj
#print axioms LambdaVM.KECCAK_ROUND.cxzIdx_surj
#print axioms LambdaVM.KECCAK_ROUND.cxzRightIdx_surj
#print axioms LambdaVM.KECCAK_ROUND.wireToLane_inj
#print axioms LambdaVM.KECCAK_ROUND.laneIdx_eq_stateCol
#print axioms LambdaVM.KECCAK_ROUND.wireToLane_statePos
#print axioms LambdaVM.Keccak.statePos_eq_stateCol_iff

-- DECODE. The chip has no constraints and no `circuit`, the way `KeccakRc` has none: its
-- value columns are preprocessed from the program and its one interaction carries them
-- unchanged. So `table` is what the model asserts, and the three lines after it are the
-- interface CPU and CPU32 take -- `pack_inj` is not reached by `table`, since the channel
-- only says a message is some entry, not that the entry is unique.
#print axioms LambdaVM.DECODE.table
#print axioms LambdaVM.DECODE.unpack_of_guarantees
#print axioms LambdaVM.DECODE.bounds_of_guarantees
#print axioms LambdaVM.DECODE.same_pc
#print axioms LambdaVM.DecodeCore.pack_inj

-- REGISTER. `table_airs.rs` builds it with `EmptyConstraints`, so there is no `circuit`: the
-- chip's whole content is its three `REG` interactions, which `lean_diff_register` pins, and
-- the table's shape, which these lines do. `registerOfRow_injective` is the one that matters
-- for balance -- each register has one initial and one final token among its 34 rows -- and
-- `registerBaseAddress_injective` is its counterpart on the word addresses, which are `2 * reg`
-- for every register (`registerBaseAddress_eq`).
#print axioms LambdaVM.REGISTER.registerOfRow_injective
#print axioms LambdaVM.REGISTER.registerOfRow_lt
#print axioms LambdaVM.REGISTER.registerBaseAddress_eq
#print axioms LambdaVM.REGISTER.registerBaseAddress_injective
#print axioms LambdaVM.REGISTER.registerBaseAddress_lt
-- And what `generate_trace` writes, which is where the four `precomputed = true` entries of
-- `register.toml` live. `is_pc` being a `Bit` and `reg` a `Byte` are claims about the
-- preprocessed columns and **not** about the AIR, which has no constraint at all; the two
-- multiplicities are complementary for that reason. `padding_cancels` says the honest padding
-- cancels, which is completeness: `TS` is committed and unconstrained, so it is not soundness.
-- `padding_tokens` is what holds for any `TS`: both tokens are for `x0` and carry zero.
#print axioms LambdaVM.REGISTER.traceRow_isPc_isBool
#print axioms LambdaVM.REGISTER.traceRow_isPc_eq_one_iff
#print axioms LambdaVM.REGISTER.traceRow_offset_lt
#print axioms LambdaVM.REGISTER.padding_cancels
#print axioms LambdaVM.REGISTER.padding_tokens
-- MEMW_R, the residual register table (`ResidualConstraints` in `table_airs.rs`). The
-- circuit carries both obligations: soundness turns the six equations and the two `IS_HALF`
-- pulls into `RowSpec` -- at most one relation selected, the clock advancing by a step
-- in `[1, 2^32]` modulo `p`, and a keep-alive preserving its value -- and completeness owes the
-- equations back. `timestamps_do_not_wrap` is the verifier's `MAX_ROWS_TOTAL` argument,
-- stated as an implication because its hypothesis is not a constraint.
#print axioms LambdaVM.MEMW_R.circuit
#print axioms LambdaVM.MEMW_R.rowSpec_of_honest
#print axioms LambdaVM.MEMW_R.flags_onehot
#print axioms LambdaVM.MEMW_R.timestamps_do_not_wrap
#print axioms LambdaVM.MEMW_R.step_forward
#print axioms LambdaVM.MEMW_R.prev_lt_of_no_wrap
#print axioms LambdaVM.MEMW_R.honest_independent_of_reg
#print axioms LambdaVM.MEMW_R.padding_is_inert
#print axioms LambdaVM.MEMW_R.padRow_honest
-- CPU32, the `*W` instruction chip (`Cpu32Constraints` in `table_airs.rs`). The circuit
-- carries both obligations over any committed program: soundness turns the 33 equations and
-- the pulls into `RowSpec` -- the row is the program's instruction at `pc`, `signed` is bit 5
-- of `alu_flags`, the operands and the written value are the right extensions, and the result
-- is the sum, the difference or the ALU's answer -- and completeness owes them back.
-- `signed_of_and` is where `signed` gets to be a bit: no `IS_BIT` on the chip says so.
#print axioms LambdaVM.CPU32.circuit
#print axioms LambdaVM.CPU32.signed_of_and
#print axioms LambdaVM.CPU32.ext_of_sign
#print axioms LambdaVM.CPU32.addIf_complete
#print axioms LambdaVM.CPU32.and32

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

-- CPU: the row's two proofs, and the lemma that reads `packed_decode` back.
#print axioms LambdaVM.CPU.circuit
#print axioms LambdaVM.CPU.soundness
#print axioms LambdaVM.CPU.completeness
#print axioms LambdaVM.CPU.packed_val

-- The `REG` token chain: a read sees the last write, and the final token is the last one.
#print axioms LambdaVM.TokenChain.consumes_latest
#print axioms LambdaVM.TokenChain.final_latest
#print axioms LambdaVM.RegChain.lawful_of_step
#print axioms LambdaVM.RegChain.lawful_bridge
#print axioms LambdaVM.CPU.slot1_lawful
#print axioms LambdaVM.CPU.slot2_lawful
#print axioms LambdaVM.CPU.slotD_lawful
#print axioms LambdaVM.CPU.pc_lawful
#print axioms LambdaVM.RegChain.read_sees_last_write
#print axioms LambdaVM.CPU.reg_tokens
#print axioms LambdaVM.CPU.regAccesses_lawful
#print axioms LambdaVM.HALT.reg_tokens
#print axioms LambdaVM.HALT.bridge_lawful
#print axioms LambdaVM.REGISTER.reg_tokens
#print axioms LambdaVM.MEMW_R.reg_tokens
#print axioms LambdaVM.MEMW_R.access_lawful
#print axioms LambdaVM.RegChain.Sorted.flatMap
#print axioms LambdaVM.RegChain.Sorted.read_sees_last_write
#print axioms LambdaVM.Ensembles.RegFile.witness_read_sees_last_write
#print axioms LambdaVM.Ensembles.RegFile.registerCircuit
#print axioms LambdaVM.Ensembles.RegFile.haltCircuit
#print axioms LambdaVM.Ensembles.RegFile.register_sorted
#print axioms LambdaVM.Ensembles.RegFile.cpu_sorted
#print axioms LambdaVM.Ensembles.RegFile.memwR_sorted
#print axioms LambdaVM.Ensembles.RegFile.halt_sorted
#print axioms LambdaVM.Ensembles.RegFile.read_sees_last_write
#print axioms LambdaVM.Ensembles.RegFile.ensemble
#print axioms LambdaVM.Ensembles.RegFile.ensemble_onlyUsers
#print axioms LambdaVM.CPU.reg_requirements
#print axioms LambdaVM.CPU.flag_requirements
#print axioms LambdaVM.CPU.branch_requirement_or_guarantee
#print axioms LambdaVM.Ensembles.Machine.ensemble
#print axioms LambdaVM.Ensembles.Machine.tableSoundness
#print axioms LambdaVM.Ensembles.Machine.cpu_rows_correct
#print axioms LambdaVM.Ensembles.Machine.read_sees_last_write

-- The word memory: the six CPU load and store tables and MEMW_W.
#print axioms LambdaVM.MEM_LOAD8.circuit
#print axioms LambdaVM.MEM_STORE8.circuit
#print axioms LambdaVM.MEM_LOADW.circuit
#print axioms LambdaVM.MEMW_W.circuit
#print axioms LambdaVM.MemWord.stepsForward
#print axioms LambdaVM.MEM_STOREW.circuit
#print axioms LambdaVM.MEM_LOAD2W.circuit
#print axioms LambdaVM.MEM_STORE2W.circuit
#print axioms LambdaVM.MemWord.next_key
-- The page tables: a program page, a private-input block and a zero block.
#print axioms LambdaVM.PAGE_W.circuit
#print axioms LambdaVM.PAGE_W.privateCircuit
#print axioms LambdaVM.PAGE_W.zeroCircuit
#print axioms LambdaVM.PAGE_W.key_ok
-- The memory in the machine ensemble.
#print axioms LambdaVM.Ensembles.MemoryParts.Access.memStage
#print axioms LambdaVM.Ensembles.MemoryParts.store2W_access
#print axioms LambdaVM.Ensembles.Machine.access_staged
#print axioms LambdaVM.Ensembles.Machine.pages_staged
#print axioms LambdaVM.Ensembles.Machine.rows_correct
-- A memory read sees the last write.
#print axioms LambdaVM.MemChain.Sorted.read_sees_last_write
#print axioms LambdaVM.MemChain.checkAccesses_lawful
#print axioms LambdaVM.MEM_LOAD8.mem_tokens
#print axioms LambdaVM.MEM_STORE8.mem_tokens
#print axioms LambdaVM.MEM_LOADW.mem_tokens
#print axioms LambdaVM.MEM_STOREW.mem_tokens
#print axioms LambdaVM.MEM_LOAD2W.mem_tokens
#print axioms LambdaVM.MEM_STORE2W.mem_tokens
#print axioms LambdaVM.MEMW_W.mem_tokens
#print axioms LambdaVM.PAGE_W.mem_tokens
#print axioms LambdaVM.PAGE_W.private_mem_tokens
#print axioms LambdaVM.PAGE_W.zero_mem_tokens
#print axioms LambdaVM.Ensembles.MemFile.read_sees_last_write
#print axioms LambdaVM.Ensembles.Machine.onlyMemUsers
#print axioms LambdaVM.Ensembles.Machine.memory_read_sees_last_write
-- CPU32 in the machine ensemble.
#print axioms LambdaVM.Ensembles.Cpu32Parts.signed_isBool
#print axioms LambdaVM.Ensembles.Cpu32Parts.requirements
#print axioms LambdaVM.Ensembles.Machine.cpu32_staged
#print axioms LambdaVM.Ensembles.Machine.cpu32_rows_correct
