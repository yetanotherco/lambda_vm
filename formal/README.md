# Lambda VM formal model (Clean / Lean 4)

Lean 4 project that models the Lambda VM arithmetization in
[Clean](https://github.com/Verified-zkEVM/clean) and proves it against `spec/`.

What it covers: the AIR tables, the LogUp buses (Clean "channels"), the
semantic specification of each table, and some of the verifier's checks (see
`LambdaVM/Verifier/`, which includes the sumcheck, the zerocheck and GKR in
their plain form). What it does not cover: the batched forms the block
verifier runs, WHIR, Fiat-Shamir, the executor, GPU code.

## Layout

- `LambdaVM/Field.lean` — Goldilocks as the base field (`F p`), with the size
  facts Clean's gadgets ask for. Primality comes from CompPoly's Pratt certificate.
- `LambdaVM/Templates/` — every constraint template the vendored spec declares,
  as helpers the chips call (`isBit`, `isByte`, `areBytes`, `add`, `sub`, `sign`,
  `neg`), each with a `FormalAssertion` whose `Spec` is the template's meaning
  taken from `spec/src/*.toml`: `IsBit.circuit`, `IsByteCheck.circuit`,
  `AreBytesCheck.circuit`, `Add.circuit`, `SignCheck.circuit`, `NegCheck.circuit`.
  The `kind` of a component lives in `spec/src/signatures.toml`, not in its own
  file, and six tags carry `kind = "template"` there: `IS_BIT`, `IS_BYTE`, `ADD`,
  `SUB`, `NEG` and `SIGN`. A newer spec than the one under `spec/` declares three
  more, `REG`, `REGW` and `IS_WHH`, which cannot be modelled until their
  dependencies are: `REG` and `REGW` read `MEMW`, and `IS_WHH` reads `IS_WH`.
  The chips call `isBit`, `add` and `sub`; no chip calls `isByte` or `areBytes`
  yet (SHIFT pulls `ARE_BYTES` directly). `sign` has its first caller in MUL;
  `neg` has its only one in DVRM, which calls it twice, for the absolute values
  of the remainder and the divisor. `shift` reads `MSB16` directly rather than
  through `SIGN`, which is what `shift.toml` asks for.
- `LambdaVM/AluOp.lean` — the `alu_op` descriptors of `types.rs`, one enumeration
  for the `opsel` of BYTE_ALU and the low bits of the ALU flag byte.
- `LambdaVM/Mu.lean` — the bound every counted pull uses, one constant for the
  model rather than one per chip, because `Channel.counted N` is a different
  channel for each `N`. Its value is twice `u8::MAX`, the largest multiplicity a
  chip adds up: MUL's `μ_lo + μ_hi` and DVRM's `μ_q + μ_r`.
- `LambdaVM/StaticLookup.lean` — `StaticLookupChannel`: a table the verifier
  knows, given as a list of rows, with `guarantees_iff` relating the list to the
  semantic reading of a row, and `toChannel` for the components that read it.
  Clean main replaced its own `StaticLookupChannel` by `Air.Flat.Lookup`, whose
  rows are witness programs of the row index, so the structure lives here.
- `LambdaVM/Buses/` — the buses that are not static tables. `Alu.lean` is the
  unified ALU bus: message layout as in `BusId::Alu` and one `Guarantees` clause
  per `opsel` (AND, OR and XOR for BYTEWISE, then LT, EQ, SHIFT, MUL and
  DIVREM), which is now every value `alu_op` takes in `types.rs`. Each clause
  takes as hypotheses the `IS_WORD` assumptions of its chip's spec (BYTEWISE:
  none; LT: the low words; EQ: all four words; SHIFT, MUL and DIVREM: none). The
  flag byte is read as a natural, and no two clauses share a flag value.
  `Guarantees.of_lt`, `of_mul` and the rest build `Guarantees` from one clause
  and refute the other clauses once: a pusher uses them in soundness, and a
  puller in completeness, where Clean asks the honest prover to show that every
  message it pulls is true. A puller reads one clause back with `Guarantees.lt`,
  `Guarantees.mul` and the rest, so no chip depends on the position of a clause
  in the conjunction.
- `LambdaVM/Tables/` — one file per chip. `Bitwise.lean` transcribes the
  precomputed row function of `prover/src/tables/bitwise.rs` and defines each bus
  the table serves as a `StaticLookupChannel` (read through `toChannel`), with
  the semantic `Guarantees` proven equivalent to table membership. `Lt.lean` is
  the LT chip: the row circuit has the constraints and interactions of `lt.rs`
  (in the spec's order), `core` is the
  arithmetic argument of `spec/src/lt.toml` on naturals, `Honest` is the row
  `generate_lt_trace` produces, `RowSpec` is what an active row establishes, and
  the `GeneralFormalCircuit` proves that a row that pulls its range checks
  satisfies `RowSpec` and pushes a correct ALU result (soundness) and that an
  honest row satisfies everything (completeness), for byte multiplicities
  `μ ∈ [0, 255]`, deduplicated rows included. `Eq.lean` is the EQ chip in the
  same shape: the `sub` template, four IS_HALF pulls, a ZERO pull on the sum of
  the halves, `res = eq xor invert`; its `μ` is a bit, as in the spec and `eq.rs`. Completeness covers
  the honest row and the all-zero padding row.

- `LambdaVM/Ensembles/` — tables wired together through their channels.
  `EqLookup.lean` is the first one: `pushStatic` is the provider side of any
  static lookup channel (its row is the vector of multiplicities, the role of
  the `μ` columns of BITWISE), `countedPushStatic` the same on the counted
  channel, which is the one `eqLookup` uses, and `eqLookup` chains the IS_HALF provider, the
  ZERO provider and the EQ chip in dependency order. `eq_rows_correct` states
  that, for any witness whose constraints hold and whose channels balance,
  every EQ row with `μ = 1` and range-checked operands carries the equality
  bit. The ensemble has no ALU consumer yet (the CPU is not modelled), so
  balance on the ALU channel forces `μ = 0` on every EQ row and the theorem is
  trivially true. That IS_HALF → ZERO → EQ compose is shown by `eqLookup`
  itself, which only type-checks as a `SoundEnsemble` because every channel is
  finished before the tables that pull from it; the theorem says something
  about active rows once a component pulls from ALU. `LtStaged.lean` is the
  counted-pulls ensemble, and `DvrmStaged.lean` the one that orders a single
  bus by class of message (both below).
- `LambdaVM/Verifier/` — checks of `verify_block_whir` (`prover/src/block_whir/verifier.rs`)
  against the Clean model, with WHIR and hashes taken as given and
  challenges drawn uniformly from the extension field `K`. `LogUp.lean`: if the
  buses do not balance, the fraction-sum check passes for at most `(n·L + n)·|K|`
  of the `|K|²` challenge pairs; if they do, it passes at every pair with no
  zero denominator. `Witness.lean`: the same
  for a Clean witness, its balance being `witness.Balanced Balance.logUp`.
  `Statement.lean`: the table-count and height checks give `InteractionsFit`,
  also for counted pulls (`Balance.logUpUpTo N`), from a per-table bound.
  `Commit.lean`, `CommitWitness.lean`: the check against the public output
  (`compute_commit_bus_offset`, any start index) is a LogUp check; in a balanced
  witness the tables send exactly the published bytes. `Fixed.lean`: multilinear
  Schwartz-Zippel, so a committed fixed column that differs from the verifier's
  passes its check with probability at most `n/|K|`. `EqExample.lean`: an
  integration test on the EQ ensemble. `Sumcheck.lean`: a false sum is accepted
  with probability at most `n·d/|K|`. `Zerocheck.lean`: a table that breaks one
  of its component's constraints on some row passes the zerocheck with
  probability at most `(m + n + n·(d+1))/|K|`. `Gkr.lean`: the root of a
  fraction tree is the sum of its leaves, a wrong root is accepted with
  probability at most `Σ_{k<n} (3k+2)/|K| = n·(3n+1)/(2·|K|)`, and the check on
  the true roots is the LogUp check on the leaves of `Witness.lean`, or the
  COMMIT check of `Commit.lean` for the global trees. Each of the three also proves
  completeness: the honest prover is always accepted. These three model the plain
  protocols (`crypto/multilinear/src/{sumcheck,zerocheck,gkr}.rs`), not the
  batched ones of the block verifier (lockstep GKR, one constraint sumcheck
  per group).
- `LambdaVM/Tables/ShiftCore.lean` and `Shift.lean` — the SHIFT chip. `ShiftCore`
  is the two-phase shift argument of `spec/src/shift.toml` on naturals (HWSL
  per limb, then whole limbs, left and right, logical and arithmetic), ending in
  `ShiftCore.main`, which takes exactly the facts the row gives (decoded
  `bit_shift`, one-hot `limb_shift`, sign bit, HWSL outputs or their `zbs`
  overrides) and concludes `shiftResult`. `Shift.lean` mirrors the 22 constraints
  and 17 interactions of `shift.rs` and proves soundness and completeness, the
  latter for both the honest active row and the padding row.
- `LambdaVM/Tables/BytewiseCore.lean` and `Bytewise.lean` — the BYTEWISE chip:
  `AND`, `OR` and `XOR` of two 64-bit operands, looked up one byte triple at a
  time in `BYTE_ALU` with a common `op` and pushed on the `ALU` bus with the
  operands re-limbed to `DWordWL`. `BytewiseCore` is the arithmetic on naturals,
  the way `ShiftCore` is for SHIFT, and `BytewiseCore.compose` is the part
  behind the re-limbing: an operation that acts on each bit independently
  commutes with reading bytes as a little-endian number, so the eight byte
  results assemble into the operation on the whole values. `op` is never
  constrained — `BYTE_ALU` only has rows for the three operations, so the lookup
  is the range check — and the operand bytes are not assumed either, since that
  same guarantee supplies them, which is why soundness needs no assumption at
  all. `IS_BYTE[μ]` is a constraint of the chip, which is what makes the eight
  pulls counted pulls of multiplicity at most 255.
- `LambdaVM/Tables/MulCore.lean` and `Mul.lean` — the MUL chip, the 128-bit
  product of two 64-bit operands, each read as signed or unsigned by its own
  flag, so one chip serves `MUL`, `MULH`, `MULHU` and `MULHSU`. `MulCore` is the
  arithmetic on naturals, the way `ShiftCore` is for SHIFT: the schoolbook
  convolution of the two operands over sixteen 16-bit halves after sign
  extension, with the terms at or above `2^128` named rather than left implicit,
  the `2^51` bound on each `raw_product` limb, and both directions of the
  four-step carry chain. `Mul.lean` is the translation between a row and those
  statements. The two `SIGN` templates give the sign bits that make the upper
  four halves two's complement; the row pushes two `ALU` messages for one
  product, `high = 0` for `lo` and `high = 1` for `hi`, and every range check
  fires with `μ_lo + μ_hi`, which is what sets the model's counted-pull bound.
- `LambdaVM/Tables/DvrmCore.lean` and `Dvrm.lean` — the DVRM chip, truncated
  division of two 64-bit operands, both read signed or unsigned by one flag, so
  one chip serves `DIV`, `DIVU`, `REM` and `REMU`. The chip never divides: it
  witnesses the quotient and the remainder and checks them. `DvrmCore` is the
  arithmetic on naturals, the way `MulCore` is for MUL, and `tdiv_unique`, the
  uniqueness of truncated division, is its core; `dvrm_core` and `honest_nat`
  are the two directions the chip consumes. `Dvrm.lean` is the translation
  between a row and those statements: `d · q = n − r` through two `ALU` messages
  with `opsel = MUL`, `|r| < |d|` through one with `opsel = LT`, two `NEG`
  templates for the absolute values, the rule that a nonzero remainder carries
  the sign of the numerator, and division by zero forcing `q` to `2^64 − 1`. The
  signed overflow `−2^63 / −1` needs no case of its own, since `Int.tdiv`
  already wraps. `ProverAssumptions` is `Honest r ∨ Padding r`, as in SHIFT:
  `dvrm.rs` builds its trace from `zeroed_fe_vec`, so a padding row is all zero,
  and an all-zero row is not honest, since an honest row with `d = 0` carries
  `div_by_zero = 1` and `q = 2^64 − 1`. The row groups its four-half operands
  rather than holding 34 flat fields, because `deriving ProvableStruct` does not
  reach that many components; the flattened order is unchanged, so it is still
  the column order of `dvrm.rs`.

- `LambdaVM/Tables/KeccakRc.lean` — the KECCAK_RC table, which is a static
  lookup channel and not a chip: all 32 rows `keccak_rc.rs` commits, each as the
  round index and the eight little-endian bytes `generate_row` writes — the 24
  Keccak-f[1600] round constants, then eight padding rows with a zero constant.
  The padding is part of the table because it answers through the same
  unconstrained `μ` column as a real row: an honest trace leaves it at zero, but
  nothing forces that. Like `ARE_BYTES` it has no constraints of its own, so
  there is no `RowSpec` and no soundness theorem; its content is
  `guarantees_iff`, and `Guarantees` gives `round < 32` and the bytes of
  `rcOf round`, which is zero past the last round. It is in `modelChannels` now,
  with KECCAK_ROUND as its puller; `MSB8` is the one static table still outside,
  for want of one.

- `LambdaVM/Buses/Branch.lean` and `Tables/Branch.lean` — the BRANCH chip, the
  jump-target table. `BRANCH[next_pc; pc, offset, register, JALR]` is the second
  bus here that is not a static table: one `Guarantees` clause, premised on the
  three operands being words — which is the caller's job — and concluding that
  `JALR` is a bit, which the chip checks itself. `Branch.lean` mirrors the five
  constraints and six interactions of `branch.rs` over 14 columns. The chip adds
  one base to the offset, written **twice**, once per base, each guarded by the
  selector, with virtual carries; the repacked sum `next_pc_unmasked` is virtual
  too. The low bit is cleared by a `BYTE_ALU[AND, unmasked_low_byte, 254]`
  lookup, so `next_pc_low[0]` has no constraint of its own: both its value and
  its byte-ness come from that guarantee. No `BranchCore.lean`: the arithmetic
  is two carries and a bit-clear, smaller than LT's. The asymmetry that holds
  the chip up is that `ARE_BYTES[μ, next_pc_low[1]]` fires with multiplicity `1`
  on every row while `BYTE_ALU` and the three `IS_HALF` fire with `μ`, so the
  other five columns are bounded only once `μ ≠ 0`.

- `LambdaVM/Tables/LocalBytes.lean` — the LOCAL_BYTES table, a static lookup
  channel and not a chip: `2^16` rows, four preprocessed columns (`X`, `Y`,
  `X ∧ Y`, `X ⊕ Y`) and no constraints at all, which is what `table_airs.rs`
  says by building it with `EmptyConstraints`. It is BITWISE's byte half with
  two differences a caller feels: `LOCAL_BYTE_ALU` serves `AND` and `XOR` only,
  where `BYTE_ALU` serves three operations, and there is no shift amount, so the
  table is `2^16` rows against BITWISE's `2^20`.
  It exists for a reason about the proof system rather than about bytes: a
  lookup on a **local** bus is argued under its own group's challenges, and only
  LOCAL_BYTES receives those buses, so a sender's group placement decides
  whether its send can balance. None of that is visible in the AIR, so the model
  states none of it; what it states is the table. KECCAK_ROUND is its only
  sender today.
- `LambdaVM/Tables/KeccakRoundCore.lean`, `Buses/Keccak.lean` and
  `Tables/KeccakRound.lean` — the KECCAK_ROUND chip, one Keccak-f[1600] round per
  row: **1,480 columns, 141 constraints and 1,011 bus interactions**, an order of
  magnitude past DVRM, which has 35. The `Core` is the arithmetic on naturals,
  and its central result is that the chip's two-step ρ — `hwsl` by the
  nibble `rnc`, then π reading bytes a halfword offset `rbc` away — is
  `rotl64 _ (16·rbc + rnc)`, which `rho_split` makes `KECCAK_RHO[x][y]`, the
  rotation the reference asks for (`rotl64_eq_recombine_shifted`; on lanes,
  `rho_two_steps`). It gets there through bit indices rather than arithmetic:
  `rotl64`'s definition multiplies by `2^s` before reducing, and `omega` loses
  the `% 2^64` of a product the size of `2^95`, while on bit indices a rotation
  is a cyclic shift and composing two is adding them (`testBit_rotl64`,
  `rotl64_comp`). `ofBytes_recombine` carries that from halfwords down to the
  byte columns the chip actually commits.
  `KECCAK[key, j, state[200]]` is the first bus here that is **not a lookup**:
  no output, no table, and both of its users push and pull. Its `Guarantees` is
  `True`, deliberately — balance is the whole content, and what one round
  establishes belongs to the chip's `RowSpec`. Its wire order is the **transpose**
  of the column order (`8·(5x + y) + b` against `8·(x + 5y) + b`), which the
  differential check would catch at 160 of the 200 positions — they agree
  exactly when `x = y`, which `statePos_eq_stateCol_iff` proves.
  The model is `KeccakRndForm::LeanLocal`, the form the block format runs by
  default (`BlockFormat::DEFAULT`, what `cli prove` proves):
  `block_whir::format` sets `B3_BASE_LOCAL_DEFAULT = true`, so
  `B3_BASE_KECCAK_RND` is `LeanLocal`. `Full` is the type's `#[default]` and is
  still what the whole-run builder uses.
  The three forms differ in the interaction list alone —
  `KeccakRndConstraints::eval` does not take the form — so the 141 constraints,
  and everything proven about them, are the chip's whatever the form.
  `LeanLocal` is `Lean` with each `AreBytes` send moved to `LOCAL_ARE_BYTES` and
  each `ByteAlu` send to `LOCAL_BYTE_ALU`, and `Lean` is `Full` without the
  twenty `ARE_BYTES` checks on `Cxz_left`.
  Those twenty are not lost. `KeccakRoundCore.cxzLeft_byte_of_theta` derives the
  same bound from what the `D` lookups already carry: an odd `Cxz_left` byte
  *is* a `D` operand, so it is a byte outright; an even one is a `D` operand
  less a carry, which leaves `-1` as the only non-byte it could be, and the
  θ shift identity rules that out by parity, since `in·2` is even and `-1`
  would make the halfword it equals odd. That is the argument
  `keccak_rnd.rs:819` gives for dropping the sends, and soundness now runs
  through it rather than citing it.
  **Both directions are proven.** Soundness: a row meeting the 141 constraints
  with its 1,010 pulls answered takes, when active, the state it pushes to the
  state it pulls by one round of Keccak-f[1600].
  Completeness: an honest row meets the constraints and every pull it makes is
  legal. The Keccak arithmetic is written once, in `rowSpec_of_honest`:
  soundness derives `Honest` from the lookups and applies it, completeness
  assumes `Honest` and owes the constraints instead, so what the two proofs
  share is that structure and not the lemma. Two facts the chip relies on and nothing had stated
  fall out of that: a `rotated_Cxz` byte stays a byte because its halfword is
  `2·H mod 2^16`, hence even, so the carry cannot push 255 to 256
  (`rotatedCVal_lt`, the ℕ twin of `cxzLeft_byte_of_theta`); and a `pi` byte
  stays a byte because its two sources sit a halfword apart and their bits never
  collide inside one (`piVal_lt`). Without them χ's lookups would carry operands
  `BYTE_ALU` has no row for.
- `LambdaVM/Tables/DecodeCore.lean` and `Tables/Decode.lean` — the DECODE table,
  which like KECCAK_RC is a static lookup channel and not a chip: `decode.rs`
  emits no constraint and one interaction, and its five value columns are
  preprocessed from the committed program. So there is no `circuit` here either,
  and soundness over zero constraints would say nothing. What the model does say
  is where the content is. `DecodeCore.pack` is `packed_decode`: ten flag bits at
  positions 0..9 and six bytes at `10 + 8·i`, the layout
  `ShrunkDecode::pack` in `types.rs` fixes — not the field order of the prose
  list in `decode.toml`. `ShrunkDecode::pack` folds its shifted fields with `|`
  and this with `+`, which agree only because no field reaches into another's
  bits — not assumed, but what `unpackFlag_pack` and `unpackByte_pack` say.
  `pack_inj` proves that packing is unambiguous, which is what lets CPU and
  CPU32 unpack it with constraints and pin an instruction;
  `unpack_of_guarantees`, `bounds_of_guarantees` and `same_pc` are the interface
  they take. The table is a `Program` parameter, not a constant, since it *is*
  the program; binding it to an ELF is the verifier's job, outside the AIR, and
  the file says so. `Program`'s two hypotheses, `wellFormed` and `pcFunctional`,
  are checked on the prover's table by `lean_diff_decode_program`, and
  `pcFunctional` holds only because no instruction sits at the padding's
  `pc = 1`: `generate_decode_trace` does not check that, and the ELF's word
  alignment is what keeps it true. `packed` is the one value in the whole model that passes `2^40`: it packs
  58 bits, so it needs the bound against `p` itself rather than the `2^40` helper
  every other limb uses. `decode.toml` is identical in all three spec revisions;
  PR #1049 rewrites `cpu.toml` and `cpu32.toml`, the consumers, instead.

- `LambdaVM/Buses/Reg.lean` and `Tables/Register.lean` — the REGISTER chip,
  one row a register (`x0`-`x31`, `x254` the commit index, `x255` the PC),
  padded from 34 rows to 64. Six of its seven columns are preprocessed and
  `create_register_air` builds it with `EmptyConstraints`, so like DECODE it has
  no `circuit`: soundness over an empty constraint set would say nothing. Its
  content is the three `REG` interactions — push `(reg, 1, init)`, pull
  `(reg, final_pc_ts, fini)` on `is_pc` and `(reg, T, fini)` on `1 − is_pc` —
  which open and close the register chain, and `lean_diff_register` pins them.
  `REG` is the second non-lookup bus here after `KECCAK`: no table, no output,
  all four of its users pushing and pulling, so its `Guarantees` is `True` for
  the reason `Buses/Keccak.lean` gives. What the model proves about the table is
  that `registerOfRow` and `registerBaseAddress` are injective on its own rows —
  so each register has one initial and one final token in the table — and that
  every register word sits below 512. `traceRow` is what `generate_trace` writes,
  checked cell by cell by `lean_diff_register`, and
  it is where the four `precomputed = true` entries of `register.toml` land:
  `is_pc` being a `Bit` and `reg` a `Byte` are facts about the preprocessed
  columns and **not** about the AIR, which has no constraint at all, so the two
  multiplicities `is_pc` and `1 − is_pc` are complementary by construction.
  `padding_cancels` is what makes the padding sound: past the 34 registers the
  row pushes the very token it pulls, so it adds nothing to the `REG` balance —
  `register.rs:177` says so in prose, and here it is proven whole: `is_pc` is
  zero there, so push and `T` pull both count once, and the two messages are
  equal. Note `NUM_REGISTER_ADDRESSES` is `34 · 2 = 68`,
  the *count* of addresses rather than their span: `x0`-`x31` take 0-63 and
  `x254`, `x255` take 508-511, with a gap between, so a reader who takes that
  constant for a bound gets the wrong answer. Nothing in the AIR binds `init` or
  `fini`; the verifier checks the preprocessed columns against the program
  (`check_preprocessed`), outside anything modelled here. **`register.toml`
  exists only in PR #1049**: the vendored copy has `memw_register.toml` and
  `spec/main` has `reg_read.toml` and `reg_write.toml`, both of an architecture
  the prover no longer has, so here the PR is not the newest revision but the
  only one.

- `LambdaVM/Buses/Memw.lean` and `Tables/MemwR.lean` — MEMW_R, the residual
  register table (`prover/src/tables/register_residual.rs`): the chip that does
  what a CPU row cannot. It is the **only** receiver of `MEMW`, a bus eleven
  modules build a send on, `cpu32` among them,
  so it is what gives that bus an answerer. Its rows are register writes from
  outside the CPU and *keep-alives*, which advance a register's clock without
  changing its value when the CPU's step range is too small to span the gap. A
  keep-alive has no `MEMW` requester at all — the prover adds the row itself —
  so nothing outside says what the new value should be, and `MU_KEEP · (OLDᵢ −
  VALᵢ) = 0` is what stops it from being a write in disguise. `step_bounds` is
  the other half: with both step limbs halfwords, a row moves the clock forward
  by between 1 and 2³², so it cannot run a register backwards and replay a token
  already consumed. `MEMW` carries **two shapes under one tag** —
  `signatures.toml` declares it twice, once with an eight-word output and once
  without, as it also does for `MEM_WORD_MSG`, the only two repeated tags among
  its 42 entries — because a write states what it stores and a read has to be
  told what was there. The two never cancel against each other in logUp, not
  because of their lengths (the fingerprint has no length term) but because
  element 8 is a constant that differs: `1` on a read, `0` on a write. So the
  two live on one `BusId` as independent balances, and the model carries two
  channels: the read is named `MEMW_READ` and the write `MEMW`, because an
  ensemble holds one channel per name, and `lean_diff` maps both to
  `BusId::Memw`. Note also
  that the read's wire order is `output ++ input`, not the other way round. The
  `circuit` carries both obligations. **Soundness** turns the six equations and
  the two `IS_HALF` pulls into `RowSpec`. On every row, padding included, at most
  one of the three relations is selected and a keep-alive produces the value it
  consumed; on an active row, the token it consumes also sits strictly before
  the one it produces and no further back than 2³².
  **Completeness** owes the equations back from an honest row. `IS_HALF`
  bounds the step, and `REG` says the token consumed holds two words, which a
  keep-alive hands on; off a keep-alive the value is the requester's, and that
  it is two words is assumed of the row (`RequestIsWords`), the requesters not
  being modelled. `MEMW` is a balance-only bus. What the proofs do **not** cover is
  `MAX_ROWS_TOTAL`, **a verifier constant rather than a constraint**:
  `timestamps_do_not_wrap` states it as an implication so a reader sees exactly
  what has to hold outside the circuit — the AIR has no column counting rows.
  `equations_independent_of_reg` proves what is usually only asserted: nothing
  here bounds the register index, which `memw_r.toml` types a `Byte` but
  declares `auxiliary` rather than `precomputed`, unlike REGISTER's. What keeps
  a row from naming a register no REGISTER row opened is the `REG` balance. Like
  `register.toml`, **`memw_r.toml` exists only in PR #1049**; the vendored spec
  and `spec/main` describe an architecture the prover no longer has.
- `LambdaVM/Tables/Cpu.lean`, with `Buses/Cpu32.lean`, `Buses/MemoryOp.lean`
  and `Buses/Ecall.lean` — the CPU row of `cpu.rs`: 42 columns, the 41
  constraints of `constraints/cpu.rs`, 24 interactions, sound and complete.
  `RowSpec` says the row runs the program's instruction at its `pc`
  (`fetched`, from `DECODE` and `DecodeCore.pack_inj`), what `arg2` is, that
  `ADD`/`SUB` are the sum and difference modulo `2^64`, that an `ALU` row
  carries `Alu.Guarantees`, that a jump's link is `pc + length`, that
  `branch_cond` is a bit, and what `next_pc` is on both sides of it. The row
  assumes nothing. That the values it reads are words comes from `REG`, whose
  guarantee is that a token's value is two words on every register but the
  `pc`'s; the row owes the same of what it writes, which is checked halves or
  `MEMORY`'s answer. Slot 1 reads the `pc` on `AUIPC` and `JAL`, and there the
  range of `rv1` is a fact about the chain, so `ADD`/`SUB` take it as a
  premise. Two hypotheses on the program stand in for the decoder, which is
  not modelled (`Shape`): a branch entry is a jump or compares through
  `EQ`/`LT`, without which `branch_cond` is only a halfword, and a
  conditional branch writes no register and reads no `pc`. `MEMORY` grants
  that its answer is two words and nothing else, `CPU32` and `ECALL` nothing,
  until their tables are modelled, so the row says nothing of a loaded value,
  a `*W` result or a call.
- `LambdaVM/Buses/TokenChain.lean` and `Buses/RegChain.lean` — what balance on
  `REG` means. `TokenChain` is pure counting, with no circuit: if the tokens
  produced are the tokens consumed, every access stays on its register and
  moves a clock forward, and each register has one initial token, then
  **the token an access consumes is the latest produced before it**
  (`consumes_latest`), and a register's final token is its last
  (`final_latest`). So a read returns the last write. `RegChain` instantiates
  the register and the clock for `REG` messages; the clock is the timestamp
  with the sentinel `pc` counted later, because HALT consumes and produces at
  one timestamp. `lawful_of_step` and `lawful_bridge` are what a chip owes, and
  `CPU.slot1_lawful`, `slot2_lawful`, `slotD_lawful` and `pc_lawful` pay it for
  a CPU row. `RegChain.read_sees_last_write` starts from Clean's
  `BalancedInteractions` instead of a permutation: on a bus whose
  multiplicities are bits the two are the same (`perm_of_balanced`). What it
  still asks for is the bus's interactions sorted into initial tokens,
  accesses and final tokens, and each of the four tables on the bus says what
  its rows contribute: `CPU.reg_tokens`, `HALT.reg_tokens`, and
  `REGISTER.reg_tokens` and `MEMW_R.reg_tokens` in `Ensembles/RegTokens.lean`,
  with `CPU.regAccesses_lawful`, `HALT.bridge_lawful` and
  `MEMW_R.access_lawful`.
- `LambdaVM/Ensembles/RegFile.lean` — the four tables on `REG` put together.
  `read_sees_last_write`: in a proof whose rows meet their specs and whose
  `REG` bus balances, every access consumes the latest token produced on its
  register before it. It holds in any ensemble with no other table on `REG`,
  so a larger one reuses it as is. A row's tokens are sorted into initial
  tokens, accesses, final tokens and *loops* (tokens a row both produces and
  consumes: REGISTER's padding, and a HALT row fed the sentinel), so nothing
  is asked of `next_pc`. Assumed: produced timestamps are below `2^61` (CPU's
  are a preprocessed column; MEMW_R's and HALT's are tied to it by `MEMW` and
  `ECALL`, which have no table yet), and REGISTER's initial tokens are one a
  register (its register column is preprocessed). `ensemble` holds the
  four tables.
- `LambdaVM/Tables/CpuRow.lean` and `Ensembles/Machine.lean` — the machine:
  CPU in one ensemble with the static providers (`DECODE`'s among
  them), the seven chips (LT, EQ, SHIFT, BYTEWISE, MUL, DVRM, BRANCH),
  REGISTER, MEMW_R, HALT, and the memory: the six load and store tables,
  MEMW_W and a list of page tables. `tableSoundness` holds, so
  `cpu_rows_correct`: in a proof whose constraints hold and whose buses
  balance, **every CPU row meets `CPU.RowSpec`**, with no register value
  assumed. `REG` is finished one timestamp at a time: a row that reads a
  register receives on `REG` and owes on it, and what it owes at a timestamp
  follows from the guarantee of the token it consumed at an earlier one, which
  a whole-channel order cannot say and a split into finitely many named
  classes cannot either. `BRANCH` finishes last, since `branch_cond` is a bit
  only once `ALU` has compared two values `REG` says are words; the stage
  never needs that, because a pull that is not a count is granted nothing.
  `CpuRow.lean` holds the row's requirements one at a time, each from the
  constraints and the guarantees it needs, which is what the finishing order
  consumes. `read_sees_last_write` is `RegFile`'s, read at this ensemble.
  What the witness is assumed to satisfy is what the AIR does not check:
  CPU's timestamps and REGISTER's columns are preprocessed, and of MEMW_R that
  the values its requesters send are words and that a row's step does not
  wrap the field. CPU32 is in the ensemble too (`Ensembles/Cpu32Parts.lean`),
  so a `*W` instruction a CPU row hands over is run by a CPU32 row that meets
  `CPU32.RowSpec` (`cpu32_rows_correct`). Its bus has no guarantee, so a row
  owes only bit multiplicities, which its constraints give; the two source
  signs are looked up at `signed`, a bit only once `BYTE_ALU` has answered. Of
  `ECALL` only the exit call is answered.
- `LambdaVM/Ensembles/MemoryParts.lean` — the memory in the machine.
  `MEM_WORD` is finished one timestamp at a time, as `REG` is, and before
  `MEMORY`: an aligned 8-byte load answers with the word of the token it
  consumed, which is two 32-bit halves only because that token was vouched
  for. `Access` is what the order needs of a table that consumes and produces
  tokens, and each of the seven meets it: a pull's requirement follows from
  the constraints alone, the token it produces is at the row's timestamp, and
  the ones it consumes are below. `Machine.rows_correct` reads the result per
  component, so **every load, store and page row of a proof meets its spec**,
  and a CPU row's `MEMORY` answer is one of them. Assumed of the witness: that
  an access's consumed timestamp is below the produced one on naturals
  (`NoWrap`; the AIR bounds a row's step and the verifier the rows), that
  MEMW_W's requesters send words, and the page tables' preprocessed columns.
  The page tables are a list with names of their own (`PagesNamed`).
- `LambdaVM/Buses/MemChain.lean` and `Ensembles/MemFile.lean` — what balance on
  `MEM_WORD` means: **a memory read sees the last write**. `MemChain` is
  `RegChain` for word tokens: the register is the address, the clock the
  timestamp. `MemFile` gives each table's row its tokens (a page row mints one
  and consumes the last, an access row makes one access a `MemWord.check`, two
  when it spans two words), shows they sort the row's interactions, and applies
  `TokenChain.consumes_latest`. `Machine.memory_read_sees_last_write` is that
  at the machine ensemble: no token produced at an address lies strictly
  between the one an access consumes and the one it produces. Assumed: `NoWrap`
  again, and one initial token an address, which is the verifier's check that
  the page tables' offsets are distinct and the tables do not overlap.
- `LambdaVM/Tables/Halt.lean` — HALT's one row: 4 columns, no constraints, 34
  interactions, so there is nothing to prove of a row. It is here for the
  differential check and for the `pc` bridge the chain needs.
- `LambdaVM/Buses/MemWord.lean` and `Buses/MemWordMsg.lean` — the word memory's
  two buses. `MEM_WORD` carries one aligned 8-byte word as a timestamped token
  `(address_lo, address_hi, timestamp, lo, hi)`; its guarantee is that the key
  is an aligned address and the word is two 32-bit halves. `MEM_WORD_MSG`
  carries a chip's request to MEMW_W in two shapes under one bus id, so the
  access is a second channel, `MEM_WORD_ACCESS`.
- `LambdaVM/Tables/MemLoad8.lean`, `MemStore8.lean`, `MemLoadW.lean`,
  `MemStoreW.lean`, `MemLoad2W.lean`, `MemStore2W.lean` — the CPU's six load and
  store tables, the receivers of `MEMORY`, each sound and complete. An access
  consumes the word's token and produces one at the dispatch's timestamp, a
  step in `[1, 2^32]` later. The partial-word tables split the word into
  checked bytes and pick with a one-hot offset: `MEM_LOADW.Loads` says the
  result is the bytes from the offset and then the sign extension,
  `MEM_STOREW.Stores` that the new word is the old one with those bytes
  replaced. The offset is the address mod 8 because the token's key is
  aligned. The two-word tables do the same over sixteen bytes and prove the
  second word's key is the first plus 8, carry included (`MemWord.next_key`).
- `LambdaVM/Tables/MemwW.lean` — MEMW_W, the word accesses of the chips that
  are not the CPU. It assumes the word it is asked to write is two 32-bit
  halves, as MEMW_R does of its requesters.
- `LambdaVM/Tables/PageW.lean` — the page tables, which mint each word's token
  at timestamp 0 and consume the last one: a program page (preprocessed
  initial halves), a private-input block (committed halves under `IS_HALF`)
  and a zero block. `key_ok` is where the aligned key comes from: the base is
  aligned to the table's span and `OFFSET` is preprocessed.

- `LambdaVM/Buses/Cpu32.lean` and `Tables/Cpu32.lean` — CPU32, the chip that
  runs RV64's `*W` instructions (`prover/src/tables/cpu32.rs`), the first chip
  of the CPU itself. The main CPU hands each `*W` instruction over the `CPU32`
  bus and this chip answers: it pulls its own `DECODE` entry, reads up to two
  registers and writes `rd` over `MEMW`, sign- or zero-extends the low word of
  each source, takes the `ADD`/`SUB` fast path or asks the `ALU`, and writes the
  low word of the result sign-extended. 38 columns, 33 constraints and 23
  interactions. The `circuit` is taken against any committed program and
  carries both obligations. **Soundness** turns the equations and the pulls into
  `RowSpec`. On every row the flags and `μ` are bits, and a padding row reads,
  writes and looks up nothing. On an active row, the row is the program's
  instruction at `pc`, `signed` is bit 5 of
  `alu_flags`, the two operands are the right extensions of the sources — or the
  immediate, when `rs2` is not read — the written value is the result's low
  word sign-extended, and the result is the sum, the difference, or whatever the
  `ALU` bus guarantees for the operation the flags name. **Completeness** owes
  all of it back from an honest row. Two things are worth knowing.
  `signed` has **no `IS_BIT`**: it is a bit only because
  `BYTE_ALU[AND, 32, alu_flags]` returns `32·signed`, and `signed_of_and` is
  where that is proved. And nothing is claimed about the register values read:
  `MEMW` carries no guarantee, so what ties `rv1` and `rv2` to the register file
  is the ensemble's balance, not this row. CPU32 is in the machine ensemble
  (`Ensembles/Machine.lean`): CPU pulls its `CPU32` push and MEMW_R answers its
  `MEMW` requests. The model follows
  **`cpu32.toml` in PR #1049**, which differs from `main` in exactly the places
  the prover changed — `MEMW` instead of the older register buses, the five
  `(1 − μ)·flag` padding constraints, `ARE_BYTES[x, 0]` instead of `IS_BYTE`.

## Lessons for big chips (from SHIFT, MUL and DVRM)

- Precompute the `ElaboratedCircuit` instance (`instance elaborated := by
  elaborate_circuit`) and pass it explicitly; without it every proof of a
  39-operation circuit times out at elaboration.
- Keep large row polynomials folded behind a definition (`shiftedPoly`) with a
  lemma that pushes `Expression.eval` inside, and bridge to the natural-number
  version with one cast lemma.
- State `soundness` and `completeness` as standalone theorems and reference
  them from the structure; the structure itself otherwise exceeds the heartbeat
  budget while abstracting the proof terms.
- `rw ... at h` closes goals by `rfl`; a following `simp`/`ring` then fails with
  "no goals". Guard with `try` where the rewrite may already close the goal.
- Clean's `doc/performance-problems.md` is the catalogue for elaboration and
  kernel blowups, and DVRM hit two of its items hard enough to be worth naming.
  Item 7, `have` over `obtain ⟨..⟩ :=` on a big conjunction, is a *kernel*
  failure here, not only a slow one: destructuring the result of a large
  application gave `(kernel) deep recursion detected` with no failing tactic,
  while `have h := …` and then `h.1` / `h.2` went through unchanged.
- Item 9, keeping powers opaque to `omega`, costs more than it looks. The four
  limb equations of a DVRM row are 32-bit facts, but with the `% 2^128` equation
  still in scope one declaration went from 15 seconds to over twenty minutes.
  `clear` the wide hypotheses before calling `omega`, which is why the soundness
  proof clears so aggressively.
- `simp` can build a proof term the elaborator accepts and the kernel rejects.
  On DVRM's nested `if`s — the division-by-zero and remainder cases — it reported
  the failure at the declaration header with no line to blame; rewriting the
  same steps with the primitive `ite_eq_left` and `ite_eq_right` removed it.
  When a kernel error has no obvious source, bisect by moving a closing `sorry`
  through the proof: the elaborator reports nothing.

## Differential check against the Rust prover

The Lean circuits are hand transcriptions of `prover/src/tables/*.rs`. The check
that they are the same polynomials and the same bus interactions is mechanical:

1. `lake env lean --run LambdaVM/Export.lean` writes
   `export/{lt,eq,shift,bytewise,mul,dvrm,branch,keccak_round,register,memw_r,cpu32}.json`:
   every `assert` as an expression tree and every `interact` with its channel,
   direction, multiplicity and message, variables numbered in Rust column order.
   Multiplicities are nonnegative; the direction carries the sign. It also writes
   `export/bitwise.json`: the size of the BITWISE table and of every static
   lookup channel, and a sample of the table (every `z` with edge bytes, which
   includes the last row, and 256 pseudo-random rows) with the precomputed
   columns of each row and the message every channel serves there, and
   `export/local_bytes.json`, the same for the LOCAL_BYTES table. Last, it
   writes `export/keccak_rc.json` (the whole KECCAK_RC table),
   `export/decode.json` (DECODE's packing samples and three of its table
   entries), `export/register_trace.json` (a register file, its `final_ts` map
   and REGISTER's trace on them) and `export/bus_ids.json` (the bus ID of every channel the verifier
   proofs name).
2. `prover/src/tests/lean_diff.rs` is the prover test that reads them:
   `cargo test -p lambda-vm-prover lean_diff -- --nocapture`.

For each table the test evaluates the Lean asserts and the Rust `ConstraintSet`
on 64 random rows and matches them as multisets of functions, does the same for
the interactions, and checks that every Lean constraint vanishes on honest
traces from `generate_*_trace`, padding rows included, and that on each honest
row the two sides send the same interactions. The random rows are the strong
check: matching there is a polynomial identity, so it already holds on every
row. What the honest rows add is that the cases a test builds by hand are
evaluated too and a disagreement is reported at the row that shows it; they do
not catch a mutation the random rows would miss. Each test asserts that
all four unmatched lists are empty: no table has a Lean-only or a Rust-only
constraint or interaction left. The Rust side of an interaction is what the
verifier enforces: the multiplicity and the LogUp fingerprint
`z − (bus + α·e₀ + α²·e₁ + …)` as `emit_multiplicity` and `emit_fingerprint`
emit them, captured like the constraints and evaluated at fixed `z` and `α`;
the Lean side folds the exported message the same way. Direction (a Rust sender
is Clean's pull), multiplicity and fingerprint are matched separately. For
BITWISE the test checks the table and channel sizes, compares the sampled rows
with `generate_bitwise_row` and each channel's messages with the fingerprints of
the receivers of
`bitwise::bus_interactions()` on the same bus, and checks all 2^20 rows of
`generate_bitwise_row` against a Rust transcription of `Bitwise.row` that the
sampled rows pin to the Lean export.

The models follow the multiplicity constraints of PR #1016. What `lean_diff`
enforces, on every PR:

- EQ: 5 constraints and 6 interactions, exact match.
- SHIFT: 22 constraints and 17 interactions, exact match.
- LT: 6 constraints and 10 interactions, exact match, with `μ` a byte as in
  `lt.rs`.
- BITWISE: same size, all 2^20 rows, 656 sampled rows and 8 channels (10 Rust
  receivers), exact match.
- LOCAL_BYTES: same size, all 2^16 rows, 281 sampled rows and 2 channels (3 Rust
  receivers), exact match on the messages. As in BITWISE, the receivers'
  multiplicities are not compared: only their fingerprints are.
- KECCAK_RC: no constraints at all, one channel, 32 messages — the whole table,
  padding included, not a sample, since it fits. Each is checked against
  `generate_row`, and every row of `generate_keccak_rc_trace` against the
  exported one, and each message against `bus_interactions()` evaluated on that
  row, which pins the bus, the direction and the multiplicity.
- BYTEWISE: 0 constraints and 10 interactions, over 26 columns, exact match.
  `lean_diff_bytewise` feeds repeated operations so the rows carry `μ > 1` and
  one of them crosses `MU_MAX` into two rows, which is the only way to exercise
  the counted pull this chip is built on.
- MUL: 8 constraints and 25 interactions, over 26 columns. The column count, the
  eight constraints in the order `mul.rs` emits them (`IS_BIT` on each sign flag,
  `(1 − signed)·is_negative` for each, then the four `raw_product` convolutions)
  and the interaction split (`ARE_BYTES` once, `IS_HALF` sixteen times, `MSB16`
  twice, `IS_B20` four times, `ALU` twice) all agree with `mul.rs`, and
  `lean_diff_mul` checks it, asking for both halves of one repeated product so
  the row carries `μ_lo > 1` and `μ_hi > 1` and the range checks fire with
  their sum.
- DVRM: 19 constraints and 35 interactions, over 34 columns. The column count
  (`cols::NUM_COLUMNS = 34`), the nineteen constraints in the order `dvrm.rs`
  emits them and the interaction split (`ARE_BYTES` once, `IS_HALF` twenty
  times, `MSB16` three times, `ZERO` six times, `ALU` five) all agree with
  `dvrm.rs`. That `ZERO` count follows the Rust code and not its module comment,
  which says the bus is sent five times while the code emits six: two per `NEG`
  template, plus `overflow` and `div_by_zero`. `lean_diff_dvrm` checks all of
  it, with division by zero and the signed overflow `−2^63 / −1` named among
  the cases rather than left to the random ones, and one repeated operation
  asked for both results so the row carries `μ_q > 1` and `μ_r > 1`.

- BRANCH: 5 constraints and 6 interactions, over 14 columns. The column count
  (`cols::NUM_COLUMNS = 14`), the five constraints as a set (`IS_BIT<JALR>`
  and the two guarded `ADD` carry pairs, `pc` path and `register` path; the
  model emits the bit first, `BranchConstraints` last, and `lean_diff_branch`
  matches them as a multiset) and the interaction split (`ARE_BYTES` once at
  multiplicity `1`, `BYTE_ALU` once, `IS_HALF` three times, `BRANCH` pushed)
  all agree with `branch.rs`. `lean_diff_branch` checks it, with a sum that
  wraps past `2^64` and an odd unmasked target named among the cases rather
  than left to the random ones, so `carry_1 = 1` and the `254` mask are both
  exercised.
- KECCAK_ROUND: 141 constraints and 1,011 interactions, over 1,480 columns.
  `lean_diff_keccak_round` compares against
  `bus_interactions_for(KeccakRndForm::LeanLocal)` and **not** `bus_interactions()`,
  which is `Full`: the model follows the form
  `block_whir::format::B3_BASE_KECCAK_RND` pins for `BlockFormat::DEFAULT`, so
  comparing against `Full` would check a different list. The
  interaction split (`LOCAL_BYTE_ALU` 808, `LOCAL_ARE_BYTES` 200, `KECCAK`
  twice, `KECCAK_RC` once) is what the export carries. Its honest-trace cases
  include the all-ones and all-zeros states, which the parity chain, the
  rotation carries and χ's complement each need and a random state reaches on
  no byte.
- DECODE: no constraints and no circuit. `lean_diff_decode` checks that
  `DecodeCore.pack` and `ShrunkDecode::pack` agree on 106 exported samples: all
  flags off, all on, each flag alone, each byte field at `1`, `0x1F`, `0x7F`,
  `0x80` and `0xFF`, and 64 pseudo-random fillings. It also takes three messages
  out of `DECODE.table` itself and checks them against `bus_interactions()`
  evaluated on a row laid out by hand in `decode.rs`'s columns, which pins the
  bus, the direction,
  the multiplicity and the order of the five elements — the first entry's are
  pairwise distinct, so a permuted `Msg` would show. `lean_diff_decode_program`
  checks `Program`'s hypotheses on `generate_decode_trace`'s table, built from
  `instructions_from_elf` on an ELF made in the test, and that a map with an
  instruction at `pc = 1` breaks them.
- The word memory: `lean_diff_mem_load8`, `_mem_store8`, `_mem_loadw`,
  `_mem_storew`, `_mem_load2w`, `_mem_store2w` and `_memw_w` match every
  constraint and interaction on random rows and on honest traces that hold
  every width at every offset it can take, a row that carries into the high
  half of the key, and padding. `lean_diff_page_w` matches the three kinds of
  page table at the bases the model exports.
- MEMW_R: `lean_diff_memw_r` matches the six constraints and the six
  interactions on the random rows, which is what catches a dropped `D1` or two
  multiplicities confused, and evaluates both on an honest trace holding a read,
  a write, a keep-alive and a padding row, which the test asserts are all there
  rather than trusting the generator: every constraint vanishes on each kind,
  the keep-alive's `OLD = VAL` among them. The two `MEMW` shapes are told apart
  by a constant, element 8, not by their length (see `Buses/Memw.lean`), so the
  differential does not pin arity as such: trailing zeros would not show. One
  row takes a step whose high limb is non-zero and one the smallest step a row
  can take, and `x0` and the two high registers are included.
- CPU32: `lean_diff_cpu32` pins the 33 constraints and the 23 interactions on
  fifteen operations and one padding row. The rows are built as
  `Cpu32Operation`s and run through the prover's own `compute_aux`, so the
  derived columns are the generator's, not the test's. The test asserts the
  trace holds an `ADD` row, a `SUB` row, an `ALU` row, a signed and an unsigned
  row, and a negative source and result, so the honest-row checks cover each
  path and both extensions; a swapped carry template or a sign gated on the
  wrong flag is caught on the random rows already. One row is `ADDIW`-shaped, with no second register and a negative
  immediate, and one is compressed and writes nowhere.
- REGISTER: no constraints and no circuit either. `lean_diff_register` matches
  the three `REG` interactions and their multiplicities -- `1`, `IS_PC`,
  `1 − IS_PC` -- on the random rows, as every test does, and also on the 64 rows
  of `generate_trace`. That trace is built from the register file and
  `final_ts` map `export/register_trace.json` carries, and compared cell by cell
  with `REGISTER.traceRow` on the same inputs, which is what ties
  `padding_cancels` and the `IS_PC` lemmas to the Rust; the test also asserts
  `IS_PC` is one on row 33 alone and every padding row is `[0,0,0,0,0,0,1]`.
  The register file has `x0` zero, `x1` all ones, and a word pair of low limb
  `0` and high limb `1` in both `init` and `fini`; every fifth register is left
  unaccessed, so both branches of the `final_ts` fallback appear.
  `final_pc_ts` is a constant the AIR is built with, so it has to be fixed on
  both sides; the export is taken at `1234567`, deliberately neither `0` nor
  `1`, since `1` is the initial token's timestamp and a value shared with it
  would hide a swap between the two pulls.

Every modelled chip now has a test here. The three that landed without one,
BYTEWISE, MUL and DVRM, were at parity by inspection until the tests were
written, and writing them found two real differences: BYTEWISE sent the
`ARE_BYTES` pair in the other order, and MUL's four convolutions were the
negation of what `mul.rs` emits.

The check compares polynomials, not zero sets: it caught `μ·(μ − 1)` versus
`μ·(1 − μ)` in EQ, which is why the Lean bit constraints use the spec's form.

`export/` is a committed artifact; `.github/workflows/formal.yml` builds
`formal/`, re-runs the export and fails if it differs, on every PR that touches
`formal/`.

## Counted pulls

After PR #1016 a deduplicated row pulls its range checks with multiplicity `μ`,
`μ` a byte. Clean's typed channel grants the guarantee to a pull of multiplicity
`1` only, and requires every pull to carry `0` or `1`; any other nonzero
multiplicity is a requirement the row cannot meet.

Counted pulls in the LT model need two things Clean main lacks:

1. A `Balance` for counted pulls: `BalancedInteractions` matching a pull of
   `1, …, N`, and a `fits` that bounds `N * count` rather than `count` by the
   characteristic.
2. A dependency-aware finishing order: a table may hold guarantees and
   requirements on the same channel when the requirements depend only on
   channels finished earlier.

The model takes both from the `yetanotherco/clean` fork, pinned in
`lakefile.toml` by sha at
[`8552c7a1`](https://github.com/yetanotherco/clean/commit/8552c7a10dac340de34bfff9e19a6967ed3b1bba)
— by sha, not by branch name, so the pin survives the branch moving, being
renamed or deleted once the upstream PRs land. That sha is the merge putting the
counted-pulls work onto the fork's `pr-base-upstream-main`, where the fork's PRs
land; its two parents are the upstream mirror `a985c76c` and `e30c5c44`, the work
itself: `Balance.logUpUpTo N` with `RawChannel.ConsistentUpTo N`, the typed
`Channel.counted N`, and `Ensemble.tableSoundness_of_stagedRequirements` /
`_stagedRequirementsOn` (soundness by finishing order of channels, and of
message classes within a channel). On top of it:

- `Tables/Lt.lean` pulls `IS_HALF` and `MSB16` with multiplicity `μ`, bounded by
  its own pull of `ARE_BYTES[μ, 0]`, exactly as `lt.rs`.
- `Tables/Bytewise.lean` pulls `BYTE_ALU` eight times with multiplicity `μ`,
  bounded by its own `IS_BYTE[μ]` constraint.
- `Tables/Mul.lean` pulls `IS_HALF` sixteen times and `IS_B20` four times with
  `μ_lo + μ_hi`, bounded by its own `ARE_BYTES[μ_lo, μ_hi]`. This is the chip
  that fixes `LambdaVM.muMax` at `2 * 255`: the bound is shared, so LT and
  BYTEWISE pull through the same channel even though their own `μ` is a byte.
- `Tables/Dvrm.lean` pulls `IS_HALF` twenty times with `μ_q + μ_r`, bounded by
  its own `ARE_BYTES[μ_q, μ_r]`, and is the one chip that pulls the `ALU` bus.
- `Ensembles/LtStaged.lean` proves `tableSoundness`, that is
  `Ensemble.TableSoundness (Balance.logUpUpTo muMax)` for the LT ensemble,
  finishing `ARE_BYTES` before the counted `IS_HALF` and `MSB16` and those
  before ALU.

DVRM is the chip that pulls and pushes the *same* bus. A toy MIN table and
`Ensembles/CountedSameBus.lean` carried that shape while counted pulls were
being designed, and were removed once BYTEWISE exercised the mechanism on a real
chip; DVRM replaces them with the real thing. The table proof is unaffected,
since the chip receives on its pulls and owes on its pushes, so ordering the
`ALU` messages is an ensemble concern:
`Ensemble.tableSoundness_of_stagedRequirementsOn` finishes one bus in two classes of
messages, which is how a puller and a pusher of one bus are ordered.

That ensemble is `Ensembles/DvrmStaged.lean`, written once the two obstacles to
it were gone. Both were the same bug on a different bus: a chip pulling with a
multiplicity above `1` has to use the counted channel, a chip pulling under a
bit could use either, and the two spellings are different `RawChannel`s carrying
one name.

On `ALU` the bus used to be two `RawChannel`s under one name: the five chips
that push used
`Alu.channel.toRaw`, which admits only `0` or `1` on a pull, while DVRM's
multiplicity reaches 510 and had to pull on `Alu.channel.counted muMax`.
`unique_channel_names` rejects that pair, so no ensemble could hold DVRM and
another ALU chip at once. `Alu.channelC` is now the single channel for the whole
model, pushers and pullers alike, the same way `muMax` is a single constant.

The move is free in the AIR and cheap in the proofs. `emitUpTo` and `pushIf`
build the same interaction but for the channel they name, so `export/` is
byte-identical and the differential tests do not notice. A push requires
`mult ≠ 0 → Guarantees` on either channel, so no chip owes anything new. What
changed is six lawfulness proofs, which need `Alu.channelC` unfolded before a
name mismatch can be read off it, and the balance: finishing a counted channel
asks for `ConsistentUpTo balance.pullBound`, so `EqLookup` is now stated for
`Balance.logUpUpTo muMax` rather than for an arbitrary balance. That is the one
real cost, and every ensemble that finishes this bus inherits it; `LtStaged`
already used that balance.

`ZERO` was split the same way and is settled the same way. DVRM pulls it six
times: twice directly, with a multiplicity that reaches `muMax`, and four more
through its two `NEG` templates, which pulled `Zero.toRaw` under a sign bit.
Those four now pull `Zero.counted muMax` too. A bit satisfies what the counted
channel asks, `mult = 0 ∨ CountUpTo muMax mult`, and `Mu.lean` carries the five
lemmas that translate between the two shapes, next to `muMax` because any chip
moving a conditional pull onto a counted channel needs them. `export/` is
byte-identical again. The cost was five proof sites in `Dvrm.lean`, all of the
same kind: `NEG`'s guarantee is now read off a count rather than off `sign = 1`.

That is not an end-to-end LT theorem. `TableSoundness` is one premise of a
sound ensemble, not the conclusion: it reads `witness.Assumptions →
witness.Constraints → witness.InteractionsFit balance → witness.Balanced
balance → witness.Spec`, and leaves `witness.Assumptions` for the caller to
discharge. In `LtStaged` that premise is not free, because the `ARE_BYTES`,
`IS_HALF` and `MSB16` providers are not tables. `provider` and
`countedProvider` are rows that push whatever value they are handed, under
`Assumptions input data := channel.Guarantees input.1 data`, and
`providerComponent` and `countedProviderComponent` carry the same assumption
into the ensemble. Each provider assumes its own answers are correct; nothing
in the file derives that from a row of BITWISE.

The LT ensemble also carries a consumer of the ALU bus, `countedConsumerComponent
Alu.channel`, which pulls once on `Alu.channelC`, the same counted channel LT pushes on.
Without it the bus would carry only LT's pushes, a balanced witness would send every `μ` on
it to zero, and `LT.RowSpec` — guarded by `μ ≠ 0` — would hold vacuously. The consumer's
only requirement on ALU is a count of one, which holds without relying on any guarantee, so
it is met whatever the finishing order and `tableSoundness_of_stagedRequirements` still
applies.

`EqLookup`, already in the model (PR #1027), is the contrast on the providers. Its
`countedPushStatic` emits the entries of a real `StaticLookupChannel` and proves the guarantee
from membership in the table, so `eq_rows_correct` discharges `witness.Assumptions`
outright — "no component assumes anything". It has no ALU consumer, though, so its
conclusion about EQ rows is vacuous for now (see `Ensembles/` above). `LtStaged` has no
`lt_rows_correct` of its own: writing one there needs LT's three range checks served by the
static-table providers rather than by stand-ins. The DVRM ensemble below does that — it
puts all five of its providers on real static tables (`pushStatic` for `ARE_BYTES`,
`countedPushStatic` for the rest) — and `lt_rows_correct` is stated there, about that
ensemble. What `LtStaged` does establish is that the staged finishing order admits counted
pulls, which is what it was written for.

A prototype of the counted channel lived in `LambdaVM/Channels/Counted.lean`
until the fork carried the real one. Its `not_consistent` is why the fork's
balance bounds `N * count` rather than `count`, and that argument is now
`Channel.counted_not_consistent` in the fork. The prototype is gone. It built
its own `RawChannel` under the same bus names as Clean's and with a weaker pull
requirement, so it was a second spelling of every counted bus sitting in the
build with no user: the standing invitation to the split this model has already
paid for on three buses.

## One channel per bus

`Channel.toRaw` and `Channel.counted N` build different `RawChannel`s under the same bus
name, and `Ensemble.unique_channel_names` asks the names to be distinct. So a bus the model
spells two ways is two channels called one thing, and no ensemble can hold the chips that
disagree about it. That is not a soundness hole; it is a wall that appears only when somebody
writes the ensemble that crosses them. This model hit it on ALU, on ZERO, on MSB16, on
IS_HALF and on BYTE_ALU, each one a separate surprise.

`Buses/Canonical.lean` says it up front. `modelChannels` lists the one spelling each bus
uses; `lt_canonical` through `keccakRound_canonical` check the eight chips against it, and four
more checks do the same for the `LtStaged` and `eqLookup` ensembles and the stand-alone `SIGN`
and `NEG` templates. `DvrmStaged` needs no check of its own: its `channels` is `modelChannels`
itself. A chip that
moves a pull between `pullIf` and `pullUpTo` on its own now fails `lake build` at that chip,
not at the next ensemble. Adding a bus means adding a line, so a new bus arrives with its
spelling decided rather than defaulted.

The check is stated through `busOf`, which looks a name up in `modelChannels`, so each step
closes by evaluating a `String` and then by `rfl` on two syntactically equal channels, so no
`Guarantees` closure is ever unfolded. Comparing channels structurally would mean unfolding the
closures of a chip with 35 interactions.

It leaves `model_channels_agree` behind, which is the `tables_channels` premise of an
ensemble over all eight chips, and `modelChannels_unique_names` is its `unique_channel_names`.

`ARE_BYTES` and `HWSL` are the two buses on `toRaw`: the first is pulled with multiplicity
`1` everywhere, in the model and in the prover, and the second has a single puller.

## The DVRM ensemble

`Ensembles/DvrmStaged.lean` is nine components: the five providers of the
static lookups DVRM's dependency cone needs, the chips LT, MUL and DVRM, and
`aluConsumer`, a counted consumer of the `ALU` bus that stands in for the CPU.
It is the only user of `Ensemble.tableSoundness_of_stagedRequirementsOn` in
either repository.

DVRM is the first chip that both receives and owes on one bus. It pulls `ALU`
three times, once for an `LT` comparison (`|r| < |d|`) and twice for `MUL`
products (`d·q = n − r`), and pushes `ALU` twice with its own `DIVREM` results.
A finishing order over whole channels cannot say that: `ALU` would have to
finish both before and after DVRM. A `Stage` is a channel together with a class
of its messages, and the class is read off `flags`, the fifth element of an
`Alu.Msg`, which carries the `alu_op` descriptor. `divremFlags` is
`[8, 40, 136, 168]`, the four bytes DVRM writes; `stageQuery` is the
complement, where the `LT` and `MUL` answers live. `finished` opens with
`stageDivrem` and `stageQuery` and then carries one whole-channel stage per
remaining entry of `modelChannels`, fourteen in all; the five that no component
of this ensemble touches — `BRANCH`, `BYTE_ALU`, `HWSL`, `KECCAK`, `KECCAK_RC`
— and the two local byte buses are there only so that `modelChannel_covered`
reads off `modelChannels` instead of a hand-written list.

The `staged` premise is one obligation per stage of `finished` — fourteen — for
each of the three chips and the consumer. Ten of each chip's fourteen are buses
it does not require, and are vacuous; the consumer requires only `ALU`, where
its one pull is a count of one whatever has finished before.

The chain behind `dvrm_stageDivrem` is the content; the rest is plumbing. If
`muQ ≠ 0` then `mu ≠ 0`, so the counted pulls are active; `ZERO` answers, which
is what makes `overflow` a bit; with `IS_BIT signed` that fixes
`signQ = signed·(1 − overflow)`, so the flag bytes of the three `ALU` pulls
are the literal `4` of the `LT` comparison and `7 + 32·signed + 64·signQ`, plus
`128` for the high half, of the two `MUL` products: `{7, 39, 71, 103}` and
`{135, 167, 199, 231}`, none of which meets `divremFlags`. The pulls are therefore in the query class, which has already
finished, and soundness at the row gives the guarantee of the push. If
`muQ = 0` the push is suppressed and nothing is owed, which is where the case
split goes.

That chain is also why `MSB16` has to finish before `ZERO`. DVRM's
multiplicities come in three kinds: `mu = muQ + muR`, bounded by its own
`ARE_BYTES` pull; the literal `1` of that pull, which is already a bit; and the
sign flags, with which each `NEG` template pulls `ZERO` twice. The chip does not
constrain those flags to be bits. They are bits because `MSB16` returned them.

`dvrm_rows_correct` is what the ensemble is for. The nine components assume
nothing, so `component_rows_correct` discharges `witness.Assumptions` rather
than leaving it to the caller, and the conclusion is about rows: for any witness
whose constraints hold, whose channels carry few enough interactions for the
balance check and whose channels balance, every `DVRM` row carries the quotient
and remainder of its two operands, signed or unsigned, with the division-by-zero
and overflow cases the spec names. That is the shape `eq_rows_correct` has and
`LtStaged` still lacks.

`lt_rows_correct` and `mul_rows_correct` are the same conclusion,
`component_rows_correct`, read at the other two chips, and cost nothing beyond
their statements: the providers that answer LT's and MUL's range checks are the
same static tables. Every active `LT` row of this ensemble whose two low words
are range-checked carries the comparison bit its operands determine — those two
`IS_WORD` hypotheses stay in `LT.RowSpec`, since no component discharges them —
and every active `MUL` row holds the low and high halves of the 128-bit product
of its two operands, each read as signed or unsigned by its own flag. **Every
chip of this ensemble concludes about its rows, and no component assumes
anything.**

Without the consumer the three would be vacuous; with it, active rows are admissible, though
no lemma here exhibits a witness that has one. `Balanced` is
`LogUpBalanced`, every message summing to zero, and `InteractionsFit` keeps the
sums from wrapping, so a `DIVREM` push nobody pulls forces `muQ` and `muR` to
zero; then DVRM's own pulls are off, the `LT` and `MUL` pushes they matched go
unmatched too, and every row spec's `μ ≠ 0` guard is false.

All three are stated about this ensemble, which asks all of `LT`, `MUL` and
`DVRM` to balance together, among these nine tables only. A prover trace
balances each bus over every table that touches it, the CPU and the other chips
included, so a statement about such a trace needs the ensemble that holds all of
them. The narrower statement, about one chip and its own
providers alone, still needs `LtStaged` to move off the providers that assume
their own answers.

Two general facts came out of this and belong in Clean rather than here:
`requirementsChannelsLawful_of_cover`, which lets a chip not declare every
channel it touches, and `requirementsAfterOn_of_rows`, which reads a stage's
obligation one row and one interaction at a time. They sit in `Dvrm.lean` and
`DvrmStaged.lean` for now.

The row facts the chip does not state on its own live in `Dvrm.lean`, where the
goals are small and legible: `bytes_mu`, `flags_of_constraints`,
`isBool_overflow` and `isBool_signs`. The ensemble only plugs them in. Three
costs are worth not rediscovering. Heartbeats are per declaration, which is why
`dvrm_fullGuarantees` and `dvrm_rowRequirements` are two theorems and not one.
An `exact` that fails on `(!divremFlags.contains e) = true` sends the unifier
into decidable equality of `ZMod p` at a 64-bit modulus, so the three `ALU`
pulls are dispatched by position rather than through `first`, which took that
proof from a timeout to four seconds. And `tauto` over a context holding the
whole conjunction of the chip's constraints cost more than the rest of its
branch; naming the disjunct and clearing the conjunction took it from 15s to 9s.

## What is intentionally not proven

Scope limits, not bugs. Each is also noted where it applies.

- **DECODE's table is a parameter, and nothing builds one.** The model proves
  what holds of any well-formed `Program`: that a pulled message is one of its
  entries, with its sixteen fields and their bounds. That the program is the
  committed ELF is not stated here, because `decode.rs` does not state it
  either — the verifier binds the preprocessed columns, outside the AIR. And
  until CPU or CPU32 pulls the channel, nothing in the model exercises it.
- **KECCAK_ROUND is in no ensemble.** The chip itself is proven: `circuit`
  carries soundness and completeness over 1,480 columns, 141 constraints and
  1,011 interactions. What it has no counterpart for is its `KECCAK` push, which
  `keccak_w.rs` — the sponge — answers in the prover and which no model pulls.
  An ensemble holding this chip alone would push messages nothing pulls, a
  balanced witness would force `μ = 0` on every row, and all three row theorems
  would go vacuous: the defect `Ensembles/DvrmStaged.lean` records having had.
  So the chip stands alone until the sponge has a model, and `Axioms.lean`
  prints the few pieces `circuit` does not reach one by one.

- **The lookups a row makes are assumed, not proven.** Every chip theorem is
  about one row, given that each range check or lookup the row pulls is
  answered correctly. Nothing discharges that for the whole system:
  `eq_rows_correct` is trivially true because `EqLookup` has no ALU consumer,
  `LtStaged` proves `Ensemble.TableSoundness` from providers that assume their
  own answers, `DvrmStaged` concludes only about witnesses of its own nine
  tables, and SHIFT has no ensemble. A negative
  multiplicity in an unmodelled table that shares `IS_HALF` (the bug PR #1016
  fixed) leaves every theorem and `lean_diff` green.
- **`DvrmStaged`'s `ALU` consumer is a stand-in.** `aluConsumer` pulls any
  `ALU` message once and stands for the CPU, which is not modelled. It is what
  lets `dvrm_rows_correct`, `lt_rows_correct` and `mul_rows_correct` speak about
  active rows; what the CPU itself pulls, and with which multiplicity, is not
  checked.
- **BRANCH is in no ensemble.** Nothing modelled pulls the `BRANCH` bus: its
  only puller is `CPU`, with multiplicity `branch_cond` (`cpu.rs`), and the
  CPU reaches nine buses of which three — `Cpu32`, `MemoryOp`, `Ecall` — have
  no model at all, `Decode` and `Reg` being the ones that now do. So
  `BRANCH.circuit` is a row theorem and a differential check, and no more: no
  `LogUpBalanced` argument ties its rows to anything, the way `LtStaged` and `DvrmStaged` do for theirs.
  Adding it to `DvrmStaged` would not help, since a bus that is only pushed
  cannot balance.
- **The Lean BITWISE table is compared with Rust on 656 sampled rows.** The
  loop over all 2^20 rows compares `generate_bitwise_row` with a Rust
  transcription of `Bitwise.row`, not with Lean.
- **The meaning side is checked only in part.** The ALU guarantee has one
  consumer, `../formal-riscv/`: it proves that the LT, EQ and SHIFT clauses give
  the Sail results of 22 RV64 shift, set-less-than and branch-condition
  instructions, assuming the operands the CPU sends. The CPU is not modelled,
  and the stand-in consumers inside `LtStaged` and `DvrmStaged` conclude `True`,
  so they keep the ensemble theorems from being vacuous without saying anything
  about meaning. "Proved against the spec" means `spec/main@2eaf1f080`, not the
  `spec/` copy in this repository.

## Known differences from the Rust prover

- Every chip whose `μ` the spec types as `Byte` needs the counted treatment LT
  got above. BYTEWISE, MUL, DVRM and BRANCH all have it.
- `isByte` sends `ARE_BYTES[X, 0]`, as every single-byte check in the prover
  does; `spec/src/is_byte.toml` writes `[0, X]`.
- `bytewise.toml` is one of the files where the `spec/` copy in this repository
  and `spec/main` disagree in substance, not only in wording: here `μ` is still
  typed `BaseField` with no range check, while the branch types it `Byte` and
  adds `IS_BYTE[μ]`. The model follows the branch, because an unbounded `μ` on
  the pull side admits no sound bound for counted pulls at all.
- `branch.toml` lags in the same way, and here the older shape is not merely
  stale but unsound as a model of the chip: it types `μ` as a `Bit` and guards
  the check on `next_pc_low[1]` by `μ`, and with that shape a BRANCH row can
  carry a negative `ARE_BYTES` weight and cancel another table's `μ` bound —
  the forgery `prover/src/tests/branch_carrier_poc.rs` rejects. `spec/main`
  types `μ` as a `Byte`, adds an unconditional `IS_BYTE[μ]` and drops the
  guard, which is what lets the two checks share the one `ARE_BYTES` message
  `branch.rs` sends. The model follows the branch.
- `keccak_rc.toml` is the one file where the vendored copy and the branch agree,
  down to everything but a `code = "KCC"`. Its neighbour `keccak_round.toml` does
  not: the branch drops the `["-", "μ"]` sign on that chip's KECCAK_RC pull,
  which is what makes the pair balance, adds `IS_BIT` on the multiplicity —
  which is what makes a ROUND row pull KECCAK_RC at most once — and types the
  `timestamp` `Word` rather than `DWordWL`. `Tables/KeccakRound.lean` follows
  the newest revision of that file rather than the `spec/` copy; this table
  does not care either way.
- `dvrm.toml` lags in the same way, in two readings the model takes from
  `dvrm.rs` and the newer spec instead: the multiplicities are bytes,
  range-checked through `ARE_BYTES`, and `div_by_zero` pads to `0`, not `1`.
- The `spec/` copy in this repository lags the `spec/main` branch; the spec the
  models follow is that branch, at `eb00ee1f1` for BRANCH and `2eaf1f080` for
  the chips that landed before it (EQ's `μ` is `Bit` with
  `IS_BIT[μ]` there). Constraints are cited from `spec/src/*.toml`, which the
  `.typ` pages render.

## Building

```sh
# once: Lean toolchain manager
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh

cd formal
lake exe cache get     # clones the pinned dependencies, fetches Mathlib's prebuilt binaries
lake build             # also compiles the export script
```

Clean itself is compiled from source; only the modules we import are built.

## Conventions

- Files use Clean's module header: `module` / `public import ...` /
  `@[expose] public section`.
- One table or template per file. `Spec` states the meaning of the rows in
  terms of the spec's variables; `Assumptions` are the preconditions the
  caller table must establish.
- Proofs start with `circuit_proof_start` (or `circuit_proof_all` when it
  closes the goal). See Clean's `AGENTS.md` and `doc/proving-guide.md`.
- Clean's circuit inference does not unfold user-defined `Circuit` helpers. A
  helper used inside a `main` needs an `ExplicitCircuit` instance, bridged to
  its body with `ExplicitCircuit.of_eq rfl (by infer_explicit_circuit)`.
- A conditional interaction (Clean's `Channel.pullIf cond`) is only lawful when
  the same circuit constrains `cond` to be boolean: Clean requires every pull to
  carry
  multiplicity `0` or `1`, and a pull outside `{0, 1}` is a requirement the
  circuit cannot discharge at lawfulness.
