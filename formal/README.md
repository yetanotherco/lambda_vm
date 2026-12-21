# Lambda VM formal model (Clean / Lean 4)

Lean 4 project that models the Lambda VM arithmetization in
[Clean](https://github.com/Verified-zkEVM/clean) and proves it against `spec/`.

What it covers: the AIR tables, the LogUp buses (Clean "channels"), the
semantic specification of each table, and some of the verifier's checks (see
`LambdaVM/Verifier/`, which includes the sumcheck, the zerocheck and GKR in
their plain form and in the batched forms the block verifier runs). What it
does not cover: WHIR, Fiat-Shamir, the executor, GPU code.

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
  flag byte is read as a natural, so a chip pushing with one `opsel` discharges
  the other clauses by `omega`.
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
  counted-pulls ensemble (see below).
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
  protocols (`crypto/multilinear/src/{sumcheck,zerocheck,gkr}.rs`). The batched
  ones the block verifier runs are `Batch.lean`, `FrontLoaded.lean`,
  `GkrLockstep.lean`, `Argue.lean` and `Chunks.lean` (see "The batched
  verifier").
- `LambdaVM/Tables/ShiftCore.lean` and `Shift.lean` — the SHIFT chip. `ShiftCore`
  is the two-phase shift argument of `spec/src/shift.toml` on naturals (HWSL
  per limb, then whole limbs, left and right, logical and arithmetic), ending in
  `ShiftCore.main`, which takes exactly the facts the row gives (decoded
  `bit_shift`, one-hot `limb_shift`, sign bit, HWSL outputs or their `zbs`
  overrides) and concludes `shiftResult`. `Shift.lean` mirrors the 22 constraints
  and 17 interactions of `shift.rs` and proves soundness and completeness, the
  latter for both the honest active row and the padding row.
- `LambdaVM/Tables/Bytewise.lean` — the BYTEWISE chip: `AND`, `OR` and `XOR` of
  two 64-bit operands, looked up one byte triple at a time in `BYTE_ALU` with a
  common `op` and pushed on the `ALU` bus with the operands re-limbed to
  `DWordWL`. `Bits.compose` is the arithmetic behind the re-limbing: an
  operation that acts on each bit independently commutes with reading bytes as a
  little-endian number, so the eight byte results assemble into the operation on
  the whole values. `op` is never constrained — `BYTE_ALU` only has rows for the
  three operations, so the lookup is the range check — and the operand bytes are
  not assumed either, since that same guarantee supplies them, which is why
  soundness needs no assumption at all. `IS_BYTE[μ]` is a constraint of the chip,
  which is what makes the eight pulls counted pulls of multiplicity at most 255.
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
   `export/{lt,eq,shift,bytewise,mul,dvrm}.json`:
   every `assert` as an expression tree and every `interact` with its channel,
   direction, multiplicity and message, variables numbered in Rust column order.
   Multiplicities are nonnegative; the direction carries the sign. It also writes
   `export/bitwise.json`: the size of the BITWISE table and of every static
   lookup channel, and a sample of the table (every `z` with edge bytes, which
   includes the last row, and 256 pseudo-random rows) with the precomputed
   columns of each row and the message every channel serves there.
2. `prover/src/tests/lean_diff.rs` is the prover test that reads them:
   `cargo test -p lambda-vm-prover lean_diff -- --nocapture`.

For each table the test evaluates the Lean asserts and the Rust `ConstraintSet`
on 64 random rows and matches them as multisets of functions, does the same for
the interactions, and checks that every Lean constraint vanishes on honest
traces from `generate_*_trace`, padding rows included. Each test asserts that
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

That ensemble is not written yet, but the two obstacles to it are gone. Both were
the same bug on a different bus: a chip pulling with a multiplicity above `1` has
to use the counted channel, a chip pulling under a bit could use either, and the
two spellings are different `RawChannel`s carrying one name.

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
conclusion about EQ rows is vacuous for now (see `Ensembles/` above). There is no
`lt_rows_correct`. Writing one needs LT's three range checks served by the static-table
providers (`pushStatic` for `ARE_BYTES`, `countedPushStatic` for `IS_HALF` and `MSB16`)
rather than by stand-ins, together with an ALU consumer, and `LtStaged` has only the
consumer. What `LtStaged` does establish is that the staged finishing order
admits counted pulls, which is what it was written for.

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
uses; `lt_canonical` through `dvrm_canonical` check the six chips against it, and four more
checks do the same for the two ensembles and the stand-alone `SIGN` and `NEG` templates. A chip that
moves a pull between `pullIf` and `pullUpTo` on its own now fails `lake build` at that chip,
not at the next ensemble. Adding a bus means adding a line, so a new bus arrives with its
spelling decided rather than defaulted.

The check is stated through `busOf`, which looks a name up in `modelChannels`, so each step
closes by evaluating a `String` and then by `rfl` on two syntactically equal channels, so no
`Guarantees` closure is ever unfolded. Comparing channels structurally would mean unfolding the
closures of a chip with 35 interactions.

It leaves `model_channels_agree` behind, which is the `tables_channels` premise of an
ensemble over all six chips, and `modelChannels_unique_names` is its `unique_channel_names`.

`ARE_BYTES` and `HWSL` are the two buses on `toRaw`: the first is pulled with multiplicity
`1` everywhere, in the model and in the prover, and the second has a single puller.

## The batched verifier

`verify_block_whir` does not run one zerocheck and one GKR per table. It
draws `z, α, β` once per block. Each group runs the LogUp trees of each bin in
lockstep, checks its local balance (if it has local lookups, with its own
`z_g, α_g`), draws `ξ` and `λ`, and closes everything with one sumcheck
(`crypto/stark/src/multilinear_table/batched.rs`). The global balance is
checked once, after every group (`multilinear_block.rs`). Five files model
it: `Batch.lean` holds the counting lemma the others share, and the
other four prove soundness and completeness:

- `Batch.lean`: a combination `Σᵢ λ^{e i}·vᵢ` with one `vᵢ ≠ 0` and distinct
  exponents `≤ D` vanishes for at most `D` values of `λ`. The ladder's form
  (`μ^{2a}, μ^{2a+1}`, two values per tree) gives `2A − 1`; the group's
  (`λ^{st+j}`, `s` rules per table) gives `sT − 1`.
- `FrontLoaded.lean`: the front-loaded sumcheck (`front_loaded.rs`, SWIRL
  2.7.3). A table of `n_t < N` variables is padded by `Π_{j ≥ n_t} x_j`, which
  keeps its sum (`cubeSum_pad`), and is evaluated at the prefix `r_{<n_t}`.
  Both are what the Rust does. A false claim passes with probability at most
  `(D + N·d)/|K|`.
- `GkrLockstep.lean`: lockstep GKR (`gkr_lockstep.rs`). A step batches the
  active trees with `μ`, one sumcheck at the common point, each tree descending
  one layer (degree 3) or two (`GkrLadder::Double`, degree 5, `c₁` and `c₂`,
  the line through each half then the line through the two). A false claim
  survives a step with probability at most `((2A − 1) + ℓ·deg + lay)/|K|`,
  `lay` 1 or 2 the most layers a tree descends in the step (with one tree and
  one layer, `Gkr.layer_sound`'s `1 + 3ℓ + 1`), and the ladder adds the steps
  up. Each step replaces the point by `(c₁[, c₂], ρ)`, `ρ` new, so a tree
  that reaches its leaves keeps the point of that step, not a suffix of the
  final one. The schedule (which trees are active, how each descends) and how
  one step's claims feed the next are hypotheses of `ladder_sound`, not
  derived from the heights.
- `Argue.lean`: the group's sumcheck. Each table has `k` bus pairs (`k = 1`
  the global bus; `k = 2` in a group with local interactions, under the
  default `B3_BASE_LOCAL_DEFAULT`), and the sumcheck is
  `Σ_t λ^{(2k+1)t}·[eq(ξ_{<n_t},·)·C_t + Σ_i (λ^{1+2i}·eq(ρ_{t,i},·)·N_{t,i} +
  λ^{2+2i}·eq(ρ_{t,i},·)·D_{t,i})]`: stride 3 (`[C, N, D]`) or 5
  (`[C, N, D, N^L, D^L]`). `ρ_{t,i}` is the row part (suffix) of pair `i`'s
  leaf point and `N_{t,i}, D_{t,i}` its interaction sides weighted by
  `eq(s_{t,i}, j)`, `s_{t,i}` the slot part (prefix); a table with no
  interaction in a class has zero sides and the claim `(0, 0)`. A leaf claim
  is the sum of `eq(ρ,·)·N` over the rows (`mle_leaves`), so a false leaf
  claim or a row that breaks a constraint passes with probability at most
  `(N + ((2k+1)T − 1) + N·(d+1))/|K|`, plus `m/|K|` for `β` in
  `sound_witness`, which concludes `witness.Constraints` and true leaf claims.
  That is the check `Gkr.lean` took as a hypothesis ("the claim on the leaves
  is checked").
- `Chunks.lean`: `GkrPack::Chunks`, the default (`GkrPack::PRODUCTION`). A
  table cut into `c ≤ 2^ℓ` chunks leaves one claim per chunk at a common point
  `P`; `combine_chunk_claims` combines them with `s'` into the whole tree's
  claim at `s' ‖ P`, the missing chunks counted as padding (`p ≡ 0`,
  `q ≡ 1`). It is `mle_append` (`combine_holds`), and a false chunk claim
  survives for at most `ℓ/|K|` of the `s'` (`sound`).

Eight more files put the pieces together:

- `Ladder.lean`: the ladder's schedule, `ladder_steps` in Rust. Step `i`
  starts on layer `2i`; the active trees are those taller than `2i`, in the
  bin's order; a tree descends two layers if it is at least `2i + 2` tall and
  one otherwise. `state` is what the verifier holds after `i` steps (the common
  point, each active tree's values, the claim each finished tree was left
  with at its step's point, shared by the trees of its height), so
  `ladder_sound`'s `Good`, `hbad` and `hnext` hold by construction and
  `ladder_steps_sound` has no hypothesis on the schedule: a false root
  survives `L` steps with probability at most
  `Σ_i ((2A_i − 1) + 2i·deg_i + lay_i)/|K|`. `Tree.ofLeaves` builds a tree
  from its leaves; its root is `Gkr.root` (`ofLeaves_root`).
- `Block.lean`: the block. A cut table's combined claim on `ℓ + (b' + n)`
  variables is the group sumcheck's leaf claim on `(ℓ + b') + n`
  (`combine_argue_holds`, `combine_argue_sound`); the `s'` of all the cut
  tables of a bin, drawn together, catch a false chunk claim but for
  `L/|K|` (`chunks_stage`); a group is a sequence of stages, each with a
  prover that sees the challenges before it and sends each stage's roots
  after them, and its bounds add up (`pipeline_sound`). `class_sound` is one
  class of buses: unbalanced leaves pass the check on the claimed roots for
  at most `(n·L + n)/|K|` of `(α, z)` when the roots are true, and a false
  root is caught by what follows. `block_sound` is the block: `(α, z)` and
  `β` drawn once, the groups on their own forks, the global balance on all
  the groups' outputs after them. If the global leaves do not balance, a row
  breaks a constraint or a local class does not balance, the block is
  accepted with probability at most `((n·L + n) + m + Σ_g ε_g)/|K|`, `ε_g`
  group `g`'s bound (`hgroup`).
- `Group.lean`: a group, end to end. Its layout (rows, chunk and slot bits,
  the chunks built, the bin of each pair, the steps and the trees' order in
  each bin), its sides and its prover. Bin `j`'s stage is its ladder, then the
  `s'` of its pairs: with false outputs it accepts and leaves true leaf
  claims for at most `(Σ_i (…) + cut)/|K|` (`bin_sound`). The bins in
  sequence, then the group's sumcheck: with false outputs or a failing row
  the group accepts for at most the sum (`rest_sound`). With the local class
  (`class_sound` at `(α_g, z_g)`) it is `block_sound`'s `hgroup`
  (`group_sound`).
- `BlockWitness.lean`: the block on a Clean witness. Each interaction is in
  the global class or one group's local class; if every class balances, the
  witness does (`balanced_of_classes`). The Rust tables cover the witness by
  row and by
  component (`Covers`), which holds with several groups, split chips, tables
  Rust omits when empty and BITWISE (no constraints). `witness_block_sound`:
  if the witness does not satisfy `witness.Constraints` and
  `witness.Balanced`, the block is accepted with probability at most
  `((n·L + n) + m + Σ_g ε_g)/|K|`.
- `Slots.lean`: a tree's leaf is a slot of a table (table, pair, chunk and
  slot bits, row): `leafSlot` is injective onto the slots of the class'
  trees, so interactions at distinct table slots, with `0/1` on the other
  slots, are `Gkr.Placed` in the trees, whatever the bins' order
  (`placed_pull`).
- `EndToEnd.lean`: `witness_block_sound` with every group running
  `Group.lean`'s verifier, so `hgroup` and `hglobal` are theorems
  (`block_e2e`). Each group's prover also sees the other groups'
  challenges, since Rust's forks depend only on `(α, z, β)` and the group.
  The global check is Rust's, against what the tables owe COMMIT for the
  published bytes (`OutputCheck`, zero with no output); on the true roots
  it is LogUp on the global class, the verifier's pushes included
  (`global_passes`). `spec_e2e` ends at Clean: for an ensemble sound for
  `logUpUpTo N` whose trees have fewer than `p/N` leaves (`leafCount`, which
  bounds the interactions), a public input that fails the ensemble's `Spec`
  is accepted with at most the same probability plus `Σ_g rounds_g/|K|`,
  the fixed-column check (`FixedCheck`, `card_fixed_le`). What is left as
  hypotheses, when the fixed columns are the verifier's, is what the data
  are: the prover's data are a Clean witness, each interaction at its own
  slot of the tables with `0/1` on the others (`Slotted`, which gives the
  trees' `Gkr.Placed` and `Chunks.Padded`, `Slots.lean`) and its rows
  covered by Rust's (`Covers`); the tables' degree; every tree fits in its
  bin's steps; the verifier publishes `out` (`Publishes`); and WHIR and
  Fiat-Shamir. The ensemble owes the rest: it is sound for `logUpUpTo N`
  (`hsound`) and its Clean heights, not Rust's, meet its `Assumptions`
  (`hassm`); no Clean lookups (`hlookups`); distinct bus ids (`hbus`);
  messages fit in `L` (`hL`), constraints in `m` (`hm`). The theorem is
  about Rust's verifier when `committed` are the fixed columns the prover
  commits; nothing in it ties them to `rows`. The bins may be in any order
  (`loc`); Rust runs the local ones first, so an instance numbers them
  first.
- `Static.lean`: `Fixed` and `StaticLookupChannel`. Rust commits BITWISE as
  `2^n` rows of fixed columns and a multiplicity column; the model has one
  row of multiplicities (`countedPushStatic`). If the verifier's own columns
  spell the static table, the committed table's leaves add up message by
  message to the idealized provider's, except with probability `n/|K|` over
  the fixed-column check (`static_sound`). It is not in `spec_e2e`'s chain:
  there `card_fixed_le` counts wrong fixed columns, and with the verifier's
  columns BITWISE's rows are slots of `Slotted` like any table's.
- `Chips.lean`: the facts the ensembles owe these theorems. No component of
  `eqLookup` or `LtStaged` uses Clean's lookups (`hlookups`), and both fit
  under the statement checks for counted pulls (`TableBound`, with `2^20 +
  2^20 + 6` and `14` interactions per row set; `eqLookup_fitsUpTo`,
  `ltStaged_fitsUpTo`). These bound Clean's heights; `spec_e2e` bounds the
  interactions by Rust's tree leaves instead (`leafCount`), since Clean has
  one table per component and Rust several per chip.

Signs follow Rust (`multilinear_logup.rs`): `+` for a sender, `−` for a
receiver. `lean_diff` pairs a Rust sender with a Clean pull, so a leaf's
numerator is minus Clean's `signedMult` (`Witness.leafNum`), and COMMIT's
counterparty is a verifier push (`CommitWitness.push`, numerator `−1`).
Balance does not see the sign.

The model covers `verify_block_whir`, the base proof of one block. The
recursion (`prover/src/lfm/`, the LFM machine and the chain of levels that
`verify` checks by default; #1096 replaces it with Route 2) is not modelled.

Hypotheses and gaps: WHIR (the column values at `r` are the committed
columns' extensions) and Fiat-Shamir are assumed. No production constraint
reads a row's neighbour: `all_table_windows_match_captured_ir`
(`prover/src/tests/ood_window_ir_tests.rs`) requires that the only next-row
reads be the LogUp accumulator of the univariate path, so shifted factors and
`claim_reduce` are not needed. `end_exemptions` (`RowDomain::except_last`) is
not used in production and is not modelled. The in-guest emitter is not
modelled. #1096 (open) changes the ladder's schedule and the transcript's
labels, not the relations of a step, and makes `DoubleC2`, which draws `c₂` in
every step, the default; the theorems count challenges without modelling the
transcript, so the relations' bounds hold for both routes, and `Ladder.lean`
follows main's `ladder_steps`. The model always draws `c₂`, as `DoubleC2`
does; `Double` draws it in every step but one with only one-layer relations
(the last step of a bin whose tallest tree has odd height). A one-layer
relation does not read it, so the bound is the same. The partition of the
tables into groups and of the trees into bins are parameters (`Layout`),
not derived from `argue_plan_packed`, which #1096 changes: the theorems hold
for any partition and any order of a bin's trees. The zero-denominator
rejection in Rust looks only at the trees' outputs; with true roots that is
enough, as a root's denominator is the product of its leaves'. LOCAL_BYTES has
no global pair in Rust (rules `[C, N^L, D^L]`); in the model all its
interactions are in its group's local class (`cls`), so it adds nothing to the
global sum. `ξ` has the length of the group's tallest table, global class or
not, which `Argue` allows (`n_t ≤ N`).

## What is intentionally not proven

Scope limits, not bugs. Each is also noted where it applies.

- **The lookups a row makes are assumed, not proven.** Every chip theorem is
  about one row, given that each range check or lookup the row pulls is
  answered correctly. Nothing discharges that for the whole system:
  `eq_rows_correct` is trivially true because `EqLookup` has no ALU consumer, the
  ensembles this branch adds prove `Ensemble.TableSoundness` from providers
  that assume their own answers, and SHIFT has no ensemble. A negative
  multiplicity in an unmodelled table that shares `IS_HALF` (the bug PR #1016
  fixed) leaves every theorem and `lean_diff` green.
- **There is no `lt_rows_correct`.** LT's soundness and completeness do cover
  the deduplicated rows `lt.rs` produces (`μ = 2…255`), but the `ARE_BYTES`,
  `IS_HALF` and `MSB16` providers assume their own answers, so nothing
  concludes about the LT rows of a real trace. See "Counted pulls".
- **The Lean BITWISE table is compared with Rust on 656 sampled rows.** The
  loop over all 2^20 rows compares `generate_bitwise_row` with a Rust
  transcription of `Bitwise.row`, not with Lean.
- **The meaning side is checked only in part.** The ALU guarantee has one
  consumer, `../formal-riscv/`: it proves that the LT, EQ and SHIFT clauses give
  the Sail results of 22 RV64 shift, set-less-than and branch-condition
  instructions, assuming the operands the CPU sends. The CPU is not modelled,
  and the stand-in consumer inside `LtStaged` concludes `True`, so it keeps the
  ensemble theorem from being vacuous without saying anything about meaning.
  "Proved against the spec" means `spec/main@2eaf1f080`, not the `spec/` copy
  in this repository.

## Known differences from the Rust prover

- Every chip whose `μ` the spec types as `Byte` needs the counted treatment LT
  got above. BYTEWISE, MUL and DVRM have it; BRANCH is not modelled yet.
- `isByte` sends `ARE_BYTES[X, 0]`, as every single-byte check in the prover
  does; `spec/src/is_byte.toml` writes `[0, X]`.
- `bytewise.toml` is one of the files where the `spec/` copy in this repository
  and `spec/main` disagree in substance, not only in wording: here `μ` is still
  typed `BaseField` with no range check, while the branch types it `Byte` and
  adds `IS_BYTE[μ]`. The model follows the branch, because an unbounded `μ` on
  the pull side admits no sound bound for counted pulls at all.
- `dvrm.toml` lags in the same way, in two readings the model takes from
  `dvrm.rs` and the newer spec instead: the multiplicities are bytes,
  range-checked through `ARE_BYTES`, and `div_by_zero` pads to `0`, not `1`.
- The `spec/` copy in this repository lags the `spec/main` branch; the spec the
  models follow is that branch at `2eaf1f080` (EQ's `μ` is `Bit` with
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
