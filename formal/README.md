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
- `LambdaVM/Templates/` — the constraint templates of the spec as helpers
  (`isBit`, `isByte`, `areBytes`, `add`, `sub`), each with a `FormalAssertion`
  whose `Spec` is the template's meaning taken from `spec/src/*.toml`:
  `IsBit.circuit`, `IsByteCheck.circuit`, `AreBytesCheck.circuit`, `Add.circuit`.
  The chips call `isBit`, `add` and `sub`; no chip calls `isByte` or `areBytes`
  yet (SHIFT pulls `ARE_BYTES` directly).
- `LambdaVM/AluOp.lean` — the `alu_op` descriptors of `types.rs`, one enumeration
  for the `opsel` of BYTE_ALU and the low bits of the ALU flag byte.
- `LambdaVM/StaticLookup.lean` — `StaticLookupChannel`: a table the verifier
  knows, given as a list of rows, with `guarantees_iff` relating the list to the
  semantic reading of a row, and `toChannel` for the components that read it.
  Clean main replaced its own `StaticLookupChannel` by `Air.Flat.Lookup`, whose
  rows are witness programs of the row index, so the structure lives here.
- `LambdaVM/Buses/` — the buses that are not static tables. `Alu.lean` is the
  unified ALU bus: message layout as in `BusId::Alu` and one `Guarantees` clause
  per `opsel` (LT, EQ, SHIFT and the toy MIN of the counted-pulls PoC), each
  taking as hypotheses the `IS_WORD` assumptions of its chip's spec (LT: the low
  words; EQ: all four words; SHIFT: none; MIN: all four). The flag byte is read
  as a natural, so a chip pushing with one `opsel` discharges the other clauses
  by `omega`.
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
  the `μ` columns of BITWISE), and `eqLookup` chains the IS_HALF provider, the
  ZERO provider and the EQ chip in dependency order. `eq_rows_correct` states
  that, for any witness whose constraints hold and whose channels balance,
  every EQ row with `μ = 1` and range-checked operands carries the equality
  bit. The ensemble has no ALU consumer yet (the CPU is not modelled), so
  balance on the ALU channel forces `μ = 0` on every EQ row and the theorem is
  trivially true. That IS_HALF → ZERO → EQ compose is shown by `eqLookup`
  itself, which only type-checks as a `SoundEnsemble` because every channel is
  finished before the tables that pull from it; the theorem says something
  about active rows once a component pulls from ALU. `LtStaged.lean` and
  `CountedSameBus.lean` are the counted-pulls ensembles (see below).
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
- `LambdaVM/Tables/MinToy.lean` — MIN, a toy ALU operation with the shape of
  DVRM: it pulls an LT result on the ALU bus and pushes its own result on the
  same bus. Not an RV64IM operation; it stands in for DVRM until DVRM is
  modelled.

## Lessons for big chips (from SHIFT)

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

## Differential check against the Rust prover

The Lean circuits are hand transcriptions of `prover/src/tables/*.rs`. The check
that they are the same polynomials and the same bus interactions is mechanical:

1. `lake env lean --run LambdaVM/Export.lean` writes `export/{lt,eq,shift}.json`:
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

- SHIFT: 22 constraints and 17 interactions, exact match.
- LT: 6 constraints and 10 interactions, exact match, with `μ` a byte as in
  `lt.rs`.
- BITWISE: same size, all 2^20 rows, 656 sampled rows and 8 channels (10 Rust
  receivers), exact match.

EQ is not enforced: `lean_diff_eq` was removed in #1014. Until it returns, EQ's
5 constraints and 6 interactions match `eq.rs` by reading only, and
`export/eq.json` is written but not compared with Rust.

The check compares polynomials, not zero sets: it caught `μ·(μ − 1)` versus
`μ·(1 − μ)` in EQ, which is why the Lean bit constraints use the spec's form.

`export/` is a committed artifact; `.github/workflows/formal.yml` builds
`formal/`, re-runs the export and fails if it differs, on every PR that touches
`formal/`.

## Counted pulls (`μ ∈ [0, 255]`)

After PR #1016 a deduplicated row pulls its range checks with multiplicity `μ`,
`μ` a byte. Clean's typed channel grants the guarantee to a pull of multiplicity
`1` only, and requires every pull to carry `0` or `1`; any other nonzero
multiplicity is a requirement the row cannot meet.
`LambdaVM/Channels/Counted.lean` is this model's own generalisation. It is **not**
the channel LT and CMIN pull on — those use the fork's `Channel.counted`, whose
semantics differ; see the comparison at the end of this section.

- `countedCharged N channel` grants the guarantee to a pull of `1, …, N` and
  charges every other nonzero interaction, mirroring `Channel.toRaw`.
  `Counted.pullIf`/`Counted.emit` are its circuit operations, with
  `ExplicitCircuits` instances so elaboration works. The name keeps it apart from
  the fork's `Channel.counted`, which this model also pulls on and which treats an
  out-of-range pull differently; the table at the end of this section is the
  comparison. Clean has its own `Channel.pullIf`, named below, and they are not
  the same function.
- `exists_push_of_pull` and `consistent` are Clean's lemmas for this channel.
  Their balance premise is `N · length < char F`. Clean's `BalancedInteractions`
  carries no length bound of its own: the bound is the `fits` of the `Balance`
  the ensemble is checked against, and reaches soundness as the
  `InteractionsFit` premise of `TableSoundness`. For `Balance.logUp`, `fits` is
  `count < char F`.
- `not_consistent` shows that Clean's `BalancedInteractions` is too weak a
  premise for a counted channel (the field-sum premise of `consistent` cannot be
  replaced by it): for `2 ≤ N ≤ 255`
  over Goldilocks, one pull of `N` and one pull of `1` on a message outside the
  table satisfy `BalancedInteractions` — Clean counts the pull of `N` as a push
  of the message, so the pull of `1` is matched — while the counted channel
  reads both as pulls and the guarantee of the second is false. So
  `RawChannel.Consistent` is false and the channel cannot be finished in a
  `SoundEnsemble`. With `N = 1` the channel is `Normal`, as in Clean.
- `Demo.circuit` is the shape of a dedup row: `ARE_BYTES[μ, 0]` then a counted
  `IS_HALF` pull with multiplicity `μ`. The counted channel sits in
  `channelsWithRequirements`: an out-of-range `μ` is only ruled out by the byte
  guarantee, which lawfulness does not see but soundness does.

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

- `Tables/Lt.lean` pulls `IS_HALF` and `MSB16` with multiplicity `μ` through
  `Channel.counted 255`, bounded by its own pull of `ARE_BYTES[μ, 0]`, exactly
  as `lt.rs`.
- `Ensembles/LtStaged.lean` proves `tableSoundness`, that is
  `Ensemble.TableSoundness (Balance.logUpUpTo 255)` for the LT ensemble,
  finishing `ARE_BYTES` before the counted `IS_HALF` and `MSB16` and those
  before ALU. Its second half adds MIN, which pulls LT and pushes MIN on the
  ALU bus: ALU is finished in two stages, the non-MIN messages first and the
  MIN messages after.
- `Ensembles/CountedSameBus.lean` (CMIN) does the same with the ALU bus itself
  counted: a row answers `μ` identical MIN requests, the full shape of DVRM.

What the MIN halves conclude about rows: `MinToy.RowSpec`, that a MIN row with
range-checked operand limbs carries `out = min(a, b)` as a 64-bit unsigned
value — on every row, since MIN pulls its LT answer unconditionally; and
`CountedMin.RowSpec`, the same for a CMIN row, guarded by `μ ≠ 0` because that
row pulls its LT answer `μ` times and a `μ = 0` row pulls nothing. The provider
and consumer stand-ins conclude `True`, which is what the next paragraphs are about.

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
in the file derives that from a row of BITWISE. `CountedSameBus` reuses those
two components, so the LT answers it feeds to CMIN are assumed in the same way.

Both ensembles also carry a consumer of the ALU bus (`consumer` and
`countedConsumer` in `LtStaged.lean`), and that stand-in is not a concession. A
pull gains the channel's guarantee instead of owing it, so a consumer assumes
nothing on the soundness side; what the honest prover must know — that it pulls
a message the bus really answers — is a `ProverAssumptions`, which only
completeness may use. Without a consumer the bus would carry pushes and no
pulls at all, a balanced witness would have to send every `μ` on it to zero, and
every row spec guarded by `μ ≠ 0` would hold vacuously: `LT.RowSpec` in
`LtStaged.tableSoundness`, `CountedMin.RowSpec` in `CountedMin.tableSoundness`.
`MinToy.RowSpec` carries no such guard, so it does not depend on this.

`EqLookup`, already in the model (PR #1027), is the contrast. Its `pushStatic` emits the
entries of a real `StaticLookupChannel` and proves the guarantee from
membership in the table, so `eq_rows_correct` discharges `witness.Assumptions`
outright — "no component assumes anything" — and states a conclusion about
rows: every EQ row with `μ = 1` and range-checked operands carries the
equality bit. There is no `lt_rows_correct`. Writing one needs `pushStatic`,
or a counted analogue of it, behind LT's three range checks, and this branch
has neither. What `LtStaged` and `CountedSameBus` do establish is that the
staged finishing order admits counted pulls, which is what they were written
for.

`Channels/Counted.lean` above predates the fork, and its `countedCharged` is a
different channel from the fork's, not a copy. They part on what a pull of an
out-of-range multiplicity costs:

| | out-of-range pull |
|---|---|
| this file (`countedCharged`) | `mult ≠ 0 → ¬ IsPull N mult → Guarantees` — charged like a push: the row must justify the message |
| the fork (`Channel.counted`) | `mult = 0 ∨ CountUpTo N mult` — forbidden: a range obligation the row must discharge |

LT, MIN and CMIN are all on the fork's. This file's channel has one consumer,
`Demo.circuit`, and keeping it is deliberate: its `not_consistent` is the reason
the fork's balance carries the `N * count` bound, and its `consistentUpTo` shows
the channel is consistent under the fork's `BalancedUpTo N`. Nothing else uses it.

Moving LT onto the counted channel has one structural cost: **LT cannot share an
ensemble with EQ or SHIFT.** `Channel.counted` keeps the base channel's name
(`name := channel.name`), so `Bitwise.IsHalf.counted 255`, which `Tables/Lt.lean`
pulls, and `Bitwise.IsHalf.toRaw`, which `Tables/Eq.lean` and `Tables/Shift.lean`
pull through Clean's `Channel.pullIf`, are two different `RawChannel`s both
called `IS_HALF`, and `Ensemble.unique_channel_names` rejects a `tables` list
holding both. `MSB16` is
the same. A combined ensemble would have to put EQ and SHIFT on the *same*
counted channel LT uses, at `N = 255`. Dropping them onto `Channel.counted 1`
would not do: it keeps the base name too, so it collides with `Channel.counted
255` for exactly the reason above, and the pinned fork has no lemma collapsing it
to the plain channel either. EQ and SHIFT reach the channel through Clean's
`Channel.pullIf`, so moving them is a proof obligation about their rows, not a
rename. No ensemble
here needs it yet: `LtStaged` and `CountedSameBus` hold LT and its toy MIN only.

## What is intentionally not proven

Scope limits, not bugs. Each is also noted where it applies.

- **The lookups a row makes are assumed, not proven.** Every chip theorem is
  about one row, given that each range check or lookup the row pulls is
  answered correctly. Nothing discharges that for the whole system:
  `eq_rows_correct` is trivially true because no ALU consumer is modelled, the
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
  instructions, assuming the operands the CPU sends. The CPU is not modelled.
  "Proved against the spec" means `spec/main@2eaf1f080`, not the `spec/` copy
  in this repository.

## Known differences from the Rust prover

- Every chip whose `μ` the spec types as `Byte` (MUL, DVRM, BRANCH, BYTEWISE)
  needs the counted treatment LT got above; none of them is modelled yet.
- `isByte` sends `ARE_BYTES[X, 0]`, as every single-byte check in the prover
  does; `spec/src/is_byte.toml` writes `[0, X]`.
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
