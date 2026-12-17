module

public import LambdaVM.Field
public import LambdaVM.Mu
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# BRANCH bus (`BusId::Branch`, id 17)

`BRANCH[next_pc; pc, offset, register, JALR]` (`spec/src/branch.toml`): the CPU sends the
current `pc`, the jump offset, the register `JALR` uses as its base, and the `JALR` selector;
the BRANCH chip answers with the target. Provided by `Tables/Branch.lean`, pulled by `CPU`
with multiplicity `branch_cond` (`prover/src/tables/cpu.rs`), which is not modelled yet.

The field order is the one the Rust **receiver** sends, `prover/src/tables/branch.rs`:
`[next_pc₀, next_pc₁, pc₀, pc₁, offset₀, offset₁, register₀, register₁, JALR]`. The output
comes first, as in `ALU`. `prover/src/tests/lean_diff.rs` matches interactions as multisets of
fingerprints, so a message in any other order is a different bus entry and the differential
check fails; see `Tables/Bytewise.lean` for the same hazard on `ARE_BYTES`.

## Which spec this is

`spec/main` at `eb00ee1f1`, not the `spec/` copy vendored in this repository. The two disagree
about this chip in substance, the way they do about BYTEWISE: here `μ` is a `Byte` with an
unconditional `IS_BYTE[μ]`, and the check on `next_pc_low[1]` is unconditional too, so the two
`IS_BYTE` calls share one `ARE_BYTES` interaction. The vendored copy types `μ` as a `Bit` and
guards the low-byte check by `μ`, which is not merely older: with that shape a BRANCH row can
carry a **negative** `ARE_BYTES` weight and cancel another table's `μ` bound, which is the
forgery `prover/src/tests/branch_carrier_poc.rs` rejects. The comment on the `ARE_BYTES`
sender in `branch.rs` (`bus_interactions`) records the fix.
-/

namespace LambdaVM.Branch

/-- A `BRANCH` message. Words travel as `(lo32, hi32)` pairs, `jalr` is a single column. -/
structure Msg (F : Type) where
  nextPcLo : F
  nextPcHi : F
  pcLo : F
  pcHi : F
  offsetLo : F
  offsetHi : F
  registerLo : F
  registerHi : F
  jalr : F
deriving ProvableStruct

/-- The next `pc` of a jump: the base (`register` when `JALR`, `pc` otherwise) plus the offset
modulo `2^64`, with the least significant bit cleared.

`/ 2 * 2` is the bit-clear on naturals. The ISA only requires it for `JALR`, but the chip
clears it for every jump, which is sound because branch and `JAL` targets are even anyway.
That is also what keeps a BRANCH row from ever writing `next_pc = 1`, the padding `pc` the
verifier pins; `MASK_254` in `branch.rs` relies on it, and the chip cannot state it here because no
CPU is modelled. -/
def branchResult (jalr pc offset register : ℕ) : ℕ :=
  ((if jalr = 1 then register else pc) + offset) % 2^64 / 2 * 2

/-- What a puller learns in soundness, and what an honest puller must show in completeness.

The premises are the `[[assumptions]]` of `branch.toml`: the words the caller must have range
checked. **Both limbs of each**, including `offset` — the spec's assumption for `offset` is
written without an `iter`, so it literally covers one limb of a two-limb value, while `pc` and
`register` carry `iter = ["i", 0, 1]`. That is a defect of the prose, not of the chip: the
value is the CPU's `imm`, already sign-extended to 64 bits before it is sent
(the module doc of `branch.rs`, `cpu.rs` sends `IMM_0`/`IMM_1`), so two full words is the right reading.

`JALR` is **not** a premise. `branch.toml` lists `IS_BIT<JALR>` under `[[assumptions]]`, but
the chip also constrains it — it is the fifth constraint of `BranchConstraints`,
`JALR·(1 − JALR)` — so the chip discharges it itself and a puller gets it as a conclusion,
outside the range premises, since the chip's constraint does not depend on them.
This follows the rule stated in `Buses/Alu.lean`: a clause assumes what the caller checks, and
concludes what the chip checks. -/
def Guarantees (m : Msg (F p)) : Prop :=
  IsBool m.jalr ∧
  (m.pcLo.val < 2^32 → m.pcHi.val < 2^32 →
    m.offsetLo.val < 2^32 → m.offsetHi.val < 2^32 →
    m.registerLo.val < 2^32 → m.registerHi.val < 2^32 →
      m.nextPcLo.val < 2^32 ∧ m.nextPcHi.val < 2^32 ∧
      dword m.nextPcLo m.nextPcHi
        = branchResult m.jalr.val (dword m.pcLo m.pcHi) (dword m.offsetLo m.offsetHi)
            (dword m.registerLo m.registerHi))

def channel : Channel (F p) Msg where
  name := "BRANCH"
  Guarantees m _ := Guarantees m

/-- The counted spelling, which is the one the model agrees on for this bus.

`μ` is a `Byte` here, so the chip pushes with `emitUpTo muMax` rather than `pushIf`: one
deduplicated BRANCH row answers up to 255 jumps. The `CPU`, not modelled yet, pulls each one
with `branch_cond`, which is a bit. `Channel.counted N` is a
different `RawChannel` for each `N` and `Channel.toRaw` is a different one again, all three
under the name `"BRANCH"`; `Buses/Canonical.lean` is where the model records which one is
canonical, and `unique_channel_names` is what would reject a second spelling. -/
abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.Branch
