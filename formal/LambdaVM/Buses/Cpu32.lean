module

public import LambdaVM.Field
public import LambdaVM.Mu
public import LambdaVM.Templates.Add
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# CPU32 bus (`BusId::Cpu32`)

`CPU32[timestamp, pc] -> half_instruction_length` (`spec/src/signatures.toml`, typed
`["DWordWL", "DWordWL"]` with a `Byte` output). The main CPU hands a `*W` instruction to the
CPU32 chip over this bus: `cpu.toml` pulls it with multiplicity `word_instr`, and
`prover/src/tables/cpu32.rs` answers it once per active row.

## Direction

`cpu32.rs` sends it with `BusInteraction::receiver`, the prover's logUp convention for the
side that *answers*, and `cpu32.toml` spells the same thing as multiplicity `−μ`. In the
model that is a push. See `Buses/Branch.lean`.

## The wire order

`timestamp` as two limbs, `pc` as two limbs, then the output, five elements in all, in the
order `cpu32.rs` packs them. The CPU side sends `[T, 0]` for the timestamp
(`cpu.toml`, `input = [["arr", "T", 0], "pc"]`): its absolute timestamp fits one limb, so the
high limb it sends is the constant zero.

## Guarantees

`True`. What a `*W` instruction does it does through other buses -- the `MEMW` reads and the
write of `rd`, the `ALU` lookup -- and those are where its effects are accounted for. The one
value that comes back, `half_instruction_length`, is the program's own: the CPU32 row reads it
out of its `DECODE` pull at the same `pc`, and the CPU pulls `DECODE` at that `pc` too. Stating
that here would need the program as a parameter of the bus, for a fact both sides already get
from `DECODE`.

## Which spec this is

`cpu32.toml` in `zf/spec-update` at `402ad9389` (PR #1049). The signature is the same in
`origin/main`; what the PR changes in `cpu32.toml` is the `MEMW` shape and the padding
constraints, which `Tables/Cpu32.lean` follows. See its header.
-/

namespace LambdaVM.Cpu32Bus

/-- A `CPU32` message, in wire order: timestamp, `pc`, then the instruction's half length. -/
structure Msg (F : Type) where
  ts : DWordWL F
  pc : DWordWL F
  halfLen : F
deriving ProvableStruct

/-- Nothing; see the header. -/
def Guarantees (_m : Msg (F p)) : Prop := True

def channel : Channel (F p) Msg where
  name := "CPU32"
  Guarantees m _ := Guarantees m

/-- `counted`: the multiplicity is `μ` on the CPU32 side and `word_instr` on the CPU side,
both bits, so `pushIf` would do -- but a bus is spelled once, for the reason
`Buses/Branch.lean` gives. -/
abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.Cpu32Bus
