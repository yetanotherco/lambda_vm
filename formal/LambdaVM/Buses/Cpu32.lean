module

public import LambdaVM.Field
public import LambdaVM.Mu
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# CPU32 bus (`BusId::Cpu32`)

`CPU32[timestamp, pc, half_instruction_length]`: CPU hands a `*W` instruction to the CPU32
table (`Tables/Cpu32.lean`), which reads the registers, computes and writes back on its own.
`Guarantees` is `True`: a CPU row that delegates learns nothing from the pull, only that a
CPU32 row answered it.
-/

namespace LambdaVM.Cpu32

/-- In `cpu.rs`'s order: the timestamp as two limbs (the high one is the constant `0`), `pc`
as two words, the half length. -/
structure Msg (F : Type) where
  tsLo : F
  tsHi : F
  pcLo : F
  pcHi : F
  halfLen : F
deriving ProvableStruct

def channel : Channel (F p) Msg where
  name := "CPU32"
  Guarantees _ _ := True

abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.Cpu32
