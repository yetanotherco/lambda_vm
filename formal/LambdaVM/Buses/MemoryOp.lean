module

public import LambdaVM.Field
public import LambdaVM.Mu
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# MEMORY bus (`BusId::MemoryOp`)

`MEMORY[timestamp, address, value, mem_flags] -> rvd`: CPU's LOAD/STORE dispatch. The
receivers (`prover/src/tables/word_cpu.rs`) are not modelled yet, so `Guarantees` is `True`:
a CPU row learns nothing about the loaded value from the pull.
-/

namespace LambdaVM.MemoryOp

/-- In `cpu.rs`'s order. The address is `cast(res)`, the value is `rv2`, the output is `rvd`. -/
structure Msg (F : Type) where
  tsLo : F
  tsHi : F
  addrLo : F
  addrHi : F
  valueLo : F
  valueHi : F
  flags : F
  outLo : F
  outHi : F
deriving ProvableStruct

def channel : Channel (F p) Msg where
  name := "MEMORY"
  Guarantees _ _ := True

abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.MemoryOp
