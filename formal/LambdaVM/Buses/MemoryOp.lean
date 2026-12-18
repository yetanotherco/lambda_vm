module

public import LambdaVM.Field
public import LambdaVM.Mu
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# MEMORY bus (`BusId::MemoryOp`)

`MEMORY[timestamp, address, value, mem_flags] -> rvd`: CPU's LOAD/STORE dispatch. The
receivers (`prover/src/tables/word_cpu.rs`) are not modelled yet. `Guarantees` asks of them
only that the output is two words, which is what lets a CPU row put a loaded value on `REG`.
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

/-- The output is two words. Nothing yet about which. -/
def Guarantees (m : Msg (F p)) : Prop := m.outLo.val < 2^32 ∧ m.outHi.val < 2^32

def channel : Channel (F p) Msg where
  name := "MEMORY"
  Guarantees m _ := Guarantees m

abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.MemoryOp
