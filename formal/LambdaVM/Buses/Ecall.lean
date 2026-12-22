module

public import LambdaVM.Field
public import LambdaVM.Mu
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# ECALL bus (`BusId::Ecall`)

`ECALL[timestamp, syscall]`: CPU sends the timestamp and `rv1` (`a7`, the syscall number);
HALT and the call tables receive. None of them is modelled yet, so `Guarantees` is `True`.
-/

namespace LambdaVM.Ecall

structure Msg (F : Type) where
  tsLo : F
  tsHi : F
  syscallLo : F
  syscallHi : F
deriving ProvableStruct

def channel : Channel (F p) Msg where
  name := "ECALL"
  Guarantees _ _ := True

abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.Ecall
