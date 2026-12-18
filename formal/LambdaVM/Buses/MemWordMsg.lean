module

public import LambdaVM.Buses.MemWord

@[expose] public section

/-!
# MEM_WORD_MSG bus (`BusId::MemWordMsg`)

A chip's request for one aligned word of RAM, answered by MEMW_W
(`prover/src/tables/word_memory.rs`). Two shapes under one bus id, told apart by a leading
kind constant: a write `(1, address, timestamp, new)` and an access
`(0, address, timestamp, old, new)`. An `Ensemble` holds one channel per name, so the access
is named `MEM_WORD_ACCESS`; `lean_diff.rs` maps both names to the one bus id.

The requesters are not modelled. An access is told the old word is two 32-bit halves.
-/

namespace LambdaVM.MemWordMsg

/-- `MESSAGE_WRITE`. -/
def kindWrite : ℕ := 1

/-- `MESSAGE_ACCESS`. -/
def kindAccess : ℕ := 0

structure Write (F : Type) where
  kind : F
  addrLo : F
  addrHi : F
  ts : F
  newLo : F
  newHi : F
deriving ProvableStruct

structure Access (F : Type) where
  kind : F
  addrLo : F
  addrHi : F
  ts : F
  oldLo : F
  oldHi : F
  newLo : F
  newHi : F
deriving ProvableStruct

def writeChannel : Channel (F p) Write where
  name := "MEM_WORD_MSG"
  Guarantees _ _ := True

def accessChannel : Channel (F p) Access where
  name := "MEM_WORD_ACCESS"
  Guarantees m _ := MemWord.IsWord m.oldLo m.oldHi

abbrev writeChannelC : RawChannel (F p) := writeChannel.counted muMax

abbrev accessChannelC : RawChannel (F p) := accessChannel.counted muMax

end LambdaVM.MemWordMsg
