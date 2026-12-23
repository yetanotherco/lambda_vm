module

public import LambdaVM.Field
public import LambdaVM.Mu
public import LambdaVM.Templates.Add
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# REG bus (`BusId::Reg`)

`REG[reg, ts, value]` (`spec/src/signatures.toml`, tag `REG`, typed
`["Byte", "BaseField", "DWordWL"]`): a register number, a timestamp, and the register's
64-bit value as two 32-bit limbs.

Like `KECCAK` and unlike every lookup bus here, this one has **no table and no output**.
Its four users all push and pull on it, and balance is the entire content: a message
`(reg, ts, value)` that one chip pushes is the same message another pulls, so the register
file is threaded through the proof as a chain of timestamped tokens rather than stated
anywhere. REGISTER opens the chain and closes it; `cpu.rs`, `halt.rs` and
`register_residual.rs` are the links.

So `Guarantees` is `True`, deliberately, for the reason `Buses/Keccak.lean` gives at length:
a puller learns nothing because the pushers prove nothing. What is true of a register's
history is a fact about the ensemble's balance, not about one message.

## Direction, and the Rust names for it

`register::inrow::bus_interactions` sends the initial value with `BusInteraction::receiver`
and the two final ones with `BusInteraction::sender`. That is the logUp convention the whole prover uses -- the
side that *answers* is the receiver -- and it reads backwards here, where neither side
answers. `Tables/KeccakRc.lean` and `Buses/Branch.lean` say the same about their own buses.

## Which spec this is

`zf/spec-update` at `402ad9389` (PR #1049), and **only** that revision: `register.toml` exists
nowhere else. The vendored `spec/` copy has `memw_register.toml` and `spec/main` at `eb00ee1f1`
has `reg_read.toml` and `reg_write.toml`, both of an architecture the prover no longer has.
For this bus the newest revision is not merely the newest, it is the only one that describes
the chip in `prover/src/tables/`.

The `REG` signature itself is new in the PR: neither older revision declares the tag. The
model follows the PR and the `.rs`, which agree.
-/

namespace LambdaVM.Reg

/-- A `REG` message: the register number, the timestamp, and the value as `(lo, hi)`. -/
structure Msg (F : Type) where
  reg : F
  ts : F
  value : DWordWL F
deriving ProvableStruct

/-- Nothing. A pull is matched by a push that proves nothing, so it grants nothing. -/
def Guarantees (_m : Msg (F p)) : Prop := True

def channel : Channel (F p) Msg where
  name := "REG"
  Guarantees m _ := Guarantees m

/-- The counted spelling. Every multiplicity on this bus is `1` or a bit -- REGISTER's are
`1`, `is_pc` and `1 − is_pc`, `cpu.rs` uses its flags and `1` for the pc, `halt.rs` uses
`1`, and `register_residual.rs` the sum of its three selectors, a bit by its own constraint --
so `pushIf`/`pullIf` would do. It is still
spelled `counted muMax`, the spelling `Buses/Canonical.lean` holds for the other chip-to-chip
buses, because a second spelling of a bus is a second channel under one name, which no
ensemble can hold. See `Buses/Branch.lean`. `REG` is not in `modelChannels` yet, and
REGISTER, having no `circuit`, has no `canonical` check: that entry comes with the first
ensemble that holds the bus. -/
abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.Reg
