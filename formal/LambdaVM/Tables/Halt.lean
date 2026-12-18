module

public import LambdaVM.Buses.Ecall
public import LambdaVM.Buses.Memw
public import LambdaVM.Buses.Reg
public import LambdaVM.Buses.RegChain
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# HALT (`prover/src/tables/halt.rs`)

One row: the exit call. It receives `ECALL[timestamp, 93]`, finalizes the general-purpose
registers through `MEMW` at `2^32 − 1` (x1–x31 written to zero, except x10, which is *read*
with old value zero: a non-zero exit code does not balance), and bridges the `pc` chain on
`REG`: it consumes the last `next_pc` at `T + 1` and produces the sentinel `pc = 1` at the
same timestamp, which the padding rows then carry to REGISTER's final token.

No constraints. Everything the chip says is in its 34 interactions, so there is no row
statement to prove; what the bridge means is a fact about the `REG` chain
(`Buses/TokenChain.lean`).
-/

namespace LambdaVM.HALT

/-- `halt.rs`'s four columns: the call's timestamp and the halting instruction's `next_pc`. -/
structure Row (F : Type) where
  ts0 : F
  ts1 : F
  pc0 : F
  pc1 : F
deriving ProvableStruct

/-- `HALT_TIMESTAMP`, after every CPU access. -/
def haltTimestamp : ℕ := 2 ^ 32 - 1

/-- `ECALL 93`, `sys_exit`. -/
def sysExit : ℕ := 93

/-- The sentinel `pc` the bridge produces: odd, so no instruction sits there. -/
def sentinelPc : ℕ := 1

/-- The `MEMW` request that writes zero to the register at word address `addr`. -/
def zeroize (addr : ℕ) : Var Memw.Req (F p) :=
  { isRegister := 1
    address := ⟨((addr : F p) : Expression (F p)), 0⟩
    value := #v[0, 0, 0, 0, 0, 0, 0, 0]
    timestamp := ⟨((haltTimestamp : F p) : Expression (F p)), 0⟩
    write2 := 1
    write4 := 0
    write8 := 0 }

/-- `T + 1`, where the bridge sits. -/
def bridgeTs (r : Var Row (F p)) : Expression (F p) := r.ts0 + 4294967296 * r.ts1 + 1

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- ECALL[timestamp, 93], received from the CPU row that halts
  Ecall.channel.emitUpTo muMax 1 ⟨r.ts0, r.ts1, ((sysExit : F p) : Expression (F p)), 0⟩
  -- x1..x9 and x11..x31 are zeroized
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 2)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 4)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 6)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 8)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 10)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 12)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 14)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 16)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 18)
  -- x10 is read, with old = 0: the exit code is zero
  Memw.readChannel.pullUpTo muMax 1 ⟨#v[0, 0, 0, 0, 0, 0, 0, 0], zeroize 20⟩
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 22)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 24)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 26)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 28)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 30)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 32)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 34)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 36)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 38)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 40)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 42)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 44)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 46)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 48)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 50)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 52)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 54)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 56)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 58)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 60)
  Memw.writeChannel.pullUpTo muMax 1 (zeroize 62)
  -- the pc bridge on x255: consume the last next_pc, produce the sentinel
  Reg.channel.pullUpTo muMax 1 ⟨255, bridgeTs r, ⟨r.pc0, r.pc1⟩⟩
  Reg.channel.emitUpTo muMax 1
    ⟨255, bridgeTs r, ⟨((sentinelPc : F p) : Expression (F p)), 0⟩⟩

/-! ## The row on the `REG` chain -/

section Chain
open TokenChain RegChain

/-- `T + 1` on a row. -/
def Row.bridgeTs (r : Row (F p)) : F p := r.ts0 + 4294967296 * r.ts1 + 1

/-- The bridge: the last `next_pc` token in, the sentinel out, at one timestamp. -/
def Row.bridge (r : Row (F p)) : Access (Reg.Msg (F p)) :=
  ⟨⟨255, r.bridgeTs, ⟨r.pc0, r.pc1⟩⟩, ⟨255, r.bridgeTs, ⟨((sentinelPc : ℕ) : F p), 0⟩⟩⟩

lemma ne_of_name {a b : RawChannel (F p)} (h : a.name ≠ b.name) : a ≠ b :=
  fun e => h (congrArg RawChannel.name e)

/-- **The row's `REG` tokens**: one access, the bridge. -/
theorem reg_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p)) :
    let I := ((main rv).operations n).interactionValuesWith Reg.channelC env
    activeMessages I .push = [ofMsg (eval env rv : Row (F p)).bridge.new] ∧
    activeMessages I .pull = [ofMsg (eval env rv : Row (F p)).bridge.old] ∧
    ∀ i ∈ I, IsBool i.mult := by
  obtain ⟨_, _, _, _⟩ := rv
  have n1 : Ecall.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Ecall.channel, Reg.channel])
  have n2 : Memw.writeChannel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Memw.writeChannel, Reg.channel])
  have n3 : Memw.readChannel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Memw.readChannel, Reg.channel])
  simp only [circuit_norm, main]
  simp only [n1, n2, n3, Reg.channelC, ↓reduceIte, List.map_cons, List.map_nil, bridgeTs]
  simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
    Row.bridge, Row.bridgeTs]
  simp [circuit_norm, explicit_provable_type, IsBool, ofMsg, sentinelPc]

/-- The bridge is lawful when the `pc` it consumes is not the sentinel. A real `next_pc` is
even, which is the ensemble's to show: it comes from `DECODE`'s even addresses and BRANCH's
cleared low bit. -/
theorem bridge_lawful {r : Row (F p)} (h : ¬ (r.pc0 = 1 ∧ r.pc1 = 0)) :
    Lawful reg clock r.bridge :=
  lawful_bridge rfl rfl (fun ⟨_, h0, h1⟩ => h ⟨h0, h1⟩)
    ⟨rfl, by simp [sentinelPc], rfl⟩

end Chain

end LambdaVM.HALT
