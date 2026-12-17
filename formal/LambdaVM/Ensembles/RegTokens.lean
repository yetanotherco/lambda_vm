module

public import LambdaVM.Tables.Register
public import LambdaVM.Tables.MemwR
public import LambdaVM.Buses.RegChain

@[expose] public section

/-!
# REGISTER and MEMW_R on the `REG` chain

What the two tables add to `RegChain.read_sees_last_write`: REGISTER a register's initial
token and its final one, MEMW_R one access a row that is active. `CPU.reg_tokens` and
`HALT.reg_tokens` are the other two users of the bus. Each lemma reads the row's `REG`
interactions off its `main`, filtering every other bus out by name.
-/

namespace LambdaVM
open TokenChain RegChain

private lemma ne_of_name {a b : RawChannel (F p)} (h : a.name ≠ b.name) : a ≠ b :=
  fun e => h (congrArg RawChannel.name e)

namespace REGISTER

/-- The token a row pulls: at `finalPcTs` on the PC row, at the committed `TS` elsewhere. -/
def finalToken (finalPcTs : F p) (r : Row (F p)) : Reg.Msg (F p) :=
  if r.isPc = 1 then finalPcMsg finalPcTs r else finalMsg r

/-- **A row's `REG` tokens**: one initial token pushed, one final token pulled. -/
theorem reg_tokens (finalPcTs : F p) (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hpc : IsBool (eval env rv : Row (F p)).isPc) :
    let I := ((main finalPcTs rv).operations n).interactionValuesWith Reg.channelC env
    activeMessages I .push = [ofMsg (initMsg (eval env rv : Row (F p)))] ∧
    activeMessages I .pull = [ofMsg (finalToken finalPcTs (eval env rv))] ∧
    ∀ i ∈ I, IsBool i.mult := by
  obtain ⟨_, _, _, _, _, isPc, _⟩ := rv
  simp only [circuit_norm, main] at hpc ⊢
  simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
    finalToken, initMsg, finalMsg, finalPcMsg]
  rcases hpc with e | e <;>
    simp [e, circuit_norm, explicit_provable_type, IsBool, ofMsg]

end REGISTER

namespace MEMW_R

/-- The access of an active row: the token at `prev` in, the token at `T` out. -/
def Row.access (r : Row (F p)) : Access (Reg.Msg (F p)) :=
  ⟨⟨r.reg, prevTsVal r, ⟨r.old0, r.old1⟩⟩, ⟨r.reg, tsVal r, ⟨r.val0, r.val1⟩⟩⟩

open Classical in
/-- A row's accesses: one when `μ = 1`, none on padding. -/
noncomputable def Row.regAccesses (r : Row (F p)) : List (Access (Reg.Msg (F p))) :=
  if r.muRead + r.muWrite + r.muKeep = 1 then [r.access] else []

/-- **A row's `REG` tokens.** -/
theorem reg_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (mu (eval env rv : Row (F p)))) :
    let I := ((main rv).operations n).interactionValuesWith Reg.channelC env
    activeMessages I .push = ((eval env rv : Row (F p)).regAccesses.map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((eval env rv : Row (F p)).regAccesses.map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _⟩ := rv
  have n1 : Bitwise.IsHalf.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Bitwise.IsHalf, Bitwise.isHalfTable, Reg.channel,
      StaticLookupChannel.toChannel])
  have n2 : Memw.writeChannel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Memw.writeChannel, Reg.channel])
  have n3 : Memw.readChannel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Memw.readChannel, Reg.channel])
  simp only [Bitwise.IsHalf, StaticLookupChannel.toChannel] at n1
  simp only [circuit_norm, main, isBit, mu] at hmu ⊢
  simp only [n1, n2, n3, Reg.channelC, ↓reduceIte, List.map_nil]
  simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
    Row.regAccesses, Row.access, tsVal, prevTsVal, ts, prevTs]
  -- `e` is rewritten on its own: as a `simp` lemma an equation on a sum loops
  rcases hmu with e | e <;> simp only [circuit_norm, e] <;>
    simp [IsBool, ofMsg, circuit_norm, explicit_provable_type]

/-- An active row's access is lawful, given that the token it consumes is not near `p`. -/
theorem access_lawful {r : Row (F p)} (h : RowSpec r) (hmu : mu r ≠ 0)
    (ho : (prevTsVal r).val < 2^61) : Lawful reg clock r.access := by
  obtain ⟨s, hs1, hs2, hs⟩ := h.2.2.2.2.2 hmu
  refine lawful_of_step rfl ho ?_
  have e : tsVal r - 1 - prevTsVal r = ((s - 1 : ℕ) : F p) := by
    rw [hs, Nat.cast_sub hs1]; push_cast; ring
  show (tsVal r - 1 - prevTsVal r).val < 2 ^ 32
  rw [e, val_natCast_of_lt_two_pow_40 (by simp only [maxStep] at hs2; omega)]
  simp only [maxStep] at hs2
  omega

end MEMW_R

end LambdaVM
