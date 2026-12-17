module

public import LambdaVM.Buses.Reg
public import LambdaVM.Buses.TokenChain

@[expose] public section

/-!
# `REG` tokens as a token chain

`Buses/TokenChain.lean` wants a register and a clock that every access moves forward. On
`REG` the register is the message's first element and the clock is its timestamp, read as a
natural, with one tie broken: HALT consumes the last `pc` token and produces the sentinel
`pc = 1` at the same timestamp, so the sentinel counts as later.

The two lemmas here are what a chip owes the chain. `lawful_of_step` is every slot of
`cpu.rs` and every row of `register_residual.rs`: a range-checked step. `lawful_bridge` is
HALT. The first reads the consumed timestamp as a natural, which needs it small: a consumed token
is a produced one, by balance, and a produced token's timestamp is verifier-known.
-/

namespace LambdaVM.RegChain
open TokenChain

/-- The sentinel `pc` token HALT produces: `x255` holding `1`. -/
def Sentinel (m : Reg.Msg (F p)) : Prop := m.reg = 255 ∧ m.value.lo = 1 ∧ m.value.hi = 0

instance (m : Reg.Msg (F p)) : Decidable (Sentinel m) := by unfold Sentinel; infer_instance

def reg (m : Reg.Msg (F p)) : ℕ := m.reg.val

/-- Twice the timestamp, plus one on the sentinel. -/
def clock (m : Reg.Msg (F p)) : ℕ := 2 * m.ts.val + if Sentinel m then 1 else 0

/-- A step whose predecessor is a halfword or two moves the timestamp forward on naturals,
as long as the old one is not near `p`. -/
lemma val_lt_of_step {old new : F p} (ho : old.val < 2^61)
    (hd : (new - 1 - old).val < 2^32) : old.val < new.val := by
  have e : new = ((old.val + 1 + (new - 1 - old).val : ℕ) : F p) := by
    push_cast; simp only [ZMod.natCast_zmod_val]; ring
  have hv := congrArg ZMod.val e
  rw [ZMod.val_natCast_of_lt (lt_of_lt_of_le (by omega : _ < 2^62) (by decide : 2^62 ≤ p))] at hv
  omega

/-- A range-checked step is a lawful access: the same register, a later token. -/
lemma lawful_of_step {old new : Reg.Msg (F p)} (hreg : old.reg = new.reg)
    (ho : old.ts.val < 2^61) (hd : (new.ts - 1 - old.ts).val < 2^32) :
    Lawful reg clock ⟨old, new⟩ where
  reg := by simp only [reg, hreg]
  step := by
    have := val_lt_of_step ho hd
    simp only [clock]
    split_ifs <;> omega

/-- HALT's bridge is a lawful access: it stays on the timestamp and turns a token that is
not the sentinel into the sentinel. -/
lemma lawful_bridge {old new : Reg.Msg (F p)} (hreg : old.reg = new.reg) (hts : old.ts = new.ts)
    (ho : ¬ Sentinel old) (hn : Sentinel new) : Lawful reg clock ⟨old, new⟩ where
  reg := by simp only [reg, hreg]
  step := by simp [clock, hts, ho, hn]

end LambdaVM.RegChain
