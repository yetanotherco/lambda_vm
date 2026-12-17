module

public import LambdaVM.Buses.Reg
public import LambdaVM.Buses.TokenChain
public import Clean.Air.Balance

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

/-! ## From Clean's balance to the chain

`BalancedInteractions` equates pushes and pulls message by message when the multiplicities
are bits, which on `REG` they all are. That is a permutation of the active messages, and with
the bus's interactions sorted into initial tokens, accesses and final tokens it is the
premise of `TokenChain.consumes_latest`. Sorting them is the ensemble's job: it depends on
which tables are there. -/

/-- A `REG` message as the bus carries it. -/
def ofMsg (m : Reg.Msg (F p)) : Array (F p) := (toElements m).toArray

lemma ofMsg_injective : Function.Injective (ofMsg : Reg.Msg (F p) → Array (F p)) := by
  intro a b e
  have h : toElements a = toElements b := Vector.toArray_inj.mp e
  rw [← ProvableType.fromElements_toElements a, ← ProvableType.fromElements_toElements b, h]

/-- On a bus whose multiplicities are bits, balance is a permutation: the messages pushed
are the messages pulled. -/
theorem perm_of_balanced {I : List (Interaction (F p))} (hb : BalancedInteractions I)
    (hbool : ∀ i ∈ I, IsBool i.mult) :
    (activeMessages I .push).Perm (activeMessages I .pull) := by
  refine List.perm_iff_count.mpr fun msg => ?_
  have h := hb.activeCount_push_eq_activeCount_pull_of_isBool msg fun i hi _ => hbool i hi
  rw [← count_activeMessages, ← count_activeMessages] at h
  convert h

/-- **A register read sees the last write**, from balance. `I` is the `REG` interactions of
a proof; `inits`, `accs` and `finis` sort its active pushes and pulls into REGISTER's initial
tokens, the accesses, and REGISTER's final tokens. -/
theorem read_sees_last_write {I : List (Interaction (F p))} (hb : BalancedInteractions I)
    (hbool : ∀ i ∈ I, IsBool i.mult)
    {inits finis : List (Reg.Msg (F p))} {accs : List (Access (Reg.Msg (F p)))}
    (hpush : (activeMessages I .push).Perm ((inits ++ accs.map (·.new)).map ofMsg))
    (hpull : (activeMessages I .pull).Perm ((accs.map (·.old) ++ finis).map ofMsg))
    (hlaw : ∀ a ∈ accs, Lawful reg clock a)
    (hinit : ∀ r T, inits.countP (below reg clock r T) ≤ 1)
    {a : Access (Reg.Msg (F p))} (ha : a ∈ accs) {t : Reg.Msg (F p)}
    (ht : t ∈ inits ++ accs.map (·.new)) (hreg : reg t = reg a.new)
    (hlt : clock t < clock a.new) : clock t ≤ clock a.old :=
  consumes_latest
    ((List.map_perm_map_iff ofMsg_injective).mp
      (hpush.symm.trans ((perm_of_balanced hb hbool).trans hpull)))
    hlaw hinit ha ht hreg hlt

end LambdaVM.RegChain
