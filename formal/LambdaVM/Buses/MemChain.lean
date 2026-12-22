module

public import LambdaVM.Buses.MemWord
public import LambdaVM.Buses.RegChain

@[expose] public section

/-!
# `MEM_WORD` tokens as a token chain

The memory's side of `Buses/TokenChain.lean`, as `Buses/RegChain.lean` is the registers'. The
register is the word's address, both halves, and the clock is the timestamp read as a
natural. No tie to break here: a page mints at timestamp 0 and every access moves forward.

A proof's `MEM_WORD` interactions sort into the initial tokens of the page tables, the
accesses, and the final tokens the page tables consume. Every multiplicity on the bus is a
bit, so balance is a permutation and `TokenChain.consumes_latest` applies.
-/

namespace LambdaVM.MemChain
open TokenChain

/-- The word's address: both halves of the key. -/
def addr (m : MemWord.Msg (F p)) : ℕ := Nat.pair m.addrLo.val m.addrHi.val

def clock (m : MemWord.Msg (F p)) : ℕ := m.ts.val

lemma addr_eq_iff {a b : MemWord.Msg (F p)} :
    addr a = addr b ↔ a.addrLo = b.addrLo ∧ a.addrHi = b.addrHi := by
  simp only [addr, Nat.pair_eq_pair]
  exact ⟨fun h => ⟨ZMod.val_injective _ h.1, ZMod.val_injective _ h.2⟩,
    fun h => ⟨congrArg _ h.1, congrArg _ h.2⟩⟩

/-- A `MEM_WORD` message as the bus carries it. -/
def ofMsg (m : MemWord.Msg (F p)) : Array (F p) := (toElements m).toArray

lemma ofMsg_injective : Function.Injective (ofMsg : MemWord.Msg (F p) → Array (F p)) := by
  intro a b e
  have h : toElements a = toElements b := Vector.toArray_inj.mp e
  rw [← ProvableType.fromElements_toElements a, ← ProvableType.fromElements_toElements b, h]

/-! ## Sorting a proof's `MEM_WORD` interactions -/

/-- The `MEM_WORD` tokens of a row, a table or a proof. -/
structure Tokens where
  inits : List (MemWord.Msg (F p)) := []
  accs : List (Access (MemWord.Msg (F p))) := []
  finis : List (MemWord.Msg (F p)) := []

namespace Tokens

def produced (T : Tokens) : List (MemWord.Msg (F p)) := T.inits ++ T.accs.map (·.new)

def consumed (T : Tokens) : List (MemWord.Msg (F p)) := T.accs.map (·.old) ++ T.finis

/-- The tokens of several rows together. -/
def join (L : List Tokens) : Tokens where
  inits := L.flatMap (·.inits)
  accs := L.flatMap (·.accs)
  finis := L.flatMap (·.finis)

end Tokens

/-- `T` sorts the interactions `I`: every multiplicity is a bit, the active pushes are the
tokens `T` produces and the active pulls the ones it consumes. -/
structure Sorted (I : List (Interaction (F p))) (T : Tokens) : Prop where
  bool : ∀ i ∈ I, IsBool i.mult
  push : (activeMessages I .push).Perm (T.produced.map ofMsg)
  pull : (activeMessages I .pull).Perm (T.consumed.map ofMsg)

lemma Sorted.nil : Sorted [] ({} : Tokens) :=
  ⟨by simp, by simp [activeMessages, Tokens.produced], by simp [activeMessages, Tokens.consumed]⟩

/-- Rows sorted one by one are sorted together. -/
theorem Sorted.flatMap {α : Type*} {l : List α} {f : α → List (Interaction (F p))}
    {g : α → Tokens} (h : ∀ x ∈ l, Sorted (f x) (g x)) :
    Sorted (l.flatMap f) (Tokens.join (l.map g)) := by
  induction l with
  | nil => exact ⟨by simp, by simp [activeMessages, Tokens.join, Tokens.produced],
      by simp [activeMessages, Tokens.join, Tokens.consumed]⟩
  | cons x l ih =>
    have hx := h x (by simp)
    have hl := ih fun y hy => h y (by simp [hy])
    refine ⟨?_, ?_, ?_⟩
    · intro i hi
      rw [List.flatMap_cons, List.mem_append] at hi
      exact hi.elim (hx.bool i) (hl.bool i)
    · rw [List.flatMap_cons, RegChain.activeMessages_append]
      refine (hx.push.append hl.push).trans (List.perm_iff_count.mpr fun m => ?_)
      simp only [Tokens.produced, Tokens.join, List.map_cons, List.flatMap_cons,
        List.map_append, List.count_append]
      omega
    · rw [List.flatMap_cons, RegChain.activeMessages_append]
      refine (hx.pull.append hl.pull).trans (List.perm_iff_count.mpr fun m => ?_)
      simp only [Tokens.consumed, Tokens.join, List.map_cons, List.flatMap_cons,
        List.map_append, List.count_append]
      omega

/-- On a balanced bus the tokens produced are the tokens consumed. -/
theorem Sorted.perm {I : List (Interaction (F p))} {T : Tokens} (hs : Sorted I T)
    (hb : BalancedInteractions I) : T.produced.Perm T.consumed :=
  (List.map_perm_map_iff ofMsg_injective).mp
    (hs.push.symm.trans ((RegChain.perm_of_balanced hb hs.bool).trans hs.pull))

/-- **A memory read sees the last write**, for a proof's sorted `MEM_WORD` interactions. -/
theorem Sorted.read_sees_last_write {I : List (Interaction (F p))} {T : Tokens}
    (hs : Sorted I T) (hb : BalancedInteractions I)
    (hlaw : ∀ a ∈ T.accs, Lawful addr clock a)
    (hinit : ∀ r t, T.inits.countP (below addr clock r t) ≤ 1)
    {a : Access (MemWord.Msg (F p))} (ha : a ∈ T.accs) {t : MemWord.Msg (F p)}
    (ht : t ∈ T.produced) (haddr : addr t = addr a.new)
    (hlt : clock t < clock a.new) : clock t ≤ clock a.old :=
  consumes_latest (hs.perm hb) hlaw hinit ha ht haddr hlt

/-! ## The access of a `MemWord.check` -/

/-- A message's value on a row. -/
def msgAt (env : Environment (F p)) (addrLo addrHi ts lo hi : Expression (F p)) :
    MemWord.Msg (F p) :=
  ⟨addrLo.eval env, addrHi.eval env, ts.eval env, lo.eval env, hi.eval env⟩

open Classical in
/-- What a `MemWord.check` does on a row: one access when `mu = 1`, none on padding. -/
noncomputable def checkAccesses (env : Environment (F p))
    (mu addrLo addrHi ts oldLo oldHi newLo newHi d0 d1 : Expression (F p)) :
    List (Access (MemWord.Msg (F p))) :=
  if mu.eval env = 1 then
    [⟨msgAt env addrLo addrHi (MemWord.prevTs ts d0 d1) oldLo oldHi,
      msgAt env addrLo addrHi ts newLo newHi⟩]
  else []

/-- A check whose consumed timestamp is below the produced one is a lawful access. -/
theorem checkAccesses_lawful {env : Environment (F p)}
    {mu addrLo addrHi ts oldLo oldHi newLo newHi d0 d1 : Expression (F p)}
    (h : mu.eval env ≠ 0 →
      (MemWord.prevTsVal (ts.eval env) (d0.eval env) (d1.eval env)).val < (ts.eval env).val) :
    ∀ a ∈ checkAccesses env mu addrLo addrHi ts oldLo oldHi newLo newHi d0 d1,
      Lawful addr clock a := by
  intro a ha
  unfold checkAccesses at ha
  split_ifs at ha with hm
  · rw [List.mem_singleton] at ha
    subst ha
    refine ⟨addr_eq_iff.mpr ⟨rfl, rfl⟩, ?_⟩
    have := h (by rw [hm]; exact one_ne_zero)
    simp only [MemWord.prevTsVal] at this
    simp only [clock, msgAt, MemWord.prevTs, circuit_norm]
    exact this
  · simp at ha

end LambdaVM.MemChain
