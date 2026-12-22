module

public import LambdaVM.Ensembles.MemoryParts
public import LambdaVM.Buses.MemChain

@[expose] public section

set_option linter.unusedTactic false
set_option linter.unusedSimpArgs false

/-!
# The word memory: a read sees the last write

The tables on `MEM_WORD` and what its balance says: **every access consumes the latest token
produced at its address before it**. For a load that is "the word it reads is the one the
last store to that address left there, or the page's initial word".

The shape is `Ensembles/RegFile.lean`'s. Each table gives its row's tokens: a page table one
initial and one final token, an access table one access a `MemWord.check`, two when the access
spans two words. They sort the row's `MEM_WORD` interactions, and the proof's are then sorted
by `MemChain.Sorted.flatMap`.

## What is assumed

* **The consumed timestamp is below the produced one, on naturals** (`MemoryParts.NoWrap`),
  of each access row. It is the component's assumption already.
* **One initial token an address.** A page table's offsets are a preprocessed column and the
  tables do not overlap: the verifier's check on the page tables, not the AIR's.
-/

namespace LambdaVM
open TokenChain MemChain
open LambdaVM.Ensembles.MemoryParts (NoWrap)

private lemma ne_of_name {a b : RawChannel (F p)} (h : a.name ≠ b.name) : a ≠ b :=
  fun e => h (congrArg RawChannel.name e)

/-- A counted bus under another name is not `MEM_WORD`. -/
private lemma counted_ne {M : TypeMap} [ProvableType M] (c : Channel (F p) M) (N : ℕ)
    (h : c.name ≠ "MEM_WORD") : (c.counted N = MemWord.channelC) = False :=
  eq_false (ne_of_name (by simpa [Channel.counted, MemWord.channel] using h))

private lemma toRaw_ne {M : TypeMap} [ProvableType M] (c : Channel (F p) M)
    (h : c.name ≠ "MEM_WORD") : (c.toRaw = MemWord.channelC) = False :=
  eq_false (ne_of_name (by simpa [Channel.toRaw, Channel.counted, MemWord.channel] using h))

private lemma memoryOp_ne :
    (MemoryOp.channel.counted muMax = (MemWord.channelC : RawChannel (F p))) = False :=
  counted_ne _ _ (by simp [MemoryOp.channel])

private lemma write_ne :
    (MemWordMsg.writeChannel.counted muMax = (MemWord.channelC : RawChannel (F p))) = False :=
  counted_ne _ _ (by simp [MemWordMsg.writeChannel])

private lemma access_ne :
    (MemWordMsg.accessChannel.counted muMax = (MemWord.channelC : RawChannel (F p))) = False :=
  counted_ne _ _ (by simp [MemWordMsg.accessChannel])

private lemma msb8_name : (Bitwise.msb8Table : StaticLookupChannel (F p) _).name = "MSB8" := rfl

/-- Reads a table's `MEM_WORD` interactions off its circuit, then splits on `mu`. -/
local macro "row_tokens" hmu:ident defs:Lean.Parser.Tactic.simpLemma,* : tactic =>
  `(tactic| (
    simp only [circuit_norm, isBit, MemWord.check, $defs,*] at $hmu:ident
    simp only [circuit_norm, isBit, MemWord.check, counted_ne, toRaw_ne, memoryOp_ne, write_ne,
      access_ne, msb8_name, ne_eq, String.reduceEq, not_false_eq_true, ↓reduceIte, List.map_nil, $defs,*]
    simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
      checkAccesses, msgAt, List.map_append]
    rcases $hmu:ident with e | e <;> simp only [circuit_norm, e] <;>
      simp [IsBool, ofMsg, circuit_norm, explicit_provable_type]))

namespace MEM_LOAD8

noncomputable def memAccesses (env : Environment (F p)) (r : Var Row (F p)) :
    List (TokenChain.Access (MemWord.Msg (F p))) :=
  checkAccesses env r.mu r.addrLo r.addrHi r.ts r.lo r.hi r.lo r.hi r.d0 r.d1

/-- **A row's `MEM_WORD` tokens.** -/
theorem mem_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (eval env rv : Row (F p)).mu) :
    let I := ((main rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = ((memAccesses env rv).map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((memAccesses env rv).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  have hmu : IsBool (rv.mu.eval env) := by
    revert hmu; cases rv
    simp only [circuit_norm, explicit_provable_type]
    all_goals exact id
  row_tokens hmu main, memAccesses

/-- A row whose timestamps do not wrap makes lawful accesses. -/
theorem memAccesses_lawful (rv : Var Row (F p)) (env : Environment (F p))
    (h : (eval env rv : Row (F p)).mu ≠ 0 →
      NoWrap (eval env rv : Row (F p)).ts (eval env rv : Row (F p)).d0
        (eval env rv : Row (F p)).d1) :
    ∀ b ∈ memAccesses env rv, Lawful addr clock b := by
  revert h
  cases rv
  simp only [circuit_norm, explicit_provable_type]
  intro h b hb
  exact checkAccesses_lawful h b hb

end MEM_LOAD8

namespace MEM_STORE8

noncomputable def memAccesses (env : Environment (F p)) (r : Var Row (F p)) :
    List (TokenChain.Access (MemWord.Msg (F p))) :=
  checkAccesses env r.mu r.addrLo r.addrHi r.ts r.oldLo r.oldHi (newLo r) (newHi r) r.d0 r.d1

theorem mem_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (eval env rv : Row (F p)).mu) :
    let I := ((main rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = ((memAccesses env rv).map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((memAccesses env rv).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  have hmu : IsBool (rv.mu.eval env) := by
    revert hmu; cases rv
    simp only [circuit_norm, explicit_provable_type]
    all_goals exact id
  row_tokens hmu main, memAccesses

/-- A row whose timestamps do not wrap makes lawful accesses. -/
theorem memAccesses_lawful (rv : Var Row (F p)) (env : Environment (F p))
    (h : (eval env rv : Row (F p)).mu ≠ 0 →
      NoWrap (eval env rv : Row (F p)).ts (eval env rv : Row (F p)).d0
        (eval env rv : Row (F p)).d1) :
    ∀ b ∈ memAccesses env rv, Lawful addr clock b := by
  revert h
  cases rv
  simp only [circuit_norm, explicit_provable_type]
  intro h b hb
  exact checkAccesses_lawful h b hb

end MEM_STORE8

namespace MEMW_W

noncomputable def memAccesses (env : Environment (F p)) (r : Var Row (F p)) :
    List (TokenChain.Access (MemWord.Msg (F p))) :=
  checkAccesses env (mu r) r.addrLo r.addrHi r.ts r.oldLo r.oldHi r.newLo r.newHi r.d0 r.d1

theorem mem_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (mu (eval env rv : Row (F p)))) :
    let I := ((main rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = ((memAccesses env rv).map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((memAccesses env rv).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  have hmu : IsBool ((mu rv).eval env) := by
    revert hmu; cases rv
    simp only [circuit_norm, explicit_provable_type]
    all_goals exact id
  row_tokens hmu main, memAccesses, mu

/-- A row whose timestamps do not wrap makes lawful accesses. -/
theorem memAccesses_lawful (rv : Var Row (F p)) (env : Environment (F p))
    (h : mu (eval env rv : Row (F p)) ≠ 0 →
      NoWrap (eval env rv : Row (F p)).ts (eval env rv : Row (F p)).d0
        (eval env rv : Row (F p)).d1) :
    ∀ b ∈ memAccesses env rv, Lawful addr clock b := by
  revert h
  cases rv
  simp only [circuit_norm, explicit_provable_type, mu]
  intro h b hb
  refine checkAccesses_lawful ?_ b hb
  exact h

end MEMW_W

namespace MEM_LOADW

noncomputable def memAccesses (env : Environment (F p)) (r : Var Row (F p)) :
    List (TokenChain.Access (MemWord.Msg (F p))) :=
  checkAccesses env r.mu (keyLo r) r.addrHi r.ts (wordLo r) (wordHi r) (wordLo r) (wordHi r)
    r.d0 r.d1

theorem mem_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (eval env rv : Row (F p)).mu) :
    let I := ((main rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = ((memAccesses env rv).map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((memAccesses env rv).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  have hmu : IsBool (rv.mu.eval env) := by
    revert hmu; cases rv
    simp only [circuit_norm, explicit_provable_type]
    all_goals exact id
  row_tokens hmu main, memAccesses

/-- A row whose timestamps do not wrap makes lawful accesses. -/
theorem memAccesses_lawful (rv : Var Row (F p)) (env : Environment (F p))
    (h : (eval env rv : Row (F p)).mu ≠ 0 →
      NoWrap (eval env rv : Row (F p)).ts (eval env rv : Row (F p)).d0
        (eval env rv : Row (F p)).d1) :
    ∀ b ∈ memAccesses env rv, Lawful addr clock b := by
  revert h
  cases rv
  simp only [circuit_norm, explicit_provable_type]
  intro h b hb
  exact checkAccesses_lawful h b hb

end MEM_LOADW

namespace MEM_STOREW

noncomputable def memAccesses (env : Environment (F p)) (r : Var Row (F p)) :
    List (TokenChain.Access (MemWord.Msg (F p))) :=
  checkAccesses env r.mu (keyLo r) r.addrHi r.ts (oldLo r) (oldHi r) r.newLo r.newHi r.d0 r.d1

theorem mem_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (eval env rv : Row (F p)).mu) :
    let I := ((main rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = ((memAccesses env rv).map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((memAccesses env rv).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  have hmu : IsBool (rv.mu.eval env) := by
    revert hmu; cases rv
    simp only [circuit_norm, explicit_provable_type]
    all_goals exact id
  row_tokens hmu main, memAccesses

/-- A row whose timestamps do not wrap makes lawful accesses. -/
theorem memAccesses_lawful (rv : Var Row (F p)) (env : Environment (F p))
    (h : (eval env rv : Row (F p)).mu ≠ 0 →
      NoWrap (eval env rv : Row (F p)).ts (eval env rv : Row (F p)).d0
        (eval env rv : Row (F p)).d1) :
    ∀ b ∈ memAccesses env rv, Lawful addr clock b := by
  revert h
  cases rv
  simp only [circuit_norm, explicit_provable_type]
  intro h b hb
  exact checkAccesses_lawful h b hb

end MEM_STOREW

namespace MEM_LOAD2W

/-- Two accesses: the word the load starts in and the next one. -/
noncomputable def memAccesses (env : Environment (F p)) (r : Var Row (F p)) :
    List (TokenChain.Access (MemWord.Msg (F p))) :=
  checkAccesses env r.x.mu (keyLo r) r.a.addrHi r.a.ts (word0Lo r) (word0Hi r) (word0Lo r)
    (word0Hi r) r.x.d0 r.x.d1 ++
  checkAccesses env r.x.mu (keyLo2 r) (r.a.addrHi + r.x.carry) r.a.ts (word1Lo r) (word1Hi r)
    (word1Lo r) (word1Hi r) r.x.e0 r.x.e1

theorem mem_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (eval env rv : Row (F p)).x.mu) :
    let I := ((main rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = ((memAccesses env rv).map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((memAccesses env rv).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  have hmu : IsBool (rv.x.mu.eval env) := by
    revert hmu; rcases rv with ⟨a, w, x⟩; cases x; cases a
    simp only [circuit_norm, explicit_provable_type]
    all_goals exact id
  row_tokens hmu main, memAccesses

/-- A row whose timestamps do not wrap makes lawful accesses. -/
theorem memAccesses_lawful (rv : Var Row (F p)) (env : Environment (F p))
    (h : (eval env rv : Row (F p)).x.mu ≠ 0 →
      NoWrap (eval env rv : Row (F p)).a.ts (eval env rv : Row (F p)).x.d0
        (eval env rv : Row (F p)).x.d1 ∧
      NoWrap (eval env rv : Row (F p)).a.ts (eval env rv : Row (F p)).x.e0
        (eval env rv : Row (F p)).x.e1) :
    ∀ b ∈ memAccesses env rv, Lawful addr clock b := by
  revert h
  rcases rv with ⟨a, w, x⟩; cases x; cases a
  simp only [circuit_norm, explicit_provable_type]
  intro h b hb
  rcases List.mem_append.mp hb with hb | hb
  · exact checkAccesses_lawful (fun hm => (h hm).1) b hb
  · exact checkAccesses_lawful (fun hm => (h hm).2) b hb

end MEM_LOAD2W

namespace MEM_STORE2W

/-- Two accesses: the word the store starts in and the next one. -/
noncomputable def memAccesses (env : Environment (F p)) (r : Var Row (F p)) :
    List (TokenChain.Access (MemWord.Msg (F p))) :=
  checkAccesses env r.x.mu (keyLo r) r.a.addrHi r.a.ts (old0Lo r) (old0Hi r) r.x.new1Lo
    r.x.new1Hi r.x.d0 r.x.d1 ++
  checkAccesses env r.x.mu (keyLo2 r) (r.a.addrHi + r.x.carry) r.a.ts (old1Lo r) (old1Hi r)
    r.x.new2Lo r.x.new2Hi r.x.e0 r.x.e1

theorem mem_tokens (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p))
    (hmu : IsBool (eval env rv : Row (F p)).x.mu) :
    let I := ((main rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = ((memAccesses env rv).map (·.new)).map ofMsg ∧
    activeMessages I .pull = ((memAccesses env rv).map (·.old)).map ofMsg ∧
    ∀ i ∈ I, IsBool i.mult := by
  have hmu : IsBool (rv.x.mu.eval env) := by
    revert hmu; rcases rv with ⟨a, w, x⟩; cases x; cases a
    simp only [circuit_norm, explicit_provable_type]
    all_goals exact id
  row_tokens hmu main, memAccesses

/-- A row whose timestamps do not wrap makes lawful accesses. -/
theorem memAccesses_lawful (rv : Var Row (F p)) (env : Environment (F p))
    (h : (eval env rv : Row (F p)).x.mu ≠ 0 →
      NoWrap (eval env rv : Row (F p)).a.ts (eval env rv : Row (F p)).x.d0
        (eval env rv : Row (F p)).x.d1 ∧
      NoWrap (eval env rv : Row (F p)).a.ts (eval env rv : Row (F p)).x.e0
        (eval env rv : Row (F p)).x.e1) :
    ∀ b ∈ memAccesses env rv, Lawful addr clock b := by
  revert h
  rcases rv with ⟨a, w, x⟩; cases x; cases a
  simp only [circuit_norm, explicit_provable_type]
  intro h b hb
  rcases List.mem_append.mp hb with hb | hb
  · exact checkAccesses_lawful (fun hm => (h hm).1) b hb
  · exact checkAccesses_lawful (fun hm => (h hm).2) b hb

end MEM_STORE2W

namespace PAGE_W

/-- The token a page row mints: its word at timestamp 0. -/
def initMsg (env : Environment (F p)) (b : Base) (r : Var Row (F p)) : MemWord.Msg (F p) :=
  msgAt env (keyLo b r.offset) (keyHi b) 0 (r.i0 + 65536 * r.i1) (r.i2 + 65536 * r.i3)

/-- The token a page row consumes: the last one at its address. -/
def finalMsg (env : Environment (F p)) (b : Base) (r : Var Row (F p)) : MemWord.Msg (F p) :=
  msgAt env (keyLo b r.offset) (keyHi b) r.ts r.finiLo r.finiHi

def zeroInitMsg (env : Environment (F p)) (b : Base) (r : Var ZeroRow (F p)) :
    MemWord.Msg (F p) :=
  msgAt env (keyLo b r.offset) (keyHi b) 0 0 0

def zeroFinalMsg (env : Environment (F p)) (b : Base) (r : Var ZeroRow (F p)) :
    MemWord.Msg (F p) :=
  msgAt env (keyLo b r.offset) (keyHi b) r.ts r.finiLo r.finiHi

/-- **A program page row's tokens**: one minted, one consumed. -/
theorem mem_tokens (b : Base) (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p)) :
    let I := ((main b rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = [ofMsg (initMsg env b rv)] ∧
    activeMessages I .pull = [ofMsg (finalMsg env b rv)] ∧
    ∀ i ∈ I, IsBool i.mult := by
  simp only [circuit_norm, main, ↓reduceIte]
  simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
    initMsg, finalMsg, msgAt]
  simp [IsBool, ofMsg, circuit_norm, explicit_provable_type]

theorem private_mem_tokens (b : Base) (rv : Var Row (F p)) (n : ℕ) (env : Environment (F p)) :
    let I := ((mainPrivate b rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = [ofMsg (initMsg env b rv)] ∧
    activeMessages I .pull = [ofMsg (finalMsg env b rv)] ∧
    ∀ i ∈ I, IsBool i.mult := by
  simp only [circuit_norm, mainPrivate, counted_ne, ne_eq, String.reduceEq, not_false_eq_true,
    ↓reduceIte, List.map_nil]
  simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
    initMsg, finalMsg, msgAt]
  simp [IsBool, ofMsg, circuit_norm, explicit_provable_type]

theorem zero_mem_tokens (b : Base) (rv : Var ZeroRow (F p)) (n : ℕ) (env : Environment (F p)) :
    let I := ((mainZero b rv).operations n).interactionValuesWith MemWord.channelC env
    activeMessages I .push = [ofMsg (zeroInitMsg env b rv)] ∧
    activeMessages I .pull = [ofMsg (zeroFinalMsg env b rv)] ∧
    ∀ i ∈ I, IsBool i.mult := by
  simp only [circuit_norm, mainZero, ↓reduceIte]
  simp only [activeMessages, AbstractInteraction.eval, Channel.pulledUpTo, Channel.emittedUpTo,
    zeroInitMsg, zeroFinalMsg, msgAt]
  simp [IsBool, ofMsg, circuit_norm, explicit_provable_type]

end PAGE_W

end LambdaVM

namespace LambdaVM.Ensembles.MemFile
open Air.Flat TokenChain MemChain
open LambdaVM.Ensembles.MemoryParts (PageTable PageKind PagesNamed pageComponent
  pageComponent_name fixedNames NoWrap load8Component store8Component loadWComponent
  storeWComponent load2WComponent store2WComponent memwWComponent)

variable {PublicIO : TypeMap} [ProvableType PublicIO]

/-! ## Any ensemble -/

section Generic

variable (tokens : Component (F p) → Environment (F p) → Tokens)

/-- The tokens of a table's rows. -/
def tableTokens (t : Table (F p)) : Tokens :=
  Tokens.join (t.table.map fun row => tokens t.component (t.environment row))

/-- The tokens of a proof. -/
def witnessTokens {ens : Ensemble (F p) PublicIO} (w : EnsembleWitness ens) : Tokens :=
  Tokens.join (w.tables.map (tableTokens tokens))

/-- `tokens` sorts every row of the table. -/
def SortsRows (t : Table (F p)) : Prop :=
  ∀ row ∈ t.table,
    Sorted (t.component.operations.interactionValuesWith MemWord.channelC (t.environment row))
      (tokens t.component (t.environment row))

variable {ens : Ensemble (F p) PublicIO}

lemma mem_witness_accs {w : EnsembleWitness ens} {a : Access (MemWord.Msg (F p))} :
    a ∈ (witnessTokens tokens w).accs ↔
      ∃ t ∈ w.tables, ∃ row ∈ t.table, a ∈ (tokens t.component (t.environment row)).accs := by
  simp only [witnessTokens, tableTokens, Tokens.join, List.mem_flatMap, List.mem_map,
    exists_exists_and_eq_and]

/-- Rows sorted one by one sort the proof. -/
theorem sorted_witness (hv : ens.verifier = .empty (F p) PublicIO) (w : EnsembleWitness ens)
    (h : ∀ t ∈ w.tables, SortsRows tokens t) :
    Sorted (w.interactionsWith MemWord.channelC) (witnessTokens tokens w) := by
  rw [EnsembleWitness.interactionsWith_of_verifier_empty hv]
  refine Sorted.flatMap (g := tableTokens tokens) fun t ht => ?_
  exact Sorted.flatMap (g := fun row => tokens t.component (t.environment row)) (h t ht)

end Generic

/-! ## The memory tables -/

/-- A page row: the token it mints and the last one, which it consumes. -/
def pageTokens (pg : PageTable) (env : Environment (F p)) : Tokens :=
  match pg.kind with
  | .zero =>
    { inits := [PAGE_W.zeroInitMsg env pg.base (varFromOffset PAGE_W.ZeroRow 0)]
      finis := [PAGE_W.zeroFinalMsg env pg.base (varFromOffset PAGE_W.ZeroRow 0)] }
  | _ =>
    { inits := [PAGE_W.initMsg env pg.base (varFromOffset PAGE_W.Row 0)]
      finis := [PAGE_W.finalMsg env pg.base (varFromOffset PAGE_W.Row 0)] }

/-- The tokens of a row, by the name of its table. A table not on the bus has none. -/
noncomputable def tokens (pages : List PageTable) (c : Component (F p))
    (env : Environment (F p)) : Tokens :=
  if c.circuit.name = "MEM_LOAD8" then
    { accs := MEM_LOAD8.memAccesses env (varFromOffset MEM_LOAD8.Row 0) }
  else if c.circuit.name = "MEM_STORE8" then
    { accs := MEM_STORE8.memAccesses env (varFromOffset MEM_STORE8.Row 0) }
  else if c.circuit.name = "MEM_LOADW" then
    { accs := MEM_LOADW.memAccesses env (varFromOffset MEM_LOADW.Row 0) }
  else if c.circuit.name = "MEM_STOREW" then
    { accs := MEM_STOREW.memAccesses env (varFromOffset MEM_STOREW.Row 0) }
  else if c.circuit.name = "MEM_LOAD2W" then
    { accs := MEM_LOAD2W.memAccesses env (varFromOffset MEM_LOAD2W.Row 0) }
  else if c.circuit.name = "MEM_STORE2W" then
    { accs := MEM_STORE2W.memAccesses env (varFromOffset MEM_STORE2W.Row 0) }
  else if c.circuit.name = "MEMW_W" then
    { accs := MEMW_W.memAccesses env (varFromOffset MEMW_W.Row 0) }
  else match pages.find? (fun pg => pg.name = c.circuit.name) with
    | some pg => pageTokens pg env
    | none => {}

variable {pages : List PageTable} {env : Environment (F p)}

lemma tokens_load8 : tokens pages (load8Component : Component (F p)) env
    = { accs := MEM_LOAD8.memAccesses env (varFromOffset MEM_LOAD8.Row 0) } := by
  simp [tokens, load8Component, MEM_LOAD8.circuit]

lemma tokens_store8 : tokens pages (store8Component : Component (F p)) env
    = { accs := MEM_STORE8.memAccesses env (varFromOffset MEM_STORE8.Row 0) } := by
  simp [tokens, store8Component, MEM_STORE8.circuit]

lemma tokens_loadW : tokens pages (loadWComponent : Component (F p)) env
    = { accs := MEM_LOADW.memAccesses env (varFromOffset MEM_LOADW.Row 0) } := by
  simp [tokens, loadWComponent, MEM_LOADW.circuit]

lemma tokens_storeW : tokens pages (storeWComponent : Component (F p)) env
    = { accs := MEM_STOREW.memAccesses env (varFromOffset MEM_STOREW.Row 0) } := by
  simp [tokens, storeWComponent, MEM_STOREW.circuit]

lemma tokens_load2W : tokens pages (load2WComponent : Component (F p)) env
    = { accs := MEM_LOAD2W.memAccesses env (varFromOffset MEM_LOAD2W.Row 0) } := by
  simp [tokens, load2WComponent, MEM_LOAD2W.circuit]

lemma tokens_store2W : tokens pages (store2WComponent : Component (F p)) env
    = { accs := MEM_STORE2W.memAccesses env (varFromOffset MEM_STORE2W.Row 0) } := by
  simp [tokens, store2WComponent, MEM_STORE2W.circuit]

lemma tokens_memwW : tokens pages (memwWComponent : Component (F p)) env
    = { accs := MEMW_W.memAccesses env (varFromOffset MEMW_W.Row 0) } := by
  simp [tokens, memwWComponent, MEMW_W.circuit]

/-- Among pages with names of their own, a name finds its page. -/
lemma find_page {pages : List PageTable} (hn : (pages.map (·.name)).Nodup) {pg : PageTable}
    (h : pg ∈ pages) : pages.find? (fun q => q.name = pg.name) = some pg := by
  induction pages with
  | nil => simp at h
  | cons q l ih =>
    rw [List.map_cons, List.nodup_cons] at hn
    rcases List.mem_cons.mp h with rfl | h'
    · simp
    · have hne : ¬ q.name = pg.name := fun e =>
        hn.1 (by rw [e]; exact List.mem_map_of_mem (f := (·.name)) h')
      rw [List.find?_cons_of_neg (by simpa using hne)]
      exact ih hn.2 h'

lemma tokens_page (hp : PagesNamed pages) {pg : PageTable} (h : pg ∈ pages) :
    tokens pages (pageComponent pg : Component (F p)) env = pageTokens pg env := by
  have hf := hp.fresh pg h
  simp only [fixedNames, List.mem_cons, List.not_mem_nil, or_false, not_or] at hf
  simp [tokens, pageComponent_name, hf, find_page hp.nodup h]

/-! ### Each row's tokens sort its interactions -/

theorem load8_sorted (h : (load8Component : Component (F p)).Spec env) :
    Sorted ((load8Component : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages load8Component env) := by
  rw [RegFile.interactionValuesWith_operations]
  have hs : MEM_LOAD8.RowSpec (valueFromOffset MEM_LOAD8.Row 0 env) := h
  obtain ⟨hp, hq, hb⟩ := MEM_LOAD8.mem_tokens (varFromOffset MEM_LOAD8.Row 0) (size MEM_LOAD8.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.1)
  rw [tokens_load8]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem store8_sorted (h : (store8Component : Component (F p)).Spec env) :
    Sorted ((store8Component : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages store8Component env) := by
  rw [RegFile.interactionValuesWith_operations]
  have hs : MEM_STORE8.RowSpec (valueFromOffset MEM_STORE8.Row 0 env) := h
  obtain ⟨hp, hq, hb⟩ := MEM_STORE8.mem_tokens (varFromOffset MEM_STORE8.Row 0) (size MEM_STORE8.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.1)
  rw [tokens_store8]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem loadW_sorted (h : (loadWComponent : Component (F p)).Spec env) :
    Sorted ((loadWComponent : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages loadWComponent env) := by
  rw [RegFile.interactionValuesWith_operations]
  have hs : MEM_LOADW.RowSpec (valueFromOffset MEM_LOADW.Row 0 env) := h
  obtain ⟨hp, hq, hb⟩ := MEM_LOADW.mem_tokens (varFromOffset MEM_LOADW.Row 0) (size MEM_LOADW.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.1)
  rw [tokens_loadW]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem storeW_sorted (h : (storeWComponent : Component (F p)).Spec env) :
    Sorted ((storeWComponent : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages storeWComponent env) := by
  rw [RegFile.interactionValuesWith_operations]
  have hs : MEM_STOREW.RowSpec (valueFromOffset MEM_STOREW.Row 0 env) := h
  obtain ⟨hp, hq, hb⟩ := MEM_STOREW.mem_tokens (varFromOffset MEM_STOREW.Row 0) (size MEM_STOREW.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.1)
  rw [tokens_storeW]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem load2W_sorted (h : (load2WComponent : Component (F p)).Spec env) :
    Sorted ((load2WComponent : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages load2WComponent env) := by
  rw [RegFile.interactionValuesWith_operations]
  have hs : MEM_LOAD2W.RowSpec (valueFromOffset MEM_LOAD2W.Row 0 env) := h
  obtain ⟨hp, hq, hb⟩ := MEM_LOAD2W.mem_tokens (varFromOffset MEM_LOAD2W.Row 0) (size MEM_LOAD2W.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.1)
  rw [tokens_load2W]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem store2W_sorted (h : (store2WComponent : Component (F p)).Spec env) :
    Sorted ((store2WComponent : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages store2WComponent env) := by
  rw [RegFile.interactionValuesWith_operations]
  have hs : MEM_STORE2W.RowSpec (valueFromOffset MEM_STORE2W.Row 0 env) := h
  obtain ⟨hp, hq, hb⟩ := MEM_STORE2W.mem_tokens (varFromOffset MEM_STORE2W.Row 0) (size MEM_STORE2W.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.1)
  rw [tokens_store2W]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem memwW_sorted (h : (memwWComponent : Component (F p)).Spec env) :
    Sorted ((memwWComponent : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages memwWComponent env) := by
  rw [RegFile.interactionValuesWith_operations]
  have hs : MEMW_W.RowSpec (valueFromOffset MEMW_W.Row 0 env) := h
  obtain ⟨hp, hq, hb⟩ := MEMW_W.mem_tokens (varFromOffset MEMW_W.Row 0) (size MEMW_W.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.2.2.1)
  rw [tokens_memwW]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem page_sorted (hp : PagesNamed pages) {pg : PageTable} (h : pg ∈ pages) :
    Sorted ((pageComponent pg : Component (F p)).operations.interactionValuesWith
      MemWord.channelC env) (tokens pages (pageComponent pg) env) := by
  rw [tokens_page hp h, RegFile.interactionValuesWith_operations]
  obtain ⟨k, b, ok, nm⟩ := pg
  cases k
  · obtain ⟨hp, hq, hb⟩ := PAGE_W.mem_tokens b (varFromOffset PAGE_W.Row 0) (size PAGE_W.Row) env
    exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced, pageTokens]),
      (List.Perm.of_eq hq).trans (by simp [Tokens.consumed, pageTokens])⟩
  · obtain ⟨hp, hq, hb⟩ :=
      PAGE_W.private_mem_tokens b (varFromOffset PAGE_W.Row 0) (size PAGE_W.Row) env
    exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced, pageTokens]),
      (List.Perm.of_eq hq).trans (by simp [Tokens.consumed, pageTokens])⟩
  · obtain ⟨hp, hq, hb⟩ :=
      PAGE_W.zero_mem_tokens b (varFromOffset PAGE_W.ZeroRow 0) (size PAGE_W.ZeroRow) env
    exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced, pageTokens]),
      (List.Perm.of_eq hq).trans (by simp [Tokens.consumed, pageTokens])⟩

/-! ### Each row's accesses are lawful -/

theorem load8_lawful (h : (load8Component : Component (F p)).RowAssumptions env) :
    ∀ a ∈ (tokens pages load8Component env).accs, Lawful addr clock a := by
  rw [tokens_load8]
  exact MEM_LOAD8.memAccesses_lawful _ env (by rw [eval_varFromOffset_valueFromOffset]; exact h)

theorem store8_lawful (h : (store8Component : Component (F p)).RowAssumptions env) :
    ∀ a ∈ (tokens pages store8Component env).accs, Lawful addr clock a := by
  rw [tokens_store8]
  exact MEM_STORE8.memAccesses_lawful _ env (by rw [eval_varFromOffset_valueFromOffset]; exact h)

theorem loadW_lawful (h : (loadWComponent : Component (F p)).RowAssumptions env) :
    ∀ a ∈ (tokens pages loadWComponent env).accs, Lawful addr clock a := by
  rw [tokens_loadW]
  exact MEM_LOADW.memAccesses_lawful _ env (by rw [eval_varFromOffset_valueFromOffset]; exact h)

theorem storeW_lawful (h : (storeWComponent : Component (F p)).RowAssumptions env) :
    ∀ a ∈ (tokens pages storeWComponent env).accs, Lawful addr clock a := by
  rw [tokens_storeW]
  exact MEM_STOREW.memAccesses_lawful _ env (by rw [eval_varFromOffset_valueFromOffset]; exact h)

theorem load2W_lawful (h : (load2WComponent : Component (F p)).RowAssumptions env) :
    ∀ a ∈ (tokens pages load2WComponent env).accs, Lawful addr clock a := by
  rw [tokens_load2W]
  exact MEM_LOAD2W.memAccesses_lawful _ env (by rw [eval_varFromOffset_valueFromOffset]; exact h)

theorem store2W_lawful (h : (store2WComponent : Component (F p)).RowAssumptions env) :
    ∀ a ∈ (tokens pages store2WComponent env).accs, Lawful addr clock a := by
  rw [tokens_store2W]
  exact MEM_STORE2W.memAccesses_lawful _ env (by rw [eval_varFromOffset_valueFromOffset]; exact h)

theorem memwW_lawful (h : (memwWComponent : Component (F p)).RowAssumptions env) :
    ∀ a ∈ (tokens pages memwWComponent env).accs, Lawful addr clock a := by
  rw [tokens_memwW]
  exact MEMW_W.memAccesses_lawful _ env (by rw [eval_varFromOffset_valueFromOffset]; exact h.2)

theorem page_lawful (hp : PagesNamed pages) {pg : PageTable} (h : pg ∈ pages) :
    ∀ a ∈ (tokens pages (pageComponent pg : Component (F p)) env).accs, Lawful addr clock a := by
  rw [tokens_page hp h]
  unfold pageTokens
  split <;> simp

/-! ### The theorem -/

/-- The tables on `MEM_WORD`: the seven that access a word and the page tables. -/
def users (pages : List PageTable) : List (Component (F p)) :=
  [load8Component, store8Component, loadWComponent, storeWComponent, load2WComponent,
    store2WComponent, memwWComponent] ++ pages.map pageComponent

def accessNames : List String :=
  ["MEM_LOAD8", "MEM_STORE8", "MEM_LOADW", "MEM_STOREW", "MEM_LOAD2W", "MEM_STORE2W", "MEMW_W"]

/-- Every table is one of those, or is not on `MEM_WORD` and does not take one of their
names. -/
def OnlyUsers (pages : List PageTable) (ens : Ensemble (F p) PublicIO) : Prop :=
  ∀ c ∈ ens.tables, c ∈ users pages ∨
    (c.circuit.name ∉ accessNames ++ pages.map (·.name) ∧
      MemWord.channelC ∉ c.circuit.channels)

lemma users_names : (users pages : List (Component (F p))).map (·.circuit.name)
    = accessNames ++ pages.map (·.name) := by
  simp only [users, List.map_append, List.map_map]
  congr 1
  exact List.map_congr_left fun pg _ => pageComponent_name pg

/-- An ensemble that holds the memory tables, and no other table on `MEM_WORD`. -/
theorem onlyUsers_of {ens : Ensemble (F p) PublicIO}
    (hsub : (users pages : List (Component (F p))) ⊆ ens.tables)
    (h : ∀ c ∈ ens.tables, c ∈ users pages ∨ MemWord.channelC ∉ c.circuit.channels) :
    OnlyUsers pages ens := by
  classical
  intro c hc
  by_cases hu : c ∈ users pages
  · exact .inl hu
  · refine .inr ⟨fun hn => hu ?_, (h c hc).resolve_left hu⟩
    have hn' : c.circuit.name ∈ (users pages : List (Component (F p))).map (·.circuit.name) := by
      rw [users_names]; exact hn
    obtain ⟨u, hmem, e⟩ := List.mem_map.mp hn'
    rw [← List.inj_on_of_nodup_map ens.unique_names (hsub hmem) hc e]
    exact hmem

/-- **A memory read sees the last write.** In a proof whose rows meet their specs and whose
`MEM_WORD` bus balances, every access consumes the latest token produced at its address
before it. The ensemble is any that has no other table on `MEM_WORD`. -/
theorem read_sees_last_write {ens : Ensemble (F p) PublicIO}
    (hv : ens.verifier = .empty (F p) PublicIO) (hp : PagesNamed pages)
    (hens : OnlyUsers pages ens) (w : EnsembleWitness ens)
    (hassm : ∀ t ∈ w.tables, t.Assumptions) (hspec : ∀ t ∈ w.tables, t.Spec)
    (hb : BalancedInteractions (w.interactionsWith MemWord.channelC))
    (hinit : ∀ r T, (witnessTokens (tokens pages) w).inits.countP (below addr clock r T) ≤ 1)
    {a : Access (MemWord.Msg (F p))} (ha : a ∈ (witnessTokens (tokens pages) w).accs)
    {t : MemWord.Msg (F p)} (ht : t ∈ (witnessTokens (tokens pages) w).produced)
    (haddr : addr t = addr a.new) (hlt : clock t < clock a.new) : clock t ≤ clock a.old := by
  have hnone : ∀ c : Component (F p), c.circuit.name ∉ accessNames ++ pages.map (·.name) →
      ∀ env, tokens pages c env = {} := by
    intro c hc env
    simp only [accessNames, List.mem_append, List.mem_cons, List.not_mem_nil, or_false, not_or,
      List.mem_map, not_exists, not_and] at hc
    obtain ⟨hn, hpg⟩ := hc
    have hf : pages.find? (fun pg => pg.name = c.circuit.name) = none := by
      simp only [List.find?_eq_none, decide_eq_true_eq]
      exact fun pg h e => hpg pg h e
    simp [tokens, hn, hf]
  have hs : Sorted (w.interactionsWith MemWord.channelC) (witnessTokens (tokens pages) w) := by
    refine sorted_witness (tokens pages) hv w fun t ht row hrow => ?_
    have hs := hspec t ht row hrow
    rcases hens _ (EnsembleWitness.component_mem_tables_of_mem ht) with hc | ⟨hn, hc⟩
    · rcases List.mem_append.mp hc with hc | hc
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
        rcases hc with hc | hc | hc | hc | hc | hc | hc <;> rw [hc] at hs ⊢
        · exact load8_sorted hs
        · exact store8_sorted hs
        · exact loadW_sorted hs
        · exact storeW_sorted hs
        · exact load2W_sorted hs
        · exact store2W_sorted hs
        · exact memwW_sorted hs
      · obtain ⟨pg, hpg, e⟩ := List.mem_map.mp hc
        rw [← e]
        exact page_sorted hp hpg
    · have hnil := t.interactionsWith_nil_of_channel_not_mem hc
      simp only [Table.interactionsWith, List.flatMap_eq_nil_iff] at hnil
      rw [hnone _ hn, hnil row hrow]
      exact Sorted.nil
  refine hs.read_sees_last_write hb (fun b hb' => ?_) hinit ha ht haddr hlt
  obtain ⟨t', ht', row, hrow, hmem⟩ := (mem_witness_accs (tokens pages)).mp hb'
  have hr := hassm t' ht' row hrow
  rcases hens _ (EnsembleWitness.component_mem_tables_of_mem ht') with hc | ⟨hn, -⟩
  · rcases List.mem_append.mp hc with hc | hc
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with hc | hc | hc | hc | hc | hc | hc <;> rw [hc] at hr hmem
      · exact load8_lawful hr b hmem
      · exact store8_lawful hr b hmem
      · exact loadW_lawful hr b hmem
      · exact storeW_lawful hr b hmem
      · exact load2W_lawful hr b hmem
      · exact store2W_lawful hr b hmem
      · exact memwW_lawful hr b hmem
    · obtain ⟨pg, hpg, e⟩ := List.mem_map.mp hc
      rw [← e] at hmem
      exact page_lawful hp hpg b hmem
  · rw [hnone _ hn] at hmem
    simp at hmem

end LambdaVM.Ensembles.MemFile
