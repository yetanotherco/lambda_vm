module

public import LambdaVM.Tables.CpuRow
public import LambdaVM.Tables.Halt
public import LambdaVM.Ensembles.RegTokens
public import LambdaVM.Ensembles.LtStaged
public import Clean.Air.FlatEnsemble

@[expose] public section

/-!
# The register file: REGISTER, CPU, MEMW_R and HALT on `REG`

The four tables that use the `REG` bus, in one ensemble, and what its balance says: **every
access consumes the latest token produced on its register before it**. For a CPU row that is
"`rv1` is what the last write to `rs1` left there".

The first half is about any ensemble. Give each component a function from a row to its
`REG` tokens; if every row's interactions are sorted by it, so are the proof's, and
`RegChain.Sorted.read_sees_last_write` applies. An ensemble with more tables reuses it as is:
a table that is not on the bus has no tokens.

The second half is the four tables: each row's tokens, that they sort its interactions, and
that its accesses are lawful. The theorem asks nothing of the other buses those tables use,
only that the rows meet their specs.

## What is assumed

* **Produced timestamps are below `2^61`.** A step is checked in the field, and reads as a
  step on naturals only away from `p`. CPU's timestamps are a preprocessed column; MEMW_R's
  and HALT's are tied to it by `MEMW` and `ECALL`, which this ensemble does not model.
* **REGISTER's initial tokens are one a register.** Its register column is preprocessed.
-/

namespace LambdaVM.Ensembles.RegFile
open Air.Flat TokenChain RegChain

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
    Sorted (t.component.operations.interactionValuesWith Reg.channelC (t.environment row))
      (tokens t.component (t.environment row))

variable {ens : Ensemble (F p) PublicIO}

lemma mem_witness_accs {w : EnsembleWitness ens} {a : Access (Reg.Msg (F p))} :
    a ∈ (witnessTokens tokens w).accs ↔
      ∃ t ∈ w.tables, ∃ row ∈ t.table, a ∈ (tokens t.component (t.environment row)).accs := by
  simp only [witnessTokens, tableTokens, Tokens.join, List.mem_flatMap, List.mem_map,
    exists_exists_and_eq_and]

/-- Rows sorted one by one sort the proof. -/
theorem sorted_witness (hv : ens.verifier = .empty (F p) PublicIO) (w : EnsembleWitness ens)
    (h : ∀ t ∈ w.tables, SortsRows tokens t) :
    Sorted (w.interactionsWith Reg.channelC) (witnessTokens tokens w) := by
  rw [EnsembleWitness.interactionsWith_of_verifier_empty hv]
  refine Sorted.flatMap (g := tableTokens tokens) fun t ht => ?_
  exact Sorted.flatMap (g := fun row => tokens t.component (t.environment row)) (h t ht)

/-- **A register read sees the last write**, in any ensemble whose rows `tokens` sorts and
whose accesses are lawful once the token they consume is away from `p`. -/
theorem witness_read_sees_last_write (hv : ens.verifier = .empty (F p) PublicIO)
    (w : EnsembleWitness ens) (hsort : ∀ t ∈ w.tables, SortsRows tokens t)
    (hlaw : ∀ t ∈ w.tables, ∀ row ∈ t.table,
      (∀ a ∈ (tokens t.component (t.environment row)).accs, a.old.ts.val < 2^61) →
        ∀ a ∈ (tokens t.component (t.environment row)).accs, Lawful reg clock a)
    (hb : BalancedInteractions (w.interactionsWith Reg.channelC))
    (hts : ∀ m ∈ (witnessTokens tokens w).produced, m.ts.val < 2^61)
    (hinit : ∀ r T, (witnessTokens tokens w).inits.countP (below reg clock r T) ≤ 1)
    {a : Access (Reg.Msg (F p))} (ha : a ∈ (witnessTokens tokens w).accs)
    {t : Reg.Msg (F p)}
    (ht : t ∈ (witnessTokens tokens w).inits ++ (witnessTokens tokens w).accs.map (·.new))
    (hreg : reg t = reg a.new) (hlt : clock t < clock a.new) : clock t ≤ clock a.old := by
  have hs := sorted_witness tokens hv w hsort
  refine hs.read_sees_last_write hb (fun b hb' => ?_) hinit ha ht hreg hlt
  obtain ⟨t', ht', row, hrow, hmem⟩ := (mem_witness_accs tokens).mp hb'
  refine hlaw t' ht' row hrow (fun c hc => hts _ ((hs.perm hb).symm.subset ?_)) b hmem
  simp only [Tokens.consumed, List.mem_append, List.mem_map]
  exact .inl (.inl ⟨c, (mem_witness_accs tokens).mpr ⟨t', ht', row, hrow, hc⟩, rfl⟩)

end Generic

/-! ## The four tables -/

/-- REGISTER's preprocessed columns, which the AIR does not check: `is_pc` is a bit and the
initial value is two words. -/
def Preprocessed (r : REGISTER.Row (F p)) : Prop :=
  IsBool r.isPc ∧ (r.offset ≠ Reg.pcReg → r.init0.val < 2^32 ∧ r.init1.val < 2^32)

/-- REGISTER's row. -/
def registerCircuit (finalPcTs : F p) : GeneralFormalCircuit (F p) REGISTER.Row unit where
  name := "REGISTER"
  main := REGISTER.main finalPcTs
  Assumptions r _ := Preprocessed r
  Spec r _ _ := IsBool r.isPc
  ProverAssumptions r _ _ :=
    r.offset ≠ Reg.pcReg → r.fini0.val < 2^32 ∧ r.fini1.val < 2^32
  channelsWithRequirements := [Reg.channelC]
  soundness := by
    circuit_proof_start [REGISTER.main, REGISTER.initMsg, REGISTER.finalMsg,
      REGISTER.finalPcMsg, Reg.channel, Reg.Guarantees, Preprocessed]
    obtain ⟨hpc, hinit⟩ := h_assumptions
    refine ⟨hpc, fun _ => hinit, ?_⟩
    rcases hpc with e | e <;> simp [e, countUpTo_one]
  completeness := by
    circuit_proof_start [REGISTER.main, REGISTER.initMsg, REGISTER.finalMsg,
      REGISTER.finalPcMsg, Reg.channel, Reg.Guarantees]
    exact ⟨fun _ => h_assumptions, fun _ => h_assumptions⟩

/-- HALT's row: no constraints, every interaction once. -/
def haltCircuit : GeneralFormalCircuit (F p) HALT.Row unit where
  name := "HALT"
  main := HALT.main
  Spec _ _ _ := True
  channelsWithRequirements :=
    [Ecall.channelC, Memw.writeChannelC, Memw.readChannelC, Reg.channelC]
  soundness := by
    circuit_proof_start [HALT.main, Reg.channel, Reg.Guarantees, Reg.pcReg, Memw.readChannel,
      Memw.writeChannel, Memw.Guarantees, Ecall.channel]
    exact countUpTo_one
  completeness := by
    circuit_proof_start [HALT.main, Reg.channel, Reg.Guarantees, Reg.pcReg, Memw.readChannel,
      Memw.writeChannel, Memw.Guarantees, Ecall.channel]

def registerComponent (finalPcTs : F p) : Component (F p) where
  circuit := registerCircuit finalPcTs
  generation := LtStaged.demandOn Reg.channel _
  Assumptions r _ := Preprocessed r
  circuit_assumptions_of_assumptions := by intro _ _ _ _ _ h; exact h

/-- CPU's timestamp is a preprocessed column, so its range is assumed, not checked. -/
def cpuComponent (prog : DECODE.Program) (hprog : CPU.Shape prog) (tsBase : F p) :
    Component (F p) where
  circuit := CPU.circuit prog hprog tsBase
  generation := LtStaged.demandOn Reg.channel _
  Assumptions r _ := CPU.TimestampInRange tsBase r

/-- An active MEMW_R row consumes a token at an earlier timestamp than the one it produces,
on naturals. The AIR bounds a row's step, not its timestamp: that the steps of a trace do not
add up to the field is the verifier's bound on its rows (`MEMW_R.timestamps_do_not_wrap`). -/
def NoWrap (r : MEMW_R.Row (F p)) : Prop :=
  MEMW_R.mu r ≠ 0 → (MEMW_R.prevTsVal r).val < (MEMW_R.tsVal r).val

/-- MEMW_R assumes what its requesters and the verifier's row bound would give it. -/
def memwRComponent : Component (F p) where
  circuit := MEMW_R.circuit
  generation := LtStaged.demandOn Reg.channel _
  Assumptions r _ := MEMW_R.RequestIsWords r ∧ NoWrap r
  circuit_assumptions_of_assumptions := by intro _ _ _ _ _ h; exact h.1

def haltComponent : Component (F p) where
  circuit := haltCircuit
  generation := LtStaged.demandOn Reg.channel _

/-! ### Each row's tokens -/

open Classical in
/-- REGISTER: an initial and a final token, or a loop when they are one token, as on a
padding row. -/
noncomputable def registerTokens (finalPcTs : F p) (r : REGISTER.Row (F p)) : Tokens :=
  if REGISTER.initMsg r = REGISTER.finalToken finalPcTs r then { loops := [REGISTER.initMsg r] }
  else { inits := [REGISTER.initMsg r], finis := [REGISTER.finalToken finalPcTs r] }

/-- HALT: the bridge, or a loop when the `pc` it consumes is already the sentinel. -/
def haltTokens (r : HALT.Row (F p)) : Tokens :=
  if r.pc0 = 1 ∧ r.pc1 = 0 then { loops := [r.bridge.new] } else { accs := [r.bridge] }

/-- The tokens of a row, by the name of its table. A table not on the bus has none. -/
noncomputable def tokens (tsBase finalPcTs : F p) (c : Component (F p))
    (env : Environment (F p)) : Tokens :=
  if c.circuit.name = "REGISTER" then registerTokens finalPcTs (valueFromOffset REGISTER.Row 0 env)
  else if c.circuit.name = "CPU" then
    { accs := (valueFromOffset CPU.Row 0 env : CPU.Row (F p)).regAccesses tsBase }
  else if c.circuit.name = "MEMW_R" then
    { accs := (valueFromOffset MEMW_R.Row 0 env : MEMW_R.Row (F p)).regAccesses }
  else if c.circuit.name = "HALT" then haltTokens (valueFromOffset HALT.Row 0 env)
  else {}

lemma interactionValuesWith_operations (c : Component (F p)) (ch : RawChannel (F p))
    (env : Environment (F p)) :
    c.operations.interactionValuesWith ch env = c.rowOperations.interactionValuesWith ch env := by
  simp only [Operations.interactionValuesWith, Component.interactionsWith_eq]

variable {prog : DECODE.Program} {hprog : CPU.Shape prog} {tsBase finalPcTs : F p}
  {env : Environment (F p)}

lemma tokens_register : tokens tsBase finalPcTs (registerComponent finalPcTs) env
    = registerTokens finalPcTs (valueFromOffset REGISTER.Row 0 env) := by
  simp [tokens, registerComponent, registerCircuit]

lemma tokens_cpu : tokens tsBase finalPcTs (cpuComponent prog hprog tsBase) env
    = { accs := (valueFromOffset CPU.Row 0 env : CPU.Row (F p)).regAccesses tsBase } := by
  simp [tokens, cpuComponent, CPU.circuit]

lemma tokens_memwR : tokens tsBase finalPcTs memwRComponent env
    = { accs := (valueFromOffset MEMW_R.Row 0 env : MEMW_R.Row (F p)).regAccesses } := by
  simp [tokens, memwRComponent, MEMW_R.circuit]

lemma tokens_halt : tokens tsBase finalPcTs haltComponent env
    = haltTokens (valueFromOffset HALT.Row 0 env) := by
  simp [tokens, haltComponent, haltCircuit]

theorem register_sorted (h : (registerComponent finalPcTs).Spec env) :
    Sorted ((registerComponent finalPcTs).operations.interactionValuesWith Reg.channelC env)
      (tokens tsBase finalPcTs (registerComponent finalPcTs) env) := by
  rw [interactionValuesWith_operations]
  have hpc : IsBool (valueFromOffset REGISTER.Row 0 env : REGISTER.Row (F p)).isPc := h
  have ht := REGISTER.reg_tokens finalPcTs (varFromOffset REGISTER.Row 0)
    (size REGISTER.Row) env (by rwa [eval_varFromOffset_valueFromOffset])
  rw [eval_varFromOffset_valueFromOffset] at ht
  obtain ⟨hp, hq, hb⟩ := ht
  rw [tokens_register]
  refine ⟨hb, ?_, ?_⟩
  · refine (List.Perm.of_eq hp).trans ?_
    unfold registerTokens
    split_ifs <;> simp [Tokens.produced]
  · refine (List.Perm.of_eq hq).trans ?_
    unfold registerTokens
    split_ifs with hl <;> simp [Tokens.consumed, hl]

theorem cpu_sorted (h : (cpuComponent prog hprog tsBase).Spec env) :
    Sorted ((cpuComponent prog hprog tsBase).operations.interactionValuesWith Reg.channelC env)
      (tokens tsBase finalPcTs (cpuComponent prog hprog tsBase) env) := by
  rw [interactionValuesWith_operations]
  have hs : CPU.RowSpec prog tsBase (valueFromOffset CPU.Row 0 env) := h
  have ht := CPU.reg_tokens prog tsBase (varFromOffset CPU.Row 0) (size CPU.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.readRegister1)
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.readRegister2)
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.writeRegister)
  rw [eval_varFromOffset_valueFromOffset] at ht
  obtain ⟨hp, hq, hb⟩ := ht
  rw [tokens_cpu]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem memwR_sorted (h : (memwRComponent : Component (F p)).Spec env) :
    Sorted ((memwRComponent : Component (F p)).operations.interactionValuesWith Reg.channelC env)
      (tokens tsBase finalPcTs memwRComponent env) := by
  rw [interactionValuesWith_operations]
  have hs : MEMW_R.RowSpec (valueFromOffset MEMW_R.Row 0 env) := h
  have ht := MEMW_R.reg_tokens (varFromOffset MEMW_R.Row 0) (size MEMW_R.Row) env
    (by rw [eval_varFromOffset_valueFromOffset]; exact hs.2.2.2.1)
  rw [eval_varFromOffset_valueFromOffset] at ht
  obtain ⟨hp, hq, hb⟩ := ht
  rw [tokens_memwR]
  exact ⟨hb, (List.Perm.of_eq hp).trans (by simp [Tokens.produced]),
    (List.Perm.of_eq hq).trans (by simp [Tokens.consumed])⟩

theorem halt_sorted :
    Sorted ((haltComponent : Component (F p)).operations.interactionValuesWith Reg.channelC env)
      (tokens tsBase finalPcTs haltComponent env) := by
  rw [interactionValuesWith_operations]
  have ht := HALT.reg_tokens (varFromOffset HALT.Row 0) (size HALT.Row) env
  rw [eval_varFromOffset_valueFromOffset] at ht
  obtain ⟨hp, hq, hb⟩ := ht
  rw [tokens_halt]
  refine ⟨hb, ?_, ?_⟩
  · refine (List.Perm.of_eq hp).trans ?_
    unfold haltTokens
    split_ifs <;> simp [Tokens.produced]
  · refine (List.Perm.of_eq hq).trans ?_
    unfold haltTokens
    split_ifs with hl
    · simp [Tokens.consumed, HALT.Row.bridge, HALT.sentinelPc, hl.1, hl.2]
    · simp [Tokens.consumed]

/-! ### Each row's accesses are lawful -/

theorem register_lawful :
    ∀ a ∈ (tokens tsBase finalPcTs (registerComponent finalPcTs) env).accs,
      Lawful reg clock a := by
  rw [tokens_register]
  unfold registerTokens
  split_ifs <;> simp

theorem cpu_lawful (h : (cpuComponent prog hprog tsBase).Spec env)
    (ho : ∀ a ∈ (tokens tsBase finalPcTs (cpuComponent prog hprog tsBase) env).accs,
      a.old.ts.val < 2^61) :
    ∀ a ∈ (tokens tsBase finalPcTs (cpuComponent prog hprog tsBase) env).accs,
      Lawful reg clock a := by
  rw [tokens_cpu] at ho ⊢
  have hs : CPU.RowSpec prog tsBase (valueFromOffset CPU.Row 0 env) := h
  exact CPU.regAccesses_lawful hs ho

theorem memwR_lawful (h : (memwRComponent : Component (F p)).Spec env)
    (ho : ∀ a ∈ (tokens tsBase finalPcTs memwRComponent env).accs, a.old.ts.val < 2^61) :
    ∀ a ∈ (tokens tsBase finalPcTs memwRComponent env).accs, Lawful reg clock a := by
  rw [tokens_memwR] at ho ⊢
  have hs : MEMW_R.RowSpec (valueFromOffset MEMW_R.Row 0 env) := h
  intro a ha
  have hb := ho a ha
  unfold MEMW_R.Row.regAccesses at ha
  split_ifs at ha with hm
  · rw [List.mem_singleton] at ha
    subst ha
    exact MEMW_R.access_lawful hs (by simp only [MEMW_R.mu, hm]; exact one_ne_zero) hb
  · simp at ha

theorem halt_lawful :
    ∀ a ∈ (tokens tsBase finalPcTs haltComponent env).accs, Lawful reg clock a := by
  rw [tokens_halt]
  unfold haltTokens
  split_ifs with hl
  · simp
  · intro a ha
    rw [List.mem_singleton] at ha
    subst ha
    exact HALT.bridge_lawful hl

/-! ### The ensemble -/

/-- The four tables on `REG`. -/
def users (prog : DECODE.Program) (hprog : CPU.Shape prog) (tsBase finalPcTs : F p) :
    List (Component (F p)) :=
  [registerComponent finalPcTs, cpuComponent prog hprog tsBase, memwRComponent, haltComponent]

def userNames : List String := ["REGISTER", "CPU", "MEMW_R", "HALT"]

/-- Every table is one of the four, or is not on `REG` and does not take one of their names. -/
def OnlyUsers (prog : DECODE.Program) (hprog : CPU.Shape prog) (tsBase finalPcTs : F p)
    (ens : Ensemble (F p) PublicIO) : Prop :=
  ∀ c ∈ ens.tables, c ∈ users prog hprog tsBase finalPcTs ∨
    (c.circuit.name ∉ userNames ∧ Reg.channelC ∉ c.circuit.channels)

/-- **A register read sees the last write.** In a proof whose rows meet their specs and whose
`REG` bus balances, every access consumes the latest token produced on its register before
it. The ensemble is any that has no other table on `REG`. -/
theorem read_sees_last_write {ens : Ensemble (F p) PublicIO}
    (hv : ens.verifier = .empty (F p) PublicIO)
    (hens : OnlyUsers prog hprog tsBase finalPcTs ens) (w : EnsembleWitness ens)
    (hspec : ∀ t ∈ w.tables, t.Spec)
    (hb : BalancedInteractions (w.interactionsWith Reg.channelC))
    (hts : ∀ m ∈ (witnessTokens (tokens tsBase finalPcTs) w).produced, m.ts.val < 2^61)
    (hinit : ∀ r T,
      (witnessTokens (tokens tsBase finalPcTs) w).inits.countP (below reg clock r T) ≤ 1)
    {a : Access (Reg.Msg (F p))} (ha : a ∈ (witnessTokens (tokens tsBase finalPcTs) w).accs)
    {t : Reg.Msg (F p)}
    (ht : t ∈ (witnessTokens (tokens tsBase finalPcTs) w).inits ++
      (witnessTokens (tokens tsBase finalPcTs) w).accs.map (·.new))
    (hreg : reg t = reg a.new) (hlt : clock t < clock a.new) : clock t ≤ clock a.old := by
  have hnone : ∀ c : Component (F p), c.circuit.name ∉ userNames → ∀ env,
      tokens tsBase finalPcTs c env = {} := by
    intro c hc env
    simp only [userNames, List.mem_cons, List.not_mem_nil, or_false, not_or] at hc
    simp [tokens, hc.1, hc.2.1, hc.2.2.1, hc.2.2.2]
  refine witness_read_sees_last_write (tokens tsBase finalPcTs) hv w ?_ ?_ hb hts hinit ha ht
    hreg hlt
  · intro t ht row hrow
    have hs := hspec t ht row hrow
    rcases hens _ (EnsembleWitness.component_mem_tables_of_mem ht) with hc | ⟨hn, hc⟩
    · simp only [users, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with hc | hc | hc | hc <;> rw [hc] at hs ⊢
      · exact register_sorted hs
      · exact cpu_sorted hs
      · exact memwR_sorted hs
      · exact halt_sorted
    · have hnil := t.interactionsWith_nil_of_channel_not_mem hc
      simp only [Table.interactionsWith, List.flatMap_eq_nil_iff] at hnil
      rw [hnone _ hn, hnil row hrow]
      exact Sorted.nil
  · intro t ht row hrow
    have hs := hspec t ht row hrow
    rcases hens _ (EnsembleWitness.component_mem_tables_of_mem ht) with hc | ⟨hn, hc⟩
    · simp only [users, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with hc | hc | hc | hc <;> rw [hc] at hs ⊢
      · exact fun _ => register_lawful
      · exact cpu_lawful hs
      · exact memwR_lawful hs
      · exact fun _ => halt_lawful
    · rw [hnone _ hn]
      simp

/-! ### The four tables as one ensemble -/

/-- Every bus the four tables touch. Only `REG` has both its ends here. -/
def channels (prog : DECODE.Program) : List (RawChannel (F p)) :=
  [ (DECODE.channel prog).counted muMax, Alu.channelC, Cpu32.channelC, MemoryOp.channelC,
    Branch.channelC, Bitwise.IsHalf.counted muMax, Ecall.channelC, Reg.channelC,
    Bitwise.AreBytes.toRaw, Memw.readChannelC, Memw.writeChannelC ]

/-- Every channel of `l` is the one `L` holds under its name. -/
def Canon (L l : List (RawChannel (F p))) : Prop :=
  ∀ c ∈ l, L.find? (·.name == c.name) = some c

theorem canon_nil {L : List (RawChannel (F p))} : Canon L [] := by simp [Canon]

theorem canon_cons {L l : List (RawChannel (F p))} {c : RawChannel (F p)}
    (hc : L.find? (·.name == c.name) = some c) (hl : Canon L l) : Canon L (c :: l) := by
  intro x hx
  rcases List.mem_cons.mp hx with rfl | hx
  · exact hc
  · exact hl x hx

theorem canon_subset {L l : List (RawChannel (F p))} (h : Canon L l) : l ⊆ L :=
  fun c hc => List.mem_of_find?_eq_some (h c hc)

local macro "canon" : tactic =>
  `(tactic| (refine canon_subset ?_; repeat (first | exact canon_nil | refine canon_cons rfl ?_)))

def ensemble (prog : DECODE.Program) (hprog : CPU.Shape prog) (tsBase finalPcTs : F p) :
    Ensemble (F p) unit where
  tables := [registerComponent finalPcTs, cpuComponent prog hprog tsBase, memwRComponent,
    haltComponent]
  unique_names := by
    show (["REGISTER", "CPU", "MEMW_R", "HALT"] : List String).Nodup
    decide
  channels := channels prog
  unique_channel_names := by
    show (["DECODE", "ALU", "CPU32", "MEMORY", "BRANCH", "IS_HALF", "ECALL", "REG",
      "ARE_BYTES", "MEMW_READ", "MEMW"] : List String).Nodup
    decide
  tables_channels := by
    intro table h
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl | rfl | rfl
    · canon
    · canon
    · canon
    · canon
  verifier_channels := by simp [circuit_norm]

theorem ensemble_onlyUsers :
    OnlyUsers prog hprog tsBase finalPcTs (ensemble prog hprog tsBase finalPcTs) := by
  intro c hc
  simp only [ensemble, List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl <;> simp [users]

end LambdaVM.Ensembles.RegFile
