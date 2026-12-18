module

public import LambdaVM.Ensembles.DvrmStaged
public import LambdaVM.Ensembles.RegFile
public import LambdaVM.Ensembles.MemoryParts
public import LambdaVM.Ensembles.MemFile
public import LambdaVM.Ensembles.Cpu32Parts

@[expose] public section

/-!
# The machine: CPU with its chips, the register file and the memory

The eight providers of the static lookups of `DvrmStaged` and `DECODE`'s, with `MSB8`'s; the
seven chips, LT, EQ, SHIFT, BYTEWISE, MUL, DVRM and BRANCH; the four tables on `REG`, which
are REGISTER, CPU, MEMW_R and HALT; and the memory: the six load and store tables that answer
the CPU on `MEMORY`, MEMW_W, and a list of page tables; and CPU32, which runs the `*W`
instructions the CPU hands it. CPU takes the place of `DvrmStaged`'s stand-in consumer of
`ALU`, so every `ALU`, `BRANCH` and `MEMORY` answer a CPU row pulls is one a table pushed.

## `REG` is finished one timestamp at a time

A CPU row that reads a register consumes a token and produces it again one slot later, so it
receives on `REG` and owes on `REG`, and what it owes -- that the value is two words -- it has
only because the token it consumed was vouched for. A finishing order over whole channels
cannot hold that, and neither can a split of the bus into finitely many classes named by
hand, as `ALU`'s is. The stages here are the timestamps: `regStage k` is the `REG` messages at
timestamp `k`, and they finish in increasing order, so a row's obligation at `k` follows from
the guarantee of what it consumed below `k`. That a slot's step does not wrap the field is
what puts the consumed token below.

## `MEM_WORD` too, and before `MEMORY`

A word of RAM is a token as a register is, so `MEM_WORD` is finished by timestamp the same
way (`Ensembles/MemoryParts.lean`). It finishes under `MEMORY`: an aligned 8-byte load answers
with the word of the token it consumed, which is two 32-bit halves only because that token
was vouched for. `REG` comes after `MEMORY`, since a loaded value goes to a register.

`BRANCH` finishes last. A CPU row pulls it under `branch_cond`, which is a bit only once
`ALU` has answered a comparison of two register values that `REG` says are words.

## A read sees the last write

On both token buses: `read_sees_last_write` for a register, `memory_read_sees_last_write` for
a word of RAM (`Ensembles/RegFile.lean`, `Ensembles/MemFile.lean`).
-/

namespace LambdaVM.Ensembles.Machine
open Air.Flat RegFile
open DvrmStaged (ltComponent mulComponent dvrmComponent stageDivrem stageQuery IsDivrem
  requirementsAfterOn_of_rows stagedRequirementsOn_of_no_guarantees)
open MemoryParts (memStage memStages mem_memStages channel_of_mem_memStages staged_memStages
  rowStageGuarantee Access PageTable PagesNamed pageComponent pageComponent_name fixedNames
  load8Component store8Component loadWComponent storeWComponent load2WComponent
  store2WComponent memwWComponent)
open Cpu32Parts (cpu32Component)

variable (prog : DECODE.Program) [NeZero (DECODE.table prog).table.length]
  (hprog : CPU.Shape prog) (tsBase finalPcTs : F p)
  (pages : List PageTable) (hpages : PagesNamed pages)

/-- The provider of `DECODE`: the program's rows. -/
abbrev decodeComponent : Component (F p) := countedPushStaticComponent (DECODE.table prog)

instance : NeZero Bitwise.byteAluTable.table.length := ⟨by
  intro h0
  have hnil := List.length_eq_zero_iff.mp h0
  simp only [Bitwise.byteAluTable, List.flatMap_eq_nil_iff] at hnil
  exact absurd (hnil _ (Bitwise.mem_rows_iff.mpr ⟨0, by simp [Bitwise.numRows], rfl⟩)) (by simp)⟩
instance : NeZero Bitwise.hwslTable.table.length :=
  ⟨by simp [Bitwise.hwslTable, Bitwise.rows, Bitwise.numRows]⟩

instance : NeZero Bitwise.msb8Table.table.length :=
  ⟨by simp [Bitwise.msb8Table, Bitwise.rows, Bitwise.numRows]⟩

def shiftComponent : Component (F p) where
  circuit := SHIFT.circuit
  generation := LtStaged.demandOn Alu.channel _

def bytewiseComponent : Component (F p) where
  circuit := BYTEWISE.circuit
  generation := LtStaged.demandOn Alu.channel _

def branchComponent : Component (F p) where
  circuit := BRANCH.circuit
  generation := LtStaged.demandOn Branch.channel _

@[circuit_norm] lemma shiftComponent_requirements :
    (shiftComponent : Component (F p)).circuit.channelsWithRequirements = [Alu.channelC] := rfl
@[circuit_norm] lemma bytewiseComponent_requirements :
    (bytewiseComponent : Component (F p)).circuit.channelsWithRequirements =
      [Alu.channelC, BYTEWISE.ByteAluC, Bitwise.AreBytes.toRaw] := rfl
@[circuit_norm] lemma branchComponent_requirements :
    (branchComponent : Component (F p)).circuit.channelsWithRequirements =
      [Branch.channelC, BRANCH.ByteAluC, BRANCH.IsHalfC] := rfl

/-- Every bus the components touch. -/
def channels : List (RawChannel (F p)) :=
  [ Bitwise.AreBytes.toRaw, Bitwise.IsHalf.counted muMax, Bitwise.Msb16.counted muMax,
    Bitwise.IsB20.counted muMax, Bitwise.Zero.counted muMax, Alu.channelC,
    (DECODE.channel prog).counted muMax, Reg.channelC, Cpu32.channelC, MemoryOp.channelC,
    Ecall.channelC, Branch.channelC, Memw.readChannelC, Memw.writeChannelC,
    Bitwise.ByteAlu.counted muMax, Bitwise.Hwsl.toRaw, MemWord.channelC,
    MemWordMsg.writeChannelC, MemWordMsg.accessChannelC, Bitwise.Msb8.counted muMax ]

local macro "canon" : tactic =>
  `(tactic| (refine canon_subset ?_; repeat (first | exact canon_nil | refine canon_cons rfl ?_)))

def ensemble : Ensemble (F p) unit where
  tables :=
    [ pushStaticComponent Bitwise.areBytesTable
    , countedPushStaticComponent Bitwise.isHalfTable
    , countedPushStaticComponent Bitwise.msb16Table
    , countedPushStaticComponent Bitwise.isB20Table
    , countedPushStaticComponent Bitwise.zeroTable
    , countedPushStaticComponent Bitwise.byteAluTable
    , pushStaticComponent Bitwise.hwslTable
    , decodeComponent prog
    , ltComponent, eqComponent, shiftComponent, bytewiseComponent, mulComponent, dvrmComponent
    , branchComponent
    , registerComponent finalPcTs, cpuComponent prog hprog tsBase, memwRComponent
    , haltComponent
    , countedPushStaticComponent Bitwise.msb8Table
    , load8Component, store8Component, loadWComponent, storeWComponent, load2WComponent
    , store2WComponent, memwWComponent, cpu32Component prog ] ++ pages.map pageComponent
  unique_names := by
    rw [List.map_append, List.map_map]
    have e : pages.map ((fun c : Component (F p) => c.circuit.name) ∘ pageComponent)
        = pages.map (·.name) := List.map_congr_left fun pg _ => pageComponent_name pg
    rw [e]
    show (fixedNames ++ pages.map (·.name)).Nodup
    refine List.Nodup.append (by decide) hpages.nodup ?_
    intro a ha hb
    obtain ⟨pg, hpg, rfl⟩ := List.mem_map.mp hb
    exact hpages.fresh pg hpg ha
  channels := channels prog
  unique_channel_names := by
    show (["ARE_BYTES", "IS_HALF", "MSB16", "IS_B20", "ZERO", "ALU", "DECODE", "REG", "CPU32",
      "MEMORY", "ECALL", "BRANCH", "MEMW_READ", "MEMW", "BYTE_ALU", "HWSL", "MEM_WORD",
      "MEM_WORD_MSG", "MEM_WORD_ACCESS", "MSB8"] : List String).Nodup
    decide
  tables_channels := by
    intro table h
    rcases List.mem_append.mp h with h | h
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals canon
    · obtain ⟨⟨k, b, ok, n⟩, -, rfl⟩ := List.mem_map.mp h
      cases k <;> canon
  verifier_channels := by simp [circuit_norm]

/-! ## Stages -/

/-- The `REG` messages at timestamp `k`. -/
def regStage (k : ℕ) : Stage (F p) :=
  { channel := Reg.channelC, cls := fun msg => decide (Reg.tsOf msg = k) }

/-- The first `n` timestamps, latest first. -/
def regStages : ℕ → List (Stage (F p))
  | 0 => []
  | n + 1 => regStage n :: regStages n

lemma mem_regStages {n k : ℕ} (h : k < n) : (regStage k : Stage (F p)) ∈ regStages n := by
  induction n with
  | zero => omega
  | succ n ih =>
    rcases Nat.lt_succ_iff_lt_or_eq.mp h with h | rfl
    · exact List.mem_cons_of_mem _ (ih h)
    · exact List.mem_cons_self

lemma channel_of_mem_regStages {n : ℕ} {s : Stage (F p)} (h : s ∈ regStages n) :
    s.channel = Reg.channelC := by
  induction n with
  | zero => simp [regStages] at h
  | succ n ih =>
    rcases List.mem_cons.mp h with rfl | h
    · rfl
    · exact ih h

/-- Everything but `REG` and `BRANCH`, newest first: `ALU` in its two classes, `CPU32`,
`ECALL` and `MEMW`, which carry no guarantee, `DECODE`, and the static lookups. -/
def base : List (Stage (F p)) :=
  [ stageDivrem
  , stageQuery
  , { channel := Cpu32.channelC }
  , { channel := Ecall.channelC }
  , { channel := Memw.readChannelC }
  , { channel := Memw.writeChannelC }
  , { channel := (DECODE.channel prog).counted muMax }
  , { channel := Bitwise.Zero.counted muMax }
  , { channel := Bitwise.IsB20.counted muMax }
  , { channel := Bitwise.Msb16.counted muMax }
  , { channel := Bitwise.IsHalf.counted muMax }
  , { channel := Bitwise.ByteAlu.counted muMax }
  , { channel := Bitwise.Hwsl.toRaw }
  , { channel := Bitwise.AreBytes.toRaw } ]

/-- What the memory tables answer with, newest first: `MEMORY` to the CPU, and the two shapes
of `MEM_WORD_MSG`. -/
def answers : List (Stage (F p)) :=
  [ { channel := MemoryOp.channelC }, { channel := MemWordMsg.accessChannelC }
  , { channel := MemWordMsg.writeChannelC } ]

/-- Everything under `REG`, newest first: the memory's answers, `MEM_WORD` from the last
timestamp down, `MSB8`, and the rest. -/
def lower : List (Stage (F p)) :=
  answers ++ (memStages p ++ ({ channel := Bitwise.Msb8.counted muMax } :: base prog))

/-- Finishing order, newest first: `BRANCH`, then `REG` from the last timestamp down, then
the rest. A load's answer on `MEMORY` is the word of the token it consumed, so `MEM_WORD` is
finished before `MEMORY`, one timestamp at a time as `REG` is. -/
def finished : List (Stage (F p)) :=
  { channel := Branch.channelC } :: (regStages p ++ lower prog)

variable {prog}

omit [NeZero (DECODE.table prog).table.length] in
lemma mem_lower_of_base {s : Stage (F p)} (h : s ∈ base prog) : s ∈ lower prog :=
  List.mem_append_right _ (List.mem_append_right _ (List.mem_cons_of_mem _ h))

omit [NeZero (DECODE.table prog).table.length] in
lemma memStage_mem_lower {k : ℕ} (h : k < p) : (memStage k : Stage (F p)) ∈ lower prog :=
  List.mem_append_right _ (List.mem_append_left _ (mem_memStages h))

omit [NeZero (DECODE.table prog).table.length] in
lemma mem_finished_of_lower {s : Stage (F p)} (h : s ∈ lower prog) : s ∈ finished prog :=
  List.mem_cons_of_mem _ (List.mem_append_right _ h)

omit [NeZero (DECODE.table prog).table.length] in
lemma mem_finished_of_base {s : Stage (F p)} (h : s ∈ base prog) : s ∈ finished prog :=
  mem_finished_of_lower (mem_lower_of_base h)

omit [NeZero (DECODE.table prog).table.length] in
/-- A stage under `REG` is a memory answer, a `MEM_WORD` timestamp, `MSB8`, or in `base`. -/
lemma lower_cases {s : Stage (F p)} (h : s ∈ lower prog) :
    s ∈ (answers : List (Stage (F p))) ∨ s ∈ memStages p ∨
      s = { channel := Bitwise.Msb8.counted muMax } ∨ s ∈ base prog := by
  simpa only [lower, List.mem_append, List.mem_cons, or_assoc] using h

omit [NeZero (DECODE.table prog).table.length] in
lemma regStage_mem_finished {k : ℕ} (h : k < p) : (regStage k : Stage (F p)) ∈ finished prog :=
  List.mem_cons_of_mem _ (List.mem_append_left _ (mem_regStages h))

variable {hprog tsBase finalPcTs pages hpages}

theorem finished_channels :
    ∀ s ∈ finished prog, s.channel ∈ (ensemble prog hprog tsBase finalPcTs pages hpages).channels := by
  intro s hs
  simp only [finished, List.mem_cons, List.mem_append] at hs
  rcases hs with rfl | hs | hs
  · simp [ensemble, channels]
  · rw [channel_of_mem_regStages hs]; simp [ensemble, channels]
  · rcases lower_cases hs with hs | hs | rfl | hs
    · simp only [answers, List.mem_cons, List.not_mem_nil, or_false] at hs
      rcases hs with rfl | rfl | rfl <;> simp [ensemble, channels]
    · rw [channel_of_mem_memStages hs]; simp [ensemble, channels]
    · simp [ensemble, channels]
    · simp only [base, List.mem_cons, List.not_mem_nil, or_false] at hs
      rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        rfl <;>
        simp [ensemble, channels, stageDivrem, stageQuery]

omit [NeZero (DECODE.table prog).table.length] in
theorem consistent : ∀ s ∈ finished prog,
    s.channel.ConsistentUpTo (Balance.logUpUpTo (F := F p) muMax).pullBound := by
  intro s hs
  simp only [finished, List.mem_cons, List.mem_append] at hs
  rcases hs with rfl | hs | hs
  · exact inferInstance
  · rw [channel_of_mem_regStages hs]; exact inferInstance
  · rcases lower_cases hs with hs | hs | rfl | hs
    · simp only [answers, List.mem_cons, List.not_mem_nil, or_false] at hs
      rcases hs with rfl | rfl | rfl <;> exact inferInstance
    · rw [channel_of_mem_memStages hs]; exact inferInstance
    · exact inferInstance
    · simp only [base, List.mem_cons, List.not_mem_nil, or_false] at hs
      rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        rfl <;>
        first
          | exact inferInstance
          | (show (Alu.channelC : RawChannel (F p)).ConsistentUpTo _; exact inferInstance)

omit [NeZero (DECODE.table prog).table.length] in
/-- Every message of every bus lies in a finished stage: `ALU` in one of its two classes,
`REG` at its timestamp, the rest whole. -/
theorem channel_covered (c : RawChannel (F p)) (hc : c ∈ channels prog) (msg : Array (F p)) :
    ∃ s ∈ finished prog, s.channel = c ∧ s.cls msg := by
  have whole : ∀ {ch : RawChannel (F p)}, ({ channel := ch } : Stage (F p)) ∈ lower prog →
      ∃ s ∈ finished prog, s.channel = ch ∧ s.cls msg :=
    fun h => ⟨_, mem_finished_of_lower h, rfl, rfl⟩
  simp only [channels, List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · by_cases h : IsDivrem msg
    · exact ⟨stageDivrem, mem_finished_of_base (by simp [base]), rfl, h⟩
    · exact ⟨stageQuery, mem_finished_of_base (by simp [base]), rfl, by simp [stageQuery, h]⟩
  · exact whole (by simp [lower, base])
  · exact ⟨regStage (Reg.tsOf msg), regStage_mem_finished (ZMod.val_lt _), rfl,
      decide_eq_true rfl⟩
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, answers])
  · exact whole (by simp [lower, base])
  · exact ⟨_, List.mem_cons_self, rfl, rfl⟩
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact ⟨memStage (MemWord.tsOf msg), mem_finished_of_lower (memStage_mem_lower (ZMod.val_lt _)),
      rfl, decide_eq_true rfl⟩
  · exact whole (by simp [lower, answers])
  · exact whole (by simp [lower, answers])
  · exact whole (by simp [lower])

theorem covered : ∀ table : Table (F p),
    table.component ∈ (ensemble prog hprog tsBase finalPcTs pages hpages).tables →
    ∀ c ∈ table.component.circuit.channelsWithGuarantees,
    ∀ i ∈ table.interactionsWith c, i.direction = .pull →
      ∃ s ∈ finished prog, s.channel = c ∧ s.cls i.msg := by
  intro table h c hc i _ _
  refine channel_covered c ?_ i.msg
  exact (ensemble prog hprog tsBase finalPcTs pages hpages).tables_channels table.component h
    (List.mem_append_left _ hc)

/-! ## Reading a stage at one row -/

/-- A component with no requirement on `REG` owes nothing at any timestamp. -/
theorem staged_regStages_of_not_mem {c : Component (F p)} {l : List (Stage (F p))}
    (h : Reg.channelC ∉ c.circuit.channelsWithRequirements) (hl : c.StagedRequirementsOn l) :
    ∀ n, c.StagedRequirementsOn (regStages n ++ l)
  | 0 => hl
  | n + 1 => ⟨Component.requirementsAfterOn_of_not_mem _ h, staged_regStages_of_not_mem h hl n⟩

/-- Staged requirements over the timestamps, from the requirement at each. -/
theorem staged_regStages {c : Component (F p)} {l : List (Stage (F p))}
    (h : ∀ k, c.RequirementsAfterOn (regStage k) (regStages k ++ l))
    (hl : c.StagedRequirementsOn l) : ∀ n, c.StagedRequirementsOn (regStages n ++ l)
  | 0 => hl
  | n + 1 => ⟨h n, staged_regStages h hl n⟩

/-- A whole-channel stage, read at one row. -/
theorem rowChannelGuarantees {c : Component (F p)} {earlier : List (Stage (F p))}
    {table : Table (F p)} (h_comp : table.component = c)
    (guarantees : ∀ s ∈ earlier, table.GuaranteesOn s)
    {row : Array (F p)} (hrow : row ∈ table.table)
    {ch : RawChannel (F p)} (hc : ({ channel := ch } : Stage (F p)) ∈ earlier) :
    c.rowOperations.ChannelGuarantees ch (table.environment row) := by
  have h1 : table.ChannelGuarantees ch :=
    (Table.channelGuarantees_iff_forall _ _).mpr fun j hj => guarantees _ hc j hj rfl
  have h2 := h1 row hrow
  rw [h_comp] at h2
  simp only [Component.channelGuarantees_iff] at h2
  exact h2

variable (hprog tsBase finalPcTs pages hpages) in
/-- Every guarantee of one row, once `REG` and everything under it is finished, given the
row's guarantees on `BRANCH`. -/
theorem fullGuarantees {c : Component (F p)}
    (hmem : c ∈ (ensemble prog hprog tsBase finalPcTs pages hpages).tables)
    {earlier : List (Stage (F p))} (hreg : ∀ k < p, (regStage k : Stage (F p)) ∈ earlier)
    (hlower : ∀ s ∈ lower prog, s ∈ earlier)
    {table : Table (F p)} (h_comp : table.component = c)
    (guarantees : ∀ s ∈ earlier, table.GuaranteesOn s)
    {row : Array (F p)} (hrow : row ∈ table.table)
    (hbranch : c.rowOperations.ChannelGuarantees Branch.channelC (table.environment row)) :
    c.rowOperations.FullGuarantees (table.environment row) := by
  rw [Component.rowOperations, GeneralFormalCircuit.guarantees_iff]
  intro ch hch
  have hin : ch ∈ channels prog :=
    (ensemble prog hprog tsBase finalPcTs pages hpages).tables_channels c hmem
      (List.mem_append_left _ hch)
  have whole : ∀ {ch' : RawChannel (F p)}, ({ channel := ch' } : Stage (F p)) ∈ lower prog →
      c.rowOperations.ChannelGuarantees ch' (table.environment row) :=
    fun h => rowChannelGuarantees h_comp guarantees hrow (hlower _ h)
  have hbase : ∀ s ∈ base prog, s ∈ earlier := fun s hs => hlower s (mem_lower_of_base hs)
  simp only [channels, List.mem_cons, List.not_mem_nil, or_false] at hin
  rcases hin with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · intro j hj hc
    by_cases h : IsDivrem (j.eval (table.environment row)).msg
    · exact rowStageGuarantee h_comp guarantees hrow (hbase stageDivrem (by simp [base])) hj hc h
    · exact rowStageGuarantee h_comp guarantees hrow (hbase stageQuery (by simp [base])) hj hc
        (by simp [stageQuery, h])
  · exact whole (by simp [lower, base])
  · intro j hj hc
    exact rowStageGuarantee h_comp guarantees hrow (hreg _ (ZMod.val_lt _)) hj hc
      (decide_eq_true rfl)
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, answers])
  · exact whole (by simp [lower, base])
  · exact hbranch
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · exact whole (by simp [lower, base])
  · intro j hj hc
    exact rowStageGuarantee h_comp guarantees hrow
      (hlower _ (memStage_mem_lower (ZMod.val_lt _))) hj hc (decide_eq_true rfl)
  · exact whole (by simp [lower, answers])
  · exact whole (by simp [lower, answers])
  · exact whole (by simp [lower])

/-! ## CPU -/

omit [NeZero (DECODE.table prog).table.length] in
/-- CPU at a timestamp of `REG`: `CPU.reg_requirements`, fed the stages already finished. -/
theorem cpu_regStage {k : ℕ} {earlier : List (Stage (F p))}
    (hlt : ∀ j < k, (regStage j : Stage (F p)) ∈ earlier)
    (hd : ({ channel := (DECODE.channel prog).counted muMax } : Stage (F p)) ∈ earlier)
    (hb : ({ channel := Bitwise.AreBytes.toRaw } : Stage (F p)) ∈ earlier)
    (hh : ({ channel := Bitwise.IsHalf.counted muMax } : Stage (F p)) ∈ earlier)
    (hm : ({ channel := MemoryOp.channelC } : Stage (F p)) ∈ earlier) :
    (cpuComponent prog hprog tsBase).RequirementsAfterOn (regStage k) earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions constraints guarantees row hrow i hi hchan hcls
  have hc := constraints row hrow
  rw [h_comp, Component.constraintsHold_iff] at hc
  have ha := assumptions row hrow
  rw [h_comp] at ha
  have req := CPU.reg_requirements (prog := prog) (tsBase := tsBase) (k := k) hprog
    (input := varFromOffset CPU.Row 0) (offset := size CPU.Row)
    (env := table.environment row)
    (by rw [eval_varFromOffset_valueFromOffset]; exact ha) hc
    (rowChannelGuarantees h_comp guarantees hrow hd)
    (rowChannelGuarantees h_comp guarantees hrow hb)
    (rowChannelGuarantees h_comp guarantees hrow hh)
    (rowChannelGuarantees h_comp guarantees hrow hm)
    (Operations.forall_interactionsWith_iff.mpr fun j hj hch hts =>
      rowStageGuarantee h_comp guarantees hrow (hlt _ hts) hj hch (decide_eq_true rfl))
  exact Operations.forall_interactionsWith_iff.mp req i hi hchan (of_decide_eq_true hcls)

omit [NeZero (DECODE.table prog).table.length] in
/-- CPU on any bus but `REG` and `BRANCH`: its pulls go out under flags its own constraints
make bits. -/
theorem cpu_flags {stage : Stage (F p)} {earlier : List (Stage (F p))}
    (hr : stage.channel ≠ Reg.channelC) (hb : stage.channel ≠ Branch.channelC) :
    (cpuComponent prog hprog tsBase).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp _ constraints _ row hrow i hi hchan _
  have hc := constraints row hrow
  rw [h_comp, Component.constraintsHold_iff] at hc
  exact CPU.flag_requirements hc i hi (hchan ▸ hr) (hchan ▸ hb)

/-- CPU on `BRANCH`, the last stage. If `branch_cond` is a count there is nothing to show.
If it is not, the pull is granted nothing, so the row has every guarantee and soundness says
`branch_cond` is a bit. -/
theorem cpu_branch (fts : F p) {earlier : List (Stage (F p))}
    (hreg : ∀ k < p, (regStage k : Stage (F p)) ∈ earlier)
    (hlower : ∀ s ∈ lower prog, s ∈ earlier) :
    (cpuComponent prog hprog tsBase).RequirementsAfterOn { channel := Branch.channelC }
      earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions constraints guarantees row hrow i hi hchan _
  rcases CPU.branch_requirement_or_guarantee (prog := prog) (tsBase := tsBase)
    (input := varFromOffset CPU.Row 0) (offset := size CPU.Row)
    (env := table.environment row) with h | h
  · exact h i hi hchan
  · have hc := constraints row hrow
    rw [h_comp] at hc
    have hca := Table.circuitAssumptions_of_assumptions _ assumptions row hrow
    rw [h_comp] at hca
    have full := fullGuarantees hprog tsBase fts [] MemoryParts.pagesNamed_nil
      (by simp [ensemble]) hreg hlower h_comp guarantees hrow h
    exact (Component.requirements_iff _).mp
      (Component.weakSoundness hca hc ((Component.guarantees_iff _).mpr full)).2 i hi

/-! ## REGISTER, HALT and MEMW_R -/

/-- REGISTER owes what its preprocessed columns say: an initial value of two words, pulls
under a bit. -/
theorem register_requirements {env : Environment (F p)} {input : Var REGISTER.Row (F p)}
    {offset : ℕ} (fts : F p) (h : Preprocessed (eval env input)) :
    ((REGISTER.main fts input).operations offset).FullRequirements env := by
  obtain ⟨v_offset, v_init0, v_init1, v_fini0, v_fini1, v_isPc, v_ts⟩ := input
  simp only [Preprocessed, circuit_norm, explicit_provable_type] at h
  intro i hi
  simp only [circuit_norm, REGISTER.main, REGISTER.initMsg, REGISTER.finalMsg,
    REGISTER.finalPcMsg] at hi
  obtain ⟨hpc, hinit⟩ := h
  rcases hi with rfl | rfl | rfl
  · simp only [circuit_norm, Reg.channel, Reg.Guarantees]
    exact hinit
  · simp only [circuit_norm]
    exact eq_zero_or_countUpTo hpc
  · simp only [circuit_norm]
    rcases hpc with e | e
    · exact .inr (by rw [e, sub_zero]; exact countUpTo_one)
    · exact .inl (by rw [e, sub_self])

theorem register_any (stage : Stage (F p)) (earlier : List (Stage (F p))) :
    (registerComponent finalPcTs).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions _ _ row hrow i hi _ _
  have ha := assumptions row hrow
  rw [h_comp] at ha
  exact register_requirements (input := varFromOffset REGISTER.Row 0) finalPcTs
    (by rw [eval_varFromOffset_valueFromOffset]; exact ha) i hi

/-- HALT has no constraint and every one of its pulls is granted nothing it could fail to
get: `MEMW` is a balance-only bus and its one `REG` pull is the `pc`'s. So it owes what
soundness says at any stage. -/
theorem halt_any (stage : Stage (F p)) (earlier : List (Stage (F p))) :
    (haltComponent : Component (F p)).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions constraints _ row hrow i hi _ _
  have hc := constraints row hrow
  rw [h_comp] at hc
  have hca := Table.circuitAssumptions_of_assumptions _ assumptions row hrow
  rw [h_comp] at hca
  have full : (haltComponent : Component (F p)).rowOperations.FullGuarantees
      (table.environment row) := by
    intro j hj
    simp only [circuit_norm, Component.rowOperations, haltComponent, haltCircuit, HALT.main]
      at hj
    repeat' rcases hj with rfl | hj
    all_goals simp [circuit_norm, Reg.channel, Reg.Guarantees, Reg.pcReg, Memw.readChannel,
      Memw.writeChannel, Memw.Guarantees, Ecall.channel]
  exact (Component.requirements_iff _).mp
    (Component.weakSoundness hca hc ((Component.guarantees_iff _).mpr full)).2 i hi

/-- What MEMW_R owes off `REG`: `IS_HALF` pulls under `μ`, a bit, and two `MEMW` answers,
which owe nothing. -/
theorem memwR_other_requirements {env : Environment (F p)} {input : Var MEMW_R.Row (F p)}
    {offset : ℕ} (hc : ((MEMW_R.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEMW_R.main input).operations offset).interactions,
      i.channel ≠ Reg.channelC → i.Requirements env := by
  obtain ⟨v_reg, v_ts0, v_ts1, v_val0, v_val1, v_old0, v_old1, v_d0, v_d1, v_muRead, v_muWrite,
    v_muKeep⟩ := input
  simp only [circuit_norm, MEMW_R.main, isBit, MEMW_R.mu, forall_eq_or_imp, forall_eq] at hc
  intro i hi hr
  simp only [circuit_norm, MEMW_R.main, isBit, MEMW_R.mu] at hi
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp hc.2.2.2.1)
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl
  · exact absurd rfl hr
  · exact absurd rfl hr
  · simp only [circuit_norm]; exact hcount
  · simp only [circuit_norm]; exact hcount
  · simp [circuit_norm, Memw.readChannel, Memw.Guarantees]
  · simp [circuit_norm, Memw.writeChannel, Memw.Guarantees]

/-- **What MEMW_R owes `REG` at timestamp `k`.** Off a keep-alive the value is its
requester's, assumed two words. A keep-alive hands on the value it consumed, at an earlier
timestamp because the row does not wrap. -/
theorem memwR_reg_requirements {env : Environment (F p)} {input : Var MEMW_R.Row (F p)}
    {offset k : ℕ} (hw : MEMW_R.RequestIsWords (eval env input)) (hn : NoWrap (eval env input))
    (hc : ((MEMW_R.main input).operations offset).ConstraintsHold env)
    (greg : ∀ j ∈ ((MEMW_R.main input).operations offset).interactionsWith Reg.channelC,
      Reg.tsOf (j.eval env).msg < k → j.Guarantees env) :
    ∀ i ∈ ((MEMW_R.main input).operations offset).interactionsWith Reg.channelC,
      Reg.tsOf (i.eval env).msg = k → i.Requirements env := by
  obtain ⟨v_reg, v_ts0, v_ts1, v_val0, v_val1, v_old0, v_old1, v_d0, v_d1, v_muRead, v_muWrite,
    v_muKeep⟩ := input
  simp only [circuit_norm, MEMW_R.main, isBit, MEMW_R.mu, forall_eq_or_imp, forall_eq] at hc
  simp only [MEMW_R.RequestIsWords, NoWrap, MEMW_R.mu, MEMW_R.tsVal, MEMW_R.prevTsVal, Reg.pcReg,
    circuit_norm, explicit_provable_type] at hw hn
  have n1 : ∀ G, Channel.counted muMax ({ name := "IS_HALF", Guarantees := G } :
      Channel (F p) field) ≠ (Reg.channelC : RawChannel (F p)) :=
    fun G => CPU.ne_of_name (by simp [Channel.counted, Reg.channel])
  have n2 : Memw.writeChannel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    CPU.ne_of_name (by simp [Channel.counted, Memw.writeChannel, Reg.channel])
  have n3 : Memw.readChannel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    CPU.ne_of_name (by simp [Channel.counted, Memw.readChannel, Reg.channel])
  simp only [circuit_norm, MEMW_R.main, isBit, MEMW_R.mu] at greg ⊢
  simp only [n1, n2, n3, Reg.channelC, ↓reduceIte, List.not_mem_nil, Reg.tsOf_pulled,
    Reg.tsOf_emitted] at greg ⊢
  simp only [circuit_norm, Reg.channel, Reg.Guarantees, Reg.pcReg, MEMW_R.ts, MEMW_R.prevTs]
    at greg ⊢
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp hc.2.2.2.1)
  refine ⟨fun _ => hcount, fun hk h0 hreg => ?_⟩
  by_cases hk0 : Expression.eval env v_muKeep = 0
  · exact hw hk0 hreg
  · have e0 := sub_eq_zero.mp ((mul_eq_zero.mp hc.2.2.2.2.1).resolve_left hk0)
    have e1 := sub_eq_zero.mp ((mul_eq_zero.mp hc.2.2.2.2.2).resolve_left hk0)
    rw [← e0, ← e1]
    exact greg (hk ▸ hn h0) (hcount.resolve_left h0) hreg

theorem memwR_regStage {k : ℕ} {earlier : List (Stage (F p))}
    (hlt : ∀ j < k, (regStage j : Stage (F p)) ∈ earlier) :
    (memwRComponent : Component (F p)).RequirementsAfterOn (regStage k) earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions constraints guarantees row hrow i hi hchan hcls
  have hc := constraints row hrow
  rw [h_comp, Component.constraintsHold_iff] at hc
  have ha := assumptions row hrow
  rw [h_comp] at ha
  have req := memwR_reg_requirements (k := k) (input := varFromOffset MEMW_R.Row 0)
    (offset := size MEMW_R.Row) (env := table.environment row)
    (by rw [eval_varFromOffset_valueFromOffset]; exact ha.1)
    (by rw [eval_varFromOffset_valueFromOffset]; exact ha.2) hc
    (Operations.forall_interactionsWith_iff.mpr fun j hj hch hts =>
      rowStageGuarantee h_comp guarantees hrow (hlt _ hts) hj hch (decide_eq_true rfl))
  exact Operations.forall_interactionsWith_iff.mp req i hi hchan (of_decide_eq_true hcls)

theorem memwR_other {stage : Stage (F p)} {earlier : List (Stage (F p))}
    (hr : stage.channel ≠ Reg.channelC) :
    (memwRComponent : Component (F p)).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp _ constraints _ row hrow i hi hchan _
  have hc := constraints row hrow
  rw [h_comp, Component.constraintsHold_iff] at hc
  exact memwR_other_requirements hc i hi (hchan ▸ hr)

/-! ## The finishing order, component by component -/

/-- Staged requirements from a requirement that holds whatever is finished before. -/
theorem staged_of_forall {c : Component (F p)} : ∀ {l : List (Stage (F p))},
    (∀ s ∈ l, ∀ earlier, c.RequirementsAfterOn s earlier) → c.StagedRequirementsOn l
  | [], _ => trivial
  | s :: _, h => ⟨h s List.mem_cons_self _,
      staged_of_forall fun t ht => h t (List.mem_cons_of_mem _ ht)⟩

/-- Two buses are different channels when their names differ. -/
local macro "bus_ne" : tactic =>
  `(tactic| (
    intro h
    have := congrArg RawChannel.name h
    set_option linter.unusedSimpArgs false in
    simp [Channel.counted, Channel.toRaw, StaticLookupChannel.toChannel, Alu.channel,
      Branch.channel, Reg.channel, Cpu32.channel, MemoryOp.channel, Ecall.channel,
      Memw.readChannel, Memw.writeChannel, DECODE.channel, DECODE.table, Bitwise.AreBytes,
      Bitwise.IsHalf, Bitwise.Msb16, Bitwise.IsB20, Bitwise.Zero, Bitwise.ByteAlu, Bitwise.Hwsl,
      Bitwise.areBytesTable, Bitwise.isHalfTable, Bitwise.msb16Table, Bitwise.isB20Table,
      Bitwise.zeroTable, Bitwise.byteAluTable, Bitwise.hwslTable, stageDivrem, stageQuery,
      regStage, memStage, MemWord.channel, MemWordMsg.writeChannel, MemWordMsg.accessChannel,
      Bitwise.Msb8, Bitwise.msb8Table] at this))

/-- A stage on a bus the component owes nothing on. -/
local macro "not_owed" : tactic =>
  `(tactic| (
    refine Component.requirementsAfterOn_of_not_mem _ ?_
    set_option linter.unusedSimpArgs false in
    simp only [LtStaged.ltComponent_requirements, DvrmStaged.mulComponent_requirements,
      DvrmStaged.dvrmComponent_requirements, eqComponent_channelsWithRequirements,
      shiftComponent_requirements, bytewiseComponent_requirements, branchComponent_requirements,
      Alu.channelC, LT.IsHalfC, LT.Msb16C, MUL.IsHalfC, MUL.IsB20C, DVRM.AluC, DVRM.IsHalfC,
      DVRM.ZeroC, BYTEWISE.ByteAluC, BRANCH.ByteAluC, BRANCH.IsHalfC, List.mem_cons,
      List.not_mem_nil, or_false, not_or]
    and_intros <;> bus_ne))

omit [NeZero (DECODE.table prog).table.length] in
lemma base_ne_reg : ∀ s ∈ base prog, s.channel ≠ Reg.channelC := by
  intro s hs
  simp only [base, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl <;>
    bus_ne

omit [NeZero (DECODE.table prog).table.length] in
lemma lower_ne_reg : ∀ s ∈ lower prog, s.channel ≠ Reg.channelC := by
  intro s hs
  rcases lower_cases hs with hs | hs | rfl | hs
  · simp only [answers, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl <;> bus_ne
  · rw [channel_of_mem_memStages hs]; bus_ne
  · bus_ne
  · exact base_ne_reg s hs

omit [NeZero (DECODE.table prog).table.length] in
lemma base_ne_branch : ∀ s ∈ base prog, s.channel ≠ Branch.channelC := by
  intro s hs
  simp only [base, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl <;>
    bus_ne

omit [NeZero (DECODE.table prog).table.length] in
lemma lower_ne_branch : ∀ s ∈ lower prog, s.channel ≠ Branch.channelC := by
  intro s hs
  rcases lower_cases hs with hs | hs | rfl | hs
  · simp only [answers, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl <;> bus_ne
  · rw [channel_of_mem_memStages hs]; bus_ne
  · bus_ne
  · exact base_ne_branch s hs

/-- A component with no requirement on `MEM_WORD` owes nothing at any timestamp. -/
theorem staged_memStages_of_not_mem {c : Component (F p)} {l : List (Stage (F p))}
    (h : MemWord.channelC ∉ c.circuit.channelsWithRequirements) (hl : c.StagedRequirementsOn l) :
    ∀ n, c.StagedRequirementsOn (memStages n ++ l)
  | 0 => hl
  | n + 1 => ⟨Component.requirementsAfterOn_of_not_mem _ h, staged_memStages_of_not_mem h hl n⟩

omit [NeZero (DECODE.table prog).table.length] in
/-- A chip on the model's canonical buses owes nothing on the memory's. -/
theorem staged_lower {c : Component (F p)} (hc : c.circuit.channels ⊆ Buses.modelChannels)
    (hb : c.StagedRequirementsOn (base prog)) : c.StagedRequirementsOn (lower prog) := by
  have hn : ∀ ch : RawChannel (F p),
      ch.name ∈ ["MEMORY", "MEM_WORD_ACCESS", "MEM_WORD_MSG", "MEM_WORD", "MSB8"] →
      ch ∉ c.circuit.channelsWithRequirements := by
    intro ch hname hmem
    have := List.mem_map_of_mem (f := RawChannel.name) (hc (List.mem_append_right _ hmem))
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hname
    rcases hname with h | h | h | h | h <;> (rw [h] at this; revert this; decide)
  show c.StagedRequirementsOn (_ :: _ :: _ :: (memStages p ++ (_ :: base prog)))
  exact ⟨Component.requirementsAfterOn_of_not_mem _
      (hn _ (by simp [Channel.counted, MemoryOp.channel])),
    Component.requirementsAfterOn_of_not_mem _
      (hn _ (by simp [Channel.counted, MemWordMsg.accessChannel])),
    Component.requirementsAfterOn_of_not_mem _
      (hn _ (by simp [Channel.counted, MemWordMsg.writeChannel])),
    staged_memStages_of_not_mem (hn _ (by simp [Channel.counted, MemWord.channel]))
      (show c.StagedRequirementsOn (_ :: base prog) from
        ⟨Component.requirementsAfterOn_of_not_mem _
          (hn _ (by simp [Channel.counted, Bitwise.Msb8, Bitwise.msb8Table,
            StaticLookupChannel.toChannel])), hb⟩) p⟩

omit [NeZero (DECODE.table prog).table.length] in
theorem lt_staged : ltComponent.StagedRequirementsOn (finished prog) := by
  have easy : ∀ {earlier : List (Stage (F p))} (stage : Stage (F p)),
      ({ channel := Bitwise.AreBytes.toRaw } : Stage (F p)) ∈ earlier →
      ({ channel := Bitwise.IsHalf.counted muMax } : Stage (F p)) ∈ earlier →
      ({ channel := Bitwise.Msb16.counted muMax } : Stage (F p)) ∈ earlier →
      ltComponent.RequirementsAfterOn stage earlier :=
    fun _ hab hih hms => Component.requirementsAfterOn_of_guarantees_subset
      (DvrmStaged.lt_guarantees_in hab hih hms)
  have counted : ∀ {c : RawChannel (F p)}, (c = LT.IsHalfC ∨ c = LT.Msb16C) →
      ∀ {earlier : List (Stage (F p))},
      ({ channel := Bitwise.AreBytes.toRaw } : Stage (F p)) ∈ earlier →
      ltComponent.RequirementsAfterOn { channel := c } earlier := by
    intro c hc earlier hab
    refine Component.requirementsAfterOn_of_requirementsAfter
      (LtStaged.lt_requirementsAfter_counted hc (List.mem_singleton_self _)) ?_
    intro c' hc'
    simp only [List.mem_singleton] at hc'
    exact ⟨_, hc' ▸ hab, rfl, fun _ => rfl⟩
  refine ⟨?_, staged_regStages_of_not_mem ?_
    (staged_lower (Buses.subset_modelChannels Buses.lt_canonical) ?_) p⟩
  · not_owed
  · simp only [LtStaged.ltComponent_requirements, List.mem_cons, List.not_mem_nil, or_false,
      not_or]
    and_intros <;> bus_ne
  · refine ⟨easy _ (by simp) (by simp) (by simp), easy _ (by simp) (by simp) (by simp),
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, counted (.inr rfl) (by simp), counted (.inl rfl) (by simp),
      ?_, ?_, ?_, trivial⟩
    all_goals not_owed

omit [NeZero (DECODE.table prog).table.length] in
theorem mul_staged : mulComponent.StagedRequirementsOn (finished prog) := by
  have easy : ∀ {earlier : List (Stage (F p))} (stage : Stage (F p)),
      ({ channel := Bitwise.AreBytes.toRaw } : Stage (F p)) ∈ earlier →
      ({ channel := Bitwise.IsHalf.counted muMax } : Stage (F p)) ∈ earlier →
      ({ channel := Bitwise.Msb16.counted muMax } : Stage (F p)) ∈ earlier →
      ({ channel := Bitwise.IsB20.counted muMax } : Stage (F p)) ∈ earlier →
      mulComponent.RequirementsAfterOn stage earlier :=
    fun _ hab hih hms hb2 => Component.requirementsAfterOn_of_guarantees_subset
      (DvrmStaged.mul_guarantees_in hab hih hms hb2)
  have counted : ∀ {c : RawChannel (F p)}, (c = MUL.IsHalfC ∨ c = MUL.IsB20C) →
      ∀ {earlier : List (Stage (F p))},
      ({ channel := Bitwise.AreBytes.toRaw } : Stage (F p)) ∈ earlier →
      mulComponent.RequirementsAfterOn { channel := c } earlier := by
    intro c hc earlier hab
    refine Component.requirementsAfterOn_of_requirementsAfter
      (DvrmStaged.mul_requirementsAfter_counted hc (List.mem_singleton_self _)) ?_
    intro c' hc'
    simp only [List.mem_singleton] at hc'
    exact ⟨_, hc' ▸ hab, rfl, fun _ => rfl⟩
  refine ⟨?_, staged_regStages_of_not_mem ?_
    (staged_lower (Buses.subset_modelChannels Buses.mul_canonical) ?_) p⟩
  · not_owed
  · simp only [DvrmStaged.mulComponent_requirements, List.mem_cons, List.not_mem_nil, or_false,
      not_or]
    and_intros <;> bus_ne
  · refine ⟨easy _ (by simp) (by simp) (by simp) (by simp),
      easy _ (by simp) (by simp) (by simp) (by simp),
      ?_, ?_, ?_, ?_, ?_, ?_, counted (.inr rfl) (by simp), ?_, counted (.inl rfl) (by simp),
      ?_, ?_, ?_, trivial⟩
    all_goals not_owed

omit [NeZero (DECODE.table prog).table.length] in
theorem dvrm_staged : dvrmComponent.StagedRequirementsOn (finished prog) := by
  have counted : ∀ {c : RawChannel (F p)} {ecs : List (RawChannel (F p))},
      dvrmComponent.RequirementsAfter c ecs →
      ∀ {earlier : List (Stage (F p))},
      (∀ c' ∈ ecs, ({ channel := c' } : Stage (F p)) ∈ earlier) →
      dvrmComponent.RequirementsAfterOn { channel := c } earlier := by
    intro c ecs h earlier hmem
    exact Component.requirementsAfterOn_of_requirementsAfter h
      fun c' hc' => ⟨_, hmem c' hc', rfl, fun _ => rfl⟩
  refine ⟨?_, staged_regStages_of_not_mem ?_
    (staged_lower (Buses.subset_modelChannels Buses.dvrm_canonical) ?_) p⟩
  · not_owed
  · simp only [DvrmStaged.dvrmComponent_requirements, List.mem_cons, List.not_mem_nil,
      or_false, not_or]
    and_intros <;> bus_ne
  · refine ⟨DvrmStaged.dvrm_stageDivrem (by simp) (by simp) (by simp) (by simp) (by simp),
      DvrmStaged.dvrm_stageQuery (by simp),
      ?_, ?_, ?_, ?_, ?_,
      counted (DvrmStaged.dvrm_requirementsAfter_zero
        (earlier := [Bitwise.AreBytes.toRaw, DVRM.Msb16C]) (by simp) (by simp)) (by simp),
      ?_, ?_,
      counted (DvrmStaged.dvrm_requirementsAfter_isHalf
        (earlier := [Bitwise.AreBytes.toRaw]) (by simp)) (by simp),
      ?_, ?_, ?_, trivial⟩
    all_goals not_owed

/-! ### The four chips with no stage of their own

EQ and SHIFT owe only on `ALU`, and what they owe there follows from the static lookups.
BYTEWISE and BRANCH also pull under `μ`, a byte by their own `ARE_BYTES` pull. -/

/-- The static lookups, as whole-channel stages. -/
def staticStages : List (Stage (F p)) :=
  [ { channel := Bitwise.Zero.counted muMax }, { channel := Bitwise.IsB20.counted muMax }
  , { channel := Bitwise.Msb16.counted muMax }, { channel := Bitwise.IsHalf.counted muMax }
  , { channel := Bitwise.ByteAlu.counted muMax }, { channel := Bitwise.Hwsl.toRaw }
  , { channel := Bitwise.AreBytes.toRaw } ]

def staticNames : List String :=
  ["ZERO", "IS_B20", "MSB16", "IS_HALF", "BYTE_ALU", "HWSL", "ARE_BYTES"]

/-- A chip that receives on static lookups only has every guarantee once they are finished. -/
lemma static_guarantees_in {c : Component (F p)}
    (hcanon : c.circuit.channels ⊆ Buses.modelChannels)
    (hnames : ∀ n ∈ c.circuit.channelsWithGuarantees.map (·.name), n ∈ staticNames)
    {earlier : List (Stage (F p))} (h : ∀ s ∈ (staticStages : List (Stage (F p))), s ∈ earlier) :
    ∀ ch ∈ c.circuit.channelsWithGuarantees, ∀ msg : Array (F p),
      ∃ s ∈ earlier, s.channel = ch ∧ s.cls msg := by
  intro ch hch msg
  have hn := hnames _ (List.mem_map_of_mem hch)
  have hm := hcanon (List.mem_append_left _ hch)
  simp only [Buses.modelChannels, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  -- in `modelChannels`' order: the static lookups have a stage, the rest are not pulled
  · exact absurd hn (by decide)
  · exact ⟨{ channel := Bitwise.AreBytes.toRaw }, h _ (by simp [staticStages]), rfl, rfl⟩
  · exact absurd hn (by decide)
  · exact ⟨{ channel := Bitwise.ByteAlu.counted muMax }, h _ (by simp [staticStages]), rfl, rfl⟩
  · exact ⟨{ channel := Bitwise.Hwsl.toRaw }, h _ (by simp [staticStages]), rfl, rfl⟩
  · exact ⟨{ channel := Bitwise.IsB20.counted muMax }, h _ (by simp [staticStages]), rfl, rfl⟩
  · exact ⟨{ channel := Bitwise.IsHalf.counted muMax }, h _ (by simp [staticStages]), rfl, rfl⟩
  · exact absurd hn (by decide)
  · exact absurd hn (by decide)
  · exact absurd hn (by decide)
  · exact absurd hn (by decide)
  · exact ⟨{ channel := Bitwise.Msb16.counted muMax }, h _ (by simp [staticStages]), rfl, rfl⟩
  · exact ⟨{ channel := Bitwise.Zero.counted muMax }, h _ (by simp [staticStages]), rfl, rfl⟩

omit [NeZero (DECODE.table prog).table.length] in
lemma static_mem_base : ∀ s ∈ (staticStages : List (Stage (F p))), s ∈ base prog := by
  simp [staticStages, base]

omit [NeZero (DECODE.table prog).table.length] in
theorem eq_staged : (eqComponent : Component (F p)).StagedRequirementsOn (finished prog) := by
  have easy : ∀ {earlier : List (Stage (F p))} (stage : Stage (F p)),
      (∀ s ∈ (staticStages : List (Stage (F p))), s ∈ earlier) →
      (eqComponent : Component (F p)).RequirementsAfterOn stage earlier :=
    fun _ h => Component.requirementsAfterOn_of_guarantees_subset
      (static_guarantees_in (Buses.subset_modelChannels Buses.eq_canonical) (by decide) h)
  refine ⟨?_, staged_regStages_of_not_mem ?_
    (staged_lower (Buses.subset_modelChannels Buses.eq_canonical) ?_) p⟩
  · not_owed
  · simp only [eqComponent_channelsWithRequirements, List.mem_cons, List.not_mem_nil, or_false]
    bus_ne
  · refine ⟨easy _ (by simp [staticStages]), easy _ (by simp [staticStages]),
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, trivial⟩
    all_goals not_owed

omit [NeZero (DECODE.table prog).table.length] in
theorem shift_staged :
    (shiftComponent : Component (F p)).StagedRequirementsOn (finished prog) := by
  have easy : ∀ {earlier : List (Stage (F p))} (stage : Stage (F p)),
      (∀ s ∈ (staticStages : List (Stage (F p))), s ∈ earlier) →
      (shiftComponent : Component (F p)).RequirementsAfterOn stage earlier :=
    fun _ h => Component.requirementsAfterOn_of_guarantees_subset
      (static_guarantees_in (Buses.subset_modelChannels Buses.shift_canonical) (by decide) h)
  refine ⟨?_, staged_regStages_of_not_mem ?_
    (staged_lower (Buses.subset_modelChannels Buses.shift_canonical) ?_) p⟩
  · not_owed
  · simp only [shiftComponent_requirements, List.mem_cons, List.not_mem_nil, or_false]
    bus_ne
  · refine ⟨easy _ (by simp [staticStages]), easy _ (by simp [staticStages]),
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, trivial⟩
    all_goals not_owed

/-- Dismisses an interaction that is on another bus than the one `hch` says, by its name. -/
local macro "other_bus" hch:ident : tactic =>
  `(tactic| (
    have hname := congrArg RawChannel.name $hch
    set_option linter.unusedSimpArgs false in
    simp [circuit_norm, Channel.counted, Channel.toRaw, StaticLookupChannel.toChannel,
      Alu.channel, Branch.channel, Bitwise.AreBytes, Bitwise.IsHalf, Bitwise.ByteAlu,
      Bitwise.areBytesTable, Bitwise.isHalfTable, Bitwise.byteAluTable] at hname))

/-- BYTEWISE's `μ` is a byte by its own `ARE_BYTES` pull, hence an inactive or counted pull. -/
theorem bytewise_mu {env : Environment (F p)} {input : Var BYTEWISE.Row (F p)} {offset : ℕ}
    (g : ((BYTEWISE.main input).operations offset).ChannelGuarantees Bitwise.AreBytes.toRaw
      env) :
    Expression.eval env input.mu = 0 ∨ CountUpTo muMax (Expression.eval env input.mu) := by
  obtain ⟨v_a0, v_a1, v_a2, v_a3, v_a4, v_a5, v_a6, v_a7, v_b0, v_b1, v_b2, v_b3, v_b4, v_b5, v_b6, v_b7, v_op, v_res0, v_res1, v_res2, v_res3, v_res4, v_res5, v_res6, v_res7, v_mu⟩ := input
  simp only [circuit_norm, BYTEWISE.main, areBytes, BYTEWISE.word, Bitwise.AreBytes,
    Bitwise.areBytesTable, StaticLookupChannel.toChannel, forall_eq_or_imp, forall_eq] at g
  exact LtStaged.mu_count g.1.1

/-- What BYTEWISE owes off `ALU`: pulls under `μ`. -/
theorem bytewise_pull_requirements {env : Environment (F p)} {input : Var BYTEWISE.Row (F p)}
    {offset : ℕ}
    (hmu : Expression.eval env input.mu = 0 ∨ CountUpTo muMax (Expression.eval env input.mu)) :
    ∀ i ∈ ((BYTEWISE.main input).operations offset).interactions,
      i.channel ≠ Alu.channelC → i.Requirements env := by
  obtain ⟨v_a0, v_a1, v_a2, v_a3, v_a4, v_a5, v_a6, v_a7, v_b0, v_b1, v_b2, v_b3, v_b4, v_b5, v_b6, v_b7, v_op, v_res0, v_res1, v_res2, v_res3, v_res4, v_res5, v_res6, v_res7, v_mu⟩ := input
  intro i hi hch
  simp only [circuit_norm, BYTEWISE.main, areBytes, BYTEWISE.word] at hi
  repeat' rcases hi with rfl | hi
  all_goals first
    | exact absurd rfl hch
    | (simp only [circuit_norm]; done)
    | (simp only [circuit_norm]; exact hmu)

/-- BYTEWISE's one `ARE_BYTES` pull goes out once. -/
theorem bytewise_areBytes_requirements {env : Environment (F p)}
    {input : Var BYTEWISE.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((BYTEWISE.main input).operations offset).interactions,
      i.channel = Bitwise.AreBytes.toRaw → i.Requirements env := by
  obtain ⟨v_a0, v_a1, v_a2, v_a3, v_a4, v_a5, v_a6, v_a7, v_b0, v_b1, v_b2, v_b3, v_b4, v_b5, v_b6, v_b7, v_op, v_res0, v_res1, v_res2, v_res3, v_res4, v_res5, v_res6, v_res7, v_mu⟩ := input
  intro i hi hch
  simp only [circuit_norm, BYTEWISE.main, areBytes, BYTEWISE.word] at hi
  repeat' rcases hi with rfl | hi
  all_goals first
    | (simp only [circuit_norm]; done)
    | other_bus hch

/-- BRANCH's `μ` is a byte by its own `ARE_BYTES` pull. -/
theorem branch_mu {env : Environment (F p)} {input : Var BRANCH.Row (F p)} {offset : ℕ}
    (g : ((BRANCH.main input).operations offset).ChannelGuarantees Bitwise.AreBytes.toRaw env) :
    Expression.eval env input.mu = 0 ∨ CountUpTo muMax (Expression.eval env input.mu) := by
  obtain ⟨v_pc0, v_pc1, v_offset0, v_offset1, v_register0, v_register1, v_jalr, v_nextPcHigh0, v_nextPcHigh1, v_nextPcHigh2, v_nextPcLow0, v_nextPcLow1, v_unmaskedLowByte, v_mu⟩ := input
  simp only [circuit_norm, BRANCH.main, areBytes, isBit, addIf, isBitIf, Bitwise.AreBytes,
    Bitwise.areBytesTable, StaticLookupChannel.toChannel, forall_eq_or_imp, forall_eq] at g
  exact LtStaged.mu_count g.1.1

/-- What BRANCH owes off `BRANCH`: pulls under `μ`. -/
theorem branch_pull_requirements {env : Environment (F p)} {input : Var BRANCH.Row (F p)}
    {offset : ℕ}
    (hmu : Expression.eval env input.mu = 0 ∨ CountUpTo muMax (Expression.eval env input.mu)) :
    ∀ i ∈ ((BRANCH.main input).operations offset).interactions,
      i.channel ≠ Branch.channelC → i.Requirements env := by
  obtain ⟨v_pc0, v_pc1, v_offset0, v_offset1, v_register0, v_register1, v_jalr, v_nextPcHigh0, v_nextPcHigh1, v_nextPcHigh2, v_nextPcLow0, v_nextPcLow1, v_unmaskedLowByte, v_mu⟩ := input
  intro i hi hch
  simp only [circuit_norm, BRANCH.main, areBytes, isBit, addIf, isBitIf] at hi
  repeat' rcases hi with rfl | hi
  all_goals first
    | exact absurd rfl hch
    | (simp only [circuit_norm]; done)
    | (simp only [circuit_norm]; exact hmu)

omit [NeZero (DECODE.table prog).table.length] in
theorem bytewise_staged :
    (bytewiseComponent : Component (F p)).StagedRequirementsOn (finished prog) := by
  have easy : ∀ {earlier : List (Stage (F p))} (stage : Stage (F p)),
      (∀ s ∈ (staticStages : List (Stage (F p))), s ∈ earlier) →
      (bytewiseComponent : Component (F p)).RequirementsAfterOn stage earlier :=
    fun _ h => Component.requirementsAfterOn_of_guarantees_subset
      (static_guarantees_in (Buses.subset_modelChannels Buses.bytewise_canonical) (by decide) h)
  have counted : ∀ {earlier : List (Stage (F p))},
      ({ channel := Bitwise.AreBytes.toRaw } : Stage (F p)) ∈ earlier →
      (bytewiseComponent : Component (F p)).RequirementsAfterOn
        { channel := Bitwise.ByteAlu.counted muMax } earlier := by
    intro earlier hab
    apply requirementsAfterOn_of_rows
    intro table h_comp _ _ guarantees row hrow i hi hchan _
    exact bytewise_pull_requirements (bytewise_mu (rowChannelGuarantees h_comp guarantees hrow hab))
      i hi (by rw [hchan]; bus_ne)
  have once : ∀ {earlier : List (Stage (F p))},
      (bytewiseComponent : Component (F p)).RequirementsAfterOn
        { channel := Bitwise.AreBytes.toRaw } earlier := by
    intro earlier
    apply requirementsAfterOn_of_rows
    intro table _ _ _ _ row _ i hi hchan _
    exact bytewise_areBytes_requirements i hi hchan
  refine ⟨?_, staged_regStages_of_not_mem ?_
    (staged_lower (Buses.subset_modelChannels Buses.bytewise_canonical) ?_) p⟩
  · not_owed
  · simp only [bytewiseComponent_requirements, List.mem_cons, List.not_mem_nil, or_false,
      not_or]
    and_intros <;> bus_ne
  · refine ⟨easy _ (by simp [staticStages]), easy _ (by simp [staticStages]),
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, counted (by simp), ?_, once, trivial⟩
    all_goals not_owed

omit [NeZero (DECODE.table prog).table.length] in
theorem branch_staged :
    (branchComponent : Component (F p)).StagedRequirementsOn (finished prog) := by
  have counted : ∀ {stage : Stage (F p)} {earlier : List (Stage (F p))},
      stage.channel ≠ Branch.channelC →
      ({ channel := Bitwise.AreBytes.toRaw } : Stage (F p)) ∈ earlier →
      (branchComponent : Component (F p)).RequirementsAfterOn stage earlier := by
    intro stage earlier hne hab
    apply requirementsAfterOn_of_rows
    intro table h_comp _ _ guarantees row hrow i hi hchan _
    exact branch_pull_requirements (branch_mu (rowChannelGuarantees h_comp guarantees hrow hab))
      i hi (by rw [hchan]; exact hne)
  refine ⟨?_, staged_regStages_of_not_mem ?_
    (staged_lower (Buses.subset_modelChannels Buses.branch_canonical) ?_) p⟩
  · exact Component.requirementsAfterOn_of_guarantees_subset
      (static_guarantees_in (Buses.subset_modelChannels Buses.branch_canonical) (by decide)
        fun s hs => List.mem_append_right _ (mem_lower_of_base (static_mem_base s hs)))
  · simp only [branchComponent_requirements, List.mem_cons, List.not_mem_nil, or_false, not_or]
    and_intros <;> bus_ne
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, counted (by bus_ne) (by simp),
      counted (by bus_ne) (by simp), ?_, ?_, trivial⟩
    all_goals not_owed

omit [NeZero (DECODE.table prog).table.length] in
theorem memwR_staged :
    (memwRComponent : Component (F p)).StagedRequirementsOn (finished prog) :=
  ⟨memwR_other (by bus_ne),
    staged_regStages
      (fun _ => memwR_regStage fun _ hj => List.mem_append_left _ (mem_regStages hj))
      (staged_of_forall fun s hs _ => memwR_other (lower_ne_reg s hs)) p⟩

theorem cpu_staged (fts : F p) :
    (cpuComponent prog hprog tsBase).StagedRequirementsOn (finished prog) :=
  ⟨cpu_branch fts (fun _ hk => List.mem_append_left _ (mem_regStages hk))
      (fun _ hs => List.mem_append_right _ hs),
    staged_regStages
      (fun _ => cpu_regStage (fun _ hj => List.mem_append_left _ (mem_regStages hj))
        (List.mem_append_right _ (by simp [lower, answers, base])) (List.mem_append_right _ (by simp [lower, answers, base]))
        (List.mem_append_right _ (by simp [lower, answers, base])) (List.mem_append_right _ (by simp [lower, answers, base])))
      (staged_of_forall fun s hs _ => cpu_flags (lower_ne_reg s hs) (lower_ne_branch s hs)) p⟩

/-! ## The memory tables -/

omit [NeZero (DECODE.table prog).table.length] in
lemma base_names : ∀ s ∈ base prog, s.channel.name ∉ MemoryParts.answerNames := by
  intro s hs
  simp only [base, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl <;>
    simp [MemoryParts.answerNames, Channel.counted, Channel.toRaw, StaticLookupChannel.toChannel,
      Alu.channel, Cpu32.channel, Ecall.channel, Memw.readChannel, Memw.writeChannel,
      DECODE.channel, DECODE.table, Bitwise.AreBytes, Bitwise.IsHalf, Bitwise.Msb16,
      Bitwise.IsB20, Bitwise.Zero, Bitwise.ByteAlu, Bitwise.Hwsl, Bitwise.areBytesTable,
      Bitwise.isHalfTable, Bitwise.msb16Table, Bitwise.isB20Table, Bitwise.zeroTable,
      Bitwise.byteAluTable, Bitwise.hwslTable, stageDivrem, stageQuery]

omit [NeZero (DECODE.table prog).table.length] in
/-- A table that consumes and produces word tokens: `MEM_WORD` at each timestamp from the ones
below, its answers once every token is finished, and a pull anywhere else. -/
theorem access_staged {c : Component (F p)} {T : Environment (F p) → ℕ} (h : Access c T) :
    c.StagedRequirementsOn (finished prog) := by
  have pulled : ∀ {stage : Stage (F p)} {earlier : List (Stage (F p))},
      stage.channel.name ∉ MemoryParts.answerNames → c.RequirementsAfterOn stage earlier := by
    intro stage earlier hn
    refine h.pulled fun i hi hch => ?_
    by_contra hd
    have hp : i.direction = .push := by cases hdir : i.direction <;> simp_all
    exact hn (hch ▸ h.pushes i hi hp)
  have hst : ∀ {earlier : List (Stage (F p))},
      (∀ s ∈ ({ channel := Bitwise.Msb8.counted muMax } :: base prog : List (Stage (F p))),
        s ∈ earlier) → ∀ s ∈ (MemoryParts.lookups : List (Stage (F p))), s ∈ earlier := by
    intro earlier h s hs
    refine h s ?_
    revert s
    simp [MemoryParts.lookups, base]
  refine ⟨pulled (by simp [MemoryParts.answerNames, Channel.counted, Branch.channel]),
    staged_regStages (fun _ => pulled (by
      simp [MemoryParts.answerNames, regStage, Channel.counted, Reg.channel])) ?_ p⟩
  show c.StagedRequirementsOn (_ :: _ :: _ :: (memStages p ++ (_ :: base prog)))
  refine ⟨h.whole (hst fun s hs => ?_) fun t ht => ?_, h.whole (hst fun s hs => ?_) fun t ht => ?_,
    h.whole (hst fun s hs => ?_) fun t ht => ?_,
    staged_memStages (fun _ => h.memStage (hst fun s hs => List.mem_append_right _ hs)
        fun _ hj => List.mem_append_left _ (mem_memStages hj))
      (show c.StagedRequirementsOn (_ :: base prog) from
        ⟨pulled (by simp [MemoryParts.answerNames, Channel.counted, Bitwise.Msb8,
          Bitwise.msb8Table, StaticLookupChannel.toChannel]),
        staged_of_forall fun s hs _ => pulled (base_names s hs)⟩) p⟩
  · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_append_right _ hs))
  · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_append_left _ (mem_memStages ht)))
  · exact List.mem_cons_of_mem _ (List.mem_append_right _ hs)
  · exact List.mem_cons_of_mem _ (List.mem_append_left _ (mem_memStages ht))
  · exact List.mem_append_right _ hs
  · exact List.mem_append_left _ (mem_memStages ht)

theorem programPage_any (pg : PageTable) (stage : Stage (F p)) (earlier : List (Stage (F p))) :
    (MemoryParts.programPage pg : Component (F p)).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions _ _ row hrow i hi _ _
  have ha := assumptions row hrow
  rw [h_comp] at ha
  exact MemoryParts.programPage_requirements pg (input := varFromOffset PAGE_W.Row 0)
    (by rw [eval_varFromOffset_valueFromOffset]; exact ha) i hi

theorem zeroPage_any (pg : PageTable) (stage : Stage (F p)) (earlier : List (Stage (F p))) :
    (MemoryParts.zeroPage pg : Component (F p)).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions _ _ row hrow i hi _ _
  have ha := assumptions row hrow
  rw [h_comp] at ha
  exact MemoryParts.zeroPage_requirements pg (input := varFromOffset PAGE_W.ZeroRow 0)
    (by rw [eval_varFromOffset_valueFromOffset]; exact ha) i hi

/-- A private block owes on `MEM_WORD` once `IS_HALF` is finished, and only pulls elsewhere. -/
theorem privatePage_stage (pg : PageTable) {stage : Stage (F p)} {earlier : List (Stage (F p))}
    (h : stage.channel = MemWord.channelC →
      ({ channel := MemoryParts.IsHalfC } : Stage (F p)) ∈ earlier) :
    (MemoryParts.privatePage pg : Component (F p)).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions _ guarantees row hrow i hi hchan _
  by_cases hd : i.direction = .pull
  · exact MemoryParts.privatePage_other pg i hi hd
  · have hp : i.direction = .push := by cases hdir : i.direction <;> simp_all
    have hm := MemoryParts.privatePage_push pg i hi hp
    have ha := assumptions row hrow
    rw [h_comp] at ha
    exact MemoryParts.privatePage_requirements pg (input := varFromOffset PAGE_W.Row 0)
      (by rw [eval_varFromOffset_valueFromOffset]; exact ha)
      (rowChannelGuarantees h_comp guarantees hrow (h (hchan ▸ hm))) i hi

omit [NeZero (DECODE.table prog).table.length] in
lemma base_ne_memWord : ∀ s ∈ base prog, s.channel ≠ MemWord.channelC := by
  intro s hs
  simp only [base, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl <;>
    bus_ne

omit [NeZero (DECODE.table prog).table.length] in
theorem pages_staged (pg : PageTable) :
    (pageComponent pg : Component (F p)).StagedRequirementsOn (finished prog) := by
  obtain ⟨k, b, ok, n⟩ := pg
  cases k
  · exact staged_of_forall fun s _ earlier => programPage_any _ s earlier
  · have other : ∀ {stage : Stage (F p)} {earlier : List (Stage (F p))},
        stage.channel ≠ MemWord.channelC →
        (MemoryParts.privatePage ⟨.secret, b, ok, n⟩ : Component (F p)).RequirementsAfterOn
          stage earlier :=
      fun hne => privatePage_stage _ fun h => absurd h hne
    refine ⟨other (by bus_ne), staged_regStages (fun _ => other (by bus_ne)) ?_ p⟩
    show Component.StagedRequirementsOn _ (_ :: _ :: _ :: (memStages p ++ (_ :: base prog)))
    exact ⟨other (by bus_ne), other (by bus_ne), other (by bus_ne),
      staged_memStages (fun _ => privatePage_stage _ fun _ => by simp [base, MemoryParts.IsHalfC])
        (show Component.StagedRequirementsOn _ (_ :: base prog) from
          ⟨other (by bus_ne), staged_of_forall fun s hs _ => other (base_ne_memWord s hs)⟩) p⟩
  · exact staged_of_forall fun s _ earlier => zeroPage_any _ s earlier

/-! ## CPU32 -/

omit [NeZero (DECODE.table prog).table.length] in
/-- A CPU32 row owes from its constraints, and on `MSB16` once `BYTE_ALU` is finished. -/
theorem cpu32_stage {stage : Stage (F p)} {earlier : List (Stage (F p))}
    (h : stage.channel = Bitwise.Msb16.counted muMax →
      ({ channel := Bitwise.ByteAlu.counted muMax } : Stage (F p)) ∈ earlier) :
    (cpu32Component prog : Component (F p)).RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp _ constraints guarantees row hrow i hi hchan _
  have hc := constraints row hrow
  rw [h_comp, Component.constraintsHold_iff] at hc
  exact Cpu32Parts.requirements hc hi fun hm =>
    Cpu32Parts.signed_isBool hc (rowChannelGuarantees h_comp guarantees hrow (h (hchan ▸ hm)))

omit [NeZero (DECODE.table prog).table.length] in
theorem cpu32_staged :
    (cpu32Component prog : Component (F p)).StagedRequirementsOn (finished prog) := by
  have other : ∀ {stage : Stage (F p)} {earlier : List (Stage (F p))},
      stage.channel ≠ Bitwise.Msb16.counted muMax →
      (cpu32Component prog : Component (F p)).RequirementsAfterOn stage earlier :=
    fun hne => cpu32_stage fun h => absurd h hne
  refine ⟨other (by bus_ne), staged_regStages (fun _ => other (by bus_ne)) ?_ p⟩
  show Component.StagedRequirementsOn _ (_ :: _ :: _ :: (memStages p ++ (_ :: base prog)))
  refine ⟨other (by bus_ne), other (by bus_ne), other (by bus_ne),
    staged_memStages (fun _ => other (by bus_ne))
      (show Component.StagedRequirementsOn _ (_ :: base prog) from ⟨other (by bus_ne), ?_⟩) p⟩
  show Component.StagedRequirementsOn _ [_, _, _, _, _, _, _, _, _, _, _, _, _, _]
  exact ⟨other (by bus_ne), other (by bus_ne), other (by bus_ne), other (by bus_ne),
    other (by bus_ne), other (by bus_ne), other (by bus_ne), other (by bus_ne),
    other (by bus_ne), cpu32_stage (fun _ => by simp), other (by bus_ne), other (by bus_ne),
    other (by bus_ne), other (by bus_ne), trivial⟩

/-! ## Soundness -/

variable (prog hprog tsBase finalPcTs pages hpages) in
/-- Every table of the machine meets its spec. -/
theorem tableSoundness :
    (ensemble prog hprog tsBase finalPcTs pages hpages).TableSoundness (Balance.logUpUpTo muMax) := by
  apply Ensemble.tableSoundness_of_stagedRequirementsOn (finished prog) rfl finished_channels
    covered consistent
  intro component h
  rcases List.mem_append.mp h with h | h
  swap
  · obtain ⟨pg, -, rfl⟩ := List.mem_map.mp h
    exact pages_staged pg
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact stagedRequirementsOn_of_no_guarantees
      (pushStaticComponent_channelsWithGuarantees _) _
  iterate 5
    exact stagedRequirementsOn_of_no_guarantees
      (countedPushStaticComponent_channelsWithGuarantees _) _
  · exact stagedRequirementsOn_of_no_guarantees
      (pushStaticComponent_channelsWithGuarantees _) _
  · exact stagedRequirementsOn_of_no_guarantees
      (countedPushStaticComponent_channelsWithGuarantees _) _
  · exact lt_staged
  · exact eq_staged
  · exact shift_staged
  · exact bytewise_staged
  · exact mul_staged
  · exact dvrm_staged
  · exact branch_staged
  · exact staged_of_forall fun s _ earlier => register_any s earlier
  · exact cpu_staged finalPcTs
  · exact memwR_staged
  · exact staged_of_forall fun s _ earlier => halt_any s earlier
  · exact stagedRequirementsOn_of_no_guarantees
      (countedPushStaticComponent_channelsWithGuarantees _) _
  · exact access_staged MemoryParts.load8_access
  · exact access_staged MemoryParts.store8_access
  · exact access_staged MemoryParts.loadW_access
  · exact access_staged MemoryParts.storeW_access
  · exact access_staged MemoryParts.load2W_access
  · exact access_staged MemoryParts.store2W_access
  · exact access_staged MemoryParts.memwW_access
  · exact cpu32_staged

variable (prog hprog tsBase finalPcTs pages hpages) in
/-- **Every CPU row of a proof runs its instruction.** If the constraints of every table hold,
every bus carries few enough interactions for the balance check, and every bus balances, then
every CPU row meets `CPU.RowSpec`: it is the program's instruction at its `pc`, its register
values are words, its `ALU` result is the one the chips computed, and `next_pc` follows.

The witness's `Assumptions` are what the AIR does not check: CPU's timestamps and REGISTER's
columns, which are preprocessed, and of MEMW_R that the values its requesters send are words
and that its timestamps do not wrap. No register value is assumed. -/
theorem cpu_rows_correct (witness : EnsembleWitness (ensemble prog hprog tsBase finalPcTs pages hpages))
    (ha : witness.Assumptions) (hc : witness.Constraints)
    (hfit : witness.InteractionsFit (Balance.logUpUpTo muMax))
    (hb : witness.Balanced (Balance.logUpUpTo muMax)) :
    ∀ table ∈ witness.tables, table.component = cpuComponent prog hprog tsBase →
      ∀ row ∈ table.table,
        CPU.RowSpec prog tsBase (valueFromOffset CPU.Row 0 (table.environment row)) := by
  have hspec := (tableSoundness prog hprog tsBase finalPcTs pages hpages witness ha hc hfit hb).2
  intro table htable hcomp row hrow
  have := hspec table htable row hrow
  obtain ⟨comp, tbl, data, uw, ll, frm, dc⟩ := table
  simp only at hcomp
  subst hcomp
  exact this

variable (prog hprog tsBase finalPcTs pages hpages) in
/-- **Every CPU32 row of a proof runs its `*W` instruction**: it is the program's instruction
at its `pc`, its operands are the low words of its sources extended as the flags say, its
result is the sum, the difference or what the chips computed, and what it writes back is the
low word of the result, sign-extended. -/
theorem cpu32_rows_correct
    (witness : EnsembleWitness (ensemble prog hprog tsBase finalPcTs pages hpages))
    (ha : witness.Assumptions) (hc : witness.Constraints)
    (hfit : witness.InteractionsFit (Balance.logUpUpTo muMax))
    (hb : witness.Balanced (Balance.logUpUpTo muMax)) :
    ∀ table ∈ witness.tables, table.component = cpu32Component prog →
      ∀ row ∈ table.table,
        CPU32.RowSpec prog (valueFromOffset CPU32.Row 0 (table.environment row)) := by
  have hspec := (tableSoundness prog hprog tsBase finalPcTs pages hpages witness ha hc hfit hb).2
  intro table htable hcomp row hrow
  have := hspec table htable row hrow
  obtain ⟨comp, tbl, data, uw, ll, frm, dc⟩ := table
  simp only at hcomp
  subst hcomp
  exact this

variable (prog hprog tsBase finalPcTs pages hpages) in
/-- **Every row of every table meets its spec**, stated per component: a load reads the bytes
of the token it consumed, a store writes the old word with its bytes replaced, a page's key
is an aligned address. The witness's `Assumptions` add, for the memory, that an access's
timestamp does not wrap the field, that MEMW_W's requesters send words, and the page tables'
preprocessed columns. -/
theorem rows_correct (witness : EnsembleWitness (ensemble prog hprog tsBase finalPcTs pages hpages))
    (ha : witness.Assumptions) (hc : witness.Constraints)
    (hfit : witness.InteractionsFit (Balance.logUpUpTo muMax))
    (hb : witness.Balanced (Balance.logUpUpTo muMax)) {c : Component (F p)} :
    ∀ table ∈ witness.tables, table.component = c →
      ∀ row ∈ table.table, c.Spec (table.environment row) := by
  have hspec := (tableSoundness prog hprog tsBase finalPcTs pages hpages witness ha hc hfit hb).2
  intro table htable hcomp row hrow
  subst hcomp
  exact hspec table htable row hrow

lemma reg_not_mem_modelChannels :
    Reg.channelC ∉ (Buses.modelChannels : List (RawChannel (F p))) := by
  intro h
  have := List.mem_map_of_mem (f := RawChannel.name) h
  revert this
  decide

/-- The buses the memory tables are on. -/
def memChannels : List (RawChannel (F p)) :=
  [ Bitwise.IsHalf.counted muMax, Bitwise.AreBytes.toRaw, Bitwise.Msb8.counted muMax,
    MemWord.channelC, MemoryOp.channelC, MemWordMsg.writeChannelC, MemWordMsg.accessChannelC ]

lemma reg_not_mem_memChannels : Reg.channelC ∉ (memChannels : List (RawChannel (F p))) := by
  intro h
  have := List.mem_map_of_mem (f := RawChannel.name) h
  revert this
  decide

variable (prog) in
/-- The buses CPU32 is on. -/
def cpu32Channels : List (RawChannel (F p)) :=
  [ Bitwise.AreBytes.toRaw, Bitwise.IsHalf.counted muMax, Bitwise.Msb16.counted muMax,
    Bitwise.ByteAlu.counted muMax, Alu.channelC, (DECODE.channel prog).counted muMax,
    Memw.readChannelC, Memw.writeChannelC, Cpu32.channelC ]

omit [NeZero (DECODE.table prog).table.length] in
lemma not_mem_cpu32Channels {c : RawChannel (F p)} (h : c.name = "REG" ∨ c.name = "MEM_WORD") :
    c ∉ (cpu32Channels prog : List (RawChannel (F p))) := by
  intro hm
  have h' : c.name ∈ (["ARE_BYTES", "IS_HALF", "MSB16", "BYTE_ALU", "ALU", "DECODE",
      "MEMW_READ", "MEMW", "CPU32"] : List String) :=
    List.mem_map_of_mem (f := RawChannel.name) hm
  rcases h with h | h <;> rw [h] at h' <;> revert h' <;> decide

/-- No table of the machine but the four is on `REG`, or takes one of their names. -/
theorem onlyUsers :
    OnlyUsers prog hprog tsBase finalPcTs (ensemble prog hprog tsBase finalPcTs pages hpages) := by
  have static : ∀ {c : Component (F p)}, c.circuit.name ∉ userNames →
      c.circuit.channelsWithGuarantees = [] →
      (∀ ch ∈ c.circuit.channelsWithRequirements, ch ≠ Reg.channelC) →
      c ∈ users prog hprog tsBase finalPcTs ∨
        (c.circuit.name ∉ userNames ∧ Reg.channelC ∉ c.circuit.channels) := by
    intro c hn hg hr
    refine .inr ⟨hn, fun h => ?_⟩
    simp only [GeneralFormalCircuit.channels, hg, List.nil_append] at h
    exact hr _ h rfl
  have chip : ∀ {c : Component (F p)}, c.circuit.name ∉ userNames →
      c.circuit.channels ⊆ Buses.modelChannels →
      c ∈ users prog hprog tsBase finalPcTs ∨
        (c.circuit.name ∉ userNames ∧ Reg.channelC ∉ c.circuit.channels) :=
    fun hn hsub => .inr ⟨hn, fun h => reg_not_mem_modelChannels (hsub h)⟩
  have mem : ∀ {c : Component (F p)}, c.circuit.name ∉ userNames →
      c.circuit.channels ⊆ memChannels →
      c ∈ users prog hprog tsBase finalPcTs ∨
        (c.circuit.name ∉ userNames ∧ Reg.channelC ∉ c.circuit.channels) :=
    fun hn hsub => .inr ⟨hn, fun h => reg_not_mem_memChannels (hsub h)⟩
  intro c hc
  rcases List.mem_append.mp hc with hc | hc
  swap
  · obtain ⟨pg, hpg, rfl⟩ := List.mem_map.mp hc
    refine mem ?_ ?_
    · rw [pageComponent_name]
      intro h
      refine hpages.fresh pg hpg ?_
      simp only [userNames, List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with h | h | h | h <;> simp [h, fixedNames]
    · obtain ⟨k, b, ok, n⟩ := pg
      cases k <;> canon
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · refine static (by simp [userNames, pushStaticComponent, pushStatic, Bitwise.areBytesTable])
      (pushStaticComponent_channelsWithGuarantees _) ?_
    simp only [pushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (by simp [userNames, countedPushStaticComponent, countedPushStatic,
      Bitwise.isHalfTable]) (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (by simp [userNames, countedPushStaticComponent, countedPushStatic,
      Bitwise.msb16Table]) (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (by simp [userNames, countedPushStaticComponent, countedPushStatic,
      Bitwise.isB20Table]) (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (by simp [userNames, countedPushStaticComponent, countedPushStatic,
      Bitwise.zeroTable]) (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (by simp [userNames, countedPushStaticComponent, countedPushStatic,
      Bitwise.byteAluTable]) (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (by simp [userNames, pushStaticComponent, pushStatic, Bitwise.hwslTable])
      (pushStaticComponent_channelsWithGuarantees _) ?_
    simp only [pushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (by simp [userNames, decodeComponent, countedPushStaticComponent,
      countedPushStatic, DECODE.table]) (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · exact chip (by simp [userNames, ltComponent, LtStaged.ltComponent, LT.circuit])
      (Buses.subset_modelChannels Buses.lt_canonical)
  · exact chip (by simp [userNames, eqComponent, EQ.circuit])
      (Buses.subset_modelChannels Buses.eq_canonical)
  · exact chip (by simp [userNames, shiftComponent, SHIFT.circuit])
      (Buses.subset_modelChannels Buses.shift_canonical)
  · exact chip (by simp [userNames, bytewiseComponent, BYTEWISE.circuit])
      (Buses.subset_modelChannels Buses.bytewise_canonical)
  · exact chip (by simp [userNames, mulComponent, MUL.circuit])
      (Buses.subset_modelChannels Buses.mul_canonical)
  · exact chip (by simp [userNames, dvrmComponent, DVRM.circuit])
      (Buses.subset_modelChannels Buses.dvrm_canonical)
  · exact chip (by simp [userNames, branchComponent, BRANCH.circuit])
      (Buses.subset_modelChannels Buses.branch_canonical)
  iterate 4 exact .inl (by simp [users])
  · refine static (by simp [userNames, countedPushStaticComponent, countedPushStatic,
      Bitwise.msb8Table]) (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · exact mem (by simp [userNames, load8Component, MEM_LOAD8.circuit]) (by canon)
  · exact mem (by simp [userNames, store8Component, MEM_STORE8.circuit]) (by canon)
  · exact mem (by simp [userNames, loadWComponent, MEM_LOADW.circuit]) (by canon)
  · exact mem (by simp [userNames, storeWComponent, MEM_STOREW.circuit]) (by canon)
  · exact mem (by simp [userNames, load2WComponent, MEM_LOAD2W.circuit]) (by canon)
  · exact mem (by simp [userNames, store2WComponent, MEM_STORE2W.circuit]) (by canon)
  · exact mem (by simp [userNames, memwWComponent, MEMW_W.circuit]) (by canon)
  · have hsub : (cpu32Component prog : Component (F p)).circuit.channels ⊆ cpu32Channels prog := by
      canon
    exact .inr ⟨by simp [userNames, cpu32Component, CPU32.circuit],
      fun h => not_mem_cpu32Channels (c := Reg.channelC) (.inl rfl) (hsub h)⟩

variable (prog hprog tsBase finalPcTs pages hpages) in
/-- **A register read sees the last write**, in the machine: every access to a register
consumes the latest token produced on it before. The two hypotheses are the ones
`RegFile.read_sees_last_write` leaves: produced timestamps away from the field's size, and one
initial token a register. -/
theorem read_sees_last_write (witness : EnsembleWitness (ensemble prog hprog tsBase finalPcTs pages hpages))
    (ha : witness.Assumptions) (hc : witness.Constraints)
    (hfit : witness.InteractionsFit (Balance.logUpUpTo muMax))
    (hb : witness.Balanced (Balance.logUpUpTo muMax))
    (hts : ∀ m ∈ (witnessTokens (tokens tsBase finalPcTs) witness).produced, m.ts.val < 2^61)
    (hinit : ∀ r T, (witnessTokens (tokens tsBase finalPcTs) witness).inits.countP
      (TokenChain.below RegChain.reg RegChain.clock r T) ≤ 1)
    {a : TokenChain.Access (Reg.Msg (F p))}
    (hacc : a ∈ (witnessTokens (tokens tsBase finalPcTs) witness).accs) {t : Reg.Msg (F p)}
    (ht : t ∈ (witnessTokens (tokens tsBase finalPcTs) witness).inits ++
      (witnessTokens (tokens tsBase finalPcTs) witness).accs.map (·.new))
    (hreg : RegChain.reg t = RegChain.reg a.new)
    (hlt : RegChain.clock t < RegChain.clock a.new) :
    RegChain.clock t ≤ RegChain.clock a.old :=
  have hmem : Reg.channelC ∈ (ensemble prog hprog tsBase finalPcTs pages hpages).channels := by
    simp [ensemble, channels]
  RegFile.read_sees_last_write rfl onlyUsers witness
    (tableSoundness prog hprog tsBase finalPcTs pages hpages witness ha hc hfit hb).2
    ((Balance.logUpUpTo muMax).balancedInteractions_of_balanced _ (hfit _ hmem) (hb _ hmem))
    hts hinit hacc ht hreg hlt

lemma memWord_not_mem_modelChannels :
    MemWord.channelC ∉ (Buses.modelChannels : List (RawChannel (F p))) := by
  intro h
  have := List.mem_map_of_mem (f := RawChannel.name) h
  revert this
  decide

omit [NeZero (DECODE.table prog).table.length] in
lemma memWord_not_mem_regChannels :
    MemWord.channelC ∉ (RegFile.channels prog : List (RawChannel (F p))) := by
  intro h
  have h' : "MEM_WORD" ∈ (["DECODE", "ALU", "CPU32", "MEMORY", "BRANCH", "IS_HALF", "ECALL",
      "REG", "ARE_BYTES", "MEMW_READ", "MEMW"] : List String) :=
    List.mem_map_of_mem (f := RawChannel.name) h
  revert h'
  decide

/-- No table of the machine but the memory's is on `MEM_WORD`. -/
theorem onlyMemUsers :
    MemFile.OnlyUsers pages (ensemble prog hprog tsBase finalPcTs pages hpages) := by
  refine MemFile.onlyUsers_of ?_ ?_
  · intro c hc
    rcases List.mem_append.mp hc with hc | hc
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [ensemble]
    · exact List.mem_append_right _ hc
  have static : ∀ {c : Component (F p)}, c.circuit.channelsWithGuarantees = [] →
      (∀ ch ∈ c.circuit.channelsWithRequirements, ch ≠ MemWord.channelC) →
      c ∈ MemFile.users pages ∨ MemWord.channelC ∉ c.circuit.channels := by
    intro c hg hr
    refine .inr fun h => ?_
    simp only [GeneralFormalCircuit.channels, hg, List.nil_append] at h
    exact hr _ h rfl
  have chip : ∀ {c : Component (F p)}, c.circuit.channels ⊆ Buses.modelChannels →
      c ∈ MemFile.users pages ∨ MemWord.channelC ∉ c.circuit.channels :=
    fun hsub => .inr fun h => memWord_not_mem_modelChannels (hsub h)
  have reg : ∀ {c : Component (F p)}, c ∈ users prog hprog tsBase finalPcTs →
      c ∈ MemFile.users pages ∨ MemWord.channelC ∉ c.circuit.channels :=
    fun hc => .inr fun h => memWord_not_mem_regChannels
      ((RegFile.ensemble prog hprog tsBase finalPcTs).tables_channels _ hc h)
  intro c hc
  rcases List.mem_append.mp hc with hc | hc
  swap
  · exact .inl (List.mem_append_right _ hc)
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · refine static (pushStaticComponent_channelsWithGuarantees _) ?_
    simp only [pushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  iterate 5
    refine static (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (pushStaticComponent_channelsWithGuarantees _) ?_
    simp only [pushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · refine static (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  · exact chip (Buses.subset_modelChannels Buses.lt_canonical)
  · exact chip (Buses.subset_modelChannels Buses.eq_canonical)
  · exact chip (Buses.subset_modelChannels Buses.shift_canonical)
  · exact chip (Buses.subset_modelChannels Buses.bytewise_canonical)
  · exact chip (Buses.subset_modelChannels Buses.mul_canonical)
  · exact chip (Buses.subset_modelChannels Buses.dvrm_canonical)
  · exact chip (Buses.subset_modelChannels Buses.branch_canonical)
  iterate 4 exact reg (by simp [users])
  · refine static (countedPushStaticComponent_channelsWithGuarantees _) ?_
    simp only [countedPushStaticComponent_channelsWithRequirements, List.mem_singleton, forall_eq]
    bus_ne
  iterate 7 exact .inl (by simp [MemFile.users])
  · have hsub : (cpu32Component prog : Component (F p)).circuit.channels ⊆ cpu32Channels prog := by
      canon
    exact .inr fun h => not_mem_cpu32Channels (c := MemWord.channelC) (.inr rfl) (hsub h)

variable (prog hprog tsBase finalPcTs pages hpages) in
/-- **A memory read sees the last write**, in the machine: every access to a word consumes
the latest token produced at its address before. The hypothesis is the one
`MemFile.read_sees_last_write` leaves: one initial token an address. -/
theorem memory_read_sees_last_write
    (witness : EnsembleWitness (ensemble prog hprog tsBase finalPcTs pages hpages))
    (ha : witness.Assumptions) (hc : witness.Constraints)
    (hfit : witness.InteractionsFit (Balance.logUpUpTo muMax))
    (hb : witness.Balanced (Balance.logUpUpTo muMax))
    (hinit : ∀ r T, (MemFile.witnessTokens (MemFile.tokens pages) witness).inits.countP
      (TokenChain.below MemChain.addr MemChain.clock r T) ≤ 1)
    {a : TokenChain.Access (MemWord.Msg (F p))}
    (hacc : a ∈ (MemFile.witnessTokens (MemFile.tokens pages) witness).accs)
    {t : MemWord.Msg (F p)}
    (ht : t ∈ (MemFile.witnessTokens (MemFile.tokens pages) witness).produced)
    (haddr : MemChain.addr t = MemChain.addr a.new)
    (hlt : MemChain.clock t < MemChain.clock a.new) :
    MemChain.clock t ≤ MemChain.clock a.old :=
  have hmem : MemWord.channelC ∈ (ensemble prog hprog tsBase finalPcTs pages hpages).channels := by
    simp [ensemble, channels]
  MemFile.read_sees_last_write rfl hpages onlyMemUsers witness ha
    (tableSoundness prog hprog tsBase finalPcTs pages hpages witness ha hc hfit hb).2
    ((Balance.logUpUpTo muMax).balancedInteractions_of_balanced _ (hfit _ hmem) (hb _ hmem))
    hinit hacc ht haddr hlt

end LambdaVM.Ensembles.Machine
