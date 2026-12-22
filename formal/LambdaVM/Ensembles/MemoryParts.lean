module

public import LambdaVM.Ensembles.DvrmStaged
public import LambdaVM.Ensembles.RegFile
public import LambdaVM.Tables.MemLoad8
public import LambdaVM.Tables.MemStore8
public import LambdaVM.Tables.MemLoadW
public import LambdaVM.Tables.MemStoreW
public import LambdaVM.Tables.MemLoad2W
public import LambdaVM.Tables.MemStore2W
public import LambdaVM.Tables.MemwW
public import LambdaVM.Tables.PageW

@[expose] public section

set_option linter.unusedTactic false
set_option linter.unusedSimpArgs false

/-!
# The word memory's tables as components

What each memory table contributes to the machine ensemble (`Ensembles/Machine.lean`): its
component, and what one row owes read off its interactions.

`MEM_WORD` is finished one timestamp at a time, as `REG` is. An access consumes a token and
produces one, and what it owes of the one it produces it has from the one it consumed. That
the consumed token is at an earlier timestamp on naturals is assumed of each row (`NoWrap`):
the AIR bounds a row's step, not its timestamp, and the verifier bounds the rows.
-/

namespace LambdaVM.Ensembles.MemoryParts

open Air.Flat

open LambdaVM.Ensembles.DvrmStaged (requirementsAfterOn_of_rows)

/-! ## Stages -/

/-- The `MEM_WORD` messages at timestamp `k`. -/
def memStage (k : ℕ) : Stage (F p) :=
  { channel := MemWord.channelC, cls := fun msg => decide (MemWord.tsOf msg = k) }

/-- The first `n` timestamps, latest first. -/
def memStages : ℕ → List (Stage (F p))
  | 0 => []
  | n + 1 => memStage n :: memStages n

lemma mem_memStages {n k : ℕ} (h : k < n) : (memStage k : Stage (F p)) ∈ memStages n := by
  induction n with
  | zero => omega
  | succ n ih =>
    rcases Nat.lt_succ_iff_lt_or_eq.mp h with h | rfl
    · exact List.mem_cons_of_mem _ (ih h)
    · exact List.mem_cons_self

lemma channel_of_mem_memStages {n : ℕ} {s : Stage (F p)} (h : s ∈ memStages n) :
    s.channel = MemWord.channelC := by
  induction n with
  | zero => simp [memStages] at h
  | succ n ih =>
    rcases List.mem_cons.mp h with rfl | h
    · rfl
    · exact ih h

/-- Staged requirements over the timestamps, from the requirement at each. -/
theorem staged_memStages {c : Component (F p)} {l : List (Stage (F p))}
    (h : ∀ k, c.RequirementsAfterOn (memStage k) (memStages k ++ l))
    (hl : c.StagedRequirementsOn l) : ∀ n, c.StagedRequirementsOn (memStages n ++ l)
  | 0 => hl
  | n + 1 => ⟨h n, staged_memStages h hl n⟩

/-- Any stage, read at one interaction of one row. -/
theorem rowStageGuarantee {c : Component (F p)} {earlier : List (Stage (F p))}
    {table : Table (F p)} (h_comp : table.component = c)
    (guarantees : ∀ s ∈ earlier, table.GuaranteesOn s)
    {row : Array (F p)} (hrow : row ∈ table.table) {s : Stage (F p)} (hs : s ∈ earlier)
    {j : AbstractInteraction (F p)} (hj : j ∈ c.rowOperations.interactions)
    (hch : j.channel = s.channel) (hcls : s.cls (j.eval (table.environment row)).msg = true) :
    j.Guarantees (table.environment row) := by
  have h1 := guarantees _ hs
  rw [Table.GuaranteesOn, Table.forall_interactionsWith_iff] at h1
  rw [← h_comp, ← Component.interactions_eq] at hj
  exact AbstractInteraction.eval_guarantees.mp (h1 row hrow j hj hch hcls)

/-! ## An access table, bus by bus -/

abbrev IsHalfC : RawChannel (F p) := Bitwise.IsHalf.counted muMax
abbrev AreBytesC : RawChannel (F p) := Bitwise.AreBytes.toRaw
abbrev Msb8C : RawChannel (F p) := Bitwise.Msb8.counted muMax

/-- The static lookups an access table pulls. -/
def lookups : List (Stage (F p)) :=
  [{ channel := IsHalfC }, { channel := AreBytesC }, { channel := Msb8C }]

/-- The buses a memory table pushes on. -/
def answerNames : List String := ["MEM_WORD", "MEMORY", "MEM_WORD_MSG", "MEM_WORD_ACCESS"]

/-- What the ensemble needs of a table that consumes and produces word tokens, row by row.
`T` is the timestamp its row produces at. -/
structure Access (c : Component (F p)) (T : Environment (F p) → ℕ) : Prop where
  /-- A pull's requirement follows from the row's constraints alone. -/
  pulls : ∀ env, c.rowOperations.ConstraintsHold env → ∀ i ∈ c.rowOperations.interactions,
    i.direction = .pull → i.Requirements env
  /-- A pull is on a static lookup or on `MEM_WORD`. -/
  pullChannels : ∀ i ∈ c.rowOperations.interactions, i.direction = .pull →
    i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups
  /-- A token it produces is at `T`; one it consumes is below, or the row is inactive. -/
  tokens : ∀ env, c.RowAssumptions env → ∀ j ∈ c.rowOperations.interactions,
    j.channel = MemWord.channelC →
    (j.direction = .pull → j.Guarantees env ∨ MemWord.tsOf (j.eval env).msg < T env) ∧
    (j.direction = .push → MemWord.tsOf (j.eval env).msg = T env)
  /-- The timestamp is a field element's value. -/
  bound : ∀ env, T env < p
  /-- It pushes tokens and answers, nothing else. -/
  pushes : ∀ i ∈ c.rowOperations.interactions, i.direction = .push →
    i.channel.name ∈ answerNames

namespace Access

variable {c : Component (F p)} {T : Environment (F p) → ℕ}

/-- Every guarantee of a row, once the lookups and the tokens below `T` are finished. -/
theorem full (h : Access c T) {earlier : List (Stage (F p))} {table : Table (F p)}
    (h_comp : table.component = c) (assumptions : table.Assumptions)
    (guarantees : ∀ s ∈ earlier, table.GuaranteesOn s)
    {row : Array (F p)} (hrow : row ∈ table.table)
    (hst : ∀ s ∈ (lookups : List (Stage (F p))), s ∈ earlier)
    (hlt : ∀ t < T (table.environment row), (memStage t : Stage (F p)) ∈ earlier) :
    c.rowOperations.FullGuarantees (table.environment row) := by
  have ha := assumptions row hrow
  rw [h_comp] at ha
  intro j hj
  by_cases hd : j.direction = .pull
  · rcases h.pullChannels j hj hd with hm | hs
    · rcases (h.tokens _ ha j hj hm).1 hd with g | hts
      · exact g
      · exact rowStageGuarantee h_comp guarantees hrow (hlt _ hts) hj hm (decide_eq_true rfl)
    · exact rowStageGuarantee h_comp guarantees hrow (hst _ hs) hj rfl rfl
  · exact fun hp => absurd hp hd

/-- What a row owes, given every guarantee it could want below `T`. -/
theorem requirement (h : Access c T) {earlier : List (Stage (F p))} {table : Table (F p)}
    (h_comp : table.component = c) (assumptions : table.Assumptions)
    (constraints : table.Constraints)
    (guarantees : ∀ s ∈ earlier, table.GuaranteesOn s)
    {row : Array (F p)} (hrow : row ∈ table.table)
    (hst : ∀ s ∈ (lookups : List (Stage (F p))), s ∈ earlier)
    (hlt : ∀ t < T (table.environment row), (memStage t : Stage (F p)) ∈ earlier)
    {i : AbstractInteraction (F p)} (hi : i ∈ c.rowOperations.interactions) :
    i.Requirements (table.environment row) := by
  have hc := constraints row hrow
  rw [h_comp] at hc
  have hca := Table.circuitAssumptions_of_assumptions _ assumptions row hrow
  rw [h_comp] at hca
  have full := h.full h_comp assumptions guarantees hrow hst hlt
  exact (Component.requirements_iff _).mp
    (Component.weakSoundness hca hc ((Component.guarantees_iff _).mpr full)).2 i hi

/-- A pull, at any stage. -/
theorem pull (h : Access c T) {table : Table (F p)} (h_comp : table.component = c)
    (constraints : table.Constraints) {row : Array (F p)} (hrow : row ∈ table.table)
    {i : AbstractInteraction (F p)} (hi : i ∈ c.rowOperations.interactions)
    (hd : i.direction = .pull) : i.Requirements (table.environment row) := by
  have hc := constraints row hrow
  rw [h_comp, Component.constraintsHold_iff] at hc
  exact h.pulls _ hc i hi hd

/-- `MEM_WORD` at timestamp `k`: the token produced there, from the ones consumed below. -/
theorem memStage (h : Access c T) {k : ℕ} {earlier : List (Stage (F p))}
    (hst : ∀ s ∈ (lookups : List (Stage (F p))), s ∈ earlier)
    (hlt : ∀ j < k, (memStage j : Stage (F p)) ∈ earlier) :
    c.RequirementsAfterOn (MemoryParts.memStage k) earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions constraints guarantees row hrow i hi hchan hcls
  by_cases hd : i.direction = .pull
  · exact h.pull h_comp constraints hrow hi hd
  · have hp : i.direction = .push := by cases hdir : i.direction <;> simp_all
    have ha := assumptions row hrow
    rw [h_comp] at ha
    have hT := (h.tokens _ ha i hi hchan).2 hp
    have hk : MemWord.tsOf (i.eval (table.environment row)).msg = k := of_decide_eq_true hcls
    exact h.requirement h_comp assumptions constraints guarantees hrow hst
      (fun t ht => hlt t (by omega)) hi

/-- Any other bus, once every token is finished. -/
theorem whole (h : Access c T) {stage : Stage (F p)} {earlier : List (Stage (F p))}
    (hst : ∀ s ∈ (lookups : List (Stage (F p))), s ∈ earlier)
    (hall : ∀ t < p, (MemoryParts.memStage t : Stage (F p)) ∈ earlier) :
    c.RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp assumptions constraints guarantees row hrow i hi _ _
  exact h.requirement h_comp assumptions constraints guarantees hrow hst
    (fun t ht => hall t (lt_trans ht (h.bound _))) hi

/-- A bus the table only pulls on, at any point of the order. -/
theorem pulled (h : Access c T) {stage : Stage (F p)} {earlier : List (Stage (F p))}
    (hp : ∀ i ∈ c.rowOperations.interactions, i.channel = stage.channel → i.direction = .pull) :
    c.RequirementsAfterOn stage earlier := by
  apply requirementsAfterOn_of_rows
  intro table h_comp _ constraints _ row hrow i hi hchan _
  exact h.pull h_comp constraints hrow hi (hp i hi hchan)

end Access

/-- The consumed token's timestamp is below the produced one's, on naturals. -/
def NoWrap (ts d0 d1 : F p) : Prop := (MemWord.prevTsVal ts d0 d1).val < ts.val

def load8Component : Component (F p) where
  circuit := MEM_LOAD8.circuit
  generation := LtStaged.demandOn MemoryOp.channel _
  Assumptions r _ := r.mu ≠ 0 → NoWrap r.ts r.d0 r.d1

/-- Two buses are different channels when their names differ. -/
lemma ne_of_name {a b : RawChannel (F p)} (h : a.name ≠ b.name) : a ≠ b :=
  fun e => h (congrArg RawChannel.name e)

/-- Dismisses an interaction that is not on `MEM_WORD`, by its name. -/
local macro "not_mem_word" hch:ident : tactic =>
  `(tactic| exact absurd $hch (ne_of_name (by
    simp [Channel.pulledUpTo, Channel.emittedUpTo, Channel.counted, Channel.toRaw,
      ChannelInteraction.toRaw, MemWord.channel,
      MemoryOp.channel, MemWordMsg.writeChannel, MemWordMsg.accessChannel, Bitwise.IsHalf,
      Bitwise.AreBytes, Bitwise.Msb8, Bitwise.isHalfTable, Bitwise.areBytesTable,
      Bitwise.msb8Table, StaticLookupChannel.toChannel])))

/-- A `MEM_WORD` pull at `mu`: vacuous when `mu = 0`, and otherwise below the row's
timestamp. -/
local macro "token_pull" hn:term:max mu:term:max : tactic =>
  `(tactic| (
    refine ⟨fun _ => ?_, fun h => (by cases h)⟩
    by_cases h0 : $mu = (0 : F p)
    · left
      intro _
      simp only [circuit_norm, Channel.pulledUpTo, Channel.counted, h0]
      exact fun hcnt => absurd hcnt not_countUpTo_zero
    · right
      rw [MemWord.tsOf_pulled]
      simpa [NoWrap, MemWord.prevTs, MemWord.prevTsVal, circuit_norm] using $hn h0))

theorem load8_pulls {env : Environment (F p)} {input : Var MEM_LOAD8.Row (F p)} {offset : ℕ}
    (hc : ((MEM_LOAD8.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEM_LOAD8.main input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨addrLo, addrHi, ts, lo, hi, d0, d1, mu⟩ := input
  simp only [circuit_norm, MEM_LOAD8.main, isBit, MemWord.check] at hc
  intro i hi hd
  simp only [circuit_norm, MEM_LOAD8.main, isBit, MemWord.check] at hi
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp hc)
  rcases hi with rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; exact hcount)
    | cases hd

theorem load8_channels {input : Var MEM_LOAD8.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_LOAD8.main input).operations offset).interactions, i.direction = .pull →
      i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups := by
  obtain ⟨addrLo, addrHi, ts, lo, hi, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_LOAD8.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl
  all_goals first
    | exact .inl rfl
    | exact .inr (.head _)
    | exact .inr (.tail _ (.head _))
    | exact .inr (.tail _ (.tail _ (.head _)))
    | cases hd

theorem load8_pushes {input : Var MEM_LOAD8.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_LOAD8.main input).operations offset).interactions, i.direction = .push →
      i.channel.name ∈ answerNames := by
  obtain ⟨addrLo, addrHi, ts, lo, hi, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_LOAD8.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (cases hd; done)
    | (simp [Channel.emittedUpTo, Channel.counted, MemWord.channel, MemoryOp.channel,
        MemWordMsg.writeChannel, MemWordMsg.accessChannel, answerNames]; done)

theorem load8_tokens {env : Environment (F p)} {input : Var MEM_LOAD8.Row (F p)} {offset : ℕ}
    (hn : (eval env input).mu ≠ 0 →
      NoWrap (eval env input).ts (eval env input).d0 (eval env input).d1) :
    ∀ j ∈ ((MEM_LOAD8.main input).operations offset).interactions,
      j.channel = MemWord.channelC →
      (j.direction = .pull → j.Guarantees env ∨
        MemWord.tsOf (j.eval env).msg < (eval env input).ts.val) ∧
      (j.direction = .push → MemWord.tsOf (j.eval env).msg = (eval env input).ts.val) := by
  obtain ⟨addrLo, addrHi, ts, lo, hi, d0, d1, mu⟩ := input
  simp only [circuit_norm, explicit_provable_type] at hn ⊢
  intro j hj hch
  simp only [circuit_norm, MEM_LOAD8.main, isBit, MemWord.check] at hj
  rcases hj with rfl | rfl | rfl | rfl | rfl
  · not_mem_word hch
  · not_mem_word hch
  · token_pull hn (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch

theorem load8_access :
    Access (load8Component : Component (F p))
      fun env => (eval env (varFromOffset MEM_LOAD8.Row 0 : Var MEM_LOAD8.Row (F p))).ts.val where
  pulls _ hc := load8_pulls hc
  pullChannels := load8_channels
  pushes := load8_pushes
  tokens env ha := load8_tokens (input := varFromOffset MEM_LOAD8.Row 0) (by
    rw [eval_varFromOffset_valueFromOffset]; exact ha)
  bound _ := ZMod.val_lt _

/-- The multiplicity of a one-byte load's sign lookup is a bit. -/
lemma count_sub {mu r2 r4 : F p} (hb : IsBool mu) (h2 : IsBool r2) (h4 : IsBool r4)
    (hw : IsBool (r2 + r4)) (hwm : (r2 + r4) * (1 - mu) = 0) :
    mu - r2 - r4 = 0 ∨ CountUpTo muMax (mu - r2 - r4) := by
  rcases MemWord.not_both h2 h4 hw with h | h | h <;> obtain ⟨rfl, rfl⟩ := h
  · rcases hb with rfl | rfl
    · exact .inl (by simp)
    · exact .inr (by simpa using countUpTo_one)
  · have e : mu = 1 := by
      have := sub_eq_zero.mp (by simpa using hwm : (1 : F p) - mu = 0)
      exact this.symm
    exact .inl (by rw [e]; ring)
  · have e : mu = 1 := by
      have := sub_eq_zero.mp (by simpa using hwm : (1 : F p) - mu = 0)
      exact this.symm
    exact .inl (by rw [e]; ring)

def store8Component : Component (F p) where
  circuit := MEM_STORE8.circuit
  generation := LtStaged.demandOn MemoryOp.channel _
  Assumptions r _ := r.mu ≠ 0 → NoWrap r.ts r.d0 r.d1

theorem store8_pulls {env : Environment (F p)} {input : Var MEM_STORE8.Row (F p)} {offset : ℕ}
    (hc : ((MEM_STORE8.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEM_STORE8.main input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, n0, n1, n2, n3, d0, d1, mu⟩ := input
  simp only [circuit_norm, MEM_STORE8.main, isBit, MemWord.check] at hc
  intro i hi hd
  simp only [circuit_norm, MEM_STORE8.main, isBit, MemWord.check] at hi
  have cmu := hc
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cmu)
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; first | exact hcount | exact (mul_one_sub_eq_zero_iff.mp cmu))
    | cases hd

theorem store8_channels {input : Var MEM_STORE8.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_STORE8.main input).operations offset).interactions, i.direction = .pull →
      i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, n0, n1, n2, n3, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_STORE8.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | exact .inl rfl
    | exact .inr (.head _)
    | exact .inr (.tail _ (.head _))
    | exact .inr (.tail _ (.tail _ (.head _)))
    | cases hd

theorem store8_pushes {input : Var MEM_STORE8.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_STORE8.main input).operations offset).interactions, i.direction = .push →
      i.channel.name ∈ answerNames := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, n0, n1, n2, n3, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_STORE8.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (cases hd; done)
    | (simp [Channel.emittedUpTo, Channel.counted, MemWord.channel, MemoryOp.channel,
        MemWordMsg.writeChannel, MemWordMsg.accessChannel, answerNames]; done)

theorem store8_tokens {env : Environment (F p)} {input : Var MEM_STORE8.Row (F p)} {offset : ℕ}
    (hn : (eval env input).mu ≠ 0 →
      NoWrap (eval env input).ts (eval env input).d0 (eval env input).d1) :
    ∀ j ∈ ((MEM_STORE8.main input).operations offset).interactions,
      j.channel = MemWord.channelC →
      (j.direction = .pull → j.Guarantees env ∨
        MemWord.tsOf (j.eval env).msg < (eval env input).ts.val) ∧
      (j.direction = .push → MemWord.tsOf (j.eval env).msg = (eval env input).ts.val) := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, n0, n1, n2, n3, d0, d1, mu⟩ := input
  simp only [circuit_norm, explicit_provable_type] at hn ⊢
  intro j hj hch
  simp only [circuit_norm, MEM_STORE8.main, isBit, MemWord.check] at hj
  rcases hj with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · not_mem_word hch
  · not_mem_word hch
  · token_pull hn (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch

theorem store8_access :
    Access (store8Component : Component (F p))
      fun env => (eval env (varFromOffset MEM_STORE8.Row 0 : Var MEM_STORE8.Row (F p))).ts.val where
  pulls _ hc := store8_pulls hc
  pullChannels := store8_channels
  pushes := store8_pushes
  tokens env ha := store8_tokens (input := varFromOffset MEM_STORE8.Row 0) (by
    rw [eval_varFromOffset_valueFromOffset]; exact ha)
  bound _ := ZMod.val_lt _

def memwWComponent : Component (F p) where
  circuit := MEMW_W.circuit
  generation := LtStaged.demandOn MemWordMsg.writeChannel _
  Assumptions r _ := MEMW_W.RequestIsWords r ∧ (MEMW_W.mu r ≠ 0 → NoWrap r.ts r.d0 r.d1)
  circuit_assumptions_of_assumptions := by intro _ _ _ _ _ h; exact h.1

theorem memwW_pulls {env : Environment (F p)} {input : Var MEMW_W.Row (F p)} {offset : ℕ}
    (hc : ((MEMW_W.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEMW_W.main input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, newLo, newHi, d0, d1, muWrite, muAccess⟩ := input
  simp only [circuit_norm, MEMW_W.main, MEMW_W.mu, isBit, MemWord.check] at hc
  intro i hi hd
  simp only [circuit_norm, MEMW_W.main, MEMW_W.mu, isBit, MemWord.check] at hi
  obtain ⟨cw, ca, cs⟩ := hc
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cs)
  have hw := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cw)
  have hacc := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp ca)
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; first | exact hcount | exact hw | exact hacc | exact (mul_one_sub_eq_zero_iff.mp cmu))
    | cases hd

theorem memwW_channels {input : Var MEMW_W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEMW_W.main input).operations offset).interactions, i.direction = .pull →
      i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, newLo, newHi, d0, d1, muWrite, muAccess⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEMW_W.main, MEMW_W.mu, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | exact .inl rfl
    | exact .inr (.head _)
    | exact .inr (.tail _ (.head _))
    | exact .inr (.tail _ (.tail _ (.head _)))
    | cases hd

theorem memwW_pushes {input : Var MEMW_W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEMW_W.main input).operations offset).interactions, i.direction = .push →
      i.channel.name ∈ answerNames := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, newLo, newHi, d0, d1, muWrite, muAccess⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEMW_W.main, MEMW_W.mu, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (cases hd; done)
    | (simp [Channel.emittedUpTo, Channel.counted, MemWord.channel, MemoryOp.channel,
        MemWordMsg.writeChannel, MemWordMsg.accessChannel, answerNames]; done)

theorem memwW_tokens {env : Environment (F p)} {input : Var MEMW_W.Row (F p)} {offset : ℕ}
    (hn : MEMW_W.mu (eval env input) ≠ 0 →
      NoWrap (eval env input).ts (eval env input).d0 (eval env input).d1) :
    ∀ j ∈ ((MEMW_W.main input).operations offset).interactions,
      j.channel = MemWord.channelC →
      (j.direction = .pull → j.Guarantees env ∨
        MemWord.tsOf (j.eval env).msg < (eval env input).ts.val) ∧
      (j.direction = .push → MemWord.tsOf (j.eval env).msg = (eval env input).ts.val) := by
  obtain ⟨addrLo, addrHi, ts, oldLo, oldHi, newLo, newHi, d0, d1, muWrite, muAccess⟩ := input
  simp only [circuit_norm, explicit_provable_type, MEMW_W.mu] at hn ⊢
  intro j hj hch
  simp only [circuit_norm, MEMW_W.main, MEMW_W.mu, isBit, MemWord.check] at hj
  rcases hj with rfl | rfl | rfl | rfl | rfl | rfl
  · not_mem_word hch
  · not_mem_word hch
  · token_pull hn (Expression.eval env muWrite + Expression.eval env muAccess)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch

theorem memwW_access :
    Access (memwWComponent : Component (F p))
      fun env => (eval env (varFromOffset MEMW_W.Row 0 : Var MEMW_W.Row (F p))).ts.val where
  pulls _ hc := memwW_pulls hc
  pullChannels := memwW_channels
  pushes := memwW_pushes
  tokens env ha := memwW_tokens (input := varFromOffset MEMW_W.Row 0) (by
    rw [eval_varFromOffset_valueFromOffset]; exact ha.2)
  bound _ := ZMod.val_lt _

def loadWComponent : Component (F p) where
  circuit := MEM_LOADW.circuit
  generation := LtStaged.demandOn MemoryOp.channel _
  Assumptions r _ := r.mu ≠ 0 → NoWrap r.ts r.d0 r.d1

theorem loadW_pulls {env : Environment (F p)} {input : Var MEM_LOADW.Row (F p)} {offset : ℕ}
    (hc : ((MEM_LOADW.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEM_LOADW.main input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, signed, b0,
    b1, b2, b3, b4, b5, b6, b7, res0, res1, res2, res3, signBit, ext, d0, d1, mu⟩ := input
  simp only [circuit_norm, MEM_LOADW.main, isBit, MemWord.check] at hc
  intro i hi hd
  simp only [circuit_norm, MEM_LOADW.main, isBit, MemWord.check] at hi
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cr2, cr4, csg, cw, cwm, cwin2, cwin4, cp0, cp1, cp2,
    cp3, ce1, ce2, ce3, cext, cmu⟩ := hc
  have hb := mul_one_sub_eq_zero_iff.mp cmu
  have hr2 := mul_one_sub_eq_zero_iff.mp cr2
  have hr4 := mul_one_sub_eq_zero_iff.mp cr4
  have hcount := eq_zero_or_countUpTo hb
  have h2 := eq_zero_or_countUpTo hr2
  have h4 := eq_zero_or_countUpTo hr4
  have h1 := count_sub hb hr2 hr4 (mul_one_sub_eq_zero_iff.mp cw) cwm
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; first | exact hcount | exact h2 | exact h4 | exact h1 | exact (mul_one_sub_eq_zero_iff.mp cmu))
    | cases hd

theorem loadW_channels {input : Var MEM_LOADW.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_LOADW.main input).operations offset).interactions, i.direction = .pull →
      i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, signed, b0,
    b1, b2, b3, b4, b5, b6, b7, res0, res1, res2, res3, signBit, ext, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_LOADW.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | exact .inl rfl
    | exact .inr (.head _)
    | exact .inr (.tail _ (.head _))
    | exact .inr (.tail _ (.tail _ (.head _)))
    | cases hd

theorem loadW_pushes {input : Var MEM_LOADW.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_LOADW.main input).operations offset).interactions, i.direction = .push →
      i.channel.name ∈ answerNames := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, signed, b0,
    b1, b2, b3, b4, b5, b6, b7, res0, res1, res2, res3, signBit, ext, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_LOADW.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (cases hd; done)
    | (simp [Channel.emittedUpTo, Channel.counted, MemWord.channel, MemoryOp.channel,
        MemWordMsg.writeChannel, MemWordMsg.accessChannel, answerNames]; done)

theorem loadW_tokens {env : Environment (F p)} {input : Var MEM_LOADW.Row (F p)} {offset : ℕ}
    (hn : (eval env input).mu ≠ 0 →
      NoWrap (eval env input).ts (eval env input).d0 (eval env input).d1) :
    ∀ j ∈ ((MEM_LOADW.main input).operations offset).interactions,
      j.channel = MemWord.channelC →
      (j.direction = .pull → j.Guarantees env ∨
        MemWord.tsOf (j.eval env).msg < (eval env input).ts.val) ∧
      (j.direction = .push → MemWord.tsOf (j.eval env).msg = (eval env input).ts.val) := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, signed, b0,
    b1, b2, b3, b4, b5, b6, b7, res0, res1, res2, res3, signBit, ext, d0, d1, mu⟩ := input
  simp only [circuit_norm, explicit_provable_type] at hn ⊢
  intro j hj hch
  simp only [circuit_norm, MEM_LOADW.main, isBit, MemWord.check] at hj
  rcases hj with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · not_mem_word hch
  · not_mem_word hch
  · token_pull hn (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch

theorem loadW_access :
    Access (loadWComponent : Component (F p))
      fun env => (eval env (varFromOffset MEM_LOADW.Row 0 : Var MEM_LOADW.Row (F p))).ts.val where
  pulls _ hc := loadW_pulls hc
  pullChannels := loadW_channels
  pushes := loadW_pushes
  tokens env ha := loadW_tokens (input := varFromOffset MEM_LOADW.Row 0) (by
    rw [eval_varFromOffset_valueFromOffset]; exact ha)
  bound _ := ZMod.val_lt _

def storeWComponent : Component (F p) where
  circuit := MEM_STOREW.circuit
  generation := LtStaged.demandOn MemoryOp.channel _
  Assumptions r _ := r.mu ≠ 0 → NoWrap r.ts r.d0 r.d1

theorem storeW_pulls {env : Environment (F p)} {input : Var MEM_STOREW.Row (F p)} {offset : ℕ}
    (hc : ((MEM_STOREW.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEM_STOREW.main input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, o0, o1,
    o2, o3, o4, o5, o6, o7, v0, v1, v2, v3, valueHi, newLo, newHi, d0, d1, mu⟩ := input
  simp only [circuit_norm, MEM_STOREW.main, isBit, MemWord.check] at hc
  intro i hi hd
  simp only [circuit_norm, MEM_STOREW.main, isBit, MemWord.check] at hi
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cw2, cw4, cw, cwm, cwin2, cwin4, clo, chi, cmu⟩ := hc
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cmu)
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; first | exact hcount | exact (mul_one_sub_eq_zero_iff.mp cmu))
    | cases hd

theorem storeW_channels {input : Var MEM_STOREW.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_STOREW.main input).operations offset).interactions, i.direction = .pull →
      i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, o0, o1,
    o2, o3, o4, o5, o6, o7, v0, v1, v2, v3, valueHi, newLo, newHi, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_STOREW.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | exact .inl rfl
    | exact .inr (.head _)
    | exact .inr (.tail _ (.head _))
    | exact .inr (.tail _ (.tail _ (.head _)))
    | cases hd

theorem storeW_pushes {input : Var MEM_STOREW.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_STOREW.main input).operations offset).interactions, i.direction = .push →
      i.channel.name ∈ answerNames := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, o0, o1,
    o2, o3, o4, o5, o6, o7, v0, v1, v2, v3, valueHi, newLo, newHi, d0, d1, mu⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_STOREW.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (cases hd; done)
    | (simp [Channel.emittedUpTo, Channel.counted, MemWord.channel, MemoryOp.channel,
        MemWordMsg.writeChannel, MemWordMsg.accessChannel, answerNames]; done)

theorem storeW_tokens {env : Environment (F p)} {input : Var MEM_STOREW.Row (F p)} {offset : ℕ}
    (hn : (eval env input).mu ≠ 0 →
      NoWrap (eval env input).ts (eval env input).d0 (eval env input).d1) :
    ∀ j ∈ ((MEM_STOREW.main input).operations offset).interactions,
      j.channel = MemWord.channelC →
      (j.direction = .pull → j.Guarantees env ∨
        MemWord.tsOf (j.eval env).msg < (eval env input).ts.val) ∧
      (j.direction = .push → MemWord.tsOf (j.eval env).msg = (eval env input).ts.val) := by
  obtain ⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, o0, o1,
    o2, o3, o4, o5, o6, o7, v0, v1, v2, v3, valueHi, newLo, newHi, d0, d1, mu⟩ := input
  simp only [circuit_norm, explicit_provable_type] at hn ⊢
  intro j hj hch
  simp only [circuit_norm, MEM_STOREW.main, isBit, MemWord.check] at hj
  rcases hj with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · not_mem_word hch
  · not_mem_word hch
  · token_pull hn (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch

theorem storeW_access :
    Access (storeWComponent : Component (F p))
      fun env => (eval env (varFromOffset MEM_STOREW.Row 0 : Var MEM_STOREW.Row (F p))).ts.val where
  pulls _ hc := storeW_pulls hc
  pullChannels := storeW_channels
  pushes := storeW_pushes
  tokens env ha := storeW_tokens (input := varFromOffset MEM_STOREW.Row 0) (by
    rw [eval_varFromOffset_valueFromOffset]; exact ha)
  bound _ := ZMod.val_lt _

def load2WComponent : Component (F p) where
  circuit := MEM_LOAD2W.circuit
  generation := LtStaged.demandOn MemoryOp.channel _
  Assumptions r _ := r.x.mu ≠ 0 → NoWrap r.a.ts r.x.d0 r.x.d1 ∧ NoWrap r.a.ts r.x.e0 r.x.e1

theorem load2W_pulls {env : Environment (F p)} {input : Var MEM_LOAD2W.Row (F p)} {offset : ℕ}
    (hc : ((MEM_LOAD2W.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEM_LOAD2W.main input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, read8,
    signed⟩,
    ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩,
    ⟨res0, res1, res2, res3, res4, res5, res6, res7, signBit, ext, d0, d1, e0, e1, mu, carry⟩⟩ := input
  simp only [circuit_norm, MEM_LOAD2W.main, isBit, MemWord.check] at hc
  intro i hi hd
  simp only [circuit_norm, MEM_LOAD2W.main, isBit, MemWord.check] at hi
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cr2, cr4, cr8, csg, cws, cx2, cx4, cx8, cp0, cp1, cp2,
    cp3, cp4, cp5, cp6, cp7, ce2, ce3, ce4, ce5, ce6, ce7, cext, cmu, ccb, ccar⟩ := hc
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cmu)
  have h2 := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cr2)
  have h4 := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cr4)
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; first | exact hcount | exact h2 | exact h4 | exact (mul_one_sub_eq_zero_iff.mp cmu))
    | cases hd

theorem load2W_channels {input : Var MEM_LOAD2W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_LOAD2W.main input).operations offset).interactions, i.direction = .pull →
      i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, read8,
    signed⟩,
    ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩,
    ⟨res0, res1, res2, res3, res4, res5, res6, res7, signBit, ext, d0, d1, e0, e1, mu, carry⟩⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_LOAD2W.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl
  all_goals first
    | exact .inl rfl
    | exact .inr (.head _)
    | exact .inr (.tail _ (.head _))
    | exact .inr (.tail _ (.tail _ (.head _)))
    | cases hd

theorem load2W_pushes {input : Var MEM_LOAD2W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_LOAD2W.main input).operations offset).interactions, i.direction = .push →
      i.channel.name ∈ answerNames := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, read8,
    signed⟩,
    ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩,
    ⟨res0, res1, res2, res3, res4, res5, res6, res7, signBit, ext, d0, d1, e0, e1, mu, carry⟩⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_LOAD2W.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl
  all_goals first
    | (cases hd; done)
    | (simp [Channel.emittedUpTo, Channel.counted, MemWord.channel, MemoryOp.channel,
        MemWordMsg.writeChannel, MemWordMsg.accessChannel, answerNames]; done)

theorem load2W_tokens {env : Environment (F p)} {input : Var MEM_LOAD2W.Row (F p)} {offset : ℕ}
    (hn : (eval env input).x.mu ≠ 0 →
      NoWrap (eval env input).a.ts (eval env input).x.d0 (eval env input).x.d1 ∧
      NoWrap (eval env input).a.ts (eval env input).x.e0 (eval env input).x.e1) :
    ∀ j ∈ ((MEM_LOAD2W.main input).operations offset).interactions,
      j.channel = MemWord.channelC →
      (j.direction = .pull → j.Guarantees env ∨
        MemWord.tsOf (j.eval env).msg < (eval env input).a.ts.val) ∧
      (j.direction = .push → MemWord.tsOf (j.eval env).msg = (eval env input).a.ts.val) := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, read2, read4, read8,
    signed⟩,
    ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩,
    ⟨res0, res1, res2, res3, res4, res5, res6, res7, signBit, ext, d0, d1, e0, e1, mu, carry⟩⟩ := input
  simp only [circuit_norm, explicit_provable_type] at hn ⊢
  intro j hj hch
  simp only [circuit_norm, MEM_LOAD2W.main, isBit, MemWord.check] at hj
  rcases hj with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl
  · not_mem_word hch
  · not_mem_word hch
  · token_pull (fun h => (hn h).1) (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch
  · token_pull (fun h => (hn h).2) (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch

theorem load2W_access :
    Access (load2WComponent : Component (F p))
      fun env => (eval env (varFromOffset MEM_LOAD2W.Row 0 : Var MEM_LOAD2W.Row (F p))).a.ts.val where
  pulls _ hc := load2W_pulls hc
  pullChannels := load2W_channels
  pushes := load2W_pushes
  tokens env ha := load2W_tokens (input := varFromOffset MEM_LOAD2W.Row 0) (by
    rw [eval_varFromOffset_valueFromOffset]; exact ha)
  bound _ := ZMod.val_lt _

def store2WComponent : Component (F p) where
  circuit := MEM_STORE2W.circuit
  generation := LtStaged.demandOn MemoryOp.channel _
  Assumptions r _ := r.x.mu ≠ 0 → NoWrap r.a.ts r.x.d0 r.x.d1 ∧ NoWrap r.a.ts r.x.e0 r.x.e1

theorem store2W_pulls {env : Environment (F p)} {input : Var MEM_STORE2W.Row (F p)} {offset : ℕ}
    (hc : ((MEM_STORE2W.main input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((MEM_STORE2W.main input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, write8⟩,
    ⟨o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15⟩,
    ⟨v0, v1, v2, v3, v4, v5, v6, v7, new1Lo, new1Hi, new2Lo, new2Hi, d0, d1, e0, e1, mu, carry⟩⟩ := input
  simp only [circuit_norm, MEM_STORE2W.main, isBit, MemWord.check] at hc
  intro i hi hd
  simp only [circuit_norm, MEM_STORE2W.main, isBit, MemWord.check] at hi
  obtain ⟨c0, c1, c2, c3, c4, c5, c6, c7, csum, cw2, cw4, cw8, cws, cx2, cx4, cx8, cn0, cn1, cn2, cn3,
    cmu, ccb, ccar⟩ := hc
  have hcount := eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp cmu)
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; first | exact hcount | exact (mul_one_sub_eq_zero_iff.mp cmu))
    | cases hd

theorem store2W_channels {input : Var MEM_STORE2W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_STORE2W.main input).operations offset).interactions, i.direction = .pull →
      i.channel = MemWord.channelC ∨ ({ channel := i.channel } : Stage (F p)) ∈ lookups := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, write8⟩,
    ⟨o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15⟩,
    ⟨v0, v1, v2, v3, v4, v5, v6, v7, new1Lo, new1Hi, new2Lo, new2Hi, d0, d1, e0, e1, mu, carry⟩⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_STORE2W.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | exact .inl rfl
    | exact .inr (.head _)
    | exact .inr (.tail _ (.head _))
    | exact .inr (.tail _ (.tail _ (.head _)))
    | cases hd

theorem store2W_pushes {input : Var MEM_STORE2W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((MEM_STORE2W.main input).operations offset).interactions, i.direction = .push →
      i.channel.name ∈ answerNames := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, write8⟩,
    ⟨o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15⟩,
    ⟨v0, v1, v2, v3, v4, v5, v6, v7, new1Lo, new1Hi, new2Lo, new2Hi, d0, d1, e0, e1, mu, carry⟩⟩ := input
  intro i hi hd
  simp only [circuit_norm, MEM_STORE2W.main, isBit, MemWord.check] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (cases hd; done)
    | (simp [Channel.emittedUpTo, Channel.counted, MemWord.channel, MemoryOp.channel,
        MemWordMsg.writeChannel, MemWordMsg.accessChannel, answerNames]; done)

theorem store2W_tokens {env : Environment (F p)} {input : Var MEM_STORE2W.Row (F p)} {offset : ℕ}
    (hn : (eval env input).x.mu ≠ 0 →
      NoWrap (eval env input).a.ts (eval env input).x.d0 (eval env input).x.d1 ∧
      NoWrap (eval env input).a.ts (eval env input).x.e0 (eval env input).x.e1) :
    ∀ j ∈ ((MEM_STORE2W.main input).operations offset).interactions,
      j.channel = MemWord.channelC →
      (j.direction = .pull → j.Guarantees env ∨
        MemWord.tsOf (j.eval env).msg < (eval env input).a.ts.val) ∧
      (j.direction = .push → MemWord.tsOf (j.eval env).msg = (eval env input).a.ts.val) := by
  obtain ⟨⟨addrLo, addrHi, ts, off0, off1, off2, off3, off4, off5, off6, off7, write2, write4, write8⟩,
    ⟨o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15⟩,
    ⟨v0, v1, v2, v3, v4, v5, v6, v7, new1Lo, new1Hi, new2Lo, new2Hi, d0, d1, e0, e1, mu, carry⟩⟩ := input
  simp only [circuit_norm, explicit_provable_type] at hn ⊢
  intro j hj hch
  simp only [circuit_norm, MEM_STORE2W.main, isBit, MemWord.check] at hj
  rcases hj with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl
  · not_mem_word hch
  · not_mem_word hch
  · token_pull (fun h => (hn h).1) (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch
  · token_pull (fun h => (hn h).2) (Expression.eval env mu)
  · exact ⟨fun h => (by cases h), fun _ => (by rw [MemWord.tsOf_emitted])⟩
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch
  · not_mem_word hch

theorem store2W_access :
    Access (store2WComponent : Component (F p))
      fun env => (eval env (varFromOffset MEM_STORE2W.Row 0 : Var MEM_STORE2W.Row (F p))).a.ts.val where
  pulls _ hc := store2W_pulls hc
  pullChannels := store2W_channels
  pushes := store2W_pushes
  tokens env ha := store2W_tokens (input := varFromOffset MEM_STORE2W.Row 0) (by
    rw [eval_varFromOffset_valueFromOffset]; exact ha)
  bound _ := ZMod.val_lt _

/-! ## The page tables -/

/-- Where a page table's initial words come from. -/
inductive PageKind where
  /-- A page of the program: preprocessed. -/
  | program
  /-- A private-input block: committed, range-checked. -/
  | secret
  /-- A zero block. -/
  | zero

/-- One page table of the machine: its kind, its place and its name. -/
structure PageTable where
  kind : PageKind
  base : PAGE_W.Base
  ok : base.Ok
  name : String

def programPage (pg : PageTable) : Component (F p) where
  circuit := PAGE_W.circuit pg.name pg.base pg.ok
  generation := LtStaged.demandOn MemWord.channel _
  Assumptions r _ := PAGE_W.OffsetInRange pg.base r.offset ∧ PAGE_W.InitIsHalves r
  circuit_assumptions_of_assumptions := by intro _ _ _ _ _ h; exact h

def privatePage (pg : PageTable) : Component (F p) where
  circuit := PAGE_W.privateCircuit pg.name pg.base pg.ok
  generation := LtStaged.demandOn MemWord.channel _
  Assumptions r _ := PAGE_W.OffsetInRange pg.base r.offset
  circuit_assumptions_of_assumptions := by intro _ _ _ _ _ h; exact h

def zeroPage (pg : PageTable) : Component (F p) where
  circuit := PAGE_W.zeroCircuit pg.name pg.base pg.ok
  generation := LtStaged.demandOn MemWord.channel _
  Assumptions r _ := PAGE_W.OffsetInRange pg.base r.offset
  circuit_assumptions_of_assumptions := by intro _ _ _ _ _ h; exact h

def pageComponent (pg : PageTable) : Component (F p) :=
  match pg.kind with
  | .program => programPage pg
  | .secret => privatePage pg
  | .zero => zeroPage pg

/-- A program page owes what its preprocessed columns say. -/
theorem programPage_requirements (pg : PageTable) {env : Environment (F p)}
    {input : Var PAGE_W.Row (F p)} {offset : ℕ}
    (h : PAGE_W.OffsetInRange pg.base (eval env input).offset ∧
      PAGE_W.InitIsHalves (eval env input)) :
    ((PAGE_W.main pg.base input).operations offset).FullRequirements env := by
  obtain ⟨v_offset, i0, i1, i2, i3, finiLo, finiHi, ts⟩ := input
  simp only [PAGE_W.OffsetInRange, PAGE_W.InitIsHalves, circuit_norm, explicit_provable_type] at h
  obtain ⟨ho, h0, h1, h2, h3⟩ := h
  intro i hi
  simp only [circuit_norm, PAGE_W.main] at hi
  rcases hi with rfl | rfl
  · simp only [circuit_norm, MemWord.channel, MemWord.Guarantees, PAGE_W.keyLo, PAGE_W.keyHi]
    exact ⟨PAGE_W.key_ok pg.ok ho, MemWord.half_of_limbs h0 h1, MemWord.half_of_limbs h2 h3⟩
  · simp only [circuit_norm]
    exact countUpTo_one

theorem zeroPage_requirements (pg : PageTable) {env : Environment (F p)}
    {input : Var PAGE_W.ZeroRow (F p)} {offset : ℕ}
    (h : PAGE_W.OffsetInRange pg.base (eval env input).offset) :
    ((PAGE_W.mainZero pg.base input).operations offset).FullRequirements env := by
  obtain ⟨v_offset, finiLo, finiHi, ts⟩ := input
  simp only [PAGE_W.OffsetInRange, circuit_norm, explicit_provable_type] at h
  intro i hi
  simp only [circuit_norm, PAGE_W.mainZero] at hi
  rcases hi with rfl | rfl
  · simp only [circuit_norm, MemWord.channel, MemWord.Guarantees, PAGE_W.keyLo, PAGE_W.keyHi]
    exact ⟨PAGE_W.key_ok pg.ok h, by simp [MemWord.IsWord]⟩
  · simp only [circuit_norm]
    exact countUpTo_one

/-- A private block owes its initial word once `IS_HALF` has answered for its halves. -/
theorem privatePage_requirements (pg : PageTable) {env : Environment (F p)}
    {input : Var PAGE_W.Row (F p)} {offset : ℕ}
    (h : PAGE_W.OffsetInRange pg.base (eval env input).offset)
    (g : ((PAGE_W.mainPrivate pg.base input).operations offset).ChannelGuarantees IsHalfC env) :
    ((PAGE_W.mainPrivate pg.base input).operations offset).FullRequirements env := by
  obtain ⟨v_offset, i0, i1, i2, i3, finiLo, finiHi, ts⟩ := input
  simp only [PAGE_W.OffsetInRange, circuit_norm, explicit_provable_type] at h
  simp only [circuit_norm, PAGE_W.mainPrivate] at g
  obtain ⟨-, g0, g1, g2, g3⟩ := g
  have h0 : (Expression.eval env i0).val < 2^16 := g0 rfl countUpTo_one
  have h1 : (Expression.eval env i1).val < 2^16 := g1 rfl countUpTo_one
  have h2 : (Expression.eval env i2).val < 2^16 := g2 rfl countUpTo_one
  have h3 : (Expression.eval env i3).val < 2^16 := g3 rfl countUpTo_one
  intro i hi
  simp only [circuit_norm, PAGE_W.mainPrivate] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl
  · simp only [circuit_norm, MemWord.channel, MemWord.Guarantees, PAGE_W.keyLo, PAGE_W.keyHi]
    exact ⟨PAGE_W.key_ok pg.ok h, MemWord.half_of_limbs h0 h1, MemWord.half_of_limbs h2 h3⟩
  all_goals (simp only [circuit_norm]; exact countUpTo_one)

/-- Off `MEM_WORD` a private block only pulls, at multiplicity 1. -/
theorem privatePage_other (pg : PageTable) {env : Environment (F p)}
    {input : Var PAGE_W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((PAGE_W.mainPrivate pg.base input).operations offset).interactions,
      i.direction = .pull → i.Requirements env := by
  obtain ⟨v_offset, i0, i1, i2, i3, finiLo, finiHi, ts⟩ := input
  intro i hi hd
  simp only [circuit_norm, PAGE_W.mainPrivate] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | (simp only [circuit_norm]; exact countUpTo_one)
    | cases hd

/-- A private block pushes on `MEM_WORD` only. -/
theorem privatePage_push (pg : PageTable) {input : Var PAGE_W.Row (F p)} {offset : ℕ} :
    ∀ i ∈ ((PAGE_W.mainPrivate pg.base input).operations offset).interactions,
      i.direction = .push → i.channel = MemWord.channelC := by
  obtain ⟨v_offset, i0, i1, i2, i3, finiLo, finiHi, ts⟩ := input
  intro i hi hd
  simp only [circuit_norm, PAGE_W.mainPrivate] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals first
    | rfl
    | cases hd

/-- The names of the machine's tables other than its pages. -/
def fixedNames : List String :=
  ["ARE_BYTES", "IS_HALF", "MSB16", "IS_B20", "ZERO", "BYTE_ALU", "HWSL", "DECODE", "LT", "EQ",
    "SHIFT", "BYTEWISE", "MUL", "DVRM", "BRANCH", "REGISTER", "CPU", "MEMW_R", "HALT", "MSB8",
    "MEM_LOAD8", "MEM_STORE8", "MEM_LOADW", "MEM_STOREW", "MEM_LOAD2W", "MEM_STORE2W", "MEMW_W",
    "CPU32"]

/-- The page tables have names of their own. -/
structure PagesNamed (pages : List PageTable) : Prop where
  nodup : (pages.map (·.name)).Nodup
  fresh : ∀ pg ∈ pages, pg.name ∉ fixedNames

lemma pagesNamed_nil : PagesNamed [] := ⟨List.nodup_nil, fun _ h => absurd h List.not_mem_nil⟩

lemma pageComponent_name (pg : PageTable) :
    (pageComponent pg : Component (F p)).circuit.name = pg.name := by
  obtain ⟨k, b, ok, n⟩ := pg
  cases k <;> rfl

end LambdaVM.Ensembles.MemoryParts
