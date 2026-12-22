module

public import LambdaVM.Field

@[expose] public section

/-!
# Token chains: a read sees the last write

`REG` threads the register file through the proof as timestamped tokens
`(register, timestamp, value)`. REGISTER produces one initial token a register and consumes
one final token; every access in between (`cpu.rs`, `register_residual.rs`, `halt.rs`)
consumes a token and produces a later one on the same register. Balance says the tokens
produced are the tokens consumed, as multisets, and nothing else.

This file is what that buys, with no circuit in sight: **the token an access consumes is the
latest one produced before it**. So a read returns the value of the last write, which is the
register file's meaning.

Tokens are any type with a register and a clock. The clock is not the timestamp alone: HALT
consumes the last `pc` token and produces the sentinel at the *same* timestamp, so the clock
that every access moves forward has to break that tie (by the sentinel value).

The argument is a count. Fix a register and a time `T`. An access that produces before `T`
also consumes before `T`; one that *crosses* `T` consumes before it and produces at or after
it. Equating what is produced and consumed before `T` leaves
`crossing accesses + final tokens before T = initial tokens before T ≤ 1`. If an access `a`
skipped over a token `t`, whoever consumes `t` would cross `clock t + 1` together with `a`.
-/

namespace LambdaVM.TokenChain

/-- An access: the token it consumes and the one it produces. -/
structure Access (τ : Type) where
  old : τ
  new : τ

variable {τ : Type} (reg clock : τ → ℕ)

/-- The token is on register `r` and strictly before `T`. -/
def below (r T : ℕ) (t : τ) : Bool := decide (reg t = r ∧ clock t < T)

/-- The access is on register `r`, consumes before `T` and produces at or after it. -/
def crosses (r T : ℕ) (a : Access τ) : Bool :=
  decide (reg a.new = r ∧ clock a.old < T ∧ T ≤ clock a.new)

/-- An access stays on its register and moves its clock forward. -/
structure Lawful (a : Access τ) : Prop where
  reg : reg a.old = reg a.new
  step : clock a.old < clock a.new

variable {reg clock}

/-- Before `T`, lawful accesses consume what they produce, plus one token a crossing access. -/
lemma countP_old {accs : List (Access τ)} (h : ∀ a ∈ accs, Lawful reg clock a) (r T : ℕ) :
    (accs.map (·.old)).countP (below reg clock r T)
      = (accs.map (·.new)).countP (below reg clock r T)
        + accs.countP (crosses reg clock r T) := by
  induction accs with
  | nil => simp
  | cons a accs ih =>
    obtain ⟨hr, hs⟩ := h a List.mem_cons_self
    have key : (if below reg clock r T a.old = true then 1 else 0)
        = (if below reg clock r T a.new = true then 1 else 0)
          + (if crosses reg clock r T a = true then 1 else 0) := by
      simp only [below, crosses, decide_eq_true_eq, hr]
      by_cases h3 : reg a.new = r
      · by_cases h1 : clock a.new < T
        · have h2 : clock a.old < T := by omega
          have h4 : ¬ T ≤ clock a.new := by omega
          simp [h1, h2, h3, h4]
        · by_cases h2 : clock a.old < T
          · have h4 : T ≤ clock a.new := by omega
            simp [h1, h2, h3, h4]
          · simp [h1, h2, h3]
      · simp [h3]
    simp only [List.map_cons, List.countP_cons, ih fun b hb => h b (List.mem_cons_of_mem _ hb)]
    omega

/-- Two distinct members that satisfy `p` are counted twice. -/
lemma two_le_countP {α : Type} {l : List α} {p : α → Bool} {x y : α} (hx : x ∈ l) (hy : y ∈ l)
    (hne : x ≠ y) (px : p x = true) (py : p y = true) : 2 ≤ l.countP p := by
  induction l with
  | nil => simp at hx
  | cons z l ih =>
    rw [List.countP_cons]
    rcases List.mem_cons.mp hx with rfl | hx' <;> rcases List.mem_cons.mp hy with rfl | hy'
    · exact absurd rfl hne
    · have := List.countP_pos_iff.mpr ⟨y, hy', py⟩
      simp only [px, ite_true]; omega
    · have := List.countP_pos_iff.mpr ⟨x, hx', px⟩
      simp only [py, ite_true]; omega
    · have := ih hx' hy'
      omega

variable {inits finis : List τ} {accs : List (Access τ)}

/-- The count at the heart of it: on a register, before `T`, the accesses that cross `T` and
the final tokens are as many as the initial tokens. -/
lemma crossing_count (hperm : (inits ++ accs.map (·.new)).Perm (accs.map (·.old) ++ finis))
    (hlaw : ∀ a ∈ accs, Lawful reg clock a) (r T : ℕ) :
    accs.countP (crosses reg clock r T) + finis.countP (below reg clock r T)
      = inits.countP (below reg clock r T) := by
  have h := hperm.countP_eq (below reg clock r T)
  rw [List.countP_append, List.countP_append, countP_old hlaw] at h
  omega

/-- **A read sees the last write.** With one initial token a register at most, the token an
access consumes is the latest produced before it on its register: no produced token lies
strictly between the one it consumes and the one it produces. -/
theorem consumes_latest (hperm : (inits ++ accs.map (·.new)).Perm (accs.map (·.old) ++ finis))
    (hlaw : ∀ a ∈ accs, Lawful reg clock a)
    (hinit : ∀ r T, inits.countP (below reg clock r T) ≤ 1)
    {a : Access τ} (ha : a ∈ accs) {t : τ} (ht : t ∈ inits ++ accs.map (·.new))
    (hreg : reg t = reg a.new) (hlt : clock t < clock a.new) : clock t ≤ clock a.old := by
  by_contra hgt
  have hcount := crossing_count hperm hlaw (reg a.new) (clock t + 1)
  have hI := hinit (reg a.new) (clock t + 1)
  have hac : crosses reg clock (reg a.new) (clock t + 1) a = true := by
    unfold crosses; exact decide_eq_true ⟨rfl, by omega, by omega⟩
  rcases List.mem_append.mp (hperm.mem_iff.mp ht) with hmem | hf
  · -- `t` is consumed by an access, which crosses `clock t + 1` together with `a`
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hmem
    obtain ⟨cr, cs⟩ := hlaw c hc
    have hcc : crosses reg clock (reg a.new) (clock c.old + 1) c = true := by
      unfold crosses; exact decide_eq_true ⟨by omega, by omega, by omega⟩
    have := two_le_countP ha hc (fun h => by rw [h] at hgt; omega) hac hcc
    omega
  · -- or by a final token, which is then before `clock t + 1`
    have hft : below reg clock (reg a.new) (clock t + 1) t = true := by
      unfold below; exact decide_eq_true ⟨hreg, by omega⟩
    have := List.countP_pos_iff.mpr ⟨t, hf, hft⟩
    have := List.countP_pos_iff.mpr ⟨a, ha, hac⟩
    omega

/-- The token an access consumes was produced. -/
theorem consumed_mem (hperm : (inits ++ accs.map (·.new)).Perm (accs.map (·.old) ++ finis))
    {a : Access τ} (ha : a ∈ accs) : a.old ∈ inits ++ accs.map (·.new) :=
  hperm.mem_iff.mpr (List.mem_append_left _ (List.mem_map_of_mem ha))

/-- **The final token is the last write.** No token is produced after a register's final one. -/
theorem final_latest (hperm : (inits ++ accs.map (·.new)).Perm (accs.map (·.old) ++ finis))
    (hlaw : ∀ a ∈ accs, Lawful reg clock a)
    (hinit : ∀ r T, inits.countP (below reg clock r T) ≤ 1)
    {f : τ} (hf : f ∈ finis) {t : τ} (ht : t ∈ inits ++ accs.map (·.new))
    (hreg : reg t = reg f) : clock t ≤ clock f := by
  by_contra hgt
  have hcount := crossing_count hperm hlaw (reg f) (clock t + 1)
  have hI := hinit (reg f) (clock t + 1)
  have hfb : below reg clock (reg f) (clock t + 1) f = true := by
    unfold below; exact decide_eq_true ⟨rfl, by omega⟩
  rcases List.mem_append.mp (hperm.mem_iff.mp ht) with hmem | hg
  · obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hmem
    obtain ⟨cr, cs⟩ := hlaw c hc
    have hcc : crosses reg clock (reg f) (clock c.old + 1) c = true := by
      unfold crosses; exact decide_eq_true ⟨by omega, by omega, by omega⟩
    have := List.countP_pos_iff.mpr ⟨c, hc, hcc⟩
    have := List.countP_pos_iff.mpr ⟨f, hf, hfb⟩
    omega
  · have htb : below reg clock (reg f) (clock t + 1) t = true := by
      unfold below; exact decide_eq_true ⟨hreg, by omega⟩
    have := two_le_countP hf hg (fun h => by rw [h] at hgt; omega) hfb htb
    omega

end LambdaVM.TokenChain
