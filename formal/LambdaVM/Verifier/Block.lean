module

public import LambdaVM.Verifier.Argue
public import LambdaVM.Verifier.Chunks
public import LambdaVM.Verifier.GkrLockstep
public import LambdaVM.Verifier.LogUp

@[expose] public section

/-!
# The block verifier: the pieces together

`verify_block_whir` (`prover/src/block_whir/verifier.rs`) checks one block in this order
(`block_verify_observed` in `crypto/stark/src/multilinear_block.rs`, default format
`BlockFormat::DEFAULT`):

1. the statement checks (table count and heights, `Statement.lean`) and the group partition
   (`validate_groups`: non-empty, disjoint, covering);
2. the roots of every table's commitment, then the challenges `z, α` (LogUp) and `β` (the
   constraints' combination), drawn **once per block** (`absorb_roots_answers_and_challenge`);
3. each group on its own fork of the transcript, salted with its index (`verify_opened_group`):
   * a group with a local bus draws its own `z_g, α_g` from a transcript of its commitments
     alone (`local_challenges`), runs the local ladders and checks that the local roots add up to
     zero (`verify_local`);
   * the global ladders, bin by bin (`GkrLockstep.lean`), each followed by the `s'` of its cut
     tables (`Chunks.lean`);
   * `ξ`, `λ` and the group's sumcheck on the constraints and both classes' leaf claims
     (`Argue.lean`), which ends at a point `r` where WHIR opens the columns and the fixed columns
     are compared to the verifier's own (`Fixed.lean`, `Static.lean`);
   * every global tree's output is added to the block's balance, rejecting a zero denominator;
4. after every group, the global balance: the outputs add up to what the tables owe COMMIT
   (`Commit.lean`).

This file joins the theorems of the steps into one bound.

* `castClaim_holds`, `combine_argue_holds`, `combine_argue_sound`: a cut table's combined claim
  (`Chunks.combine`, `ℓ + (b' + n)` variables) is the group sumcheck's leaf claim
  (`Argue.leaves`, `(ℓ + b') + n` variables).
* `chunks_stage`: the `s'` of all the cut tables, drawn together: if one chunk claim is false,
  every combined claim is true for at most a fraction `L / |K|`, `L` the most chunk bits.
* `pipeline_sound`: a group is a sequence of stages (its bins, then the sumcheck), each drawn
  after the ones before, with a prover that sees them and sends each stage's roots after them
  (`verify_ladders`); if a stage that starts from a false claim or from false roots accepts and
  leaves true claims for few of its challenges, the group accepts with a wrong row or false
  roots for at most the sum of the stages' fractions.
* `class_sound`: one class of buses. If its leaves do not balance and the verifier's check on
  the claimed roots, once they are the true roots, is the LogUp check (`Gkr.passes_iff_rootsCheck`),
  the verifier accepts with unbalanced leaves (or whatever else the rest must catch) for at most
  `(n · L + n) / |K| + ε / |K|`, `ε / |K|` the bound of what follows the draw of `(α, z)`. With
  the group's `(α_g, z_g)` it is the local class.
* `block_sound`: **the block.** If the global leaves do not balance, some table's constraints
  fail on a row, or some group's local leaves do not balance, the block is accepted for at most
  a fraction `((n · L + n) + m + Σ_g ε_g) / |K|` of the challenges `(α, z, β)` and the groups'
  own. The groups' global outputs are sent on their forks, after the group's own challenges, and
  the global check is on all of them (`card_exists_le`: some group's claims are false).

What is a parameter: the partition of the tables into groups (from the statement). Each group's
bound (`hgroup`) is `Group.group_sound`, and `EndToEnd.block_e2e` puts it all together for a
Clean witness. What is a hypothesis: WHIR and Fiat-Shamir.
-/

namespace LambdaVM.Verifier.Block

open Finset Fixed Sumcheck

variable {K : Type} [Field K]

/-! ## A cut table's claim as a leaf claim -/

/-- A claim on `a` variables, read on `b = a` variables. -/
def castClaim {a b : ℕ} (h : a = b) (cl : Gkr.Claim K a) : Gkr.Claim K b where
  point := fun i => cl.point (Fin.cast h.symm i)
  p := cl.p
  q := cl.q

/-- A layer on `b` variables, read on `a = b` variables. -/
def castLayer {a b : ℕ} (h : a = b) (c : (Fin b → Bool) → K) : (Fin a → Bool) → K :=
  fun w => c fun i => w (Fin.cast h.symm i)

lemma castClaim_holds {a b : ℕ} (h : a = b) (cl : Gkr.Claim K a) (p q : (Fin b → Bool) → K) :
    (castClaim h cl).Holds p q ↔ cl.Holds (castLayer h p) (castLayer h q) := by
  subst h
  rfl

variable {ℓ b' n : ℕ}

/-- The layer of the group sumcheck's leaves (`(ℓ + b') + n` variables), read as a layer of
`ℓ + (b' + n)` variables: the top `ℓ` bits index the chunk. -/
abbrev reassoc (c : (Fin (ℓ + b' + n) → Bool) → K) : (Fin (ℓ + (b' + n)) → Bool) → K :=
  castLayer (Nat.add_assoc ℓ b' n).symm c

/-- A cut table's combined claim as the group sumcheck's leaf claim. -/
abbrev leafClaim (real : Finset (Fin ℓ → Bool)) (P : Fin (b' + n) → K) (p q : (Fin ℓ → Bool) → K)
    (s' : Fin ℓ → K) : Gkr.Claim K (ℓ + b' + n) :=
  castClaim (Nat.add_assoc ℓ b' n).symm (Chunks.combine real P p q s')

/-- **Completeness of the join.** If the chunks past `real` are padding and every chunk's claim
is true, the combined claim, as a leaf claim of the group sumcheck, is true of its leaves. -/
theorem combine_argue_holds (real : Finset (Fin ℓ → Bool)) (P : Fin (b' + n) → K)
    (p q : (Fin ℓ → Bool) → K) (num den : (Fin (ℓ + b' + n) → Bool) → K)
    (hpad : Chunks.Padded real (reassoc num) (reassoc den))
    (hholds : ∀ j ∈ real, (Chunks.chunkClaim P p q j).Holds (Chunks.chunk (reassoc num) j)
      (Chunks.chunk (reassoc den) j)) (s' : Fin ℓ → K) :
    (leafClaim real P p q s').Holds num den :=
  (castClaim_holds _ _ _ _).2 (Chunks.combine_holds real P p q _ _ hpad hholds s')

open scoped Classical in
/-- **Soundness of the join.** If the chunks past `real` are padding and some chunk's claim is
false, the combined claim, as a leaf claim of the group sumcheck, is true for at most a fraction
`ℓ / |K|` of the `s'`. -/
theorem combine_argue_sound [Fintype K] (real : Finset (Fin ℓ → Bool)) (P : Fin (b' + n) → K)
    (p q : (Fin ℓ → Bool) → K) (num den : (Fin (ℓ + b' + n) → Bool) → K)
    (hpad : Chunks.Padded real (reassoc num) (reassoc den))
    (hbad : ∃ j ∈ real, ¬ (Chunks.chunkClaim P p q j).Holds (Chunks.chunk (reassoc num) j)
      (Chunks.chunk (reassoc den) j)) :
    (univ.filter fun s' : Fin ℓ → K => (leafClaim real P p q s').Holds num den).card *
        Fintype.card K ≤ ℓ * Fintype.card K ^ ℓ := by
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun s' hs' => ?_))
    (Chunks.sound real P p q _ _ hpad hbad)
  exact (castClaim_holds _ _ _ _).1 hs'

/-! ## Counting over products -/

open scoped Classical in
/-- If, whatever the other coordinates, the bad values of coordinate `t₀` are a fraction `a / q`,
so are the bad points of the product. -/
lemma card_slice_le {T : Type} [Fintype T] [DecidableEq T] {X : T → Type}
    [∀ t, Fintype (X t)] (q a : ℕ) (t₀ : T) (B : ((t : T) → X t) → Prop)
    (hB : ∀ f, (univ.filter fun x : X t₀ => B (Function.update f t₀ x)).card * q ≤
      a * Fintype.card (X t₀)) :
    (univ.filter B).card * q ≤ a * Fintype.card ((t : T) → X t) := by
  let e := (Equiv.piSplitAt t₀ X).trans (Equiv.prodComm _ _)
  have hcard : (univ.filter B).card =
      (univ.filter fun p : ((j : { j // j ≠ t₀ }) → X j) × X t₀ => B (e.symm p)).card := by
    rw [card_filter, card_filter]
    exact Fintype.sum_equiv e _ _ fun f => by simp
  have h := card_prod_mul_le q 0 a
    (fun p : ((j : { j // j ≠ t₀ }) → X j) × X t₀ => B (e.symm p)) (fun _ => False) (by simp)
    fun r _ => by
      by_cases hx : Nonempty (X t₀)
      · obtain ⟨x₀⟩ := hx
        refine le_of_eq_of_le ?_ (hB (e.symm (r, x₀)))
        congr 2
        ext x
        simp only [mem_filter, mem_univ, true_and]
        refine iff_of_eq (congrArg B ?_)
        funext j
        by_cases hj : j = t₀
        · subst hj; simp [e, Equiv.piSplitAt]
        · simp [e, Equiv.piSplitAt, hj]
      · have : IsEmpty (X t₀) := not_nonempty_iff.1 hx
        simp
  rw [hcard, Fintype.card_congr e, Fintype.card_prod]
  simpa using h

open scoped Classical in
/-- If the bad values of coordinate `t₀` are a fraction `a / q`, so are the bad points of the
product. -/
lemma card_coord_le {T : Type} [Fintype T] [DecidableEq T] {X : T → Type}
    [∀ t, Fintype (X t)] (q a : ℕ) (t₀ : T) (B : X t₀ → Prop)
    (hB : (univ.filter B).card * q ≤ a * Fintype.card (X t₀)) :
    (univ.filter fun f : (t : T) → X t => B (f t₀)).card * q ≤
      a * Fintype.card ((t : T) → X t) :=
  card_slice_le q a t₀ (fun f => B (f t₀)) fun f => by simpa using hB

/-! ## The chunks of a group -/

section Chunks

variable {T : Type} [Fintype T] [DecidableEq T] (ℓ m : T → ℕ)
  (real : (t : T) → Finset (Fin (ℓ t) → Bool)) (P : (t : T) → Fin (m t) → K)
  (p q : (t : T) → (Fin (ℓ t) → Bool) → K) (num den : (t : T) → (Fin (ℓ t + m t) → Bool) → K)

open scoped Classical in
/-- **The `s'` of a group.** Every cut table `t` draws `s'_t ∈ K^{ℓ_t}` (`table_claim` in
`batched.rs`). If some chunk's claim is false, every combined claim is true for at most a
fraction `L / |K|` of the draws, `L ≥ ℓ_t`. -/
theorem chunks_stage [Fintype K] (hpad : ∀ t, Chunks.Padded (real t) (num t) (den t)) (L : ℕ)
    (hL : ∀ t, ℓ t ≤ L)
    (hbad : ∃ t, ∃ j ∈ real t, ¬ (Chunks.chunkClaim (P t) (p t) (q t) j).Holds
      (Chunks.chunk (num t) j) (Chunks.chunk (den t) j)) :
    (univ.filter fun s : (t : T) → Fin (ℓ t) → K =>
        ∀ t, (Chunks.combine (real t) (P t) (p t) (q t) (s t)).Holds (num t) (den t)).card *
        Fintype.card K ≤ L * Fintype.card ((t : T) → Fin (ℓ t) → K) := by
  obtain ⟨t₀, j, hj, hnot⟩ := hbad
  have h := card_coord_le (X := fun t => Fin (ℓ t) → K) (Fintype.card K) (ℓ t₀) t₀
    (fun s' => (Chunks.combine (real t₀) (P t₀) (p t₀) (q t₀) s').Holds (num t₀) (den t₀))
    (by
      rw [card_point]
      exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun _ h => h))
        (Chunks.sound (real t₀) (P t₀) (p t₀) (q t₀) (num t₀) (den t₀) (hpad t₀) ⟨j, hj, hnot⟩))
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun s hs => hs t₀))
    (h.trans (Nat.mul_le_mul_right _ (hL t₀)))

end Chunks

/-! ## A group's stages -/

/-- Some stage before the `i`-th brought a false claim of its own (`Bad j c`: the roots stage `j`
receives, sent after the challenges `c` before it). -/
def AnyBad {X : ℕ → Type} (Bad : (i : ℕ) → Gkr.Chals X i → Prop) :
    (i : ℕ) → Gkr.Chals X i → Prop
  | 0, _ => False
  | i + 1, (c, _) => AnyBad Bad i c ∨ Bad i c

open Gkr GkrLockstep in
open scoped Classical in
/-- **A group's stages in sequence.** Stage `i` draws `X i` after the stages before, and the
prover's moves, its claimed roots included, may depend on them (`Step i c x`, `Bad i c`).
`Good i c` says the claims the verifier holds after `i` stages are true: the rows before the
first, then the leaf claims each bin leaves. `Bad i c` says the roots stage `i` starts from are
false. If a stage that starts from a false claim, or from false roots, accepts and leaves true
claims for at most a fraction `ε i / q` of its challenges, the verifier accepts `L` stages,
holds true claims after them, and the rows were wrong or some stage's roots false, for at most
a fraction `Σ_{i<L} ε i / q`. -/
theorem pipeline_sound (X : ℕ → Type) [∀ i, Fintype (X i)] (q : ℕ)
    (Step : (i : ℕ) → Chals X i → X i → Prop) (Good Bad : (i : ℕ) → Chals X i → Prop)
    (ε : ℕ → ℕ)
    (hstep : ∀ i c, AccAll Step i c → ¬ Good i c ∨ Bad i c →
      (univ.filter (StepGood Step Good i c)).card * q ≤ ε i * Fintype.card (X i)) :
    ∀ L, (univ.filter fun c => AccGood Step Good L c ∧ (¬ Good 0 () ∨ AnyBad Bad L c)).card *
        q ≤ (∑ i ∈ range L, ε i) * Fintype.card (Chals X L)
  | 0 => by
    rw [card_filter_none' fun c hc => ?_]
    · simp
    · obtain ⟨⟨_, hg⟩, h⟩ := hc
      rcases h with h | h
      · exact h hg
      · exact h
  | L + 1 => by
    have h := card_prod_mul_le q (∑ i ∈ range L, ε i) (ε L)
      (fun c => AccGood Step Good (L + 1) c ∧ (¬ Good 0 () ∨ AnyBad Bad (L + 1) c))
      (fun c => AccGood Step Good L c ∧ (¬ Good 0 () ∨ AnyBad Bad L c))
      (le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc))
        (pipeline_sound X q Step Good Bad ε hstep L)) fun c hc => ?_
    · rw [sum_range_succ, card_chals_succ]
      exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc)) h
    · by_cases hb : AccAll Step L c ∧ (¬ Good L c ∨ Bad L c)
      · refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun x hx => ?_))
          (hstep L c hb.1 hb.2)
        exact ⟨hx.1.1.2, hx.1.2⟩
      · rw [card_filter_none' fun x hx => ?_]
        · simp
        · obtain ⟨⟨⟨hacc, _⟩, _⟩, h⟩ := hx
          have hg : Good L c ∧ ¬ Bad L c := by
            by_contra hn
            exact hb ⟨hacc, by tauto⟩
          have h0 : ¬ (¬ Good 0 () ∨ AnyBad Bad L c) := fun h' => hc ⟨⟨hacc, hg.1⟩, h'⟩
          simp only [AnyBad] at h
          tauto

/-! ## A class of buses -/

open LogUp

open scoped Classical in
/-- Unbalanced leaves pass the LogUp check for at most a fraction `(n · L + n) / |K|` of the
`(α, z)`. -/
lemma card_unbalanced_le [Fintype K] [DecidableEq K] {ι : Type} [Fintype ι] (num : ι → K)
    (msg : ι → List K) (L : ℕ) (hlen : ∀ i, (msg i).length ≤ L)
    (hpoly : ∀ i j, msg i ≠ msg j → msgPoly (msg i) ≠ msgPoly (msg j)) :
    (univ.filter fun αz : K × K => ¬ Balanced num msg ∧ Passes num msg αz.1 αz.2).card *
        Fintype.card K ≤
      (Fintype.card ι * L + Fintype.card ι) * Fintype.card (K × K) := by
  rw [Fintype.card_prod, ← mul_assoc]
  by_cases hb : Balanced num msg
  · rw [card_filter_none' fun αz h => h.1 hb]
    simp
  · exact Nat.mul_le_mul_right _ (le_trans (card_filter_mono' fun αz h => h.2)
      (LogUp.card_bad_challenges_le num msg L hlen hpoly hb))

open scoped Classical in
/-- **One class of buses.** The class' leaves are the fractions `num i / (z − compress α (msg
i))` (`L` bounds the messages' length, distinct messages have distinct polynomials). The
verifier draws `(α, z)`, then the rest `y`, and the prover's claimed roots may depend on both.
`Check αz y` is its check on the claimed roots; once they are the trees' true roots
(`RootsTrue`) it is the LogUp check (`hcheck`, from `Gkr.passes_iff_rootsCheck`). `Ok` is
whatever else the rest must catch. If the rest accepts with false roots or `¬ Ok` for at most a
fraction `ε / |K|` of the `y` (`hrest`: the ladders, the chunks and the argue), the verifier
accepts with `¬ Ok` or unbalanced leaves for at most a fraction `((n · L + n) + ε) / |K|`. -/
theorem class_sound [Fintype K] [DecidableEq K] {ι : Type} [Fintype ι] (num : ι → K)
    (msg : ι → List K) (L : ℕ) (hlen : ∀ i, (msg i).length ≤ L)
    (hpoly : ∀ i j, msg i ≠ msg j → msgPoly (msg i) ≠ msgPoly (msg j)) {Y : Type} [Fintype Y]
    (Check RootsTrue Ok Acc : K × K → Y → Prop) (ε : ℕ)
    (hcheck : ∀ αz y, Check αz y → RootsTrue αz y → Passes num msg αz.1 αz.2)
    (hrest : ∀ αz, (univ.filter fun y => Acc αz y ∧ ¬ (RootsTrue αz y ∧ Ok αz y)).card *
      Fintype.card K ≤ ε * Fintype.card Y) :
    (univ.filter fun c : (K × K) × Y =>
        Check c.1 c.2 ∧ Acc c.1 c.2 ∧ ¬ (Ok c.1 c.2 ∧ Balanced num msg)).card *
        Fintype.card K ≤
      ((Fintype.card ι * L + Fintype.card ι) + ε) *
        (Fintype.card (K × K) * Fintype.card Y) := by
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc))
    (card_prod_mul_le (Fintype.card K) _ ε (fun c : (K × K) × Y =>
      Check c.1 c.2 ∧ Acc c.1 c.2 ∧ ¬ (Ok c.1 c.2 ∧ Balanced num msg))
    (fun αz : K × K => ¬ Balanced num msg ∧ Passes num msg αz.1 αz.2) ?_ fun αz hαz => ?_)
  · exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun αz h => h))
      (card_unbalanced_le num msg L hlen hpoly)
  · refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun y hy => ⟨hy.2.1, ?_⟩))
      (hrest αz)
    rintro ⟨hr, hok⟩
    obtain ⟨hc, -, hn⟩ := hy
    exact hn ⟨hok, by_contra fun hb => hαz ⟨hb, hcheck αz y hc hr⟩⟩

/-! ## The block -/

section Block

variable {G : Type} [Fintype G] [DecidableEq G] {Ω : G → Type} [∀ g, Fintype (Ω g)]

open scoped Classical in
/-- If, whatever the other groups' challenges, each group's bad challenges are a fraction
`ε g / q` of its own, the challenges where some group's are bad are at most a fraction
`Σ_g ε g / q`. -/
lemma card_exists_le (q : ℕ) (P : (g : G) → ((g : G) → Ω g) → Prop) (ε : G → ℕ)
    (h : ∀ g ω, (univ.filter fun x => P g (Function.update ω g x)).card * q ≤
      ε g * Fintype.card (Ω g)) :
    (univ.filter fun ω : (g : G) → Ω g => ∃ g, P g ω).card * q ≤
      (∑ g, ε g) * Fintype.card ((g : G) → Ω g) := by
  have hsub : (univ.filter fun ω : (g : G) → Ω g => ∃ g, P g ω) ⊆
      univ.biUnion fun g => univ.filter fun ω : (g : G) → Ω g => P g ω := by
    intro ω hω
    obtain ⟨g, hg⟩ := (mem_filter.1 hω).2
    exact mem_biUnion.2 ⟨g, mem_univ _, mem_filter.2 ⟨mem_univ _, hg⟩⟩
  refine le_trans (Nat.mul_le_mul_right _ ((card_le_card hsub).trans card_biUnion_le)) ?_
  rw [sum_mul, sum_mul]
  exact sum_le_sum fun g _ => card_slice_le (X := Ω) q (ε g) g (P g) (h g)

open LogUp

open scoped Classical in
/-- **Soundness of the block verifier.** The global leaves are the fractions
`num i / (z − compress α (msg i))`. The verifier draws `(α, z)` and `β` once, then each group
`g` its own challenges `Ω g` on its own fork. Group `g`'s prover sees `(α, z, β)`, the group's
challenges before each message and all the other groups' challenges: the forks depend only on
`(α, z, β)` and the group's index, so a prover can compute every other fork first.

* `Rows g β`: group `g`'s constraints, combined with `β`, vanish on every row of its tables; if
  some table's constraints fail on a row (`¬ RowsOK`), there is a group where few `β` hide it,
  at most `m` (`hrows`, from `Zerocheck.card_combine_zero_le`);
* `RootsTrue g αz β ω`: group `g`'s claimed global outputs, sent on its fork, are its trees'
  true roots;
* `LocalOK g`: group `g`'s local class balances (true for a group without one);
* `Acc g αz β ω`: group `g` accepts. It accepts with false roots, a failing row or an
  unbalanced local class for at most a fraction `ε g / |K|` of `Ω g`, whatever the other
  groups' challenges (`hgroup`: `Group.group_sound`);
* `Global αz β ω`: the global balance on all the groups' claimed outputs, which on the true
  roots is the LogUp check on the leaves (`hglobal`, `Gkr.passes_iff_rootsCheck` or, with
  COMMIT, `EndToEnd.global_passes`).

If the leaves do not balance, some row fails or some local class does not balance, the block is
accepted for at most a fraction `((n · L + n) + m + Σ_g ε g) / |K|` of all the challenges. -/
theorem block_sound [Fintype K] [DecidableEq K] {ι : Type} [Fintype ι] (num : ι → K)
    (msg : ι → List K) (L : ℕ) (hlen : ∀ i, (msg i).length ≤ L)
    (hpoly : ∀ i j, msg i ≠ msg j → msgPoly (msg i) ≠ msgPoly (msg j))
    (RowsOK : Prop) (Rows : G → K → Prop) (m : ℕ)
    (hrows : ¬ RowsOK → ∃ g, (univ.filter (Rows g)).card ≤ m)
    (LocalOK : G → Prop) (RootsTrue Acc : G → K × K → K → ((g : G) → Ω g) → Prop) (ε : G → ℕ)
    (hgroup : ∀ g αz β ω, (univ.filter fun x => Acc g αz β (Function.update ω g x) ∧
        ¬ (RootsTrue g αz β (Function.update ω g x) ∧ Rows g β ∧ LocalOK g)).card *
          Fintype.card K ≤ ε g * Fintype.card (Ω g))
    (Global : K × K → K → ((g : G) → Ω g) → Prop)
    (hglobal : ∀ αz β ω, Global αz β ω → (∀ g, RootsTrue g αz β ω) →
      Passes num msg αz.1 αz.2)
    (hbad : ¬ (Balanced num msg ∧ RowsOK ∧ ∀ g, LocalOK g)) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Ω g) =>
        Global c.1 c.2.1 c.2.2 ∧ ∀ g, Acc g c.1 c.2.1 c.2.2).card * Fintype.card K ≤
      ((Fintype.card ι * L + Fintype.card ι) + (m + ∑ g, ε g)) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Ω g))) := by
  -- the `β` that hide a failing row
  obtain ⟨B, hB, hBrows⟩ : ∃ B : K → Prop, (univ.filter B).card ≤ m ∧
      ∀ β, ¬ B β → ¬ RowsOK → ∃ g, ¬ Rows g β := by
    by_cases hR : RowsOK
    · exact ⟨fun _ => False, by simp, fun _ _ h => absurd hR h⟩
    · obtain ⟨g₀, hg₀⟩ := hrows hR
      exact ⟨Rows g₀, hg₀, fun β hβ _ => ⟨g₀, hβ⟩⟩
  rw [← Fintype.card_prod K ((g : G) → Ω g)]
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc))
    (card_prod_mul_le (Fintype.card K) _ (m + ∑ g, ε g)
    (fun c : (K × K) × (K × ((g : G) → Ω g)) =>
      Global c.1 c.2.1 c.2.2 ∧ ∀ g, Acc g c.1 c.2.1 c.2.2)
    (fun αz : K × K => ¬ Balanced num msg ∧ Passes num msg αz.1 αz.2) ?_ fun αz hαz => ?_)
  · -- few `(α, z)` let unbalanced leaves pass
    exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun αz h => h))
      (card_unbalanced_le num msg L hlen hpoly)
  · refine le_trans (card_prod_mul_le (Fintype.card K) m (∑ g, ε g)
      (fun x : K × ((g : G) → Ω g) => Global αz x.1 x.2 ∧ ∀ g, Acc g αz x.1 x.2) B
      (Nat.mul_le_mul_right _ hB) fun β hβ => ?_) (le_of_eq (by rw [Fintype.card_prod]))
    -- some group accepts with a false claim
    refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun ω hω => ?_))
      (card_exists_le (Fintype.card K) (fun g ω => Acc g αz β ω ∧
        ¬ (RootsTrue g αz β ω ∧ Rows g β ∧ LocalOK g)) ε fun g ω =>
          le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun x h => h)) (hgroup g αz β ω))
    obtain ⟨hgl, hacc⟩ := hω
    by_contra hall
    push Not at hall
    have hok := fun g => hall g (hacc g)
    have hR : RowsOK := by
      by_contra hR
      obtain ⟨g, hg⟩ := hBrows β hβ hR
      exact hg (hok g).2.1
    exact hαz ⟨fun hb => hbad ⟨hb, hR, fun g => (hok g).2.2⟩,
      hglobal αz β ω hgl fun g => (hok g).1⟩

end Block

end LambdaVM.Verifier.Block
