module

public import LambdaVM.Verifier.Block
public import LambdaVM.Verifier.Ladder

@[expose] public section

/-!
# A group, end to end

`Block.block_sound` takes each group's bound as a hypothesis (`hgroup`). Here it is proved for
the group verifier of `verify_opened_group` (`crypto/stark/src/multilinear_block.rs`), batched
format, from the theorems of its pieces:

* **The layout** (`Layout`), fixed by the statement and the packing (`argue_plan_packed`): each
  table's rows (`n t`), each bus pair's tree cut into `2^cut` chunks of `2^b'` slots, the chunks
  that are built (`real`; the others are padding), the bin of each pair (`bin`; `none` for a
  table with no interaction in that class: zero sides, claim `(0, 0)`), the ladder's steps in
  each bin (`L`) and the order of the bin's trees (`ord`).
* **The sides** (`Sides`): the tables' combined constraints and bus sides at the challenges.
* **The prover** (`Prover`): the outputs of each bin's trees, sent before its ladder and after the
  bins before it (`verify_ladders`); each ladder step; the group's sumcheck.

The verifier runs the bins in order (stage `j`: the ladder of bin `j`, `Ladder.lean`, then the
`s'` of its cut pairs, `Chunks.lean`), then the group's sumcheck (`Argue.lean`). `bin_sound`
bounds a bin's stage: if its outputs are not its trees' roots, the ladder accepts and the claims
it leaves combine into true leaf claims for at most a fraction `(Σ_i ((2A_i − 1) + 2i · deg_i +
lay_i) + cut) / |K|`. `rest_sound` chains the bins and the sumcheck (`Block.pipeline_sound`):
if some bin's outputs are false or a row fails, the group accepts for at most the sum of the
bins' fractions and the sumcheck's.

The local class runs its own bins on its own `(α_g, z_g)` (`verify_local`) and checks that their
outputs add up to zero; the global outputs go to the block's balance. Here a bin is local or not
by `loc`, and `Block.class_sound` adds the local class' LogUp check. The theorems hold for any
`loc` and any order of the bins, each bin's prover seeing the challenges before it. In Rust the
local bins run first, and their transcript's state goes into the group's fork before the global
ones (`own.state()` in `verify_opened_group`), so an instantiation that follows Rust numbers the
local bins first.
-/

namespace LambdaVM.Verifier.Group

open Finset Fixed Sumcheck Gkr GkrLockstep Ladder Block

variable {K : Type} [Field K]

/-! ## The layout -/

/-- A group's layout, fixed by the statement and the packing. Table `t` has `2^(n t)` rows and `k`
bus pairs; pair `i`'s tree has `cut t i` chunk bits and `b' t i` slot bits per chunk; `real t i`
are the chunks that are built; `bin t i` is the bin the pair's chunks are in (`none`: no tree);
bin `j` has `N j` trees, in the order `ord j`, and its ladder runs `L j` steps. The group's
sumcheck has `rounds` rounds. -/
structure Layout (k T : ℕ) where
  n : Fin T → ℕ
  cut : Fin T → Fin k → ℕ
  b' : Fin T → Fin k → ℕ
  real : (t : Fin T) → (i : Fin k) → Finset (Fin (cut t i) → Bool)
  bin : Fin T → Fin k → Option ℕ
  nb : ℕ
  L : ℕ → ℕ
  N : ℕ → ℕ
  ord : (j : ℕ) → Fin (N j) ≃
    { x : (t : Fin T) × (i : Fin k) × (Fin (cut t i) → Bool) //
      bin x.1 x.2.1 = some j ∧ x.2.2 ∈ real x.1 x.2.1 }
  rounds : ℕ

variable {k T : ℕ} (ly : Layout k T)

/-- The pairs in bin `j`. -/
abbrev Layout.Pairs (j : ℕ) : Type := { ti : Fin T × Fin k // ly.bin ti.1 ti.2 = some j }

/-- The challenges of bin `j`'s stage: its ladder's, then one `s'` per pair. -/
abbrev Layout.X (K : Type) (j : ℕ) : Type :=
  Ch K (ly.L j) × ((ti : ly.Pairs j) → Fin (ly.cut ti.1.1 ti.1.2) → K)

/-- The group's sides at the challenges: table `t`'s combined constraint, and pair `i`'s
numerators and denominators, one per slot, at a row point. -/
structure Sides (K : Type) (ly : Layout k T) where
  C : (t : Fin T) → (Fin (ly.n t) → K) → K
  num : (t : Fin T) → (i : Fin k) → (Fin (ly.cut t i + ly.b' t i) → Bool) →
    (Fin (ly.n t) → K) → K
  den : (t : Fin T) → (i : Fin k) → (Fin (ly.cut t i + ly.b' t i) → Bool) →
    (Fin (ly.n t) → K) → K

variable {ly} (sd : Sides K ly)

/-- Table `t` as the group's sumcheck sees it. -/
def Sides.table (t : Fin T) : Argue.Table K k :=
  ⟨ly.n t, fun i => ly.cut t i + ly.b' t i, sd.C t, sd.num t, sd.den t⟩

/-- Pair `i`'s numerators of table `t`, read with the chunk bits on top. -/
abbrev Sides.numL (t : Fin T) (i : Fin k) : (Fin (ly.cut t i + (ly.b' t i + ly.n t)) → Bool) → K :=
  reassoc (Argue.leaves (sd.num t i))

/-- Pair `i`'s denominators of table `t`, read with the chunk bits on top. -/
abbrev Sides.denL (t : Fin T) (i : Fin k) : (Fin (ly.cut t i + (ly.b' t i + ly.n t)) → Bool) → K :=
  reassoc (Argue.leaves (sd.den t i))

/-- Chunk `jj` of pair `i` of table `t`, as a tree. -/
def Sides.chunkTree (t : Fin T) (i : Fin k) (jj : Fin (ly.cut t i) → Bool) : Ladder.Tree K :=
  Tree.ofLeaves (ly.b' t i + ly.n t) (Chunks.chunk (sd.numL t i) jj) (Chunks.chunk (sd.denL t i) jj)

/-- Tree `a` of bin `j`. -/
def Sides.tree (j : ℕ) (a : Fin (ly.N j)) : Ladder.Tree K :=
  sd.chunkTree (ly.ord j a).1.1 (ly.ord j a).1.2.1 (ly.ord j a).1.2.2

lemma ofLeaves_leaves (h : ℕ) (p q : Layer K h) :
    (Tree.ofLeaves h p q).P h = p ∧ (Tree.ofLeaves h p q).Q h = q := by
  simp only [Tree.ofLeaves, layersOf_self, and_self]

/-- Every row satisfies every table's combined constraint. -/
def Sides.Rows : Prop := ∀ t, (sd.table t).RowsZero

/-! ## The prover -/

/-- What the prover sends: bin `j`'s outputs and ladder after the bins before it (`c`), and the
group's sumcheck after all the bins. -/
structure Prover (K : Type) [Field K] (sd : Sides K ly) where
  out : (j : ℕ) → Chals (ly.X K) j → Fin (ly.N j) → K × K
  ladder : (j : ℕ) → (c : Chals (ly.X K) j) → (i : ℕ) → (cl : Ch K i) →
    StepStrategy K (A (sd.tree j) i) (2 * i) (trees (sd.tree j) i).rel
  argue : Chals (ly.X K) ly.nb → (Fin ly.rounds → K) → K → Strategy K ly.rounds

variable {sd} (pr : Prover K sd)

/-- Bin `j`'s ladder accepts all its steps. -/
def Prover.ladAcc (j : ℕ) (c : Chals (ly.X K) j) (cl : Ch K (ly.L j)) : Prop :=
  AccAll (fun i cl' y => stepAccepts (trees (sd.tree j) i)
    (claims (sd.tree j) (pr.out j c) (pr.ladder j c) i cl') (pr.ladder j c i cl')
    (deg (sd.tree j) i) y) (ly.L j) cl

/-- What bin `j`'s ladder leaves. -/
def Prover.binState (j : ℕ) (c : Chals (ly.X K) j) (cl : Ch K (ly.L j)) :
    St K (ly.N j) (ly.L j) :=
  state (sd.tree j) (pr.out j c) (pr.ladder j c) (ly.L j) cl

/-- The values chunk `jj` of a pair of bin `j` was left with (`0` for a chunk not built). -/
def Prover.chunkVal (j : ℕ) (c : Chals (ly.X K) j) (cl : Ch K (ly.L j)) (ti : ly.Pairs j)
    (jj : Fin (ly.cut ti.1.1 ti.1.2) → Bool) : K × K :=
  if hr : jj ∈ ly.real ti.1.1 ti.1.2 then
    (pr.binState j c cl).leaf ((ly.ord j).symm ⟨⟨ti.1.1, ti.1.2, jj⟩, ti.2, hr⟩)
  else (0, 0)

/-- The point where the chunks of a pair of bin `j` reached their leaves. -/
def Prover.chunkPt (j : ℕ) (c : Chals (ly.X K) j) (cl : Ch K (ly.L j)) (ti : ly.Pairs j) :
    Fin (ly.b' ti.1.1 ti.1.2 + ly.n ti.1.1) → K :=
  (pr.binState j c cl).lpt _

/-- The leaf claim of a pair of bin `j`: its chunks' claims combined at its `s'`. -/
def Prover.binClaim (j : ℕ) (c : Chals (ly.X K) j) (x : ly.X K j) (ti : ly.Pairs j) :
    Claim K (ly.cut ti.1.1 ti.1.2 + ly.b' ti.1.1 ti.1.2 + ly.n ti.1.1) :=
  Block.leafClaim (ly.real ti.1.1 ti.1.2) (pr.chunkPt j c x.1 ti)
    (fun jj => (pr.chunkVal j c x.1 ti jj).1) (fun jj => (pr.chunkVal j c x.1 ti jj).2) (x.2 ti)

/-- Bin `j` leaves true leaf claims. -/
def Prover.BinGood (j : ℕ) (c : Chals (ly.X K) j) (x : ly.X K j) : Prop :=
  ∀ ti : ly.Pairs j, (pr.binClaim j c x ti).Holds (Argue.leaves (sd.num ti.1.1 ti.1.2))
    (Argue.leaves (sd.den ti.1.1 ti.1.2))

/-- Bin `j`'s outputs are not its trees' roots. -/
def Prover.Bad (j : ℕ) (c : Chals (ly.X K) j) : Prop :=
  ∃ a, pr.out j c a ≠ ((sd.tree j a).P 0 Fin.elim0, (sd.tree j a).Q 0 Fin.elim0)

/-- The claims the verifier holds after `j` bins are true: the rows, and the leaf claims of the
bins so far. -/
def Prover.Ok : (j : ℕ) → Chals (ly.X K) j → Prop
  | 0, _ => sd.Rows
  | j + 1, (c, x) => Prover.Ok j c ∧ pr.BinGood j c x

variable (sd) in
/-- The steps of bin `j`'s ladder, its batching, sumcheck and line or plane: `Σ_i ((2A_i − 1) +
2i · deg_i + lay_i)`. -/
def ladderBound (j : ℕ) : ℕ :=
  ∑ i ∈ range (ly.L j),
    ((2 * A (sd.tree j) i - 1) + (2 * i * deg (sd.tree j) i + lay (sd.tree j) i))

/-! ## A bin -/

variable (Lc : ℕ)

open scoped Classical in
/-- **A bin.** Every tree of bin `j` reaches its leaves within its `L j` steps, the chunks not
built are padding, and `Lc` bounds the chunk bits. If bin `j`'s outputs are not its trees'
roots, its ladder accepts and the claims it leaves combine into true leaf claims for at most a
fraction `(ladderBound j + Lc) / |K|` of its challenges. -/
theorem bin_sound [Fintype K] {j : ℕ}
    (hL : ∀ x : { x : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool) //
      ly.bin x.1 x.2.1 = some j ∧ x.2.2 ∈ ly.real x.1 x.2.1 },
      ly.b' x.1.1 x.1.2.1 + ly.n x.1.1 ≤ 2 * ly.L j)
    (hpad : ∀ t i, Chunks.Padded (ly.real t i) (sd.numL t i) (sd.denL t i))
    (hcut : ∀ t i, ly.cut t i ≤ Lc) (c : Chals (ly.X K) j) (hbad : pr.Bad j c) :
    (univ.filter fun x : ly.X K j => pr.ladAcc j c x.1 ∧ pr.BinGood j c x).card *
        Fintype.card K ≤ (ladderBound sd j + Lc) * Fintype.card (ly.X K j) := by
  rw [Fintype.card_prod]
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun x hx => hx))
    (card_prod_mul_le (Fintype.card K) (ladderBound sd j) Lc
      (fun x : ly.X K j => pr.ladAcc j c x.1 ∧ pr.BinGood j c x)
      (AccGood (fun i cl' y => stepAccepts (trees (sd.tree j) i)
        (claims (sd.tree j) (pr.out j c) (pr.ladder j c) i cl') (pr.ladder j c i cl')
        (deg (sd.tree j) i) y) (Good (sd.tree j) (pr.out j c) (pr.ladder j c)) (ly.L j))
      ?_ fun cl hcl => ?_)
  · -- the ladder
    exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun x hx => hx))
      (ladder_steps_sound (sd.tree j) (pr.out j c) (pr.ladder j c) hbad (ly.L j))
  · -- the chunks
    by_cases hacc : pr.ladAcc j c cl
    swap
    · rw [card_filter_none' fun s' h => hacc h.1]
      simp
    have hg : ¬ Good (sd.tree j) (pr.out j c) (pr.ladder j c) (ly.L j) cl := fun h => hcl ⟨hacc, h⟩
    -- every tree reached its leaves, so a leaf claim is false
    obtain ⟨a, hna⟩ : ∃ a, ¬ (Ladder.leafClaim (sd.tree j) (pr.out j c) (pr.ladder j c) (ly.L j)
        cl a).Holds ((sd.tree j a).P (sd.tree j a).h) ((sd.tree j a).Q (sd.tree j a).h) := by
      by_contra hall
      push Not at hall
      refine hg ⟨fun a ha => absurd ha (not_lt.2 (hL _)), fun a _ => hall a⟩
    rcases hx : ly.ord j a with ⟨⟨t, i, jj⟩, hb, hr⟩
    have ha : (ly.ord j).symm ⟨⟨t, i, jj⟩, hb, hr⟩ = a := by
      rw [← hx, Equiv.symm_apply_apply]
    let F : { x : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool) //
        ly.bin x.1 x.2.1 = some j ∧ x.2.2 ∈ ly.real x.1 x.2.1 } → Prop := fun y =>
      ¬ (⟨(pr.binState j c cl).lpt (ly.b' y.1.1 y.1.2.1 + ly.n y.1.1),
          ((pr.binState j c cl).leaf a).1, ((pr.binState j c cl).leaf a).2⟩ :
          Claim K (ly.b' y.1.1 y.1.2.1 + ly.n y.1.1)).Holds
        ((sd.chunkTree y.1.1 y.1.2.1 y.1.2.2).P (ly.b' y.1.1 y.1.2.1 + ly.n y.1.1))
        ((sd.chunkTree y.1.1 y.1.2.1 y.1.2.2).Q (ly.b' y.1.1 y.1.2.1 + ly.n y.1.1))
    have hna' : F (ly.ord j a) := hna
    rw [hx] at hna'
    simp only [F, Sides.chunkTree, ofLeaves_leaves] at hna'
    refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun s' hs' t' => ?_))
      (chunks_stage (fun ti : ly.Pairs j => ly.cut ti.1.1 ti.1.2)
        (fun ti => ly.b' ti.1.1 ti.1.2 + ly.n ti.1.1) (fun ti => ly.real ti.1.1 ti.1.2)
        (fun ti => pr.chunkPt j c cl ti) (fun ti jj => (pr.chunkVal j c cl ti jj).1)
        (fun ti jj => (pr.chunkVal j c cl ti jj).2) (fun ti => sd.numL ti.1.1 ti.1.2)
        (fun ti => sd.denL ti.1.1 ti.1.2) (fun ti => hpad _ _) Lc (fun ti => hcut _ _)
        ⟨⟨(t, i), hb⟩, jj, hr, fun h => hna' ?_⟩)
    · exact (castClaim_holds _ _ _ _).1 (hs'.2 t')
    · simp only [Chunks.chunkClaim, Prover.chunkVal, dite_eq_left_of_eq_true (eq_true hr), ha] at h
      exact h

/-! ## The bins in sequence, then the sumcheck -/

/-- The leaf claims the group's sumcheck reads after `j` bins: each pair's, from its bin's stage
(`(0, 0)` for a pair with no tree; its sides are zero). -/
def Prover.acc : (j : ℕ) → Chals (ly.X K) j → (t : Fin T) → (i : Fin k) →
    Claim K (ly.cut t i + ly.b' t i + ly.n t)
  | 0, _ => fun _ _ => ⟨fun _ => 0, 0, 0⟩
  | j + 1, (c, x) => fun t i =>
    if h : ly.bin t i = some j then pr.binClaim j c x ⟨(t, i), h⟩ else Prover.acc j c t i

/-- The bins' ladders accept, each after the ones before. -/
abbrev Prover.Step (j : ℕ) (c : Chals (ly.X K) j) (x : ly.X K j) : Prop := pr.ladAcc j c x.1

/-- The verifier accepts the group: every bin's ladder, then the group's sumcheck of degree
`d + 1` on the leaf claims the bins left. -/
def Prover.Accepts (d : ℕ) (hn : ∀ t, ly.n t ≤ ly.rounds)
    (y : Chals (ly.X K) ly.nb × Argue.Chal K ly.rounds) : Prop :=
  AccAll pr.Step ly.nb y.1 ∧
    Argue.Accepts sd.table hn (pr.acc ly.nb y.1) d (pr.argue y.1) y.2

lemma ok_of_acc (hrows : sd.Rows) : ∀ (j : ℕ) (c : Chals (ly.X K) j),
    (∀ t i j', ly.bin t i = some j' → j' < j →
      (pr.acc j c t i).Holds (Argue.leaves (sd.num t i)) (Argue.leaves (sd.den t i))) →
    pr.Ok j c
  | 0, _, _ => hrows
  | j + 1, (c, x), h => by
    refine ⟨ok_of_acc hrows j c fun t i j' hb hj => ?_, fun ti => ?_⟩
    · have hne : ly.bin t i ≠ some j := by rw [hb]; simp only [ne_eq, Option.some.injEq]; omega
      have := h t i j' hb (by omega)
      simp only [Prover.acc, dite_eq_right_of_eq_false (eq_false hne)] at this
      exact this
    · have := h ti.1.1 ti.1.2 j ti.2 (by omega)
      simp only [Prover.acc, dite_eq_left_of_eq_true (eq_true ti.2)] at this
      exact this

variable (ly) in
/-- The group's sumcheck: `N + ((2k+1)T − 1) + N · (d + 1)`, `N` its rounds. -/
def argueBound (d : ℕ) : ℕ := ly.rounds + (((2 * k + 1) * T - 1) + ly.rounds * (d + 1))

open scoped Classical in
/-- **The group after its own challenges.** If some bin's outputs are not its trees' roots or a
row of the tables breaks its combined constraint, the verifier accepts the group for at most a
fraction `(Σ_{j<nb} (ladderBound j + Lc) + argueBound d) / |K|` of the bins' challenges and the
sumcheck's. -/
theorem rest_sound [Fintype K] (d : ℕ) (hdeg : ∀ t, (sd.table t).DegreeBound d)
    (hn : ∀ t, ly.n t ≤ ly.rounds)
    (hL : ∀ j (x : { x : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool) //
      ly.bin x.1 x.2.1 = some j ∧ x.2.2 ∈ ly.real x.1 x.2.1 }),
      ly.b' x.1.1 x.1.2.1 + ly.n x.1.1 ≤ 2 * ly.L j)
    (hpad : ∀ t i, Chunks.Padded (ly.real t i) (sd.numL t i) (sd.denL t i))
    (hcut : ∀ t i, ly.cut t i ≤ Lc) :
    (univ.filter fun y : Chals (ly.X K) ly.nb × Argue.Chal K ly.rounds =>
        pr.Accepts d hn y ∧ ¬ (sd.Rows ∧ ¬ AnyBad pr.Bad ly.nb y.1)).card * Fintype.card K ≤
      ((∑ j ∈ range ly.nb, (ladderBound sd j + Lc)) + argueBound ly d) *
        (Fintype.card (Chals (ly.X K) ly.nb) * Fintype.card (Argue.Chal K ly.rounds)) := by
  have hpipe := pipeline_sound (ly.X K) (Fintype.card K) pr.Step pr.Ok pr.Bad
    (fun j => ladderBound sd j + Lc) (fun j c _ hj => by
      rcases hj with hj | hj
      · rw [card_filter_none' fun x hx => hj hx.2.1]
        simp
      · exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun x hx => ⟨hx.1, hx.2.2⟩))
          (bin_sound pr Lc (hL j) hpad hcut c hj)) ly.nb
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun y hy => hy))
    (card_prod_mul_le (Fintype.card K) _ (argueBound ly d)
      (fun y : Chals (ly.X K) ly.nb × Argue.Chal K ly.rounds =>
        pr.Accepts d hn y ∧ ¬ (sd.Rows ∧ ¬ AnyBad pr.Bad ly.nb y.1))
      (fun c => AccGood pr.Step pr.Ok ly.nb c ∧ (¬ pr.Ok 0 () ∨ AnyBad pr.Bad ly.nb c))
      (le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc)) hpipe)
      fun c hc => ?_)
  by_cases hacc : AccAll pr.Step ly.nb c
  swap
  · rw [card_filter_none' fun z hz => hacc hz.1.1]
    simp
  by_cases hok : pr.Ok ly.nb c
  · have hgood : sd.Rows ∧ ¬ AnyBad pr.Bad ly.nb c := by
      by_contra hn'
      refine hc ⟨⟨hacc, hok⟩, ?_⟩
      by_contra h'
      simp only [Prover.Ok, not_or, not_not] at h'
      exact hn' ⟨h'.1, h'.2⟩
    rw [card_filter_none' fun z hz => hz.2 hgood]
    simp
  -- a leaf claim or a row is false: the group's sumcheck catches it
  have hbad : (∃ t, ¬ (sd.table t).LeafHolds (pr.acc ly.nb c t)) ∨
      ∃ t, ¬ (sd.table t).RowsZero := by
    by_contra hall
    push Not at hall
    exact hok (ok_of_acc pr hall.2 ly.nb c fun t i _ _ _ => hall.1 t i)
  have h := Argue.sound sd.table hn (pr.acc ly.nb c) d hdeg (pr.argue c) hbad
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun z hz => hz.1.2))
    (le_of_le_of_eq h ?_)
  simp only [argueBound, Argue.Chal, Fintype.card_prod, card_point]

/-! ## The outputs -/

/-- The outputs of every bin sent in the first `j` stages. -/
def Prover.outs : (j : ℕ) → Chals (ly.X K) j → (j' : ℕ) → Fin (ly.N j') → K × K
  | 0, _ => fun _ _ => (0, 1)
  | j + 1, (c, _) => fun j' a =>
    if h : j' = j then pr.out j c (Fin.cast (congrArg ly.N h) a) else Prover.outs j c j' a

/-- The leaves of tree `a` of bin `j`: a chunk of a pair's sides. -/
abbrev Sides.leafP (j : ℕ) (a : Fin (ly.N j)) :
    (Fin (ly.b' (ly.ord j a).1.1 (ly.ord j a).1.2.1 + ly.n (ly.ord j a).1.1) → Bool) → K :=
  Chunks.chunk (sd.numL (ly.ord j a).1.1 (ly.ord j a).1.2.1) (ly.ord j a).1.2.2

/-- The denominators of tree `a` of bin `j`. -/
abbrev Sides.leafQ (j : ℕ) (a : Fin (ly.N j)) :
    (Fin (ly.b' (ly.ord j a).1.1 (ly.ord j a).1.2.1 + ly.n (ly.ord j a).1.1) → Bool) → K :=
  Chunks.chunk (sd.denL (ly.ord j a).1.1 (ly.ord j a).1.2.1) (ly.ord j a).1.2.2

lemma tree_root (j : ℕ) (a : Fin (ly.N j)) :
    ((sd.tree j a).P 0 Fin.elim0, (sd.tree j a).Q 0 Fin.elim0) =
      root _ (sd.leafP j a) (sd.leafQ j a) :=
  ofLeaves_root _ _ _

/-- With no stage's outputs false, every output sent is its tree's root. -/
lemma outs_true : ∀ (j : ℕ) (c : Chals (ly.X K) j), ¬ AnyBad pr.Bad j c →
    ∀ j' < j, ∀ a, pr.outs j c j' a = root _ (sd.leafP j' a) (sd.leafQ j' a)
  | 0, _, _, j', hj, _ => absurd hj (Nat.not_lt_zero _)
  | j + 1, (c, x), hb, j', hj, a => by
    simp only [AnyBad, not_or] at hb
    simp only [Prover.outs]
    by_cases h : j' = j
    · subst h
      rw [dite_eq_left_of_eq_true (eq_true rfl), ← tree_root]
      have := hb.2
      simp only [Prover.Bad, not_exists, not_not] at this
      exact this _
    · rw [dite_eq_right_of_eq_false (eq_false h)]
      exact outs_true j c hb.1 j' (by omega) a

/-! ## The group -/

/-- The trees of the bins of one class: local (`true`) or global (`false`). -/
abbrev Layout.Trees (loc : ℕ → Bool) (b : Bool) : Type :=
  (j : { j : Fin ly.nb // loc j = b }) × Fin (ly.N j)

/-- The heights of a class' trees. -/
abbrev Layout.height (loc : ℕ → Bool) (b : Bool) (τ : ly.Trees loc b) : ℕ :=
  ly.b' (ly.ord τ.1 τ.2).1.1 (ly.ord τ.1 τ.2).1.2.1 + ly.n (ly.ord τ.1 τ.2).1.1

/-- The outputs of a class' trees, after all the bins. -/
def Prover.classOuts (loc : ℕ → Bool) (b : Bool) (c : Chals (ly.X K) ly.nb) (τ : ly.Trees loc b) :
    K × K :=
  pr.outs ly.nb c τ.1 τ.2

/-- The verifier's check on a class' outputs: nonzero denominators, ratios adding up to `total`
(`0` for the local class). -/
def OutCheck {τ : Type} [Fintype τ] (out : τ → K × K) (total : K) : Prop :=
  (∀ t, (out t).2 ≠ 0) ∧ ∑ t, (out t).1 / (out t).2 = total

/-- Every output of a class is its tree's root. -/
def Prover.ClassTrue (loc : ℕ → Bool) (b : Bool) (c : Chals (ly.X K) ly.nb) : Prop :=
  ∀ τ : ly.Trees loc b, pr.classOuts loc b c τ = root _ (sd.leafP τ.1 τ.2) (sd.leafQ τ.1 τ.2)

lemma classTrue_of (loc : ℕ → Bool) (b : Bool) (c : Chals (ly.X K) ly.nb)
    (h : ¬ AnyBad pr.Bad ly.nb c) : pr.ClassTrue loc b c :=
  fun τ => outs_true pr ly.nb c h τ.1 τ.1.1.2 τ.2

/-- On the true roots, a class' check on its outputs is the LogUp check on its leaves, if they
sit in the class' trees (`Gkr.Placed`). -/
lemma passes_of_check [DecidableEq K] (loc : ℕ → Bool) (b : Bool) {ι : Type} [Fintype ι]
    (lnum : ι → K) (lmsg : ι → List K) (αz : K × K) (slot : ι → (τ : ly.Trees loc b) ×
      (Fin (ly.height loc b τ) → Bool))
    (hplaced : Gkr.Placed (ly.height loc b) (fun τ => sd.leafP τ.1 τ.2) (fun τ => sd.leafQ τ.1 τ.2)
      lnum (fun i => αz.2 - LogUp.compress αz.1 (lmsg i)) slot)
    (c : Chals (ly.X K) ly.nb) (hc : OutCheck (pr.classOuts loc b c) 0)
    (htrue : pr.ClassTrue loc b c) : LogUp.Passes lnum lmsg αz.1 αz.2 := by
  refine (Gkr.passes_iff_rootsCheck hplaced).2 ?_
  simp only [Gkr.RootsCheck]
  have h : ∀ τ, pr.classOuts loc b c τ = root _ (sd.leafP τ.1 τ.2) (sd.leafQ τ.1 τ.2) := htrue
  simp only [OutCheck, h] at hc
  exact hc

section Group

variable (ly) (C : K → (t : Fin T) → (Fin (ly.n t) → K) → K)
  (num den : K × K → K × K → (t : Fin T) → (i : Fin k) → (Fin (ly.cut t i + ly.b' t i) → Bool) →
    (Fin (ly.n t) → K) → K)

/-- The sides at the challenges: the constraints combined with `β`, the bus sides with the
block's `(α, z)` (the global pair) and the group's `(α_g, z_g)` (the local pair). -/
def mkSides (αz : K × K) (β : K) (αzg : K × K) : Sides K ly := ⟨C β, num αz αzg, den αz αzg⟩

/-- Every row of the group's tables satisfies its constraints combined with `β`. -/
def RowsAt (β : K) : Prop := ∀ t w, C β t (boolPoint w) = 0

/-- The group's challenges: its own `(α_g, z_g)`, the bins' and the sumcheck's. -/
abbrev Omega (K : Type) : Type := (K × K) × (Chals (ly.X K) ly.nb × Argue.Chal K ly.rounds)

variable {ly} (loc : ℕ → Bool) (pr : (αz : K × K) → (β : K) → (αzg : K × K) →
  Prover K (mkSides ly C num den αz β αzg)) (d : ℕ) (hn : ∀ t, ly.n t ≤ ly.rounds)

/-- The group accepts: the local outputs add up to zero, and every bin and the sumcheck accept. -/
def GroupAcc (αz : K × K) (β : K) (ω : Omega ly K) : Prop :=
  OutCheck ((pr αz β ω.1).classOuts loc true ω.2.1) 0 ∧ (pr αz β ω.1).Accepts d hn ω.2

/-- The group's global outputs are its global trees' roots. -/
def GlobalTrue (αz : K × K) (β : K) (ω : Omega ly K) : Prop :=
  (pr αz β ω.1).ClassTrue loc false ω.2.1

variable (ly) in
/-- The group's bound past the local class: its bins and its sumcheck. -/
def restBound (Lc : ℕ) : ℕ :=
  (∑ j ∈ range ly.nb, (ladderBound (mkSides ly C num den 0 0 0) j + Lc)) + argueBound ly d

open scoped Classical in
/-- **Soundness of a group.** The local leaves `lnum i / (z_g − compress α_g (lmsg i))` sit in
the local trees (`hplaced`), the tables have degree at most `d`, every tree reaches its leaves
within its bin's steps, the chunks not built are padding and `Lc` bounds the chunk bits. Then,
for any `(α, z, β)`, the group accepts with false global outputs, a failing row or an unbalanced
local class for at most a fraction `((n · Lm + n) + restBound) / |K|` of its challenges, `n` the
number of local leaves: `Block.block_sound`'s `hgroup`. -/
theorem group_sound [Fintype K] [DecidableEq K]
    (hdeg : ∀ αz β αzg t, ((mkSides ly C num den αz β αzg).table t).DegreeBound d)
    (hL : ∀ j (x : { x : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool) //
      ly.bin x.1 x.2.1 = some j ∧ x.2.2 ∈ ly.real x.1 x.2.1 }),
      ly.b' x.1.1 x.1.2.1 + ly.n x.1.1 ≤ 2 * ly.L j)
    (hpad : ∀ αz β αzg t i, Chunks.Padded (ly.real t i) ((mkSides ly C num den αz β αzg).numL t i)
      ((mkSides ly C num den αz β αzg).denL t i))
    (Lc : ℕ) (hcut : ∀ t i, ly.cut t i ≤ Lc)
    {ι : Type} [Fintype ι] (lnum : ι → K) (lmsg : ι → List K) (Lm : ℕ)
    (hlen : ∀ i, (lmsg i).length ≤ Lm)
    (hpoly : ∀ i j, lmsg i ≠ lmsg j → LogUp.msgPoly (lmsg i) ≠ LogUp.msgPoly (lmsg j))
    (lslot : ι → (τ : ly.Trees loc true) × (Fin (ly.height loc true τ) → Bool))
    (hplaced : ∀ αz β αzg, Gkr.Placed (ly.height loc true)
      (fun τ => (mkSides ly C num den αz β αzg).leafP τ.1 τ.2)
      (fun τ => (mkSides ly C num den αz β αzg).leafQ τ.1 τ.2) lnum
      (fun i => αzg.2 - LogUp.compress αzg.1 (lmsg i)) lslot)
    (αz : K × K) (β : K) :
    (univ.filter fun ω : Omega ly K => GroupAcc C num den loc pr d hn αz β ω ∧
        ¬ (GlobalTrue C num den loc pr αz β ω ∧ RowsAt ly C β ∧ LogUp.Balanced lnum lmsg)).card *
        Fintype.card K ≤
      ((Fintype.card ι * Lm + Fintype.card ι) + restBound ly C num den d Lc) *
        Fintype.card (Omega ly K) := by
  have h := class_sound lnum lmsg Lm hlen hpoly
    (Y := Chals (ly.X K) ly.nb × Argue.Chal K ly.rounds)
    (fun αzg y => OutCheck ((pr αz β αzg).classOuts loc true y.1) 0)
    (fun αzg y => (pr αz β αzg).ClassTrue loc true y.1)
    (fun αzg y => (pr αz β αzg).ClassTrue loc false y.1 ∧ RowsAt ly C β)
    (fun αzg y => (pr αz β αzg).Accepts d hn y) (restBound ly C num den d Lc)
    (fun αzg y hc ht => passes_of_check (pr αz β αzg) loc true lnum lmsg αzg lslot
      (hplaced αz β αzg) y.1 hc ht)
    (fun αzg => by
      refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun y hy => ⟨hy.1, ?_⟩))
        (le_of_le_of_eq (rest_sound (pr αz β αzg) Lc d (hdeg αz β αzg) hn hL (hpad αz β αzg)
          hcut) (by rw [Fintype.card_prod (Chals (ly.X K) ly.nb) (Argue.Chal K ly.rounds)]; rfl))
      rintro ⟨hrows, hb⟩
      exact hy.2 ⟨classTrue_of _ loc true y.1 hb, classTrue_of _ loc false y.1 hb, hrows⟩)
  rw [show Fintype.card (Omega ly K) = Fintype.card (K × K) *
    Fintype.card (Chals (ly.X K) ly.nb × Argue.Chal K ly.rounds) from Fintype.card_prod _ _]
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun ω hω => ?_)) h
  exact ⟨hω.1.1, hω.1.2, fun h' => hω.2 ⟨h'.1.1, h'.1.2, h'.2⟩⟩

end Group

end LambdaVM.Verifier.Group
