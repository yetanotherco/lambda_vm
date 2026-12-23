module

public import LambdaVM.Verifier.BlockWitness
public import LambdaVM.Verifier.Slots
public import LambdaVM.Verifier.CommitWitness

@[expose] public section

/-!
# The block verifier on a Clean witness, end to end

`BlockWitness.witness_block_sound` takes two hypotheses about the groups: each group's bound
(`hgroup`) and the global check on the true roots (`hglobal`). Here both are proved for the
group verifier of `Group.lean`, so the bound below has no hypothesis on the verifier's steps:
only on what the prover's data are and on the layout, besides WHIR and Fiat-Shamir.

* The groups' tables are Rust's (`comp g t`, `rows g t`), and their combined constraint is
  `Zerocheck.combine` of the component's constraints on the trace (`consC`).
* Group `g`'s prover (`pr g`) sees `(α, z, β)`, the other groups' challenges and its own
  challenges before each message: Rust's forks depend only on `(α, z, β)` and the group's
  index, so a prover can compute every other group's fork first (`prAt`).
* The global class `classNum witness cls none` starts with the verifier's pushes of the
  published bytes (`CommitWitness.Publishes`, `hcls`); the rest of it, the tables' global leaves
  (`TableG`), sits in the global trees of all the groups (`hgplaced`), each group's local leaves
  in its local trees (`hlplaced`).
* The global check is on every group's global outputs, sent on the group's fork
  (`globalOuts`): nonzero denominators and ratios adding up to `owed`, what the tables owe
  COMMIT (`OutputCheck`, Rust's `compute_commit_bus_offset`; zero with no output).
  `global_passes`: on the true roots, that check is the LogUp check on the global class.

`block_e2e`: **if the witness does not satisfy `witness.Constraints` and `witness.Balanced
Balance.logUp`, the block verifier accepts for at most a fraction
`((n · L + n) + m + Σ_g ((n_g · L + n_g) + restBound_g)) / |K|` of its challenges**, `n` the
global leaves, `n_g` group `g`'s local ones, `restBound_g` its bins' and sumcheck's bound.

`spec_e2e` takes it to Clean's statement, with the fixed-column check:

* the witness's interactions sit at distinct leaves, so there are at most `leafCount` of them,
  the leaves of Rust's trees and the verifier's pushes (`length_le_leafCount`); fewer than
  `p / N` is Clean's `InteractionsFit` for `logUpUpTo N` (`interactionsFit_of_length`; for
  Goldilocks, `goldilocks_leafCount`). `Statement.lean` and `Chips.lean` get it from Clean's
  heights instead (`Chips.eqLookup_fitsUpTo`), which are not Rust's (one Clean table per
  component, several Rust tables per chip), so they are not used here;
* the prover commits the tables' fixed columns (`committed`); if they are not the verifier's
  (`own`), the check at the group sumcheck's point (`FixedCheck`, Rust's `check_preprocessed`)
  passes for few challenges (`card_fixed_le`), and if they are, `block_e2e` applies.

So for an ensemble sound for `logUpUpTo N` (`Ensemble.Soundness`), **if the public input fails
the ensemble's `Spec`, the block verifier accepts for at most that fraction plus
`Σ_g rounds_g / |K|`** (`not_valid_of_not_spec`).

What is left as hypotheses, besides WHIR and Fiat-Shamir, is what the data are. When the fixed
columns are the verifier's, the sides the verifier reads are the interactions of a Clean
witness, each at its own slot of the tables, with `0 / 1` on the other slots (`Slotted`, from
which `Slotted.lplaced`, `Slotted.gplaced` and `Slotted.padded` give `block_e2e`'s
`Gkr.Placed` and `Chunks.Padded`, whatever the bins' order, `Slots.lean`), and the Rust tables'
rows cover it (`Covers`): that the prover's data are some Clean witness is a hypothesis, the
correspondence with the Rust code that `lean_diff` tests. Then the tables' degree, every tree
reaching its leaves within its bin's steps, and the verifier publishing `out` (`Publishes`). The
ensemble owes the rest: it is sound for `logUpUpTo N` (`hsound`) and its heights, Clean's, not
Rust's, meet its `Assumptions` (`hassm`); it has no Clean lookups (`hlookups`); its bus ids are
distinct (`hbus`); messages fit in `L` (`hL`) and constraints per table in `m` (`hm`). A
table with no interaction of a class keeps that class's rules with zero sides (`real = univ`),
which Rust omits; both add nothing to the sumcheck.
-/

open LambdaVM.Verifier.Group LambdaVM.Verifier.BlockWitness

namespace LambdaVM.Verifier.EndToEnd

open Finset Fixed Sumcheck LogUp Air.Flat Zerocheck

section Counting

open FrontLoaded

open scoped Classical in
/-- A bad set on the second coordinate is as small a fraction of the product. -/
lemma card_snd_le {α β : Type} [Fintype α] [Fintype β] (q a : ℕ) (B : β → Prop)
    (h : (univ.filter B).card * q ≤ a * Fintype.card β) :
    (univ.filter fun x : α × β => B x.2).card * q ≤ a * Fintype.card (α × β) := by
  have h' := card_prod_mul_le q 0 a (fun x : α × β => B x.2) (fun _ => False) (by simp)
    fun _ _ => le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun _ h => h)) h
  rw [Fintype.card_prod]
  simpa using h'

open scoped Classical in
/-- A bad set of points of `n` variables is as small a fraction of the points of `N ≥ n`
variables whose prefix is in it. -/
lemma card_prefix_le {K : Type} [Fintype K] {n N : ℕ} (hle : n ≤ N) (q a : ℕ)
    (B : (Fin n → K) → Prop)
    (h : (univ.filter B).card * q ≤ a * Fintype.card K ^ n) :
    (univ.filter fun r : Fin N → K => B (prefixPt hle r)).card * q ≤ a * Fintype.card K ^ N := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hle
  have hcard : (univ.filter fun r : Fin (n + m) → K => B (prefixPt hle r)).card =
      (univ.filter fun uv : (Fin m → K) × (Fin n → K) => B uv.2).card := by
    rw [card_filter, card_filter, ← ((Equiv.prodComm _ _).trans (Fin.appendEquiv n m)).sum_comp]
    refine sum_congr rfl fun uv _ => ?_
    have : prefixPt hle (Fin.appendEquiv n m (uv.2, uv.1)) = uv.2 := by
      funext i
      simp only [prefixPt, Fin.appendEquiv_apply]
      rw [show Fin.castLE hle i = Fin.castAdd m i from rfl, Fin.append_left]
    simp only [Equiv.trans_apply, Equiv.prodComm_apply, Prod.swap]
    simp only [this]
  rw [hcard]
  refine (card_snd_le q a B (by rwa [card_point])).trans (le_of_eq ?_)
  rw [Fintype.card_prod, card_point, card_point, pow_add, mul_comm (Fintype.card K ^ m)]

end Counting

section Output

variable {K : Type} [Field K] {F : Type} [FiniteField F] [Algebra F K] [ComputableRingChar F]
  {PublicIO : TypeMap} [ProvableType PublicIO] {ens : Ensemble F PublicIO} {G : Type}

/-- The global leaves past the verifier's: the global class without its first `mo`
interactions, which are the verifier's pushes of the published bytes. -/
abbrev TableG (witness : EnsembleWitness ens) (cls : Fin witness.interactions.length → Option G)
    (mo : ℕ) : Type :=
  { i : { k // cls k = none } // ¬ i.1.1 < mo }

omit [ComputableRingChar F] in
lemma getElem_push {witness : EnsembleWitness ens} {ch : RawChannel F} {h : ch.arity = 2}
    {s mo : ℕ} {out : Fin mo → F} (hpub : CommitWitness.Publishes witness ch h s out)
    (k : Fin witness.interactions.length) (hk : k.1 < mo) :
    witness.interactions[k] = CommitWitness.push ch h (s + k.1) (out ⟨k.1, hk⟩) := by
  have hl : k.1 < (List.ofFn fun j : Fin mo => CommitWitness.push ch h (s + j) (out j)).length := by
    simpa using hk
  change witness.interactions[k.1] = _
  rw [List.getElem_of_eq (CommitWitness.interactions_eq hpub), List.getElem_append_left hl,
    List.getElem_ofFn]

/-- **The global check with COMMIT.** The verifier's pushes of the published bytes `out` are
the first `mo` global leaves, and the tables' global leaves sit in the global trees. Then Rust's
check, "`owed` is defined and the roots add up to it", is the LogUp check on the global class. -/
theorem global_passes [DecidableEq K] (busId : String → F) {witness : EnsembleWitness ens}
    {cls : Fin witness.interactions.length → Option G} {ch : RawChannel F} {h : ch.arity = 2}
    {s mo : ℕ} {out : Fin mo → F} (hbusC : busId ch.name = 21)
    (hpub : CommitWitness.Publishes witness ch h s out)
    (hcls : ∀ k : Fin witness.interactions.length, k.1 < mo → cls k = none)
    {T : Type} [Fintype T] {nv : T → ℕ} {p q : (t : T) → (Fin (nv t) → Bool) → K} {α z : K}
    {slot : TableG witness cls mo → (t : T) × (Fin (nv t) → Bool)}
    (hplaced : Gkr.Placed nv p q (fun i => classNum witness cls none i.1)
      (fun i => z - compress α (classMsg busId witness cls none i.1)) slot)
    (hc : (∀ j : Fin mo, z ≠ compress α (Commit.msg (s + j) (algebraMap F K (out j)))) ∧
      Gkr.RootsCheck nv p q (Commit.owed s α z fun j => algebraMap F K (out j))) :
    Passes (classNum witness cls none) (classMsg busId witness cls none) α z := by
  obtain ⟨hout, hroots, hsum⟩ := hc
  have hden := hplaced.root_ne_zero_iff.1 hroots
  rw [hplaced.sum_roots hden] at hsum
  -- the verifier's leaves, `j ↦ ` the global leaf at index `j`
  have hlen : ∀ j : Fin mo, j.1 < witness.interactions.length := fun j => by
    rw [CommitWitness.interactions_eq hpub]
    simp
    omega
  let e : Fin mo ≃ { i : { k // cls k = none } // i.1.1 < mo } :=
    { toFun := fun j => ⟨⟨⟨j, hlen j⟩, hcls _ j.2⟩, j.2⟩
      invFun := fun i => ⟨i.1.1.1, i.2⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  have hnum : ∀ j : Fin mo, classNum (K := K) witness cls none (e j).1 = -1 := fun j => by
    simp only [classNum, witnessNum, e, Equiv.coe_fn_mk, getElem_push hpub ⟨j, hlen j⟩ j.2]
    exact CommitWitness.leafNum_push ch h _ _
  have hmsg : ∀ j : Fin mo, classMsg (K := K) busId witness cls none (e j).1 =
      Commit.msg (s + j) (algebraMap F K (out j)) := fun j => by
    simp only [classMsg, witnessMsg, e, Equiv.coe_fn_mk, getElem_push hpub ⟨j, hlen j⟩ j.2]
    exact CommitWitness.leafMsg_push busId ch h hbusC _ _
  refine ⟨fun i => ?_, ?_⟩
  · by_cases hi : i.1.1 < mo
    · have := hout ⟨i.1.1, hi⟩
      rwa [← hmsg ⟨i.1.1, hi⟩] at this
    · exact sub_ne_zero.1 (hden ⟨i, hi⟩)
  · rw [← Fintype.sum_subtype_add_sum_subtype (fun i : { k // cls k = none } => i.1.1 < mo),
      hsum, ← Fintype.sum_equiv e (fun j => classNum (K := K) witness cls none (e j).1 /
        (z - compress α (classMsg busId witness cls none (e j).1))) _ (fun _ => rfl)]
    simp only [hnum, hmsg, Commit.owed, neg_div, sum_neg_distrib, neg_add_cancel]

end Output

variable {K : Type} [Field K] {F : Type} [FiniteField F] [Algebra F K] [ComputableRingChar F]
  {PublicIO : TypeMap} [ProvableType PublicIO] {ens : Ensemble F PublicIO}
  {G : Type} [Fintype G] [DecidableEq G] {k T : G → ℕ} (ly : (g : G) → Layout (k g) (T g))
  (loc : G → ℕ → Bool) (comp : (g : G) → Fin (T g) → Component F)
  (rows : (g : G) → (t : Fin (T g)) → (Fin ((ly g).n t) → Bool) → Array F)
  (num den : (g : G) → K × K → K × K → (t : Fin (T g)) → (i : Fin (k g)) →
    (Fin ((ly g).cut t i + (ly g).b' t i) → Bool) → (Fin ((ly g).n t) → K) → K)

/-- Group `g`'s combined constraints: the component's, on the trace, with `β`. -/
def consC (g : G) : K → (t : Fin (T g)) → (Fin ((ly g).n t) → K) → K :=
  fun β t => combine (compConstraints (rows g t) (comp g t)) β

/-- The challenges of the groups other than `g`. -/
abbrev Others (g : G) : Type := (h : { h : G // h ≠ g }) → Omega (ly h.1) K

/-- The other groups' part of the block's group challenges. -/
def others (ω : (g : G) → Omega (ly g) K) (g : G) : Others (K := K) ly g := fun h => ω h.1

omit [Field K] [Fintype G] in
lemma others_update (ω : (g : G) → Omega (ly g) K) (g : G) (x : Omega (ly g) K) :
    others ly (Function.update ω g x) g = others ly ω g :=
  funext fun h => Function.update_of_ne h.2 _ _

-- Group `g`'s prover sees `(α, z, β)`, the other groups' challenges (it can compute their
-- forks, which depend only on `(α, z, β)` and their index) and its own challenges before each
-- message.
variable (pr : (g : G) → (αz : K × K) → (β : K) → Others ly g → (αzg : K × K) →
  Prover K (mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg))

/-- Group `g`'s prover once the other groups' challenges are those of `ω`. -/
def prAt (ω : (g : G) → Omega (ly g) K) (g : G) (αz : K × K) (β : K) (αzg : K × K) :
    Prover K (mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg) :=
  pr g αz β (others ly ω g) αzg

omit [Fintype G] [ComputableRingChar F] in
lemma prAt_update (ω : (g : G) → Omega (ly g) K) (g : G) (x : Omega (ly g) K) :
    prAt ly comp rows num den pr (Function.update ω g x) g = prAt ly comp rows num den pr ω g := by
  unfold prAt
  rw [others_update]

/-- The global trees of all the groups. -/
abbrev GTree : Type := (g : G) × (ly g).Trees (loc g) false

/-- Every group's global outputs, each sent on its group's fork. -/
def globalOuts (αz : K × K) (β : K) (ω : (g : G) → Omega (ly g) K) (x : GTree ly loc) : K × K :=
  (prAt ly comp rows num den pr ω x.1 αz β (ω x.1).1).classOuts (loc x.1) false (ω x.1).2.1 x.2

/-- Rust's global check with the public output `out` (`compute_commit_bus_offset`): the
denominators of the verifier's messages are nonzero, and the global outputs' ratios add up to
`owed`, what the tables owe COMMIT. With no output (`mo = 0`), `owed` is zero. -/
def OutputCheck {mo : ℕ} (s : ℕ) (out : Fin mo → F) (αz : K × K) (β : K)
    (ω : (g : G) → Omega (ly g) K) : Prop :=
  (∀ j : Fin mo, αz.2 ≠ compress αz.1 (Commit.msg (s + j) (algebraMap F K (out j)))) ∧
    Group.OutCheck (globalOuts ly loc comp rows num den pr αz β ω)
      (Commit.owed s αz.1 αz.2 fun j => algebraMap F K (out j))

/-- The leaves of all the trees, global and local, and the verifier's `mo` pushes: every
interaction of the witness is one of them. -/
def leafCount (mo : ℕ) : ℕ :=
  mo + Fintype.card ((x : GTree ly loc) × (Fin ((ly x.1).height (loc x.1) false x.2) → Bool)) +
    ∑ g, Fintype.card
      ((τ : (ly g).Trees (loc g) true) × (Fin ((ly g).height (loc g) true τ) → Bool))

omit [Field K] [Algebra F K] [ComputableRingChar F] in
/-- **The trees bound the interactions.** If the first `mo` interactions are global, the rest of
the global class sits at distinct leaves of the global trees and each local class at distinct
leaves of its group's local trees, the witness has at most `leafCount` interactions. -/
lemma length_le_leafCount (witness : EnsembleWitness ens)
    (cls : Fin witness.interactions.length → Option G) (mo : ℕ)
    (gslot : TableG witness cls mo →
      (x : GTree ly loc) × (Fin ((ly x.1).height (loc x.1) false x.2) → Bool))
    (hg : Function.Injective gslot)
    (lslot : (g : G) → { k // cls k = some g } →
      (τ : (ly g).Trees (loc g) true) × (Fin ((ly g).height (loc g) true τ) → Bool))
    (hl : ∀ g, Function.Injective (lslot g)) :
    witness.interactions.length ≤ leafCount ly loc mo := by
  classical
  -- the interactions, class by class
  have hcls : witness.interactions.length =
      Fintype.card { k // cls k = none } + ∑ g, Fintype.card { k // cls k = some g } := by
    have h := Fintype.card_congr (Equiv.sigmaFiberEquiv cls)
    rw [Fintype.card_sigma, Fintype.sum_option, Fintype.card_fin] at h
    exact h.symm
  -- the global class: the pushes, then the tables' leaves
  have hnone : Fintype.card { k // cls k = none } ≤ mo + Fintype.card (TableG witness cls mo) := by
    rw [← Fintype.card_congr (Equiv.sumCompl fun i : { k // cls k = none } => i.1.1 < mo),
      Fintype.card_sum]
    refine Nat.add_le_add_right ?_ _
    exact le_of_le_of_eq (Fintype.card_le_of_injective (fun i => (⟨i.1.1.1, i.2⟩ : Fin mo))
      fun i j h => Subtype.ext (Subtype.ext (Fin.ext (by simpa using congrArg Fin.val h))))
      (Fintype.card_fin mo)
  rw [hcls, leafCount]
  exact Nat.add_le_add (hnone.trans (Nat.add_le_add_left (Fintype.card_le_of_injective _ hg) _))
    (sum_le_sum fun g _ => Fintype.card_le_of_injective _ (hl g))

/-! ## The slots -/

section Slotted

open Slots

/-- A global tree leaf, as a slot of its group. -/
def gleaf (σ : (x : GTree ly loc) × (Fin ((ly x.1).height (loc x.1) false x.2) → Bool)) :
    (g : G) × Slot (ly g) :=
  ⟨σ.1.1, leafSlot (ly σ.1.1) (loc σ.1.1) false ⟨σ.1.2, σ.2⟩⟩

omit [Fintype G] [DecidableEq G] in
lemma exists_gleaf (S : (g : G) × Slot (ly g)) (hS : InTree (ly S.1) (loc S.1) false S.2) :
    ∃ σ, gleaf ly loc σ = S := by
  obtain ⟨g, s⟩ := S
  obtain ⟨⟨τ, y⟩, h⟩ := exists_leafSlot (ly g) (loc g) false s hS
  exact ⟨⟨⟨g, τ⟩, y⟩, by rw [gleaf]; exact congrArg (Sigma.mk g) h⟩

omit [Fintype G] [DecidableEq G] in
lemma gleaf_injective : Function.Injective (gleaf ly loc) := by
  rintro ⟨⟨g, τ⟩, y⟩ ⟨⟨g', τ'⟩, y'⟩ h
  obtain ⟨rfl, h⟩ := Sigma.mk.inj_iff.1 h
  have h' := leafSlot_injective (ly g) (loc g) false (eq_of_heq h)
  obtain ⟨rfl, h'⟩ := Sigma.mk.inj_iff.1 h'
  obtain rfl := eq_of_heq h'
  rfl

variable (busId : String → F) (witness : EnsembleWitness ens)
  (cls : Fin witness.interactions.length → Option G) (mo : ℕ)

/-- **Where the interactions sit, on the tables.** Each group's local interaction has its own
slot in a local tree of the group (`lsl`), each table global interaction its own slot in a
global tree of some group (`gsl`); the sides hold the interaction's fraction at its slot, with
the class' challenges, and `0 / 1` at every other slot that is in a tree or in a chunk not built
(`Slots.Padding`). Nothing here depends on the bins' order: `lplaced`, `gplaced` and `padded`
derive what `block_e2e` asks of the trees. -/
structure Slotted where
  lsl : (g : G) → { k // cls k = some g } → Slot (ly g)
  gsl : TableG witness cls mo → (g : G) × Slot (ly g)
  lsl_inj : ∀ g, Function.Injective (lsl g)
  gsl_inj : Function.Injective gsl
  lsl_in : ∀ g k, InTree (ly g) (loc g) true (lsl g k)
  gsl_in : ∀ k, InTree (ly (gsl k).1) (loc (gsl k).1) false (gsl k).2
  lval : ∀ g αz αzg k, val (ly g) (num g αz αzg) (lsl g k) = classNum witness cls (some g) k ∧
    val (ly g) (den g αz αzg) (lsl g k) =
      αzg.2 - compress αzg.1 (classMsg busId witness cls (some g) k)
  gval : ∀ αz αzg k,
    val (ly (gsl k).1) (num (gsl k).1 αz αzg) (gsl k).2 = classNum witness cls none k.1 ∧
      val (ly (gsl k).1) (den (gsl k).1 αz αzg) (gsl k).2 =
        αz.2 - compress αz.1 (classMsg busId witness cls none k.1)
  pad : ∀ g αz αzg s, Padding (ly g) s → (∀ k, lsl g k ≠ s) → (∀ k, gsl k ≠ ⟨g, s⟩) →
    val (ly g) (num g αz αzg) s = 0 ∧ val (ly g) (den g αz αzg) s = 1

variable {ly loc num den busId witness cls mo} (sl : Slotted ly loc num den busId witness cls mo)

/-- The tree leaf of each local interaction. -/
noncomputable def Slotted.lslot (g : G) :
    { k // cls k = some g } → (τ : (ly g).Trees (loc g) true) ×
      (Fin ((ly g).height (loc g) true τ) → Bool) :=
  pull (leafSlot (ly g) (loc g) true) (InTree (ly g) (loc g) true)
    (exists_leafSlot (ly g) (loc g) true) (sl.lsl g) (sl.lsl_in g)

/-- The tree leaf of each table global interaction. -/
noncomputable def Slotted.gslot :
    TableG witness cls mo →
      (x : GTree ly loc) × (Fin ((ly x.1).height (loc x.1) false x.2) → Bool) :=
  pull (gleaf ly loc) (fun S => InTree (ly S.1) (loc S.1) false S.2) (exists_gleaf ly loc) sl.gsl
    sl.gsl_in

omit [Fintype G] [DecidableEq G] in
/-- The local trees hold the local interactions. -/
lemma Slotted.lplaced (g : G) (αz : K × K) (β : K) (αzg : K × K) :
    Gkr.Placed ((ly g).height (loc g) true)
      (fun τ => (mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).leafP τ.1 τ.2)
      (fun τ => (mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).leafQ τ.1 τ.2)
      (classNum witness cls (some g))
      (fun i => αzg.2 - compress αzg.1 (classMsg busId witness cls (some g) i)) (sl.lslot g) :=
  placed_pull _ _ _ (leafSlot_injective (ly g) (loc g) true) (leafSlot_inTree (ly g) (loc g) true)
    (val (ly g) (num g αz αzg)) (val (ly g) (den g αz αzg)) (fun _ => rfl) (fun _ => rfl) _ _
    (sl.lsl g) (sl.lsl_inj g) (sl.lsl_in g) (fun k => (sl.lval g αz αzg k).1)
    (fun k => (sl.lval g αz αzg k).2) fun s hs hk => by
      refine sl.pad g αz αzg s ?_ hk fun k hk' => ?_
      · obtain ⟨j, hj, hb, -, -⟩ := hs
        exact Or.inr ⟨j, hj, hb⟩
      · have h := sl.gsl_in k
        rw [hk'] at h
        exact inTree_disjoint _ hs h

omit [Fintype G] [DecidableEq G] in
/-- The global trees hold the table global interactions. -/
lemma Slotted.gplaced (αz : K × K) (β : K) (αzg : G → K × K) :
    Gkr.Placed (fun x : GTree ly loc => (ly x.1).height (loc x.1) false x.2)
      (fun x => (mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (αzg x.1)).leafP x.2.1 x.2.2)
      (fun x => (mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (αzg x.1)).leafQ x.2.1 x.2.2)
      (fun i => classNum witness cls none i.1)
      (fun i => αz.2 - compress αz.1 (classMsg busId witness cls none i.1)) sl.gslot :=
  placed_pull _ _ _ (gleaf_injective ly loc)
    (fun σ => leafSlot_inTree (ly σ.1.1) (loc σ.1.1) false ⟨σ.1.2, σ.2⟩)
    (fun S => val (ly S.1) (num S.1 αz (αzg S.1)) S.2)
    (fun S => val (ly S.1) (den S.1 αz (αzg S.1)) S.2) (fun _ => rfl) (fun _ => rfl) _ _ sl.gsl
    sl.gsl_inj sl.gsl_in (fun k => (sl.gval αz _ k).1) (fun k => (sl.gval αz _ k).2)
    fun S hS hk => by
      obtain ⟨g, s⟩ := S
      refine sl.pad g αz (αzg g) s ?_ (fun k hk' => ?_) hk
      · obtain ⟨j, hj, hb, -, -⟩ := hS
        exact Or.inr ⟨j, hj, hb⟩
      · have h := sl.lsl_in g k
        rw [hk'] at h
        exact inTree_disjoint _ h hS

omit [Fintype G] [DecidableEq G] in
include sl in
/-- The chunks not built are padding. -/
lemma Slotted.padded (g : G) (αz : K × K) (β : K) (αzg : K × K) (t : Fin (T g)) (i : Fin (k g)) :
    Chunks.Padded ((ly g).real t i)
      ((mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).numL t i)
      ((mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).denL t i) := by
  intro jj hjj y
  have hc := chunkOf_slotOf (ly g) ⟨t, i, jj⟩ y
  refine sl.pad g αz αzg _ (Or.inl (by rw [hc]; exact hjj)) (fun k hk => ?_) fun k hk => ?_
  · obtain ⟨-, -, -, -, h⟩ := sl.lsl_in g k
    rw [hk, hc] at h
    exact hjj h
  · have h := sl.gsl_in k
    rw [hk] at h
    obtain ⟨-, -, -, -, h⟩ := h
    rw [hc] at h
    exact hjj h

end Slotted

/-! ## The fixed columns -/

section Fixed

open FrontLoaded

variable {nf : (g : G) → Fin (T g) → ℕ}
  (committed own : (g : G) → (t : Fin (T g)) → Fin (nf g t) → (Fin ((ly g).n t) → Bool) → F)
  (hn : ∀ g t, (ly g).n t ≤ (ly g).rounds)

/-- Rust's check of the fixed columns (`check_preprocessed` in
`crypto/stark/src/multilinear_table.rs`): in every group, every table's committed fixed columns
agree with the verifier's own at the table's prefix of the group sumcheck's point `r`. The
columns are those Rust compares at `r`: the prepared ones (DECODE, the selected PAGE_W
columns), which it skips (`settled_out_of_band`) and checks by their Merkle roots, are not
modelled (`Fixed.lean`). -/
def FixedCheck (ω : (g : G) → Omega (ly g) K) : Prop :=
  ∀ g t j, Fixed.mle ((ly g).n t) (fun x => algebraMap F K (committed g t j x))
      (prefixPt (hn g t) (ω g).2.2.2.2) =
    Fixed.mle ((ly g).n t) (fun x => algebraMap F K (own g t j x)) (prefixPt (hn g t) (ω g).2.2.2.2)

omit [ComputableRingChar F] in
open scoped Classical in
/-- **Wrong fixed columns are caught.** If some committed fixed column is not the verifier's,
the fixed-column check passes for at most a fraction `Σ_g rounds_g / |K|` of the challenges. -/
lemma card_fixed_le [Fintype K] (hne : committed ≠ own) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Omega (ly g) K) =>
        FixedCheck ly committed own hn c.2.2).card * Fintype.card K ≤
      (∑ g, (ly g).rounds) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Omega (ly g) K))) := by
  obtain ⟨g₀, t₀, hne₀⟩ : ∃ g t, committed g t ≠ own g t := by
    by_contra h
    push Not at h
    exact hne (funext fun g => funext (h g))
  let P : (Fin ((ly g₀).n t₀) → K) → Prop := fun x => ∀ j,
    Fixed.mle _ (fun y => algebraMap F K (committed g₀ t₀ j y)) x =
      Fixed.mle _ (fun y => algebraMap F K (own g₀ t₀ j y)) x
  have hr := card_prefix_le (hn g₀ t₀) (Fintype.card K) _ P
    (le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun x h => h))
      (Fixed.fixed_columns_sound _ _ _ _ hne₀))
  rw [← card_point] at hr
  have hω := card_snd_le (α := K × K) _ _ _
    (card_snd_le (α := Gkr.Chals ((ly g₀).X K) (ly g₀).nb) _ _ _
      (card_snd_le (α := Fin (ly g₀).rounds → K) _ _ _ (card_snd_le (α := K) _ _ _ hr)))
  have hΩ := card_snd_le (α := K × K) _ _ _ (card_snd_le (α := K) _ _ _
    (Block.card_coord_le (X := fun g => Omega (ly g) K) _ _ g₀ _ hω))
  rw [Fintype.card_prod (K × K) (K × ((g : G) → Omega (ly g) K)),
    Fintype.card_prod K ((g : G) → Omega (ly g) K)] at hΩ
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => ?_))
    (hΩ.trans (Nat.mul_le_mul_right _ ((hn g₀ t₀).trans
      (single_le_sum (fun g _ => Nat.zero_le ((ly g).rounds)) (mem_univ g₀)))))
  exact fun j => hc g₀ t₀ j

end Fixed

open scoped Classical in
/-- **The block verifier, end to end.** The interactions of the witness are split into the
global class and the groups' local classes (`cls`), every channel has its own bus ID and arity
below `L`, no component uses Clean's lookups, and the groups' Rust tables cover the witness by
row and by component with at most `m` constraints each. Each group runs the verifier of
`Group.lean`: its tables have degree at most `d g`, every tree reaches its leaves within its
bin's steps, the chunks not built are padding, `Lc g` bounds the chunk bits; its local leaves
sit in its local trees; the ensemble's verifier pushes the published bytes `out` on COMMIT,
those are the first global leaves, and the rest sit in the groups' global trees. The global
check is against `owed` (`OutputCheck`). Then if the witness does not satisfy
`witness.Constraints` and `witness.Balanced Balance.logUp`, the block verifier accepts for at
most a fraction `((n · L + n) + m + Σ_g ((n_g · L + n_g) + restBound_g)) / |K|` of the
challenges, `n` counting the verifier's pushes. -/
theorem block_e2e [Fintype K] [DecidableEq K] (busId : String → F)
    (hbus : DistinctBusIds busId ens.channels) (L : ℕ) (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L)
    (witness : EnsembleWitness ens) (cls : Fin witness.interactions.length → Option G)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    (hcover : Covers comp rows witness) (m : ℕ)
    (hm : ∀ g t, (comp g t).operations.constraints.length ≤ m)
    (d : G → ℕ) (hn : ∀ g t, (ly g).n t ≤ (ly g).rounds)
    (hdeg : ∀ g αz β αzg t,
      ((mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).table t).DegreeBound (d g))
    (hsteps : ∀ g j (x : { x : (t : Fin (T g)) × (i : Fin (k g)) × (Fin ((ly g).cut t i) → Bool) //
      (ly g).bin x.1 x.2.1 = some j ∧ x.2.2 ∈ (ly g).real x.1 x.2.1 }),
      (ly g).b' x.1.1 x.1.2.1 + (ly g).n x.1.1 ≤ 2 * (ly g).L j)
    (hpad : ∀ g αz β αzg t i, Chunks.Padded ((ly g).real t i)
      ((mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).numL t i)
      ((mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).denL t i))
    (Lc : G → ℕ) (hcut : ∀ g t i, (ly g).cut t i ≤ Lc g)
    (lslot : (g : G) → { k // cls k = some g } →
      (τ : (ly g).Trees (loc g) true) × (Fin ((ly g).height (loc g) true τ) → Bool))
    (hlplaced : ∀ g αz β αzg, Gkr.Placed ((ly g).height (loc g) true)
      (fun τ => (mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).leafP τ.1 τ.2)
      (fun τ => (mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).leafQ τ.1 τ.2)
      (classNum witness cls (some g))
      (fun i => αzg.2 - compress αzg.1 (classMsg busId witness cls (some g) i)) (lslot g))
    {ch : RawChannel F} {h : ch.arity = 2} (hbusC : busId ch.name = 21) {s mo : ℕ}
    {out : Fin mo → F} (hpub : CommitWitness.Publishes witness ch h s out)
    (hcls : ∀ k : Fin witness.interactions.length, k.1 < mo → cls k = none)
    (gslot : TableG witness cls mo →
      (x : GTree ly loc) × (Fin ((ly x.1).height (loc x.1) false x.2) → Bool))
    (hgplaced : ∀ αz β (αzg : G → K × K), Gkr.Placed
      (fun x : GTree ly loc => (ly x.1).height (loc x.1) false x.2)
      (fun x => (mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (αzg x.1)).leafP x.2.1 x.2.2)
      (fun x => (mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (αzg x.1)).leafQ x.2.1 x.2.2)
      (fun i => classNum witness cls none i.1)
      (fun i => αz.2 - compress αz.1 (classMsg busId witness cls none i.1)) gslot)
    (hbad : ¬ (witness.Constraints ∧ witness.Balanced Balance.logUp)) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Omega (ly g) K) =>
        OutputCheck ly loc comp rows num den pr s out c.1 c.2.1 c.2.2 ∧
        ∀ g, GroupAcc (consC ly comp rows g) (num g) (den g) (loc g)
          (prAt ly comp rows num den pr c.2.2 g) (d g) (hn g) c.1 c.2.1 (c.2.2 g)).card *
            Fintype.card K ≤
      ((Fintype.card { k // cls k = none } * L + Fintype.card { k // cls k = none }) +
          (m + ∑ g, ((Fintype.card { k // cls k = some g } * L +
            Fintype.card { k // cls k = some g }) +
            restBound (ly g) (consC ly comp rows g) (num g) (den g) (d g) (Lc g)))) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Omega (ly g) K))) := by
  have hmem : ∀ k : Fin witness.interactions.length,
      witness.interactions[k].channel ∈ ens.channels :=
    fun k => EnsembleWitness.channel_mem_of_mem_interactions (List.getElem_mem _)
  refine witness_block_sound busId hbus L hL witness cls hlookups comp rows hcover m hm
    (fun g αz β ω => GlobalTrue (consC ly comp rows g) (num g) (den g) (loc g)
      (prAt ly comp rows num den pr ω g) αz β (ω g))
    (fun g αz β ω => GroupAcc (consC ly comp rows g) (num g) (den g) (loc g)
      (prAt ly comp rows num den pr ω g) (d g) (hn g) αz β (ω g)) _
    (fun g αz β ω => by
      -- the other groups' challenges are fixed: group `g` runs one prover
      have h := group_sound (consC ly comp rows g) (num g) (den g) (loc g)
        (prAt ly comp rows num den pr ω g) (d g) (hn g)
        (hdeg g) (hsteps g) (hpad g) (Lc g) (hcut g) (classNum witness cls (some g))
        (classMsg busId witness cls (some g)) L (fun k => length_leafMsg_le busId L hL witness k.1)
        (fun k k' hne => msgPoly_ne hbus (hmem k.1) (hmem k'.1) hne) (lslot g) (hlplaced g) αz β
      simp only [prAt_update, Function.update_self]
      exact h)
    (fun αz β ω => OutputCheck ly loc comp rows num den pr s out αz β ω)
    (fun αz β ω hc htrue => ?_) hbad
  -- on the true roots, the global check is LogUp on the global class, the verifier's pushes
  -- of the published bytes included
  refine global_passes busId hbusC hpub hcls (hgplaced αz β fun g => (ω g).1) ⟨hc.1, ?_⟩
  have h : ∀ x : GTree ly loc, globalOuts ly loc comp rows num den pr αz β ω x =
      Gkr.root _ ((mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (ω x.1).1).leafP x.2.1 x.2.2)
        ((mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (ω x.1).1).leafQ x.2.1 x.2.2) := fun x => htrue x.1 x.2
  have hc := hc.2
  simp only [Group.OutCheck, h] at hc
  exact hc

/-- A witness with fewer than `p / N` interactions fits counted pulls up to `N`: no channel has
more interactions than the witness. -/
lemma interactionsFit_of_length {N : ℕ} (hN : 1 ≤ N)
    (witness : EnsembleWitness ens) (hlen : witness.interactions.length * N < ringChar F) :
    ens.interactionsFit (Balance.logUpUpTo N) witness.heights = true := by
  refine List.all_eq_true.2 fun c hc => ?_
  have hle : ens.interactionCount c.name witness.heights ≤ witness.interactions.length := by
    rw [← witness.length_interactionsWith hc, EnsembleWitness.interactionsWith_eq_filter_name hc]
    exact List.length_filter_le _ _
  have hmul := lt_of_le_of_lt (Nat.mul_le_mul_right N hle) hlen
  change (decide (_ < ComputableRingChar.char F) && decide (_ * N < ComputableRingChar.char F))
    = true
  rw [ComputableRingChar.char_eq, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]
  exact ⟨lt_of_le_of_lt (Nat.le_mul_of_pos_right _ hN) hmul, hmul⟩

/-- For Goldilocks and pulls counted up to `510`, `2^54` leaves are within the bound:
`2^54 · 510 < p`. -/
theorem goldilocks_leafCount {c N : ℕ} (hc : c ≤ 2 ^ 54) (hN : N ≤ 510) :
    c * N < ringChar (_root_.F p) := by
  rw [ZMod.ringChar_zmod_n]
  calc c * N ≤ 2 ^ 54 * 510 := Nat.mul_le_mul hc hN
    _ < p := by decide

/-- **Spec failure is caught.** A witness with fewer than `p / N` interactions fits counted
pulls up to `N` (`interactionsFit_of_length`), and balance under `logUpUpTo N` is balance under
`logUp`. So if an ensemble that is sound for `logUpUpTo N` under `Assumptions` and `Spec`
(Clean's `Ensemble.Soundness`) has such a witness whose public input fails `Spec`, the witness
does not satisfy its constraints and balance. -/
theorem not_valid_of_not_spec {N : ℕ}
    {Assumptions : PublicIO F → List ℕ → Prop} {Spec : PublicIO F → Prop}
    (hsound : ens.Soundness (Balance.logUpUpTo N) Assumptions Spec) (hN : 1 ≤ N)
    (witness : EnsembleWitness ens) (hlen : witness.interactions.length * N < ringChar F)
    (hassm : Assumptions witness.publicInput witness.heights) (hspec : ¬ Spec witness.publicInput) :
    ¬ (witness.Constraints ∧ witness.Balanced Balance.logUp) := fun ⟨hc, hb⟩ =>
  hspec (hsound _ _ hassm ⟨interactionsFit_of_length hN witness hlen,
    witness, rfl, rfl, hc, (balanced_upTo_iff witness N).2 hb⟩)

open scoped Classical in
/-- **The block verifier, against the ensemble's spec.** `block_e2e` with the fixed-column check,
for an ensemble that is sound in Clean's sense for counted pulls (`logUpUpTo N`, every ensemble
since counted pulls) and trees with fewer than `p / N` leaves (`leafCount`; for Goldilocks,
`goldilocks_leafCount`). The groups' tables have fixed columns `committed`, which the prover
commits, and the verifier has its own, `own`; what is assumed of the data (the rows cover the
witness, `Covers`; the interactions sit at their slots of the tables, `Slotted`, which gives
`block_e2e`'s trees and padding) is assumed only when they are the same. If the public input
fails the ensemble's `Spec` (and its heights meet `Assumptions`), the block verifier, the
fixed-column check included (`FixedCheck`), accepts for at most the fraction of `block_e2e` plus
`Σ_g rounds_g / |K|` of its challenges (`card_fixed_le`). Nothing ties `committed` to `rows`,
`num` or `den`: the theorem holds for any `committed`, and it is about Rust's verifier when
`committed` are the fixed columns the prover commits. -/
theorem spec_e2e [Fintype K] [DecidableEq K] (busId : String → F)
    (hbus : DistinctBusIds busId ens.channels) (L : ℕ) (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L)
    (witness : EnsembleWitness ens) (cls : Fin witness.interactions.length → Option G)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    {nf : (g : G) → Fin (T g) → ℕ}
    (committed own : (g : G) → (t : Fin (T g)) → Fin (nf g t) → (Fin ((ly g).n t) → Bool) → F)
    (hcover : committed = own → Covers comp rows witness) (m : ℕ)
    (hm : ∀ g t, (comp g t).operations.constraints.length ≤ m)
    (d : G → ℕ) (hn : ∀ g t, (ly g).n t ≤ (ly g).rounds)
    (hdeg : ∀ g αz β αzg t,
      ((mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg).table t).DegreeBound (d g))
    (hsteps : ∀ g j (x : { x : (t : Fin (T g)) × (i : Fin (k g)) × (Fin ((ly g).cut t i) → Bool) //
      (ly g).bin x.1 x.2.1 = some j ∧ x.2.2 ∈ (ly g).real x.1 x.2.1 }),
      (ly g).b' x.1.1 x.1.2.1 + (ly g).n x.1.1 ≤ 2 * (ly g).L j)
    (Lc : G → ℕ) (hcut : ∀ g t i, (ly g).cut t i ≤ Lc g)
    {ch : RawChannel F} {h : ch.arity = 2} (hbusC : busId ch.name = 21) {s mo : ℕ}
    {out : Fin mo → F} (hpub : CommitWitness.Publishes witness ch h s out)
    (hcls : ∀ k : Fin witness.interactions.length, k.1 < mo → cls k = none)
    (hslots : committed = own → Slotted ly loc num den busId witness cls mo)
    {N : ℕ} {Assumptions : PublicIO F → List ℕ → Prop} {Spec : PublicIO F → Prop}
    (hsound : ens.Soundness (Balance.logUpUpTo N) Assumptions Spec) (hN : 1 ≤ N)
    (hp : leafCount ly loc mo * N < ringChar F)
    (hassm : Assumptions witness.publicInput witness.heights) (hspec : ¬ Spec witness.publicInput) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Omega (ly g) K) =>
        OutputCheck ly loc comp rows num den pr s out c.1 c.2.1 c.2.2 ∧
        (∀ g, GroupAcc (consC ly comp rows g) (num g) (den g) (loc g)
          (prAt ly comp rows num den pr c.2.2 g) (d g) (hn g) c.1 c.2.1 (c.2.2 g)) ∧
        FixedCheck ly committed own hn c.2.2).card * Fintype.card K ≤
      (((Fintype.card { k // cls k = none } * L + Fintype.card { k // cls k = none }) +
          (m + ∑ g, ((Fintype.card { k // cls k = some g } * L +
            Fintype.card { k // cls k = some g }) +
            restBound (ly g) (consC ly comp rows g) (num g) (den g) (d g) (Lc g)))) +
          ∑ g, (ly g).rounds) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Omega (ly g) K))) := by
  by_cases hco : committed = own
  · -- the right fixed columns: `block_e2e`, with the trees' leaves from the slots
    let sl := hslots hco
    refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => ⟨hc.1, hc.2.1⟩))
      (le_trans (block_e2e ly loc comp rows num den pr busId hbus L hL witness cls hlookups
        (hcover hco) m hm d hn hdeg hsteps (sl.padded comp rows) Lc hcut sl.lslot
        (sl.lplaced comp rows) hbusC hpub hcls sl.gslot (sl.gplaced comp rows)
        (not_valid_of_not_spec hsound hN witness (lt_of_le_of_lt
          (Nat.mul_le_mul_right N (length_le_leafCount ly loc witness cls mo sl.gslot
            (sl.gplaced comp rows 0 0 fun _ => 0).inj sl.lslot
            fun g => (sl.lplaced comp rows g 0 0 0).inj)) hp)
          hassm hspec)) (Nat.mul_le_mul_right _ (Nat.le_add_right _ _)))
  · -- wrong fixed columns: the fixed-column check
    exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc.2.2))
      ((card_fixed_le ly committed own hn hco).trans
        (Nat.mul_le_mul_right _ (Nat.le_add_left _ _)))

end LambdaVM.Verifier.EndToEnd
