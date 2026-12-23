module

public import LambdaVM.Verifier.Group

@[expose] public section

/-!
# The slots of a group's tables

`Gkr.Placed` says where the interactions sit in the trees' leaves: tree by tree, a bin's tree
being a chunk of a pair of a table (`Group.Layout.ord`). The prover's data are read on the
tables instead: pair `i` of table `t` has a slot `w` (chunk bits, then slot bits) at each row `x`
(`Layout.Slot`). This file goes from one to the other.

* `leafSlot`: a tree leaf is a table slot, the chunk the tree is and the leaf's bits. It is
  injective (`leafSlot_injective`) and its image is the slots of the trees of the class
  (`exists_leafSlot`, `leafSlot_inTree`).
* `placed_pull`: if the interactions sit at distinct slots in the class' trees, the sides hold
  them there and `0 / 1` on the other slots of those trees, the trees hold the interactions
  (`Gkr.Placed`), whatever the trees' order in the bins.
-/

namespace LambdaVM.Verifier.Slots

open Finset Fixed LambdaVM.Verifier.Group

/-! ## Pulling slots back to the trees -/

section Generic

variable {K : Type} [Field K] {T : Type} {nv : T → ℕ} {S : Type}
  (E : ((t : T) × (Fin (nv t) → Bool)) → S) (In : S → Prop)
  (hsurj : ∀ s, In s → ∃ σ, E σ = s)

/-- The tree leaf of a slot in a tree. -/
noncomputable def pull {ι : Type} (slot : ι → S) (hin : ∀ k, In (slot k)) (k : ι) :
    (t : T) × (Fin (nv t) → Bool) :=
  Classical.choose (hsurj _ (hin k))

lemma E_pull {ι : Type} (slot : ι → S) (hin : ∀ k, In (slot k)) (k : ι) :
    E (pull E In hsurj slot hin k) = slot k :=
  Classical.choose_spec (hsurj _ (hin k))

/-- **Slots give `Placed`.** The leaves of the trees are slots (`E`, injective, onto the slots
`In`), and the leaves' values are the slots' (`vn`, `vd`). If the fractions sit at distinct slots
in `In`, with `0 / 1` on the other slots of `In`, the trees hold them. -/
theorem placed_pull (hE : Function.Injective E) (hIn : ∀ σ, In (E σ))
    {p q : (t : T) → (Fin (nv t) → Bool) → K} (vn vd : S → K)
    (hp : ∀ σ, p σ.1 σ.2 = vn (E σ)) (hq : ∀ σ, q σ.1 σ.2 = vd (E σ))
    {ι : Type} (num den : ι → K) (slot : ι → S) (hinj : Function.Injective slot)
    (hin : ∀ k, In (slot k)) (hnum : ∀ k, vn (slot k) = num k) (hden : ∀ k, vd (slot k) = den k)
    (hpad : ∀ s, In s → (∀ k, slot k ≠ s) → vn s = 0 ∧ vd s = 1) :
    Gkr.Placed nv p q num den (pull E In hsurj slot hin) where
  inj k k' h := hinj (by rw [← E_pull E In hsurj slot hin k, ← E_pull E In hsurj slot hin k', h])
  num_eq k := by rw [hp, E_pull E In hsurj slot hin k, hnum]
  den_eq k := by rw [hq, E_pull E In hsurj slot hin k, hden]
  pad t x hx := by
    rw [show p t x = vn (E ⟨t, x⟩) from hp ⟨t, x⟩, show q t x = vd (E ⟨t, x⟩) from hq ⟨t, x⟩]
    exact hpad _ (hIn _) fun k hk => hx k (hE (by rw [E_pull E In hsurj slot hin k, hk]))

end Generic

/-! ## Tree leaves and table slots -/

section Fin

variable {ℓ b' n : ℕ} (jj : Fin ℓ → Bool) (y : Fin (b' + n) → Bool)

lemma append_chunk (a : Fin ℓ) :
    Fin.append jj y (Fin.cast (Nat.add_assoc ℓ b' n) (Fin.castAdd n (Fin.castAdd b' a))) =
      jj a := by
  rw [show Fin.cast (Nat.add_assoc ℓ b' n) (Fin.castAdd n (Fin.castAdd b' a)) =
    Fin.castAdd (b' + n) a from Fin.ext rfl, Fin.append_left]

lemma append_slot (d : Fin b') :
    Fin.append jj y (Fin.cast (Nat.add_assoc ℓ b' n) (Fin.castAdd n (Fin.natAdd ℓ d))) =
      y (Fin.castAdd n d) := by
  rw [show Fin.cast (Nat.add_assoc ℓ b' n) (Fin.castAdd n (Fin.natAdd ℓ d)) =
    Fin.natAdd ℓ (Fin.castAdd n d) from Fin.ext rfl, Fin.append_right]

lemma append_row (e : Fin n) :
    Fin.append jj y (Fin.cast (Nat.add_assoc ℓ b' n) (Fin.natAdd (ℓ + b') e)) =
      y (Fin.natAdd b' e) := by
  rw [show Fin.cast (Nat.add_assoc ℓ b' n) (Fin.natAdd (ℓ + b') e) =
    Fin.natAdd ℓ (Fin.natAdd b' e) from Fin.ext (by simp [Nat.add_assoc]), Fin.append_right]

end Fin

section Layout

variable {K : Type} [Field K] {k T : ℕ} (ly : Layout k T)

/-- A slot of a group's tables: table `t`, pair `i`, the slot `w` (chunk bits, then slot bits)
and the row `x`. -/
abbrev Slot : Type :=
  (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i + ly.b' t i) → Bool) × (Fin (ly.n t) → Bool)

/-- The chunk of a slot. -/
def chunkOf {t : Fin T} {i : Fin k} (w : Fin (ly.cut t i + ly.b' t i) → Bool) :
    Fin (ly.cut t i) → Bool :=
  fun a => w (Fin.castAdd _ a)

/-- The slot is in a tree of the class `b`: its pair is in a bin of the class and its chunk is
built. -/
def InTree (loc : ℕ → Bool) (b : Bool) (s : Slot ly) : Prop :=
  ∃ j, j < ly.nb ∧ ly.bin s.1 s.2.1 = some j ∧ loc j = b ∧ chunkOf ly s.2.2.1 ∈ ly.real s.1 s.2.1

/-- A slot is in a tree of one class at most. -/
lemma inTree_disjoint {loc : ℕ → Bool} {s : Slot ly} (h : InTree ly loc true s)
    (h' : InTree ly loc false s) : False := by
  obtain ⟨j, -, hb, hl, -⟩ := h
  obtain ⟨j', -, hb', hl', -⟩ := h'
  obtain rfl : j = j' := Option.some.inj (hb.symm.trans hb')
  rw [hl] at hl'
  exact Bool.noConfusion hl'

/-- The slot must hold `0 / 1`, unless an interaction sits there: its chunk is not built, or its
pair has a tree. -/
def Padding (s : Slot ly) : Prop :=
  chunkOf ly s.2.2.1 ∉ ly.real s.1 s.2.1 ∨ ∃ j, j < ly.nb ∧ ly.bin s.1 s.2.1 = some j

/-- A side's value at a slot. -/
def val (f : (t : Fin T) → (i : Fin k) → (Fin (ly.cut t i + ly.b' t i) → Bool) →
    (Fin (ly.n t) → K) → K) (s : Slot ly) : K :=
  f s.1 s.2.1 s.2.2.1 (boolPoint s.2.2.2)

/-- Leaf `y` of chunk `x.2.2` of pair `x.2.1` of table `x.1`, as a slot. -/
def slotOf (x : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool))
    (y : Fin (ly.b' x.1 x.2.1 + ly.n x.1) → Bool) : Slot ly :=
  ⟨x.1, x.2.1, fun c => Fin.append x.2.2 y (Fin.cast (Nat.add_assoc _ _ _) (Fin.castAdd _ c)),
    fun d => Fin.append x.2.2 y (Fin.cast (Nat.add_assoc _ _ _) (Fin.natAdd _ d))⟩

/-- A leaf of a tree of the class `b`, as a slot. -/
def leafSlot (loc : ℕ → Bool) (b : Bool)
    (σ : (τ : ly.Trees loc b) × (Fin (ly.height loc b τ) → Bool)) : Slot ly :=
  slotOf ly (ly.ord σ.1.1 σ.1.2).1 σ.2

lemma chunkOf_slotOf (x : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool))
    (y : Fin (ly.b' x.1 x.2.1 + ly.n x.1) → Bool) : chunkOf ly (slotOf ly x y).2.2.1 = x.2.2 :=
  funext fun a => append_chunk x.2.2 y a

lemma slotOf_inj {x x' : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool)}
    {y : Fin (ly.b' x.1 x.2.1 + ly.n x.1) → Bool} {y' : Fin (ly.b' x'.1 x'.2.1 + ly.n x'.1) → Bool}
    (h : slotOf ly x y = slotOf ly x' y') : x = x' ∧ HEq y y' := by
  obtain ⟨t, i, jj⟩ := x
  obtain ⟨t', i', jj'⟩ := x'
  unfold slotOf at h
  obtain ⟨rfl, h⟩ := Sigma.mk.inj_iff.1 h
  obtain ⟨rfl, h⟩ := Sigma.mk.inj_iff.1 (eq_of_heq h)
  obtain ⟨hw, hx⟩ := Prod.mk.inj (eq_of_heq h)
  have hjj : jj = jj' := funext fun a => by
    simpa only [append_chunk] using congrFun hw (Fin.castAdd _ a)
  subst hjj
  refine ⟨rfl, heq_of_eq (funext fun c => ?_)⟩
  refine Fin.addCases (fun d => ?_) (fun e => ?_) c
  · simpa only [append_slot] using congrFun hw (Fin.natAdd _ d)
  · simpa only [append_row] using congrFun hx e

variable (loc : ℕ → Bool) (b : Bool)

lemma leafSlot_inTree (σ : (τ : ly.Trees loc b) × (Fin (ly.height loc b τ) → Bool)) :
    InTree ly loc b (leafSlot ly loc b σ) :=
  ⟨((σ.1.1 : Fin ly.nb) : ℕ), (σ.1.1 : Fin ly.nb).2, (ly.ord σ.1.1 σ.1.2).2.1, σ.1.1.2,
    by rw [leafSlot, chunkOf_slotOf]; exact (ly.ord σ.1.1 σ.1.2).2.2⟩

lemma leafSlot_injective : Function.Injective (leafSlot ly loc b) := by
  rintro ⟨⟨j, a⟩, y⟩ ⟨⟨j', a'⟩, y'⟩ h
  obtain ⟨h1, h2⟩ := slotOf_inj ly h
  have hjj : j = j' := by
    have e1 := (ly.ord j a).2.1
    have e2 := (ly.ord j' a').2.1
    rw [h1] at e1
    exact Subtype.ext (Fin.ext (Option.some.inj (e1.symm.trans e2)))
  subst hjj
  obtain rfl : a = a' := (ly.ord j).injective (Subtype.ext h1)
  obtain rfl : y = y' := eq_of_heq h2
  rfl

lemma exists_leafSlot (s : Slot ly) (hs : InTree ly loc b s) :
    ∃ σ, leafSlot ly loc b σ = s := by
  obtain ⟨t, i, w, x⟩ := s
  obtain ⟨j, hj, hbin, hloc, hreal⟩ := hs
  have key : ∀ x' : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool),
      x' = ⟨t, i, chunkOf ly w⟩ → ∃ y, slotOf ly x' y = ⟨t, i, w, x⟩ := by
    rintro x' rfl
    refine ⟨Fin.append (fun d => w (Fin.natAdd _ d)) x, ?_⟩
    refine congrArg (fun p : (Fin (ly.cut t i + ly.b' t i) → Bool) × (Fin (ly.n t) → Bool) =>
      (⟨t, i, p⟩ : Slot ly)) (Prod.ext (funext fun c => ?_) (funext fun e => ?_))
    · refine Fin.addCases (fun a => ?_) (fun d => ?_) c
      · exact append_chunk _ _ a
      · simp only [append_slot, Fin.append_left]
    · simp only [append_row, Fin.append_right]
  let v : { x : (t : Fin T) × (i : Fin k) × (Fin (ly.cut t i) → Bool) //
      ly.bin x.1 x.2.1 = some j ∧ x.2.2 ∈ ly.real x.1 x.2.1 } := ⟨⟨t, i, chunkOf ly w⟩, hbin, hreal⟩
  obtain ⟨y, hy⟩ := key (ly.ord j ((ly.ord j).symm v)).1 (by rw [Equiv.apply_symm_apply])
  exact ⟨⟨⟨⟨⟨j, hj⟩, hloc⟩, (ly.ord j).symm v⟩, y⟩, hy⟩

end Layout

end LambdaVM.Verifier.Slots
