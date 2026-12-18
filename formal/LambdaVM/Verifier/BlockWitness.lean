module

public import LambdaVM.Verifier.Block
public import LambdaVM.Verifier.Witness

@[expose] public section

/-!
# The block verifier on a Clean witness

`Block.block_sound` is stated on abstract leaves and an abstract "the rows hold". Here they are
those of a Clean witness (`Witness.lean`), the way the block verifier splits them:

* **The classes.** Every interaction of the witness is in the global class or in the local
  class of one group (`cls`; in Rust the local buses, `ClassTables::split`). The global leaves
  are a LogUp sum checked once per block, each group's local leaves one checked with its own
  `(α_g, z_g)`. `balanced_of_classes`: if every class balances, the witness balances in Clean's
  sense, whatever the split.
* **The padding.** The trees' leaves are `Argue.leaves` of the sides `num`, `den` the group's
  sumcheck reads, one slot per interaction and `0 / 1` on the slots no interaction uses
  (`placed_leaves`, a `Gkr.Placed`). On the true roots, the verifier's check that the outputs'
  ratios add up to zero is the LogUp check on the witness's leaves (`hglobal_of_placed`).
* **The rows.** The Rust tables of the groups cover the witness by row and by component
  (`Covers`): every row of a witness table with constraints is a row of some Rust table of the
  same component, in some group. Unlike `Argue.sound_witness`'s `hcover`, this holds with
  several groups, a chip split into several tables (`LT[0]`, `LT[1]`), tables Rust omits when
  empty, and BITWISE (no constraint, so nothing to cover). `hrows_of_covers`: if the witness
  breaks a constraint, some group's constraints combined with `β` fail on a row for all but at
  most `m` values of `β`, `m` the most constraints of a component.

`witness_block_sound` is the result: **if the witness does not satisfy `witness.Constraints` and
`witness.Balanced Balance.logUp`, the block verifier accepts for at most a fraction
`((n · L + n) + m + Σ_g ε_g) / |K|` of the challenges**, `n` the number of global leaves, `L`
one more than the largest arity, `ε_g` each group's bound.

The signs are Rust's (`Witness.lean`), and balance does not depend on them. With COMMIT, the
verifier's pushes are global leaves too, and `EndToEnd.global_passes` turns the Rust check
against `owed` into the LogUp check on the global class.
-/

namespace LambdaVM.Verifier.BlockWitness

open Finset Fixed Sumcheck LogUp Air.Flat Zerocheck

variable {K : Type} [Field K]

/-! ## Balance, class by class -/

/-- If the leaves of every fiber of `f` balance, all the leaves balance. -/
theorem balanced_of_fibers [DecidableEq K] {ι β : Type} [Fintype ι] [Fintype β] [DecidableEq β]
    (num : ι → K) (msg : ι → List K) (f : ι → β)
    (h : ∀ b, Balanced (fun i : { i // f i = b } => num i) fun i => msg i) :
    Balanced num msg := by
  intro M
  rw [← sum_fiberwise (univ.filter fun i => msg i = M) f num]
  refine sum_eq_zero fun b _ => ?_
  have hb := h b M
  rw [sum_filter] at hb
  rw [filter_comm, sum_filter, ← sum_subtype_eq_sum_filter, subtype_univ]
  exact hb

section Witness

variable {F : Type} [FiniteField F] [Algebra F K] {PublicIO : TypeMap}
  [ProvableType PublicIO] {ens : Ensemble F PublicIO} {G : Type}

/-- The leaves of one class: the interactions `k` with `cls k = c`. -/
noncomputable def classNum [ComputableRingChar F] (witness : EnsembleWitness ens)
    (cls : Fin witness.interactions.length → Option G) (c : Option G) :
    { k // cls k = c } → K :=
  fun k => witnessNum witness k

noncomputable def classMsg [ComputableRingChar F] (busId : String → F)
    (witness : EnsembleWitness ens)
    (cls : Fin witness.interactions.length → Option G) (c : Option G) :
    { k // cls k = c } → List K :=
  fun k => witnessMsg busId witness k

/-- **Class by class.** If the global class (`none`) and every group's local class (`some g`)
balance, the witness balances in Clean's sense. -/
theorem balanced_of_classes [ComputableRingChar F] [DecidableEq K] [Fintype G] [DecidableEq G]
    {busId : String → F}
    (hbus : DistinctBusIds busId ens.channels) (witness : EnsembleWitness ens)
    (cls : Fin witness.interactions.length → Option G)
    (h : ∀ c, Balanced (classNum (K := K) witness cls c) (classMsg busId witness cls c)) :
    witness.Balanced Balance.logUp :=
  witness_balanced (K := K) hbus witness (balanced_of_fibers _ _ cls h)

/-! ## The rows -/

variable {T : G → ℕ} (comp : (g : G) → Fin (T g) → Component F) {n : (g : G) → Fin (T g) → ℕ}
  (rows : (g : G) → (t : Fin (T g)) → (Fin (n g t) → Bool) → Array F)

/-- A component's constraints on a trace, as the verifier evaluates them (`tableConstraints`
depends on the table only through its component). -/
def compConstraints {n : ℕ} (rows : (Fin n → Bool) → Array F) (c : Component F) :
    Fin c.operations.constraints.length → (Fin n → K) → K :=
  fun j => constraintAt rows c.operations.constraints[j]

/-- The Rust tables cover the witness, by row and by component: every row of a witness table
with constraints is a row of some Rust table of the same component, in some group. -/
def Covers (witness : EnsembleWitness ens) : Prop :=
  ∀ table ∈ witness.tables, table.component.operations.constraints ≠ [] →
    ∀ row ∈ table.table, ∃ g t w, comp g t = table.component ∧ rows g t w = row

/-- Group `g`'s constraints, combined with `β`, vanish on every row of its tables. -/
def Rows (g : G) (β : K) : Prop :=
  ∀ t w, combine (compConstraints (rows g t) (comp g t)) β (boolPoint w) = 0

/-- A witness that breaks a constraint breaks it on a row of a covering Rust table. -/
lemma exists_bad_row (witness : EnsembleWitness ens)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    (hcover : Covers comp rows witness) (hbad : ¬ witness.Constraints) :
    ∃ g t w, ∃ j, compConstraints (K := K) (rows g t) (comp g t) j (boolPoint w) ≠ 0 := by
  simp only [EnsembleWitness.Constraints, not_forall] at hbad
  obtain ⟨table, htable, hnot⟩ := hbad
  rw [constraints_iff_poly table
    (hlookups _ (EnsembleWitness.component_mem_tables_of_mem htable))] at hnot
  simp only [PolyConstraints, not_forall] at hnot
  obtain ⟨row, hrow, e, he, hne⟩ := hnot
  obtain ⟨g, t, w, hc, rfl⟩ := hcover table htable (List.ne_nil_of_mem he) row hrow
  rw [← hc] at he
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem he
  refine ⟨g, t, w, ⟨j, hj⟩, ?_⟩
  rw [compConstraints, constraintAt_bool (rows g t) table.data]
  exact fun h => hne ((algebraMap F K).injective (h.trans (map_zero _).symm))

open scoped Classical in
/-- **The rows.** If the witness breaks a constraint, some group's constraints combined with
`β` fail on a row for all but at most `m` values of `β`. -/
theorem hrows_of_covers [Fintype K] (witness : EnsembleWitness ens)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    (hcover : Covers comp rows witness) (m : ℕ)
    (hm : ∀ g t, (comp g t).operations.constraints.length ≤ m)
    (hbad : ¬ witness.Constraints) :
    ∃ g, (univ.filter (Rows (K := K) comp rows g)).card ≤ m := by
  obtain ⟨g, t, w, j, hj⟩ := exists_bad_row (K := K) comp rows witness hlookups hcover hbad
  exact ⟨g, le_trans (card_filter_mono' fun β hβ => hβ t w)
    ((card_combine_zero_le _ ⟨j, hj⟩).trans (hm g t))⟩

end Witness

/-! ## The padding -/

section Placed

variable {T : Type} {b n : T → ℕ}

lemma append_injective {b n : ℕ} {j j' : Fin b → Bool} {w w' : Fin n → Bool}
    (h : Fin.append j w = Fin.append j' w') : j = j' ∧ w = w' :=
  ⟨funext fun i => by simpa using congrFun h (Fin.castAdd n i),
    funext fun i => by simpa using congrFun h (Fin.natAdd b i)⟩

/-- **The padding.** The interactions sit on slots of the trees, one each, with numerator
`lnum i` and denominator `lden i`; every other slot is `0 / 1`. Then the trees whose leaves are
the sides `num`, `den` of the group's sumcheck (`Argue.leaves`) hold the fractions
(`Gkr.Placed`). -/
theorem placed_leaves (num den : (t : T) → (Fin (b t) → Bool) → (Fin (n t) → K) → K) {ι : Type}
    (lnum lden : ι → K) (slot : ι → (t : T) × (Fin (b t) → Bool) × (Fin (n t) → Bool))
    (hinj : Function.Injective slot)
    (hnum : ∀ i, num (slot i).1 (slot i).2.1 (boolPoint (slot i).2.2) = lnum i)
    (hden : ∀ i, den (slot i).1 (slot i).2.1 (boolPoint (slot i).2.2) = lden i)
    (hpad : ∀ t j w, (∀ i, slot i ≠ ⟨t, j, w⟩) →
      num t j (boolPoint w) = 0 ∧ den t j (boolPoint w) = 1) :
    Gkr.Placed (fun t => b t + n t) (fun t => Argue.leaves (num t)) (fun t => Argue.leaves (den t))
      lnum lden fun i => ⟨(slot i).1, Fin.append (slot i).2.1 (slot i).2.2⟩ := by
  refine ⟨fun i i' h => ?_, fun i => by simpa [Argue.leaves] using hnum i,
    fun i => by simpa [Argue.leaves] using hden i, fun t x hx => ?_⟩
  · rcases hs : slot i with ⟨t, j, w⟩
    rcases hs' : slot i' with ⟨t', j', w'⟩
    rw [hs, hs'] at h
    obtain ⟨rfl, h⟩ := Sigma.mk.inj_iff.1 h
    obtain ⟨rfl, rfl⟩ := append_injective (eq_of_heq h)
    exact hinj (hs.trans hs'.symm)
  · have hsplit := (Fin.append_castAdd_natAdd (f := x)).symm
    have h := hpad t (fun i => x (Fin.castAdd (n t) i)) (fun i => x (Fin.natAdd (b t) i))
      fun i hi => hx i (by rw [hi]; exact congrArg (Sigma.mk t) hsplit.symm)
    simpa [Argue.leaves] using h

/-- **The check on the outputs, on the true roots.** If the trees hold the leaves `num i / (z −
compress α (msg i))`, the verifier's check that the claimed outputs have nonzero denominators
and ratios adding up to zero is, once the outputs are the true roots, the LogUp check. -/
theorem hglobal_of_placed [DecidableEq K] [Fintype T] {nv : T → ℕ} {ι : Type} [Fintype ι]
    (num : ι → K) (msg : ι → List K) (p q : K × K → (t : T) → (Fin (nv t) → Bool) → K)
    (slot : ι → (t : T) × (Fin (nv t) → Bool))
    (hplaced : ∀ αz, Gkr.Placed nv (p αz) (q αz) num
      (fun i => αz.2 - compress αz.1 (msg i)) slot)
    (αz : K × K) (out : T → K × K)
    (hcheck : (∀ t, (out t).2 ≠ 0) ∧ ∑ t, (out t).1 / (out t).2 = 0)
    (htrue : ∀ t, out t = Gkr.root (nv t) (p αz t) (q αz t)) :
    Passes num msg αz.1 αz.2 := by
  refine (Gkr.passes_iff_rootsCheck (hplaced αz)).2 ?_
  simp only [Gkr.RootsCheck, ← htrue]
  exact hcheck

end Placed

/-! ## The block on a witness -/

section Block

variable {F : Type} [FiniteField F] [Algebra F K] [ComputableRingChar F] {PublicIO : TypeMap}
  [ProvableType PublicIO] {ens : Ensemble F PublicIO} {G : Type} [Fintype G] [DecidableEq G]
  {Ω : G → Type} [∀ g, Fintype (Ω g)]

omit [ComputableRingChar F] in
lemma length_leafMsg_le (busId : String → F) (L : ℕ)
    (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L) (witness : EnsembleWitness ens)
    (k : Fin witness.interactions.length) :
    (leafMsg (K := K) busId witness.interactions[k]).length ≤ L := by
  rw [length_leafMsg]
  exact hL _ (EnsembleWitness.channel_mem_of_mem_interactions (List.getElem_mem _))

open scoped Classical in
/-- **Soundness of the block verifier for a Clean witness.** The interactions of the witness are
split into the global class and the groups' local classes (`cls`), every channel has its own bus
ID and arity below `L`, no component uses Clean's lookups, and the groups' Rust tables cover the
witness by row and by component with at most `m` constraints each. Each group `g` accepts with
false global outputs, a failing row or an unbalanced local class for at most a fraction
`ε g / |K|` of its challenges, whatever the other groups' (`hgroup`, `Group.group_sound`), and
on the true roots the global check on the claimed outputs is the LogUp check on the global
leaves (`hglobal`). `EndToEnd.block_e2e` discharges both for the group verifier of
`Group.lean`. Then if the witness does not satisfy `witness.Constraints` and
`witness.Balanced Balance.logUp`, the block verifier accepts for at most a fraction
`((n · L + n) + m + Σ_g ε g) / |K|` of the challenges, `n` the number of global leaves. -/
theorem witness_block_sound [Fintype K] [DecidableEq K] (busId : String → F)
    (hbus : DistinctBusIds busId ens.channels) (L : ℕ) (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L)
    (witness : EnsembleWitness ens) (cls : Fin witness.interactions.length → Option G)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    {T : G → ℕ} (comp : (g : G) → Fin (T g) → Component F) {n : (g : G) → Fin (T g) → ℕ}
    (rows : (g : G) → (t : Fin (T g)) → (Fin (n g t) → Bool) → Array F)
    (hcover : Covers comp rows witness) (m : ℕ)
    (hm : ∀ g t, (comp g t).operations.constraints.length ≤ m)
    (RootsTrue Acc : G → K × K → K → ((g : G) → Ω g) → Prop) (ε : G → ℕ)
    (hgroup : ∀ g αz β ω, (univ.filter fun x => Acc g αz β (Function.update ω g x) ∧
        ¬ (RootsTrue g αz β (Function.update ω g x) ∧ Rows comp rows g β ∧
          Balanced (classNum (K := K) witness cls (some g))
            (classMsg busId witness cls (some g)))).card * Fintype.card K ≤
      ε g * Fintype.card (Ω g))
    (Global : K × K → K → ((g : G) → Ω g) → Prop)
    (hglobal : ∀ αz β ω, Global αz β ω → (∀ g, RootsTrue g αz β ω) →
      Passes (classNum witness cls none) (classMsg busId witness cls none) αz.1 αz.2)
    (hbad : ¬ (witness.Constraints ∧ witness.Balanced Balance.logUp)) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Ω g) =>
        Global c.1 c.2.1 c.2.2 ∧ ∀ g, Acc g c.1 c.2.1 c.2.2).card * Fintype.card K ≤
      ((Fintype.card { k // cls k = none } * L + Fintype.card { k // cls k = none }) +
          (m + ∑ g, ε g)) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Ω g))) := by
  have hmem : ∀ k : Fin witness.interactions.length,
      witness.interactions[k].channel ∈ ens.channels :=
    fun k => EnsembleWitness.channel_mem_of_mem_interactions (List.getElem_mem _)
  refine Block.block_sound (classNum witness cls none) (classMsg busId witness cls none) L
    (fun k => length_leafMsg_le busId L hL witness k.1)
    (fun k k' hne => msgPoly_ne hbus (hmem k.1) (hmem k'.1) hne) witness.Constraints
    (fun g β => Rows comp rows g β) m
    (hrows_of_covers comp rows witness hlookups hcover m hm)
    (fun g => Balanced (classNum (K := K) witness cls (some g))
      (classMsg busId witness cls (some g)))
    RootsTrue Acc ε hgroup Global hglobal ?_
  rintro ⟨hglob, hrowsOK, hloc⟩
  refine hbad ⟨hrowsOK, balanced_of_classes (K := K) hbus witness cls fun c => ?_⟩
  cases c with
  | none => exact hglob
  | some g => exact hloc g

end Block

end LambdaVM.Verifier.BlockWitness
