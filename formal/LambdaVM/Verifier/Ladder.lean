module

public import LambdaVM.Verifier.GkrLockstep

@[expose] public section

/-!
# The ladder's schedule

`GkrLockstep.ladder_sound` takes the schedule as a parameter: which trees are active in each step,
how each descends, and how the claims of one step come from those the step before left (`Good`,
`hbad`, `hnext`). Here the schedule is `ladder_steps` of `crypto/multilinear/src/gkr_lockstep.rs`,
derived from the trees' heights alone:

* the steps start on layers `ℓ = 0, 2, 4, …` (step `i` on layer `2i`), while some tree is taller;
* the active trees of a step are those taller than `ℓ`, in the bin's order (`active`, `emb`);
* a tree descends two layers (`Double`) if it is at least `ℓ + 2` tall, and one (`Single`) if it
  is `ℓ + 1` tall, which happens only in the last step of a tree of odd height (`relAt`);
* every step replaces the common point by `(c₁, c₂, ρ)`; a tree that reaches its leaves keeps the
  claim the step left it, at that step's point, not a suffix of the final point. The trees of one
  height all reach their leaves in the same step, so they share that point (`St.lpt`): the chunks
  of a cut table, which `Chunks.combine` needs at one point.

`state` is what the verifier holds after `i` steps: the common point, the values claimed for every
active tree on layer `2i`, and the claim every tree that has reached its leaves was left with
(`leafClaim`).
`Good` says they are all true. `hbad` and `hnext` hold by construction (`bad_of_not_good`,
`next_of_good`), so `ladder_steps_sound` is `ladder_sound` with no hypothesis on the schedule:

**if some claimed root is false, the verifier accepts `L` steps and is left with true claims for
at most a fraction `Σ_{i<L} ((2 A_i − 1) + 2i · deg_i + lay_i) / |K|`**, `A_i` the active trees
of step `i`, `deg_i` 5 if one of them descends two layers and 3 otherwise, and `lay_i` 2 or 1 the
same way. After `L` steps with `2L` at least every height, every tree has reached its leaves and
holds a claim on them: the claims the chunks combine and the group's sumcheck checks.

A tree is given by its layers (`Tree`): layer `d` is the fold of layer `d + 1`, the leaves layer
`h`. `Tree.ofLeaves` builds it from its leaves, and its root is `Gkr.root` of them
(`ofLeaves_root`). The model draws `c₂` in every step, as `DoubleC2` (#1096) does; `Double` on
main skips it in a step with only one-layer relations, which do not read it.
-/

namespace LambdaVM.Verifier.Ladder

open Finset Fixed Sumcheck Gkr GkrLockstep

variable {K : Type} [Field K]

/-- A tree of height `h`, by its layers: numerators `P d` and denominators `Q d` on layer `d`,
each the fold of the layer below; the leaves are layer `h`. -/
structure Tree (K : Type) [Field K] where
  h : ℕ
  P : (d : ℕ) → Layer K d
  Q : (d : ℕ) → Layer K d
  fold : ∀ d < h, P d = foldP (P (d + 1)) (Q (d + 1)) ∧ Q d = foldQ (Q (d + 1))

/-- How a tree of height `h` descends in the step that starts on layer `ℓ`: two layers if it is at
least `ℓ + 2` tall, one otherwise (`ladder_steps`). -/
def relAt (h ℓ : ℕ) : Relation := if ℓ + 2 ≤ h then .double else .single

lemma relAt_layers_le {h ℓ : ℕ} (hl : ℓ < h) : ℓ + (relAt h ℓ).layers ≤ h := by
  unfold relAt
  split <;> simp [Relation.layers] <;> omega

/-- The layers of the tree with leaves `p, q` on layer `h`: each the fold of the one below. -/
def layersOf (h : ℕ) (p q : Layer K h) (d : ℕ) : Layer K d × Layer K d :=
  if hd : d = h then cast (by rw [hd]) (p, q)
  else if d < h then
    (foldP (layersOf h p q (d + 1)).1 (layersOf h p q (d + 1)).2,
      foldQ (layersOf h p q (d + 1)).2)
  else (0, 0)
termination_by h - d

lemma layersOf_self (h : ℕ) (p q : Layer K h) : layersOf h p q h = (p, q) := by
  rw [layersOf, dite_eq_left_of_eq_true (eq_true rfl)]
  rfl

lemma layersOf_lt {h d : ℕ} (p q : Layer K h) (hd : d < h) :
    layersOf h p q d = (foldP (layersOf h p q (d + 1)).1 (layersOf h p q (d + 1)).2,
      foldQ (layersOf h p q (d + 1)).2) := by
  rw [layersOf, dite_eq_right_of_eq_false (eq_false (by omega))]
  exact ite_eq_left_iff.2 fun h' => absurd hd h'

/-- The tree with leaves `p, q` on layer `h`. -/
def Tree.ofLeaves (h : ℕ) (p q : Layer K h) : Tree K where
  h := h
  P d := (layersOf h p q d).1
  Q d := (layersOf h p q d).2
  fold d hd := by
    rw [layersOf_lt p q hd]
    exact ⟨rfl, rfl⟩

lemma root_layersOf (h : ℕ) (p q : Layer K h) :
    ∀ k d, d + k = h → root d (layersOf h p q d).1 (layersOf h p q d).2 = root h p q
  | 0, d, e => by
    obtain rfl : d = h := by omega
    rw [layersOf_self]
  | k + 1, d, e => by
    rw [layersOf_lt p q (by omega)]
    exact root_layersOf h p q k (d + 1) (by omega)

/-- The tree's root is `Gkr.root` of its leaves. -/
lemma ofLeaves_root (h : ℕ) (p q : Layer K h) :
    ((Tree.ofLeaves h p q).P 0 Fin.elim0, (Tree.ofLeaves h p q).Q 0 Fin.elim0) = root h p q :=
  root_layersOf h p q h 0 (by omega)

/-- Layer `ℓ` is what the layers a relation descends to fold up to. -/
lemma up_tree (t : Tree K) (r : Relation) (ℓ : ℕ) (hr : ℓ + r.layers ≤ t.h) :
    upP r (t.P (ℓ + r.layers)) (t.Q (ℓ + r.layers)) = t.P ℓ ∧
      upQ r (t.Q (ℓ + r.layers)) = t.Q ℓ := by
  cases r with
  | single =>
    obtain ⟨h1, h2⟩ := t.fold ℓ (by simp [Relation.layers] at hr; omega)
    exact ⟨h1.symm, h2.symm⟩
  | double =>
    simp only [Relation.layers] at hr
    obtain ⟨h1, h2⟩ := t.fold (ℓ + 1) (by omega)
    obtain ⟨h3, h4⟩ := t.fold ℓ (by omega)
    show foldP (foldP (t.P (ℓ + 1 + 1)) (t.Q (ℓ + 1 + 1))) (foldQ (t.Q (ℓ + 1 + 1))) = t.P ℓ ∧
      foldQ (foldQ (t.Q (ℓ + 1 + 1))) = t.Q ℓ
    rw [← h1, ← h2, ← h3, ← h4]
    exact ⟨rfl, rfl⟩

variable {N : ℕ} (tr : Fin N → Tree K)

/-! ## The active trees -/

/-- The trees active in step `i`: those taller than `2i`. -/
def active (i : ℕ) : Finset (Fin N) := univ.filter fun a => 2 * i < (tr a).h

/-- How many trees step `i` batches. -/
abbrev A (i : ℕ) : ℕ := (active tr i).card

/-- The `a'`-th active tree of step `i`, in the bin's order. -/
def emb (i : ℕ) (a' : Fin (A tr i)) : Fin N := ((active tr i).orderIsoOfFin rfl a' : Fin N)

lemma emb_lt (i : ℕ) (a' : Fin (A tr i)) : 2 * i < (tr (emb tr i a')).h := by
  exact (mem_filter.1 ((active tr i).orderIsoOfFin rfl a').2).2

/-- The position of an active tree among the active trees of step `i`. -/
def pre (i : ℕ) (a : Fin N) (ha : 2 * i < (tr a).h) : Fin (A tr i) :=
  ((active tr i).orderIsoOfFin rfl).symm ⟨a, by simp [active, ha]⟩

lemma emb_pre (i : ℕ) (a : Fin N) (ha : 2 * i < (tr a).h) : emb tr i (pre tr i a ha) = a := by
  simp [emb, pre]

lemma pre_emb (i : ℕ) (a' : Fin (A tr i)) (ha : 2 * i < (tr (emb tr i a')).h) :
    pre tr i (emb tr i a') ha = a' := by
  have h : (⟨emb tr i a', by simp [active, ha]⟩ : active tr i) =
      (active tr i).orderIsoOfFin rfl a' := Subtype.ext rfl
  unfold pre
  rw [h, OrderIso.symm_apply_apply]

/-- The trees of step `i`: the active ones, each with its relation and the layer it descends
to. -/
def trees (i : ℕ) : Trees K (A tr i) (2 * i) where
  rel a' := relAt (tr (emb tr i a')).h (2 * i)
  p a' := (tr (emb tr i a')).P _
  q a' := (tr (emb tr i a')).Q _

lemma trees_up (i : ℕ) (a' : Fin (A tr i)) :
    (trees tr i).upP a' = (tr (emb tr i a')).P (2 * i) ∧
      (trees tr i).upQ a' = (tr (emb tr i a')).Q (2 * i) :=
  up_tree _ _ _ (relAt_layers_le (emb_lt tr i a'))

/-! ## What the verifier holds -/

/-- The challenges of the first `i` steps. -/
abbrev Ch (K : Type) : ℕ → Type := Chals fun j => StepChal K (2 * j)

/-- A tree of height `h` reaches its leaves in step `i`. -/
abbrev Ends (h i : ℕ) : Prop := 2 * i < h ∧ h ≤ 2 * i + 2

lemma ends_layers {h i : ℕ} (he : Ends h i) : 2 * i + (relAt h (2 * i)).layers = h := by
  unfold relAt
  split <;> simp [Relation.layers] <;> omega

/-- What the verifier holds after `i` steps: the common point, the values claimed for each
active tree on layer `2i`, for each height `h` the point where the trees of that height reached
their leaves, and the values each tree that reached its leaves was left with. -/
structure St (K : Type) (N i : ℕ) where
  pt : Fin (2 * i) → K
  act : Fin N → K × K
  lpt : (h : ℕ) → Fin h → K
  leaf : Fin N → K × K

variable (out : Fin N → K × K)
  (s : (i : ℕ) → (c : Ch K i) → StepStrategy K (A tr i) (2 * i) (trees tr i).rel)

/-- The verifier's state after `i` steps, from the claimed roots `out` and the prover `s`. A
tree active in a step takes the values the step left it (`nextClaim`); one that reaches its
leaves keeps them from then on, at the step's point, the same for every tree of its height. -/
def state : (i : ℕ) → Ch K i → St K N i
  | 0, _ => ⟨Fin.elim0, out, fun _ _ => 0, out⟩
  | i + 1, (c, x) =>
    ⟨nextPoint .double x.2.2.1 x.2.2.2 x.2.1,
      fun a => if ha : 2 * i < (tr a).h then
          ((nextClaim (trees tr i) (s i c) x (pre tr i a ha)).p,
            (nextClaim (trees tr i) (s i c) x (pre tr i a ha)).q)
        else (state i c).act a,
      fun h => if he : Ends h i then
          fun j => nextPoint (relAt h (2 * i)) x.2.2.1 x.2.2.2 x.2.1
            (Fin.cast (ends_layers he).symm j)
        else (state i c).lpt h,
      fun a => if ha : Ends (tr a).h i then
          ((nextClaim (trees tr i) (s i c) x (pre tr i a ha.1)).p,
            (nextClaim (trees tr i) (s i c) x (pre tr i a ha.1)).q)
        else (state i c).leaf a⟩

/-- The claims step `i` starts from: the common point and each active tree's values. -/
def claims (i : ℕ) (c : Ch K i) : Claims K (A tr i) (2 * i) where
  point := (state tr out s i c).pt
  p a' := ((state tr out s i c).act (emb tr i a')).1
  q a' := ((state tr out s i c).act (emb tr i a')).2

/-- The claim on its leaves tree `a` holds after `i` steps (meaningful once it reached them). -/
def leafClaim (i : ℕ) (c : Ch K i) (a : Fin N) : Claim K (tr a).h :=
  ⟨(state tr out s i c).lpt (tr a).h, ((state tr out s i c).leaf a).1,
    ((state tr out s i c).leaf a).2⟩

/-- Every claim the verifier holds after `i` steps is true: each active tree's values are its
layer `2i` at the common point, and each tree that reached its leaves holds a true claim on
them. -/
def Good (i : ℕ) (c : Ch K i) : Prop :=
  (∀ a, 2 * i < (tr a).h → (state tr out s i c).act a =
      (mle (2 * i) ((tr a).P (2 * i)) (state tr out s i c).pt,
        mle (2 * i) ((tr a).Q (2 * i)) (state tr out s i c).pt)) ∧
    ∀ a, (tr a).h ≤ 2 * i → (leafClaim tr out s i c a).Holds ((tr a).P (tr a).h) ((tr a).Q (tr a).h)

lemma claims_holds_iff (i : ℕ) (c : Ch K i) (a' : Fin (A tr i)) :
    (claims tr out s i c).Holds (trees tr i) a' ↔
      (state tr out s i c).act (emb tr i a') =
        (mle (2 * i) ((tr (emb tr i a')).P (2 * i)) (state tr out s i c).pt,
          mle (2 * i) ((tr (emb tr i a')).Q (2 * i)) (state tr out s i c).pt) := by
  obtain ⟨hp, hq⟩ := trees_up tr i a'
  simp only [Claims.Holds, claims, hp, hq, Prod.ext_iff]

/-- `hbad`: a false claim is an active tree's, or a leaf claim that stays false. -/
theorem bad_of_not_good (i : ℕ) (c : Ch K i) (hg : ¬ Good tr out s i c) :
    (∃ a', ¬ (claims tr out s i c).Holds (trees tr i) a') ∨
      ∀ x, ¬ Good tr out s (i + 1) (c, x) := by
  simp only [Good, not_and_or, not_forall] at hg
  rcases hg with ⟨a, ha, hne⟩ | ⟨a, ha, hne⟩
  · refine .inl ⟨pre tr i a ha, fun h => hne ?_⟩
    have := (claims_holds_iff tr out s i c _).1 h
    rwa [emb_pre] at this
  · refine .inr fun x hx => hne ?_
    have h := hx.2 a (by omega)
    have hn : ¬ Ends (tr a).h i := fun h' => by omega
    simp only [leafClaim, state] at h
    rw [dite_eq_right_of_eq_false (eq_false hn), dite_eq_right_of_eq_false (eq_false hn)] at h
    exact h

/-- A claim read on equal layers. -/
lemma holds_cast (t : Tree K) {d e : ℕ} (hde : d = e) (cl : Claim K d) :
    (⟨fun j => cl.point (Fin.cast hde.symm j), cl.p, cl.q⟩ : Claim K e).Holds (t.P e) (t.Q e) ↔
      cl.Holds (t.P d) (t.Q d) := by
  subst hde
  rfl

/-- A claim left by a two-layer relation, at the next common point. -/
lemma holds_double (t : Tree K) (ℓ : ℕ) (r : Relation) (hr : r = .double) (v : Sent K r)
    (c₁ c₂ : K) (ρ : Fin ℓ → K)
    (hv : nextVal r v c₁ c₂ = (mle (ℓ + 2) (t.P (ℓ + 2)) (nextPoint .double c₁ c₂ ρ),
      mle (ℓ + 2) (t.Q (ℓ + 2)) (nextPoint .double c₁ c₂ ρ))) :
    (⟨nextPoint r c₁ c₂ ρ, (nextVal r v c₁ c₂).1, (nextVal r v c₁ c₂).2⟩ :
      Claim K (ℓ + r.layers)).Holds (t.P (ℓ + r.layers)) (t.Q (ℓ + r.layers)) := by
  subst hr
  exact ⟨congrArg Prod.fst hv, congrArg Prod.snd hv⟩

/-- `hnext`: the claims after a step are true only if those it left are. -/
theorem next_of_good (i : ℕ) (c : Ch K i) (x : StepChal K (2 * i))
    (hg : Good tr out s (i + 1) (c, x)) (a' : Fin (A tr i)) :
    (nextClaim (trees tr i) (s i c) x a').Holds ((trees tr i).p a') ((trees tr i).q a') := by
  have ha := emb_lt tr i a'
  by_cases hfin : (tr (emb tr i a')).h ≤ 2 * i + 2
  · -- the tree reaches its leaves: its leaf claim is the one the step left
    have hend : Ends (tr (emb tr i a')).h i := ⟨ha, hfin⟩
    have h := hg.2 (emb tr i a') (by omega)
    simp only [leafClaim, state] at h
    rw [dite_eq_left_of_eq_true (eq_true hend), dite_eq_left_of_eq_true (eq_true hend),
      pre_emb] at h
    exact (holds_cast (tr (emb tr i a')) (ends_layers hend) _).1 h
  · -- the tree goes on: its values are its next layer at the next common point
    have h := hg.1 (emb tr i a') (by omega)
    simp only [state] at h
    rw [dite_eq_left_of_eq_true (eq_true ha)] at h
    rw [pre_emb] at h
    have hr : (trees tr i).rel a' = .double := by
      simp only [trees, relAt]
      exact ite_eq_left_iff.2 fun h => absurd (by omega) h
    exact holds_double (tr (emb tr i a')) (2 * i) _ hr _ _ _ _
      (Prod.ext (congrArg Prod.fst h) (congrArg Prod.snd h))

/-! ## The ladder -/

/-- Step `i`'s round degree: 5 if some tree descends two layers in it, 3 otherwise. -/
def deg (i : ℕ) : ℕ := if ∃ a, 2 * i + 2 ≤ (tr a).h then 5 else 3

/-- The most layers a tree descends in step `i`. -/
def lay (i : ℕ) : ℕ := if ∃ a, 2 * i + 2 ≤ (tr a).h then 2 else 1

lemma rel_le (i : ℕ) (a' : Fin (A tr i)) :
    ((trees tr i).rel a').degree ≤ deg tr i ∧ ((trees tr i).rel a').layers ≤ lay tr i := by
  simp only [trees, relAt, deg, lay]
  split_ifs with h1 h2
  all_goals first
    | exact absurd ⟨_, h1⟩ h2
    | simp [Relation.degree, Relation.layers]

/-- A claimed root that is not the tree's root makes the claims before the first step false. -/
lemma not_good_zero (hroot : ∃ a, out a ≠ ((tr a).P 0 Fin.elim0, (tr a).Q 0 Fin.elim0)) :
    ¬ Good tr out s 0 () := by
  obtain ⟨a, ha⟩ := hroot
  rintro ⟨h1, h2⟩
  by_cases h : 0 < (tr a).h
  · exact ha (h1 a (by omega))
  · obtain ⟨hp, hq⟩ := h2 a (by omega)
    have h0 : (tr a).h = 0 := by omega
    simp only [leafClaim, state] at hp hq
    rw [h0] at hp hq
    exact ha (Prod.ext hp hq)

open scoped Classical in
/-- **Soundness of the ladder, with `ladder_steps`' schedule.** If some claimed root `out a` is
not the root of tree `a`, the verifier accepts `L` steps and holds only true claims after them for
at most a fraction `Σ_{i<L} ((2 A_i − 1) + 2i · deg_i + lay_i) / |K|` of the challenges, whatever
the prover does. With `2L` at least every height, the claims held are every tree's claim on its
leaves (`leafClaim`). -/
theorem ladder_steps_sound [Fintype K]
    (hroot : ∃ a, out a ≠ ((tr a).P 0 Fin.elim0, (tr a).Q 0 Fin.elim0)) (L : ℕ) :
    (univ.filter (AccGood (fun i c x => stepAccepts (trees tr i) (claims tr out s i c) (s i c)
        (deg tr i) x) (Good tr out s) L)).card * Fintype.card K ≤
      (∑ i ∈ range L, ((2 * A tr i - 1) + (2 * i * deg tr i + lay tr i))) *
        Fintype.card (Ch K L) :=
  ladder_sound (A tr) (fun i => 2 * i) (deg tr) (lay tr) (fun i _ => trees tr i)
    (claims tr out s) s (fun i _ a' => (rel_le tr i a').1) (fun i _ a' => (rel_le tr i a').2)
    (Good tr out s) (bad_of_not_good tr out s)
    (fun i c x hg a' => next_of_good tr out s i c x hg a')
    (not_good_zero tr out s hroot) L

end LambdaVM.Verifier.Ladder
