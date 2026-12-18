module

public import LambdaVM.Verifier.BlockWitness
public import LambdaVM.Verifier.Group
public import LambdaVM.Verifier.CommitWitness
public import LambdaVM.Verifier.Statement

@[expose] public section

/-!
# The block verifier on a Clean witness, end to end

`BlockWitness.witness_block_sound` takes two hypotheses about the groups: each group's bound
(`hgroup`) and the global check on the true roots (`hglobal`). Here both are proved for the
group verifier of `Group.lean`, so the bound below has no hypothesis on the verifier's steps:
only on what the prover's data are (the sides on the cube are the witness's interactions, at
their slots, with `0 / 1` padding; the tables' degree) and on the layout (every tree reaches its
leaves within its bin's steps), besides WHIR and Fiat-Shamir.

* The groups' tables are Rust's (`comp g t`, `rows g t`), and their combined constraint is
  `Zerocheck.combine` of the component's constraints on the trace (`consC`).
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

`spec_e2e` takes it to Clean's statement: for an ensemble sound for `logUpUpTo N`
(`Ensemble.Soundness`) whose heights pass the statement's checks (`Statement.lean`), **if the
public input fails the ensemble's `Spec`, the block verifier accepts for at most that fraction**
(`not_valid_of_not_spec`).
-/

open LambdaVM.Verifier.Group LambdaVM.Verifier.BlockWitness

namespace LambdaVM.Verifier.EndToEnd

open Finset Fixed Sumcheck LogUp Air.Flat Zerocheck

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

variable (pr : (g : G) → (αz : K × K) → (β : K) → (αzg : K × K) →
  Prover K (mkSides (ly g) (consC ly comp rows g) (num g) (den g) αz β αzg))

/-- The global trees of all the groups. -/
abbrev GTree : Type := (g : G) × (ly g).Trees (loc g) false

/-- Every group's global outputs, each sent on its group's fork. -/
def globalOuts (αz : K × K) (β : K) (ω : (g : G) → Omega (ly g) K) (x : GTree ly loc) : K × K :=
  (pr x.1 αz β (ω x.1).1).classOuts (loc x.1) false (ω x.1).2.1 x.2

/-- Rust's global check with the public output `out` (`compute_commit_bus_offset`): the
denominators of the verifier's messages are nonzero, and the global outputs' ratios add up to
`owed`, what the tables owe COMMIT. With no output (`mo = 0`), `owed` is zero. -/
def OutputCheck {mo : ℕ} (s : ℕ) (out : Fin mo → F) (αz : K × K) (β : K)
    (ω : (g : G) → Omega (ly g) K) : Prop :=
  (∀ j : Fin mo, αz.2 ≠ compress αz.1 (Commit.msg (s + j) (algebraMap F K (out j)))) ∧
    Group.OutCheck (globalOuts ly loc comp rows num den pr αz β ω)
      (Commit.owed s αz.1 αz.2 fun j => algebraMap F K (out j))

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
        ∀ g, GroupAcc (consC ly comp rows g) (num g) (den g) (loc g) (pr g) (d g) (hn g) c.1
          c.2.1 (c.2.2 g)).card * Fintype.card K ≤
      ((Fintype.card { k // cls k = none } * L + Fintype.card { k // cls k = none }) +
          (m + ∑ g, ((Fintype.card { k // cls k = some g } * L +
            Fintype.card { k // cls k = some g }) +
            restBound (ly g) (consC ly comp rows g) (num g) (den g) (d g) (Lc g)))) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Omega (ly g) K))) := by
  have hmem : ∀ k : Fin witness.interactions.length,
      witness.interactions[k].channel ∈ ens.channels :=
    fun k => EnsembleWitness.channel_mem_of_mem_interactions (List.getElem_mem _)
  refine witness_block_sound busId hbus L hL witness cls hlookups comp rows hcover m hm
    (fun g αz β ω => GlobalTrue (consC ly comp rows g) (num g) (den g) (loc g) (pr g) αz β ω)
    (fun g αz β ω => GroupAcc (consC ly comp rows g) (num g) (den g) (loc g) (pr g) (d g) (hn g)
      αz β ω) _
    (fun g αz β => group_sound (consC ly comp rows g) (num g) (den g) (loc g) (pr g) (d g) (hn g)
      (hdeg g) (hsteps g) (hpad g) (Lc g) (hcut g) (classNum witness cls (some g))
      (classMsg busId witness cls (some g)) L (fun k => length_leafMsg_le busId L hL witness k.1)
      (fun k k' hne => msgPoly_ne hbus (hmem k.1) (hmem k'.1) hne) (lslot g) (hlplaced g) αz β)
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

/-- **Spec failure is caught by the statement.** The statement's checks on the heights give
Clean's `InteractionsFit` for counted pulls (`Statement.interactionsFit_upTo_of_checks`), and
balance under `logUpUpTo N` is balance under `logUp`. So if an ensemble that is sound for
`logUpUpTo N` under `Assumptions` and `Spec` (Clean's `Ensemble.Soundness`) has a witness whose
public input fails `Spec`, the witness does not satisfy its constraints and balance. -/
theorem not_valid_of_not_spec {N : ℕ}
    {Assumptions : PublicIO F → List ℕ → Prop} {Spec : PublicIO F → Prop}
    (hsound : ens.Soundness (Balance.logUpUpTo N) Assumptions Spec) {numVars : List ℕ}
    (hchk : Statement.HeightChecks numVars) {b : Component F → ℕ} {V : ℕ}
    (hrow : Statement.TableBound ens b V) (hN : 1 ≤ N)
    (hp : (V + 2 ^ Statement.maxTableVars * (ens.tables.map b).sum) * N < ringChar F)
    (witness : EnsembleWitness ens) (hheights : witness.heights = Statement.heightsOf numVars)
    (hassm : Assumptions witness.publicInput witness.heights) (hspec : ¬ Spec witness.publicInput) :
    ¬ (witness.Constraints ∧ witness.Balanced Balance.logUp) := fun ⟨hc, hb⟩ =>
  hspec (hsound _ _ hassm ⟨hheights ▸ Statement.interactionsFit_upTo_of_checks hchk hrow hN hp,
    witness, rfl, rfl, hc, (balanced_upTo_iff witness N).2 hb⟩)

open scoped Classical in
/-- **The block verifier, up to the ensemble's spec.** `block_e2e` for an ensemble that is sound
in Clean's sense for counted pulls (`logUpUpTo N`, every ensemble since counted pulls), with
heights that pass the statement's checks (`Statement.lean`): if the public input fails the
ensemble's `Spec` (and its heights meet `Assumptions`), the block verifier accepts for at most
the fraction of `block_e2e` of its challenges. -/
theorem spec_e2e [Fintype K] [DecidableEq K] (busId : String → F)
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
    {N : ℕ} {Assumptions : PublicIO F → List ℕ → Prop} {Spec : PublicIO F → Prop}
    (hsound : ens.Soundness (Balance.logUpUpTo N) Assumptions Spec) {numVars : List ℕ}
    (hchk : Statement.HeightChecks numVars) {b : Component F → ℕ} {V : ℕ}
    (hrow : Statement.TableBound ens b V) (hN : 1 ≤ N)
    (hp : (V + 2 ^ Statement.maxTableVars * (ens.tables.map b).sum) * N < ringChar F)
    (hheights : witness.heights = Statement.heightsOf numVars)
    (hassm : Assumptions witness.publicInput witness.heights) (hspec : ¬ Spec witness.publicInput) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Omega (ly g) K) =>
        OutputCheck ly loc comp rows num den pr s out c.1 c.2.1 c.2.2 ∧
        ∀ g, GroupAcc (consC ly comp rows g) (num g) (den g) (loc g) (pr g) (d g) (hn g) c.1
          c.2.1 (c.2.2 g)).card * Fintype.card K ≤
      ((Fintype.card { k // cls k = none } * L + Fintype.card { k // cls k = none }) +
          (m + ∑ g, ((Fintype.card { k // cls k = some g } * L +
            Fintype.card { k // cls k = some g }) +
            restBound (ly g) (consC ly comp rows g) (num g) (den g) (d g) (Lc g)))) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Omega (ly g) K))) :=
  block_e2e ly loc comp rows num den pr busId hbus L hL witness cls hlookups hcover m hm d hn hdeg
    hsteps hpad Lc hcut lslot hlplaced hbusC hpub hcls gslot hgplaced
    (not_valid_of_not_spec hsound hchk hrow hN hp witness hheights hassm hspec)

end LambdaVM.Verifier.EndToEnd
