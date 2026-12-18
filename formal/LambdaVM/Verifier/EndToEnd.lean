module

public import LambdaVM.Verifier.BlockWitness
public import LambdaVM.Verifier.Group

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
* The global leaves `classNum witness cls none` sit in the global trees of all the groups
  (`hgplaced`), each group's local leaves in its local trees (`hlplaced`).
* The global check is on every group's global outputs, sent on the group's fork
  (`globalOuts`): nonzero denominators and ratios adding up to zero.

`block_e2e`: **if the witness does not satisfy `witness.Constraints` and `witness.Balanced
Balance.logUp`, the block verifier accepts for at most a fraction
`((n · L + n) + m + Σ_g ((n_g · L + n_g) + restBound_g)) / |K|` of its challenges**, `n` the
global leaves, `n_g` group `g`'s local ones, `restBound_g` its bins' and sumcheck's bound.

With COMMIT the expected balance is what the tables owe it (`CommitWitness.lean`); this theorem
checks against zero.
-/

open LambdaVM.Verifier.Group LambdaVM.Verifier.BlockWitness

namespace LambdaVM.Verifier.EndToEnd

open Finset Fixed Sumcheck LogUp Air.Flat Zerocheck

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

open scoped Classical in
/-- **The block verifier, end to end.** The interactions of the witness are split into the
global class and the groups' local classes (`cls`), every channel has its own bus ID and arity
below `L`, no component uses Clean's lookups, and the groups' Rust tables cover the witness by
row and by component with at most `m` constraints each. Each group runs the verifier of
`Group.lean`: its tables have degree at most `d g`, every tree reaches its leaves within its
bin's steps, the chunks not built are padding, `Lc g` bounds the chunk bits; its local leaves
sit in its local trees, and the global leaves in the groups' global trees. Then if the witness
does not satisfy `witness.Constraints` and `witness.Balanced Balance.logUp`, the block verifier
accepts for at most a fraction `((n · L + n) + m + Σ_g ((n_g · L + n_g) + restBound_g)) / |K|`
of the challenges. -/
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
    (gslot : { k // cls k = none } →
      (x : GTree ly loc) × (Fin ((ly x.1).height (loc x.1) false x.2) → Bool))
    (hgplaced : ∀ αz β (αzg : G → K × K), Gkr.Placed
      (fun x : GTree ly loc => (ly x.1).height (loc x.1) false x.2)
      (fun x => (mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (αzg x.1)).leafP x.2.1 x.2.2)
      (fun x => (mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (αzg x.1)).leafQ x.2.1 x.2.2)
      (classNum witness cls none)
      (fun i => αz.2 - compress αz.1 (classMsg busId witness cls none i)) gslot)
    (hbad : ¬ (witness.Constraints ∧ witness.Balanced Balance.logUp)) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Omega (ly g) K) =>
        Group.OutCheck (globalOuts ly loc comp rows num den pr c.1 c.2.1 c.2.2) 0 ∧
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
    (fun αz β ω => Group.OutCheck (globalOuts ly loc comp rows num den pr αz β ω) 0)
    (fun αz β ω hc htrue => ?_) hbad
  -- on the true roots, the global check is LogUp on the global leaves
  refine (Gkr.passes_iff_rootsCheck (hgplaced αz β fun g => (ω g).1)).2 ?_
  have h : ∀ x : GTree ly loc, globalOuts ly loc comp rows num den pr αz β ω x =
      Gkr.root _ ((mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (ω x.1).1).leafP x.2.1 x.2.2)
        ((mkSides (ly x.1) (consC ly comp rows x.1) (num x.1) (den x.1) αz β
        (ω x.1).1).leafQ x.2.1 x.2.2) := fun x => htrue x.1 x.2
  simp only [Group.OutCheck, h] at hc
  exact hc

end LambdaVM.Verifier.EndToEnd
