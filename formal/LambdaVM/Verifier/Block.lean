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
* `pipeline_sound`: a group is a sequence of stages (the ladders' steps, the `s'`, the argue),
  each drawn after the ones before and with a prover that sees them; if the claims the verifier
  starts from are false, the group accepts for at most the sum of the stages' fractions. It is
  `GkrLockstep.chain_sound` with nothing asked after the last stage.
* `class_sound`: one class of buses. If its leaves do not balance and the verifier's check on
  the claimed roots, once they are the true roots, is the LogUp check (`Gkr.passes_iff_rootsCheck`),
  the verifier accepts for at most `(n · L + n) / |K| + ε / |K|`, `ε / |K|` the bound of what
  follows the draw of `(α, z)` when a root claim is false.
* `block_sound`: **the block.** If the global leaves do not balance, or some table's constraints
  fail on a row, the block is accepted for at most a fraction
  `((n · L + n) + m + Σ_g ε_g) / |K|` of the challenges `(α, z, β)` and the groups' own.

What is a parameter: the partition of the tables into groups and the trees into bins (they come
from the statement and the packing, and #1096 changes the packing); the ladder's schedule; and
how each group's claims and acceptance are those of `Argue`, `Chunks` and `GkrLockstep` on the
group's trees (`hgroup`). What is a hypothesis: WHIR and Fiat-Shamir. That the leaves are the
interactions of a Clean witness (`Witness.lean`, split into the global and local classes) and
that `Rows` is `witness.Constraints` are the next step (see the README).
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
/-- If the bad values of coordinate `t₀` are a fraction `a / q`, so are the bad points of the
product. -/
lemma card_coord_le {T : Type} [Fintype T] [DecidableEq T] {X : T → Type}
    [∀ t, Fintype (X t)] (q a : ℕ) (t₀ : T) (B : X t₀ → Prop)
    (hB : (univ.filter B).card * q ≤ a * Fintype.card (X t₀)) :
    (univ.filter fun f : (t : T) → X t => B (f t₀)).card * q ≤
      a * Fintype.card ((t : T) → X t) := by
  let e := Equiv.piSplitAt t₀ X
  have hcard : (univ.filter fun f : (t : T) → X t => B (f t₀)).card =
      (univ.filter fun x : X t₀ × ((j : { j // j ≠ t₀ }) → X j) => B x.1).card := by
    rw [card_filter, card_filter]
    exact Fintype.sum_equiv e _ _ fun f => rfl
  have h := card_prod_mul_le q a 0 (fun x : X t₀ × ((j : { j // j ≠ t₀ }) → X j) => B x.1) B hB
    fun x hx => by rw [card_filter_none' fun _ h => hx h]; simp
  rw [hcard, Fintype.card_congr e, Fintype.card_prod]
  simpa using h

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

open GkrLockstep in
open scoped Classical in
/-- **A group's stages in sequence.** Stage `i` draws `X i` after the stages before, and the
prover's moves may depend on them (`Step i c x`). `Good i c` says the claims the verifier holds
after `i` stages are true: on the roots before the first, the leaves after the ladders, the
leaf claims after the `s'`; nothing is asked after the last, the argue (`hlast`). If a stage that
starts from a false claim accepts and leaves true claims for at most a fraction `ε i / q` of its
challenges, a group whose root claims are false is accepted for at most `Σ_{i<L} ε i / q`. -/
theorem pipeline_sound (X : ℕ → Type) [∀ i, Fintype (X i)] (q : ℕ)
    (Step : (i : ℕ) → Chals X i → X i → Prop) (Good : (i : ℕ) → Chals X i → Prop) (ε : ℕ → ℕ)
    (hstep : ∀ i c, AccAll Step i c → ¬ Good i c →
      (univ.filter (StepGood Step Good i c)).card * q ≤ ε i * Fintype.card (X i))
    (h0 : ¬ Good 0 ()) (L : ℕ) (hlast : ∀ c, Good L c) :
    (univ.filter (AccAll Step L)).card * q ≤ (∑ i ∈ range L, ε i) * Fintype.card (Chals X L) := by
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => ?_))
    (chain_sound X q Step Good ε hstep h0 L)
  exact ⟨hc, hlast c⟩

/-! ## A class of buses -/

open LogUp

open scoped Classical in
/-- **One class of buses.** The class' leaves are the fractions `num i / (z − compress α (msg
i))` (`L` bounds the messages' length, distinct messages have distinct polynomials). The
verifier draws `(α, z)`, then the rest `y`. `Check` is its check on the claimed roots; once they
are the trees' true roots (`RootsTrue`) it is the LogUp check (`hcheck`, from
`Gkr.passes_iff_rootsCheck`). If a root claim is false, what follows accepts for at most a
fraction `ε / |K|` of the `y` (`hacc`: the ladders, the chunks and the argue). Then, if the
leaves do not balance, the verifier accepts for at most a fraction `((n · L + n) + ε) / |K|`. -/
theorem class_sound [Fintype K] [DecidableEq K] {ι : Type} [Fintype ι] (num : ι → K)
    (msg : ι → List K) (L : ℕ) (hlen : ∀ i, (msg i).length ≤ L)
    (hpoly : ∀ i j, msg i ≠ msg j → msgPoly (msg i) ≠ msgPoly (msg j))
    (hbal : ¬ Balanced num msg) {Y : Type} [Fintype Y] (Check RootsTrue : K × K → Prop)
    (Acc : K × K → Y → Prop) (ε : ℕ)
    (hcheck : ∀ αz, Check αz → RootsTrue αz → Passes num msg αz.1 αz.2)
    (hacc : ∀ αz, ¬ RootsTrue αz →
      (univ.filter (Acc αz)).card * Fintype.card K ≤ ε * Fintype.card Y) :
    (univ.filter fun c : (K × K) × Y => Check c.1 ∧ Acc c.1 c.2).card * Fintype.card K ≤
      ((Fintype.card ι * L + Fintype.card ι) + ε) *
        (Fintype.card (K × K) * Fintype.card Y) := by
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc))
    (card_prod_mul_le (Fintype.card K) _ ε (fun c : (K × K) × Y => Check c.1 ∧ Acc c.1 c.2)
      (fun αz : K × K => Passes num msg αz.1 αz.2) ?_ fun αz hαz => ?_)
  · rw [Fintype.card_prod, ← mul_assoc]
    exact Nat.mul_le_mul_right _ (LogUp.card_bad_challenges_le num msg L hlen hpoly hbal)
  · by_cases hc : Check αz
    · have hroots : ¬ RootsTrue αz := fun h => hαz (hcheck αz hc h)
      exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun y hy => hy.2))
        (hacc αz hroots)
    · rw [card_filter_none' fun y hy => hc hy.1]
      simp

/-! ## The block -/

section Block

variable {G : Type} [Fintype G] [DecidableEq G] {Ω : G → Type} [∀ g, Fintype (Ω g)]

open LogUp

open scoped Classical in
/-- **Soundness of the block verifier.** The global leaves are the fractions
`num i / (z − compress α (msg i))`. The verifier draws `(α, z)` and `β` once, then each group
`g` its own challenges `Ω g` on its own fork, with a prover that sees `(α, z, β)`:

* `Rows g β`: group `g`'s constraints, combined with `β`, vanish on every row of its tables; if
  some table's constraints fail on a row (`¬ RowsOK`), there is a group where few `β` hide it,
  at most `m` (`hrows`, from `Zerocheck.card_combine_zero_le`);
* `RootsTrue g αz β`: group `g`'s claimed global outputs are its trees' true roots;
* `Acc g αz β ω`: group `g` accepts. If its claims are false or a row of its tables fails
  (`¬ (RootsTrue ∧ Rows)`), it accepts for at most a fraction `ε g / |K|` of `Ω g` (`hgroup`:
  the pipeline of `pipeline_sound` with `chunks_stage`, `Argue.sound` and
  `GkrLockstep.ladder_sound`; a group with a local class adds `class_sound` for it);
* `Global αz β`: the global balance on the claimed outputs, which on the true roots is the LogUp
  check on the leaves (`hglobal`, `Gkr.passes_iff_rootsCheck` or, with COMMIT,
  `Gkr.check_iff_rootsCheck`).

If the leaves do not balance or some row fails, the block is accepted for at most a fraction
`((n · L + n) + m + Σ_g ε g) / |K|` of all the challenges. -/
theorem block_sound [Fintype K] [DecidableEq K] {ι : Type} [Fintype ι] (num : ι → K)
    (msg : ι → List K) (L : ℕ) (hlen : ∀ i, (msg i).length ≤ L)
    (hpoly : ∀ i j, msg i ≠ msg j → msgPoly (msg i) ≠ msgPoly (msg j))
    (RowsOK : Prop) (Rows : G → K → Prop) (m : ℕ)
    (hrows : ¬ RowsOK → ∃ g, (univ.filter (Rows g)).card ≤ m)
    (RootsTrue : G → K × K → K → Prop) (Acc : (g : G) → K × K → K → Ω g → Prop) (ε : G → ℕ)
    (hgroup : ∀ g αz β, ¬ (RootsTrue g αz β ∧ Rows g β) →
      (univ.filter (Acc g αz β)).card * Fintype.card K ≤ ε g * Fintype.card (Ω g))
    (Global : K × K → K → Prop)
    (hglobal : ∀ αz β, Global αz β → (∀ g, RootsTrue g αz β) → Passes num msg αz.1 αz.2)
    (hbad : ¬ (Balanced num msg ∧ RowsOK)) :
    (univ.filter fun c : (K × K) × K × ((g : G) → Ω g) =>
        Global c.1 c.2.1 ∧ ∀ g, Acc g c.1 c.2.1 (c.2.2 g)).card * Fintype.card K ≤
      ((Fintype.card ι * L + Fintype.card ι) + (m + ∑ g, ε g)) *
        (Fintype.card (K × K) * (Fintype.card K * Fintype.card ((g : G) → Ω g))) := by
  -- once a group's claims are false or a row of its tables fails, it bounds the block
  have hrest : ∀ αz β, (∃ g, ¬ (RootsTrue g αz β ∧ Rows g β)) →
      (univ.filter fun ω : (g : G) → Ω g => ∀ g, Acc g αz β (ω g)).card * Fintype.card K ≤
        (∑ g, ε g) * Fintype.card ((g : G) → Ω g) := by
    rintro αz β ⟨g, hg⟩
    refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun ω hω => hω g))
      (le_trans (card_coord_le (X := Ω) _ (ε g) g (Acc g αz β) (hgroup g αz β hg))
        (Nat.mul_le_mul_right _ (single_le_sum (fun g _ => Nat.zero_le (ε g)) (mem_univ g))))
  rw [← Fintype.card_prod K ((g : G) → Ω g)]
  refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc))
    (card_prod_mul_le (Fintype.card K) _ (m + ∑ g, ε g)
      (fun c : (K × K) × K × ((g : G) → Ω g) => Global c.1 c.2.1 ∧ ∀ g, Acc g c.1 c.2.1 (c.2.2 g))
      (fun αz : K × K => ¬ Balanced num msg ∧ Passes num msg αz.1 αz.2) ?_ fun αz hαz => ?_)
  · -- few `(α, z)` let unbalanced leaves pass
    rw [Fintype.card_prod, ← mul_assoc]
    by_cases hb : Balanced num msg
    · rw [card_filter_none' fun αz h => h.1 hb]
      simp
    · exact Nat.mul_le_mul_right _ (le_trans (card_filter_mono' fun αz h => h.2)
        (LogUp.card_bad_challenges_le num msg L hlen hpoly hb))
  · by_cases hR : RowsOK
    · -- the rows hold, so the leaves do not balance and do not pass: a root claim is false
      have hpass : ¬ Passes num msg αz.1 αz.2 := fun h => hαz ⟨fun hb => hbad ⟨hb, hR⟩, h⟩
      refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc))
        ((card_prod_mul_le (Fintype.card K) m (∑ g, ε g)
          (fun x : K × ((g : G) → Ω g) => Global αz x.1 ∧ ∀ g, Acc g αz x.1 (x.2 g))
          (fun _ => False) (by simp) fun β _ => ?_).trans (le_of_eq ?_))
      by_cases hgl : Global αz β
      · refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun ω h => h.2))
          (hrest αz β ?_)
        by_contra hall
        push Not at hall
        exact hpass (hglobal αz β hgl fun g => (hall g).1)
      · rw [card_filter_none' fun ω h => hgl h.1]
        simp
      · rw [Fintype.card_prod]
    · -- a row fails: few `β` hide it, and elsewhere its group catches it
      obtain ⟨g₀, hg₀⟩ := hrows hR
      refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc))
        ((card_prod_mul_le (Fintype.card K) m (∑ g, ε g)
          (fun x : K × ((g : G) → Ω g) => Global αz x.1 ∧ ∀ g, Acc g αz x.1 (x.2 g))
          (Rows g₀) (Nat.mul_le_mul_right _ hg₀) fun β hβ => ?_).trans (le_of_eq ?_))
      · exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun ω h => h.2))
          (hrest αz β ⟨g₀, fun h => hβ h.2⟩)
      · rw [Fintype.card_prod]

end Block

end LambdaVM.Verifier.Block
