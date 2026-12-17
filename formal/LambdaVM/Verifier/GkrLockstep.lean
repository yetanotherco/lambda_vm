module

public import LambdaVM.Verifier.Gkr
public import LambdaVM.Verifier.Batch

@[expose] public section

/-!
# GKR in lockstep

The block verifier does not run `Gkr.lean`'s protocol tree by tree. It runs the trees of a bin
together (`crypto/multilinear/src/gkr_lockstep.rs`). The trees keep their own heights and are
aligned at the root: step `i` starts with a claim on layer `ℓ` of every tree still descending
(the *active* trees, those with more than `ℓ` input variables), all at the same point `P`. The
step draws `μ` and runs one sumcheck for all of them, combined with `μ^{2a}, μ^{2a+1}`:

`Σ_a μ^{2a} · p̄_a + μ^{2a+1} · q̄_a = Σ_x eq(P, x) · Σ_a [μ^{2a} · N_a(x) + μ^{2a+1} · D_a(x)]`.

At the sumcheck's point `ρ` every active tree sends its halves (`Sent`) and the verifier checks
the relation with them (`stepAccepts`). It draws `c₁, c₂`, and each tree is left with a claim on
the layer it descended to (`nextClaim`). Every challenge is shared, so all the trees still
descending are at the same point again.

**How a tree descends** (`Relation`). Under `GkrLadder::Single` every tree descends one layer
(`Gkr.lean`'s relation, degree 3, one `Halves`, the point `(c₁, ρ)`). Under `GkrLadder::Double`,
the default today (`B3_BASE_GKR_DEFAULT` in `format.rs`; #1096 makes it `DoubleC2`, the same
relations), a step descends two layers: the tree sends
the halves `h₀, h₁` of layer `ℓ + 2` at `(b₂, ρ)`, `b₂ = 0, 1`, their fractions `(N_b, D_b)` are
layer `ℓ + 1`, and layer `ℓ` is their fold `(N₀D₁ + N₁D₀, D₀D₁)` (degree 5). The claim left is
on layer `ℓ + 2` at `(c₁, c₂, ρ)`: the line through each half at `c₁`, then the line through the
two at `c₂` (`plane`). A tree of odd height takes the one-layer relation in the step that reaches
its leaves. A step may mix both (`ladder_steps` in Rust); its degree is the largest.

**Where a tree leaves.** Each step replaces the point by `(c₁[, c₂], ρ)`, with `ρ` the step's
new sumcheck point, so a tree that reaches its leaves keeps the point of that step, not a suffix
of the final point (`descend` in Rust records it as the tree's input claim).

* `step_sound`: if some active tree's claim is false, the step accepts and leaves only true
  claims for at most a fraction `((2A − 1) + ℓ · deg + lay) / |K|` of its challenges: the
  batching (`Batch.card_pairs_zero_le`), the sumcheck's `ℓ` rounds of degree `deg`, and the line
  or plane through the values sent (`card_next_le`), `lay` the most layers a tree descends. With
  one tree and one layer it is `1 + 3ℓ + 1`, `Gkr.layer_sound`'s bound;
* `step_complete`: true claims and the honest prover (`honest`) pass every challenge and leave
  true claims;
* `chain_sound`, `chain_complete`: the steps in sequence, each with its own challenges; the
  bounds add up;
* `ladder_sound`, `ladder_complete`: the steps of a ladder, with the bound
  `Σ_i ((2|A_i| − 1) + ℓ_i · deg_i + lay_i) / |K|`.

The model always draws `c₂`, as `DoubleC2` does; `Double` draws it only in a step with a
two-layer relation. A one-layer
relation does not read it, so the bound of a step with only one-layer relations counts `c₁`
alone.

What is not modelled: the schedule (which trees are active in step `i`, how each descends, the
common point's length) is a parameter of `ladder_sound`, and so is how the claims the verifier
holds before a step are those the previous step left (`hbad`, `hnext`). `ladder_steps` in Rust
derives both from the trees' heights alone. Under `GkrPack::Chunks` (the default) a table is
cut into several trees, each a tree here; `Chunks.lean` combines their leaf claims. #1096 (open)
changes the ladder's schedule and the transcript's labels, not the relations of a step: the
schedule is a parameter here and the theorems count challenges, so they hold for both. Fiat-Shamir
is not modelled.
-/

namespace LambdaVM.Verifier.GkrLockstep

open Finset Fixed Sumcheck Gkr Batch

variable {K : Type} [Field K]

/-! ## How a tree descends -/

/-- How a tree descends in a step (`Relation` in Rust). -/
inductive Relation
  | single
  | double
  deriving DecidableEq

namespace Relation

/-- The layers it descends. -/
def layers : Relation → ℕ
  | single => 1
  | double => 2

/-- The degree of its round polynomial, `eq(P, ·)` included. -/
def degree : Relation → ℕ
  | single => 3
  | double => 5

end Relation

/-- A layer of `2ⁿ` values. -/
abbrev Layer (K : Type) (n : ℕ) : Type := (Fin n → Bool) → K

/-- The numerators of layer `ℓ`, from those of the layer the tree descends to. -/
def upP : (r : Relation) → {ℓ : ℕ} → Layer K (ℓ + r.layers) → Layer K (ℓ + r.layers) →
    Layer K ℓ
  | .single, _, p, q => foldP p q
  | .double, _, p, q => foldP (foldP p q) (foldQ q)

/-- The denominators of layer `ℓ`, from those of the layer the tree descends to. -/
def upQ : (r : Relation) → {ℓ : ℕ} → Layer K (ℓ + r.layers) → Layer K ℓ
  | .single, _, q => foldQ q
  | .double, _, q => foldQ (foldQ q)

/-- What a tree sends at the end of a step: one `Halves`, or two (`h₀`, `h₁`). -/
def Sent (K : Type) : Relation → Type
  | .single => Halves K
  | .double => Halves K × Halves K

/-- One `Halves`' fraction: `(p_lo · q_hi + p_hi · q_lo, q_lo · q_hi)`. -/
def frac (h : Halves K) : K × K := (h.pLo * h.qHi + h.pHi * h.qLo, h.qLo * h.qHi)

/-- The fraction of layer `ℓ` the values sent give: one `Halves`' fraction, or the fold of the
two (`double_fraction` in Rust). -/
def Sent.frac : (r : Relation) → Sent K r → K × K
  | .single, h => GkrLockstep.frac h
  | .double, (h₀, h₁) =>
    ((GkrLockstep.frac h₀).1 * (GkrLockstep.frac h₁).2 +
        (GkrLockstep.frac h₁).1 * (GkrLockstep.frac h₀).2,
      (GkrLockstep.frac h₀).2 * (GkrLockstep.frac h₁).2)

/-- What the honest prover sends at `x`: the extensions of the halves, or of the quarters, of the
layer below. `h_b` is `b₂ = b`, and in it `lo`/`hi` is `b₁`. -/
def trueSent : (r : Relation) → {ℓ : ℕ} → Layer K (ℓ + r.layers) → Layer K (ℓ + r.layers) →
    (Fin ℓ → K) → Sent K r
  | .single, ℓ, p, q, x => (⟨mle ℓ (lo p) x, mle ℓ (hi p) x, mle ℓ (lo q) x, mle ℓ (hi q) x⟩ :
      Halves K)
  | .double, ℓ, p, q, x =>
    ((⟨mle ℓ (lo (lo p)) x, mle ℓ (lo (hi p)) x, mle ℓ (lo (lo q)) x, mle ℓ (lo (hi q)) x⟩ :
        Halves K),
      (⟨mle ℓ (hi (lo p)) x, mle ℓ (hi (hi p)) x, mle ℓ (hi (lo q)) x, mle ℓ (hi (hi q)) x⟩ :
        Halves K))

/-- On the rows the honest values give the layer above. -/
lemma frac_trueSent_bool : ∀ (r : Relation) {ℓ : ℕ} (p q : Layer K (ℓ + r.layers))
    (b : Fin ℓ → Bool),
    Sent.frac r (trueSent r p q (boolPoint b)) = (upP r p q b, upQ r q b)
  | .single, _, p, q, b => by
    simp only [Sent.frac, trueSent, frac, mle_bool, upP, upQ, foldP, foldQ]
  | .double, _, p, q, b => by
    simp only [Sent.frac, trueSent, frac, mle_bool, upP, upQ, foldP, foldQ, lo, hi]

/-- The relation's degree in each variable, `eq(P, ·)` included. -/
lemma degreeLE_trueSent : ∀ (r : Relation) {ℓ : ℕ} (p q : Layer K (ℓ + r.layers))
    (P : Fin ℓ → K) (wp wq : K),
    DegreeLE r.degree ℓ (fun x => eqw ℓ P x *
      (wp * (Sent.frac r (trueSent r p q x)).1 + wq * (Sent.frac r (trueSent r p q x)).2))
  | .single, ℓ, p, q, P, wp, wq => by
    have hN := ((DegreeLE.mle ℓ (lo p)).mul (DegreeLE.mle ℓ (hi q))).add
      ((DegreeLE.mle ℓ (hi p)).mul (DegreeLE.mle ℓ (lo q)))
    have hD := (DegreeLE.mle ℓ (lo q)).mul (DegreeLE.mle ℓ (hi q))
    exact (degreeLE_eqw ℓ P).mul ((hN.const_mul wp).add (hD.const_mul wq))
  | .double, ℓ, p, q, P, wp, wq => by
    have hN : ∀ (a b c d : Layer K ℓ), DegreeLE (1 + 1) ℓ
        (fun x => mle ℓ a x * mle ℓ d x + mle ℓ b x * mle ℓ c x) := fun a b c d =>
      ((DegreeLE.mle ℓ a).mul (DegreeLE.mle ℓ d)).add ((DegreeLE.mle ℓ b).mul (DegreeLE.mle ℓ c))
    have hD : ∀ (c d : Layer K ℓ), DegreeLE (1 + 1) ℓ (fun x => mle ℓ c x * mle ℓ d x) :=
      fun c d => (DegreeLE.mle ℓ c).mul (DegreeLE.mle ℓ d)
    have hNum := ((hN (lo (lo p)) (lo (hi p)) (lo (lo q)) (lo (hi q))).mul
        (hD (hi (lo q)) (hi (hi q)))).add
      ((hN (hi (lo p)) (hi (hi p)) (hi (lo q)) (hi (hi q))).mul (hD (lo (lo q)) (lo (hi q))))
    have hDen := (hD (lo (lo q)) (lo (hi q))).mul (hD (hi (lo q)) (hi (hi q)))
    exact (degreeLE_eqw ℓ P).mul ((hNum.const_mul wp).add (hDen.const_mul wq))

/-- A tree's share of the step's sum: over the rows it adds up to the claim on layer `ℓ`, the
numerator weighted with `wp` and the denominator with `wq`. -/
lemma cubeSum_trueSent (r : Relation) {ℓ : ℕ} (p q : Layer K (ℓ + r.layers)) (P : Fin ℓ → K)
    (wp wq : K) :
    cubeSum ℓ (fun x => eqw ℓ P x *
      (wp * (Sent.frac r (trueSent r p q x)).1 + wq * (Sent.frac r (trueSent r p q x)).2)) =
      wp * mle ℓ (upP r p q) P + wq * mle ℓ (upQ r q) P := by
  rw [cubeSum_eqw_mul, ← mle_lin]
  congr 1
  funext b
  rw [frac_trueSent_bool]

/-! ## The claim a tree is left with -/

/-- `(1 − c) · x + c · y`. -/
def line (c x y : K) : K := (1 - c) * x + c * y

/-- The point a tree descends to: `(c₁, ρ)`, or `(c₁, c₂, ρ)`. -/
def nextPoint : (r : Relation) → {ℓ : ℕ} → K → K → (Fin ℓ → K) → Fin (ℓ + r.layers) → K
  | .single, _, c₁, _, ρ => Fin.cons c₁ ρ
  | .double, _, c₁, c₂, ρ => Fin.cons c₁ (Fin.cons c₂ ρ)

/-- Through four values of a quarter, `(lo₀, hi₀)` of `h₀` and `(lo₁, hi₁)` of `h₁`: the line at
`c₁` through each half, then the line at `c₂` through the two (`plane` in Rust). -/
def plane (c₁ c₂ lo₀ hi₀ lo₁ hi₁ : K) : K := line c₂ (line c₁ lo₀ hi₀) (line c₁ lo₁ hi₁)

/-- The claim the values sent leave: the numerator and the denominator, on the layer the tree
descends to, at `nextPoint`. -/
def nextVal : (r : Relation) → Sent K r → K → K → K × K
  | .single, h, c₁, _ => (line c₁ h.pLo h.pHi, line c₁ h.qLo h.qHi)
  | .double, (h₀, h₁), c₁, c₂ =>
    (plane c₁ c₂ h₀.pLo h₀.pHi h₁.pLo h₁.pHi, plane c₁ c₂ h₀.qLo h₀.qHi h₁.qLo h₁.qHi)

lemma nextVal_single {ℓ : ℕ} (p q : Layer K (ℓ + 1)) (c₁ : K) (ρ : Fin ℓ → K) :
    (line c₁ (mle ℓ (lo p) ρ) (mle ℓ (hi p) ρ), line c₁ (mle ℓ (lo q) ρ) (mle ℓ (hi q) ρ)) =
      (mle (ℓ + 1) p (Fin.cons c₁ ρ), mle (ℓ + 1) q (Fin.cons c₁ ρ)) := by
  rw [mle_cons p, mle_cons q]
  rfl

lemma nextVal_double {ℓ : ℕ} (p q : Layer K (ℓ + 1 + 1)) (c₁ c₂ : K) (ρ : Fin ℓ → K) :
    (plane c₁ c₂ (mle ℓ (lo (lo p)) ρ) (mle ℓ (lo (hi p)) ρ) (mle ℓ (hi (lo p)) ρ)
        (mle ℓ (hi (hi p)) ρ),
      plane c₁ c₂ (mle ℓ (lo (lo q)) ρ) (mle ℓ (lo (hi q)) ρ) (mle ℓ (hi (lo q)) ρ)
        (mle ℓ (hi (hi q)) ρ)) =
      (mle (ℓ + 1 + 1) p (Fin.cons c₁ (Fin.cons c₂ ρ)),
        mle (ℓ + 1 + 1) q (Fin.cons c₁ (Fin.cons c₂ ρ))) := by
  rw [mle_cons p, mle_cons q, mle_cons (lo p), mle_cons (hi p), mle_cons (lo q),
    mle_cons (hi q)]
  simp only [plane, line, Prod.mk.injEq]
  constructor <;> ring

/-- With the honest values the claim left is the extension of the layer below at
`nextPoint`. -/
lemma nextVal_trueSent : ∀ (r : Relation) {ℓ : ℕ} (p q : Layer K (ℓ + r.layers)) (c₁ c₂ : K)
    (ρ : Fin ℓ → K),
    nextVal r (trueSent r p q ρ) c₁ c₂ =
      (mle (ℓ + r.layers) p (nextPoint r c₁ c₂ ρ), mle (ℓ + r.layers) q (nextPoint r c₁ c₂ ρ))
  | .single, _, p, q, c₁, _, ρ => nextVal_single p q c₁ ρ
  | .double, _, p, q, c₁, c₂, ρ => nextVal_double p q c₁ c₂ ρ

omit [Field K] in
lemma halves_ne {s t : Halves K} (h : s ≠ t) :
    ¬ (s.pLo = t.pLo ∧ s.pHi = t.pHi) ∨ ¬ (s.qLo = t.qLo ∧ s.qHi = t.qHi) := by
  by_contra hc
  simp only [not_or, not_not] at hc
  obtain ⟨⟨h1, h2⟩, h3, h4⟩ := hc
  cases s
  cases t
  simp_all

open scoped Classical in
/-- Lines through different pairs, counted over `(c₁, c₂)`: they agree at one `c₁` at most,
whatever `c₂`. -/
lemma card_line_pair_le [Fintype K] {a b a' b' : K} (h : ¬ (a = a' ∧ b = b')) :
    (univ.filter fun c : K × K => line c.1 a b = line c.1 a' b').card * Fintype.card K ≤
      1 * Fintype.card (K × K) := by
  have h' := card_prod_mul_le (Fintype.card K) 1 0 (fun c : K × K => line c.1 a b = line c.1 a' b')
    (fun c₁ => line c₁ a b = line c₁ a' b')
    (Nat.mul_le_mul_right _ ((card_le_card fun c hc => ?_).trans (card_line_le h)))
    fun c₁ hc₁ => le_trans (Nat.mul_le_mul_right _ (card_le_card (t := ∅) fun y hy =>
      absurd (of_mem_filter' hy) hc₁)) (by simp)
  · simpa only [Fintype.card_prod] using h'
  · exact mem_filter' (of_mem_filter' (P := fun c₁ => line c₁ a b = line c₁ a' b') hc)

open scoped Classical in
/-- Planes through different quarters agree on at most a fraction `2 / |K|` of the
`(c₁, c₂)`. -/
lemma card_plane_le [Fintype K] {a₀ b₀ a₁ b₁ a₀' b₀' a₁' b₁' : K}
    (h : ¬ (a₀ = a₀' ∧ b₀ = b₀' ∧ a₁ = a₁' ∧ b₁ = b₁')) :
    (univ.filter fun c : K × K =>
        plane c.1 c.2 a₀ b₀ a₁ b₁ = plane c.1 c.2 a₀' b₀' a₁' b₁').card * Fintype.card K ≤
      2 * Fintype.card (K × K) := by
  have h' := card_prod_mul_le (Fintype.card K) 1 1
    (fun c : K × K => plane c.1 c.2 a₀ b₀ a₁ b₁ = plane c.1 c.2 a₀' b₀' a₁' b₁')
    (fun c₁ => line c₁ a₀ b₀ = line c₁ a₀' b₀' ∧ line c₁ a₁ b₁ = line c₁ a₁' b₁') ?_ ?_
  · simpa only [Fintype.card_prod] using h'
  · -- the two lines through the halves agree at one `c₁` at most
    refine Nat.mul_le_mul_right _ ?_
    by_cases h₀ : a₀ = a₀' ∧ b₀ = b₀'
    · have h₁ : ¬ (a₁ = a₁' ∧ b₁ = b₁') := fun h₁ => h ⟨h₀.1, h₀.2, h₁.1, h₁.2⟩
      refine (card_le_card fun c₁ hc => ?_).trans (card_line_le h₁)
      exact mem_filter' (of_mem_filter' hc).2
    · refine (card_le_card fun c₁ hc => ?_).trans (card_line_le h₀)
      exact mem_filter' (of_mem_filter' hc).1
  · -- at any other `c₁` the line at `c₂` goes through different values
    intro c₁ hc₁
    refine Nat.mul_le_mul_right _ ((card_le_card fun c₂ hc => ?_).trans (card_line_le hc₁))
    exact mem_filter' (of_mem_filter' (P := fun c₂ =>
      plane c₁ c₂ a₀ b₀ a₁ b₁ = plane c₁ c₂ a₀' b₀' a₁' b₁') hc)

omit [Field K] in
lemma quarters_ne {h₀ h₁ g₀ g₁ : Halves K} (h : (h₀, h₁) ≠ (g₀, g₁)) :
    ¬ (h₀.pLo = g₀.pLo ∧ h₀.pHi = g₀.pHi ∧ h₁.pLo = g₁.pLo ∧ h₁.pHi = g₁.pHi) ∨
      ¬ (h₀.qLo = g₀.qLo ∧ h₀.qHi = g₀.qHi ∧ h₁.qLo = g₁.qLo ∧ h₁.qHi = g₁.qHi) := by
  by_contra hc
  simp only [not_or, not_not] at hc
  obtain ⟨⟨h1, h2, h3, h4⟩, h5, h6, h7, h8⟩ := hc
  cases h₀
  cases h₁
  cases g₀
  cases g₁
  simp_all

open scoped Classical in
lemma card_next_single [Fintype K] {s t : Halves K} (h : s ≠ t) :
    (univ.filter fun c : K × K => nextVal .single s c.1 c.2 = nextVal .single t c.1 c.2).card *
        Fintype.card K ≤ 1 * Fintype.card (K × K) := by
  rcases halves_ne h with hp | hq
  · refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun c hc => ?_)) (card_line_pair_le hp)
    exact mem_filter' (congrArg Prod.fst (of_mem_filter' (P := fun c : K × K =>
      nextVal .single s c.1 c.2 = nextVal .single t c.1 c.2) hc))
  · refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun c hc => ?_)) (card_line_pair_le hq)
    exact mem_filter' (congrArg Prod.snd (of_mem_filter' (P := fun c : K × K =>
      nextVal .single s c.1 c.2 = nextVal .single t c.1 c.2) hc))

open scoped Classical in
lemma card_next_double [Fintype K] {s t : Halves K × Halves K} (h : s ≠ t) :
    (univ.filter fun c : K × K => nextVal .double s c.1 c.2 = nextVal .double t c.1 c.2).card *
        Fintype.card K ≤ 2 * Fintype.card (K × K) := by
  obtain ⟨h₀, h₁⟩ := s
  obtain ⟨g₀, g₁⟩ := t
  rcases quarters_ne h with hp | hq
  · refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun c hc => ?_)) (card_plane_le hp)
    exact mem_filter' (congrArg Prod.fst (of_mem_filter' (P := fun c : K × K =>
      nextVal .double (h₀, h₁) c.1 c.2 = nextVal .double (g₀, g₁) c.1 c.2) hc))
  · refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun c hc => ?_)) (card_plane_le hq)
    exact mem_filter' (congrArg Prod.snd (of_mem_filter' (P := fun c : K × K =>
      nextVal .double (h₀, h₁) c.1 c.2 = nextVal .double (g₀, g₁) c.1 c.2) hc))

open scoped Classical in
/-- **The line through the values sent.** If a tree sends values other than the honest ones,
the claim they leave agrees with the true one for at most a fraction `r.layers / |K|` of the
`(c₁, c₂)`: `1 / |K|` for the line (`c₂` unused), `2 / |K|` for the plane. -/
lemma card_next_le [Fintype K] : ∀ (r : Relation) {s t : Sent K r}, s ≠ t →
    (univ.filter fun c : K × K => nextVal r s c.1 c.2 = nextVal r t c.1 c.2).card *
      Fintype.card K ≤ r.layers * Fintype.card (K × K)
  | .single, _, _, h => card_next_single h
  | .double, _, _, h => card_next_double h

/-! ## One step -/

/-- The active trees of a step that starts on layer `ℓ`, in the caller's order: tree `a`
descends by `rel a` to the layer with numerators `p a` and denominators `q a`. -/
structure Trees (K : Type) (A ℓ : ℕ) where
  rel : Fin A → Relation
  p : (a : Fin A) → Layer K (ℓ + (rel a).layers)
  q : (a : Fin A) → Layer K (ℓ + (rel a).layers)

variable {A ℓ : ℕ}

/-- Tree `a`'s numerators on layer `ℓ`. -/
def Trees.upP (T : Trees K A ℓ) (a : Fin A) : Layer K ℓ := GkrLockstep.upP (T.rel a) (T.p a) (T.q a)

/-- Tree `a`'s denominators on layer `ℓ`. -/
def Trees.upQ (T : Trees K A ℓ) (a : Fin A) : Layer K ℓ := GkrLockstep.upQ (T.rel a) (T.q a)

/-- The claims the verifier holds when the step starts: every active tree's numerator and
denominator on layer `ℓ`, all at the same point. -/
structure Claims (K : Type) (A ℓ : ℕ) where
  point : Fin ℓ → K
  p : Fin A → K
  q : Fin A → K

/-- Tree `a`'s claim is true. -/
def Claims.Holds (cl : Claims K A ℓ) (T : Trees K A ℓ) (a : Fin A) : Prop :=
  cl.p a = mle ℓ (T.upP a) cl.point ∧ cl.q a = mle ℓ (T.upQ a) cl.point

/-- `Σ_a μ^{2a} · n_a + μ^{2a+1} · d_a`: the claimed sum on the claims, the relation on the
fractions (`step_relation` in Rust, its weights `challenge_powers(μ, 2|A|)`). -/
def combine (mu : K) (v : Fin A → K × K) : K :=
  ∑ a : Fin A, (mu ^ (2 * (a : ℕ)) * (v a).1 + mu ^ (2 * (a : ℕ) + 1) * (v a).2)

/-- What the prover does in a step: its sumcheck after `μ`, and every tree's values after `μ`
and the sumcheck's point. -/
structure StepStrategy (K : Type) [Field K] (A ℓ : ℕ) (rel : Fin A → Relation) where
  sumcheck : K → Strategy K ℓ
  sent : K → (Fin ℓ → K) → (a : Fin A) → Sent K (rel a)

/-- A step's challenges: `μ`, the sumcheck's point `ρ`, and `(c₁, c₂)`. -/
abbrev StepChal (K : Type) (ℓ : ℕ) : Type := K × (Fin ℓ → K) × (K × K)

/-- The verifier's check in a step: the sumcheck of degree `deg` for the claims combined with
`μ` ends in `eq(P, ρ)` times the relation on the values sent. -/
def stepAccepts (T : Trees K A ℓ) (cl : Claims K A ℓ) (s : StepStrategy K A ℓ T.rel) (deg : ℕ)
    (c : StepChal K ℓ) : Prop :=
  Sumcheck.Accepts deg (s.sumcheck c.1) (combine c.1 fun a => (cl.p a, cl.q a)) c.2.1
    (eqw ℓ cl.point c.2.1 * combine c.1 fun a => Sent.frac (T.rel a) (s.sent c.1 c.2.1 a))

/-- The claim tree `a` is left with, on the layer it descended to. -/
def nextClaim (T : Trees K A ℓ) (s : StepStrategy K A ℓ T.rel) (c : StepChal K ℓ) (a : Fin A) :
    Claim K (ℓ + (T.rel a).layers) where
  point := nextPoint (T.rel a) c.2.2.1 c.2.2.2 c.2.1
  p := (nextVal (T.rel a) (s.sent c.1 c.2.1 a) c.2.2.1 c.2.2.2).1
  q := (nextVal (T.rel a) (s.sent c.1 c.2.1 a) c.2.2.1 c.2.2.2).2

/-- The verifier accepts the step and every claim it is left with is true. -/
def StepAcceptsTrue (T : Trees K A ℓ) (cl : Claims K A ℓ) (s : StepStrategy K A ℓ T.rel)
    (deg : ℕ) (c : StepChal K ℓ) : Prop :=
  stepAccepts T cl s deg c ∧ ∀ a, (nextClaim T s c a).Holds (T.p a) (T.q a)

/-- The function the step's sumcheck is about. -/
def stepPoly (T : Trees K A ℓ) (P : Fin ℓ → K) (mu : K) (x : Fin ℓ → K) : K :=
  eqw ℓ P x * combine mu fun a => Sent.frac (T.rel a) (trueSent (T.rel a) (T.p a) (T.q a) x)

lemma stepPoly_eq (T : Trees K A ℓ) (P : Fin ℓ → K) (mu : K) :
    stepPoly T P mu = fun x => ∑ a : Fin A, eqw ℓ P x *
      (mu ^ (2 * (a : ℕ)) * (Sent.frac (T.rel a) (trueSent (T.rel a) (T.p a) (T.q a) x)).1 +
        mu ^ (2 * (a : ℕ) + 1) *
          (Sent.frac (T.rel a) (trueSent (T.rel a) (T.p a) (T.q a) x)).2) := by
  funext x
  simp only [stepPoly, combine, mul_sum]

lemma degreeLE_stepPoly (T : Trees K A ℓ) (P : Fin ℓ → K) (mu : K) {deg : ℕ}
    (hdeg : ∀ a, (T.rel a).degree ≤ deg) : DegreeLE deg ℓ (stepPoly T P mu) := by
  rw [stepPoly_eq]
  exact DegreeLE.sum univ fun a _ =>
    (degreeLE_trueSent (T.rel a) (T.p a) (T.q a) P _ _).mono (hdeg a)

/-- Over the rows the step's function adds up to the true claims, combined with `μ`. -/
lemma cubeSum_stepPoly (T : Trees K A ℓ) (P : Fin ℓ → K) (mu : K) :
    cubeSum ℓ (stepPoly T P mu) = combine mu fun a => (mle ℓ (T.upP a) P, mle ℓ (T.upQ a) P) := by
  rw [stepPoly_eq, cubeSum_sum]
  exact sum_congr rfl fun a _ => cubeSum_trueSent _ _ _ _ _ _

/-- A true claim left by the values sent: they leave the same claim as the honest ones. -/
lemma nextVal_eq_of_holds (T : Trees K A ℓ) (s : StepStrategy K A ℓ T.rel) (c : StepChal K ℓ)
    (a : Fin A) (h : (nextClaim T s c a).Holds (T.p a) (T.q a)) :
    nextVal (T.rel a) (s.sent c.1 c.2.1 a) c.2.2.1 c.2.2.2 =
      nextVal (T.rel a) (trueSent (T.rel a) (T.p a) (T.q a) c.2.1) c.2.2.1 c.2.2.2 := by
  rw [nextVal_trueSent]
  exact Prod.ext h.1 h.2

open scoped Classical in
/-- **Soundness of a lockstep step.** If the claim of some active tree is false, the verifier
accepts the step and is left with only true claims for at most a fraction
`((2A − 1) + ℓ · deg + lay) / |K|` of the challenges `(μ, ρ, c₁, c₂)`: the batching, the
sumcheck (`ℓ` rounds of degree `deg`, at least every tree's relation's), and the line or plane
through the values sent (`lay` at least every tree's layers: 1 if every relation is one-layer,
2 otherwise). -/
theorem step_sound [Fintype K] (T : Trees K A ℓ) (cl : Claims K A ℓ)
    (s : StepStrategy K A ℓ T.rel) (deg : ℕ) (hdeg : ∀ a, (T.rel a).degree ≤ deg)
    (lay : ℕ) (hlay : ∀ a, (T.rel a).layers ≤ lay) (hfalse : ∃ a, ¬ cl.Holds T a) :
    (univ.filter fun c : StepChal K ℓ => StepAcceptsTrue T cl s deg c).card * Fintype.card K ≤
      ((2 * A - 1) + (ℓ * deg + lay)) * Fintype.card (StepChal K ℓ) := by
  have h := card_prod_mul_le (Fintype.card K) (2 * A - 1) (ℓ * deg + lay)
    (fun c : StepChal K ℓ => StepAcceptsTrue T cl s deg c)
    (fun mu => ∑ a : Fin A, (mu ^ (2 * (a : ℕ)) * (cl.p a - mle ℓ (T.upP a) cl.point) +
      mu ^ (2 * (a : ℕ) + 1) * (cl.q a - mle ℓ (T.upQ a) cl.point)) = 0) ?_ fun mu hmu => ?_
  · simpa only [Fintype.card_prod] using h
  · -- the batching: few `μ` make the combined claim true
    refine Nat.mul_le_mul_right _ (Batch.card_pairs_zero_le _ _ ?_)
    obtain ⟨a, ha⟩ := hfalse
    refine ⟨a, ?_⟩
    by_contra hc
    simp only [not_or, not_not, sub_eq_zero] at hc
    exact ha hc
  · -- the sumcheck: its claim is false
    have h2 := card_prod_mul_le (Fintype.card K) (ℓ * deg) lay
      (fun rc : (Fin ℓ → K) × (K × K) => StepAcceptsTrue T cl s deg (mu, rc))
      (fun ρ => Sumcheck.Accepts deg (s.sumcheck mu) (combine mu fun a => (cl.p a, cl.q a)) ρ
        (stepPoly T cl.point mu ρ)) ?_ fun ρ hρ => ?_
    · simpa only [Fintype.card_prod] using h2
    · rw [card_point]
      refine Sumcheck.sound deg _ _ _ (degreeLE_stepPoly T cl.point mu hdeg) fun h' => hmu ?_
      rw [cubeSum_stepPoly] at h'
      have hdiff : ∑ a : Fin A, (mu ^ (2 * (a : ℕ)) * (cl.p a - mle ℓ (T.upP a) cl.point) +
          mu ^ (2 * (a : ℕ) + 1) * (cl.q a - mle ℓ (T.upQ a) cl.point)) =
          (combine mu fun a => (cl.p a, cl.q a)) -
            combine mu fun a => (mle ℓ (T.upP a) cl.point, mle ℓ (T.upQ a) cl.point) := by
        simp only [combine, ← sum_sub_distrib]
        exact sum_congr rfl fun a _ => by ring
      rw [hdiff, h', sub_self]
    · -- the sumcheck ended in another value: some tree sent other values than the honest ones
      by_cases hall : ∀ a, s.sent mu ρ a = trueSent (T.rel a) (T.p a) (T.q a) ρ
      · refine le_trans (Nat.mul_le_mul_right _ (card_le_card (t := ∅) fun c hc => ?_))
          (by simp)
        have hacc := (of_mem_filter' (P := fun c => StepAcceptsTrue T cl s deg (mu, ρ, c)) hc).1
        have hval : (eqw ℓ cl.point ρ * combine mu fun a => Sent.frac (T.rel a) (s.sent mu ρ a)) =
            stepPoly T cl.point mu ρ := by
          simp only [stepPoly, hall]
        dsimp only [stepAccepts] at hacc
        rw [hval] at hacc
        exact absurd hacc hρ
      · push Not at hall
        obtain ⟨a, ha⟩ := hall
        refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun c hc => ?_))
          ((card_next_le (T.rel a) ha).trans (Nat.mul_le_mul_right _ (hlay a)))
        exact mem_filter' (nextVal_eq_of_holds T s (mu, ρ, c) a
          ((of_mem_filter' (P := fun c => StepAcceptsTrue T cl s deg (mu, ρ, c)) hc).2 a))

/-- The honest prover of a step at the point `P`: the honest sumcheck, then the true values. -/
noncomputable def honest (T : Trees K A ℓ) (P : Fin ℓ → K) (deg : ℕ)
    (hdeg : ∀ a, (T.rel a).degree ≤ deg) : StepStrategy K A ℓ T.rel where
  sumcheck mu := Classical.choose (Sumcheck.complete deg (stepPoly T P mu)
    (degreeLE_stepPoly T P mu hdeg))
  sent _ ρ a := trueSent (T.rel a) (T.p a) (T.q a) ρ

/-- **Completeness of a lockstep step.** If every active tree's claim is true, the honest prover
is accepted at every challenge and leaves only true claims. -/
theorem step_complete (T : Trees K A ℓ) (cl : Claims K A ℓ) (deg : ℕ)
    (hdeg : ∀ a, (T.rel a).degree ≤ deg) (h : ∀ a, cl.Holds T a) (c : StepChal K ℓ) :
    StepAcceptsTrue T cl (honest T cl.point deg hdeg) deg c := by
  obtain ⟨mu, ρ, c₁, c₂⟩ := c
  refine ⟨?_, fun a => ?_⟩
  · have hc := Classical.choose_spec (Sumcheck.complete deg (stepPoly T cl.point mu)
      (degreeLE_stepPoly T cl.point mu hdeg)) ρ
    have hclaim : (combine mu fun a => (cl.p a, cl.q a)) = cubeSum ℓ (stepPoly T cl.point mu) := by
      rw [cubeSum_stepPoly]
      exact congrArg (combine mu) (funext fun a => Prod.ext (h a).1 (h a).2)
    rw [stepAccepts, hclaim]
    exact hc
  · have hv := nextVal_trueSent (T.rel a) (T.p a) (T.q a) c₁ c₂ ρ
    exact ⟨congrArg Prod.fst hv, congrArg Prod.snd hv⟩

/-! ## Steps in sequence

A ladder is a sequence of steps, each with its own challenges `X i`, drawn after the steps
before. The verifier holds claims between steps; `Good i c` says they are true after the first
`i` steps, at their challenges `c`. If a step that starts from a false claim is left with true
ones for few of its challenges, the whole sequence is, with the bounds added up. -/

/-- The challenges of the first `i` steps. -/
def Chals (X : ℕ → Type) : ℕ → Type
  | 0 => Unit
  | i + 1 => Chals X i × X i

instance instFintypeChals (X : ℕ → Type) [∀ i, Fintype (X i)] : (i : ℕ) → Fintype (Chals X i)
  | 0 => inferInstanceAs (Fintype Unit)
  | i + 1 => letI := instFintypeChals X i; inferInstanceAs (Fintype (Chals X i × X i))

/-- The verifier accepts the first `i` steps. -/
def AccAll {X : ℕ → Type} (Step : (i : ℕ) → Chals X i → X i → Prop) : (i : ℕ) → Chals X i → Prop
  | 0, _ => True
  | i + 1, (c, x) => AccAll Step i c ∧ Step i c x

/-- The verifier accepts the first `i` steps and the claims it holds after them are true. -/
def AccGood {X : ℕ → Type} (Step : (i : ℕ) → Chals X i → X i → Prop)
    (Good : (i : ℕ) → Chals X i → Prop) (i : ℕ) (c : Chals X i) : Prop :=
  AccAll Step i c ∧ Good i c

/-- Step `i` accepts and the claims after it are true. -/
def StepGood {X : ℕ → Type} (Step : (i : ℕ) → Chals X i → X i → Prop)
    (Good : (i : ℕ) → Chals X i → Prop) (i : ℕ) (c : Chals X i) (x : X i) : Prop :=
  Step i c x ∧ Good (i + 1) (c, x)

lemma card_chals_succ (X : ℕ → Type) [∀ i, Fintype (X i)] (i : ℕ) :
    Fintype.card (Chals X (i + 1)) = Fintype.card (Chals X i) * Fintype.card (X i) :=
  Fintype.card_prod (Chals X i) (X i)

open scoped Classical in
/-- **Steps in sequence.** If, whenever the claims after the first `i` steps are false, step `i`
accepts and leaves true claims for at most a fraction `ε i / |K|` of its challenges, then from a
false start the verifier accepts `L` steps and is left with true claims for at most a fraction
`Σ_{i<L} ε i / |K|` of all the challenges. -/
theorem chain_sound (X : ℕ → Type) [∀ i, Fintype (X i)] (q : ℕ)
    (Step : (i : ℕ) → Chals X i → X i → Prop) (Good : (i : ℕ) → Chals X i → Prop) (ε : ℕ → ℕ)
    (hstep : ∀ i c, AccAll Step i c → ¬ Good i c →
      (univ.filter (StepGood Step Good i c)).card * q ≤ ε i * Fintype.card (X i))
    (h0 : ¬ Good 0 ()) :
    ∀ L, (univ.filter (AccGood Step Good L)).card * q ≤
      (∑ i ∈ range L, ε i) * Fintype.card (Chals X L)
  | 0 => by
    rw [filter_eq_empty_iff.2 fun c _ hc => h0 hc.2]
    simp
  | L + 1 => by
    have h := card_prod_mul_le q (∑ i ∈ range L, ε i) (ε L)
      (AccGood Step Good (L + 1)) (AccGood Step Good L) (chain_sound X q Step Good ε hstep h0 L)
      fun c hc => ?_
    · rw [sum_range_succ, card_chals_succ]
      exact h
    · by_cases hacc : AccAll Step L c
      · refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun x hx => ?_))
          (hstep L c hacc fun hg => hc ⟨hacc, hg⟩)
        have hx' := of_mem_filter' (P := fun x => AccGood Step Good (L + 1) (c, x)) hx
        exact mem_filter' ⟨hx'.1.2, hx'.2⟩
      · rw [filter_eq_empty_iff.2 fun x _ hx => hacc hx.1.1]
        simp

/-- **Steps in sequence, completeness.** If from true claims every step accepts at every
challenge and leaves true claims, then from a true start every step is accepted and the claims
stay true. -/
theorem chain_complete {X : ℕ → Type} (Step : (i : ℕ) → Chals X i → X i → Prop)
    (Good : (i : ℕ) → Chals X i → Prop)
    (hstep : ∀ i c, Good i c → ∀ x, Step i c x ∧ Good (i + 1) (c, x)) (h0 : Good 0 ()) :
    ∀ L (c : Chals X L), AccAll Step L c ∧ Good L c
  | 0, () => ⟨trivial, h0⟩
  | L + 1, (c, x) =>
    have ih := chain_complete Step Good hstep h0 L c
    ⟨⟨ih.1, (hstep L c ih.2 x).1⟩, (hstep L c ih.2 x).2⟩

/-! ## The ladder

Step `i` has `A i` active trees on layer `ℓ i`, a round degree `deg i`, and the challenges
`StepChal K (ℓ i)`. What the trees and the claims are may depend on the challenges before
(`T i c`, `cl i c`), and so may the prover (`s i c`). How the claims of step `i + 1` come from
those step `i` leaves, and from the trees that left the ladder before, is the schedule's: it is
stated by `hbad` and `hnext`, with `Good i c` meaning every claim the verifier holds after `i`
steps is true. -/

open scoped Classical in
/-- **Soundness of the ladder.** If the claims on the roots are false, the verifier accepts
`L` steps and is left with true claims for at most a fraction
`Σ_{i<L} ((2 A_i − 1) + ℓ_i · deg_i + lay_i) / |K|` of the challenges. `hbad`: a false claim is one
of the next step's active trees', or stays false (a tree that left the ladder keeps its claim).
`hnext`: the claims after a step are true only if those it left are. -/
theorem ladder_sound [Fintype K] (A ℓ deg lay : ℕ → ℕ)
    (T : (i : ℕ) → Chals (fun j => StepChal K (ℓ j)) i → Trees K (A i) (ℓ i))
    (cl : (i : ℕ) → Chals (fun j => StepChal K (ℓ j)) i → Claims K (A i) (ℓ i))
    (s : (i : ℕ) → (c : Chals (fun j => StepChal K (ℓ j)) i) →
      StepStrategy K (A i) (ℓ i) (T i c).rel)
    (hdeg : ∀ i c a, ((T i c).rel a).degree ≤ deg i)
    (hlay : ∀ i c a, ((T i c).rel a).layers ≤ lay i)
    (Good : (i : ℕ) → Chals (fun j => StepChal K (ℓ j)) i → Prop)
    (hbad : ∀ i c, ¬ Good i c → (∃ a, ¬ (cl i c).Holds (T i c) a) ∨ ∀ x, ¬ Good (i + 1) (c, x))
    (hnext : ∀ i c x, Good (i + 1) (c, x) →
      ∀ a, (nextClaim (T i c) (s i c) x a).Holds ((T i c).p a) ((T i c).q a))
    (h0 : ¬ Good 0 ()) (L : ℕ) :
    (univ.filter (AccGood (fun i c x => stepAccepts (T i c) (cl i c) (s i c) (deg i) x) Good
        L)).card * Fintype.card K ≤
      (∑ i ∈ range L, ((2 * A i - 1) + (ℓ i * deg i + lay i))) *
        Fintype.card (Chals (fun j => StepChal K (ℓ j)) L) := by
  refine chain_sound _ _ _ Good _ (fun i c _ hg => ?_) h0 L
  rcases hbad i c hg with ⟨a, ha⟩ | hnone
  · refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun x hx => ?_))
      (step_sound (T i c) (cl i c) (s i c) (deg i) (hdeg i c) (lay i) (hlay i c) ⟨a, ha⟩)
    have hx' := of_mem_filter' (P := StepGood
      (fun i c x => stepAccepts (T i c) (cl i c) (s i c) (deg i) x) Good i c) hx
    exact mem_filter' ⟨hx'.1, hnext i c x hx'.2⟩
  · rw [filter_eq_empty_iff.2 fun x _ hx => hnone x hx.2]
    simp

/-- **Completeness of the ladder.** If the claims on the roots are true and every step's prover
is the honest one, every step is accepted at every challenge and the claims stay true. `hgood`:
true claims after `i` steps make the next step's claims true. `hlink`: if the claims a step
leaves are true, so are all the claims after it. -/
theorem ladder_complete (A ℓ deg : ℕ → ℕ)
    (T : (i : ℕ) → Chals (fun j => StepChal K (ℓ j)) i → Trees K (A i) (ℓ i))
    (cl : (i : ℕ) → Chals (fun j => StepChal K (ℓ j)) i → Claims K (A i) (ℓ i))
    (hdeg : ∀ i c a, ((T i c).rel a).degree ≤ deg i)
    (Good : (i : ℕ) → Chals (fun j => StepChal K (ℓ j)) i → Prop)
    (hgood : ∀ i c, Good i c → ∀ a, (cl i c).Holds (T i c) a)
    (hlink : ∀ i c x, Good i c →
      (∀ a, (nextClaim (T i c) (honest (T i c) (cl i c).point (deg i) (hdeg i c)) x a).Holds
        ((T i c).p a) ((T i c).q a)) → Good (i + 1) (c, x))
    (h0 : Good 0 ()) (L : ℕ) (c : Chals (fun j => StepChal K (ℓ j)) L) :
    AccAll (fun i c x => stepAccepts (T i c) (cl i c)
      (honest (T i c) (cl i c).point (deg i) (hdeg i c)) (deg i) x) L c ∧ Good L c :=
  chain_complete _ Good (fun i c hg x =>
    have hs := step_complete (T i c) (cl i c) (deg i) (hdeg i c) (hgood i c hg) x
    ⟨hs.1, hlink i c x hg hs.2⟩) h0 L c

end LambdaVM.Verifier.GkrLockstep
