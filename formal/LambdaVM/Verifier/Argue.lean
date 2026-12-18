module

public import LambdaVM.Verifier.FrontLoaded
public import LambdaVM.Verifier.Zerocheck
public import LambdaVM.Verifier.Gkr

@[expose] public section

/-!
# The group's constraint sumcheck

The block verifier closes a group's tables with one sumcheck
(`verify_argue_classed` in `crypto/stark/src/multilinear_table/batched.rs`, phase C). Each table
has `k` bus pairs: the global bus, and with local lookups (the default,
`B3_BASE_LOCAL_DEFAULT` in `prover/src/block_whir/format.rs`) the local one, `k = 2`. Before
this sumcheck, lockstep GKR (`GkrLockstep.lean`) has left each pair `i` of table `t` one claim
on the leaves of its tree, at a point `(s_{t,i}, ρ_{t,i})`: the first `b_{t,i}` coordinates index
the interaction, the last `n_t` the row (`claim_row_point` in `crypto/multilinear/src/logup.rs`);
a chunked table's claim is its chunks' combined (`Chunks.lean`). The verifier draws `ξ ∈ K^N`
(`N` the largest `n_t`), then `λ`, and runs the front-loaded sumcheck (`FrontLoaded.lean`) on

`Σ_t λ^{(2k+1)t} · [eq(ξ_{<n_t}, x) · C_t(x) +`
`  Σ_i (λ^{1+2i} · eq(ρ_{t,i}, x) · N_{t,i}(x) + λ^{2+2i} · eq(ρ_{t,i}, x) · D_{t,i}(x))]`

for the claim `Σ_t λ^{(2k+1)t} · Σ_i (λ^{1+2i} · p_{t,i} + λ^{2+2i} · q_{t,i})`, `(p_{t,i},
q_{t,i})` the leaf claim: stride 3 (`[C, N, D]`) for `k = 1`, 5 (`[C, N, D, N^L, D^L]`) for
`k = 2` (`rule_stride`, `table_weights`, `TablePairs::rule_powers`). A table with no interaction
in a class has zero sides there and the claim `(0, 0)`. Here `C_t` is the table's constraints
combined with `β` (`Zerocheck.combine`), and `N_{t,i}(x) = Σ_j eq(s_{t,i}, j) · num_{i,j}(x)`,
`D_{t,i}(x) = Σ_j eq(s_{t,i}, j) · den_{i,j}(x)` are the two sides of pair `i`'s interactions at
the row point `x`, weighted by the interaction weights (`claim_programs`; `weighted`). The
unused slots are `0/1` in Rust; here `num` and `den` are given on every slot, the padding
included. At the sumcheck's point `r` the verifier computes each table's rules from the column
values at `r_{<n_t}`, which WHIR opens: here they are the true ones (`Accepts`).

Why it closes both checks: over the rows, `eq(ξ_{<n_t}, ·) · C_t` adds up to the extension of
`C_t`'s values at `ξ_{<n_t}`, and `eq(ρ_{t,i}, ·) · N_{t,i}` to the extension of the tree's
leaves at `(s_{t,i}, ρ_{t,i})` (`cubeSum_rule`, `mle_leaves`). If a row breaks a constraint, the
first is not zero for most `ξ`; if a leaf claim is false, the second differs from it. Either way
one of the `(2k+1)T` errors is not zero. The group's sumcheck is the front-loaded sumcheck on
the `(2k+1)T` rules, rule `j` of table `t` at `λ^{(2k+1)t+j}` (`accepts_rules`: the padding is
linear), so `FrontLoaded.sound` bounds it: the combination is not zero for most `λ`, and then the
sumcheck's claim is false.

* `sound`: if some leaf claim is false or some table breaks its combined constraint on a row,
  the verifier accepts for at most a fraction `(N + ((2k+1)T − 1) + N · (d + 1)) / |K|` of the
  challenges `(ξ, λ, r)`;
* `sound_witness`: for a Clean witness whose tables are the group's, with `C_t` the combination
  with `β` of the component's constraints on the trace: the verifier accepts and either
  `witness.Constraints` fails or a leaf claim is false for at most a fraction
  `(m + N + ((2k+1)T − 1) + N · (d + 1)) / |K|` of the challenges `(β, ξ, λ, r)`;
* `complete`, `complete_witness`: true leaf claims and constraints that hold on every row are
  accepted at every challenge.

This is what `Gkr.lean` and `GkrLockstep.lean` take as given: their leaf claims are checked
here, against the columns' values at `r`. What is left as hypotheses: WHIR (the column values at
`r` are the committed columns' extensions) and Fiat-Shamir. The reads of a row's neighbour
(shifted factors and their claim reduction, `claim_reduce`) are not modelled: Clean's constraints
are on one row. The in-guest emitter and the recursion of #1096 are not modelled either. That
`num` and `den` hold the interactions of `Witness.lean`, one slot each with `0 / 1` padding, is
`BlockWitness.placed_leaves`.
-/

namespace LambdaVM.Verifier.Argue

open Finset Fixed Sumcheck FrontLoaded Batch

variable {K : Type} [Field K]

/-! ## A leaf claim as a sum over the rows -/

section Leaves

variable {b n : ℕ}

/-- The leaves of a tree: slot `i` of row `y` is `side i` at the row, the slot in the first `b`
variables (`input_layer`: "the interaction in the high variables"). -/
def leaves (side : (Fin b → Bool) → (Fin n → K) → K) : (Fin (b + n) → Bool) → K :=
  fun w => side (fun i => w (Fin.castAdd n i)) (boolPoint fun j => w (Fin.natAdd b j))

/-- A side of the interactions weighted by `eq(s, i)`, at the row point `x`. -/
def weighted (s : Fin b → K) (side : (Fin b → Bool) → (Fin n → K) → K) (x : Fin n → K) : K :=
  ∑ i : Fin b → Bool, eqw b s (boolPoint i) * side i x

/-- **A leaf claim is a sum over the rows.** The extension of the leaves at `(s, ρ)` is what
`eq(ρ, ·)` times the weighted side adds up to over the rows. -/
theorem mle_leaves (side : (Fin b → Bool) → (Fin n → K) → K) (pt : Fin (b + n) → K) :
    mle (b + n) (leaves side) pt =
      cubeSum n (fun x => eqw n (rowPt pt) x * weighted (slotPt pt) side x) := by
  have hrhs : (fun x => eqw n (rowPt pt) x * weighted (slotPt pt) side x) = fun x =>
      ∑ i : Fin b → Bool, eqw b (slotPt pt) (boolPoint i) * (eqw n (rowPt pt) x * side i x) := by
    funext x
    simp only [weighted, mul_sum]
    exact sum_congr rfl fun i _ => by ring
  rw [hrhs, cubeSum_sum, mle_append]
  refine sum_congr rfl fun i _ => ?_
  rw [cubeSum_const_mul, cubeSum_eqw_mul]
  congr 2
  funext y
  simp only [leaves, Fin.append_left, Fin.append_right]

lemma degreeLE_weighted {d : ℕ} (s : Fin b → K) {side : (Fin b → Bool) → (Fin n → K) → K}
    (h : ∀ i, DegreeLE d n (side i)) : DegreeLE d n (weighted s side) :=
  DegreeLE.sum univ fun i _ => (h i).const_mul _

end Leaves

/-! ## The tables -/

/-- A table's rules: its constraints (`none`) and the two sides of each of its `k` bus pairs
(`some (i, false)` the numerators, `some (i, true)` the denominators). -/
abbrev Rule (k : ℕ) : Type := Option (Fin k × Bool)

/-- A rule's power of `λ` within the table: `C` at `λ⁰`, pair `i` at `λ^{1+2i}` and `λ^{2+2i}`
(`TablePairs::rule_powers`: the global pair at `λ, λ²`, the local one at `λ³, λ⁴`). -/
def Rule.pow {k : ℕ} : Rule k → ℕ
  | none => 0
  | some (i, false) => 1 + 2 * (i : ℕ)
  | some (i, true) => 2 + 2 * (i : ℕ)

lemma Rule.pow_injective {k : ℕ} : Function.Injective (Rule.pow (k := k)) := by
  rintro (_ | ⟨i, _ | _⟩) (_ | ⟨j, _ | _⟩) h <;> simp only [Rule.pow] at h <;>
    first | rfl | omega | (rw [Fin.ext (by omega : (i : ℕ) = j)])

/-- The rules' stride: `2k + 1` (`rule_stride`: 3 without local lookups, 5 with them). -/
lemma Rule.pow_lt {k : ℕ} (o : Rule k) : o.pow < 2 * k + 1 := by
  rcases o with _ | ⟨i, _ | _⟩ <;> simp only [Rule.pow] <;> omega

/-- What the group's sumcheck knows of a table: its rows (`n` variables), its constraints
combined into one (`C`, at a row point), and its `k` bus pairs: pair `i`'s two sides, one per
slot of its tree (`b i` variables), at a row point. `k = 1` is the global bus alone; with local
lookups (the default, `B3_BASE_LOCAL_DEFAULT`) `k = 2`, the global pair then the local one. A
table with no interaction in a class has zero sides there and the claim `(0, 0)`. -/
structure Table (K : Type) (k : ℕ) where
  n : ℕ
  b : Fin k → ℕ
  C : (Fin n → K) → K
  num : (i : Fin k) → (Fin (b i) → Bool) → (Fin n → K) → K
  den : (i : Fin k) → (Fin (b i) → Bool) → (Fin n → K) → K

/-- The values a table's rules claim: `0` for the constraints, the leaf claim's `p` and `q` for
pair `i`. -/
def claimVal {k n : ℕ} {b : Fin k → ℕ} (cl : (i : Fin k) → Gkr.Claim K (b i + n)) :
    Rule k → K
  | none => 0
  | some (i, false) => (cl i).p
  | some (i, true) => (cl i).q

lemma sum_rule {k : ℕ} (f : Rule k → K) :
    ∑ o, f o = f none + ∑ i : Fin k, (f (some (i, false)) + f (some (i, true))) := by
  rw [Fintype.sum_option, Fintype.sum_prod_type]
  simp only [Fintype.sum_bool]
  exact congrArg _ (sum_congr rfl fun _ _ => add_comm _ _)

namespace Table

variable {k : ℕ} (tb : Table K k)

/-- A side of pair `i`: the numerators (`false`) or the denominators (`true`). -/
def side (i : Fin k) : Bool → (Fin (tb.b i) → Bool) → (Fin tb.n → K) → K
  | false => tb.num i
  | true => tb.den i

/-- The table's degrees: at most `d` in each variable. -/
def DegreeBound (d : ℕ) : Prop :=
  DegreeLE d tb.n tb.C ∧ ∀ i j, DegreeLE d tb.n (tb.num i j) ∧ DegreeLE d tb.n (tb.den i j)

/-- One leaf point per bus pair. -/
abbrev Points : Type := (i : Fin k) → Fin (tb.b i + tb.n) → K

/-- One rule: the zerocheck at `ξ`, or a side of pair `i` at its leaf point. -/
def part (ξ : Fin tb.n → K) (pt : tb.Points) : Rule k → (Fin tb.n → K) → K
  | none => fun x => eqw tb.n ξ x * tb.C x
  | some (i, e) => fun x => eqw tb.n (rowPt (pt i)) x * weighted (slotPt (pt i)) (tb.side i e) x

/-- The table's rules `[C, N_0, D_0, …]` at `[1, λ, λ², …]` (`table_rules` in Rust). -/
def rule (ξ : Fin tb.n → K) (pt : tb.Points) (lam : K) (x : Fin tb.n → K) : K :=
  ∑ o : Rule k, lam ^ o.pow * tb.part ξ pt o x

/-- The rules written out: `eq(ξ, x) · C(x) + Σ_i λ^{1+2i} · eq(ρ_i, x) · N_i(x) + λ^{2+2i} ·
eq(ρ_i, x) · D_i(x)`. -/
lemma rule_eq (ξ : Fin tb.n → K) (pt : tb.Points) (lam : K) (x : Fin tb.n → K) :
    tb.rule ξ pt lam x = eqw tb.n ξ x * tb.C x + ∑ i : Fin k,
      (lam ^ (1 + 2 * (i : ℕ)) *
          (eqw tb.n (rowPt (pt i)) x * weighted (slotPt (pt i)) (tb.num i) x) +
        lam ^ (2 + 2 * (i : ℕ)) *
          (eqw tb.n (rowPt (pt i)) x * weighted (slotPt (pt i)) (tb.den i) x)) := by
  rw [rule, sum_rule]
  simp [Rule.pow, part, side]

/-- What each rule adds up to over the rows: the extension of the constraint's values at `ξ`,
or the extension of pair `i`'s leaves at its leaf point. -/
def target (ξ : Fin tb.n → K) (pt : tb.Points) : Rule k → K
  | none => mle tb.n (fun w => tb.C (boolPoint w)) ξ
  | some (i, e) => mle (tb.b i + tb.n) (leaves (tb.side i e)) (pt i)

/-- The leaf claims `cl` are true of the table's trees. -/
def LeafHolds (cl : (i : Fin k) → Gkr.Claim K (tb.b i + tb.n)) : Prop :=
  ∀ i, (cl i).Holds (leaves (tb.num i)) (leaves (tb.den i))

/-- Every row satisfies the combined constraint. -/
def RowsZero : Prop := ∀ w, tb.C (boolPoint w) = 0

lemma degreeLE_part {d : ℕ} (h : tb.DegreeBound d) (ξ : Fin tb.n → K) (pt : tb.Points) :
    ∀ o, DegreeLE (d + 1) tb.n (tb.part ξ pt o)
  | none => by simpa [part, add_comm] using (degreeLE_eqw tb.n ξ).mul h.1
  | some (i, e) => by
    have hs : ∀ j, DegreeLE d tb.n (tb.side i e j) := fun j => by
      cases e
      · exact (h.2 i j).1
      · exact (h.2 i j).2
    simpa [part, add_comm] using (degreeLE_eqw tb.n _).mul (degreeLE_weighted _ hs)

lemma degreeLE_rule {d : ℕ} (h : tb.DegreeBound d) (ξ : Fin tb.n → K) (pt : tb.Points)
    (lam : K) : DegreeLE (d + 1) tb.n (tb.rule ξ pt lam) :=
  DegreeLE.sum univ fun o _ => (tb.degreeLE_part h ξ pt o).const_mul _

lemma cubeSum_part (ξ : Fin tb.n → K) (pt : tb.Points) :
    ∀ o, cubeSum tb.n (tb.part ξ pt o) = tb.target ξ pt o
  | none => cubeSum_eqw_mul _ _ _
  | some (_, _) => (mle_leaves _ _).symm

/-- What the table's rules add up to over the rows: the extension of the constraint's values at
`ξ`, and the extensions of each pair's leaves at its leaf point. -/
theorem cubeSum_rule (ξ : Fin tb.n → K) (pt : tb.Points) (lam : K) :
    cubeSum tb.n (tb.rule ξ pt lam) = ∑ o : Rule k, lam ^ o.pow * tb.target ξ pt o := by
  unfold rule
  simp only [cubeSum, ← cubeSum_part, mul_sum]
  exact sum_comm

end Table

/-! ## The sumcheck -/

section Sumcheck

variable {k T N : ℕ} (tb : Fin T → Table K k) (hn : ∀ t, (tb t).n ≤ N)
  (cl : (t : Fin T) → (i : Fin k) → Gkr.Claim K ((tb t).b i + (tb t).n))

/-- The claim the group's sumcheck starts from: `Σ_t λ^{(2k+1)t} · Σ_i (λ^{1+2i} · p_{t,i} +
λ^{2+2i} · q_{t,i})` (`TablePairs::claimed`, `table_weights`). -/
def claimed (lam : K) : K :=
  ∑ t : Fin T, lam ^ ((2 * k + 1) * (t : ℕ)) * ∑ o : Rule k, lam ^ o.pow * claimVal (cl t) o

/-- The challenges of the group's sumcheck: `ξ`, `λ`, then the sumcheck's point `r`. -/
abbrev Chal (K : Type) (N : ℕ) : Type := (Fin N → K) × K × (Fin N → K)

/-- The verifier accepts at `(ξ, λ, r)`, against a prover who plays `s ξ λ`: the front-loaded
sumcheck of degree `d + 1` on the tables' rules, weighted with `λ^{(2k+1)t}`, each at the prefix
of `ξ` and the table's leaf points. -/
def Accepts (d : ℕ) (s : (Fin N → K) → K → Strategy K N) (c : Chal K N) : Prop :=
  FrontLoaded.Accepts (fun t => (tb t).n) hn (d + 1) (fun t => c.2.1 ^ ((2 * k + 1) * (t : ℕ)))
    (fun t => (tb t).rule (prefixPt (hn t) c.1) (fun i => (cl t i).point) c.2.1) (s c.1 c.2.1)
    (claimed tb cl c.2.1) c.2.2

open scoped Classical in
/-- The extension of a nonzero column, at the prefix of `ξ`, vanishes for few `ξ`. -/
lemma card_prefix_zeros_le [Fintype K] {n N : ℕ} (h : n ≤ N) (g : (Fin n → Bool) → K)
    (hg : g ≠ 0) :
    (univ.filter fun ξ : Fin N → K => mle n g (prefixPt h ξ) = 0).card * Fintype.card K ≤
      n * Fintype.card K ^ N := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h
  have hcard : (univ.filter fun ξ : Fin (n + m) → K => mle n g (prefixPt h ξ) = 0).card =
      (univ.filter fun uv : (Fin n → K) × (Fin m → K) => mle n g uv.1 = 0).card := by
    rw [card_filter, card_filter, ← (Fin.appendEquiv n m).sum_comp]
    refine sum_congr rfl fun uv _ => ?_
    have : prefixPt h (Fin.appendEquiv n m uv) = uv.1 := by
      funext i
      simp only [prefixPt, Fin.appendEquiv_apply]
      rw [show Fin.castLE h i = Fin.castAdd m i from rfl, Fin.append_left]
    rw [this]
  have h' := card_prod_mul_le (Fintype.card K) n 0
    (fun uv : (Fin n → K) × (Fin m → K) => mle n g uv.1 = 0) (fun u => mle n g u = 0)
    (by
      rw [card_point]
      exact le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun _ h => h))
        (card_zeros_mul_le n g hg))
    fun u hu => by
      rw [card_filter_none' fun y hy => hu hy]
      simp
  rw [hcard]
  refine (Nat.mul_le_mul_right _ (card_filter_mono' fun _ h => h)).trans (h'.trans (le_of_eq ?_))
  rw [card_point, card_point, pow_add]
  ring

omit [Field K] in
lemma rules_injective {k T : ℕ} :
    Function.Injective fun x : Fin T × Rule k => (2 * k + 1) * (x.1 : ℕ) + x.2.pow := by
  rintro ⟨t, o⟩ ⟨t', o'⟩ h
  simp only at h
  have hdiv : ∀ (t : Fin T) (o : Rule k), ((2 * k + 1) * (t : ℕ) + o.pow) / (2 * k + 1) = t :=
    fun t o => by
      rw [add_comm, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt o.pow_lt, zero_add]
  have htt : (t : ℕ) = t' := by rw [← hdiv t o, ← hdiv t' o', h]
  have hoo : o.pow = o'.pow := by rw [htt] at h; omega
  rw [Fin.ext htt, Rule.pow_injective hoo]

omit [Field K] in
lemma rules_le {k T : ℕ} (t : Fin T) (o : Rule k) :
    (2 * k + 1) * (t : ℕ) + o.pow ≤ (2 * k + 1) * T - 1 := by
  have h1 := o.pow_lt
  have h2 : (2 * k + 1) * ((t : ℕ) + 1) ≤ (2 * k + 1) * T := Nat.mul_le_mul_left _ t.2
  rw [mul_add, mul_one] at h2
  omega

/-- The group's sumcheck is the front-loaded sumcheck on the rules, one function per rule `o` of
table `t`, with weight `λ^{(2k+1)t + o.pow}`: the padding is linear, so the batch is the same. -/
lemma accepts_rules (d : ℕ) (s : (Fin N → K) → K → Strategy K N) (ξ : Fin N → K) (lam : K)
    (r : Fin N → K) :
    FrontLoaded.Accepts (ι := Fin T × Rule k) (fun x => (tb x.1).n) (fun x => hn x.1) (d + 1)
        (fun x => lam ^ ((2 * k + 1) * (x.1 : ℕ) + x.2.pow))
        (fun x => (tb x.1).part (prefixPt (hn x.1) ξ) (fun i => (cl x.1 i).point) x.2) (s ξ lam)
        (∑ x : Fin T × Rule k, lam ^ ((2 * k + 1) * (x.1 : ℕ) + x.2.pow) * claimVal (cl x.1) x.2)
        r ↔
      Accepts tb hn cl d s (ξ, lam, r) := by
  have hS : (∑ x : Fin T × Rule k,
      lam ^ ((2 * k + 1) * (x.1 : ℕ) + x.2.pow) * claimVal (cl x.1) x.2) = claimed tb cl lam := by
    rw [claimed, Fintype.sum_prod_type]
    refine sum_congr rfl fun t _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun o _ => by rw [pow_add]; ring
  have hB : FrontLoaded.batched (ι := Fin T × Rule k) (fun x => (tb x.1).n) (fun x => hn x.1)
      (fun x => lam ^ ((2 * k + 1) * (x.1 : ℕ) + x.2.pow))
      (fun x => (tb x.1).part (prefixPt (hn x.1) ξ) (fun i => (cl x.1 i).point) x.2) r =
      FrontLoaded.batched (fun t => (tb t).n) hn (fun t => lam ^ ((2 * k + 1) * (t : ℕ)))
        (fun t => (tb t).rule (prefixPt (hn t) ξ) (fun i => (cl t i).point) lam) r := by
    simp only [FrontLoaded.batched, FrontLoaded.pad, Table.rule, sum_mul, mul_sum,
      Fintype.sum_prod_type]
    exact sum_congr rfl fun t _ => sum_congr rfl fun o _ => by rw [pow_add]; ring
  unfold FrontLoaded.Accepts Accepts
  rw [hS, hB]
  rfl

open scoped Classical in
/-- **Soundness of the group's sumcheck.** Every table has degree at most `d`. If some leaf
claim is false, or some table breaks its combined constraint on a row, the verifier accepts for
at most a fraction `(N + ((2k+1)T − 1) + N · (d + 1)) / |K|` of the challenges `(ξ, λ, r)`,
whatever the prover does after seeing `ξ` and `λ`. -/
theorem sound [Fintype K] (d : ℕ) (hdeg : ∀ t, (tb t).DegreeBound d)
    (s : (Fin N → K) → K → Strategy K N)
    (hbad : (∃ t, ¬ (tb t).LeafHolds (cl t)) ∨ ∃ t, ¬ (tb t).RowsZero) :
    (univ.filter (Accepts tb hn cl d s)).card * Fintype.card K ≤
      (N + (((2 * k + 1) * T - 1) + N * (d + 1))) *
        (Fintype.card K ^ N * (Fintype.card K * Fintype.card K ^ N)) := by
  -- the errors of the rules' claims, at `ξ`
  let v : (Fin N → K) → Fin T → Rule k → K := fun ξ t o =>
    (tb t).target (prefixPt (hn t) ξ) (fun i => (cl t i).point) o - claimVal (cl t) o
  have h := card_prod_mul_le (Fintype.card K) N (((2 * k + 1) * T - 1) + N * (d + 1))
    (Accepts tb hn cl d s) (fun ξ => ∀ t o, v ξ t o = 0) ?_ fun ξ hξ => ?_
  · simpa only [Fintype.card_prod, card_point] using h
  · -- few `ξ` make every error zero
    rw [card_point]
    rcases hbad with ⟨t, ht⟩ | ⟨t, ht⟩
    · rw [card_filter_none' fun ξ hξ => ht fun i =>
        ⟨(sub_eq_zero.1 (hξ t (some (i, false)))).symm,
          (sub_eq_zero.1 (hξ t (some (i, true)))).symm⟩]
      simp
    · have hg : (fun w => (tb t).C (boolPoint w)) ≠ 0 := fun h0 =>
        ht fun w => congrFun h0 w
      refine le_trans ?_ ((card_prefix_zeros_le (hn t) _ hg).trans
        (Nat.mul_le_mul_right _ (hn t)))
      refine Nat.mul_le_mul_right _ (card_filter_mono' fun ξ hξ => ?_)
      simpa [v, Table.target, claimVal] using hξ t none
  · -- for any other `ξ`: the front-loaded sumcheck on the rules, one function per rule
    simp only [not_forall] at hξ
    obtain ⟨t₀, o₀, ho₀⟩ := hξ
    have h2 := FrontLoaded.sound (ι := Fin T × Rule k) (fun x => (tb x.1).n) (fun x => hn x.1)
      (Nat.le_add_left 1 d) (fun x => (2 * k + 1) * (x.1 : ℕ) + x.2.pow)
      (rules_injective (k := k) (T := T)) ((2 * k + 1) * T - 1) (fun x => rules_le x.1 x.2)
      (fun x => (tb x.1).part (prefixPt (hn x.1) ξ) (fun i => (cl x.1 i).point) x.2)
      (fun x => (tb x.1).degreeLE_part (hdeg x.1) _ _ x.2) (fun x => claimVal (cl x.1) x.2)
      ⟨(t₀, o₀), fun h => ho₀ (by
        simp only [v]
        rw [← (tb t₀).cubeSum_part]
        exact sub_eq_zero.2 h)⟩ (s ξ)
    refine le_trans (Nat.mul_le_mul_right _ (card_filter_mono' fun lr hlr => ?_))
      (h2.trans (le_of_eq (by rw [Fintype.card_prod, card_point])))
    exact (accepts_rules tb hn cl d s ξ lr.1 lr.2).2 hlr

/-- **Completeness of the group's sumcheck.** If every leaf claim is true and every table's
combined constraint is zero on every row, the honest prover is accepted at every challenge. -/
theorem complete (d : ℕ) (hdeg : ∀ t, (tb t).DegreeBound d)
    (hleaf : ∀ t, (tb t).LeafHolds (cl t)) (hrows : ∀ t, (tb t).RowsZero) :
    ∃ s : (Fin N → K) → K → Strategy K N, ∀ c, Accepts tb hn cl d s c := by
  choose s hs using fun (ξ : Fin N → K) (lam : K) => FrontLoaded.complete (fun t => (tb t).n) hn
    (Nat.le_add_left 1 d) (fun t => lam ^ ((2 * k + 1) * (t : ℕ)))
    (fun t => (tb t).rule (prefixPt (hn t) ξ) (fun i => (cl t i).point) lam)
    (fun t => (tb t).degreeLE_rule (hdeg t) _ _ _)
  refine ⟨s, fun c => ?_⟩
  have hsum : claimed tb cl c.2.1 = ∑ t : Fin T, c.2.1 ^ ((2 * k + 1) * (t : ℕ)) *
      cubeSum (tb t).n ((tb t).rule (prefixPt (hn t) c.1) (fun i => (cl t i).point) c.2.1) := by
    refine sum_congr rfl fun t _ => ?_
    rw [Table.cubeSum_rule]
    refine congrArg _ (sum_congr rfl fun o _ => congrArg _ ?_)
    rcases o with _ | ⟨i, _ | _⟩
    · simp [Table.target, claimVal, hrows t _, mle_eq_sum]
    · exact (hleaf t i).1
    · exact (hleaf t i).2
  unfold Accepts
  rw [hsum]
  exact hs c.1 c.2.1 c.2.2

end Sumcheck

/-! ## A Clean witness

The tables of the group are Clean tables: table `t` is `tables t`, its trace `rows t`, and its
combined constraint is `Zerocheck.combine` of the component's constraints (`tableConstraints`)
with the challenge `β`. The interactions (`num`, `den`) and the leaf claims are given; the leaf
claims may depend on `β`, as GKR runs after it. -/

section Witness

open Air.Flat Zerocheck

variable {F : Type} [FiniteField F] [Algebra F K] {PublicIO : TypeMap} [ProvableType PublicIO]
  {ens : Ensemble F PublicIO} {k T N : ℕ} (tables : Fin T → Air.Flat.Table F) (n : Fin T → ℕ)
  (b : Fin T → Fin k → ℕ) (rows : (t : Fin T) → (Fin (n t) → Bool) → Array F)
  (num den : (t : Fin T) → (i : Fin k) → (Fin (b t i) → Bool) → (Fin (n t) → K) → K)

/-- Table `t` as the group's sumcheck sees it, at `β`. -/
def cleanTable (β : K) (t : Fin T) : Table K k where
  n := n t
  b := b t
  C := combine (tableConstraints (rows t) (tables t)) β
  num := num t
  den := den t

/-- The verifier accepts at `(β, ξ, λ, r)`, the leaf claims and the prover chosen after `β`. -/
def AcceptsWitness (hn : ∀ t, n t ≤ N)
    (cl : K → (t : Fin T) → (i : Fin k) → Gkr.Claim K (b t i + n t)) (d : ℕ)
    (s : K → (Fin N → K) → K → Strategy K N) (c : K × Chal K N) : Prop :=
  Accepts (cleanTable tables n b rows num den c.1) hn (cl c.1) d (s c.1) c.2

/-- Every leaf claim is true. -/
def LeavesHold (cl : (t : Fin T) → (i : Fin k) → Gkr.Claim K (b t i + n t)) : Prop :=
  ∀ t i, (cl t i).Holds (leaves (num t i)) (leaves (den t i))

/-- A witness that breaks `witness.Constraints` breaks a component constraint on a row of one of
the group's tables, as in `Zerocheck.sound_table`. -/
lemma exists_bad_row (witness : EnsembleWitness ens)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    (hcover : ∀ table ∈ witness.tables, ∃ t, tables t = table ∧
      ∀ row ∈ table.table, ∃ w, rows t w = row)
    (hbad : ¬ witness.Constraints) :
    ∃ t w, ∃ j : Fin (tables t).component.operations.constraints.length,
      tableConstraints (K := K) (rows t) (tables t) j (boolPoint w) ≠ 0 := by
  simp only [EnsembleWitness.Constraints, not_forall] at hbad
  obtain ⟨table, htable, hnot⟩ := hbad
  rw [constraints_iff_poly table
    (hlookups _ (EnsembleWitness.component_mem_tables_of_mem htable))] at hnot
  obtain ⟨t, rfl, hrows⟩ := hcover table htable
  simp only [PolyConstraints, not_forall] at hnot
  obtain ⟨row, hrow, e, he, hne⟩ := hnot
  obtain ⟨w, rfl⟩ := hrows row hrow
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem he
  refine ⟨t, w, ⟨j, hj⟩, ?_⟩
  rw [tableConstraints, constraintAt_bool (rows t) (tables t).data]
  exact fun h => hne ((algebraMap F K).injective (h.trans (map_zero _).symm))

/-- The verifier accepts and either `witness.Constraints` fails or some leaf claim is false. -/
def BadAccepts (witness : EnsembleWitness ens) (hn : ∀ t, n t ≤ N)
    (cl : K → (t : Fin T) → (i : Fin k) → Gkr.Claim K (b t i + n t)) (d : ℕ)
    (s : K → (Fin N → K) → K → Strategy K N) (c : K × Chal K N) : Prop :=
  AcceptsWitness tables n b rows num den hn cl d s c ∧
    ¬ (witness.Constraints ∧ LeavesHold n b num den (cl c.1))

open scoped Classical in
/-- **Soundness for a Clean witness.** No component uses Clean's lookups, every table of the
witness is one of the group's with every row in its trace, every table has at most `m`
constraints, of degree at most `d`, and interactions of degree at most `d`. Then the verifier
accepts and either `witness.Constraints` fails or some leaf claim is false for at most a
fraction `(m + N + ((2k+1)T − 1) + N · (d + 1)) / |K|` of the challenges `(β, ξ, λ, r)`.

`hcover` asks that each table of the witness be one of the group's, whole. It does not hold for a
block with several groups, a chip split into several tables (`LT[0]`, `LT[1]`), a table Rust omits
when empty, or `BITWISE` (one Rust table of `2^20` rows, one row per entry here).
`BlockWitness.Covers` covers by row and by component instead, and `BlockWitness` joins the
groups. -/
theorem sound_witness [Fintype K] (witness : EnsembleWitness ens)
    (hlookups : ∀ component ∈ ens.tables, component.operations.lookups = [])
    (hcover : ∀ table ∈ witness.tables, ∃ t, tables t = table ∧
      ∀ row ∈ table.table, ∃ w, rows t w = row)
    (hn : ∀ t, n t ≤ N) (m d : ℕ)
    (hm : ∀ t, (tables t).component.operations.constraints.length ≤ m)
    (hd : ∀ t, ∀ e ∈ (tables t).component.operations.constraints, degree e ≤ d)
    (hnum : ∀ t i j, DegreeLE d (n t) (num t i j)) (hden : ∀ t i j, DegreeLE d (n t) (den t i j))
    (cl : K → (t : Fin T) → (i : Fin k) → Gkr.Claim K (b t i + n t))
    (s : K → (Fin N → K) → K → Strategy K N) :
    (univ.filter (BadAccepts tables n b rows num den witness hn cl d s)).card *
        Fintype.card K ≤
      (m + (N + (((2 * k + 1) * T - 1) + N * (d + 1)))) *
        (Fintype.card K * (Fintype.card K ^ N * (Fintype.card K * Fintype.card K ^ N))) := by
  have hdeg : ∀ β t, (cleanTable tables n b rows num den β t).DegreeBound d := fun β t =>
    ⟨degreeLE_combine (fun j => (degreeLE_constraintAt (rows t) _).mono
      (hd t _ (List.getElem_mem _))) β, fun i j => ⟨hnum t i j, hden t i j⟩⟩
  have hcard : Fintype.card (Chal K N) =
      Fintype.card K ^ N * (Fintype.card K * Fintype.card K ^ N) := by
    simp only [Fintype.card_prod, card_point]
  by_cases hw : witness.Constraints
  · -- the constraints hold: a false leaf claim is caught
    have h := card_prod_mul_le (Fintype.card K) 0 (N + (((2 * k + 1) * T - 1) + N * (d + 1)))
      (BadAccepts tables n b rows num den witness hn cl d s) (fun _ => False) (by simp)
      fun β _ => ?_
    · refine h.trans (Nat.mul_le_mul (by omega) (le_of_eq ?_))
      rw [hcard]
    · rw [hcard]
      by_cases hl : LeavesHold n b num den (cl β)
      · rw [card_filter_none' fun c hc => hc.2 ⟨hw, hl⟩]
        simp
      · simp only [LeavesHold, not_forall] at hl
        obtain ⟨t, i, hti⟩ := hl
        refine le_trans ?_ (sound (cleanTable tables n b rows num den β) hn (cl β) d (hdeg β)
          (s β) (.inl ⟨t, fun h => hti (h i)⟩))
        exact Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc.1)
  · -- a constraint fails on a row: few `β` hide it, and elsewhere it is caught
    obtain ⟨t, w, j, hj⟩ := exists_bad_row (K := K) tables n rows witness hlookups hcover hw
    have h := card_prod_mul_le (Fintype.card K) m (N + (((2 * k + 1) * T - 1) + N * (d + 1)))
      (BadAccepts tables n b rows num den witness hn cl d s)
      (fun β => combine (tableConstraints (rows t) (tables t)) β (boolPoint w) = 0)
      (Nat.mul_le_mul_right _ (le_trans (card_filter_mono' fun _ h => h)
        ((card_combine_zero_le _ ⟨j, hj⟩).trans (hm t)))) fun β hβ => ?_
    · rw [hcard] at h
      exact h
    · rw [hcard]
      refine le_trans ?_ (sound (cleanTable tables n b rows num den β) hn (cl β) d (hdeg β)
        (s β) (.inr ⟨t, fun h0 => hβ (h0 w)⟩))
      exact Nat.mul_le_mul_right _ (card_filter_mono' fun c hc => hc.1)

/-- **Completeness for a Clean witness.** If the witness satisfies `witness.Constraints`, every
row of each trace is a row of its table, and the leaf claims are true at every `β`, the honest
prover is accepted at every challenge `(β, ξ, λ, r)`. -/
theorem complete_witness (witness : EnsembleWitness ens) (hgood : witness.Constraints)
    (hmem : ∀ t, tables t ∈ witness.tables) (hrows : ∀ t w, rows t w ∈ (tables t).table)
    (hn : ∀ t, n t ≤ N) (d : ℕ)
    (hd : ∀ t, ∀ e ∈ (tables t).component.operations.constraints, degree e ≤ d)
    (hnum : ∀ t i j, DegreeLE d (n t) (num t i j)) (hden : ∀ t i j, DegreeLE d (n t) (den t i j))
    (cl : K → (t : Fin T) → (i : Fin k) → Gkr.Claim K (b t i + n t))
    (hleaf : ∀ β, LeavesHold n b num den (cl β)) :
    ∃ s : K → (Fin N → K) → K → Strategy K N, ∀ c : K × Chal K N,
      AcceptsWitness tables n b rows num den hn cl d s c := by
  suffices h : ∀ β : K, ∃ s : (Fin N → K) → K → Strategy K N, ∀ c,
      Accepts (cleanTable tables n b rows num den β) hn (cl β) d s c by
    choose s hs using h
    exact ⟨s, fun c => hs c.1 c.2⟩
  intro β
  refine complete (cleanTable tables n b rows num den β) hn (cl β) d
    (fun t => ⟨degreeLE_combine (fun j => (degreeLE_constraintAt (rows t) _).mono
      (hd t _ (List.getElem_mem _))) β, fun i j => ⟨hnum t i j, hden t i j⟩⟩) (hleaf β)
    fun t (w : Fin (n t) → Bool) => ?_
  change combine (tableConstraints (rows t) (tables t)) β (boolPoint w) = 0
  refine sum_eq_zero fun j _ => ?_
  have h := ((constraints_iff (tables t)).1 (hgood (tables t) (hmem t))).1 (rows t w) (hrows t w)
    _ (List.getElem_mem j.2)
  rw [tableConstraints, constraintAt_bool (rows t) (tables t).data]
  change Expression.eval (Environment.fromArray (rows t w) (tables t).data) _ = 0 at h
  rw [Fin.getElem_fin, h, map_zero, mul_zero]

end Witness

end LambdaVM.Verifier.Argue
