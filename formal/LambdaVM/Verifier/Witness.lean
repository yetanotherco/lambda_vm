module

public import LambdaVM.Verifier.LogUp
public import Clean.Air.FlatEnsemble

@[expose] public section

/-!
# From the LogUp check to Clean's balance

`LogUp.lean` works with abstract leaves. Here the leaves are the interactions of a Clean
ensemble witness, the way the verifier builds them (`crypto/stark/src/multilinear_logup.rs`;
"From a row to a fraction" in `spec/logup.typ` of PR #1049):

* the numerator is the signed multiplicity with Rust's sign (`multilinear_logup.rs`): `+m` for a
  sender and `−m` for a receiver. `lean_diff` pairs a Rust sender with a Clean pull (a chip
  pulls a range check that BITWISE, a Clean push, serves), so the numerator is `−m` for a Clean
  push and `+m` for a Clean pull: minus Clean's `signedMult`. Balance does not see the sign,
  since negating every numerator keeps every sum zero;
* the message is the bus ID of the interaction's channel followed by the message's elements;
* the base field `F` (Goldilocks for the Lambda VM) sits inside the challenge field `K` (its
  cubic extension), where `α` and `z` are drawn.

`witness_balanced` and `balanced_of_witness_balanced` show that balance of these leaves is
Clean's balance on every channel, `witness.Balanced Balance.logUp`, once every channel has its
own bus ID. Together with
`LogUp.card_bad_challenges_le` this gives `card_bad_challenges_le`: **if the witness does not
balance in Clean's sense, the verifier's check passes for at most `(n · L + n) · |K|` challenge
pairs**, `n` the number of interactions and `L` one more than the largest channel arity.

That is the step from "the verifier's sum is zero" to the `Balanced` hypothesis of every
ensemble theorem in `Ensembles/`, proved rather than assumed. What remains assumed is that the
leaves the verifier sums are those of the committed tables (GKR, sumcheck and WHIR).
-/

namespace LambdaVM.Verifier

open LogUp Finset Air.Flat Polynomial

variable {F : Type} [FiniteField F] {K : Type} [Field K] [DecidableEq K] [Algebra F K]

/-! ## The leaves of a list of interactions -/

/-- The numerator of an interaction's leaf: its multiplicity with Rust's sign, `+` for a sender
(a Clean pull) and `−` for a receiver (a Clean push), in `K`. -/
def leafNum (i : Interaction F) : K := algebraMap F K (-i.signedMult)

/-- The message of an interaction's leaf: its channel's bus ID, then its message, in `K`. -/
def leafMsg (busId : String → F) (i : Interaction F) : List K :=
  (busId i.channel.name :: i.msg.toList).map (algebraMap F K)

omit [DecidableEq K] in
lemma length_leafMsg (busId : String → F) (i : Interaction F) :
    (leafMsg (K := K) busId i).length = i.channel.arity + 1 := by
  simp [leafMsg, i.same_size]

/-- A sum over the filtered list is a sum over the positions of the list. -/
lemma sum_map_filter_eq {α M : Type} [AddCommMonoid M] (l : List α) (p : α → Prop)
    [DecidablePred p] (f : α → M) :
    ((l.filter p).map f).sum = ∑ k : Fin l.length with p l[k], f l[k] := by
  rw [sum_filter, show (∑ k : Fin l.length, if p l[k] then f l[k] else 0) =
      (l.map fun x => if p x then f x else 0).sum from
        Fin.sum_univ_fun_getElem l fun x => if p x then f x else 0]
  induction l with
  | nil => simp
  | cons a l ih => by_cases ha : p a <;> simp [ha, ih]

variable (busId : String → F) (chans : List (RawChannel F))

/-- Every channel of `chans` has its own bus ID. -/
def DistinctBusIds : Prop := (chans.map fun c => busId c.name).Nodup

variable {busId chans}

omit [FiniteField F] in
lemma channel_eq_of_busId_eq (hbus : DistinctBusIds busId chans) {c c' : RawChannel F}
    (hc : c ∈ chans) (hc' : c' ∈ chans) (h : busId c.name = busId c'.name) : c = c' :=
  List.inj_on_of_nodup_map hbus hc hc' h

omit [DecidableEq K] in
/-- Distinct leaf messages have distinct polynomials: different bus IDs differ in the constant
coefficient, and one bus ID is one channel, hence one length. -/
lemma msgPoly_ne (hbus : DistinctBusIds busId chans) {i j : Interaction F}
    (hi : i.channel ∈ chans) (hj : j.channel ∈ chans)
    (hne : leafMsg (K := K) busId i ≠ leafMsg busId j) :
    msgPoly (leafMsg (K := K) busId i) ≠ msgPoly (leafMsg busId j) := by
  intro h
  have h0 : busId i.channel.name = busId j.channel.name := by
    have := congrArg (coeff · 0) h
    simpa [leafMsg] using (algebraMap F K).injective (by simpa [leafMsg] using this)
  have hc := channel_eq_of_busId_eq hbus hi hj h0
  exact hne (eq_of_msgPoly_eq (by simp [length_leafMsg, hc]) h)

omit [DecidableEq K] in
/-- The leaf message of an interaction on a channel of `chans` is the leaf message of channel `c`
and message `m` exactly when the interaction is on `c` and carries `m`. -/
lemma leafMsg_eq_iff (hbus : DistinctBusIds busId chans) {i : Interaction F} (hi : i.channel ∈ chans)
    {c : RawChannel F} (hc : c ∈ chans) (m : Array F) :
    leafMsg (K := K) busId i = (busId c.name :: m.toList).map (algebraMap F K) ↔
      (i.channel.name == c.name) = true ∧ i.msg = m := by
  simp only [leafMsg, List.map_inj_right (algebraMap F K).injective, List.cons.injEq, beq_iff_eq]
  constructor
  · rintro ⟨hid, hmsg⟩
    exact ⟨by rw [channel_eq_of_busId_eq hbus hi hc hid], Array.toList_inj.1 hmsg⟩
  · rintro ⟨hname, rfl⟩
    exact ⟨by rw [hname], rfl⟩

/-- The leaves carrying the leaf message of channel `c` and message `m` add up to minus Clean's
balance of `m` on `c`. -/
lemma sum_leaves_eq_balanceOf (hbus : DistinctBusIds busId chans) (l : List (Interaction F))
    (hl : ∀ i ∈ l, i.channel ∈ chans) {c : RawChannel F} (hc : c ∈ chans) (m : Array F) :
    ∑ k : Fin l.length with
        leafMsg (K := K) busId l[k] = (busId c.name :: m.toList).map (algebraMap F K),
      leafNum (K := K) l[k] =
    -algebraMap F K (balanceOf (l.filter (·.channel.name == c.name)) m) := by
  classical
  simp only [fun k : Fin l.length => leafMsg_eq_iff (K := K) hbus (hl l[k] (List.getElem_mem _)) hc m,
    leafNum]
  simp only [map_neg, sum_neg_distrib]
  rw [← map_sum (algebraMap F K), balanceOf, List.filter_filter,
    show (fun a : Interaction F => decide (a.msg = m) && a.channel.name == c.name) =
      fun a => decide ((a.channel.name == c.name) = true ∧ a.msg = m) by
        funext a; rw [Bool.and_comm, Bool.decide_and, Bool.decide_eq_true],
    sum_map_filter_eq]

/-- **Leaf balance is Clean's balance.** If the leaves of `l` balance message by message, then
on every channel of `chans` the interactions of `l` with that channel balance in Clean's sense. -/
theorem logUpBalanced_of_balanced (hbus : DistinctBusIds busId chans) (l : List (Interaction F))
    (hl : ∀ i ∈ l, i.channel ∈ chans)
    (hbal : Balanced (fun k : Fin l.length => leafNum (K := K) l[k])
      (fun k => leafMsg busId l[k]))
    {c : RawChannel F} (hc : c ∈ chans) :
    LogUpBalanced (l.filter (·.channel.name == c.name)) := by
  intro m
  have h := hbal ((busId c.name :: m.toList).map (algebraMap F K))
  rw [sum_leaves_eq_balanceOf hbus l hl hc m] at h
  exact (algebraMap F K).injective ((neg_eq_zero.1 h).trans (map_zero _).symm)

/-- And conversely: if every channel balances in Clean's sense, the leaves balance. A leaf
message no interaction carries has an empty sum; one that some interaction carries is the leaf
message of that interaction's channel and message. -/
theorem balanced_of_logUpBalanced (hbus : DistinctBusIds busId chans) (l : List (Interaction F))
    (hl : ∀ i ∈ l, i.channel ∈ chans)
    (hbal : ∀ c ∈ chans, LogUpBalanced (l.filter (·.channel.name == c.name))) :
    Balanced (fun k : Fin l.length => leafNum (K := K) l[k]) (fun k => leafMsg busId l[k]) := by
  classical
  intro M
  by_cases hM : ∃ k₀ : Fin l.length, leafMsg (K := K) busId l[k₀] = M
  · obtain ⟨k₀, rfl⟩ := hM
    have hc := hl l[k₀] (List.getElem_mem _)
    change ∑ k : Fin l.length with leafMsg (K := K) busId l[k] =
        (busId l[k₀].channel.name :: l[k₀].msg.toList).map (algebraMap F K), leafNum (K := K) l[k] = 0
    rw [sum_leaves_eq_balanceOf hbus l hl hc, hbal _ hc, map_zero, neg_zero]
  · exact sum_eq_zero fun k hk => absurd ⟨k, (mem_filter.1 hk).2⟩ hM

/-! ## The witness -/

variable [ComputableRingChar F] {PublicIO : TypeMap} [ProvableType PublicIO]
  {ens : Ensemble F PublicIO}

/-- The leaves the verifier sums for a witness: one per interaction of the witness, the
verifier's own interactions included. -/
noncomputable def witnessNum (witness : EnsembleWitness ens) :
    Fin witness.interactions.length → K :=
  fun k => leafNum witness.interactions[k]

noncomputable def witnessMsg (busId : String → F) (witness : EnsembleWitness ens) :
    Fin witness.interactions.length → List K :=
  fun k => leafMsg busId witness.interactions[k]

/-- A witness whose leaves balance balances on every channel, in Clean's sense. -/
theorem witness_balanced (hbus : DistinctBusIds busId ens.channels)
    (witness : EnsembleWitness ens)
    (hbal : Balanced (witnessNum (K := K) witness) (witnessMsg busId witness)) :
    witness.Balanced Balance.logUp := by
  intro c hc
  change LogUpBalanced (witness.interactionsWith c)
  rw [EnsembleWitness.interactionsWith_eq_filter_name hc]
  exact logUpBalanced_of_balanced hbus _
    (fun i hi => EnsembleWitness.channel_mem_of_mem_interactions hi) hbal hc

/-- Conversely, a witness that balances in Clean's sense has balanced leaves. -/
theorem balanced_of_witness_balanced (hbus : DistinctBusIds busId ens.channels)
    (witness : EnsembleWitness ens) (hbal : witness.Balanced Balance.logUp) :
    Balanced (witnessNum (K := K) witness) (witnessMsg busId witness) :=
  balanced_of_logUpBalanced hbus _ (fun i hi => EnsembleWitness.channel_mem_of_mem_interactions hi)
    fun c hc => by
      have h : LogUpBalanced (witness.interactionsWith c) := hbal c hc
      rwa [EnsembleWitness.interactionsWith_eq_filter_name hc] at h

/-- **Completeness of the verifier's LogUp check for a Clean witness.** A witness that balances
in Clean's sense passes the check at every `α, z` with no zero denominator. -/
theorem passes_of_witness_balanced (hbus : DistinctBusIds busId ens.channels)
    (witness : EnsembleWitness ens) (hbal : witness.Balanced Balance.logUp) (α z : K)
    (hz : ∀ k, z ≠ compress α (witnessMsg busId witness k)) :
    Passes (witnessNum witness) (witnessMsg busId witness) α z :=
  passes_of_balanced _ _ (balanced_of_witness_balanced hbus witness hbal) α z hz

open scoped Classical in
/-- **Soundness of the verifier's LogUp check for a Clean witness.** If the witness does not
balance in Clean's sense (`witness.Balanced Balance.logUp`, the hypothesis of every ensemble
theorem), the verifier's check on its leaves passes for at most `(n · L + n) · |K|` of the
`|K|²` challenge pairs `(α, z)`, where `n` is the number of interactions and every channel has
arity below `L`. -/
theorem card_bad_challenges_le [Fintype K] (hbus : DistinctBusIds busId ens.channels) (L : ℕ)
    (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L)
    (witness : EnsembleWitness ens) (hbal : ¬ witness.Balanced Balance.logUp) :
    (univ.filter fun αz : K × K =>
        Passes (witnessNum witness) (witnessMsg busId witness) αz.1 αz.2).card ≤
      (witness.interactions.length * L + witness.interactions.length) * Fintype.card K := by
  have hmem : ∀ k : Fin witness.interactions.length, witness.interactions[k].channel ∈ ens.channels :=
    fun k => EnsembleWitness.channel_mem_of_mem_interactions (List.getElem_mem _)
  have h := LogUp.card_bad_challenges_le (witnessNum (K := K) witness) (witnessMsg busId witness) L
    (fun k => by rw [witnessMsg, length_leafMsg]; exact hL _ (hmem k))
    (fun k k' hne => msgPoly_ne hbus (hmem k) (hmem k') hne)
    (fun hb => hbal (witness_balanced hbus witness hb))
  simpa only [Fintype.card_fin] using h


/-! ## Counted pulls

`Balance.logUpUpTo N` (every ensemble since counted pulls, with `N = muMax = 510`) checks the same field sums as
`Balance.logUp`; only `fits` differs (`Statement.lean`). So the results above carry over. -/

/-- Balance under `logUpUpTo N` is balance under `logUp`. -/
theorem balanced_upTo_iff (witness : EnsembleWitness ens) (N : ℕ) :
    witness.Balanced (Balance.logUpUpTo N) ↔ witness.Balanced Balance.logUp :=
  Iff.rfl

open scoped Classical in
/-- `card_bad_challenges_le` for `Balance.logUpUpTo N`. -/
theorem card_bad_upTo [Fintype K] (hbus : DistinctBusIds busId ens.channels) (L N : ℕ)
    (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L)
    (witness : EnsembleWitness ens) (hbal : ¬ witness.Balanced (Balance.logUpUpTo N)) :
    (univ.filter fun αz : K × K =>
        Passes (witnessNum witness) (witnessMsg busId witness) αz.1 αz.2).card ≤
      (witness.interactions.length * L + witness.interactions.length) * Fintype.card K :=
  card_bad_challenges_le hbus L hL witness ((balanced_upTo_iff witness N).not.1 hbal)

/-- `passes_of_witness_balanced` for `Balance.logUpUpTo N`. -/
theorem passes_upTo (hbus : DistinctBusIds busId ens.channels) (N : ℕ)
    (witness : EnsembleWitness ens) (hbal : witness.Balanced (Balance.logUpUpTo N)) (α z : K)
    (hz : ∀ k, z ≠ compress α (witnessMsg busId witness k)) :
    Passes (witnessNum witness) (witnessMsg busId witness) α z :=
  passes_of_witness_balanced hbus witness ((balanced_upTo_iff witness N).1 hbal) α z hz

end LambdaVM.Verifier
