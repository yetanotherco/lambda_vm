module

public import LambdaVM.Verifier.Witness
public import LambdaVM.Verifier.Commit
public import LambdaVM.Field

@[expose] public section

/-!
# The public output, for a Clean witness

In Clean, the participant that is not a table is the ensemble's verifier program. For the
public output, its role is the one `compute_commit_bus_offset` plays in Rust: it receives, on the
COMMIT channel, the message `(s + j, bⱼ)` of every published byte (`s` the start index, `0` for a
block proof), which COPY_W sends. The signs are Rust's (`Witness.lean`): a Rust sender is a
Clean pull and a Rust receiver a Clean push, as `lean_diff` pairs them, so the verifier pushes
each published message with multiplicity `1` (numerator `−1`) and the tables pull them.
`Publishes` states that the ensemble's verifier interactions are exactly those pushes, in
order.

For such an ensemble:

* `check_iff_passes`: the Rust check on the tables' fractions, "they add up to `owed`", is the
  LogUp check on all the witness's fractions, the verifier's pushes included;
* `card_bad_challenges_le` (soundness) and `check_of_balanced` (completeness) follow from
  `Witness.lean`;
* `tables_send_output`: balance on the COMMIT channel means the tables' net sends of a message
  (Rust's sends, Clean's pulls minus pushes) are the number of positions that publish it. For
  Goldilocks and `s + m ≤ p` (the verifier caps the
  output at 1 MiB): `tables_send_output_goldilocks`, the net sends are `1` for a published
  `(s + j, bⱼ)` and `0` for anything else, counted in `F`, so modulo `p`;
* `card_bad_of_not_sent`: the end-to-end form. If the tables do not send exactly
  the published bytes, the Rust check passes for few challenges.

No ensemble on `main` has a COMMIT channel yet (that comes with COPY_W and the CPU), so these
are stated for any ensemble that publishes this way.
-/

namespace LambdaVM.Verifier.CommitWitness

open LogUp Finset Air.Flat

section Generic

variable {F : Type} [FiniteField F] {K : Type} [Field K] [DecidableEq K] [Algebra F K]

/-- The verifier's push of byte `b` at position `j` on the COMMIT channel `ch` (arity 2): Rust's
receiver, numerator `−1`. -/
def push (ch : RawChannel F) (h : ch.arity = 2) (j : ℕ) (b : F) : Interaction F where
  channel := ch
  direction := .push
  mult := 1
  msg := #[(j : F), b]
  same_size := by simp [h]

omit [DecidableEq K] in
/-- The denominators of a list's fractions, indexed by position or by element. -/
lemma forall_leaves_iff (busId : String → F) (l : List (Interaction F)) (α z : K) :
    (∀ k : Fin l.length, z ≠ compress α (leafMsg (K := K) busId l[k])) ↔
      ∀ i ∈ l, z ≠ compress α (leafMsg (K := K) busId i) := by
  rw [List.forall_mem_iff_getElem]
  exact ⟨fun h k hk => h ⟨k, hk⟩, fun h k => h k k.2⟩

omit [DecidableEq K] in
/-- The sum of a list's fractions, indexed by position or by element. -/
lemma sum_leaves_eq (busId : String → F) (l : List (Interaction F)) (α z : K) :
    ∑ k : Fin l.length, leafNum (K := K) l[k] / (z - compress α (leafMsg busId l[k])) =
      (l.map fun i => leafNum (K := K) i / (z - compress α (leafMsg busId i))).sum :=
  Fin.sum_univ_fun_getElem l fun i => leafNum (K := K) i / (z - compress α (leafMsg busId i))

omit [DecidableEq K] in
/-- The LogUp check on the fractions of a list, as a statement about the list. -/
lemma passes_iff (busId : String → F) (l : List (Interaction F)) (α z : K) :
    Passes (fun k : Fin l.length => leafNum (K := K) l[k]) (fun k => leafMsg busId l[k]) α z ↔
      (∀ i ∈ l, z ≠ compress α (leafMsg (K := K) busId i)) ∧
      (l.map fun i => leafNum (K := K) i / (z - compress α (leafMsg busId i))).sum = 0 := by
  rw [Passes, forall_leaves_iff, sum_leaves_eq]

omit [DecidableEq K] in
lemma leafNum_push (ch : RawChannel F) (h : ch.arity = 2) (j : ℕ) (b : F) :
    leafNum (K := K) (push ch h j b) = -1 := by
  simp [leafNum, push, Interaction.signedMult]

omit [DecidableEq K] in
/-- The verifier's push carries the message `Commit.msg` of `Commit.lean`. -/
lemma leafMsg_push (busId : String → F) (ch : RawChannel F) (h : ch.arity = 2)
    (hbus : busId ch.name = 21) (j : ℕ) (b : F) :
    leafMsg (K := K) busId (push ch h j b) = Commit.msg j (algebraMap F K b) := by
  simp [leafMsg, push, Commit.msg, Commit.bus, hbus, map_ofNat]

/-- Clean's balance of a concatenation is the sum of the parts' balances. -/
lemma balanceOf_append (a b : List (Interaction F)) (msg : Array F) :
    balanceOf (a ++ b) msg = balanceOf a msg + balanceOf b msg := by
  simp [balanceOf, List.filter_append]

/-- Clean's balance of a message, as a sum over the whole list. -/
lemma balanceOf_eq_sum (l : List (Interaction F)) (msg : Array F) :
    balanceOf l msg = (l.map fun i => if i.msg = msg then i.signedMult else 0).sum := by
  induction l with
  | nil => simp [balanceOf]
  | cons a l ih =>
    rw [balanceOf_cons, ih]
    simp

variable [ComputableRingChar F] {PublicIO : TypeMap} [ProvableType PublicIO]
  {ens : Ensemble F PublicIO}

/-- The interactions of the witness's tables, without the verifier's. -/
def tableInteractions (witness : EnsembleWitness ens) : List (Interaction F) :=
  witness.tables.flatMap (·.interactions)

/-- The ensemble's verifier pushes the published bytes `out`, at positions `s, s + 1, …`, on the
COMMIT channel `ch`, in order, and does nothing else. -/
def Publishes (witness : EnsembleWitness ens) (ch : RawChannel F) (h : ch.arity = 2) (s : ℕ)
    {m : ℕ} (out : Fin m → F) : Prop :=
  ens.verifierOperations.interactionValues witness.data.publicEnvironment =
    List.ofFn fun j : Fin m => push ch h (s + j) (out j)

/-- The tables' fractions, which are what the Rust verifier sums. -/
noncomputable def tableNum (witness : EnsembleWitness ens) :
    Fin (tableInteractions witness).length → K :=
  fun k => leafNum (tableInteractions witness)[k]

noncomputable def tableMsg (busId : String → F) (witness : EnsembleWitness ens) :
    Fin (tableInteractions witness).length → List K :=
  fun k => leafMsg busId (tableInteractions witness)[k]

variable {witness : EnsembleWitness ens} {ch : RawChannel F} {h : ch.arity = 2} {s m : ℕ}
  {out : Fin m → F}

omit [ComputableRingChar F] in
lemma interactions_eq (hpub : Publishes witness ch h s out) :
    witness.interactions =
      List.ofFn (fun j : Fin m => push ch h (s + j) (out j)) ++ tableInteractions witness := by
  rw [EnsembleWitness.interactions, hpub]
  rfl

omit [ComputableRingChar F] [DecidableEq K] in
/-- **The Rust COMMIT check is the LogUp check on the whole witness.** That the tables' fractions
add up to `owed` (with no zero denominator) is that all the witness's fractions, the verifier's
pushes of the published bytes included, add up to zero. -/
theorem check_iff_passes (busId : String → F) (hbus : busId ch.name = 21)
    (hpub : Publishes witness ch h s out) (α z : K) :
    Commit.Check s (tableNum witness) (tableMsg busId witness) (fun j => algebraMap F K (out j))
        α z ↔
      Passes (witnessNum witness) (witnessMsg busId witness) α z := by
  change _ ↔ Passes (fun k : Fin witness.interactions.length => leafNum (K := K) witness.interactions[k])
    (fun k => leafMsg busId witness.interactions[k]) α z
  rw [passes_iff, Commit.Check]
  change (∀ k, z ≠ compress α (leafMsg busId (tableInteractions witness)[k])) ∧ _ ∧
    ∑ k, leafNum (K := K) (tableInteractions witness)[k] /
      (z - compress α (leafMsg busId (tableInteractions witness)[k])) = _ ↔ _
  rw [forall_leaves_iff, sum_leaves_eq, interactions_eq hpub, List.map_append, List.sum_append,
    List.forall_mem_append, List.map_ofFn, List.sum_ofFn, List.forall_mem_ofFn_iff]
  simp only [Function.comp_def, leafNum_push, leafMsg_push busId ch h hbus, Commit.owed, neg_div]
  rw [sum_neg_distrib, neg_add_eq_sub, sub_eq_zero]
  tauto

open scoped Classical in
/-- **Soundness of the COMMIT check for a Clean witness.** If the witness, the verifier's
pushes of the published bytes included, does not balance in Clean's sense, the Rust check
"the tables add up to `owed`" passes for at most `(n · L + n) · |K|` challenge pairs. -/
theorem card_bad_challenges_le [Fintype K] (busId : String → F)
    (hbusDistinct : DistinctBusIds busId ens.channels) (hbus : busId ch.name = 21)
    (hpub : Publishes witness ch h s out) (L : ℕ) (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L)
    (hbal : ¬ witness.Balanced Balance.logUp) :
    (univ.filter fun αz : K × K => Commit.Check s (tableNum witness) (tableMsg busId witness)
        (fun j => algebraMap F K (out j)) αz.1 αz.2).card ≤
      (witness.interactions.length * L + witness.interactions.length) * Fintype.card K := by
  refine le_of_eq_of_le ?_ (Verifier.card_bad_challenges_le hbusDistinct L hL witness hbal)
  congr 1
  ext αz
  simp only [mem_filter, mem_univ, true_and]
  exact check_iff_passes busId hbus hpub αz.1 αz.2

/-- **Completeness of the COMMIT check for a Clean witness.** A balanced witness passes the
Rust check at every `α, z` with no zero denominator. -/
theorem check_of_balanced (busId : String → F) (hbusDistinct : DistinctBusIds busId ens.channels)
    (hbus : busId ch.name = 21) (hpub : Publishes witness ch h s out)
    (hbal : witness.Balanced Balance.logUp) (α z : K)
    (hz : ∀ k, z ≠ compress α (witnessMsg busId witness k)) :
    Commit.Check s (tableNum witness) (tableMsg busId witness) (fun j => algebraMap F K (out j)) α z :=
  (check_iff_passes busId hbus hpub α z).2 (passes_of_witness_balanced hbusDistinct witness hbal α z hz)

/-- **What balance on COMMIT means.** In a balanced witness, the tables' net sends of a message
`msg` on the COMMIT channel (Rust's sends: minus Clean's balance, pulls minus pushes) are the
number of positions `j` whose published message `(s + j, bⱼ)` is `msg`, counted in `F`. -/
theorem tables_send_output (hpub : Publishes witness ch h s out) (hc : ch ∈ ens.channels)
    (hbal : witness.Balanced Balance.logUp) (msg : Array F) :
    -balanceOf ((tableInteractions witness).filter (·.channel.name == ch.name)) msg =
      ∑ j : Fin m, if #[((s + j : ℕ) : F), out j] = msg then 1 else 0 := by
  have hb : LogUpBalanced (witness.interactionsWith ch) := hbal ch hc
  rw [EnsembleWitness.interactionsWith_eq_filter_name hc, interactions_eq hpub,
    List.filter_append] at hb
  have h0 := hb msg
  have hpushes : (List.ofFn fun j : Fin m => push ch h (s + j) (out j)).filter
      (·.channel.name == ch.name) = List.ofFn fun j : Fin m => push ch h (s + j) (out j) :=
    List.filter_eq_self.2 fun i hi => by
      obtain ⟨j, rfl⟩ := List.mem_ofFn.1 hi
      simp [push]
  rw [hpushes, balanceOf_append, balanceOf_eq_sum (List.ofFn _), List.map_ofFn,
    List.sum_ofFn] at h0
  simp only [Function.comp_def, push, Interaction.signedMult] at h0
  linear_combination -h0

end Generic

/-- **For Goldilocks: the tables send exactly the published bytes.** With positions below `p`,
they are distinct field elements, so in a balanced witness the tables send each published
message `(s + j, bⱼ)` once on net, and any other message zero times on net. "Net" is Rust's
sends minus receives, Clean's pulls minus pushes, as an element of `F p`. -/
theorem tables_send_output_goldilocks {PublicIO : TypeMap} [ProvableType PublicIO] {ens : Ensemble (F p) PublicIO}
    {witness : EnsembleWitness ens} {ch : RawChannel (F p)} {h : ch.arity = 2} {m : ℕ}
    {s : ℕ} {out : Fin m → F p} (hm : s + m ≤ p) (hpub : Publishes witness ch h s out) (hc : ch ∈ ens.channels)
    (hbal : witness.Balanced Balance.logUp) (msg : Array (F p)) :
    -balanceOf ((tableInteractions witness).filter (·.channel.name == ch.name)) msg =
      if ∃ j : Fin m, #[((s + j : ℕ) : F p), out j] = msg then 1 else 0 := by
  rw [tables_send_output hpub hc hbal msg]
  split_ifs with hex
  · obtain ⟨j₀, hj₀⟩ := hex
    -- positions below `p` are distinct field elements, so only `j₀` publishes `msg`
    have huniq : ∀ j : Fin m, #[((s + j : ℕ) : F p), out j] = msg ↔ j = j₀ := by
      intro j
      constructor
      · intro hmsg
        have hpos : ((s + j : ℕ) : F p) = ((s + j₀ : ℕ) : F p) := by
          simpa using congrArg (fun a : Array (F p) => a[0]!) (hmsg.trans hj₀.symm)
        have := LambdaVM.natCast_inj_of_lt (by omega) (by omega) hpos
        exact Fin.ext (by omega)
      · rintro rfl
        exact hj₀
    simp only [huniq]
    simp
  · exact sum_eq_zero fun j _ => by
      simp only [ite_eq_right_iff]
      exact fun hj => absurd ⟨j, hj⟩ hex

open scoped Classical in
/-- **End to end, for Goldilocks.** If, on the COMMIT channel, the tables' net sends of some
message differ from "once if it is a published `(s + j, bⱼ)`, else zero", the Rust check passes
for at most `(n · L + n) · |K|` challenge pairs. -/
theorem card_bad_of_not_sent {K : Type} [Field K] [DecidableEq K] [Fintype K]
    [Algebra (F p) K] {PublicIO : TypeMap} [ProvableType PublicIO] {ens : Ensemble (F p) PublicIO}
    {witness : EnsembleWitness ens} {ch : RawChannel (F p)} {h : ch.arity = 2} {m : ℕ}
    {s : ℕ} {out : Fin m → F p} (hm : s + m ≤ p) (hpub : Publishes witness ch h s out)
    (hc : ch ∈ ens.channels) (busId : String → F p)
    (hbusDistinct : DistinctBusIds busId ens.channels) (hbus : busId ch.name = 21)
    (L : ℕ) (hL : ∀ c ∈ ens.channels, c.arity + 1 ≤ L) (msg : Array (F p))
    (hsent : -balanceOf ((tableInteractions witness).filter (·.channel.name == ch.name)) msg ≠
      if ∃ j : Fin m, #[((s + j : ℕ) : F p), out j] = msg then 1 else 0) :
    (univ.filter fun αz : K × K => Commit.Check s (tableNum witness) (tableMsg busId witness)
        (fun j => algebraMap (F p) K (out j)) αz.1 αz.2).card ≤
      (witness.interactions.length * L + witness.interactions.length) * Fintype.card K :=
  card_bad_challenges_le busId hbusDistinct hbus hpub L hL fun hbal =>
    hsent (tables_send_output_goldilocks hm hpub hc hbal msg)

end LambdaVM.Verifier.CommitWitness
