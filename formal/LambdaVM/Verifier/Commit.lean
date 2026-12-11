module

public import LambdaVM.Verifier.LogUp

@[expose] public section

/-!
# The public output: the COMMIT bus

The tables send one COMMIT message `(21, s + j, bⱼ)` per published byte (COPY_W, ecall 64), and
no table receives them: the verifier does, from the public output in the statement. It does not
add receiver fractions; it computes what they would add up to,

  `O = Σⱼ 1 / (z − (21 + α·(s + j) + α²·bⱼ))`

(`compute_commit_bus_offset(public_output, s, z, α)`, `prover/src/lib.rs`), rejects if a
denominator is zero, and requires the global fraction trees to add up to `O`. The start index
`s` is `0` for a block proof (`verify_block_whir_traced` in `prover/src/block_whir/verifier.rs`)
and the carried output length for a continuation epoch; everything here holds for any `s`.

`check_iff_passes` shows that this is exactly the LogUp check of `LogUp.lean` on the tables'
fractions together with one receiver fraction (numerator `−1`) per published byte. So the soundness
theorem applies to it: if the tables do not send exactly the published bytes, at their
positions, the check passes for few challenges (`card_bad_challenges_le`); and if they do, it
passes (`check_of_balanced`).

The global trees' sum is the sum of their leaves, and a root's denominator is the product of
its leaves' denominators, so "every root denominator is invertible" is "no leaf denominator is
zero". Both facts belong to the GKR argument and are taken as given here.
-/

namespace LambdaVM.Verifier.Commit

open LogUp Finset

variable {K : Type} [Field K] [DecidableEq K]

/-- `BusId::Commit` (`prover/src/tables/types.rs`). -/
def bus : K := 21

/-- The message of byte `b` at position `i` of the public output. -/
def msg (i : ℕ) (b : K) : List K := [bus, (i : K), b]

omit [DecidableEq K] in
/-- The verifier's denominator for that message is the one `compute_commit_bus_offset` writes. -/
lemma compress_msg (α : K) (i : ℕ) (b : K) :
    compress α (msg i b) = 21 + α * i + α ^ 2 * b := by
  simp [msg, compress, bus]
  ring

/-- `compute_commit_bus_offset(public_output, s, z, α)`: what the tables owe the COMMIT bus.
The output is `m` bytes, `out j` the byte at position `s + j`. -/
def owed {m : ℕ} (s : ℕ) (α z : K) (out : Fin m → K) : K :=
  ∑ j : Fin m, 1 / (z - compress α (msg (s + j) (out j)))

omit [DecidableEq K] in
/-- `owed` is the sum `compute_commit_bus_offset` writes. -/
lemma owed_eq {m : ℕ} (s : ℕ) (α z : K) (out : Fin m → K) :
    owed s α z out = ∑ j : Fin m, 1 / (z - (21 + α * ((s + j : ℕ) : K) + α ^ 2 * out j)) := by
  simp only [owed, compress_msg]

variable {ι : Type} [Fintype ι]

/-- What the verifier checks on the global trees, given the tables' fractions (numerators
`num`, messages `msgs`) and the public output `out` starting at index `s`: no table
denominator is zero, `owed` is defined (no zero denominator either), and the tables' fractions
add up to `owed`. -/
def Check {m : ℕ} (s : ℕ) (num : ι → K) (msgs : ι → List K) (out : Fin m → K) (α z : K) : Prop :=
  (∀ i, z ≠ compress α (msgs i)) ∧
  (∀ j : Fin m, z ≠ compress α (msg (s + j) (out j))) ∧
  ∑ i, num i / (z - compress α (msgs i)) = owed s α z out

/-- The tables' fractions together with one receiver fraction per published byte. -/
def withOutputNum (num : ι → K) (m : ℕ) : ι ⊕ Fin m → K :=
  Sum.elim num fun _ => -1

def withOutputMsg {m : ℕ} (s : ℕ) (msgs : ι → List K) (out : Fin m → K) : ι ⊕ Fin m → List K :=
  Sum.elim msgs fun j => msg (s + j) (out j)

omit [DecidableEq K] in
/-- **The COMMIT check is a LogUp check.** Checking that the tables' fractions add up to `owed`
is checking that they, together with a receiver of each published byte, add up to zero. -/
theorem check_iff_passes {m : ℕ} (s : ℕ) (num : ι → K) (msgs : ι → List K) (out : Fin m → K) (α z : K) :
    Check s num msgs out α z ↔
      Passes (withOutputNum num m) (withOutputMsg s msgs out) α z := by
  simp only [Check, Passes, withOutputNum, withOutputMsg, Sum.forall, Sum.elim_inl,
    Sum.elim_inr, Fintype.sum_sum_type, owed, neg_div, sum_neg_distrib,
    ← sub_eq_add_neg, sub_eq_zero, and_assoc]

/-- **Completeness of the COMMIT check.** If the tables, with the published bytes as receivers,
balance, the check passes at every `α, z` with no zero denominator. -/
theorem check_of_balanced {m : ℕ} (s : ℕ) (num : ι → K) (msgs : ι → List K) (out : Fin m → K)
    (hbal : Balanced (withOutputNum num m) (withOutputMsg s msgs out)) (α z : K)
    (hz : ∀ i, z ≠ compress α (withOutputMsg s msgs out i)) :
    Check s num msgs out α z :=
  (check_iff_passes s num msgs out α z).2 (passes_of_balanced _ _ hbal α z hz)

open scoped Classical in
/-- **Soundness of the COMMIT check.** If the tables, with the published bytes as receivers, do
not balance, the verifier's check passes for at most `((n + m) · L + (n + m)) · |K|` challenge
pairs, where `n` is the number of table fractions and `m` the length of the output. -/
theorem card_bad_challenges_le [Fintype K] {m : ℕ} (s : ℕ) (num : ι → K) (msgs : ι → List K)
    (out : Fin m → K) (L : ℕ) (hlen : ∀ i, (withOutputMsg s msgs out i).length ≤ L)
    (hpoly : ∀ i j, withOutputMsg s msgs out i ≠ withOutputMsg s msgs out j →
      msgPoly (withOutputMsg s msgs out i) ≠ msgPoly (withOutputMsg s msgs out j))
    (hbal : ¬ Balanced (withOutputNum num m) (withOutputMsg s msgs out)) :
    (univ.filter fun αz : K × K => Check s num msgs out αz.1 αz.2).card ≤
      ((Fintype.card ι + m) * L + (Fintype.card ι + m)) * Fintype.card K := by
  classical
  have h := LogUp.card_bad_challenges_le _ _ L hlen hpoly hbal
  simp only [Fintype.card_sum, Fintype.card_fin] at h
  convert h using 3
  exact check_iff_passes s num msgs out _ _

end LambdaVM.Verifier.Commit
