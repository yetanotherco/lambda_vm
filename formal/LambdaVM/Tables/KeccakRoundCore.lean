module

public import LambdaVM.Tables.KeccakRc
public import Mathlib.Data.Nat.Bitwise
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
# The arithmetic of the KECCAK_RND chip, on naturals

One round of Keccak-f[1600], written the way `prover/src/tables/keccak_rnd.rs` decomposes it
rather than the way the reference implementation states it. None of this is about circuits,
which is why it lives here, next to `ShiftCore`, `MulCore` and `DvrmCore`.

The chip's decomposition differs from `keccak_f1600`
(`executor/src/vm/instruction/execution.rs:1040`) in three places. Two are proven here; the
third is proven halfway and says so.

* **θ's rotate-by-1 is done per halfword.** The reference rotates the 64-bit lane `C[x+1]`;
  the chip rotates each of its four 16-bit halfwords with `hwsl` and recombines, letting the
  carry of halfword `hw` land in the low bit of halfword `hw+1`. `rotl64_eq_recombine`
  proves the two agree, for any shift below 16.
* **π is a reindexing, and the chip uses its inverse.** `generate_keccak_rnd_trace` writes
  lane `(x,y)` to `(y, (2x+3y) % 5)`; `pi_src_cols` reads lane `((x+3y) % 5, x)` for the
  destination `(x,y)`. `piSrc_leftInverse` and `piSrc_rightInverse` prove those inverse,
  which is what makes reading legitimate.
* **ρ's rotation is split**, and this one is only half proven. `KECCAK_RHO[x][y]` is
  `16 · rbc + rnc` (`rho_split`): the chip shifts by the nibble `rnc` with `hwsl` and does
  the `16 · rbc` part by *reading* other bytes, so no column holds the rotated lane.
  `rotl64_shift16` proves that rotating by whole halfwords is that reindexing. **What is
  still open** is that the two compose: `rotl64 a (16·k + s) = rotl64 (rotl64 a s) (16·k)`.
  Brute force does not reach it -- `omega` closes `k = 0` and runs out on the cases that
  cross a halfword -- so it needs its own proof, and with it the bound
  `hwslLeft h s + hwslRight h' s < 2 ^ 16`, which rests on `hwslLeft` being a multiple of
  `2 ^ s`. Until both land, ρ's columns are not yet tied to `rotl64`.

What is *not* here: the chip commits `start`, `theta`, `chi` and the rest as bytes, and the
bridge between bytes and the 64-bit lane is `BytewiseCore.ofBytes`, already proven. These
definitions work on lanes.
-/

namespace LambdaVM.KeccakRoundCore

/-! ## Lanes, halfwords and rotation -/

/-- Left-rotate a 64-bit lane by `s` bits. The two summands occupy disjoint bits -- the low
one has its bottom `s` bits clear -- so addition is `|||` here. -/
def rotl64 (a s : ℕ) : ℕ := a * 2 ^ (s % 64) % 2 ^ 64 + a / 2 ^ (64 - s % 64)

/-- Halfword `hw` of a lane: 16 bits, little-endian, as `(theta_lane >> (hw*16)) & 0xFFFF`
of `keccak_rnd.rs:388`. -/
def hwOf (a hw : ℕ) : ℕ := a / 2 ^ (16 * hw) % 2 ^ 16

/-- `hwsl`'s first component (`keccak_rnd.rs:223`): the halfword shifted left, truncated. -/
def hwslLeft (h s : ℕ) : ℕ := h * 2 ^ s % 2 ^ 16

/-- `hwsl`'s second component: what shifts out the top. The Rust takes `s = 0` as a separate
case because `h >> 16` is undefined on a `u16`; on naturals the general form already gives
`0`, which is `hwslRight_zero`. -/
def hwslRight (h s : ℕ) : ℕ := h / 2 ^ (16 - s)

theorem hwslRight_zero {h : ℕ} (hh : h < 2 ^ 16) : hwslRight h 0 = 0 :=
  Nat.div_eq_of_lt hh

theorem hwslLeft_lt (h s : ℕ) : hwslLeft h s < 2 ^ 16 := Nat.mod_lt _ (by norm_num)

/-- For a shift of one bit the carry is a single bit, which is what lets the chip hold it in
one column (`Cxz_right`, typed `[Bit, 4]`) instead of a byte pair. -/
theorem hwslRight_one_lt {h : ℕ} (hh : h < 2 ^ 16) : hwslRight h 1 < 2 := by
  have : h / 2 ^ 15 < 2 ^ 16 / 2 ^ 15 := Nat.div_lt_div_of_lt_of_dvd (by norm_num) hh
  simpa [hwslRight] using this

/-! ## The bridge from the chip's columns to `rotl64`

The chip never rotates a 64-bit lane. θ and ρ shift each halfword with `hwsl` and let the
carry of one halfword land in the next, and ρ's whole-halfword part is done by *reading*
other bytes. These two lemmas say that what it does is the rotation.

The argument is arithmetic, not bitwise. For `s < 16` the two halves of `hwsl` are the
quotient and remainder of `h · 2^s` by `2^16` (`hwsl_split`), so multiplying the lane by `2^s`
shifts every halfword and hands each carry to its neighbour; the carry of the top halfword is
exactly what `rotl64` wraps around. -/

theorem hwOf_lt (a hw : ℕ) : hwOf a hw < 2 ^ 16 := Nat.mod_lt _ (by norm_num)

/-- `hwsl` splits `h · 2^s` at the halfword boundary. -/
theorem hwsl_split (h : ℕ) {s : ℕ} (hs : s ≤ 16) :
    h * 2 ^ s = 2 ^ 16 * hwslRight h s + hwslLeft h s := by
  have hpow : (2 : ℕ) ^ 16 = 2 ^ s * 2 ^ (16 - s) := by rw [← pow_add]; congr 1; omega
  have key : h * 2 ^ s / 2 ^ 16 = hwslRight h s := by
    rw [hwslRight, hpow, ← Nat.div_div_eq_div_mul,
      Nat.mul_div_cancel _ (Nat.two_pow_pos s)]
  have hdm := Nat.div_add_mod (h * 2 ^ s) (2 ^ 16)
  rw [key] at hdm
  unfold hwslLeft
  omega

/-- The carry of a one-bit shift is below `2^s`; for `s < 16` it keeps the recombined
halfword inside 16 bits, which is what makes the sum below a disjoint union. -/
theorem hwslRight_lt {h s : ℕ} (hh : h < 2 ^ 16) (hs : s ≤ 16) : hwslRight h s < 2 ^ s := by
  unfold hwslRight
  have : 2 ^ 16 = 2 ^ (16 - s) * 2 ^ s := by rw [← pow_add]; congr 1; omega
  exact Nat.div_lt_of_lt_mul (by omega)

/-- A lane is its four halfwords, little-endian. -/
theorem lane_eq_halfwords {a : ℕ} (ha : a < 2 ^ 64) :
    a = hwOf a 0 + 2 ^ 16 * hwOf a 1 + 2 ^ 32 * hwOf a 2 + 2 ^ 48 * hwOf a 3 := by
  unfold hwOf
  norm_num
  omega

/-- **Bridge 1.** The chip's recombination is the rotation: byte `b` of `rotated_Cxz` is
`Cxz_left[b]` plus, when `b` is even, the carry bit of halfword `(b/2 + 3) % 4`
(`keccak_rnd.rs:341`). Written per halfword, that is this sum, and it equals `rotl64 a s`. -/
theorem rotl64_eq_recombine {a s : ℕ} (ha : a < 2 ^ 64) (hs : s < 16) :
    rotl64 a s =
      (hwslLeft (hwOf a 0) s + hwslRight (hwOf a 3) s)
      + 2 ^ 16 * (hwslLeft (hwOf a 1) s + hwslRight (hwOf a 0) s)
      + 2 ^ 32 * (hwslLeft (hwOf a 2) s + hwslRight (hwOf a 1) s)
      + 2 ^ 48 * (hwslLeft (hwOf a 3) s + hwslRight (hwOf a 2) s) := by
  unfold rotl64 hwOf hwslLeft hwslRight
  interval_cases s <;> norm_num <;> omega

/-- `rotl64` without the product that overflows: the low `64 - t` bits move up by `t`, and
the top `t` bits come back down. This is the form the halfword lemmas use, because the
`% 2 ^ 64` of a product the size of `2 ^ 95` is what defeats `omega`. -/
theorem rotl64_eq {a t : ℕ} (ha : a < 2 ^ 64) (ht : t < 64) :
    rotl64 a t = a % 2 ^ (64 - t) * 2 ^ t + a / 2 ^ (64 - t) := by
  have hpow : 2 ^ (64 - t) * 2 ^ t = 2 ^ 64 := by rw [← pow_add]; congr 1; omega
  have hpos : 0 < 2 ^ (64 - t) := Nat.two_pow_pos _
  obtain ⟨q, r, hr', rfl⟩ : ∃ q r, r < 2 ^ (64 - t) ∧ a = r + 2 ^ (64 - t) * q :=
    ⟨a / 2 ^ (64 - t), a % 2 ^ (64 - t), Nat.mod_lt _ hpos, (Nat.mod_add_div a _).symm⟩
  have hq : (r + 2 ^ (64 - t) * q) / 2 ^ (64 - t) = q := by
    rw [Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt hr', Nat.zero_add]
  have hm : (r + 2 ^ (64 - t) * q) % 2 ^ (64 - t) = r := by
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr']
  have hrt : r * 2 ^ t < 2 ^ 64 := by
    calc r * 2 ^ t < 2 ^ (64 - t) * 2 ^ t :=
          (Nat.mul_lt_mul_right (Nat.two_pow_pos t)).mpr hr'
      _ = 2 ^ 64 := hpow
  rw [hq, hm]
  unfold rotl64
  rw [Nat.mod_eq_of_lt ht]
  congr 1
  rw [Nat.add_mul, Nat.mul_right_comm, hpow, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt hrt]

/-- Rotating by a whole number of halfwords is a reindexing of halfwords -- the `16·rbc`
half of ρ, which the chip performs by reading `cols::pi_src_cols` rather than by computing.

This is half of bridge 2. What is still missing to join it to `rotl64_eq_recombine` is that
`rotl64` composes: `rotl64 a (16·k + s) = rotl64 (rotl64 a s) (16·k)`. Proving the combined
statement by brute force does not work -- `omega` handles `k = 0` and runs out on the cases
that cross a halfword -- so the composition has to be proven on its own. -/
theorem rotl64_shift16 {a k : ℕ} (ha : a < 2 ^ 64) (hk : k < 4) :
    rotl64 a (16 * k) =
      hwOf a ((4 - k) % 4) + 2 ^ 16 * hwOf a ((5 - k) % 4)
      + 2 ^ 32 * hwOf a ((6 - k) % 4) + 2 ^ 48 * hwOf a ((7 - k) % 4) := by
  rw [rotl64_eq ha (by omega)]
  obtain ⟨h0, h1, h2, h3, hb0, hb1, hb2, hb3, ha'⟩ :
      ∃ h0 h1 h2 h3 : ℕ, h0 < 2 ^ 16 ∧ h1 < 2 ^ 16 ∧ h2 < 2 ^ 16 ∧ h3 < 2 ^ 16 ∧
        a = h0 + 2 ^ 16 * h1 + 2 ^ 32 * h2 + 2 ^ 48 * h3 :=
    ⟨hwOf a 0, hwOf a 1, hwOf a 2, hwOf a 3, hwOf_lt a 0, hwOf_lt a 1, hwOf_lt a 2,
      hwOf_lt a 3, lane_eq_halfwords ha⟩
  subst ha'
  unfold hwOf
  interval_cases k <;> norm_num <;> omega

/-! ## θ -/

/-- The state of the permutation, lane `x y`, each a 64-bit value. -/
abbrev St := ℕ → ℕ → ℕ

/-- The parity chain `Cxz[x][stage]` the chip commits (`keccak_rnd.rs:296`): stage `0` is
`start[x][0] ^^^ start[x][1]`, and each later stage folds in one more lane. The reference
takes the five-way XOR in one go; the chip needs the intermediate values because every XOR
is a `BYTE_ALU` lookup. -/
def cxz (s : St) (x : ℕ) : ℕ → ℕ
  | 0 => s x 0 ^^^ s x 1
  | (k + 1) => cxz s x k ^^^ s x (k + 2)

/-- `C[x]`, the parity of column `x`: the last stage of the chain. -/
def cOf (s : St) (x : ℕ) : ℕ := cxz s x 3

theorem cOf_eq (s : St) (x : ℕ) :
    cOf s x = s x 0 ^^^ s x 1 ^^^ s x 2 ^^^ s x 3 ^^^ s x 4 := rfl

/-- `D[x] = C[x-1] ^^^ rotl64 C[x+1] 1`, as `keccak_rnd.rs:352`. -/
def dOf (s : St) (x : ℕ) : ℕ := cOf s ((x + 4) % 5) ^^^ rotl64 (cOf s ((x + 1) % 5)) 1

/-- θ: every lane of column `x` takes `D[x]`. -/
def theta (s : St) : St := fun x y => s x y ^^^ dOf s x

/-! ## ρ and π -/

/-- `KECCAK_RHO`, `executor/src/vm/instruction/execution.rs:1029`, read as `rho x y`. -/
def rhoTable : List (List ℕ) :=
  [ [0, 36, 3, 41, 18]
  , [1, 44, 10, 45, 2]
  , [62, 6, 43, 15, 61]
  , [28, 55, 25, 21, 56]
  , [27, 20, 39, 8, 14] ]

def rho (x y : ℕ) : ℕ := (rhoTable.getD x []).getD y 0

/-- The nibble part of a rotation, the one `hwsl` performs. -/
def rnc (x y : ℕ) : ℕ := rho x y % 16

/-- The whole-halfword part, the one `pi_src_cols` performs by reading other bytes. -/
def rbc (x y : ℕ) : ℕ := rho x y / 16

theorem rho_lt : ∀ x < 5, ∀ y < 5, rho x y < 64 := by decide

theorem rnc_lt (x y : ℕ) : rnc x y < 16 := Nat.mod_lt _ (by norm_num)

theorem rbc_lt : ∀ x < 5, ∀ y < 5, rbc x y < 4 := by decide

theorem rho_split (x y : ℕ) : rho x y = 16 * rbc x y + rnc x y := by
  unfold rbc rnc; omega

/-- π as the trace writes it: lane `(x,y)` lands on `(y, (2x+3y) % 5)`
(`keccak_rnd.rs:412`). -/
def piDst (x y : ℕ) : ℕ × ℕ := (y, (2 * x + 3 * y) % 5)

/-- π as `cols::pi_src_cols` reads it: the lane that lands on `(x,y)` is `((x+3y)%5, x)`.
The chip never materialises π, so this inverse is the only form it uses. -/
def piSrc (x y : ℕ) : ℕ × ℕ := ((x + 3 * y) % 5, x)

theorem piSrc_leftInverse : ∀ x < 5, ∀ y < 5, piSrc (piDst x y).1 (piDst x y).2 = (x, y) := by
  decide

theorem piSrc_rightInverse : ∀ x < 5, ∀ y < 5, piDst (piSrc x y).1 (piSrc x y).2 = (x, y) := by
  decide

/-- ρ and π together, as the chip reads them: the lane at `(x,y)` after this step is the lane
π takes from, rotated by its own `KECCAK_RHO` offset. -/
def rhoPi (s : St) : St := fun x y =>
  rotl64 (s (piSrc x y).1 (piSrc x y).2) (rho (piSrc x y).1 (piSrc x y).2)

/-! ## χ and ι -/

/-- `!a` on a 64-bit lane. The chip never forms this on a lane: χ's complement happens
byte by byte, which is `compl_byte` below. -/
def compl64 (a : ℕ) : ℕ := a ^^^ (2 ^ 64 - 1)

/-- Complementing a byte is `255 - b`, the form `BYTE_ALU` can answer for. -/
theorem compl_byte {b : ℕ} (hb : b < 2 ^ 8) : b ^^^ 255 = 255 - b := by
  interval_cases b <;> decide

/-- χ, as `keccak_rnd.rs:422`. The chip commits the AND separately (`chi_ands`) because it is
a `BYTE_ALU` lookup of its own. -/
def chiAnd (s : St) : St := fun x y => compl64 (s ((x + 1) % 5) y) &&& s ((x + 2) % 5) y

def chi (s : St) : St := fun x y => s x y ^^^ chiAnd s x y

/-- ι: only lane `(0,0)` moves, by the round constant `KECCAK_RC[round]`, which the chip pulls
from the `KECCAK_RC` channel rather than inlining. -/
def iota (s : St) (r : ℕ) : St := fun x y =>
  if x = 0 ∧ y = 0 then s 0 0 ^^^ KeccakRc.rcOf r else s x y

/-- One round, as the chip performs it. -/
def round (s : St) (r : ℕ) : St := iota (chi (rhoPi (theta s))) r

end LambdaVM.KeccakRoundCore
