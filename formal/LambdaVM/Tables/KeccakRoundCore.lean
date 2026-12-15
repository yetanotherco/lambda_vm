module

public import LambdaVM.Tables.KeccakRc
public import LambdaVM.Tables.BytewiseCore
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
  `rotl64_shift16` proves that rotating by whole halfwords is that reindexing, and
  `rotl64_comp_halfwords` proves what the chip's two steps compute together: halfword `hw`
  of the result is the `hwsl` pair of source halfwords `hw − rbc` and `hw − rbc − 1`, which
  is `pi`'s `[[variables.virtual]]` in the spec. The route runs through
  `hwslLeft_add_hwslRight_lt` -- the bound the `.rs` names as "both halves bounded to
  `[0, 2¹⁶)`", resting on `hwslLeft` being a multiple of `2 ^ s` -- and `hwOf_rotl64`, which
  turns that bound into uniqueness of the `(left, right)` decomposition.

  `rotl64_comp` then closes it: rotations compose, so `rotl64_eq_recombine_shifted` gives
  the rotation by `16·rbc + rnc` as that recombination, and `rho_two_steps` says the chip's
  two steps are `rotl64 _ (rho x y)`, the rotation Keccak-f[1600] asks for. ρ's columns are
  tied to the reference rotation, not merely to each other.

  The route matters, because the direct statement is out of reach: `omega` loses the
  `% 2 ^ 64` of a product the size of `2 ^ 95`, and 64 cases of it time out. On bit indices
  (`testBit_rotl64`: bit `i` of `rotl64 a t` is bit `(i + 64 − t) % 64` of `a`) there is no
  product left, and composing two cyclic shifts is adding them.

What is *not* here: the chip commits `start`, `theta`, `chi` and the rest as bytes, and the
bridge between bytes and the 64-bit lane is `BytewiseCore.ofBytes`, already proven. These
definitions work on lanes.

## Which spec and which chip this is

Column and function names are cited from `keccak_rnd.rs` as this branch has it, not from a
TOML, so the spec's renamings do not reach this file. They will reach whoever writes the
circuit, and the three revisions disagree: `zf/spec-update` (PR #1049, `402ad9389`) renames
`μ` to `MU`, `timestamp` to `key` and `round` to `j`, takes the round constant as an input
`rc`, and names an output `iota`, where the vendored copy and `spec/main` have none. It also
keeps `key` a `DWordWL`, which `spec/main` had retyped `Word` and which the `.rs` agrees with,
so the PR is the revision to follow. Note that it describes `key` as "Call timestamp and block
index" while `KeccakRoundOperation` carries a single `timestamp: u64` that `set_dword_wl`
splits into two limbs; the description, not the type, is what to ask about before relying on
it.

A second gap matters more than the names. `keccak_rnd.rs` on `main` is not the file these
definitions were read against: it gained `KeccakRndForm::{Full, Lean, LeanLocal}`, and the
block presets pin `LeanLocal`, whose 1,011 bus interactions drop the twenty `Cxz_left` checks
that `Full`'s 1,031 keep, on the argument that the bound is inherited from the XOR of `D`. That
argument is exactly the kind a proof should check rather than take, and `cxzLeft_byte_of_theta`
below is where it is checked. The arithmetic is unaffected -- Keccak did not change -- but the
circuit has to be modelled against `main` and against a chosen form.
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

/-- **The halfword bound.** The two pieces of one `hwsl` recombination fit a halfword:
`hwslLeft` is a multiple of `2 ^ s` below `2 ^ 16`, hence at most `2 ^ 16 − 2 ^ s`, and
`hwslRight` is below `2 ^ s`. This is what makes the chip's `(left, right)` decomposition
unique -- the bound `keccak_rnd.rs:1073` names as "both halves bounded to `[0, 2¹⁶)`". -/
theorem hwslLeft_add_hwslRight_lt {h h' s : ℕ} (hh' : h' < 2 ^ 16) (hs : s ≤ 16) :
    hwslLeft h s + hwslRight h' s < 2 ^ 16 := by
  have hr : hwslRight h' s < 2 ^ s := hwslRight_lt hh' hs
  have hsplit : 2 ^ 16 = 2 ^ (16 - s) * 2 ^ s := by rw [← pow_add]; congr 1; omega
  have hdvd : 2 ^ s ∣ hwslLeft h s :=
    (Nat.dvd_mod_iff (pow_dvd_pow 2 hs)).mpr ⟨h, Nat.mul_comm _ _⟩
  obtain ⟨q, hq⟩ := hdvd
  have hlt : 2 ^ s * q < 2 ^ (16 - s) * 2 ^ s := by
    rw [← hsplit, ← hq]; exact hwslLeft_lt h s
  have hq' : q < 2 ^ (16 - s) := by
    by_contra hcon
    rw [Nat.not_lt] at hcon
    exact absurd hlt (not_lt.mpr (by
      calc 2 ^ (16 - s) * 2 ^ s = 2 ^ s * 2 ^ (16 - s) := Nat.mul_comm _ _
        _ ≤ 2 ^ s * q := Nat.mul_le_mul_left _ hcon))
  have : 2 ^ s * q + 2 ^ s ≤ 2 ^ (16 - s) * 2 ^ s := by
    calc 2 ^ s * q + 2 ^ s = 2 ^ s * (q + 1) := by ring
      _ ≤ 2 ^ s * 2 ^ (16 - s) := Nat.mul_le_mul_left _ hq'
      _ = 2 ^ (16 - s) * 2 ^ s := Nat.mul_comm _ _
  rw [hq, ← hsplit] at *
  omega

/-- Reading the halfwords back off a base-`2 ^ 16` sum of four bounded pieces. -/
theorem hwOf_of_halfwords {r0 r1 r2 r3 : ℕ} (h0 : r0 < 2 ^ 16) (h1 : r1 < 2 ^ 16)
    (h2 : r2 < 2 ^ 16) (h3 : r3 < 2 ^ 16) :
    hwOf (r0 + 2 ^ 16 * r1 + 2 ^ 32 * r2 + 2 ^ 48 * r3) 0 = r0 ∧
    hwOf (r0 + 2 ^ 16 * r1 + 2 ^ 32 * r2 + 2 ^ 48 * r3) 1 = r1 ∧
    hwOf (r0 + 2 ^ 16 * r1 + 2 ^ 32 * r2 + 2 ^ 48 * r3) 2 = r2 ∧
    hwOf (r0 + 2 ^ 16 * r1 + 2 ^ 32 * r2 + 2 ^ 48 * r3) 3 = r3 := by
  unfold hwOf
  norm_num
  omega

/-- **Bridge 2.** The halfwords of a rotation by `s < 16` are the chip's `(left, right)`
pairs: with `hwslLeft_add_hwslRight_lt`, the recombination of `rotl64_eq_recombine` is the
unique base-`2 ^ 16` decomposition, so each piece can be read back off the rotated lane.
This is what lets the chip hand `rot_left`/`rot_right` to π, which only reindexes
halfwords -- `pi`'s definition in `spec/src/keccak_round.toml`. -/
theorem hwOf_rotl64 {a s : ℕ} (ha : a < 2 ^ 64) (hs : s < 16) :
    hwOf (rotl64 a s) 0 = hwslLeft (hwOf a 0) s + hwslRight (hwOf a 3) s ∧
    hwOf (rotl64 a s) 1 = hwslLeft (hwOf a 1) s + hwslRight (hwOf a 0) s ∧
    hwOf (rotl64 a s) 2 = hwslLeft (hwOf a 2) s + hwslRight (hwOf a 1) s ∧
    hwOf (rotl64 a s) 3 = hwslLeft (hwOf a 3) s + hwslRight (hwOf a 2) s := by
  rw [rotl64_eq_recombine ha hs]
  exact hwOf_of_halfwords
    (hwslLeft_add_hwslRight_lt (h := hwOf a 0) (hwOf_lt a 3) (le_of_lt hs))
    (hwslLeft_add_hwslRight_lt (h := hwOf a 1) (hwOf_lt a 0) (le_of_lt hs))
    (hwslLeft_add_hwslRight_lt (h := hwOf a 2) (hwOf_lt a 1) (le_of_lt hs))
    (hwslLeft_add_hwslRight_lt (h := hwOf a 3) (hwOf_lt a 2) (le_of_lt hs))

/-- A rotation by less than a halfword stays a lane: each recombined halfword is bounded. -/
theorem rotl64_lt {a s : ℕ} (ha : a < 2 ^ 64) (hs : s < 16) : rotl64 a s < 2 ^ 64 := by
  have hb0 := hwslLeft_add_hwslRight_lt (h := hwOf a 0) (hwOf_lt a 3) (le_of_lt hs)
  have hb1 := hwslLeft_add_hwslRight_lt (h := hwOf a 1) (hwOf_lt a 0) (le_of_lt hs)
  have hb2 := hwslLeft_add_hwslRight_lt (h := hwOf a 2) (hwOf_lt a 1) (le_of_lt hs)
  have hb3 := hwslLeft_add_hwslRight_lt (h := hwOf a 3) (hwOf_lt a 2) (le_of_lt hs)
  rw [rotl64_eq_recombine ha hs]
  norm_num
  omega

/-- **What the chip computes for ρ.** The chip rotates in two steps: `hwsl` shifts each
halfword by `rnc` (the `rot_left`/`rot_right` columns), and π then reads those bytes at a
halfword offset of `rbc` (`cols::pi_src_cols`, and `pi`'s `[[variables.virtual]]` in
`spec/src/keccak_round.toml`). Composing the two gives this: halfword `hw` of the result is
the `hwsl` pair of source halfwords `hw − rbc` and `hw − rbc − 1`.

What is still open is that this equals `rotl64 a (16·rbc + rnc)`, i.e. that `rotl64`
composes. That is a separate fact: brute force reaches neither it nor this statement
directly (`omega` loses the `% 2 ^ 64` of a product the size of `2 ^ 95`), and the two
halves proved here each needed their own decomposition. -/
theorem rotl64_comp_halfwords {a s k : ℕ} (ha : a < 2 ^ 64) (hs : s < 16) (hk : k < 4) :
    rotl64 (rotl64 a s) (16 * k) =
      (hwslLeft (hwOf a ((4 - k) % 4)) s + hwslRight (hwOf a ((7 - k) % 4)) s)
      + 2 ^ 16 * (hwslLeft (hwOf a ((5 - k) % 4)) s + hwslRight (hwOf a ((4 - k) % 4)) s)
      + 2 ^ 32 * (hwslLeft (hwOf a ((6 - k) % 4)) s + hwslRight (hwOf a ((5 - k) % 4)) s)
      + 2 ^ 48 * (hwslLeft (hwOf a ((7 - k) % 4)) s + hwslRight (hwOf a ((6 - k) % 4)) s) := by
  obtain ⟨e0, e1, e2, e3⟩ := hwOf_rotl64 ha hs
  rw [rotl64_shift16 (rotl64_lt ha hs) hk]
  interval_cases k <;> norm_num [e0, e1, e2, e3]

/-! ### Rotation by bits

`rotl64`'s definition multiplies by `2 ^ s` before reducing, and a product the size of
`2 ^ 95` is what defeats `omega` on any statement about two rotations at once. Reading the
bits instead avoids the product entirely: a rotation is a cyclic shift of bit indices, and
composing two of those is adding the shifts. -/

/-- Bit `i` of `X · 2 ^ t + Y`, when `Y` fits below the split: the low `t` bits come from
`Y`, the rest from `X`. -/
theorem testBit_add_mul {X Y t i : ℕ} (hY : Y < 2 ^ t) :
    (X * 2 ^ t + Y).testBit i = if t ≤ i then X.testBit (i - t) else Y.testBit i := by
  have hpos : 0 < 2 ^ t := Nat.two_pow_pos t
  have hcomm : X * 2 ^ t + Y = Y + 2 ^ t * X := by ring
  have hdiv : (X * 2 ^ t + Y) / 2 ^ t = X := by
    rw [hcomm, Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt hY, Nat.zero_add]
  have hmod : (X * 2 ^ t + Y) % 2 ^ t = Y := by
    rw [hcomm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hY]
  by_cases h : t ≤ i
  · simp only [h, reduceIte]
    have hb := Nat.testBit_div_two_pow (n := t) (X * 2 ^ t + Y) (i - t)
    rw [hdiv, Nat.sub_add_cancel h] at hb
    exact hb.symm
  · simp only [h, reduceIte]
    have hb := Nat.testBit_mod_two_pow (X * 2 ^ t + Y) t i
    rw [hmod] at hb
    simpa [Nat.lt_of_not_le h] using hb.symm

/-- A rotation by any amount below 64 stays a lane. -/
theorem rotl64_lt' {a t : ℕ} (ha : a < 2 ^ 64) (ht : t < 64) : rotl64 a t < 2 ^ 64 := by
  rw [rotl64_eq ha ht]
  have hsplit : 2 ^ (64 - t) * 2 ^ t = 2 ^ 64 := by rw [← pow_add]; congr 1; omega
  have hsplit' : 2 ^ t * 2 ^ (64 - t) = 2 ^ 64 := by rw [Nat.mul_comm]; exact hsplit
  have hX : a % 2 ^ (64 - t) < 2 ^ (64 - t) := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hY : a / 2 ^ (64 - t) < 2 ^ t := Nat.div_lt_of_lt_mul (by rw [hsplit]; exact ha)
  calc a % 2 ^ (64 - t) * 2 ^ t + a / 2 ^ (64 - t)
      < a % 2 ^ (64 - t) * 2 ^ t + 2 ^ t := by omega
    _ = (a % 2 ^ (64 - t) + 1) * 2 ^ t := by ring
    _ ≤ 2 ^ (64 - t) * 2 ^ t := Nat.mul_le_mul_right _ hX
    _ = 2 ^ 64 := hsplit

/-- **A rotation is a cyclic shift of bit indices.** Bit `i` of `rotl64 a t` is bit
`(i + 64 − t) % 64` of `a`. With this, two rotations compose by adding their shifts, with no
product to reduce. -/
theorem testBit_rotl64 {a t i : ℕ} (ha : a < 2 ^ 64) (ht : t < 64) (hi : i < 64) :
    (rotl64 a t).testBit i = a.testBit ((i + 64 - t) % 64) := by
  have hsplit : 2 ^ (64 - t) * 2 ^ t = 2 ^ 64 := by rw [← pow_add]; congr 1; omega
  have hY : a / 2 ^ (64 - t) < 2 ^ t := Nat.div_lt_of_lt_mul (by rw [hsplit]; exact ha)
  rw [rotl64_eq ha ht, testBit_add_mul hY]
  by_cases h : t ≤ i
  · simp only [h, reduceIte]
    rw [Nat.testBit_mod_two_pow]
    have hidx : (i + 64 - t) % 64 = i - t := by omega
    have hlt : i - t < 64 - t := by omega
    simp [hidx, hlt]
  · simp only [h, reduceIte]
    rw [Nat.testBit_div_two_pow]
    congr 1
    omega

/-- **Rotations compose.** This is what the chip's two-step ρ needs: `hwsl` rotates each
halfword by `rnc`, π then reindexes by whole halfwords (`16 · rbc`), and the two together
are the single rotation by `rho = 16 · rbc + rnc` that the Keccak specification asks for.

Proved on bit indices. The direct statement is out of reach for `omega`, which loses the
`% 2 ^ 64` of a product the size of `2 ^ 95`; as cyclic shifts of indices the two rotations
just add. -/
theorem rotl64_comp {a s u : ℕ} (ha : a < 2 ^ 64) (hs : s < 64) (hu : u < 64)
    (hsu : s + u < 64) : rotl64 (rotl64 a s) u = rotl64 a (s + u) := by
  have hrs : rotl64 a s < 2 ^ 64 := rotl64_lt' ha hs
  have hsum : rotl64 a (s + u) < 2 ^ 64 := rotl64_lt' ha hsu
  have hlhs : rotl64 (rotl64 a s) u < 2 ^ 64 := rotl64_lt' hrs hu
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < 64
  · rw [testBit_rotl64 hrs hu hi, testBit_rotl64 ha hs (Nat.mod_lt _ (by norm_num)),
      testBit_rotl64 ha hsu hi]
    congr 1
    omega
  · have h64 : (2 : ℕ) ^ 64 ≤ 2 ^ i := Nat.pow_le_pow_right (by norm_num) (by omega)
    rw [Nat.testBit_eq_false_of_lt (lt_of_lt_of_le hlhs h64),
      Nat.testBit_eq_false_of_lt (lt_of_lt_of_le hsum h64)]

/-- **Bridge 2, closed.** The rotation by `16 · k + s` *is* what the chip's two steps
compute: halfword `hw` of the result is the `hwsl` pair of source halfwords `hw − k` and
`hw − k − 1`. This is `pi`'s `[[variables.virtual]]` in `spec/src/keccak_round.toml`
(`zf/spec-update@402ad9389`), where byte `b` of lane `(x,y)` is
`rot_l[src][(b + off) % 8] + rot_r[src][(b + off − 2) % 8]`.

Attempting this directly defeats `omega` -- 64 cases, each with a `% 2 ^ 64` of a product
the size of `2 ^ 95`. It follows instead from `rotl64_comp` and `rotl64_comp_halfwords`. -/
theorem rotl64_eq_recombine_shifted {a k s : ℕ} (ha : a < 2 ^ 64) (hk : k < 4) (hs : s < 16) :
    rotl64 a (16 * k + s) =
      (hwslLeft (hwOf a ((4 - k) % 4)) s + hwslRight (hwOf a ((7 - k) % 4)) s)
      + 2 ^ 16 * (hwslLeft (hwOf a ((5 - k) % 4)) s + hwslRight (hwOf a ((4 - k) % 4)) s)
      + 2 ^ 32 * (hwslLeft (hwOf a ((6 - k) % 4)) s + hwslRight (hwOf a ((5 - k) % 4)) s)
      + 2 ^ 48 * (hwslLeft (hwOf a ((7 - k) % 4)) s + hwslRight (hwOf a ((6 - k) % 4)) s) := by
  have hcomm : 16 * k + s = s + 16 * k := by omega
  rw [hcomm, ← rotl64_comp ha (by omega) (by omega) (by omega)]
  exact rotl64_comp_halfwords ha hs hk

/-! ### From halfwords to bytes

The chip does not commit halfwords. `Cxz_left`, `rot_left` and `rot_right` are **byte**
columns, two per halfword, little-endian (`keccak_rnd.rs:382`), and the recombination above
is performed one byte at a time: `rotated_Cxz[z] = Cxz_left[z] + (1 - z%2) * Cxz_right[...]`
for θ, and `pi[x][y][z] = rot_left[src][l_byte] + rot_right[src][r_byte]` for ρ. These two
lemmas say the byte-level sum is the halfword-level one, so the lane it spells is `rotl64`.

Nothing here needs the bytes to be bounded: the recombination is linear, and the hypotheses
say what each byte pair spells. The bounds matter elsewhere -- `ARE_BYTES` is what stops a
prover choosing a different pair with the same sum, which is `hwOf_rotl64`. -/

/-- The byte split a `hwsl` output is committed in: halfword `hw`'s value is byte `2·hw`
plus `2^8` times byte `2·hw + 1`. -/
def spellsHalfwords (c : ℕ → ℕ) (f : ℕ → ℕ) : Prop :=
  ∀ hw < 4, c (2 * hw) + 2 ^ 8 * c (2 * hw + 1) = f hw

/-- **The byte bridge, at offset `k`.** With `l` and `r` spelling the `hwsl` outputs of lane
`a` shifted by `s`, reading byte `b` as `l[(b + 8 - 2k) % 8] + r[(b + 6 - 2k) % 8]` spells
`rotl64 a (16·k + s)`.

`k = 0` is θ's `rotated_Cxz` (with `s = 1`, where `r`'s odd bytes are zero and the even ones
are the `Cxz_right` bits). `k = rbc x y` is ρ followed by π, and the two byte offsets are
`cols::pi_src_cols`'s `(l_byte, r_byte)` table: `(z, z+6)`, `(z+6, z+4)`, `(z+4, z+2)`,
`(z+2, z)`, all mod 8. -/
theorem ofBytes_recombine {a k s : ℕ} (ha : a < 2 ^ 64) (hk : k < 4) (hs : s < 16)
    {l r : ℕ → ℕ}
    (hl : spellsHalfwords l fun hw => hwslLeft (hwOf a hw) s)
    (hr : spellsHalfwords r fun hw => hwslRight (hwOf a hw) s) :
    BytewiseCore.ofBytes
      (l ((0 + 8 - 2 * k) % 8) + r ((0 + 6 - 2 * k) % 8))
      (l ((1 + 8 - 2 * k) % 8) + r ((1 + 6 - 2 * k) % 8))
      (l ((2 + 8 - 2 * k) % 8) + r ((2 + 6 - 2 * k) % 8))
      (l ((3 + 8 - 2 * k) % 8) + r ((3 + 6 - 2 * k) % 8))
      (l ((4 + 8 - 2 * k) % 8) + r ((4 + 6 - 2 * k) % 8))
      (l ((5 + 8 - 2 * k) % 8) + r ((5 + 6 - 2 * k) % 8))
      (l ((6 + 8 - 2 * k) % 8) + r ((6 + 6 - 2 * k) % 8))
      (l ((7 + 8 - 2 * k) % 8) + r ((7 + 6 - 2 * k) % 8))
      = rotl64 a (16 * k + s) := by
  have e0 := hl 0 (by norm_num)
  have e1 := hl 1 (by norm_num)
  have e2 := hl 2 (by norm_num)
  have e3 := hl 3 (by norm_num)
  have f0 := hr 0 (by norm_num)
  have f1 := hr 1 (by norm_num)
  have f2 := hr 2 (by norm_num)
  have f3 := hr 3 (by norm_num)
  rw [rotl64_eq_recombine_shifted ha hk hs, BytewiseCore.ofBytes]
  norm_num at e0 e1 e2 e3 f0 f1 f2 f3 ⊢
  interval_cases k <;> norm_num <;> omega

/-- θ's recombination, the `k = 0` instance, spelled the way `keccak_rnd.rs:341` writes it:
byte `b` of `rotated_Cxz` is `Cxz_left[b]` plus, when `b` is even, the carry bit of halfword
`(b/2 + 3) % 4`. The odd bytes of a shift by one are zero (`hwslRight_one_lt`), which is why
the chip holds the carries in four `Bit` columns rather than eight byte columns. -/
theorem ofBytes_recombine_one {a : ℕ} (ha : a < 2 ^ 64) {l : ℕ → ℕ} {bit : ℕ → ℕ}
    (hl : spellsHalfwords l fun hw => hwslLeft (hwOf a hw) 1)
    (hbit : ∀ hw < 4, bit hw = hwslRight (hwOf a hw) 1) :
    BytewiseCore.ofBytes
      (l 0 + bit 3) (l 1) (l 2 + bit 0) (l 3)
      (l 4 + bit 1) (l 5) (l 6 + bit 2) (l 7)
      = rotl64 a 1 := by
  have h := ofBytes_recombine (a := a) (k := 0) (s := 1) ha (by norm_num) (by norm_num) hl
    (r := fun b => if b % 2 = 0 then bit (b / 2) else 0) ?_
  · norm_num at h
    simpa using h
  · intro hw hhw
    have hb := hbit hw hhw
    have hlt : hwslRight (hwOf a hw) 1 < 2 := hwslRight_one_lt (hwOf_lt a hw)
    have h2 : (2 * hw) % 2 = 0 := by omega
    have h3 : (2 * hw + 1) % 2 = 1 := by omega
    simp only [h2, h3, reduceIte, Nat.mul_div_cancel_left _ (by norm_num : 0 < 2)]
    norm_num [hb]

/-! ### Why `KeccakRndForm::Lean` may drop the twenty `Cxz_left` checks

`bus_interactions_of` sends 1,031 interactions under `Full` and 1,011 under `Lean`; the
twenty missing ones are the `ARE_BYTES` pairs on `Cxz_left`. `keccak_rnd.rs:1057` argues they
are implied, and this is that argument, checked.

What survives without them: every `Cxz_left` byte still enters a `BYTE_ALU[XOR]` lookup on
the `D` side, as itself for odd bytes and plus a carry bit for even ones, and `BYTE_ALU`'s
operands are bytes. For an odd byte that is the check. For an even byte it leaves exactly one
value open, `-1`, reached when the carry is `1` and the sum is `0`. The θ identity then rules
it out by parity, and the field is where that bites: `-1` is `p - 1`, far above a byte, so the
identity would have to wrap, and both its sides are small enough that it cannot.

The bound is not decorative. `hwOf_rotl64` -- the uniqueness that ties `rot_left`/`rot_right`
to the rotation -- rests on `hwslLeft_add_hwslRight_lt`, which needs both halves inside a
halfword. A `Cxz_left` byte of `-1` would break that at the first step. -/

/-- The one value an even `Cxz_left` byte could take that is not a byte, ruled out.

`hop` is what the `D` lookup gives (`BYTE_ALU[XOR]`'s second operand is
`Cxz_left[b] + Cxz_right[...]`, and the table's operands are bytes); `hhi` is the odd byte
above it, which gets its own bound the same way; `hid` is the θ shift identity of
`KeccakRndConstraints` on an active row, `in·2 = right·2¹⁶ + left`, with `left` spelled from
its two bytes. -/
theorem cxzLeft_byte_of_theta {lo hi inp carry rgt : F p}
    (hop : (lo + carry).val < 2 ^ 8) (hcarry : IsBool carry) (hrgt : IsBool rgt)
    (hhi : hi.val < 2 ^ 8) (hinp : inp.val < 2 ^ 16)
    (hid : inp * 2 = rgt * 65536 + (lo + 256 * hi)) :
    lo.val < 2 ^ 8 := by
  have hval1 : ((1 : F p)).val = 1 := by
    rw [show (1 : F p) = ((1 : ℕ) : F p) by norm_num]
    exact ZMod.val_cast_of_lt (by decide)
  have hrgt2 : rgt.val < 2 := by
    rcases hrgt with h | h <;> rw [h] <;> simp [hval1]
  rcases hcarry with h0 | h1
  · simpa [h0] using hop
  -- carry = 1: the operand bound leaves `lo = -1` as the one value outside a byte
  rw [h1, ZMod.val_add, hval1] at hop
  have hlt : lo.val < p := ZMod.val_lt lo
  rcases Nat.lt_or_ge (lo.val + 1) p with hsm | hbg
  · rw [Nat.mod_eq_of_lt hsm] at hop; omega
  -- `lo.val = p - 1`, so `lo = -1`, and the identity asks an odd number to be even
  exfalso
  have hlo : lo = -1 := by
    have hv : lo.val = p - 1 := by omega
    have : lo = ((p - 1 : ℕ) : F p) := by rw [← hv, ZMod.natCast_zmod_val]
    rw [this, eq_neg_iff_add_eq_zero, show ((p - 1 : ℕ) : F p) + 1 = ((p : ℕ) : F p) by
      push_cast [Nat.cast_sub (by decide : 1 ≤ p)]; ring]
    exact ZMod.natCast_self p
  rw [hlo] at hid
  have e1 : (inp * 2 + 1 : F p) = ((2 * inp.val + 1 : ℕ) : F p) := by
    push_cast; rw [ZMod.natCast_zmod_val]; ring
  have e2 : (rgt * 65536 + 256 * hi : F p) = ((65536 * rgt.val + 256 * hi.val : ℕ) : F p) := by
    push_cast; rw [ZMod.natCast_zmod_val, ZMod.natCast_zmod_val]; ring
  have key : 2 * inp.val + 1 = 65536 * rgt.val + 256 * hi.val := by
    refine natCast_inj_of_lt (lt_p_of_lt_two_pow_40 (by omega))
      (lt_p_of_lt_two_pow_40 (by omega)) ?_
    rw [← e1, ← e2]
    linear_combination hid
  omega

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

/-- **ρ's two steps are the rotation of the specification.** The chip never rotates by
`rho x y`: `hwsl` turns each halfword by `rnc = rho % 16` (the `rot_left`/`rot_right`
columns) and π then reads bytes a whole `rbc = rho / 16` halfwords away. This says the two
together are `rotl64 _ (rho x y)`, which is what Keccak-f[1600] asks of ρ.

With this and `rotl64_eq_recombine_shifted`, ρ's columns are tied to the reference rotation
and not merely to each other. -/
theorem rho_two_steps {a : ℕ} (ha : a < 2 ^ 64) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    rotl64 (rotl64 a (rnc x y)) (16 * rbc x y) = rotl64 a (rho x y) := by
  have hrho : rho x y < 64 := rho_lt x hx y hy
  have hrbc : rbc x y < 4 := rbc_lt x hx y hy
  have hrnc : rnc x y < 16 := rnc_lt x y
  rw [rotl64_comp ha (by omega) (by omega) (by rw [rho_split] at hrho; omega)]
  congr 1
  rw [rho_split]
  omega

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
