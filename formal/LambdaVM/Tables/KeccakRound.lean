module

public import LambdaVM.Tables.KeccakRoundCore
public import LambdaVM.Buses.Keccak
public import LambdaVM.Tables.Bitwise
public import LambdaVM.Templates.IsBit
public import LambdaVM.Templates.IsByte
public import Clean.Air.CountedChannel
public import Clean.Circuit.Loops

@[expose] public section

/-!
# KECCAK_ROUND (`prover/src/tables/keccak_rnd.rs`, `spec/src/keccak_round.toml`)

One row per Keccak-f[1600] round: 1,480 columns, 141 constraints and 1,031 bus interactions,
an order of magnitude past every other chip of this model. The arithmetic is in
`KeccakRoundCore`; this file is the circuit.

## Which form

`keccak_rnd.rs` builds its interaction list under a `KeccakRndForm`, and the three forms
differ in **that list only**: `KeccakRndConstraints::eval` does not take the form, the column
layout does not move, and neither does trace generation. This file is `Full`, the type's
`Default` and the form of every build outside the block format, for one reason: its receivers
are `ARE_BYTES` and `BYTE_ALU`, which the model already carries. `Lean` drops the twenty
`ARE_BYTES` checks on `Cxz_left` (1,011 interactions), and `KeccakRoundCore.cxzLeft_byte_of_theta`
is the proof that they are implied, so moving to it costs no soundness. `LeanLocal` sends the
same lookups to `LOCAL_ARE_BYTES` and `LOCAL_BYTE_ALU`, received by `LOCAL_BYTES`
(`prover/src/tables/local_bytes.rs`, 549 lines), which is not modelled -- under it the chip
would push messages nothing pulls, the vacuity `Ensembles/DvrmStaged.lean` exists to avoid.

## Which spec

`zf/spec-update` at `402ad9389` (PR #1049), which is open. It renames `timestamp` to `key`,
`round` to `j` and `μ` to `MU`, takes the round constant as an input `rc`, names an output
`iota`, and keeps the call key a `DWordWL`, which is what `set_dword_wl` writes; `spec/main`
at `eb00ee1f1` had retyped it `Word`. The `KECCAK` signature itself is identical in all three
revisions -- see `Buses/Keccak.lean`. Column names below are the `.rs` ones, which no revision
moves.

## What is proven here, and what is not

`Row`, `main` and the index functions are the chip, and `formal/export/keccak_round.json`
differentiates them against the Rust: `lean_diff_keccak_round` matches constraints and
interactions as multisets of functions, so a column or a bus message that disagrees fails
there. `RowSpec` and `Honest` state what an active row establishes and what the generator
writes. The soundness and completeness proofs are **not** here yet: at 1,031 interactions they
are their own piece of work, and the file says so rather than carrying a `sorry`, which
`Axioms.lean` would reject anyway.
-/

namespace LambdaVM.KECCAK_ROUND
open Bitwise (ByteAlu AreBytes)
open KeccakRoundCore (rho rnc rbc)

/-! ## Columns

Field order is `cols::` order, which is what makes the exported variable numbering the Rust
column numbering. The totals: `3 + 200 + 160 + 40 + 20 + 40 + 200 + 200 + 200 + 200 + 200 + 8
+ 8 + 1 = 1480`, `cols::NUM_COLUMNS`. -/

/-- One KECCAK_ROUND row. The vectors are `cols::START`, `cols::CXZ` and the rest, each laid
out exactly as its `cols::` index helper says. -/
structure Row (F : Type) where
  timestamp0 : F
  timestamp1 : F
  round : F
  start : fields 200 F
  cxz : fields 160 F
  cxzLeft : fields 40 F
  cxzRight : fields 20 F
  dxz : fields 40 F
  theta : fields 200 F
  rotLeft : fields 200 F
  rotRight : fields 200 F
  chiAnds : fields 200 F
  chi : fields 200 F
  rc : fields 8 F
  iota : fields 8 F
  mu : F
deriving ProvableStruct

/-! ## The `cols::` index helpers

Four of the eleven vectors -- `theta`, `rot_left`, `rot_right`, `chi_ands` and `chi` -- share
`cols::theta`'s shape, so `laneIdx` serves them all. -/

/-- `cols::start(x, y, b) - cols::START`, and the same offset for `theta`, `rot_left`,
`rot_right`, `chi_ands` and `chi`: lanes laid out with `y` outermost. -/
def laneIdx (x y b : ℕ) : ℕ := (x + 5 * y) * 8 + b

/-- `cols::cxz(x, stage, b) - cols::CXZ`. -/
def cxzIdx (x stage b : ℕ) : ℕ := (x * 4 + stage) * 8 + b

/-- `cols::cxz_left(x, b) - cols::CXZ_LEFT`, and `cols::dxz(x, b) - cols::DXZ`. -/
def byteRowIdx (x b : ℕ) : ℕ := x * 8 + b

/-- `cols::cxz_right_bit(x, hw) - cols::CXZ_RIGHT`. -/
def cxzRightIdx (x hw : ℕ) : ℕ := x * 4 + hw

/-- The column a `KECCAK` message's wire position `i` reads, for the input state: the push
loop runs `x` outermost, so `i = 8·(5x + y) + b` while the column is `8·(x + 5y) + b`.
`Buses/Keccak.lean` is where that transpose is stated and why it matters. -/
def wireToLane (i : ℕ) : ℕ := laneIdx (i / 40) (i / 8 % 5) (i % 8)

/-- π's source bytes for `pi[x][y][z]`, `cols::pi_src_cols`: lane `((x + 3y) % 5, x)` read at
a halfword offset of `rbc`, which the Rust spells as a four-case table on `rbc`. The closed
form `(z + 8 - 2·rbc) % 8` and `(z + 6 - 2·rbc) % 8` agrees with it case by case
(`piSrcBytes_eq_table`), and is `pi`'s `[[variables.virtual]]` in the spec. -/
def piSrcBytes (x y z : ℕ) : ℕ × ℕ :=
  let sx := (x + 3 * y) % 5
  let k := rbc sx x
  (laneIdx sx x ((z + 8 - 2 * k) % 8), laneIdx sx x ((z + 6 - 2 * k) % 8))

set_option maxRecDepth 4000 in
/-- The closed form is `cols::pi_src_cols`'s table, on every lane and byte. -/
theorem piSrcBytes_eq_table : ∀ x < 5, ∀ y < 5, ∀ z < 8,
    piSrcBytes x y z =
      (let sx := (x + 3 * y) % 5
       let k := rbc sx x
       (laneIdx sx x (match k with | 0 => z | 1 => (z + 6) % 8 | 2 => (z + 4) % 8 | _ => (z + 2) % 8),
        laneIdx sx x (match k with | 0 => (z + 6) % 8 | 1 => (z + 4) % 8 | 2 => (z + 2) % 8 | _ => z))) := by
  decide

/-! ## Reading a column

Every index below is in range, but the circuit is written with a total accessor rather than
a proof at each of the 1,480 sites: an out-of-range read would be caught by the differential
check, which is where a column mistake belongs. -/

/-- Column `i` of a vector, `0` outside it. -/
def vget {n : ℕ} (v : Vector (Expression (F p)) n) (i : ℕ) : Expression (F p) := v[i]?.getD 0

variable (r : Var Row (F p))

@[inline] def startAt (x y b : ℕ) : Expression (F p) := vget r.start (laneIdx x y b)
@[inline] def cxzAt (x stage b : ℕ) : Expression (F p) := vget r.cxz (cxzIdx x stage b)
@[inline] def cxzLeftAt (x b : ℕ) : Expression (F p) := vget r.cxzLeft (byteRowIdx x b)
@[inline] def cxzRightAt (x hw : ℕ) : Expression (F p) := vget r.cxzRight (cxzRightIdx x hw)
@[inline] def dxzAt (x b : ℕ) : Expression (F p) := vget r.dxz (byteRowIdx x b)
@[inline] def thetaAt (x y b : ℕ) : Expression (F p) := vget r.theta (laneIdx x y b)
@[inline] def chiAt (x y b : ℕ) : Expression (F p) := vget r.chi (laneIdx x y b)
@[inline] def chiAndsAt (x y b : ℕ) : Expression (F p) := vget r.chiAnds (laneIdx x y b)

/-- `rotated_Cxz[x][b]`, the θ rotate-by-1 recombined (`keccak_rnd.rs:341`): the `Cxz_left`
byte plus, on even bytes, the carry bit of halfword `(b/2 + 3) % 4`. A virtual value; no
column holds it. -/
def rotatedCAt (x b : ℕ) : Expression (F p) :=
  if b % 2 = 0 then cxzLeftAt r x b + cxzRightAt r x ((b / 2 + 3) % 4) else cxzLeftAt r x b

/-- `pi[x][y][z]`, π recombined from its two source bytes. Virtual as well. -/
def piAt (x y z : ℕ) : Expression (F p) :=
  vget r.rotLeft (piSrcBytes x y z).1 + vget r.rotRight (piSrcBytes x y z).2

/-- A byte pair read as a halfword, the `halfword` helper of `keccak_rnd.rs:1046`. -/
def halfword (lo hi : Expression (F p)) : Expression (F p) := lo + 256 * hi


/-! ## The interaction groups

Each group is a vector of the operands its interactions carry, and `main` walks it with
`Circuit.forEach`. `prover/src/tests/lean_diff.rs` matches interactions as **multisets** of
functions, so the order within a group is free; what is not free is the set, and the
`(x, y, b)` decoding of each index below is what fixes it.
-/

/-- The 160 `BYTE_ALU[XOR]` of the parity chain: stage `0` folds `start[x][0]` with
`start[x][1]`, each later stage folds in one more lane (`keccak_rnd.rs:758`). -/
def cxzChain : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 160 :=
  Vector.ofFn fun i : Fin 160 =>
    let x := i.val / 32
    let stage := i.val % 32 / 8
    let b := i.val % 8
    if stage = 0 then (startAt r x 0 b, startAt r x 1 b, cxzAt r x 0 b)
    else (cxzAt r x (stage - 1) b, startAt r x (stage + 1) b, cxzAt r x stage b)

/-- The 20 `ARE_BYTES` pairs on `Cxz_left`, adjacent bytes batched as `is_byte.typ` advises.
Multiplicity `1`, not `μ`: these are the spec's default `cond`, and they are what `Full` has
and `Lean` drops. -/
def cxzLeftPairs : Vector (Expression (F p) × Expression (F p)) 20 :=
  Vector.ofFn fun i : Fin 20 =>
    (cxzLeftAt r (i.val / 4) (2 * (i.val % 4)), cxzLeftAt r (i.val / 4) (2 * (i.val % 4) + 1))

/-- The 40 `BYTE_ALU[XOR]` of `D[x] = C[(x-1) % 5] ⊕ rotated_C[(x+1) % 5]`. The second
operand is virtual: `rotatedCAt` recombines it from `Cxz_left` and a carry bit. -/
def dxzOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 40 :=
  Vector.ofFn fun i : Fin 40 =>
    let x := i.val / 8
    let b := i.val % 8
    (cxzAt r ((x + 4) % 5) 3 b, rotatedCAt r ((x + 1) % 5) b, dxzAt r x b)

/-- The 200 `BYTE_ALU[XOR]` of `theta[x][y] = start[x][y] ⊕ D[x]`. -/
def thetaOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 =>
    let x := i.val / 40
    let y := i.val / 8 % 5
    let b := i.val % 8
    (startAt r x y b, dxzAt r x b, thetaAt r x y b)

/-- The 200 `ARE_BYTES` pairs of ρ, one per `(rot_left, rot_right)` byte. `laneIdx` is a
bijection onto `[0, 200)`, so walking the raw index covers every lane and byte once. -/
def rotPairs : Vector (Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 => (vget r.rotLeft i.val, vget r.rotRight i.val)

/-- The 200 `BYTE_ALU[AND]` of χ:
`chi_ands[x][y] = (255 - pi[(x+1) % 5][y]) ∧ pi[(x+2) % 5][y]`. -/
def chiAndOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 =>
    let x := i.val / 40
    let y := i.val / 8 % 5
    let b := i.val % 8
    (255 - piAt r ((x + 1) % 5) y b, piAt r ((x + 2) % 5) y b, chiAndsAt r x y b)

/-- The 200 `BYTE_ALU[XOR]` of `chi[x][y] = pi[x][y] ⊕ chi_ands[x][y]`. -/
def chiXorOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 =>
    let x := i.val / 40
    let y := i.val / 8 % 5
    let b := i.val % 8
    (piAt r x y b, chiAndsAt r x y b, chiAt r x y b)

/-- The 8 `BYTE_ALU[XOR]` of ι: `iota = chi[0][0] ⊕ rc`, the only lane the round constant
touches. -/
def iotaOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 8 :=
  Vector.ofFn fun i : Fin 8 => (chiAt r 0 0 i.val, vget r.rc i.val, vget r.iota i.val)

/-- The input state in `KECCAK` wire order. -/
def startWire : Vector (Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 => vget r.start (wireToLane i.val)

/-- The output state in `KECCAK` wire order: `iota` at lane `(0,0)`, `chi` everywhere else.
Wire positions `0..7` are lane `(0,0)`, since the push loop runs `x` outermost. -/
def outWire : Vector (Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 =>
    if i.val < 8 then vget r.iota i.val else vget r.chi (wireToLane i.val)

/-! ## The constraint groups (141)

`KeccakRndConstraints::eval` emits them in this order and does not take the form. The shift
identities are μ-gated and the two `IS_BIT` groups are not, which is the asymmetry
`Tables/Branch.lean` calls deliberate: a padding row still owes its carries to be bits. -/

/-- The 20 `μ`-free `IS_BIT` on the θ carries. `cxzRightIdx` is a bijection onto `[0, 20)`. -/
def cxzRightBits : Vector (Expression (F p)) 20 :=
  Vector.ofFn fun i : Fin 20 => vget r.cxzRight i.val

/-- The 20 θ shift identities, `μ·(in·2 − right·2¹⁶ − left)`: `rnc = 1` for the rotate-by-1,
so the carry is one bit and `right` is a single column rather than a byte pair. -/
def thetaShifts : Vector (Expression (F p)) 20 :=
  Vector.ofFn fun i : Fin 20 =>
    let x := i.val / 4
    let hw := i.val % 4
    let inp := halfword (cxzAt r x 3 (2 * hw)) (cxzAt r x 3 (2 * hw + 1))
    let lft := halfword (cxzLeftAt r x (2 * hw)) (cxzLeftAt r x (2 * hw + 1))
    r.mu * (inp * 2 - cxzRightAt r x hw * 65536 - lft)

/-- The 100 ρ shift identities, `μ·(in·2^rnc − right·2¹⁶ − left)`, one per lane and halfword.
The general form covers `rnc = 0`, where it pins `right = 0` and `left = in`. -/
def rhoShifts : Vector (Expression (F p)) 100 :=
  Vector.ofFn fun i : Fin 100 =>
    let x := i.val / 20
    let y := i.val / 4 % 5
    let hw := i.val % 4
    let inp := halfword (thetaAt r x y (2 * hw)) (thetaAt r x y (2 * hw + 1))
    let lft := halfword (vget r.rotLeft (laneIdx x y (2 * hw)))
                        (vget r.rotLeft (laneIdx x y (2 * hw + 1)))
    let rgt := halfword (vget r.rotRight (laneIdx x y (2 * hw)))
                        (vget r.rotRight (laneIdx x y (2 * hw + 1)))
    r.mu * (inp * (((2 ^ rnc x y : ℕ) : F p) : Expression (F p)) - rgt * 65536 - lft)

/-! ## The circuit -/

/-- `BYTE_ALU`, `ARE_BYTES` and the two chip buses, with pulls of multiplicity up to `muMax`.
`μ` is a bit here, so `pullIf` would do; `Buses/Canonical.lean` is why it is not used. -/
abbrev ByteAluC : RawChannel (F p) := ByteAlu.counted muMax
abbrev KeccakRcC : RawChannel (F p) := KeccakRc.channel.counted muMax

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- IO: KECCAK, the state this round starts from, pushed μ times
  Keccak.channel.emitUpTo muMax r.mu
    ⟨r.timestamp0, r.timestamp1, r.round, startWire r⟩
  -- IO: KECCAK, the state it ends at, pulled μ times. Round `j`'s pull meets round `j+1`'s
  -- push, which is what makes this row's output the next row's input.
  Keccak.channel.pullUpTo muMax r.mu
    ⟨r.timestamp0, r.timestamp1, r.round + 1, outWire r⟩
  -- IO: KECCAK_RC[round] -> rc[8]
  KeccakRc.channel.pullUpTo muMax r.mu
    ⟨r.round, vget r.rc 0, vget r.rc 1, vget r.rc 2, vget r.rc 3,
     vget r.rc 4, vget r.rc 5, vget r.rc 6, vget r.rc 7⟩
  -- θ: the parity chain
  Circuit.forEach (cxzChain r) fun q =>
    ByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  -- θ: the twenty byte checks `Lean` drops
  Circuit.forEach (cxzLeftPairs r) fun q => areBytes q.1 q.2
  -- θ: D, and the state after θ
  Circuit.forEach (dxzOps r) fun q =>
    ByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  Circuit.forEach (thetaOps r) fun q =>
    ByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  -- ρ: the byte checks that make the (left, right) decomposition unique
  Circuit.forEach (rotPairs r) fun q => areBytes q.1 q.2
  -- χ
  Circuit.forEach (chiAndOps r) fun q =>
    ByteAlu.pullUpTo muMax r.mu ⟨(opselAND : F p), q.1, q.2.1, q.2.2⟩
  Circuit.forEach (chiXorOps r) fun q =>
    ByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  -- ι
  Circuit.forEach (iotaOps r) fun q =>
    ByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  -- constraints
  Circuit.forEach (cxzRightBits r) fun b => isBit b
  Circuit.forEach (thetaShifts r) fun e => assertZero e
  Circuit.forEach (rhoShifts r) fun e => assertZero e
  isBit r.mu

/-! ## The index functions are bijections

Three of the groups above walk a raw index and claim it covers every lane, byte or halfword
once. That is what makes the exported interaction set the Rust's, and `decide` settles it on
ranges this small. -/

set_option maxRecDepth 4000 in
/-- `laneIdx` is onto `[0, 200)`, so `rotPairs` covers every `(x, y, b)`. -/
theorem laneIdx_surj : ∀ i < 200, ∃ x < 5, ∃ y < 5, ∃ b < 8, laneIdx x y b = i := by decide

/-- and injective on it, so it covers each exactly once. Forty thousand cases are past what
`decide` will enumerate; the index is linear, so `omega` settles it instead. -/
theorem laneIdx_inj {x y b x' y' b' : ℕ} (hx : x < 5) (hx' : x' < 5) (hb : b < 8) (hb' : b' < 8)
    (h : laneIdx x y b = laneIdx x' y' b') : x = x' ∧ y = y' ∧ b = b' := by
  simp only [laneIdx] at h; omega

set_option maxRecDepth 2000 in
/-- `cxzRightIdx` is onto `[0, 20)`, so `cxzRightBits` is the twenty `IS_BIT`. -/
theorem cxzRightIdx_surj : ∀ i < 20, ∃ x < 5, ∃ hw < 4, cxzRightIdx x hw = i := by decide

set_option maxRecDepth 4000 in
/-- `cxzIdx` is onto `[0, 160)`, which is what `cxzChain`'s decoding of its index relies on. -/
theorem cxzIdx_surj : ∀ i < 160, ∃ x < 5, ∃ stage < 4, ∃ b < 8, cxzIdx x stage b = i := by decide

/-- `wireToLane` is injective on `[0, 200)`, so the `KECCAK` message carries each byte of the
state exactly once -- transposed, but once. -/
theorem wireToLane_inj {i j : ℕ} (hi : i < 200) (hj : j < 200) (h : wireToLane i = wireToLane j) :
    i = j := by
  -- `i = 40·(i/40) + 8·(i/8 % 5) + i % 8`, so the three pieces the index decodes recover it
  have hdd : ∀ k : ℕ, k / 40 = k / 8 / 5 := fun k => by
    rw [Nat.div_div_eq_div_mul]
  have hi1 := Nat.div_add_mod i 8
  have hi2 := Nat.div_add_mod (i / 8) 5
  have hj1 := Nat.div_add_mod j 8
  have hj2 := Nat.div_add_mod (j / 8) 5
  simp only [wireToLane, laneIdx] at h
  rw [hdd i, hdd j] at h
  omega

set_option maxRecDepth 4000 in
/-- π's two source bytes are columns of the lane they claim, never out of range. -/
theorem piSrcBytes_lt : ∀ x < 5, ∀ y < 5, ∀ z < 8,
    (piSrcBytes x y z).1 < 200 ∧ (piSrcBytes x y z).2 < 200 := by decide

/-! ## What a row means

`RowSpec` is the statement soundness has to reach and `Honest` the one completeness starts
from. **Neither is proven here.** The chip above is checked against the Rust by
`lean_diff_keccak_round` -- same columns, same 141 constraints, same 1,031 interactions, in
both directions -- and `KeccakRoundCore` carries the arithmetic each step needs, ρ's
composition included. What is missing is the argument joining them, and at 1,031 interactions
that is its own piece of work rather than a tail of this one. Stating the target here is how
the next person starts from the right place instead of guessing it. -/

/-- Byte `i` of a committed vector, as a natural. -/
def vval {n : ℕ} (v : Vector (F p) n) (i : ℕ) : ℕ := (v[i]?.getD 0).val

/-- Eight consecutive bytes of a committed vector as a 64-bit little-endian lane, which is
how `set_dword_bl` writes every lane of the trace. -/
def laneOf {n : ℕ} (v : Vector (F p) n) (i : ℕ) : ℕ :=
  BytewiseCore.ofBytes (vval v i) (vval v (i + 1)) (vval v (i + 2)) (vval v (i + 3))
    (vval v (i + 4)) (vval v (i + 5)) (vval v (i + 6)) (vval v (i + 7))

/-- The state this row starts from. -/
def Row.inState (r : Row (F p)) : KeccakRoundCore.St := fun x y => laneOf r.start (laneIdx x y 0)

/-- The state it ends at: `iota` at lane `(0,0)`, `chi` everywhere else -- the columns the
`KECCAK` send carries. -/
def Row.outState (r : Row (F p)) : KeccakRoundCore.St := fun x y =>
  if x = 0 ∧ y = 0 then laneOf r.iota 0 else laneOf r.chi (laneIdx x y 0)

/-- **What an active row establishes.** The round index is one of the 24 -- a conclusion, not
a premise, because the chip pulls `KECCAK_RC[round]` and that channel has rows for no other --
and the state it sends is one Keccak-f[1600] round of the state it receives.

Nothing is assumed of the `start` bytes. They are free witness, but every one of them enters
a `BYTE_ALU[XOR]` lookup (lanes `y = 0` and `y = 1` through the parity chain's first stage,
the rest through θ's final XOR), and `BYTE_ALU`'s operands are bytes, so their range is a
conclusion too. That is what makes `Buses/Keccak.lean`'s `Guarantees = True` harmless: the
chip owes nothing to its puller and takes nothing from it.

**Not proven.** See the section header. -/
def RowSpec (r : Row (F p)) : Prop :=
  r.mu ≠ 0 →
    r.round.val < KeccakRc.numRows ∧
    ∀ x < 5, ∀ y < 5, r.outState x y = KeccakRoundCore.round r.inState r.round.val x y

/-- **What the generator writes.** `fill_op` fills every column from `start` and the round, so
an honest row is determined by those; a padding row is `zeroed_fe_vec`'s all-zero row, which
is honest here because `start = 0` carries through θ, ρ and χ as zero -- ι is the exception,
and μ = 0 is what keeps it from being asked for.

`μ` is a **bit**, not a byte: `KeccakRndConstraints` ends with `μ·(1 − μ)`, and
`keccak_rnd.rs:1152` gives the reason -- one row per round, so the table never deduplicates.
Every other chip of this model that counts pulls has a byte there.

**Not proven.** See the section header. -/
def Honest (r : Row (F p)) : Prop :=
  IsBool r.mu ∧
  (∀ i < 200, vval r.start i < 2 ^ 8) ∧
  r.round.val < KeccakRc.numRows ∧
  ∀ x < 5, ∀ y < 5,
    (if x = 0 ∧ y = 0 then laneOf r.iota 0 else laneOf r.chi (laneIdx x y 0))
      = KeccakRoundCore.round (fun x y => laneOf r.start (laneIdx x y 0)) r.round.val x y

end LambdaVM.KECCAK_ROUND
