module

public import LambdaVM.Tables.KeccakRoundCore
public import LambdaVM.Buses.Keccak
public import LambdaVM.Tables.Bitwise
public import LambdaVM.Tables.LocalBytes
public import LambdaVM.Templates.IsBit
public import Clean.Air.CountedChannel
public import Clean.Circuit.Loops

@[expose] public section

/-!
# KECCAK_ROUND (`prover/src/tables/keccak_rnd.rs`, `spec/src/keccak_round.toml`)

One row per Keccak-f[1600] round: 1,480 columns, 141 constraints and 1,011 bus interactions,
an order of magnitude past every other chip of this model. The arithmetic is in
`KeccakRoundCore`; this file is the circuit.

## Which form

`keccak_rnd.rs` builds its interaction list under a `KeccakRndForm`, and the three forms
differ in **that list only**: `KeccakRndConstraints::eval` does not take the form, the column
layout does not move, and neither does trace generation. This file is `LeanLocal`. `Lean`
drops the twenty `ARE_BYTES` checks on `Cxz_left` that `Full` sends, leaving 1,011
interactions, and `KeccakRoundCore.cxzLeft_byte_of_theta` is the proof that they are implied;
`LeanLocal` is that list with every `ARE_BYTES` lookup sent to `LOCAL_ARE_BYTES` and every
`BYTE_ALU` lookup to `LOCAL_BYTE_ALU`, both received by `LOCAL_BYTES` (`Tables/LocalBytes.lean`).
It is the form the block format runs by default -- `BlockFormat::DEFAULT`, what `cli prove`
proves, through `block_whir::format::B3_BASE_KECCAK_RND`. `Full` is the type's `#[default]`
and still what the whole-run builder uses; it differs from this file only in which channels
the lookups name and in the twenty extra checks.

## Which spec

`zf/spec-update` at `402ad9389` (PR #1049), which is open. It renames `timestamp` to `key`,
`round` to `j` and `μ` to `MU`, takes the round constant as an input `rc`, names an output
`iota`, and keeps the call key a `DWordWL`, which is what `set_dword_wl` writes; `spec/main`
at `eb00ee1f1` had retyped it `Word`. The `KECCAK` signature itself is identical in all three
revisions -- see `Buses/Keccak.lean`. Column names below are the `.rs` ones, which no revision
moves.

## What is proven here

`Row`, `main` and the index functions are the chip, and `formal/export/keccak_round.json`
differentiates them against the Rust: `lean_diff_keccak_round` matches constraints and
interactions as multisets of functions, so a column or a bus message that disagrees fails
there. `RowSpec` and `Honest` state what an active row establishes and what the generator
writes, and `circuit` proves both directions between them.

Soundness: a row that satisfies the 141 constraints and whose 1,011 pulls are answered sends,
when it is active, one round of Keccak-f[1600] from the state it receives to the state it
pushes. Completeness: an honest row satisfies the constraints and every pull it makes is
legal. The Keccak arithmetic is written once, in `rowSpec_of_honest`: soundness derives
`Honest` from the lookups and applies it, completeness assumes `Honest` and owes the
constraints instead, so what the two proofs share is that structure and not the lemma.

The chip is in **no ensemble**, and that is deliberate rather than pending. Its `KECCAK` push
is answered by `keccak_w.rs`, the sponge, which is not modelled; putting this chip in an
ensemble on its own would push messages nothing pulls, and a balanced witness would then force
`μ = 0` on every row and make the row theorem vacuous. That is the defect
`Ensembles/DvrmStaged.lean` records having had. An ensemble is worth building once the sponge
has a model to pull against.
-/

namespace LambdaVM.KECCAK_ROUND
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

Five of the row's vectors -- `theta`, `rot_left`, `rot_right`, `chi_ands` and `chi` -- share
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

/-- The 160 `LOCAL_BYTE_ALU[XOR]` of the parity chain: stage `0` folds `start[x][0]` with
`start[x][1]`, each later stage folds in one more lane (`keccak_rnd.rs:758`). -/
def cxzChain : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 160 :=
  Vector.ofFn fun i : Fin 160 =>
    let x := i.val / 32
    let stage := i.val % 32 / 8
    let b := i.val % 8
    if stage = 0 then (startAt r x 0 b, startAt r x 1 b, cxzAt r x 0 b)
    else (cxzAt r x (stage - 1) b, startAt r x (stage + 1) b, cxzAt r x stage b)

-- The 20 `ARE_BYTES` pairs on `Cxz_left` that `KeccakRndForm::Full` sends have no definition
-- here, because this model is `LeanLocal` and does not send them. They are not lost: the
-- soundness proof derives the same bound from the `D` operands and the θ identity, which is
-- what `keccak_rnd.rs:819` claims when it drops them.

/-- The 40 `LOCAL_BYTE_ALU[XOR]` of `D[x] = C[(x-1) % 5] ⊕ rotated_C[(x+1) % 5]`. The second
operand is virtual: `rotatedCAt` recombines it from `Cxz_left` and a carry bit. -/
def dxzOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 40 :=
  Vector.ofFn fun i : Fin 40 =>
    let x := i.val / 8
    let b := i.val % 8
    (cxzAt r ((x + 4) % 5) 3 b, rotatedCAt r ((x + 1) % 5) b, dxzAt r x b)

/-- The 200 `LOCAL_BYTE_ALU[XOR]` of `theta[x][y] = start[x][y] ⊕ D[x]`. -/
def thetaOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 =>
    let x := i.val / 40
    let y := i.val / 8 % 5
    let b := i.val % 8
    (startAt r x y b, dxzAt r x b, thetaAt r x y b)

/-- The 200 `LOCAL_ARE_BYTES` pairs of ρ, one per `(rot_left, rot_right)` byte. `laneIdx` is a
bijection onto `[0, 200)`, so walking the raw index covers every lane and byte once. -/
def rotPairs : Vector (Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 => (vget r.rotLeft i.val, vget r.rotRight i.val)

/-- The 200 `LOCAL_BYTE_ALU[AND]` of χ:
`chi_ands[x][y] = (255 - pi[(x+1) % 5][y]) ∧ pi[(x+2) % 5][y]`. -/
def chiAndOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 =>
    let x := i.val / 40
    let y := i.val / 8 % 5
    let b := i.val % 8
    (255 - piAt r ((x + 1) % 5) y b, piAt r ((x + 2) % 5) y b, chiAndsAt r x y b)

/-- The 200 `LOCAL_BYTE_ALU[XOR]` of `chi[x][y] = pi[x][y] ⊕ chi_ands[x][y]`. -/
def chiXorOps : Vector (Expression (F p) × Expression (F p) × Expression (F p)) 200 :=
  Vector.ofFn fun i : Fin 200 =>
    let x := i.val / 40
    let y := i.val / 8 % 5
    let b := i.val % 8
    (piAt r x y b, chiAndsAt r x y b, chiAt r x y b)

/-- The 8 `LOCAL_BYTE_ALU[XOR]` of ι: `iota = chi[0][0] ⊕ rc`, the only lane the round constant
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

/-- `LOCAL_BYTE_ALU`, `LOCAL_ARE_BYTES` and the two chip buses, with pulls of multiplicity up to `muMax`.
`μ` is a bit here, so `pullIf` would do; `Buses/Canonical.lean` is why it is not used. -/
abbrev ByteAluC : RawChannel (F p) := LocalBytes.LocalByteAlu.counted muMax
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
    LocalBytes.LocalByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  -- θ: D, and the state after θ
  Circuit.forEach (dxzOps r) fun q =>
    LocalBytes.LocalByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  Circuit.forEach (thetaOps r) fun q =>
    LocalBytes.LocalByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  -- ρ: the byte checks that make the (left, right) decomposition unique
  Circuit.forEach (rotPairs r) fun q => LocalBytes.localAreBytes q.1 q.2
  -- χ
  Circuit.forEach (chiAndOps r) fun q =>
    LocalBytes.LocalByteAlu.pullUpTo muMax r.mu ⟨(opselAND : F p), q.1, q.2.1, q.2.2⟩
  Circuit.forEach (chiXorOps r) fun q =>
    LocalBytes.LocalByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
  -- ι
  Circuit.forEach (iotaOps r) fun q =>
    LocalBytes.LocalByteAlu.pullUpTo muMax r.mu ⟨(opselXOR : F p), q.1, q.2.1, q.2.2⟩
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

`RowSpec` is the statement soundness reaches and `Honest` the one completeness starts from.
Both are proven, in `circuit` below. The chip is also checked against the Rust by
`lean_diff_keccak_round` -- same columns, same 141 constraints, same 1,011 interactions, in
both directions -- and `KeccakRoundCore` carries the arithmetic each step needs, ρ's
composition included. The two are independent: the differential says the model is this chip,
`circuit` says this chip computes a Keccak round. -/

/-- Byte `i` of a committed vector, as a natural. -/
def vval {n : ℕ} (v : Vector (F p) n) (i : ℕ) : ℕ := (v[i]?.getD 0).val

/-- Eight consecutive bytes of a committed vector as a 64-bit little-endian lane, which is
how `set_dword_bl` writes every lane of the trace. -/
def laneOf {n : ℕ} (v : Vector (F p) n) (i : ℕ) : ℕ :=
  BytewiseCore.ofBytes (vval v i) (vval v (i + 1)) (vval v (i + 2)) (vval v (i + 3))
    (vval v (i + 4)) (vval v (i + 5)) (vval v (i + 6)) (vval v (i + 7))

/-- Reading a committed column out of the evaluated row is evaluating the column's
expression. `vget` is total, so this covers the out-of-range index too, where both sides are
zero; that is why the index lemmas above never have to travel with the circuit. -/
theorem eval_vget {n : ℕ} (env : Environment (F p)) (v : fields n (Expression (F p))) (i : ℕ) :
    Expression.eval env (vget v i) = (Eval.eval env v)[i]?.getD 0 := by
  rcases Nat.lt_or_ge i n with hi | hi
  · simp only [vget, Vector.getElem?_eq_getElem hi, Option.getD_some]
    exact ProvableType.getElem_eval_fields env v i hi
  · simp only [vget, Vector.getElem?_eq_none (by omega), Option.getD_none, Expression.eval]

/-! ### From bytes to lanes

Every hypothesis the circuit hands over is about one byte. Every statement the `Core` makes is
about one 64-bit lane. These three carry one to the other, and they are the only place that
crossing happens. -/

/-- Eight byte equations compose into one lane equation, for any of the three bitwise
operations: `ofBytes` is `horner`, and `BytewiseCore.compose` is the composition law. This is
the only place the model crosses from a byte to a lane. -/
theorem lane_of_bytes {g f} (hg : BytewiseCore.Bitwise g f)
    (hlt : ∀ x y, x < 2 ^ 8 → y < 2 ^ 8 → g x y < 2 ^ 8) {a b c : ℕ → ℕ}
    (ha : ∀ i < 8, a i < 2 ^ 8) (hb : ∀ i < 8, b i < 2 ^ 8)
    (h : ∀ i < 8, c i = g (a i) (b i)) :
    BytewiseCore.ofBytes (c 0) (c 1) (c 2) (c 3) (c 4) (c 5) (c 6) (c 7)
      = g (BytewiseCore.ofBytes (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7))
          (BytewiseCore.ofBytes (b 0) (b 1) (b 2) (b 3) (b 4) (b 5) (b 6) (b 7)) := by
  rw [BytewiseCore.compose hg hlt (ha 0 (by norm_num)) (ha 1 (by norm_num))
    (ha 2 (by norm_num)) (ha 3 (by norm_num)) (ha 4 (by norm_num)) (ha 5 (by norm_num))
    (ha 6 (by norm_num)) (ha 7 (by norm_num)) (hb 0 (by norm_num)) (hb 1 (by norm_num))
    (hb 2 (by norm_num)) (hb 3 (by norm_num)) (hb 4 (by norm_num)) (hb 5 (by norm_num))
    (hb 6 (by norm_num)) (hb 7 (by norm_num))]
  rw [h 0 (by norm_num), h 1 (by norm_num), h 2 (by norm_num), h 3 (by norm_num),
    h 4 (by norm_num), h 5 (by norm_num), h 6 (by norm_num), h 7 (by norm_num)]

/-- A lane is a lane: eight bytes recombine below `2 ^ 64`. -/
theorem laneOf_lt {n : ℕ} {v : Vector (F p) n} {i : ℕ} (h : ∀ b < 8, vval v (i + b) < 2 ^ 8) :
    laneOf v i < 2 ^ 64 := by
  have h0 := h 0 (by norm_num); have h1 := h 1 (by norm_num); have h2 := h 2 (by norm_num)
  have h3 := h 3 (by norm_num); have h4 := h 4 (by norm_num); have h5 := h 5 (by norm_num)
  have h6 := h 6 (by norm_num); have h7 := h 7 (by norm_num)
  simp only [laneOf, BytewiseCore.ofBytes, Nat.add_zero] at *
  omega

/-- The state this row starts from. -/
def Row.inState (r : Row (F p)) : KeccakRoundCore.St := fun x y => laneOf r.start (laneIdx x y 0)

/-- The state it ends at: `iota` at lane `(0,0)`, `chi` everywhere else -- the columns the
`KECCAK` send carries. -/
def Row.outState (r : Row (F p)) : KeccakRoundCore.St := fun x y =>
  if x = 0 ∧ y = 0 then laneOf r.iota 0 else laneOf r.chi (laneIdx x y 0)

/-! ### The committed values, read as naturals

`Honest` and the completeness proof both talk about what the generator puts in each column.
These name the readings, so the two never spell the same thing differently. -/

/-- Byte `b` of `Cxz_left[x]` plus, on an even byte, the carry bit `rotated_Cxz` adds -- the
value `rotatedCAt` evaluates to. -/
def rotatedCVal (r : Row (F p)) (x b : ℕ) : ℕ :=
  vval r.cxzLeft (byteRowIdx x b)
    + (if b % 2 = 0 then vval r.cxzRight (cxzRightIdx x ((b / 2 + 3) % 4)) else 0)

/-- Byte `z` of `pi[x][y]`, the sum of its two source bytes -- the value `piAt` evaluates to. -/
def piVal (r : Row (F p)) (x y z : ℕ) : ℕ :=
  vval r.rotLeft (piSrcBytes x y z).1 + vval r.rotRight (piSrcBytes x y z).2

/-- A byte pair read as a halfword. -/
def hwVal (lo hi : ℕ) : ℕ := lo + 256 * hi

/-- A lane is its four halfwords, which is the shape every shift identity reads it in. -/
theorem laneOf_eq_halfwords {n : ℕ} (v : Vector (F p) n) (i : ℕ) :
    laneOf v i = hwVal (vval v (i + 0)) (vval v (i + 1))
      + 2 ^ 16 * hwVal (vval v (i + 2)) (vval v (i + 3))
      + 2 ^ 32 * hwVal (vval v (i + 4)) (vval v (i + 5))
      + 2 ^ 48 * hwVal (vval v (i + 6)) (vval v (i + 7)) := by
  simp only [laneOf, BytewiseCore.ofBytes, hwVal, Nat.add_zero]
  ring

/-! ### Index arithmetic the lane lemmas lean on

Each of the three index functions is `(lane base) + b`, which is what lets a lane be read as
eight consecutive entries, and each stays inside its vector. -/

theorem laneIdx_add (x y b : ℕ) : laneIdx x y b = laneIdx x y 0 + b := by
  simp only [laneIdx]; omega
theorem cxzIdx_add (x stage b : ℕ) : cxzIdx x stage b = cxzIdx x stage 0 + b := by
  simp only [cxzIdx]; omega
theorem byteRowIdx_add (x b : ℕ) : byteRowIdx x b = byteRowIdx x 0 + b := by
  simp only [byteRowIdx]; omega
theorem laneIdx_lt {x y b : ℕ} (hx : x < 5) (hy : y < 5) (hb : b < 8) : laneIdx x y b < 200 := by
  simp only [laneIdx]; omega
theorem cxzIdx_lt {x stage b : ℕ} (hx : x < 5) (hs : stage < 4) (hb : b < 8) :
    cxzIdx x stage b < 160 := by simp only [cxzIdx]; omega
theorem byteRowIdx_lt {x b : ℕ} (hx : x < 5) (hb : b < 8) : byteRowIdx x b < 40 := by
  simp only [byteRowIdx]; omega
theorem cxzRightIdx_lt {x hw : ℕ} (hx : x < 5) (hhw : hw < 4) : cxzRightIdx x hw < 20 := by
  simp only [cxzRightIdx]; omega

/-- Eight byte XORs are one lane XOR. Seven of the nine `LOCAL_BYTE_ALU` groups end here. The
byte functions are instantiated before `laneOf` is unfolded: going the other way leaves
`(fun b => _) 0` redexes that `rw` spends its whole heartbeat budget on. -/
theorem laneOf_xor {m n k : ℕ} {u : Vector (F p) m} {v : Vector (F p) n} {w : Vector (F p) k}
    {iu iv iw : ℕ} (hu : ∀ b < 8, vval u (iu + b) < 2 ^ 8) (hv : ∀ b < 8, vval v (iv + b) < 2 ^ 8)
    (h : ∀ b < 8, vval w (iw + b) = vval u (iu + b) ^^^ vval v (iv + b)) :
    laneOf w iw = laneOf u iu ^^^ laneOf v iv := by
  have k0 := h 0 (by norm_num); have k1 := h 1 (by norm_num); have k2 := h 2 (by norm_num)
  have k3 := h 3 (by norm_num); have k4 := h 4 (by norm_num); have k5 := h 5 (by norm_num)
  have k6 := h 6 (by norm_num); have k7 := h 7 (by norm_num)
  simp only [laneOf, Nat.add_zero] at k0 ⊢
  rw [k0, k1, k2, k3, k4, k5, k6, k7]
  exact (BytewiseCore.compose BytewiseCore.bitwise_xor
    (fun _ _ hx hy => BytewiseCore.xor_lt hx hy)
    (by simpa using hu 0 (by norm_num)) (hu 1 (by norm_num)) (hu 2 (by norm_num))
    (hu 3 (by norm_num)) (hu 4 (by norm_num)) (hu 5 (by norm_num)) (hu 6 (by norm_num))
    (hu 7 (by norm_num)) (by simpa using hv 0 (by norm_num)) (hv 1 (by norm_num))
    (hv 2 (by norm_num)) (hv 3 (by norm_num)) (hv 4 (by norm_num)) (hv 5 (by norm_num))
    (hv 6 (by norm_num)) (hv 7 (by norm_num))).symm

/-- The variant whose operands are byte functions rather than columns: `rotated_Cxz` and
`pi` are virtual, so neither is a vector to index into. -/
theorem laneOf_xor_of {k : ℕ} {w : Vector (F p) k} {a b' : ℕ → ℕ} {iw : ℕ}
    (ha : ∀ i < 8, a i < 2 ^ 8) (hb : ∀ i < 8, b' i < 2 ^ 8)
    (h : ∀ i < 8, vval w (iw + i) = a i ^^^ b' i) :
    laneOf w iw = BytewiseCore.ofBytes (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7)
      ^^^ BytewiseCore.ofBytes (b' 0) (b' 1) (b' 2) (b' 3) (b' 4) (b' 5) (b' 6) (b' 7) := by
  have k0 := h 0 (by norm_num); have k1 := h 1 (by norm_num); have k2 := h 2 (by norm_num)
  have k3 := h 3 (by norm_num); have k4 := h 4 (by norm_num); have k5 := h 5 (by norm_num)
  have k6 := h 6 (by norm_num); have k7 := h 7 (by norm_num)
  simp only [laneOf, Nat.add_zero] at k0 ⊢
  rw [k0, k1, k2, k3, k4, k5, k6, k7]
  exact (BytewiseCore.compose BytewiseCore.bitwise_xor
    (fun _ _ hx hy => BytewiseCore.xor_lt hx hy)
    (ha 0 (by norm_num)) (ha 1 (by norm_num)) (ha 2 (by norm_num)) (ha 3 (by norm_num))
    (ha 4 (by norm_num)) (ha 5 (by norm_num)) (ha 6 (by norm_num)) (ha 7 (by norm_num))
    (hb 0 (by norm_num)) (hb 1 (by norm_num)) (hb 2 (by norm_num)) (hb 3 (by norm_num))
    (hb 4 (by norm_num)) (hb 5 (by norm_num)) (hb 6 (by norm_num))
    (hb 7 (by norm_num))).symm

/-- The same for χ's AND, whose first operand is a complement and so is not a column. -/
theorem laneOf_and_of {k : ℕ} {w : Vector (F p) k} {a b' : ℕ → ℕ} {iw : ℕ}
    (ha : ∀ i < 8, a i < 2 ^ 8) (hb : ∀ i < 8, b' i < 2 ^ 8)
    (h : ∀ i < 8, vval w (iw + i) = a i &&& b' i) :
    laneOf w iw = BytewiseCore.ofBytes (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7)
      &&& BytewiseCore.ofBytes (b' 0) (b' 1) (b' 2) (b' 3) (b' 4) (b' 5) (b' 6) (b' 7) := by
  have k0 := h 0 (by norm_num); have k1 := h 1 (by norm_num); have k2 := h 2 (by norm_num)
  have k3 := h 3 (by norm_num); have k4 := h 4 (by norm_num); have k5 := h 5 (by norm_num)
  have k6 := h 6 (by norm_num); have k7 := h 7 (by norm_num)
  simp only [laneOf, Nat.add_zero] at k0 ⊢
  rw [k0, k1, k2, k3, k4, k5, k6, k7]
  exact (BytewiseCore.compose BytewiseCore.bitwise_and (fun _ _ hx _ => BytewiseCore.and_lt hx)
    (ha 0 (by norm_num)) (ha 1 (by norm_num)) (ha 2 (by norm_num)) (ha 3 (by norm_num))
    (ha 4 (by norm_num)) (ha 5 (by norm_num)) (ha 6 (by norm_num)) (ha 7 (by norm_num))
    (hb 0 (by norm_num)) (hb 1 (by norm_num)) (hb 2 (by norm_num)) (hb 3 (by norm_num))
    (hb 4 (by norm_num)) (hb 5 (by norm_num)) (hb 6 (by norm_num))
    (hb 7 (by norm_num))).symm

/-- A pair of bytes is a halfword. -/
theorem hwVal_lt {lo hi : ℕ} (hlo : lo < 2 ^ 8) (hhi : hi < 2 ^ 8) : hwVal lo hi < 2 ^ 16 := by
  simp only [hwVal]; omega

/-- The halfword a lane's two bytes spell is the lane's halfword. Stated on the four
halfwords rather than the eight bytes: `omega` reads a four-term sum of bounded atoms, and
the eight-term one with `2 ^ 56` in it defeats it. -/
theorem hwOf_laneOf {n : ℕ} {v : Vector (F p) n} {i hw : ℕ}
    (hb : ∀ b < 8, vval v (i + b) < 2 ^ 8) (hhw : hw < 4) :
    KeccakRoundCore.hwOf (laneOf v i) hw
      = hwVal (vval v (i + 2 * hw)) (vval v (i + 2 * hw + 1)) := by
  have e := laneOf_eq_halfwords v i
  have b0 : hwVal (vval v (i + 0)) (vval v (i + 1)) < 2 ^ 16 :=
    hwVal_lt (hb 0 (by norm_num)) (hb 1 (by norm_num))
  have b1 : hwVal (vval v (i + 2)) (vval v (i + 3)) < 2 ^ 16 :=
    hwVal_lt (hb 2 (by norm_num)) (hb 3 (by norm_num))
  have b2 : hwVal (vval v (i + 4)) (vval v (i + 5)) < 2 ^ 16 :=
    hwVal_lt (hb 4 (by norm_num)) (hb 5 (by norm_num))
  have b3 : hwVal (vval v (i + 6)) (vval v (i + 7)) < 2 ^ 16 :=
    hwVal_lt (hb 6 (by norm_num)) (hb 7 (by norm_num))
  obtain ⟨e0, e1, e2, e3⟩ := KeccakRoundCore.hwOf_of_halfwords b0 b1 b2 b3
  rw [e]
  interval_cases hw
  · simpa using e0
  · simpa using e1
  · simpa using e2
  · simpa using e3

/-- A shift identity on naturals pins both halves: `h·2^s = right·2^16 + left` with `left` a
halfword and `right` below `2^s` has `hwsl_split`'s two values as its only solution. This is
where a committed `(rot_left, rot_right)` pair becomes `hwslLeft` and `hwslRight`. -/
theorem hwsl_of_shift {h left right s : ℕ} (hh : h < 2 ^ 16) (hs : s ≤ 16)
    (hl : left < 2 ^ 16)
    (hid : h * 2 ^ s = right * 2 ^ 16 + left) :
    left = KeccakRoundCore.hwslLeft h s ∧ right = KeccakRoundCore.hwslRight h s := by
  have hsplit := KeccakRoundCore.hwsl_split h hs
  have hlt := KeccakRoundCore.hwslLeft_lt h s
  have hrt := KeccakRoundCore.hwslRight_lt hh hs
  omega

/-! ### Decoding a group index

`main` walks each group by its raw index and decodes `(x, y, b)` out of it. Soundness needs
the other direction: given `(x, y, b)`, which entry of the group carries it. These are the
inverses, and `omega` settles each because the divisors are literals. -/

theorem dec160 {x s b : ℕ} (_hx : x < 5) (hs : s < 4) (hb : b < 8) :
    (32 * x + 8 * s + b) / 32 = x ∧ (32 * x + 8 * s + b) % 32 / 8 = s
      ∧ (32 * x + 8 * s + b) % 8 = b := by omega
theorem dec200 {x y b : ℕ} (_hx : x < 5) (hy : y < 5) (hb : b < 8) :
    (40 * x + 8 * y + b) / 40 = x ∧ (40 * x + 8 * y + b) / 8 % 5 = y
      ∧ (40 * x + 8 * y + b) % 8 = b := by omega
theorem dec40 {x b : ℕ} (_hx : x < 5) (hb : b < 8) :
    (8 * x + b) / 8 = x ∧ (8 * x + b) % 8 = b := by omega
theorem dec20 {x hw : ℕ} (_hx : x < 5) (hhw : hw < 4) :
    (4 * x + hw) / 4 = x ∧ (4 * x + hw) % 4 = hw := by omega
theorem dec100 {x y hw : ℕ} (_hx : x < 5) (hy : y < 5) (hhw : hw < 4) :
    (20 * x + 4 * y + hw) / 20 = x ∧ (20 * x + 4 * y + hw) / 4 % 5 = y
      ∧ (20 * x + 4 * y + hw) % 4 = hw := by omega

/-! ### Reading one lookup answer

`LOCAL_BYTE_ALU`'s guarantee is a three-way disjunction over the operation selector. Every pull this
chip makes names a literal selector, so two of the three branches are refuted once here rather
than at each of the 808 sites. -/

/-- A `LOCAL_BYTE_ALU[XOR]` answer: both operands are bytes, and the result is their XOR. -/
theorem byteAlu_xor {a b out : F p}
    (h : LocalBytes.localByteAluTable.Guarantees
      { opsel := ((opselXOR : ℕ) : F p), x := a, y := b, out := out }) :
    a.val < 2 ^ 8 ∧ b.val < 2 ^ 8 ∧ out.val = a.val ^^^ b.val := by
  obtain ⟨ha, hb, hop⟩ := h
  refine ⟨ha, hb, ?_⟩
  rcases hop with ⟨he, -⟩ | ⟨-, hr⟩
  · exact absurd (natCast_inj_of_lt (by norm_num [opselXOR]) (by norm_num [opselAND]) he)
      (by norm_num [opselXOR, opselAND])
  · exact hr

/-- A `LOCAL_BYTE_ALU[AND]` answer, which is χ's. -/
theorem byteAlu_and {a b out : F p}
    (h : LocalBytes.localByteAluTable.Guarantees
      { opsel := ((opselAND : ℕ) : F p), x := a, y := b, out := out }) :
    a.val < 2 ^ 8 ∧ b.val < 2 ^ 8 ∧ out.val = a.val &&& b.val := by
  obtain ⟨ha, hb, hop⟩ := h
  refine ⟨ha, hb, ?_⟩
  rcases hop with ⟨-, hr⟩ | ⟨he, -⟩
  · exact hr
  · exact absurd (natCast_inj_of_lt (by norm_num [opselAND]) (by norm_num [opselXOR]) he)
      (by norm_num [opselAND, opselXOR])

/-- The converse of `byteAlu_xor`, for completeness: an honest XOR is a legal pull. -/
theorem byteAlu_xor' {a b out : F p} (ha : a.val < 2 ^ 8) (hb : b.val < 2 ^ 8)
    (h : out.val = a.val ^^^ b.val) :
    LocalBytes.localByteAluTable.Guarantees
      { opsel := ((opselXOR : ℕ) : F p), x := a, y := b, out := out } :=
  ⟨ha, hb, Or.inr ⟨rfl, h⟩⟩

/-- The converse of `byteAlu_and`. -/
theorem byteAlu_and' {a b out : F p} (ha : a.val < 2 ^ 8) (hb : b.val < 2 ^ 8)
    (h : out.val = a.val &&& b.val) :
    LocalBytes.localByteAluTable.Guarantees
      { opsel := ((opselAND : ℕ) : F p), x := a, y := b, out := out } :=
  ⟨ha, hb, Or.inl ⟨rfl, h⟩⟩

/-- A counted pull is never inactive: `CountUpTo` asks for a multiplicity of at least one, and
a nonzero natural below `p` is nonzero in the field. This is what lets a padding row owe
nothing to `KECCAK_RC`, whose answer on `round = 0` is not the zero row. -/
theorem ne_zero_of_countUpTo {m : F p} (h : CountUpTo muMax m) : m ≠ 0 := by
  obtain ⟨k, hk1, hk2, rfl⟩ := h
  have hv : ((k : F p)).val = k :=
    val_natCast_of_lt_two_pow_40 (by simp only [muMax] at hk2; omega)
  intro hc
  rw [hc, ZMod.val_zero] at hv
  omega

set_option maxRecDepth 4000 in
/-- Every round constant is a lane. -/
theorem rcOf_lt {r : ℕ} (hr : r < KeccakRc.numRows) : KeccakRc.rcOf r < 2 ^ 64 := by
  simp only [KeccakRc.numRows] at hr
  interval_cases r <;> decide +kernel

set_option maxHeartbeats 1000000 in
/-- The eight bytes `KECCAK_RC` serves spell the constant: `rcByte` is its base-`2 ^ 8`
expansion, and `ofBytes` puts it back. -/
theorem ofBytes_rcByte {r : ℕ} (hr : r < KeccakRc.numRows) :
    BytewiseCore.ofBytes (KeccakRc.rcByte r 0) (KeccakRc.rcByte r 1) (KeccakRc.rcByte r 2)
        (KeccakRc.rcByte r 3) (KeccakRc.rcByte r 4) (KeccakRc.rcByte r 5)
        (KeccakRc.rcByte r 6) (KeccakRc.rcByte r 7) = KeccakRc.rcOf r := by
  have h := rcOf_lt hr
  simp only [BytewiseCore.ofBytes, KeccakRc.rcByte]
  norm_num
  omega

theorem byteRowIdx_surj : ∀ i < 40, ∃ x < 5, ∃ b < 8, byteRowIdx x b = i := by decide

/-- A byte pair carried as a field halfword: the sum has the natural sum as its value. The
`65536` case is `val_limb`; the shift identities need the `256` one. -/
theorem val_hw {a b : F p} (h : a.val + 256 * b.val < 2 ^ 40) :
    (a + 256 * b).val = a.val + 256 * b.val :=
  val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]) h

/-- A committed column read off the evaluated row is the evaluated column expression. -/
theorem vval_eq {n : ℕ} (env : Environment (F p)) (v : fields n (Expression (F p))) (i : ℕ) :
    vval (Eval.eval env v) i = (Expression.eval env (vget v i)).val := by
  rw [eval_vget]
  rfl

/-! ### From a field identity to a natural one

The two shift groups are the only constraints that are not a lookup, and both are read on
naturals. Nothing wraps: every term is below `2 ^ 32`, and `p` is above `2 ^ 63`. -/

/-- A field sum of two small values has the natural sum as its value. -/
theorem val_add_small {a b : F p} (h : a.val + b.val < 2 ^ 40) : (a + b).val = a.val + b.val :=
  val_eq_of_eq_natCast (by push_cast; simp only [ZMod.natCast_zmod_val]) h

/-- χ's complement, read on values: `255 - z` does not wrap when `z` is a byte. -/
theorem val_sub_small {z : F p} (h : z.val ≤ 255) : ((255 : F p) - z).val = 255 - z.val :=
  val_eq_of_eq_natCast (by rw [Nat.cast_sub h]; push_cast; rw [ZMod.natCast_zmod_val]) (by omega)

/-- A `μ`-gated constraint with `μ ≠ 0` is the constraint. -/
theorem of_mu_mul {mu e : F p} (hmu : mu ≠ 0) (h : mu * e = 0) : e = 0 := by
  rcases mul_eq_zero.mp h with h | h
  · exact absurd h hmu
  · exact h

/-- `a·2^s = r·2^16 + l` on naturals, from the field identity the chip asserts, given that
each side stays below `2 ^ 40`. -/
theorem nat_of_shift {a r l : F p} {s : ℕ} (ha : a.val < 2 ^ 16) (hr : r.val < 2 ^ 16)
    (hl : l.val < 2 ^ 16) (hs : s < 16)
    (h : a * ((2 ^ s : ℕ) : F p) - r * 65536 - l = 0) :
    a.val * 2 ^ s = r.val * 2 ^ 16 + l.val := by
  have hpow : (2 : ℕ) ^ s < 2 ^ 16 := Nat.pow_lt_pow_right (by norm_num) hs
  have e1 : (a * ((2 ^ s : ℕ) : F p) : F p) = ((a.val * 2 ^ s : ℕ) : F p) := by
    push_cast; rw [ZMod.natCast_zmod_val]
  have e2 : (r * 65536 + l : F p) = ((r.val * 2 ^ 16 + l.val : ℕ) : F p) := by
    push_cast [ZMod.natCast_zmod_val]; norm_num
  have hprod : a.val * 2 ^ s < 2 ^ 32 := by
    have := Nat.mul_le_mul (show a.val ≤ 2 ^ 16 - 1 by omega) (show 2 ^ s ≤ 2 ^ 16 - 1 by omega)
    omega
  refine natCast_inj_of_lt (lt_p_of_lt_two_pow_40 (by omega))
    (lt_p_of_lt_two_pow_40 (by omega)) ?_
  rw [← e1, ← e2]
  linear_combination h

/-- One shift identity on halfword operands, read on naturals. The carry side is a single
column, which is θ's case: `rnc = 1` leaves one bit of carry. -/
theorem nat_of_shift_hw1 {a0 a1 c d0 d1 m : F p} {s k : ℕ}
    (ha0 : a0.val < 2 ^ 8) (ha1 : a1.val < 2 ^ 8) (hc : c.val < 2 ^ 16)
    (hd0 : d0.val < 2 ^ 8) (hd1 : d1.val < 2 ^ 8) (hs : s < 16) (hm : m = ((2 ^ s : ℕ) : F p))
    (hk : k = 2 ^ s)
    (h : (a0 + 256 * a1) * m - c * 65536 - (d0 + 256 * d1) = 0) :
    hwVal a0.val a1.val * k = c.val * 2 ^ 16 + hwVal d0.val d1.val := by
  subst hk
  have ha := val_hw (a := a0) (b := a1) (by omega)
  have hd := val_hw (a := d0) (b := d1) (by omega)
  have key := nat_of_shift (by rw [ha]; omega) hc (by rw [hd]; omega) hs (by rw [← hm]; exact h)
  rw [ha, hd] at key
  simpa [hwVal] using key

/-- The same with a halfword carry, which is ρ's case: a general `rnc` can carry a byte pair. -/
theorem nat_of_shift_hw2 {a0 a1 c0 c1 d0 d1 m : F p} {s k : ℕ}
    (ha0 : a0.val < 2 ^ 8) (ha1 : a1.val < 2 ^ 8) (hc0 : c0.val < 2 ^ 8) (hc1 : c1.val < 2 ^ 8)
    (hd0 : d0.val < 2 ^ 8) (hd1 : d1.val < 2 ^ 8) (hs : s < 16) (hm : m = ((2 ^ s : ℕ) : F p))
    (hk : k = 2 ^ s)
    (h : (a0 + 256 * a1) * m - (c0 + 256 * c1) * 65536 - (d0 + 256 * d1) = 0) :
    hwVal a0.val a1.val * k = hwVal c0.val c1.val * 2 ^ 16 + hwVal d0.val d1.val := by
  have hc := val_hw (a := c0) (b := c1) (by omega)
  have key := nat_of_shift_hw1 ha0 ha1 (by rw [hc]; omega) hd0 hd1 hs hm hk h
  rw [hc] at key
  simpa [hwVal] using key

/-- The converse of `nat_of_shift_hw1`, for completeness. -/
theorem shift_of_nat_hw1 {a0 a1 c d0 d1 m : F p} {s k : ℕ}
    (hm : m = ((2 ^ s : ℕ) : F p)) (hk : k = 2 ^ s)
    (h : hwVal a0.val a1.val * k = c.val * 2 ^ 16 + hwVal d0.val d1.val) :
    (a0 + 256 * a1) * m - c * 65536 - (d0 + 256 * d1) = 0 := by
  subst hk hm
  simp only [hwVal] at h
  have hcast : (((a0.val + 256 * a1.val) * 2 ^ s : ℕ) : F p)
      = ((c.val * 2 ^ 16 + (d0.val + 256 * d1.val) : ℕ) : F p) := by rw [h]
  push_cast [ZMod.natCast_zmod_val] at hcast
  push_cast
  linear_combination hcast

/-- The converse of `nat_of_shift_hw2`. -/
theorem shift_of_nat_hw2 {a0 a1 c0 c1 d0 d1 m : F p} {s k : ℕ}
    (hm : m = ((2 ^ s : ℕ) : F p)) (hk : k = 2 ^ s)
    (h : hwVal a0.val a1.val * k = hwVal c0.val c1.val * 2 ^ 16 + hwVal d0.val d1.val) :
    (a0 + 256 * a1) * m - (c0 + 256 * c1) * 65536 - (d0 + 256 * d1) = 0 := by
  subst hk hm
  simp only [hwVal] at h
  have hcast : (((a0.val + 256 * a1.val) * 2 ^ s : ℕ) : F p)
      = (((c0.val + 256 * c1.val) * 2 ^ 16 + (d0.val + 256 * d1.val) : ℕ) : F p) := by rw [h]
  push_cast [ZMod.natCast_zmod_val] at hcast
  push_cast
  linear_combination hcast

set_option maxHeartbeats 2000000 in
/-- The eight bytes of a committed lane are the constant's, once the lane is. The expansion is
unique because each byte is bounded, so `KECCAK_RC`'s per-byte answer follows from the lane
equation `Honest` carries. -/
theorem rcByte_of_lane {b : ℕ → ℕ} (hb : ∀ i < 8, b i < 2 ^ 8) {rr : ℕ}
    (h : BytewiseCore.ofBytes (b 0) (b 1) (b 2) (b 3) (b 4) (b 5) (b 6) (b 7)
      = KeccakRc.rcOf rr) :
    ∀ i < 8, b i = KeccakRc.rcByte rr i := by
  have h0 := hb 0 (by norm_num); have h1 := hb 1 (by norm_num)
  have h2 := hb 2 (by norm_num); have h3 := hb 3 (by norm_num)
  have h4 := hb 4 (by norm_num); have h5 := hb 5 (by norm_num)
  have h6 := hb 6 (by norm_num); have h7 := hb 7 (by norm_num)
  simp only [BytewiseCore.ofBytes] at h
  intro i hi
  simp only [KeccakRc.rcByte, ← h]
  interval_cases i <;> norm_num <;> omega

/-! ## What an honest row holds, and what an active row establishes -/

/-- **What the generator writes.** `fill_op` fills every column from `start` and the round, so
an honest row is determined by those; this says so group by group, in the order
`KeccakRndConstraints::eval` and the interaction list take them, because that is what makes
completeness one obligation per group.

An earlier draft of this definition stated only the output lanes. That was not strong enough
to be worth proving completeness from: the chip constrains `cxz`, `cxz_left`, `cxz_right`,
`dxz`, `theta`, `rot_left`, `rot_right`, `chi_ands`, `chi` and `rc` as well, and a row that
leaves them free satisfies none of those constraints. Pinning the output alone would have made
the completeness goal unprovable rather than hard.

`μ` is a **bit**, not a byte: `KeccakRndConstraints` ends with `μ·(1 − μ)`, and
`keccak_rnd.rs:1152` gives the reason -- one row per round, so the table never deduplicates.
Every other chip of this model that counts pulls has a byte there.

A padding row is `zeroed_fe_vec`'s all-zero row, and it is honest: `start = 0` carries through
θ, ρ and χ as zero. ι is the exception, and `μ = 0` is what keeps its lookup from being asked
for. The round-constant clause is likewise guarded, since row `0` of `KECCAK_RC` is not the
zero constant. -/
structure Honest (r : Row (F p)) : Prop where
  /-- `μ` is a bit: one row per round, so the table never deduplicates. -/
  muBit : IsBool r.mu
  -- every committed column is a byte, and the θ carries are bits
  startByte : ∀ i < 200, vval r.start i < 2 ^ 8
  cxzByte : ∀ i < 160, vval r.cxz i < 2 ^ 8
  cxzLeftByte : ∀ i < 40, vval r.cxzLeft i < 2 ^ 8
  cxzRightBit : ∀ i < 20, vval r.cxzRight i < 2
  dxzByte : ∀ i < 40, vval r.dxz i < 2 ^ 8
  thetaByte : ∀ i < 200, vval r.theta i < 2 ^ 8
  rotLeftByte : ∀ i < 200, vval r.rotLeft i < 2 ^ 8
  rotRightByte : ∀ i < 200, vval r.rotRight i < 2 ^ 8
  chiAndsByte : ∀ i < 200, vval r.chiAnds i < 2 ^ 8
  chiByte : ∀ i < 200, vval r.chi i < 2 ^ 8
  rcByte : ∀ i < 8, vval r.rc i < 2 ^ 8
  iotaByte : ∀ i < 8, vval r.iota i < 2 ^ 8
  /-- θ's parity chain, one lane folded in per stage. -/
  chain : ∀ x < 5, ∀ stage < 4, ∀ b < 8,
    vval r.cxz (cxzIdx x stage b)
      = (if stage = 0 then vval r.start (laneIdx x 0 b)
          else vval r.cxz (cxzIdx x (stage - 1) b))
        ^^^ vval r.start (laneIdx x (stage + 1) b)
  /-- The rotate-by-1 of `C[x]`, halfword by halfword. -/
  shift1 : ∀ x < 5, ∀ hw < 4,
    hwVal (vval r.cxz (cxzIdx x 3 (2 * hw))) (vval r.cxz (cxzIdx x 3 (2 * hw + 1))) * 2
      = vval r.cxzRight (cxzRightIdx x hw) * 2 ^ 16
        + hwVal (vval r.cxzLeft (byteRowIdx x (2 * hw)))
            (vval r.cxzLeft (byteRowIdx x (2 * hw + 1)))
  /-- `D[x] = C[(x-1) % 5] ⊕ rotated_C[(x+1) % 5]`. -/
  dxzOf : ∀ x < 5, ∀ b < 8,
    vval r.dxz (byteRowIdx x b)
      = vval r.cxz (cxzIdx ((x + 4) % 5) 3 b) ^^^ rotatedCVal r ((x + 1) % 5) b
  /-- `theta[x][y] = start[x][y] ⊕ D[x]`. -/
  thetaOf : ∀ x < 5, ∀ y < 5, ∀ b < 8,
    vval r.theta (laneIdx x y b)
      = vval r.start (laneIdx x y b) ^^^ vval r.dxz (byteRowIdx x b)
  /-- ρ's shift, halfword by halfword, by the nibble `rnc x y`. -/
  shiftRho : ∀ x < 5, ∀ y < 5, ∀ hw < 4,
    hwVal (vval r.theta (laneIdx x y (2 * hw))) (vval r.theta (laneIdx x y (2 * hw + 1)))
        * 2 ^ rnc x y
      = hwVal (vval r.rotRight (laneIdx x y (2 * hw)))
            (vval r.rotRight (laneIdx x y (2 * hw + 1))) * 2 ^ 16
        + hwVal (vval r.rotLeft (laneIdx x y (2 * hw)))
            (vval r.rotLeft (laneIdx x y (2 * hw + 1)))
  /-- χ's AND, on the complement of one π byte and another. -/
  chiAndsOf : ∀ x < 5, ∀ y < 5, ∀ b < 8,
    vval r.chiAnds (laneIdx x y b)
      = (255 - piVal r ((x + 1) % 5) y b) &&& piVal r ((x + 2) % 5) y b
  /-- χ itself. -/
  chiOf : ∀ x < 5, ∀ y < 5, ∀ b < 8,
    vval r.chi (laneIdx x y b) = piVal r x y b ^^^ vval r.chiAnds (laneIdx x y b)
  /-- The round index, and the constant the chip pulls for it. Both guarded: row `0` of
  `KECCAK_RC` is not the zero constant, so a padding row cannot carry it. -/
  roundLt : r.mu ≠ 0 → r.round.val < KeccakRc.numRows
  rcOf : r.mu ≠ 0 → laneOf r.rc 0 = KeccakRc.rcOf r.round.val
  /-- ι on lane `(0,0)`, the only lane the round constant touches. -/
  iotaOf : ∀ b < 8, vval r.iota b = vval r.chi (laneIdx 0 0 b) ^^^ vval r.rc b

/-- **The two halves of a shift never collide inside a byte.** `hwslLeft H s` has its low `s`
bits zero and `hwslRight H' s` is below `2 ^ s`, so adding them byte by byte stays below
`2 ^ 8` -- which is what makes `pi`, a sum of one byte of each, a lookup operand at all.
Both bytes need it: below `s = 8` the low byte carries the whole right half, above it the
high byte does. -/
theorem hwsl_bytes_lt {H H' s : ℕ} (_hH : H < 2 ^ 16) (hH' : H' < 2 ^ 16) (hs : s < 16) :
    KeccakRoundCore.hwslLeft H s % 256 + KeccakRoundCore.hwslRight H' s % 256 < 256 ∧
      KeccakRoundCore.hwslLeft H s / 256 + KeccakRoundCore.hwslRight H' s / 256 < 256 := by
  simp only [KeccakRoundCore.hwslLeft, KeccakRoundCore.hwslRight]
  interval_cases s <;> norm_num <;> omega

/-! ## From an honest row to the round function

The chain below is the proof both directions share. Soundness derives `Honest` from the
lookups and the constraints and then runs it; completeness assumes it. Each step takes one
column group from bytes to lanes, in the order the chip computes them. -/

namespace Honest

theorem startBytes {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    ∀ b < 8, vval r.start (laneIdx x y 0 + b) < 2 ^ 8 := fun b hb => by
  rw [← laneIdx_add]; exact h.startByte _ (laneIdx_lt hx hy hb)

theorem cxzBytes {r : Row (F p)} (h : Honest r) {x stage : ℕ} (hx : x < 5) (hs : stage < 4) :
    ∀ b < 8, vval r.cxz (cxzIdx x stage 0 + b) < 2 ^ 8 := fun b hb => by
  rw [← cxzIdx_add]; exact h.cxzByte _ (cxzIdx_lt hx hs hb)

theorem dxzBytes {r : Row (F p)} (h : Honest r) {x : ℕ} (hx : x < 5) :
    ∀ b < 8, vval r.dxz (byteRowIdx x 0 + b) < 2 ^ 8 := fun b hb => by
  rw [← byteRowIdx_add]; exact h.dxzByte _ (byteRowIdx_lt hx hb)

theorem thetaBytes {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    ∀ b < 8, vval r.theta (laneIdx x y 0 + b) < 2 ^ 8 := fun b hb => by
  rw [← laneIdx_add]; exact h.thetaByte _ (laneIdx_lt hx hy hb)

theorem chiBytes {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    ∀ b < 8, vval r.chi (laneIdx x y 0 + b) < 2 ^ 8 := fun b hb => by
  rw [← laneIdx_add]; exact h.chiByte _ (laneIdx_lt hx hy hb)

theorem chiAndsBytes {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    ∀ b < 8, vval r.chiAnds (laneIdx x y 0 + b) < 2 ^ 8 := fun b hb => by
  rw [← laneIdx_add]; exact h.chiAndsByte _ (laneIdx_lt hx hy hb)

/-- **θ's parity chain.** Stage by stage, the committed lane is the `Core`'s fold. The chip
needs the four intermediate values because every XOR is a `LOCAL_BYTE_ALU` lookup; the reference
takes the five-way XOR in one go. -/
theorem cxz_lane {r : Row (F p)} (h : Honest r) {x : ℕ} (hx : x < 5) : ∀ stage, stage < 4 →
    laneOf r.cxz (cxzIdx x stage 0) = KeccakRoundCore.cxz r.inState x stage := by
  intro stage
  induction stage with
  | zero =>
    intro _
    refine laneOf_xor (h.startBytes hx (by norm_num)) (h.startBytes hx (by norm_num)) ?_
    intro b hb
    rw [← cxzIdx_add, ← laneIdx_add, ← laneIdx_add]
    simpa using h.chain x hx 0 (by norm_num) b hb
  | succ s ih =>
    intro hs
    have hs' : s < 4 := by omega
    have hsucc : s + 1 < 4 := hs
    refine (laneOf_xor (u := r.cxz) (iu := cxzIdx x s 0) (v := r.start)
      (iv := laneIdx x (s + 2) 0) (h.cxzBytes hx hs')
      (h.startBytes hx (by omega)) ?_).trans ?_
    · intro b hb
      rw [← cxzIdx_add, ← cxzIdx_add, ← laneIdx_add]
      have := h.chain x hx (s + 1) hsucc b hb
      simpa using this
    · rw [ih hs']
      rfl

/-- `C[x]`, the parity of a column: the chain's last stage. -/
theorem cOf_lane {r : Row (F p)} (h : Honest r) {x : ℕ} (hx : x < 5) :
    laneOf r.cxz (cxzIdx x 3 0) = KeccakRoundCore.cOf r.inState x :=
  h.cxz_lane hx 3 (by norm_num)

theorem cxzLeftBytes {r : Row (F p)} (h : Honest r) {x : ℕ} (hx : x < 5) :
    ∀ b < 8, vval r.cxzLeft (byteRowIdx x 0 + b) < 2 ^ 8 := fun b hb => by
  rw [← byteRowIdx_add]; exact h.cxzLeftByte _ (byteRowIdx_lt hx hb)

/-- `C[x]` is a lane. -/
theorem cOf_lt {r : Row (F p)} (h : Honest r) {x : ℕ} (hx : x < 5) :
    KeccakRoundCore.cOf r.inState x < 2 ^ 64 := by
  rw [← h.cOf_lane hx]; exact laneOf_lt (h.cxzBytes hx (by norm_num))

/-- **θ's rotate-by-1, read off the committed pair.** The shift identity holds on halfwords
and has only one solution, so `Cxz_left` is `hwslLeft` and the carry column is `hwslRight`. -/
theorem cxzLeft_hwsl {r : Row (F p)} (h : Honest r) {x hw : ℕ} (hx : x < 5) (hhw : hw < 4) :
    hwVal (vval r.cxzLeft (byteRowIdx x (2 * hw))) (vval r.cxzLeft (byteRowIdx x (2 * hw + 1)))
        = KeccakRoundCore.hwslLeft (KeccakRoundCore.hwOf (KeccakRoundCore.cOf r.inState x) hw) 1
      ∧ vval r.cxzRight (cxzRightIdx x hw)
        = KeccakRoundCore.hwslRight
            (KeccakRoundCore.hwOf (KeccakRoundCore.cOf r.inState x) hw) 1 := by
  have hcxz : KeccakRoundCore.hwOf (KeccakRoundCore.cOf r.inState x) hw
      = hwVal (vval r.cxz (cxzIdx x 3 (2 * hw))) (vval r.cxz (cxzIdx x 3 (2 * hw + 1))) := by
    rw [← h.cOf_lane hx, hwOf_laneOf (h.cxzBytes hx (by norm_num)) hhw,
      cxzIdx_add x 3 (2 * hw), cxzIdx_add x 3 (2 * hw + 1), Nat.add_assoc]
  rw [hcxz]
  exact hwsl_of_shift (by rw [← hcxz]; exact KeccakRoundCore.hwOf_lt _ _) (by norm_num)
    (hwVal_lt (h.cxzLeftByte _ (byteRowIdx_lt hx (by omega)))
      (h.cxzLeftByte _ (byteRowIdx_lt hx (by omega))))
    (h.shift1 x hx hw hhw)

/-- **`rotated_Cxz[x]` is the rotation.** `ofBytes_recombine_one` recombines the eight
`Cxz_left` bytes with the four carries into `rotl64 C[x] 1`: the chip never rotates a lane,
and this is where its pieces become one. -/
theorem rotatedC_lane {r : Row (F p)} (h : Honest r) {x : ℕ} (hx : x < 5) :
    BytewiseCore.ofBytes (rotatedCVal r x 0) (rotatedCVal r x 1) (rotatedCVal r x 2)
        (rotatedCVal r x 3) (rotatedCVal r x 4) (rotatedCVal r x 5) (rotatedCVal r x 6)
        (rotatedCVal r x 7)
      = KeccakRoundCore.rotl64 (KeccakRoundCore.cOf r.inState x) 1 := by
  have key := KeccakRoundCore.ofBytes_recombine_one (a := KeccakRoundCore.cOf r.inState x)
    (l := fun b => vval r.cxzLeft (byteRowIdx x b))
    (bit := fun hw => vval r.cxzRight (cxzRightIdx x hw)) (h.cOf_lt hx)
    (fun hw hhw => (h.cxzLeft_hwsl hx hhw).1) (fun hw hhw => (h.cxzLeft_hwsl hx hhw).2)
  simp only [rotatedCVal]
  norm_num
  convert key using 2

/-- **`rotated_Cxz` is a byte, by parity.** It is a `Cxz_left` byte plus a carry bit, which
could be `256` for all the range checks say. It cannot: the halfword it sits in is
`hwslLeft H 1 = 2·H mod 2^16`, which is even, so its low byte is even and at most `254`.
This is `cxzLeft_byte_of_theta` on naturals -- the same observation that lets the `Lean` form
drop twenty checks, used here to keep a lookup operand in range. -/
theorem rotatedCVal_lt {r : Row (F p)} (h : Honest r) {x b : ℕ} (hx : x < 5) (hb : b < 8) :
    rotatedCVal r x b < 2 ^ 8 := by
  simp only [rotatedCVal]
  rcases Nat.even_or_odd b with he | ho
  · -- an even byte carries the bit, and is even itself
    have hbm : b % 2 = 0 := Nat.even_iff.mp he
    obtain ⟨hw, rfl⟩ : ∃ hw, b = 2 * hw := ⟨b / 2, by omega⟩
    have hhw : hw < 4 := by omega
    have hleft := (h.cxzLeft_hwsl hx hhw).1
    have hlo := h.cxzLeftByte (byteRowIdx x (2 * hw)) (byteRowIdx_lt hx (by omega))
    have hhi := h.cxzLeftByte (byteRowIdx x (2 * hw + 1)) (byteRowIdx_lt hx (by omega))
    -- the carry a byte takes is the one of halfword `(b/2 + 3) % 4`, not of its own
    have hcar := h.cxzRightBit (cxzRightIdx x ((2 * hw / 2 + 3) % 4))
      (cxzRightIdx_lt hx (Nat.mod_lt _ (by norm_num)))
    -- `hwslLeft _ 1` is `2·H mod 2^16`, so it is even; kept folded, or `omega` loses it
    have heven : KeccakRoundCore.hwslLeft
        (KeccakRoundCore.hwOf (KeccakRoundCore.cOf r.inState x) hw) 1 % 2 = 0 := by
      simp only [KeccakRoundCore.hwslLeft, pow_one]
      omega
    simp only [hwVal] at hleft
    simp only [hbm, reduceIte]
    omega
  · have hbm : b % 2 = 1 := Nat.odd_iff.mp ho
    simp only [hbm, Nat.one_ne_zero, reduceIte, Nat.add_zero]
    exact h.cxzLeftByte _ (byteRowIdx_lt hx hb)

/-- **`D[x]`**, the lane the whole column takes. -/
theorem dxz_lane {r : Row (F p)} (h : Honest r) {x : ℕ} (hx : x < 5) :
    laneOf r.dxz (byteRowIdx x 0) = KeccakRoundCore.dOf r.inState x := by
  have h4 : (x + 4) % 5 < 5 := Nat.mod_lt _ (by norm_num)
  have h1 : (x + 1) % 5 < 5 := Nat.mod_lt _ (by norm_num)
  refine (laneOf_xor_of
    (a := fun i => vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + i))
    (b' := fun i => rotatedCVal r ((x + 1) % 5) i)
    (fun i hi => by rw [← cxzIdx_add]; exact h.cxzByte _ (cxzIdx_lt h4 (by norm_num) hi))
    (fun i hi => h.rotatedCVal_lt h1 hi) ?_).trans ?_
  · intro i hi
    rw [← byteRowIdx_add, ← cxzIdx_add]
    exact h.dxzOf x hx i hi
  · rw [show (BytewiseCore.ofBytes (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 0))
        (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 1)) (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 2))
        (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 3)) (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 4))
        (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 5)) (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 6))
        (vval r.cxz (cxzIdx ((x + 4) % 5) 3 0 + 7)))
      = laneOf r.cxz (cxzIdx ((x + 4) % 5) 3 0) from by simp only [laneOf, Nat.add_zero],
      h.cOf_lane h4, h.rotatedC_lane h1]
    rfl

/-- **θ.** Every lane of column `x` takes `D[x]`. -/
theorem theta_lane {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    laneOf r.theta (laneIdx x y 0) = KeccakRoundCore.theta r.inState x y := by
  refine (laneOf_xor (h.startBytes hx hy) (h.dxzBytes hx) ?_).trans ?_
  · intro b hb
    rw [← laneIdx_add, ← byteRowIdx_add]
    exact h.thetaOf x hx y hy b hb
  · rw [h.dxz_lane hx]
    rfl

/-- A θ lane is a lane. -/
theorem theta_lt {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    KeccakRoundCore.theta r.inState x y < 2 ^ 64 := by
  rw [← h.theta_lane hx hy]; exact laneOf_lt (h.thetaBytes hx hy)

/-- **ρ's shift, read off the committed pair.** Same argument as `cxzLeft_hwsl`, with the
general nibble `rnc x y` in place of `1`. -/
theorem rot_hwsl {r : Row (F p)} (h : Honest r) {x y hw : ℕ} (hx : x < 5) (hy : y < 5)
    (hhw : hw < 4) :
    hwVal (vval r.rotLeft (laneIdx x y (2 * hw))) (vval r.rotLeft (laneIdx x y (2 * hw + 1)))
        = KeccakRoundCore.hwslLeft
            (KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) hw) (rnc x y)
      ∧ hwVal (vval r.rotRight (laneIdx x y (2 * hw)))
            (vval r.rotRight (laneIdx x y (2 * hw + 1)))
        = KeccakRoundCore.hwslRight
            (KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) hw) (rnc x y) := by
  have htheta : KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) hw
      = hwVal (vval r.theta (laneIdx x y (2 * hw))) (vval r.theta (laneIdx x y (2 * hw + 1))) := by
    rw [← h.theta_lane hx hy, hwOf_laneOf (h.thetaBytes hx hy) hhw,
      laneIdx_add x y (2 * hw), laneIdx_add x y (2 * hw + 1), Nat.add_assoc]
  rw [htheta]
  refine hwsl_of_shift (by rw [← htheta]; exact KeccakRoundCore.hwOf_lt _ _)
    (le_of_lt (KeccakRoundCore.rnc_lt x y))
    (hwVal_lt (h.rotLeftByte _ (laneIdx_lt hx hy (by omega)))
      (h.rotLeftByte _ (laneIdx_lt hx hy (by omega)))) ?_
  exact h.shiftRho x hx y hy hw hhw

/-- The four committed bytes of one halfword pair, read off `rot_hwsl`: a byte pair spelling
`V` with both below `2 ^ 8` has `V % 256` low and `V / 256` high, and nothing else. -/
theorem rot_bytes {r : Row (F p)} (h : Honest r) {x y hw : ℕ} (hx : x < 5) (hy : y < 5)
    (hhw : hw < 4) :
    vval r.rotLeft (laneIdx x y (2 * hw))
        = KeccakRoundCore.hwslLeft
            (KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) hw) (rnc x y) % 256 ∧
      vval r.rotLeft (laneIdx x y (2 * hw + 1))
        = KeccakRoundCore.hwslLeft
            (KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) hw) (rnc x y) / 256 ∧
      vval r.rotRight (laneIdx x y (2 * hw))
        = KeccakRoundCore.hwslRight
            (KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) hw) (rnc x y) % 256 ∧
      vval r.rotRight (laneIdx x y (2 * hw + 1))
        = KeccakRoundCore.hwslRight
            (KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) hw) (rnc x y) / 256 := by
  obtain ⟨hL, hR⟩ := h.rot_hwsl hx hy hhw
  have l0 := h.rotLeftByte (laneIdx x y (2 * hw)) (laneIdx_lt hx hy (by omega))
  have l1 := h.rotLeftByte (laneIdx x y (2 * hw + 1)) (laneIdx_lt hx hy (by omega))
  have r0 := h.rotRightByte (laneIdx x y (2 * hw)) (laneIdx_lt hx hy (by omega))
  have r1 := h.rotRightByte (laneIdx x y (2 * hw + 1)) (laneIdx_lt hx hy (by omega))
  simp only [hwVal] at hL hR
  refine ⟨by omega, by omega, by omega, by omega⟩

/-- **A π byte is a byte.** Its two sources are one halfword apart, so they are the two
halves `hwsl_bytes_lt` keeps disjoint. Without this the χ lookups would have operands the
`LOCAL_BYTE_ALU` table cannot answer for, and the chip would be wrong rather than merely unproven. -/
theorem rotPair_lt {r : Row (F p)} (h : Honest r) {x y j : ℕ} (hx : x < 5) (hy : y < 5)
    (hj : j < 8) :
    vval r.rotLeft (laneIdx x y j) + vval r.rotRight (laneIdx x y ((j + 6) % 8)) < 2 ^ 8 := by
  have b0 := h.rot_bytes hx hy (show 0 < 4 by norm_num)
  have b1 := h.rot_bytes hx hy (show 1 < 4 by norm_num)
  have b2 := h.rot_bytes hx hy (show 2 < 4 by norm_num)
  have b3 := h.rot_bytes hx hy (show 3 < 4 by norm_num)
  norm_num at b0 b1 b2 b3
  have k0 := hwsl_bytes_lt (H := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 0)
    (H' := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 3)
    (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.rnc_lt x y)
  have k1 := hwsl_bytes_lt (H := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 1)
    (H' := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 0)
    (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.rnc_lt x y)
  have k2 := hwsl_bytes_lt (H := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 2)
    (H' := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 1)
    (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.rnc_lt x y)
  have k3 := hwsl_bytes_lt (H := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 3)
    (H' := KeccakRoundCore.hwOf (KeccakRoundCore.theta r.inState x y) 2)
    (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.hwOf_lt _ _) (KeccakRoundCore.rnc_lt x y)
  interval_cases j <;> norm_num
  · rw [b0.1, b3.2.2.1]; exact k0.1
  · rw [b0.2.1, b3.2.2.2]; exact k0.2
  · rw [b1.1, b0.2.2.1]; exact k1.1
  · rw [b1.2.1, b0.2.2.2]; exact k1.2
  · rw [b2.1, b1.2.2.1]; exact k2.1
  · rw [b2.2.1, b1.2.2.2]; exact k2.2
  · rw [b3.1, b2.2.2.1]; exact k3.1
  · rw [b3.2.1, b2.2.2.2]; exact k3.2

/-- Every π byte is a byte: the source indices are a halfword apart, as `piSrcBytes` has them. -/
theorem piVal_lt {r : Row (F p)} (h : Honest r) {x y z : ℕ} (hx : x < 5) (_hy : y < 5)
    (hz : z < 8) : piVal r x y z < 2 ^ 8 := by
  have hsx : (x + 3 * y) % 5 < 5 := Nat.mod_lt _ (by norm_num)
  have hk : rbc ((x + 3 * y) % 5) x < 4 := KeccakRoundCore.rbc_lt _ hsx x hx
  have hidx : (z + 6 - 2 * rbc ((x + 3 * y) % 5) x) % 8
      = ((z + 8 - 2 * rbc ((x + 3 * y) % 5) x) % 8 + 6) % 8 := by omega
  simp only [piVal, piSrcBytes, hidx]
  exact h.rotPair_lt hsx hx (Nat.mod_lt _ (by norm_num))

/-- **ρ and π together.** The eight bytes `pi[x][y]` reads -- `rot_left` at one offset and
`rot_right` at another, a halfword apart -- recombine into the rotated lane π takes from.
`ofBytes_recombine` is the step, and `rho_split` is why `16·rbc + rnc` is the whole offset. -/
theorem pi_lane {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (_hy : y < 5) :
    BytewiseCore.ofBytes (piVal r x y 0) (piVal r x y 1) (piVal r x y 2) (piVal r x y 3)
        (piVal r x y 4) (piVal r x y 5) (piVal r x y 6) (piVal r x y 7)
      = KeccakRoundCore.rhoPi (KeccakRoundCore.theta r.inState) x y := by
  set sx := (x + 3 * y) % 5 with hsx
  have hsxlt : sx < 5 := Nat.mod_lt _ (by norm_num)
  have key := KeccakRoundCore.ofBytes_recombine
    (a := KeccakRoundCore.theta r.inState sx x) (k := rbc sx x) (s := rnc sx x)
    (l := fun b => vval r.rotLeft (laneIdx sx x b))
    (r := fun b => vval r.rotRight (laneIdx sx x b))
    (h.theta_lt hsxlt hx) (KeccakRoundCore.rbc_lt sx hsxlt x hx) (KeccakRoundCore.rnc_lt sx x)
    (fun hw hhw => (h.rot_hwsl hsxlt hx hhw).1) (fun hw hhw => (h.rot_hwsl hsxlt hx hhw).2)
  simp only [KeccakRoundCore.rhoPi, KeccakRoundCore.piSrc, ← hsx]
  rw [KeccakRoundCore.rho_split sx x]
  simp only [piVal, piSrcBytes, ← hsx]
  exact key

/-- Complementing a lane is complementing its bytes: `compl_byte` eight times, and
`ofBytes 255 … 255 = 2 ^ 64 - 1`. The chip never forms the 64-bit complement. -/
theorem compl_lane {pv : ℕ → ℕ} (hp : ∀ i < 8, pv i < 2 ^ 8) :
    BytewiseCore.ofBytes (255 - pv 0) (255 - pv 1) (255 - pv 2) (255 - pv 3) (255 - pv 4)
        (255 - pv 5) (255 - pv 6) (255 - pv 7)
      = KeccakRoundCore.compl64 (BytewiseCore.ofBytes (pv 0) (pv 1) (pv 2) (pv 3) (pv 4)
          (pv 5) (pv 6) (pv 7)) := by
  rw [lane_of_bytes BytewiseCore.bitwise_xor (fun _ _ hx hy => BytewiseCore.xor_lt hx hy)
    (a := pv) (b := fun _ => 255) (c := fun i => 255 - pv i) hp (fun _ _ => by norm_num)
    (fun i hi => (KeccakRoundCore.compl_byte (hp i hi)).symm)]
  simp only [KeccakRoundCore.compl64]
  norm_num [BytewiseCore.ofBytes]

/-- **χ's AND.** -/
theorem chiAnds_lane {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    laneOf r.chiAnds (laneIdx x y 0)
      = KeccakRoundCore.chiAnd (KeccakRoundCore.rhoPi (KeccakRoundCore.theta r.inState)) x y := by
  have h1 : (x + 1) % 5 < 5 := Nat.mod_lt _ (by norm_num)
  have h2 : (x + 2) % 5 < 5 := Nat.mod_lt _ (by norm_num)
  refine (laneOf_and_of (a := fun b => 255 - piVal r ((x + 1) % 5) y b)
    (b' := fun b => piVal r ((x + 2) % 5) y b) (fun i _ => by omega)
    (fun i hi => h.piVal_lt h2 hy hi) ?_).trans ?_
  · intro i hi
    rw [← laneIdx_add]
    exact h.chiAndsOf x hx y hy i hi
  · rw [compl_lane (fun i hi => h.piVal_lt h1 hy hi), h.pi_lane h1 hy, h.pi_lane h2 hy]
    rfl

/-- **χ.** -/
theorem chi_lane {r : Row (F p)} (h : Honest r) {x y : ℕ} (hx : x < 5) (hy : y < 5) :
    laneOf r.chi (laneIdx x y 0)
      = KeccakRoundCore.chi (KeccakRoundCore.rhoPi (KeccakRoundCore.theta r.inState)) x y := by
  refine (laneOf_xor_of (a := fun b => piVal r x y b)
    (b' := fun b => vval r.chiAnds (laneIdx x y 0 + b))
    (fun i hi => h.piVal_lt hx hy hi) (h.chiAndsBytes hx hy) ?_).trans ?_
  · intro i hi
    rw [← laneIdx_add]
    exact h.chiOf x hx y hy i hi
  · rw [h.pi_lane hx hy,
      show (BytewiseCore.ofBytes (vval r.chiAnds (laneIdx x y 0 + 0))
          (vval r.chiAnds (laneIdx x y 0 + 1)) (vval r.chiAnds (laneIdx x y 0 + 2))
          (vval r.chiAnds (laneIdx x y 0 + 3)) (vval r.chiAnds (laneIdx x y 0 + 4))
          (vval r.chiAnds (laneIdx x y 0 + 5)) (vval r.chiAnds (laneIdx x y 0 + 6))
          (vval r.chiAnds (laneIdx x y 0 + 7)))
        = laneOf r.chiAnds (laneIdx x y 0) from by simp only [laneOf, Nat.add_zero],
      h.chiAnds_lane hx hy]
    rfl

/-- **ι**, the only lane the round constant touches. -/
theorem iota_lane {r : Row (F p)} (h : Honest r) (hmu : r.mu ≠ 0) :
    laneOf r.iota 0
      = KeccakRoundCore.chi (KeccakRoundCore.rhoPi (KeccakRoundCore.theta r.inState)) 0 0
        ^^^ KeccakRc.rcOf r.round.val := by
  have hidxb : ∀ b : ℕ, laneIdx 0 0 b = b := fun b => by simp only [laneIdx]; omega
  refine (laneOf_xor (u := r.chi) (iu := 0) (v := r.rc) (iv := 0)
    (fun b hb => by
      simpa [hidxb] using h.chiByte (laneIdx 0 0 b) (laneIdx_lt (by norm_num) (by norm_num) hb))
    (fun b hb => by simpa using h.rcByte b hb) ?_).trans ?_
  · intro b hb
    simpa [hidxb] using h.iotaOf b hb
  · rw [show laneOf r.chi 0 = laneOf r.chi (laneIdx 0 0 0) from by rw [hidxb 0],
      h.chi_lane (by norm_num) (by norm_num), h.rcOf hmu]

/-- **The round.** An honest active row sends one Keccak-f[1600] round of the state it
receives. Every step above meets here: θ's chain and rotation, ρ's shift, π's reindexing, χ's
two lookups and ι's constant. -/
theorem round_lane {r : Row (F p)} (h : Honest r) (hmu : r.mu ≠ 0) :
    ∀ x < 5, ∀ y < 5,
      r.outState x y = KeccakRoundCore.round r.inState r.round.val x y := by
  intro x hx y hy
  simp only [Row.outState, KeccakRoundCore.round, KeccakRoundCore.iota]
  by_cases hxy : x = 0 ∧ y = 0
  · obtain ⟨rfl, rfl⟩ := hxy
    simp only [and_self, reduceIte]
    exact h.iota_lane hmu
  · simp only [hxy, reduceIte]
    exact h.chi_lane hx hy

end Honest

/-- **What an active row establishes.** The round index is below 32 -- a conclusion, not a
premise, because the chip pulls `KECCAK_RC[round]` and that channel has rows for no other --
and the state it sends is one Keccak-f[1600] round of the state it receives. Rounds 24 to 31
are `KECCAK_RC`'s padding rows, which can answer (see `Tables/KeccakRc.lean`): for them the
round is the permutation with a zero constant, since `rcOf` is `0` there. That a 25th round
never reaches the output is the job of whatever counts the rounds, not of this row.

Nothing is assumed of the `start` bytes. They are free witness, but every one of them enters
a `LOCAL_BYTE_ALU[XOR]` lookup (lanes `y = 0` and `y = 1` through the parity chain's first stage,
the rest through θ's final XOR), and `LOCAL_BYTE_ALU`'s operands are bytes, so their range is a
conclusion too, and so is that of the `chi` and `iota` bytes the chip pushes. They are stated:
`inState` and `outState` are lanes read from those bytes, so without the ranges the lane
equation would not pin the 200 bytes on the `KECCAK` wire. That is what makes
`Buses/Keccak.lean`'s `Guarantees = True` harmless: the chip owes nothing to its puller and
takes nothing from it. -/
def RowSpec (r : Row (F p)) : Prop :=
  r.mu ≠ 0 →
    r.round.val < KeccakRc.numRows ∧
    (∀ i < 200, vval r.start i < 2 ^ 8) ∧
    (∀ i < 200, vval r.chi i < 2 ^ 8) ∧
    (∀ i < 8, vval r.iota i < 2 ^ 8) ∧
    ∀ x < 5, ∀ y < 5, r.outState x y = KeccakRoundCore.round r.inState r.round.val x y

/-- **What an honest active row establishes.** The shared half of both proofs: soundness
derives `Honest` from the lookups and the constraints and then runs this; completeness
assumes `Honest` and owes the constraints instead. -/
theorem rowSpec_of_honest {r : Row (F p)} (h : Honest r) : RowSpec r := fun hmu =>
  ⟨h.roundLt hmu, h.startByte, h.chiByte, h.iotaByte, h.round_lane hmu⟩

/-! ## The circuit

Soundness turns the fourteen hypotheses `circuit_norm` leaves into `Honest`, and
`rowSpec_of_honest` does the rest. The extraction is one `have` per interaction group: the
group is walked by a raw index, so each fact is read back by instantiating that index at the
entry the decoders above name, and `vval_eq` carries a committed column across `eval`. -/

set_option maxHeartbeats 4000000 in
set_option linter.constructorNameAsVariable false in
def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "KECCAK_ROUND"
  main
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements :=
    [Keccak.channelC, ByteAluC, KeccakRcC, LocalBytes.LocalAreBytes.toRaw]

  requirementsChannelsLawful input_var i₀ := by
    simp only [circuit_norm, main, Keccak.channelC, ByteAluC, KeccakRcC,
      LocalBytes.LocalByteAlu, LocalBytes.LocalAreBytes, LocalBytes.localAreBytes, isBit,
      Keccak.channel, KeccakRc.channel]
    intro channel h
    tauto

  soundness := by
    intro i₀ env input_var input h_input h_assumptions h_holds
    subst h_input
    simp only [circuit_norm, main, RowSpec] at h_holds ⊢
    obtain ⟨-, hrc, hchain, hdxz, hth, hrot, hand, hxor, hio, hbits, hs1, hsr, hmub⟩ :=
      h_holds
    -- `μ` is a bit, so a nonzero one is a count of one
    have hmu : IsBool (ProvableStruct.eval env input_var).mu := mul_one_sub_eq_zero_iff.mp hmub
    refine ⟨?_, fun _ => trivial, ?_⟩
    swap
    · rcases hmu with h0 | h1
      · exact Or.inl h0
      · exact Or.inr (countUpTo_of_ne_zero_of_val_le (by rw [h1]; exact one_ne_zero)
          (by rw [h1, val_one_eq]; simp only [muMax]; omega))
    -- the active row
    intro hne'
    have hcount : CountUpTo muMax (ProvableStruct.eval env input_var).mu :=
      countUpTo_of_ne_zero_of_val_le hne'
        (by rcases hmu with h | h
            · exact absurd h hne'
            · rw [h, val_one_eq]; simp only [muMax]; omega)
    -- each committed column, carried across `eval`
    have Est : ∀ i, vval (ProvableStruct.eval env input_var).start i
      = (Expression.eval env (vget input_var.start i)).val := fun i => vval_eq env input_var.start i
    have Ecx : ∀ i, vval (ProvableStruct.eval env input_var).cxz i
      = (Expression.eval env (vget input_var.cxz i)).val := fun i => vval_eq env input_var.cxz i
    have Ecl : ∀ i, vval (ProvableStruct.eval env input_var).cxzLeft i
      = (Expression.eval env (vget input_var.cxzLeft i)).val :=
      fun i => vval_eq env input_var.cxzLeft i
    have Ecr : ∀ i, vval (ProvableStruct.eval env input_var).cxzRight i
      = (Expression.eval env (vget input_var.cxzRight i)).val :=
      fun i => vval_eq env input_var.cxzRight i
    have Edx : ∀ i, vval (ProvableStruct.eval env input_var).dxz i
      = (Expression.eval env (vget input_var.dxz i)).val := fun i => vval_eq env input_var.dxz i
    have Eth : ∀ i, vval (ProvableStruct.eval env input_var).theta i
      = (Expression.eval env (vget input_var.theta i)).val := fun i => vval_eq env input_var.theta i
    have Erl : ∀ i, vval (ProvableStruct.eval env input_var).rotLeft i
      = (Expression.eval env (vget input_var.rotLeft i)).val :=
      fun i => vval_eq env input_var.rotLeft i
    have Err : ∀ i, vval (ProvableStruct.eval env input_var).rotRight i
      = (Expression.eval env (vget input_var.rotRight i)).val :=
      fun i => vval_eq env input_var.rotRight i
    have Eca : ∀ i, vval (ProvableStruct.eval env input_var).chiAnds i
      = (Expression.eval env (vget input_var.chiAnds i)).val :=
      fun i => vval_eq env input_var.chiAnds i
    have Ech : ∀ i, vval (ProvableStruct.eval env input_var).chi i
      = (Expression.eval env (vget input_var.chi i)).val := fun i => vval_eq env input_var.chi i
    have Erc : ∀ i, vval (ProvableStruct.eval env input_var).rc i
      = (Expression.eval env (vget input_var.rc i)).val := fun i => vval_eq env input_var.rc i
    have Eio : ∀ i, vval (ProvableStruct.eval env input_var).iota i
      = (Expression.eval env (vget input_var.iota i)).val := fun i => vval_eq env input_var.iota i
    set r := ProvableStruct.eval env input_var with hr
    -- θ's parity chain: both operands are bytes and the result is their XOR
    have Hchain : ∀ x < 5, ∀ s < 4, ∀ b < 8,
        (if s = 0 then vval r.start (laneIdx x 0 b) else vval r.cxz (cxzIdx x (s - 1) b)) < 2 ^ 8
        ∧ vval r.start (laneIdx x (s + 1) b) < 2 ^ 8
        ∧ vval r.cxz (cxzIdx x s b)
          = (if s = 0 then vval r.start (laneIdx x 0 b) else vval r.cxz (cxzIdx x (s - 1) b))
            ^^^ vval r.start (laneIdx x (s + 1) b) := by
      intro x hx s hs b hb
      have d := dec160 hx hs hb
      have c := hchain ⟨32 * x + 8 * s + b, by omega⟩ hcount
      simp only [cxzChain, Vector.getElem_ofFn, startAt, cxzAt, d.1, d.2.1, d.2.2] at c
      by_cases hs0 : s = 0
      · subst hs0
        simp only [reduceIte] at c ⊢
        obtain ⟨h1, h2, h3⟩ := byteAlu_xor c
        exact ⟨by rw [Est]; exact h1, by rw [Est]; exact h2, by rw [Ecx, Est, Est]; exact h3⟩
      · simp only [hs0, reduceIte] at c ⊢
        obtain ⟨h1, h2, h3⟩ := byteAlu_xor c
        exact ⟨by rw [Ecx]; exact h1, by rw [Est]; exact h2, by rw [Ecx, Ecx, Est]; exact h3⟩
    -- every `start` byte, from the chain's two operands
    have Hstart : ∀ i < 200, vval r.start i < 2 ^ 8 := by
      intro i hi
      obtain ⟨x, hx, y, hy, b, hb, rfl⟩ := laneIdx_surj i hi
      rcases Nat.eq_zero_or_pos y with rfl | hy0
      · simpa using (Hchain x hx 0 (by norm_num) b hb).1
      · have := (Hchain x hx (y - 1) (by omega) b hb).2.1
        rwa [show y - 1 + 1 = y by omega] at this
    -- every `cxz` byte, as an XOR of two bytes
    have Hcxz : ∀ i < 160, vval r.cxz i < 2 ^ 8 := by
      intro i hi
      obtain ⟨x, hx, s, hs, b, hb, rfl⟩ := cxzIdx_surj i hi
      obtain ⟨h1, h2, h3⟩ := Hchain x hx s hs b hb
      rw [h3]; exact BytewiseCore.xor_lt h1 h2
    -- the θ carries are bits
    have Hcr : ∀ i < 20, vval r.cxzRight i < 2 := by
      intro i hi
      have c := hbits ⟨i, hi⟩
      simp only [cxzRightBits, Vector.getElem_ofFn] at c
      rw [Ecr]
      rcases mul_one_sub_eq_zero_iff.mp c with h | h
      · rw [h]; simp
      · rw [h, val_one_eq]; norm_num
    -- the θ carries, as booleans rather than as counts
    have Hcrb : ∀ x < 5, ∀ hw < 4,
        IsBool (Expression.eval env (cxzRightAt input_var x hw)) := by
      intro x hx hw hhw
      have c := hbits ⟨cxzRightIdx x hw, cxzRightIdx_lt hx hhw⟩
      simpa only [cxzRightBits, Vector.getElem_ofFn, cxzRightAt] using
        mul_one_sub_eq_zero_iff.mp c
    -- the second operand of every `D` lookup is a byte: `Cxz_left` plus, on even bytes, a
    -- carry. This is all `LeanLocal` gives about `Cxz_left`, the 20 checks being dropped.
    have Hop : ∀ x < 5, ∀ b < 8,
        (Expression.eval env (rotatedCAt input_var x b)).val < 2 ^ 8 := by
      intro x hx b hb
      have hx4 : (x + 4) % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have d := dec40 hx4 hb
      have c := hdxz ⟨8 * ((x + 4) % 5) + b, by omega⟩ hcount
      simp only [dxzOps, Vector.getElem_ofFn, cxzAt, dxzAt, d.1, d.2] at c
      rw [show ((x + 4) % 5 + 1) % 5 = x by omega] at c
      exact (byteAlu_xor c).2.1
    -- `rotatedCAt` is an `if` on the byte's parity; open it once here rather than at each use
    have Hrodd : ∀ (x b : ℕ), b % 2 = 1 →
        rotatedCAt input_var x b = cxzLeftAt input_var x b := by
      intro x b hbm; simp only [rotatedCAt, hbm]; norm_num
    have Hreven : ∀ (x b : ℕ), b % 2 = 0 → rotatedCAt input_var x b
        = cxzLeftAt input_var x b + cxzRightAt input_var x ((b / 2 + 3) % 4) := by
      intro x b hbm; simp only [rotatedCAt, hbm]; norm_num
    -- `Cxz_left` is bytes. An odd byte *is* the operand above, so it falls out; an even one
    -- is the operand less a carry, and only `-1` could be a non-byte there. The θ identity
    -- rules that out by parity: `in·2` is even, so the halfword it equals is too, and `-1`
    -- would make it odd. That is `cxzLeft_byte_of_theta`, and it is exactly the argument
    -- `keccak_rnd.rs` gives for dropping these 20 sends.
    have Hclodd : ∀ x < 5, ∀ b < 8, b % 2 = 1 →
        (Expression.eval env (cxzLeftAt input_var x b)).val < 2 ^ 8 := by
      intro x hx b hb hbm
      have h := Hop x hx b hb
      rw [Hrodd x b hbm] at h
      exact h
    have Hcl : ∀ i < 40, vval r.cxzLeft i < 2 ^ 8 := by
      intro i hi
      obtain ⟨x, hx, b, hb, rfl⟩ := byteRowIdx_surj i hi
      rw [Ecl]
      rcases Nat.even_or_odd b with he | ho
      · -- even: the parity argument. `b = 2·(b/2)`, so `b` names the low byte of halfword
        -- `b/2`, and `b + 1` the high one. The θ identity is stated on that halfword; it is
        -- rewritten into `b` here rather than the goal into `b/2`, since rewriting the goal
        -- would reach inside `b/2` as well and leave `2 * (b / 2) / 2` for `ring` to choke on.
        have hbm : b % 2 = 0 := Nat.even_iff.mp he
        have hhw4 : b / 2 < 4 := by omega
        have hb2 : 2 * (b / 2) = b := by omega
        -- the `D` operand: `Cxz_left[b]` plus the carry coming into this halfword
        have hop := Hop x hx b hb
        rw [Hreven x b hbm] at hop
        simp only [cxzLeftAt, cxzRightAt] at hop
        -- the odd byte above it, a byte outright
        have hhi := Hclodd x hx (b + 1) (by omega) (by omega)
        simp only [cxzLeftAt] at hhi
        -- `in` is a halfword, being two `Cxz` bytes
        have b0 := Hcxz (cxzIdx x 3 b) (cxzIdx_lt hx (by omega) hb)
        have b1 := Hcxz (cxzIdx x 3 (b + 1)) (cxzIdx_lt hx (by omega) (by omega))
        rw [Ecx] at b0 b1
        have hinp : (Expression.eval env (vget input_var.cxz (cxzIdx x 3 b))
            + 256 * Expression.eval env (vget input_var.cxz (cxzIdx x 3 (b + 1)))).val
              < 2 ^ 16 := by
          rw [val_hw (by omega)]; omega
        -- the θ shift identity on an active row
        have c := hs1 ⟨4 * x + b / 2, by omega⟩
        have d := dec20 hx hhw4
        simp only [thetaShifts, Vector.getElem_ofFn, halfword, cxzAt, cxzLeftAt, cxzRightAt,
          d.1, d.2, circuit_norm] at c
        have c' := of_mu_mul hne' c
        rw [hb2] at c'
        refine KeccakRoundCore.cxzLeft_byte_of_theta
          (carry := Expression.eval env (vget input_var.cxzRight (cxzRightIdx x ((b / 2 + 3) % 4))))
          (rgt := Expression.eval env (vget input_var.cxzRight (cxzRightIdx x (b / 2))))
          (hi := Expression.eval env (vget input_var.cxzLeft (byteRowIdx x (b + 1))))
          (inp := Expression.eval env (vget input_var.cxz (cxzIdx x 3 b))
            + 256 * Expression.eval env (vget input_var.cxz (cxzIdx x 3 (b + 1))))
          hop ?_ ?_ hhi hinp ?_
        · simpa only [cxzRightAt] using Hcrb x hx _ (Nat.mod_lt _ (by norm_num))
        · simpa only [cxzRightAt] using Hcrb x hx (b / 2) hhw4
        · linear_combination c'
      · have h := Hclodd x hx b hb (Nat.odd_iff.mp ho)
        simpa only [cxzLeftAt] using h
    -- ρ's two output rows are bytes
    have Hrot : ∀ i < 200, vval r.rotLeft i < 2 ^ 8 ∧ vval r.rotRight i < 2 ^ 8 := by
      intro i hi
      have c := hrot ⟨i, hi⟩
      simp only [rotPairs, Vector.getElem_ofFn] at c
      exact ⟨by rw [Erl]; exact c.1, by rw [Err]; exact c.2⟩
    -- `rotated_Cxz` and `pi` are virtual: their value is the sum of the columns they read
    have Hrcv : ∀ x < 5, ∀ b < 8,
        (Expression.eval env (rotatedCAt input_var x b)).val = rotatedCVal r x b := by
      intro x hx b hb
      have hl := Hcl (byteRowIdx x b) (byteRowIdx_lt hx hb)
      simp only [rotatedCAt, rotatedCVal, cxzLeftAt, cxzRightAt]
      by_cases hbm : b % 2 = 0
      · have hc := Hcr (cxzRightIdx x ((b / 2 + 3) % 4))
          (cxzRightIdx_lt hx (Nat.mod_lt _ (by norm_num)))
        rw [Ecl] at hl; rw [Ecr] at hc
        simp only [hbm, circuit_norm]
        rw [val_add_small (by omega), ← Ecl, ← Ecr]
      · simp only [hbm, reduceIte, Nat.add_zero]
        rw [← Ecl]
    have Hpiv : ∀ x < 5, ∀ y < 5, ∀ b < 8,
        (Expression.eval env (piAt input_var x y b)).val = piVal r x y b := by
      intro x hx y hy b hb
      obtain ⟨h1, h2⟩ := piSrcBytes_lt x hx y hy b hb
      have hl := (Hrot _ h1).1
      have hrr := (Hrot _ h2).2
      rw [Erl] at hl; rw [Err] at hrr
      simp only [piAt, piVal, circuit_norm]
      rw [val_add_small (by omega), ← Erl, ← Err]
    -- D[x], θ, χ and ι, each one `LOCAL_BYTE_ALU` group
    have Hdxz : ∀ x < 5, ∀ b < 8, vval r.dxz (byteRowIdx x b) < 2 ^ 8
        ∧ vval r.dxz (byteRowIdx x b)
          = vval r.cxz (cxzIdx ((x + 4) % 5) 3 b) ^^^ rotatedCVal r ((x + 1) % 5) b := by
      intro x hx b hb
      have d := dec40 hx hb
      have c := hdxz ⟨8 * x + b, by omega⟩ hcount
      simp only [dxzOps, Vector.getElem_ofFn, cxzAt, dxzAt, d.1, d.2] at c
      obtain ⟨h1, h2, h3⟩ := byteAlu_xor c
      rw [Hrcv _ (Nat.mod_lt _ (by norm_num)) b hb] at h2 h3
      refine ⟨by rw [Edx, h3]; exact BytewiseCore.xor_lt h1 (by omega), ?_⟩
      rw [Edx, Ecx]; exact h3
    have Hth : ∀ x < 5, ∀ y < 5, ∀ b < 8, vval r.theta (laneIdx x y b) < 2 ^ 8
        ∧ vval r.theta (laneIdx x y b)
          = vval r.start (laneIdx x y b) ^^^ vval r.dxz (byteRowIdx x b) := by
      intro x hx y hy b hb
      have d := dec200 hx hy hb
      have c := hth ⟨40 * x + 8 * y + b, by omega⟩ hcount
      simp only [thetaOps, Vector.getElem_ofFn, startAt, dxzAt, thetaAt, d.1, d.2.1, d.2.2] at c
      obtain ⟨h1, h2, h3⟩ := byteAlu_xor c
      exact ⟨by rw [Eth, h3]; exact BytewiseCore.xor_lt h1 h2, by rw [Eth, Est, Edx]; exact h3⟩
    have Hpib : ∀ x < 5, ∀ y < 5, ∀ b < 8, piVal r x y b < 2 ^ 8 := by
      intro x hx y hy b hb
      have hx' : (x + 3) % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have d := dec200 hx' hy hb
      have c := hand ⟨40 * ((x + 3) % 5) + 8 * y + b, by omega⟩ hcount
      simp only [chiAndOps, Vector.getElem_ofFn, chiAndsAt, d.1, d.2.1, d.2.2, circuit_norm] at c
      obtain ⟨-, h2, -⟩ := byteAlu_and c
      rw [Hpiv _ (Nat.mod_lt _ (by norm_num)) y hy b hb] at h2
      rwa [show ((x + 3) % 5 + 2) % 5 = x by omega] at h2
    have Hand : ∀ x < 5, ∀ y < 5, ∀ b < 8, vval r.chiAnds (laneIdx x y b) < 2 ^ 8
        ∧ vval r.chiAnds (laneIdx x y b)
          = (255 - piVal r ((x + 1) % 5) y b) &&& piVal r ((x + 2) % 5) y b := by
      intro x hx y hy b hb
      have d := dec200 hx hy hb
      have c := hand ⟨40 * x + 8 * y + b, by omega⟩ hcount
      simp only [chiAndOps, Vector.getElem_ofFn, chiAndsAt, d.1, d.2.1, d.2.2, circuit_norm] at c
      obtain ⟨h1, h2, h3⟩ := byteAlu_and c
      have hp1 := Hpiv ((x + 1) % 5) (Nat.mod_lt _ (by norm_num)) y hy b hb
      have hp1b := Hpib ((x + 1) % 5) (Nat.mod_lt _ (by norm_num)) y hy b hb
      have hp2 := Hpiv ((x + 2) % 5) (Nat.mod_lt _ (by norm_num)) y hy b hb
      rw [hp2] at h2 h3
      refine ⟨by rw [Eca, h3]; exact BytewiseCore.and_lt h1, ?_⟩
      rw [Eca, h3, val_sub_small (by omega), hp1]
    have Hxor : ∀ x < 5, ∀ y < 5, ∀ b < 8, vval r.chi (laneIdx x y b) < 2 ^ 8
        ∧ vval r.chi (laneIdx x y b)
          = piVal r x y b ^^^ vval r.chiAnds (laneIdx x y b) := by
      intro x hx y hy b hb
      have d := dec200 hx hy hb
      have c := hxor ⟨40 * x + 8 * y + b, by omega⟩ hcount
      simp only [chiXorOps, Vector.getElem_ofFn, chiAndsAt, chiAt, d.1, d.2.1, d.2.2] at c
      obtain ⟨h1, h2, h3⟩ := byteAlu_xor c
      rw [Hpiv x hx y hy b hb] at h1 h3
      exact ⟨by rw [Ech, h3]; exact BytewiseCore.xor_lt h1 h2, by rw [Ech, Eca]; exact h3⟩
    have Hio : ∀ b < 8, vval r.rc b < 2 ^ 8 ∧ vval r.iota b < 2 ^ 8
        ∧ vval r.iota b = vval r.chi (laneIdx 0 0 b) ^^^ vval r.rc b := by
      intro b hb
      have c := hio ⟨b, hb⟩ hcount
      simp only [iotaOps, Vector.getElem_ofFn, chiAt] at c
      obtain ⟨h1, h2, h3⟩ := byteAlu_xor c
      exact ⟨by rw [Erc]; exact h2, by rw [Eio, h3]; exact BytewiseCore.xor_lt h1 h2,
        by rw [Eio, Ech, Erc]; exact h3⟩
    -- the round constant, from `KECCAK_RC`
    obtain ⟨rr, hrr, hround, hr0, hr1, hr2, hr3, hr4, hr5, hr6, hr7⟩ := hrc hcount
    -- the two shift groups, read on naturals
    have Hs1 : ∀ x < 5, ∀ hw < 4,
        hwVal (vval r.cxz (cxzIdx x 3 (2 * hw))) (vval r.cxz (cxzIdx x 3 (2 * hw + 1))) * 2
          = vval r.cxzRight (cxzRightIdx x hw) * 2 ^ 16
            + hwVal (vval r.cxzLeft (byteRowIdx x (2 * hw)))
                (vval r.cxzLeft (byteRowIdx x (2 * hw + 1))) := by
      intro x hx hw hhw
      have d := dec20 hx hhw
      have c := hs1 ⟨4 * x + hw, by omega⟩
      simp only [thetaShifts, Vector.getElem_ofFn, halfword, cxzAt, cxzLeftAt, cxzRightAt,
        d.1, d.2, circuit_norm] at c
      have c' := of_mu_mul hne' c
      have b0 := Hcxz (cxzIdx x 3 (2 * hw)) (cxzIdx_lt hx (by omega) (by omega))
      have b1 := Hcxz (cxzIdx x 3 (2 * hw + 1)) (cxzIdx_lt hx (by omega) (by omega))
      have l0 := Hcl (byteRowIdx x (2 * hw)) (byteRowIdx_lt hx (by omega))
      have l1 := Hcl (byteRowIdx x (2 * hw + 1)) (byteRowIdx_lt hx (by omega))
      have cr := Hcr (cxzRightIdx x hw) (cxzRightIdx_lt hx hhw)
      rw [Ecx] at b0 b1; rw [Ecl] at l0 l1; rw [Ecr] at cr
      rw [Ecx, Ecx, Ecl, Ecl, Ecr]
      exact nat_of_shift_hw1 (s := 1) b0 b1 (by omega) l0 l1 (by norm_num)
        (by push_cast; norm_num) (by norm_num) c'

    have Hsr : ∀ x < 5, ∀ y < 5, ∀ hw < 4,
        hwVal (vval r.theta (laneIdx x y (2 * hw))) (vval r.theta (laneIdx x y (2 * hw + 1)))
            * 2 ^ rnc x y
          = hwVal (vval r.rotRight (laneIdx x y (2 * hw)))
              (vval r.rotRight (laneIdx x y (2 * hw + 1))) * 2 ^ 16
            + hwVal (vval r.rotLeft (laneIdx x y (2 * hw)))
                (vval r.rotLeft (laneIdx x y (2 * hw + 1))) := by
      intro x hx y hy hw hhw
      have d := dec100 hx hy hhw
      have c := hsr ⟨20 * x + 4 * y + hw, by omega⟩
      simp only [rhoShifts, Vector.getElem_ofFn, halfword, thetaAt, d.1, d.2.1, d.2.2,
        circuit_norm] at c
      have c' := of_mu_mul hne' c
      have t0 := (Hth x hx y hy (2 * hw) (by omega)).1
      have t1 := (Hth x hx y hy (2 * hw + 1) (by omega)).1
      have l0 := (Hrot (laneIdx x y (2 * hw)) (laneIdx_lt hx hy (by omega))).1
      have l1 := (Hrot (laneIdx x y (2 * hw + 1)) (laneIdx_lt hx hy (by omega))).1
      have r0 := (Hrot (laneIdx x y (2 * hw)) (laneIdx_lt hx hy (by omega))).2
      have r1 := (Hrot (laneIdx x y (2 * hw + 1)) (laneIdx_lt hx hy (by omega))).2
      rw [Eth] at t0 t1; rw [Erl] at l0 l1; rw [Err] at r0 r1
      rw [Eth, Eth, Erl, Erl, Err, Err]
      exact nat_of_shift_hw2 t0 t1 r0 r1 l0 l1 (KeccakRoundCore.rnc_lt x y) rfl rfl c'
    refine rowSpec_of_honest ?_ hne'
    exact
      { muBit := hmu
        startByte := Hstart
        cxzByte := Hcxz
        cxzLeftByte := Hcl
        cxzRightBit := Hcr
        dxzByte := by
          intro i hi
          obtain ⟨x, hx, b, hb, rfl⟩ := byteRowIdx_surj i hi
          exact (Hdxz x hx b hb).1
        thetaByte := by
          intro i hi
          obtain ⟨x, hx, y, hy, b, hb, rfl⟩ := laneIdx_surj i hi
          exact (Hth x hx y hy b hb).1
        rotLeftByte := fun i hi => (Hrot i hi).1
        rotRightByte := fun i hi => (Hrot i hi).2
        chiAndsByte := by
          intro i hi
          obtain ⟨x, hx, y, hy, b, hb, rfl⟩ := laneIdx_surj i hi
          exact (Hand x hx y hy b hb).1
        chiByte := by
          intro i hi
          obtain ⟨x, hx, y, hy, b, hb, rfl⟩ := laneIdx_surj i hi
          exact (Hxor x hx y hy b hb).1
        rcByte := fun i hi => (Hio i hi).1
        iotaByte := fun i hi => (Hio i hi).2.1
        chain := fun x hx s hs b hb => (Hchain x hx s hs b hb).2.2
        shift1 := Hs1
        dxzOf := fun x hx b hb => (Hdxz x hx b hb).2
        thetaOf := fun x hx y hy b hb => (Hth x hx y hy b hb).2
        shiftRho := Hsr
        chiAndsOf := fun x hx y hy b hb => (Hand x hx y hy b hb).2
        chiOf := fun x hx y hy b hb => (Hxor x hx y hy b hb).2
        roundLt := fun _ => by rw [hround]; exact hrr
        rcOf := fun _ => by
          simp only [laneOf, Erc, hr0, hr1, hr2, hr3, hr4, hr5, hr6, hr7, hround]
          exact ofBytes_rcByte hrr
        iotaOf := fun b hb => (Hio b hb).2.2 }
  completeness := by
    intro i₀ env input_var h_env input h_input h
    clear h_env
    -- `simp` normalises the goal to `env.toEnvironment`, so normalise the input equation first:
    -- substituting it then carries the assumption to the same form, and `rw` can see it
    simp only [circuit_norm] at h_input
    subst h_input
    simp only [circuit_norm, main]
    -- the same column conversions, used the other way round
    have Est : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).start i
      = (Expression.eval env.toEnvironment (vget input_var.start i)).val :=
      fun i => vval_eq env.toEnvironment input_var.start i
    have Ecx : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).cxz i
      = (Expression.eval env.toEnvironment (vget input_var.cxz i)).val :=
      fun i => vval_eq env.toEnvironment input_var.cxz i
    have Ecl : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).cxzLeft i
      = (Expression.eval env.toEnvironment (vget input_var.cxzLeft i)).val :=
      fun i => vval_eq env.toEnvironment input_var.cxzLeft i
    have Ecr : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).cxzRight i
      = (Expression.eval env.toEnvironment (vget input_var.cxzRight i)).val :=
      fun i => vval_eq env.toEnvironment input_var.cxzRight i
    have Edx : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).dxz i
      = (Expression.eval env.toEnvironment (vget input_var.dxz i)).val :=
      fun i => vval_eq env.toEnvironment input_var.dxz i
    have Eth : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).theta i
      = (Expression.eval env.toEnvironment (vget input_var.theta i)).val :=
      fun i => vval_eq env.toEnvironment input_var.theta i
    have Erl : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).rotLeft i
      = (Expression.eval env.toEnvironment (vget input_var.rotLeft i)).val :=
      fun i => vval_eq env.toEnvironment input_var.rotLeft i
    have Err : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).rotRight i
      = (Expression.eval env.toEnvironment (vget input_var.rotRight i)).val :=
      fun i => vval_eq env.toEnvironment input_var.rotRight i
    have Eca : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).chiAnds i
      = (Expression.eval env.toEnvironment (vget input_var.chiAnds i)).val :=
      fun i => vval_eq env.toEnvironment input_var.chiAnds i
    have Ech : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).chi i
      = (Expression.eval env.toEnvironment (vget input_var.chi i)).val :=
      fun i => vval_eq env.toEnvironment input_var.chi i
    have Erc : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).rc i
      = (Expression.eval env.toEnvironment (vget input_var.rc i)).val :=
      fun i => vval_eq env.toEnvironment input_var.rc i
    have Eio : ∀ i, vval (ProvableStruct.eval env.toEnvironment input_var).iota i
      = (Expression.eval env.toEnvironment (vget input_var.iota i)).val :=
      fun i => vval_eq env.toEnvironment input_var.iota i
    -- the two virtual columns, in the form the pulls carry them
    have Hrcv : ∀ x < 5, ∀ b < 8,
        (Expression.eval env.toEnvironment (rotatedCAt input_var x b)).val = rotatedCVal (ProvableStruct.eval env.toEnvironment input_var) x b := by
      intro x hx b hb
      have hl := h.cxzLeftByte (byteRowIdx x b) (byteRowIdx_lt hx hb)
      simp only [rotatedCAt, rotatedCVal, cxzLeftAt, cxzRightAt]
      by_cases hbm : b % 2 = 0
      · have hc := h.cxzRightBit (cxzRightIdx x ((b / 2 + 3) % 4))
          (cxzRightIdx_lt hx (Nat.mod_lt _ (by norm_num)))
        rw [Ecl] at hl; rw [Ecr] at hc
        simp only [hbm, circuit_norm]
        rw [val_add_small (by omega), ← Ecl, ← Ecr]
      · simp only [hbm, reduceIte, Nat.add_zero]
        rw [← Ecl]
    have Hpiv : ∀ x < 5, ∀ y < 5, ∀ b < 8,
        (Expression.eval env.toEnvironment (piAt input_var x y b)).val = piVal (ProvableStruct.eval env.toEnvironment input_var) x y b := by
      intro x hx y hy b hb
      obtain ⟨h1, h2⟩ := piSrcBytes_lt x hx y hy b hb
      have hl := h.rotLeftByte _ h1
      have hrr := h.rotRightByte _ h2
      rw [Erl] at hl; rw [Err] at hrr
      simp only [piAt, piVal, circuit_norm]
      rw [val_add_small (by omega), ← Erl, ← Err]
    refine ⟨fun _ => trivial, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    -- `KECCAK_RC`: the per-byte answer follows from the lane `Honest` carries
    · intro hcount
      have hne := ne_zero_of_countUpTo hcount
      have hbytes := rcByte_of_lane h.rcByte (h.rcOf hne)
      exact ⟨(ProvableStruct.eval env.toEnvironment input_var).round.val, h.roundLt hne, rfl,
        by rw [← Erc]; exact hbytes 0 (by norm_num),
        by rw [← Erc]; exact hbytes 1 (by norm_num), by rw [← Erc]; exact hbytes 2 (by norm_num),
        by rw [← Erc]; exact hbytes 3 (by norm_num), by rw [← Erc]; exact hbytes 4 (by norm_num),
        by rw [← Erc]; exact hbytes 5 (by norm_num), by rw [← Erc]; exact hbytes 6 (by norm_num),
        by rw [← Erc]; exact hbytes 7 (by norm_num)⟩
    -- θ's parity chain
    · rintro ⟨i, hi⟩ -
      have hx : i / 32 < 5 := by omega
      have hs : i % 32 / 8 < 4 := by omega
      have hb : i % 8 < 8 := by omega
      have hc := h.chain (i / 32) hx (i % 32 / 8) hs (i % 8) hb
      simp only [cxzChain, Vector.getElem_ofFn, startAt, cxzAt]
      by_cases h0 : i % 32 / 8 = 0
      · rw [h0] at hc ⊢
        simp only [reduceIte, Nat.zero_add] at hc ⊢
        exact byteAlu_xor' (by rw [← Est]; exact h.startByte _ (laneIdx_lt hx (by norm_num) hb))
          (by rw [← Est]; exact h.startByte _ (laneIdx_lt hx (by norm_num) hb))
          (by rw [← Ecx, ← Est, ← Est]; exact hc)
      · simp only [h0, reduceIte] at hc ⊢
        exact byteAlu_xor' (by rw [← Ecx]; exact h.cxzByte _ (cxzIdx_lt hx (by omega) hb))
          (by rw [← Est]; exact h.startByte _ (laneIdx_lt hx (by omega) hb))
          (by rw [← Ecx, ← Ecx, ← Est]; exact hc)
    -- D[x]
    · rintro ⟨i, hi⟩ -
      have hx : i / 8 < 5 := by omega
      have hb : i % 8 < 8 := by omega
      have hx1 : (i / 8 + 1) % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hx4 : (i / 8 + 4) % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hc := h.dxzOf (i / 8) hx (i % 8) hb
      have hr := Hrcv _ hx1 _ hb
      simp only [dxzOps, Vector.getElem_ofFn, cxzAt, dxzAt]
      refine byteAlu_xor'
        (by rw [← Ecx]; exact h.cxzByte _ (cxzIdx_lt hx4 (by norm_num) hb))
        (by rw [hr]; exact h.rotatedCVal_lt hx1 hb) ?_
      rw [← Edx, ← Ecx, hr]
      exact hc
    -- θ
    · rintro ⟨i, hi⟩ -
      have hx : i / 40 < 5 := by omega
      have hy : i / 8 % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hb : i % 8 < 8 := by omega
      have hc := h.thetaOf (i / 40) hx (i / 8 % 5) hy (i % 8) hb
      simp only [thetaOps, Vector.getElem_ofFn, startAt, dxzAt, thetaAt]
      exact byteAlu_xor' (by rw [← Est]; exact h.startByte _ (laneIdx_lt hx hy hb))
        (by rw [← Edx]; exact h.dxzByte _ (byteRowIdx_lt hx hb))
        (by rw [← Eth, ← Est, ← Edx]; exact hc)
    -- ρ's two output rows are bytes
    · rintro ⟨i, hi⟩
      simp only [rotPairs, Vector.getElem_ofFn]
      exact ⟨by rw [← Erl]; exact h.rotLeftByte i hi, by rw [← Err]; exact h.rotRightByte i hi⟩
    -- χ's AND
    · rintro ⟨i, hi⟩ -
      have hx : i / 40 < 5 := by omega
      have hy : i / 8 % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hb : i % 8 < 8 := by omega
      have hx1 : (i / 40 + 1) % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hx2 : (i / 40 + 2) % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hc := h.chiAndsOf (i / 40) hx (i / 8 % 5) hy (i % 8) hb
      have hp1 := Hpiv _ hx1 _ hy _ hb
      have hp1b := h.piVal_lt (x := (i / 40 + 1) % 5) (y := i / 8 % 5) (z := i % 8) hx1 hy hb
      have hp2 := Hpiv _ hx2 _ hy _ hb
      have hp2b := h.piVal_lt (x := (i / 40 + 2) % 5) (y := i / 8 % 5) (z := i % 8) hx2 hy hb
      simp only [chiAndOps, Vector.getElem_ofFn, chiAndsAt, circuit_norm]
      refine byteAlu_and' (by rw [val_sub_small (by omega)]; omega) (by omega) ?_
      rw [← Eca, val_sub_small (by omega), hp1, hp2]
      exact hc
    -- χ's XOR
    · rintro ⟨i, hi⟩ -
      have hx : i / 40 < 5 := by omega
      have hy : i / 8 % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hb : i % 8 < 8 := by omega
      have hc := h.chiOf (i / 40) hx (i / 8 % 5) hy (i % 8) hb
      have hp := Hpiv _ hx _ hy _ hb
      have hpb := h.piVal_lt (x := i / 40) (y := i / 8 % 5) (z := i % 8) hx hy hb
      simp only [chiXorOps, Vector.getElem_ofFn, chiAndsAt, chiAt]
      refine byteAlu_xor' (by omega)
        (by rw [← Eca]; exact h.chiAndsByte _ (laneIdx_lt hx hy hb)) ?_
      rw [← Ech, ← Eca, hp]
      exact hc
    -- ι
    · rintro ⟨i, hi⟩ -
      simp only [iotaOps, Vector.getElem_ofFn, chiAt]
      exact byteAlu_xor'
        (by rw [← Ech]; exact h.chiByte _ (laneIdx_lt (by norm_num) (by norm_num) hi))
        (by rw [← Erc]; exact h.rcByte i hi) (by rw [← Eio, ← Ech, ← Erc]; exact h.iotaOf i hi)
    -- the θ carries are bits
    · rintro ⟨i, hi⟩
      simp only [cxzRightBits, Vector.getElem_ofFn]
      exact mul_one_sub_eq_zero_iff.mpr
        (isBool_of_val_lt_two (by rw [← Ecr]; exact h.cxzRightBit i hi))
    -- the θ shift identity
    · rintro ⟨i, hi⟩
      have hx : i / 4 < 5 := by omega
      have hhw : i % 4 < 4 := by omega
      have hc := h.shift1 (i / 4) hx (i % 4) hhw
      simp only [thetaShifts, Vector.getElem_ofFn, halfword, cxzAt, cxzLeftAt, cxzRightAt,
        circuit_norm]
      refine mul_eq_zero_of_right _ (shift_of_nat_hw1 (s := 1) (k := 2)
        (by push_cast; norm_num) (by norm_num) ?_)
      rw [← Ecx, ← Ecx, ← Ecl, ← Ecl, ← Ecr]
      exact hc
    -- ρ's shift identity
    · rintro ⟨i, hi⟩
      have hx : i / 20 < 5 := by omega
      have hy : i / 4 % 5 < 5 := Nat.mod_lt _ (by norm_num)
      have hhw : i % 4 < 4 := by omega
      have hc := h.shiftRho (i / 20) hx (i / 4 % 5) hy (i % 4) hhw
      simp only [rhoShifts, Vector.getElem_ofFn, halfword, thetaAt, circuit_norm]
      refine mul_eq_zero_of_right _ (shift_of_nat_hw2 rfl rfl ?_)
      rw [← Eth, ← Eth, ← Err, ← Err, ← Erl, ← Erl]
      exact hc
    -- `μ` is a bit
    · exact mul_one_sub_eq_zero_iff.mpr h.muBit

end LambdaVM.KECCAK_ROUND
