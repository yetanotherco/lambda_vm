module

public import LambdaVM.Field
public import LambdaVM.Mu
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# KECCAK bus (`BusId::Keccak`)

`KECCAK[key, j, state[200]]` (`spec/src/signatures.toml`, tag `KECCAK`, typed
`["DWordWL", "BaseField", [[["Byte", 8], 5], 5]]`): a call's key, a round index, and the
25 lanes of a Keccak-f[1600] state as 200 little-endian bytes.

Unlike every bus the model carries so far, this one is **not a lookup**. It has no `output`,
no table behind it, and both of its users push and pull on it. KECCAK_RND pushes the state it
starts a round from and pulls the state that round ends at; `keccak_w` (the sponge,
`prover/src/tables/keccak_w.rs`) pulls the initial state of a call and pushes the final one.
Balance is the entire content: round `j`'s pull of `(key, j + 1, out)` can only be matched by
round `j + 1`'s push of `(key, j + 1, start)`, and that is what makes one row's output the
next row's input.

So `Guarantees` is `True`, and deliberately. A puller learns nothing about the values,
because the pushers prove nothing about them: KECCAK_RND's push carries its `start` columns,
which are free witness. What a round establishes -- that its `out` is one Keccak round of its
`start` -- is a fact about one row and lives in `Tables/KeccakRound.lean`'s `RowSpec`. Writing
the round function into this channel instead would be wrong twice over: it would claim of the
pushed message (the *input* state) something the chip never shows, and it would let a chip
pull the conclusion it is supposed to prove.

## Direction, and the Rust names for it

`prover/src/tables/keccak_rnd.rs` sends the input state with `BusInteraction::receiver` and
the output state with `BusInteraction::sender`. That is the logUp convention the whole prover
uses -- the side that *answers* is the receiver -- and it is the opposite of the reading the
words invite here, where neither side answers. `Tables/KeccakRc.lean`'s channel is `receiver`
in the Rust and a push in the model for the same reason; see `Buses/Branch.lean`.

## The wire order is the transpose of the column order

`keccak_rnd.rs` pushes the state with `for x { for y { for b } }`, so wire position
`8·(5x + y) + b`, while the column it reads at that position is `START + 8·(x + 5y) + b`.
The two indexings disagree: the wire is row-major in `(x, y)`, the columns are column-major.
`prover/src/tests/lean_diff.rs` matches interactions as multisets of fingerprints, so a model
that pushes the lanes in column order is a different bus entry at 192 of the 200 positions and
the differential check fails. `statePos` is the wire indexing and `stateCol` the column one,
kept apart here so that neither is written twice.

## Which spec this is

The `KECCAK` signature is **identical** in all three revisions of `spec/src/signatures.toml`
(vendored, `spec/main` at `eb00ee1f1`, and `zf/spec-update` at `402ad9389` = PR #1049, which
is open): same tag, same `kind`, same `input`. The PR rewrites every signature's comment and
adds thirteen tags, `LOCAL_ARE_BYTES` and `LOCAL_BYTE_ALU` among them, but it leaves this one
alone. That is what makes it safe to declare this bus now rather than waiting for the merge.

What the PR *does* rename is on the chip's side, in `keccak_round.toml`: `timestamp` becomes
`key` and `round` becomes `j`, which are the names used here. Note that it describes `key` as
"Call timestamp and block index" while `KeccakRoundOperation` carries a single `timestamp: u64`
that `set_dword_wl` splits into two limbs; the two limbs are one value, not two, so the
description is the thing to ask about, not the type.
-/

namespace LambdaVM.Keccak

/-- A `KECCAK` message: the call key as a `(lo, hi)` limb pair, the round index, and the
state's 200 bytes in **wire** order. -/
structure Msg (F : Type) where
  keyLo : F
  keyHi : F
  round : F
  state : fields 200 F
deriving ProvableStruct

/-- Wire position of byte `b` of lane `(x, y)`: `keccak_rnd.rs` pushes `x` outermost. -/
def statePos (x y b : ℕ) : ℕ := 8 * (5 * x + y) + b

/-- Column offset of byte `b` of lane `(x, y)` from `cols::START`: `cols::start` lays the
lanes out with `y` outermost. The transpose of `statePos`, and the reason the two exist. -/
def stateCol (x y b : ℕ) : ℕ := 8 * (x + 5 * y) + b

theorem statePos_lt {x y b : ℕ} (hx : x < 5) (hy : y < 5) (hb : b < 8) : statePos x y b < 200 := by
  simp only [statePos]; omega

theorem stateCol_lt {x y b : ℕ} (hx : x < 5) (hy : y < 5) (hb : b < 8) : stateCol x y b < 200 := by
  simp only [stateCol]; omega

/-- The two indexings agree only on the diagonal and the corners: `statePos x y b = stateCol x y b`
exactly when `x = y`, bounds or no bounds. Stated so that a reader who takes the transpose
for a typo can check. -/
theorem statePos_eq_stateCol_iff (x y b : ℕ) :
    statePos x y b = stateCol x y b ↔ x = y := by
  simp only [statePos, stateCol]; omega

/-- Nothing. A pull on this bus is matched by a push that proves nothing, so it grants
nothing; see the header. -/
def Guarantees (_m : Msg (F p)) : Prop := True

def channel : Channel (F p) Msg where
  name := "KECCAK"
  Guarantees m _ := Guarantees m

/-- The counted spelling. `μ` is a `Bit` on this chip -- `KeccakRndConstraints` ends with
`μ·(1 − μ)`, and `keccak_rnd.rs:1152` says why: one row per round, no deduplication -- so a
`pushIf`/`pullIf` pair would do. It is still spelled `counted muMax`, because
`Buses/Canonical.lean` holds one `RawChannel` per bus name and a second spelling of a bus is
a second channel under one name, which no ensemble can hold. See `Buses/Branch.lean`. -/
abbrev channelC : RawChannel (F p) := channel.counted muMax

end LambdaVM.Keccak
