module

public import LambdaVM.Field
public import LambdaVM.Mu
public import LambdaVM.Buses.Memw
public import LambdaVM.Buses.Reg
public import LambdaVM.Tables.Bitwise
public import LambdaVM.Templates.Add
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# MEMW_R, the residual register table (`prover/src/tables/register_residual.rs`)

The chip that does what a CPU row cannot. `register_residual.rs:1` puts it plainly: CPU rows
handle their own register tokens on `REG`, and this table picks up the two cases they leave
behind.

**Register accesses from outside the CPU.** It is the only receiver of `MEMW`, and in `main`
eleven modules build a send on that bus -- `cpu32` and ten accelerator and syscall ones, listed
in `Buses/Memw.lean` with the tables that send through their helpers. They want to touch a
register and are not CPU rows, so they ask here.

**Keep-alives.** A register nobody touches still has to keep its token chain alive. When the
CPU's step range is too small to span the gap, this table emits a row that advances one
register's clock without changing its value.

That second case is where the chip's own constraint lives. A keep-alive has **no `MEMW`
requester at all** -- it is a row the prover adds on its own -- so nothing outside says what
the new value should be. `MU_KEEP · (OLD_i − VAL_i) = 0` is what stops it from being a write
in disguise: on a keep-alive the value it produces must be the value it consumed.

## What one row says

A row carries a register index, a timestamp, the new and old values, and the step split into
two halfwords. It pulls the register's token at the previous timestamp and pushes it at its
own, so the chain advances by exactly `step`:

```
prev = T − 1 − step[0] − 2^16·step[1]        T = timestamp[0] + 2^32·timestamp[1]
```

The `IS_HALF` lookups on `step[0]` and `step[1]` are what make the step **positive and at most
`2^32`**. Without them a row could run a register's clock backwards and replay a token it had
already consumed. The equation is one in the field, though: a row with `T = 0` and a zero step
consumes a token at `p − 1`. That `prev` is below `T` **as an integer** takes a bound on `prev`
that no single row carries; `prev_lt_of_no_wrap` states it, and the next section says where it
comes from.

## The bound the AIR does not carry

`register_residual.rs:38` reasons that a register's timestamps stay below `2^61 ≪ p`, so that
the field's order is the integers' and no chain of tokens can wrap around to a timestamp it
already passed. That argument rests on `MAX_ROWS_TOTAL = 2^28`, **a verifier constant, not a
constraint**: the AIR has no column counting rows and nothing here can see how many rows a
block holds. `maxRowsTotal` is stated below with what it buys and `timestamps_do_not_wrap`
proves the arithmetic, but a reader should take it for what it is -- a fact about the verifier
that the circuit assumes, like `check_preprocessed` in `Tables/Decode.lean`.

## Padding

Rows past the last are all-zero, so the three flags are zero, `μ` is zero, and every one of
the six interactions is sent zero times. `padding_is_inert` says so, and `padRow_honest` that
the row is accepted. Unlike REGISTER, whose
padding row pushes and pulls a token that cancels, here a padding row sends nothing at all.

## Which spec this is

`memw_r.toml` exists **only** in `zf/spec-update` at `402ad9389` (PR #1049), which is open.
The vendored copy and `spec/main` at `eb00ee1f1` carry `memw.toml`, `memw_aligned.toml` and
`memw_register.toml`, of an architecture the prover no longer has. Here that PR is not the
newest revision but the only one; see `Tables/Register.lean`, whose spec is in the same state.

The TOML cites `register_residual.rs:18, :49, :70, :143` and its five auxiliary variables,
three multiplicities, three virtuals, six constraints and six interactions are what is
written below. Note it types `reg` as a `Byte` **auxiliary**, not `precomputed`: unlike
REGISTER's, this chip's register index is committed, and nothing in the AIR bounds it. See
`honest_independent_of_reg` below.
-/

namespace LambdaVM.MEMW_R

open LambdaVM.Bitwise (IsHalf)

/-- The verifier's `MAX_ROWS_TOTAL` (`register_residual.rs:43`): the most residual register
rows a block may hold, over all its residual tables. Not a constraint; see the header. -/
def maxRowsTotal : ℕ := 2 ^ 28

/-- The step bound one row buys: `IS_HALF` on both limbs puts `step` in `[1, 2^32]`. -/
def maxStep : ℕ := 2 ^ 32

/-- The CPU's own contribution to a register's clock: at most `2^16` per slot over at most
`3 · 2^30` slots (`register_residual.rs:38`). -/
def cpuTimestampBound : ℕ := 3 * 2 ^ 30 * 2 ^ 16

/-- **What `MAX_ROWS_TOTAL` buys.** With at most `2^28` residual rows each advancing a
register's clock by at most `2^32`, plus the CPU's own `3 · 2^30 · 2^16`, a register's
timestamps stay below `2^61`, which is below `p`. That is the whole of the argument in
`register_residual.rs:38`, and it is why a token's timestamp can be read as an integer: no
chain can wrap around the field to a timestamp it already passed.

The hypothesis is the verifier's, not the AIR's. Stated as an implication so that a reader
sees exactly what has to hold outside the circuit for the inside to mean what it says. -/
theorem timestamps_do_not_wrap {rows : ℕ} (h : rows ≤ maxRowsTotal) :
    rows * maxStep + cpuTimestampBound < 2 ^ 61 ∧ (2 : ℕ) ^ 61 < p := by
  refine ⟨?_, ?_⟩
  · have h1 : rows * maxStep ≤ maxRowsTotal * maxStep := Nat.mul_le_mul_right _ h
    have h2 : maxRowsTotal * maxStep + cpuTimestampBound < 2 ^ 61 := by
      simp only [maxRowsTotal, maxStep, cpuTimestampBound]; norm_num
    omega
  · norm_num [p, Goldilocks.fieldSize]

/-- One residual register row, in column order (`register_residual.rs:18`). -/
structure Row (F : Type) where
  reg : F
  ts0 : F
  ts1 : F
  val0 : F
  val1 : F
  old0 : F
  old1 : F
  /-- `ts − old_ts − 1`, low 16 bits. -/
  d0 : F
  /-- `ts − old_ts − 1`, high 16 bits. -/
  d1 : F
  muRead : F
  muWrite : F
  muKeep : F
deriving ProvableStruct

/-- `μ = read + write + keep`, the row's own multiplicity: one on an access or a keep-alive,
zero on padding. A `[[variables.virtual]]` of `memw_r.toml`. -/
def mu {F : Type} [Add F] (r : Row F) : F := r.muRead + r.muWrite + r.muKeep

/-- `T = timestamp[0] + 2^32·timestamp[1]`, the row's timestamp as one field element
(`register_residual.rs:49`). -/
def ts (r : Var Row (F p)) : Expression (F p) := r.ts0 + 4294967296 * r.ts1

/-- `prev = T − 1 − step[0] − 2^16·step[1]`, the timestamp of the token this row consumes. -/
def prevTs (r : Var Row (F p)) : Expression (F p) := ts r - 1 - r.d0 - 65536 * r.d1

/-- The 16-element `MEMW` request a row stands for (`register_residual.rs`'s `bus_interactions`): a register
address, the new value in the first two of the eight words, and `write2` set because a
register is two words wide. -/
def req (r : Var Row (F p)) : Var Memw.Req (F p) :=
  { isRegister := 1
    address := ⟨2 * r.reg, 0⟩
    value := #v[r.val0, r.val1, 0, 0, 0, 0, 0, 0]
    timestamp := ⟨r.ts0, r.ts1⟩
    write2 := 1
    write4 := 0
    write8 := 0 }

/-- The old value as `MEMW`'s eight-word output. -/
def oldWords (r : Var Row (F p)) : Vector (Expression (F p)) 8 :=
  #v[r.old0, r.old1, 0, 0, 0, 0, 0, 0]

/-- A padding row. `generate_residual_trace_segments_as` writes the rows in order and then
zeroes out to the next power of two of at least four. -/
def padRow : Row (F p) where
  reg := 0
  ts0 := 0
  ts1 := 0
  val0 := 0
  val1 := 0
  old0 := 0
  old1 := 0
  d0 := 0
  d1 := 0
  muRead := 0
  muWrite := 0
  muKeep := 0

/-- The counted spelling of `IS_HALF`, the one lookup of this chip that carries a
guarantee the chip reads a bound from. `MEMW` carries none: see `Buses/Memw.lean`. -/
abbrev IsHalfC : RawChannel (F p) := IsHalf.counted muMax

/-- The row's timestamp as one field element, `TS_0 + 2^32·TS_1` (`ts_terms`). The value
spelling of `ts`, for statements about a filled row rather than about the circuit. -/
def tsVal (r : Row (F p)) : F p := r.ts0 + 4294967296 * r.ts1

/-- The timestamp of the token the row consumes, `T − 1 − step[0] − 2^16·step[1]`. The value
spelling of `prevTs`. -/
def prevTsVal (r : Row (F p)) : F p := tsVal r - 1 - r.d0 - 65536 * r.d1

/-- **What the two `IS_HALF` lookups buy.** The step a row takes is
`T − prev = 1 + step[0] + 2^16·step[1]`, so with both limbs halfwords it lies in
`[1, maxStep]`. Without these lookups the step could be any field element, a backwards one
included. The bound is on the step, a natural; the equation is in the field, so by itself it
does not order the two timestamps as integers. That is `prev_lt_of_no_wrap`. -/
theorem step_forward {r : Row (F p)} (h0 : r.d0.val < 2 ^ 16) (h1 : r.d1.val < 2 ^ 16) :
    ∃ s : ℕ, 1 ≤ s ∧ s ≤ maxStep ∧ tsVal r = prevTsVal r + (s : F p) := by
  refine ⟨1 + r.d0.val + 2 ^ 16 * r.d1.val, by omega, by simp only [maxStep]; omega, ?_⟩
  push_cast
  rw [ZMod.natCast_zmod_val, ZMod.natCast_zmod_val]
  simp only [prevTsVal]
  norm_num

def main (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- equations: IS_BIT on each flag and on their sum
  isBit r.muRead
  isBit r.muWrite
  isBit r.muKeep
  isBit (mu r)
  -- equations: a keep-alive preserves each register word. The constraint that makes a
  -- requester-less row safe; see the header.
  assertZero (r.muKeep * (r.old0 - r.val0))
  assertZero (r.muKeep * (r.old1 - r.val1))
  -- lookups: consume the register's token at `prev`, produce it at `T`
  Reg.channel.pullUpTo muMax (mu r) ⟨r.reg, prevTs r, ⟨r.old0, r.old1⟩⟩
  Reg.channel.emitUpTo muMax (mu r) ⟨r.reg, ts r, ⟨r.val0, r.val1⟩⟩
  -- lookups: both step limbs are halfwords, which is what bounds the step
  IsHalf.pullUpTo muMax (mu r) r.d0
  IsHalf.pullUpTo muMax (mu r) r.d1
  -- lookups: answer the MEMW request. The read carries the old words first; see `Buses/Memw.lean`.
  Memw.readChannel.emitUpTo muMax r.muRead ⟨oldWords r, req r⟩
  Memw.writeChannel.emitUpTo muMax r.muWrite (req r)


/-! ## The circuit

The chip has six equations and six interactions, and only one bus among them carries a
guarantee back: `IS_HALF`, pulled twice. `REG` and `MEMW` are balance-only buses, so soundness gets nothing
from them and completeness owes them nothing beyond sending the right message.
-/

/-- **The honest prover's row**, as `generate_residual_trace_segments_as` fills it: three bit
flags of which at most one is set, a step split into two halfwords, and -- on a keep-alive --
a value equal to the one consumed. The padding row of `padRow` is inside this model, with all
three flags zero. The Rust generator itself is not formalized. -/
def Honest (r : Row (F p)) : Prop :=
  IsBool r.muRead ∧ IsBool r.muWrite ∧ IsBool r.muKeep ∧ IsBool (mu r) ∧
  r.d0.val < 2^16 ∧ r.d1.val < 2^16 ∧
  (r.muKeep ≠ 0 → r.old0 = r.val0 ∧ r.old1 = r.val1) ∧
  (r.reg ≠ Reg.pcReg → r.old0.val < 2^32 ∧ r.old1.val < 2^32)

/-- What the chip cannot check and its requester must: off a keep-alive, the value it is
asked to store is two words. The requesters are not modelled, so this is assumed of the row. -/
def RequestIsWords (r : Row (F p)) : Prop :=
  r.muKeep = 0 → r.reg ≠ Reg.pcReg → r.val0.val < 2^32 ∧ r.val1.val < 2^32

/-- **What a row establishes.** This is the meaning of the chip; the columns and the
equations are the apparatus that enforces it.

Three claims. The three flags are bits **and so is their sum**, on every row, padding
included: that is what makes a row a read, a write or a keep-alive and never two at once --
three bits alone could add to two -- and what keeps a padding row from sending `+1` on one
`MEMW` channel and `−1` on the other. A keep-alive produces the value it consumed, also on
every row, which is what stops a row with no `MEMW` requester from being a write in disguise.
And on an active row the timestamp it produces is the one it consumes plus a step in
`[1, maxStep]`, **modulo `p`**. Only this last claim needs the row active: it comes from the two
`IS_HALF` pulls, which are made with multiplicity `μ`. It does not say on its own that the
consumed token is the earlier one, nor that a token cannot be replayed: the first needs the
bound in `prev_lt_of_no_wrap`, the second the whole `REG` chain.

Nothing is claimed of `reg`: see `honest_independent_of_reg`. Nothing is claimed about the
`MEMW` message either -- the chip owes its requester the shape of the message, not its
content, and that shape is checked against `register_residual.rs` by `lean_diff_memw_r`. -/
def RowSpec (r : Row (F p)) : Prop :=
  IsBool r.muRead ∧ IsBool r.muWrite ∧ IsBool r.muKeep ∧ IsBool (mu r) ∧
  (r.muKeep ≠ 0 → r.old0 = r.val0 ∧ r.old1 = r.val1) ∧
  (mu r ≠ 0 → ∃ s : ℕ, 1 ≤ s ∧ s ≤ maxStep ∧ tsVal r = prevTsVal r + (s : F p))

/-- A row is a read, a write or a keep-alive and never two: the three flags, as naturals, add
to at most one. This is the claim `RowSpec`'s docstring reads off `IsBool (mu r)`, stated. -/
theorem flags_onehot {r : Row (F p)} (h : RowSpec r) :
    r.muRead.val + r.muWrite.val + r.muKeep.val ≤ 1 := by
  obtain ⟨h0, h1, h2, hs, -⟩ := h
  refine onehot_of_isBool h0 h1 h2 ?_
  have e : (1 - r.muRead - r.muWrite - r.muKeep : F p) = 1 - mu r := by
    simp only [mu]; ring
  rw [e]
  rcases hs with hs | hs <;> rw [hs] <;> simp [IsBool]

/-- **An honest row meets the spec.** `Honest` bounds both step limbs on every row, so
`step_forward` applies outright. Soundness cannot go through here: on a row with `μ = 0` the
`IS_HALF` pulls deliver nothing and `Honest` is not derivable, so it calls `step_forward` itself,
on active rows only. -/
theorem rowSpec_of_honest {r : Row (F p)} (h : Honest r) : RowSpec r := by
  obtain ⟨hr, hw, hk, hs, h0, h1, hkeep, -⟩ := h
  exact ⟨hr, hw, hk, hs, hkeep, fun _ => step_forward h0 h1⟩

/-- **When the step is forward as an integer.** `RowSpec` relates the two timestamps modulo `p`,
which a row at `T = 0` consuming a token at `p − 1` satisfies. If the consumed timestamp is
more than `maxStep` below `p`, the sum does not wrap, and the token consumed sits strictly
before the one produced and no further back than `maxStep`. The hypothesis is not the row's to
prove: it is a fact about the whole `REG` chain, which starts at REGISTER's token and is kept
short by the verifier's row cap (`timestamps_do_not_wrap`). That chain argument is not
formalized here. -/
theorem prev_lt_of_no_wrap {r : Row (F p)} (h : RowSpec r) (hmu : mu r ≠ 0)
    (hprev : (prevTsVal r).val + maxStep < p) :
    (prevTsVal r).val < (tsVal r).val ∧ (tsVal r).val ≤ (prevTsVal r).val + maxStep := by
  obtain ⟨s, h1, hs, e⟩ := h.2.2.2.2.2 hmu
  have hv : (tsVal r).val = (prevTsVal r).val + s := by
    rw [e, ← ZMod.val_natCast_of_lt (show (prevTsVal r).val + s < p by omega), Nat.cast_add,
      ZMod.natCast_zmod_val]
  omega

/-- **Nothing in the AIR bounds `reg`.** `memw_r.toml` types it a `Byte`, but unlike
REGISTER's it is an `auxiliary` and not `precomputed`. What `circuit` proves of a row does not
mention it, and what it asks of the honest prover reads it only to tell the `pc` register,
whose old value need not be two words, from the others. So a row that is `Honest` stays so
under any other `reg` on the same side of that test, and by `circuit`'s completeness still
satisfies every constraint of `main`. What keeps a row from naming a register outside
`x0`-`x255` is the `REG` balance -- a token at an index no REGISTER row opened has nothing to
cancel against -- not anything on this chip. -/
theorem honest_independent_of_reg (r : Row (F p)) (reg' : F p)
    (h : reg' = Reg.pcReg ↔ r.reg = Reg.pcReg) :
    (Honest { r with reg := reg' } ↔ Honest r) ∧ (RowSpec { r with reg := reg' } ↔ RowSpec r) :=
  ⟨by simp only [Honest, mu, ne_eq, h], Iff.rfl⟩

/-- **A padding row sends nothing.** `main` sends its six interactions with multiplicities
`mu r` (both `REG` and both `IS_HALF`), `r.muRead` and `r.muWrite`, and on the padding row all
three are zero, so every interaction goes out zero times. That is a stronger statement than
REGISTER's `padding_cancels`, where the padding row does push and pull a token and they cancel;
here there is no token at all. And the row is accepted: see `padRow_honest`. -/
theorem padding_is_inert :
    mu (padRow : Row (F p)) = 0 ∧ (padRow : Row (F p)).muRead = 0
      ∧ (padRow : Row (F p)).muWrite = 0 := by
  simp [padRow, mu]

/-- The padding row is `Honest`, so by `circuit`'s completeness it satisfies every constraint
of `main`. -/
theorem padRow_honest : Honest (padRow : Row (F p)) := by
  simp [Honest, padRow, mu, IsBool]

/-- The MEMW_R row. Its multiplicities are the three bit flags and their sum, so every
interaction goes out at most once; the `counted muMax` spelling is the one the bus uses. -/
def circuit : GeneralFormalCircuit (F p) Row unit where
  name := "MEMW_R"
  main
  Assumptions r _ := RequestIsWords r
  Spec r _ _ := RowSpec r
  ProverAssumptions r _ _ := Honest r
  channelsWithRequirements := [Reg.channelC, IsHalfC, Memw.readChannelC, Memw.writeChannelC]

  requirementsChannelsLawful input_var i₀ := by
    obtain ⟨reg, ts0, ts1, val0, val1, old0, old1, d0, d1, muRead, muWrite, muKeep⟩ := input_var
    simp only [circuit_norm, main, Reg.channelC, IsHalfC, Memw.readChannelC,
      Memw.writeChannelC, isBit, Reg.channel, Memw.readChannel, Memw.writeChannel,
      Memw.Guarantees, Bitwise.IsHalf, mu, req, oldWords, ts, prevTs]
    intro channel h
    tauto

  soundness := by
    circuit_proof_start [main, isBit, mu, ts, prevTs, req, oldWords, RowSpec, Reg.channel,
      Reg.Guarantees, Memw.readChannel, Memw.writeChannel, Memw.Guarantees,
      Bitwise.isHalfTable, RequestIsWords]
    obtain ⟨hr, hw, hk, hsum, hkv0, hkv1, h_old, h_d0, h_d1⟩ := h_holds
    -- the three flags and their sum are bits
    have hrb : IsBool input_muRead := mul_one_sub_eq_zero_iff.mp hr
    have hwb : IsBool input_muWrite := mul_one_sub_eq_zero_iff.mp hw
    have hkb : IsBool input_muKeep := mul_one_sub_eq_zero_iff.mp hk
    have hsb : IsBool (input_muRead + input_muWrite + input_muKeep) :=
      mul_one_sub_eq_zero_iff.mp hsum
    -- `μ` is a bit, hence a count of at most `muMax`: the two `IS_HALF` pulls deliver
    have hcount : input_muRead + input_muWrite + input_muKeep = 0 ∨
        CountUpTo muMax (input_muRead + input_muWrite + input_muKeep) := by
      by_cases h0 : input_muRead + input_muWrite + input_muKeep = 0
      · exact Or.inl h0
      · exact Or.inr (countUpTo_of_ne_zero_of_val_le h0
          (by have := IsBool.val_lt_two hsb; simp only [muMax]; omega))
    have hkeep : input_muKeep ≠ 0 → input_old0 = input_val0 ∧ input_old1 = input_val1 :=
      fun hkne => ⟨sub_eq_zero.mp ((mul_eq_zero.mp hkv0).resolve_left hkne),
        sub_eq_zero.mp ((mul_eq_zero.mp hkv1).resolve_left hkne)⟩
    -- the token it produces carries words: the requester's off a keep-alive, and on one the
    -- words of the token it consumed
    have hpush : ¬input_muRead + input_muWrite + input_muKeep = 0 → ¬input_reg = Reg.pcReg →
        input_val0.val < 2 ^ 32 ∧ input_val1.val < 2 ^ 32 := by
      intro h0 hreg
      by_cases hk0 : input_muKeep = 0
      · exact h_assumptions hk0 hreg
      · obtain ⟨e0, e1⟩ := hkeep hk0
        rw [← e0, ← e1]
        exact h_old (hcount.resolve_left h0) hreg
    refine ⟨⟨hrb, hwb, hkb, hsb, ?_, ?_⟩, hcount, hpush, hcount⟩
    -- a keep-alive produces the value it consumed, on every row
    · intro hkne
      exact ⟨sub_eq_zero.mp ((mul_eq_zero.mp hkv0).resolve_left hkne),
        sub_eq_zero.mp ((mul_eq_zero.mp hkv1).resolve_left hkne)⟩
    -- the two halfwords put the step in `[1, maxStep]`; only an active row has them, since the
    -- `IS_HALF` pulls go out with multiplicity `μ`
    intro h0
    exact step_forward (h_d0 (hcount.resolve_left h0)) (h_d1 (hcount.resolve_left h0))

  completeness := by
    circuit_proof_start [main, isBit, mu, ts, prevTs, req, oldWords, Honest, tsVal, prevTsVal,
      Reg.channel, Reg.Guarantees, Memw.readChannel, Memw.writeChannel, Memw.Guarantees,
      Bitwise.isHalfTable]
    obtain ⟨hrb, hwb, hkb, hsb, hd0, hd1, hkeep, hold⟩ := h_assumptions
    refine ⟨mul_one_sub_eq_zero_iff.mpr hrb, mul_one_sub_eq_zero_iff.mpr hwb,
      mul_one_sub_eq_zero_iff.mpr hkb, mul_one_sub_eq_zero_iff.mpr hsb, ?_, ?_,
      fun _ => hold, fun _ => hd0, fun _ => hd1⟩
    -- the keep-alive equations: vacuous off a keep-alive, and `OLD = VAL` on one
    all_goals by_cases h : input_muKeep = 0 <;> simp [h, hkeep]

end LambdaVM.MEMW_R
