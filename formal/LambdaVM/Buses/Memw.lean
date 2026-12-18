module

public import LambdaVM.Field
public import LambdaVM.Mu
public import LambdaVM.Templates.Add
public import Clean.Air.CountedChannel

@[expose] public section

/-!
# MEMW bus (`BusId::Memw`)

A word-granular memory request. `prover/src/tables/register_residual.rs` is its **only**
receiver, so modelling that chip is what gives this bus an answerer. Eleven modules build a
send on it: `arith256`, `blake2b`, `bswap64`, `copy_w`, `cpu32`, `ecrec`, `fp381`, `halt`,
`jumpdest`, `keccak_w` and `sha256`. More tables send through their helpers --
`arith256_wide` and `arith256_div` through `arith256`'s, `bn254` through `fp381`'s -- and
`ecrec` also puts non-register requests on the bus (`is_register = 0`, `write8`), which
`ecrec_w` rewrites; the register requests are the sub-shape `register_residual.rs` answers.

## Two shapes under one tag

`spec/src/signatures.toml` carries the tag `MEMW` **twice**: once with an
`output = ["BaseField", 8]` and once without. That is not a slip -- `MEM_WORD_MSG` is
spelled the same way, and those two are the only repeated tags among the file's 42 entries,
40 distinct tags. A write states what it stores and needs nothing back; a read has to be told
what was there.

The two shapes do not cancel against each other, but not because their lengths differ: the
fingerprint has no length term, so a 24-tuple whose last eight elements are zero would match
its 16-element prefix. What separates them is element 8, a constant on both sides: `1` on a
read (the write message's `is_register`, behind the eight-word output) and `0` on a write,
where it is the value's sixth word and every sender fills it with zero.
`PINNED_TWO_LENGTH_BUSES` in `prover/src/tables/air_index_sweep_tests.rs` pins exactly that.
The model carries two channels under the one name, `memwRead` and `memwWrite`, mirroring the
two signatures.

**This is a tension to settle before an ensemble holds either.** `Buses/Canonical.lean` keys
on the name and holds one channel per name, and these two share one. Neither is registered in
`modelChannels` yet, which is also why nothing forces the question today: this chip answers
the bus and no modelled chip asks on it, so registering one would leave a push nothing pulls
-- the vacuity `Ensembles/DvrmStaged.lean` was built to rule out. It is more than `Canonical`:
`MEMW_R.circuit` already holds two channels named `MEMW`, so no ensemble holding the chip can
meet `unique_channel_names`, and the verifier's `DistinctBusIds` fails the same way. When a
sender is modelled, the faithful fold is one 24-element channel with the write padded by
eight zeros: by the paragraph above it has the same fingerprint as the Rust's 16 elements.

## The wire order puts the output first

`register_residual.rs`'s `bus_interactions` builds the read as `old[8]` and then the whole
16-element write
message. So a read is `output ++ input`, not `input ++ output`. `lean_diff.rs` matches
interactions as multisets of fingerprints over the value vector, so a model that appended the
output would be a different entry and the differential would fail; this is the same hazard
`Buses/Keccak.lean` records for the state's transpose.

## Direction

`register_residual.rs` sends both with `BusInteraction::receiver`, which is the prover's
logUp convention for the side that *answers*, and the model's push. `register.toml` and
`memw_r.toml` spell the same thing as a negative multiplicity. See `Buses/Branch.lean`.

## Guarantees

`True`, as on `REG` and `KECCAK`. There is no table behind this bus: what a reader gets back
is whatever the residual row carries in its `OLD` columns, and what ties that to the register's
actual previous value is the `REG` token chain, one row at a time, not anything this channel
could state. Writing memory semantics in here would claim of the message something no chip
proves.

## Which spec this is

`memw_r.toml` and `memw_w.toml` exist **only** in `zf/spec-update` at `402ad9389` (PR #1049).
The vendored copy and `spec/main` at `eb00ee1f1` both carry `memw.toml`, `memw_aligned.toml`
and `memw_register.toml`, of an architecture the prover no longer has. Here that PR is not the
newest revision but the only one, as with `register.toml`; see `Tables/Register.lean`.
-/

namespace LambdaVM.Memw

/-- The 16-element request, in wire order (`register_residual.rs`'s `bus_interactions`): a flag saying the
address is a register, the address as a `DWordWL`, the eight words of the value -- a register
fills only the first two -- the timestamp, and the three width flags, of which `write2` is the
one a register sets. -/
structure Req (F : Type) where
  isRegister : F
  address : DWordWL F
  value : fields 8 F
  timestamp : DWordWL F
  write2 : F
  write4 : F
  write8 : F
deriving ProvableStruct

/-- A read: the eight words that were there, **then** the request. See the header. -/
structure ReadMsg (F : Type) where
  old : fields 8 F
  req : Req F
deriving ProvableStruct

/-- Nothing; see the header. -/
def Guarantees {M : Type → Type} (_m : M (F p)) : Prop := True

def readChannel : Channel (F p) ReadMsg where
  name := "MEMW"
  Guarantees m _ := Guarantees m

def writeChannel : Channel (F p) Req where
  name := "MEMW"
  Guarantees m _ := Guarantees m

/-- Both spellings are `counted`: the multiplicity is a column (`MU_READ`, `MU_WRITE`), a bit
by the chip's own constraints, so `pushIf` would do -- but a bus is spelled once, for the
reason `Buses/Branch.lean` gives. -/
abbrev readChannelC : RawChannel (F p) := readChannel.counted muMax

abbrev writeChannelC : RawChannel (F p) := writeChannel.counted muMax

end LambdaVM.Memw
