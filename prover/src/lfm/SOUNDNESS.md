# LFM write-once memory: the soundness argument

What a proof of an LFM program shows, what it rests on, and what each part
must get right. Proof-system details (the block's WHIR chains, the batched
argue, the levels) live in the module docs (`wlfm.rs`, `whir_block.rs`,
`levels.rs`).

## 1. Setting

An LFM **program** is a set of *instruction column groups*: per chip, columns
holding addresses, opcode selectors and multiplicities. They are
**preprocessed**: the verifier derives them from the program, never from a
proof. What binds a proof to them (`wlfm.rs` module doc):

- each table's preprocessed prefix count comes from the AIR;
- the prefixes are settled by a prepared stack whose roots the verifier
  derives (`WlfmPrep::Stacked`: the plan passes `check_coverage`, every prefix
  settled exactly once), or by EVALUATION (`Evaluated`, `EvaluatedBound`,
  `Digested`: the plan passes `check_evaluated`): the host evaluates its own
  derived columns at each table's reduced point and compares them with the
  proof's claims;
- `wlfm_program_id` folds the prepared roots and the chain format. Under the
  digested and bound bindings it names a statement and a shape, not a program:
  there the host's evaluation of its own columns is the pin.

The **main** (witness) columns carry values only.

Memory is not a table. A cell is a word `(v0..v3)` at an address `a`; the
producing instruction's chip **sends** the token `(a, v0, v1, v2, v3)` on the
`LfmMem` bus with multiplicity `mult(a)`, a preprocessed column, and each
consuming instruction's chip **receives** the same token once, gated by its
preprocessed `is_real` / selector columns. The proof's LogUp argument enforces,
per bus, with soundness error `O(D/|E|)` over its challenges (`E` the cubic
extension, `D` the interaction count):

> **(B) Balance.** The multiset of sent tokens with multiplicity equals the
> multiset of received tokens with multiplicity.

(B) holds only if every main column is bound before the LogUp challenges are
drawn: each group's roots, then its commit-time out-of-domain point and every
carried polynomial's answer there are absorbed before `(z, α)`
(`whir_block.rs` header, item 2; `WlfmProof::commit_ood`). Otherwise a prover
could pick each table's codeword after seeing the challenges.

## 2. What is vouched, and by whom

| obligation | enforced by |
|---|---|
| per-op algebra (`out = a·b + c`, …), bit booleanity, selector sum-boolean | AIR constraints |
| token balance (B) | LogUp, in the proof |
| **(U) uniqueness**: no address written twice | admission validator (`validator.rs`) |
| **(A) acyclicity**: operand address < destination address | admission validator |
| **(M) mult-equality**: `mult(a)` = number of emitted reads of `a` | admission validator |
| **bounded multiplicities**: every committed multiplicity in range | admission validator (check 9, `MultOutOfRange`) |
| **(S) selector one-hot-ness** | admission validator |
| **(P) padding rows all-zero** (mult = 0, is_real = 0) | admission validator |
| arena discipline (§5) | emitter review |

Bounded multiplicities are load-bearing: balance is a field identity, so a send
gated by `p − 1` subtracts a token. For a program the verifier derives with its
own `compile`, (M) implies the bound; the validator checks it on the committed
columns directly. `validator.rs`'s header names the premises it leans on most:
uniqueness, acyclicity and bounded multiplicities.

The validator runs in release builds on every program a prover proves and every
program a verifier derives (`compile` itself does not validate). It is complete
for what the builder and compiler produce, not for an arbitrary hand-built
`LfmProgram`.

## 3. The claim

> **Theorem.** Assume (U), (A), (M), (S), (P) hold for the program and (B)
> holds for the proof. Then in any accepted execution, every read of address
> `a` observes the unique value written at `a`.

**Argument.** By (U) each address has at most one producing instruction, so
"the write at `a`" is well-defined; let `W(a) = (a, w0..w3)` be its token, sent
with multiplicity `mult(a)` (preprocessed: the prover cannot vary it). By (M),
`mult(a)` equals the number of program reads of `a`. By (P), padding rows
contribute no tokens.

Consider (B) on `LfmMem`. Every receive token comes from a real instruction row
whose address operand columns are preprocessed, so the addresses and counts of
all receives are program text; only the value lanes are witness. Fix an address
`a`. The sends at `a` are exactly `mult(a)` copies of `W(a)`; the receives at
`a` are exactly the program's `mult(a)` reads of `a`, each carrying the value
lanes the reading row exhibits. Balance of the full multiset forces the
sub-multisets at each address to match (tokens include the address, and the
fingerprint separates distinct tuples except with the LogUp error), so each
receive token equals `W(a)`: every read observes the written value.

Two degenerate cases are closed by the remaining premises. If a value could
feed its own producing row (`a := f(a)`), the send and receive would cancel
within the row for any value. (A) excludes this: every operand address is
strictly below its destination, so the dataflow is a DAG, and induction over
addresses grounds every value in constants, hints or hash outputs. If
selectors were not one-hot, one row could emit tokens under two op semantics at
once; (S) excludes it beyond the in-AIR sum-boolean.

## 4. What the AIR must still get right (per-chip obligations)

The argument reduces chip soundness to: *each chip's constraints must force the
value lanes of every token it sends to be the correct function of the value
lanes of the tokens it receives, on every row where its preprocessed
multiplicities are nonzero.* Concretely: base ops constrain lane 0 and send
`(a, out, 0, 0, 0)` with constant-zero high lanes (a base cell cannot smuggle
extension lanes); ext ops likewise pin lane 3 to zero; `MulBase` constrains the
shared B-columns to zero on its rows so the received token matches a base
writer's; `BitDec`'s canonicity gadget forces the 64 bit columns to recompose
to the canonical representative (without it, bits summing to `v + p` would also
"be" `v`).

Division is reversed multiplication (`B·OUT = A`): for `B ≠ 0` it gives the one
quotient, `x / 0` with `x ≠ 0` has no proof, and `0 / 0` leaves the quotient
free. No emitter reads a quotient that can be `0/0`: a read quotient has a
nonzero numerator (`1/q`, unprovable at `q = 0`, `whir_block::emit_share`) or a
divisor nonzero by construction; the `0/0` forms (`assert_eq`) discard their
quotient (a nonzero difference divided by zero has no proof).

## 5. Arenas

`Hint` rows send unconstrained words into memory. The **arena rule** restores
soundness at the program level: every arena-sourced value must be absorbed into
the transcript before any challenge it could steer, hashed into an
authenticated node, or asserted equal to a computed value. Challenges are never
hinted: the machine computes them from the absorbed bytes with its own hash
rows (`whir_transcript.rs`, `transcript_replay.rs`). This is an emitter-review
obligation; the theorem above only guarantees that reads see what was hinted.

**Zero rejection is completeness, not soundness.** The host sampler loops on a
candidate at or above `p`; a straight-line program cannot. The emitted
schedule takes two candidates a coordinate and is unprovable when both miss,
so a transcript that would have rejected yields no proof rather than a wrong
one. `reject_probability_per_proof` in `transcript_replay.rs` is the
one-candidate union bound: a loose upper bound for this schedule.

## 6. Reviewer checklist (reject if any fails)

1. Does every chip keep the one sign convention (writes = senders
   `Column(mult)`, reads = receivers `Column(is_real)`, no `Negated` forms)?
2. Are all address / selector / mult columns in the preprocessed group of every
   chip (no witness-supplied addressing anywhere)?
3. Does the BitDec canonicity constraint cover the full 64-bit range for
   `p = 2^64 − 2^32 + 1` (top 32 bits all ones ⇒ bottom 32 bits zero)?
4. Does every program that reaches a proof pass the admission validator, and is
   every table's preprocessed prefix settled by a verifier-derived root or by
   the host's evaluation of its own columns (§1)?
5. Is every hinted word absorbed, hashed or asserted before it can steer a
   challenge (§5)?
6. Is every group's main trace bound before `(z, α)`: its roots, then its
   commit-time point and answers absorbed first (§1)?

## 7. Production WHIR security

**128-bit target.** The weakest round has 129.06 bits under
[BCHKS25 Theorem 4.6](https://www.math.toronto.edu/swastik/rs-proximity-gaps-2025.pdf#page=28)
(mutual correlated agreement up to the Johnson radius), whose bound is proven
in [DKT26 Theorem 5.12](https://eprint.iacr.org/2026/2056) and machine-checked
in [ArkLib](https://github.com/Verified-zkEVM/ArkLib). Summing all errors in
the compression profile 1 block proof gives about 123 bits. BLAKE3's 256-bit output
caps the claim at 128 bits.
