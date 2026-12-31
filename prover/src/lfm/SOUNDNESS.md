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

The **main** (witness) columns carry values only. One exception: at a
witness-count level (§8) the `LfmMem` send counts, though committed with the
prefix, are the prover's and no longer pinned.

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
| **(M) mult-equality**: `mult(a)` = number of emitted reads of `a` | admission validator; not at a witness-count level (§8), where balance forces the count |
| **bounded multiplicities**: every committed multiplicity in range | admission validator (check 9, `MultOutOfRange`); not for the send counts of a witness-count level (§8) |
| **(S) selector one-hot-ness** | admission validator |
| **(P) padding rows all-zero** (mult = 0, is_real = 0) | admission validator; at a witness-count level padding counts are free and (Z) makes them harmless (§8) |
| **(Z) the sink** (witness-count levels only): no instruction writes or reads address 0 | leaf builder; the verifier's checks of §8 (with a release key, the stored bodies' and the schedule's; without one, the validator and `pieces::Joiner::require_sink`) |
| **(U′) one send slot an address** (witness-count levels only) | compiler row layout and one writer an address (§8); `validator::check_witness_mult` on every program a side builds |
| `LFM_LANES` mode gates (witness-count levels only) | AIR constraints (`chips::lanes::LanesConstraints`) |
| arena discipline (§5) | emitter review |

Bounded multiplicities are load-bearing: balance is a field identity, so a send
gated by `p − 1` subtracts a token. For a program the verifier derives with its
own `compile`, (M) implies the bound; the validator checks it on the committed
columns directly. `validator.rs`'s header names the premises it leans on most:
uniqueness, acyclicity and bounded multiplicities.

At a witness-count level (§8) the send counts are the prover's: (M) and
check 9 do not apply to them, and §8's premises (Z) and (U′) take their place.

The validator runs in release builds on every program a prover proves and every
program a verifier derives (`compile` itself does not validate). It is complete
for what the builder and compiler produce, not for an arbitrary hand-built
`LfmProgram`.

## 3. The claim

This section covers a level whose send counts are program text. At a
witness-count level `mult(a)` is a committed witness value and §8 gives the
argument.

> **Theorem.** Assume (U), (A), (M), (S), (P) hold for the program and (B)
> holds for the proof. Then in any accepted execution, every read of address
> `a` observes the unique value written at `a`.

**Argument.** By (U) each address has at most one producing instruction, so
"the write at `a`" is well-defined; let `W(a) = (a, w0..w3)` be its token, sent
with multiplicity `mult(a)` (preprocessed: the prover cannot vary it; at a
witness-count level it can, §8). By (M),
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
7. At a witness-count level (§8): does (Z) hold, i.e. does no instruction
   write address 0, and does the verifier's join refuse a front that writes
   it (`Joiner::require_sink`)?
8. At a witness-count level (§8): does (U′) hold, i.e. does every nonzero
   address sit in at most one send slot that can carry a count, padding rows
   and absent slots included, with `LFM_LANES`' slots gated to their mode's
   rows? Does every new chip or instruction keep its send address columns
   apart from its receive address columns, or gate them as the lanes chip
   does (`witness_mult_tests`)?

## 7. Production WHIR security

**128-bit target.**

**Design B's release formats** (one card at compression 4, two-card design W
at compression 3): each WHIR opening chain targets 128 bits; summed over all
opening chains and all other soundness terms of a whole proof, using proven
bounds only (Johnson radius, DKT26 Theorem 4.4), the 324 proofs we counted give
a median of 124.8 bits on one card and 124.5 on two cards, and the lowest gives
123.6 (under BCHKS25 Theorem 4.6 as printed: 118.1, 118.0 and 116.8); the
collision resistance of BLAKE3 is assumed and not part of the sum.

**How the sum moves with the size of the proof.** The target, the size of a chain (at most 4 polynomials of 2^27 values) and its query counts do not depend on the block. The number of chains M does: one for each group of the base and one more, plus the chains of the levels above, which the tier entry fixes (342 at the largest entry). A chain adds about 2^-129.3 with DKT26 Theorem 4.4, where the query term is the largest, and 2^-122.4 with BCHKS25 Theorem 4.6 as printed, where the fold term is. So the sum is about 129.3 - log2 M bits (122.4 - log2 M). The 324 counted proofs have 5 to 52 chains, so the lowest figure above is theirs and not a floor. Over 2,224 mainnet blocks planned under the VM's tier files (statements counted, not proved again) the median is 124.9 bits and the lowest 122.3, at 130 chains (118.0 and 115.4). At the largest entry with the largest base of a statement our prover makes, M = 1,367: 118.9 bits (112.0). The format allows more chains: a group of one table alone may open several. The largest proof made so far has a level 1 of about 306 million rows and about 980 chains, 119.4 bits (112.5), a figure derived from its plan and not counted on the file. No proof has been made above that size.

**The general format** (a build without design B): the weakest round has 129.06 bits under
[BCHKS25 Theorem 4.6](https://www.math.toronto.edu/swastik/rs-proximity-gaps-2025.pdf#page=28)
(mutual correlated agreement up to the Johnson radius), whose bound is proven
in [DKT26 Theorem 5.12](https://eprint.iacr.org/2026/2056) and machine-checked
in [ArkLib](https://github.com/Verified-zkEVM/ArkLib). Summing all errors in
the default published block proof gives about 123 bits (general format, not
recounted for this release). BLAKE3's 256-bit output
caps the claim at 128 bits.

## 8. Witness multiplicities

**The lever.** `WlfmLevers::witness_mult` (`wlfm.rs`) makes every `LfmMem`
send count of a level's program a committed witness value instead of program
text. Under the digested binding the prefix columns are already committed with
the main trace before `(z, α)`; the lever leaves the send counts out of the
columns digest (`wlfm::digested_columns`, one rule for the host's
`digest_of_values` and the parent's in-guest absorb in `wlfm_leg.rs`), so the
host's evaluation no longer pins them. Addresses, selectors, modes and
`is_real` stay pinned.

Where it is on (`levels::level1_witness_mult`), a verifier constant that no
proof field feeds, for the BLAKE3 suite and for design B's 160-bit build
(`blake2b-320` with `canon-tiers`, `levels::SEC160_WITNESS_MULT`, whose
`B2L_HEAD` send slots the validator counts as `B3L_HEAD`'s);
`LEVEL1_WITNESS_MULT` is false under `blake2b-256` and in the 160-bit build
without `canon-tiers`:

- **With a release key** (feature `designb-v3`: the verifier holds a
  pinned file of level-1 bodies and a pinned file of the levels above): level 1
  alone, which on two cards is each range's leaf. Every level above it is a
  closing level (`ChainKind::TierClosing`): its instruction columns, send
  counts included, are in prepared stacks whose roots come from the pinned
  file, so its counts are program text and §2's rule covers them. Those
  programs pass the validator when the file is made
  (`levels::build_level_admitting`), not for each block.
  The pins are checked in two ways: the ROM is pinned before it is parsed
  (`pin_then_parse`); the other release files (operator-named local files)
  are parsed first, then refused before any use if their digest is not the
  one the key pins.
- **Without one**: every level of the ordinary (statement-bound) chain whose
  columns the verifier evaluates (`WlfmPrep` `Evaluated`, `Digested` or
  `EvaluatedBound`): level 1, the upper levels, the cluster join and the last
  level.

Every builder of a level under the lever reserves the sink (the leaf, and
without a release key the legs in `wlfm_leg.rs` and the cluster join). Off on
the unbound chain (`ChainKind::Unbound`, tests).

**The free-column mask.** The verifier takes the free columns from its own
AIR, never from the proof: `wlfm::witness_mult_columns(interactions, count)` is
every prefix column that is the whole multiplicity (`Multiplicity::Column`) of
an `LfmMem` send, refused if any other interaction reads it.
`TableStatement::free` / `check_preprocessed` (stark) refuse a list that is not
ascending or lies outside the prefix. So no address, gate or value column can
be freed.

**Premises.** (U), (A), (S) as in §2, and:

- **(Z) the sink.** No instruction writes address 0 and none reads it. The
  leaf builder reserves it (`LfmBuilder::with_witness_mult`, taken by
  `whir_block`'s leaf builder for every leaf while
  `level1_witness_mult_on()`, a superset of where the lever is on). An
  instruction's unused operand also holds 0: its receive gate is 0, so it is
  no read.
- **(U′) one send slot an address.** Over every row of every group, padding
  included, each nonzero address sits in at most one send slot that can carry
  a count. It follows from (U) and the compiler's row layout
  (`compiler::emit_rows_into`): each write lands in one send address column of
  one row; absent slots (no reversed digest, a decomposition with no halves, a
  cap table's rows after its first) and padding rows hold 0.
  `witness_mult_tests` guards that layout for every `Instr` variant, reading
  the send and receive address columns from the AIR, and checks the
  validator's slot list against the AIR.
- **The lanes gates.** `LFM_LANES` is the one chip whose address column is a
  send on some rows and a receive on others: `WORD_ADDR` is a Pack row's write
  and an Unpack row's read, `LANE_ADDR_i` the reverse. Under the lever it takes
  `WORD_MULT·(1 − MODE_PACK) = 0` and `LANE_MULT_i·(1 − MODE_UNPACK) = 0`
  (`chips::lanes::LanesConstraints`, degree 2), so its slots carry a count only
  on their mode's rows and none on padding. Without them an Unpack row that
  also sent `(WORD_ADDR, V)` once would cancel its own read for any `V`
  (`witness_mult_prove_tests`: refused with the gates, accepted with them
  dropped). Every other chip keeps separate send and receive address columns;
  two columns of one row holding one address would be a read at or above the
  row's own write, which (A) refuses.

**Who checks the premises with a release key.** The verifier builds no level-1
program, so neither `validator::check_witness_mult` nor the fold over the
program's pieces runs on its side. It takes level 1 as a list of leaves, each a
stored body (a template of columns) and the words that place it: its write
base, the addresses it reads outside itself, its per-block values. (U), (A),
(Z) and (U′) are split in two.

- *Inside a body, when the file of bodies is made*
  (`designb_host::check_body_premises`, run on the instructions each body is
  compiled from): no address is written twice, address 0 is neither written nor
  read, and a read of one of the body's own cells comes after its write. What
  a body reads by a fixed address is a release constant; everything else it
  reads from outside is a word of its leaf. The rows are the compiler's, so
  (U′) holds inside the body by the layout above. The file (`DBROM005`)
  starts with an index: per body its id, length and digest in the key suite
  (BLAKE3, 32 bytes; BLAKE2b-320, 40 bytes, under `blake2b-320`, whose magic
  states that width). The verifier key pins the index digest (over a domain
  string, the index and the format constants: the canonical tier rule and the
  release constant list), and the verifier hashes the index against that pin
  before it parses anything (`verify::index_pin`). It then requires the bodies to tile the file, holds
  each body to its index digest and checks it on its own: lengths, cells =
  rows x width, word bounds, canonical constants, and the body stored under
  its own template id (`verify::parse_rom`). The release writer checks the
  positional order and the digest over all bodies before it writes the file.
- *Between leaves, for every proof, before any column is evaluated*
  (`verify::check_premises`): no leaf writes address 0; the leaves' write
  extents, in program order, go upwards without overlap, so two leaves never
  write one address; every outside read starts above 0 and lies inside what the
  leaves before it wrote. The walk derives the body of every leaf it emits. One
  that a file holds is compared with it in full; one that no file holds is the
  derived body itself (`sched2::local_bodies`), under the empty ROM and any
  other alike. For an emitted leaf a ROM is a second copy to compare with, not
  a source. A body that a stored group names is not emitted there and is never
  taken from the walk.
  A package made over a ROM shared by programs has a second file, of the bodies
  the program's own runs need and that ROM lacks. The program key pins it, and
  it is read by the same rules, its pin first
  (`verify::with_own_bodies`); a template both files hold is refused. A leaf the
  walk emits is compared in full with the body held for it, from either file. A
  template that a macro or bundle record names is not emitted, so its body is
  the shared ROM's or the proof is
  refused (`sched2::local_bodies`); a stored template with a leaf in the
  program's own file is not loaded, and its calls run their body.
- *Records shared by programs.* The keys of a K / C record and of a release
  macro state the layout of level 1's constants: every address, the value of
  each of the VM's own words, and a program's prepared root by its address
  alone (`sched2::prologue_digest_of`, `sched2::release_rel`). No admitted K / C
  body reads a root (`kc_shape::kc_admit`), a request with no decided row inside
  one is an error, and a macro is used only where its structural digest is that
  of the group's own run. A bundle, whose records are replayed with nothing
  emitted, is still refused under another program than the one it was made for.
- *Stored groups of leaves* (the keccak and CPU group records, and the stored
  templates of repeated calls) are checked by the same two rules, the first
  once per record and the second at each use
  (`sched2::units::check_premises_v2`): a record's own writes tile and its own
  reads follow their writes; at each use its first write starts past every
  write before it, and each address it reads outside itself is nonzero and
  already written. A template is checked when the bundle is loaded
  (`sched2::stamp::load`): it may read only its arguments and the release
  addresses its body names.
- *Records of the K / C bundle* (section (c)): the verifier writes a K or C
  group's structural key from its own plan and takes the record stored under
  the key's digest; the record gives the group's literal constants. The key
  names its buses, its tables' constraint DAGs, their fixed rows and the
  release prologue by digest too. All of these are the key suite's digests
  (BLAKE3, 32 bytes; BLAKE2b-320, 40 bytes, under `blake2b-320`), so taking
  another group's record needs a collision in that hash.
- *Release macros* (the stored K, C and E group records): a group finds its
  macro by a text key, two parts of which are short hashes, and takes it only
  when the structural stream digest of the group's emission (`capture_fits`), or
  of its K / C bundle record, is the macro's. That digest is the key suite's
  too. The bodies a macro names are held to the block's own emission when the
  release is made, not in a verify: the release gate runs every walk against
  its full emission, and fails unless some proof took each K / C record of the
  bundle and each stamped template with leaves.
- *Closed items of a K / C record* (layout v3's items, each a run of leaves
  repeated with an affine step) are the period search's result over the
  record's leaves (`sched2::kcclose::close`). The K / C bundle ships them
  (section (e)); the verifier takes them only from the bundle its key pins and
  holds each record's items to the record before use: they expand to the
  record's leaves, leaf for leaf, modulo 2^64 (`kcclose::check`), and every
  repeat of every item stays in the integers, payload + (n - 1) x step in
  [0, 2^64) computed in i128 (`kcclose::exact`), so each repeat is the
  record's leaf exactly. A closing is not unique; another valid one changes
  only the layout (an honest proof is then refused), and the release check
  requires the shipped items to equal a fresh search.

So a read of address 0 is refused at one of two places. A 0 fixed inside a body
is refused where the body is derived, by whoever makes the file of bodies and by
the verifier for each leaf it emits. A body that only a record names was derived
when the file was made, and only then: the columns hold the 0 as a constant,
which no later check looks at. A 0 that reaches a leaf through a
word (a leaf's own words, a stored group's arguments, a template's ports, a
range leaf's words on two cards) is refused for every proof, by the checks
between leaves.

The verifier then evaluates the columns these leaves lay out at the proof's
points and compares their digest, which leaves the send counts out. The prover
still runs `check_witness_mult` on the program it compiles. Two cards run the
same checks on each range's leaf (`cluster_levels::range_leaf_from_keyed`).

**Who checks them without one.** Every derived program the lever is on for
passes `validator::check_witness_mult`, reached from
`wlfm::prepare_wlfm_built`, on the prover's program and on the program the
verifier derives, before its build is used. The verifier's join also refuses a
front that writes the sink (`pieces::Joiner::require_sink`, checked in
`Joiner::finish`), and the fold over the pieces refuses a read of an unwritten
cell. The lever and the sink are decided by separate conditions: a level-1
program built without the sink (a hand-built test program, say) fails closed
(`SinkWritten`). Check 2 (every read has a writer) and that refusal leave no
receive at 0.

**Claim.** Assume (U), (A), (S), (Z), (U′), the lanes gates and (B). Then every
read of `a` observes `W(a)`, and the send count at each nonzero address equals
its number of reads mod `p`.

**Argument.** LogUp (Haböck 2022, ePrint 2022/1530, the multiplicity form)
gives, except with its error over `(z, α)`, for every distinct token `t`:
`Σ (counts of the slots sending t) − #(receives of t) = 0` in `F_p`. Tokens
carry the address. Fix a read address `a ≠ 0`. By (U′) exactly one slot can
send at `a`, its writer's, and that row's token value is forced by its chip's
AIR from its inputs: constants are preprocessed; ALU, select, mux,
decomposition and lanes rows by their constraints; a cap read through
`CapLookup`; a compression through its round and XOR tables; a hint is free by
design (§5) and every reader sees the one hinted word. So the only token sent
at `a` is `W(a)`. A receive `(a, v)` with `v ≠ W(a)` has net coefficient
`−k_v`, where `k_v` is the number of reads of `a` that see `v`; no send carries
`(a, v)`, so `k_v ≡ 0 mod p`. Receives are program rows, so `k_v` is at most
the program's receive count, below `2^40` and far below `p ≈ 2^64`: `k_v = 0`,
and every read sees `W(a)`. Then the count at `a` is `#reads(a) mod p`: forced,
with no range check. An unread nonzero address has no receives, so its count is
0. At address 0, (Z) leaves no receive (padding receive gates are pinned to 0),
so whatever padding rows and absent slots send at 0 cancels among itself and
touches no other address. A read of 0 would break this: padding rows can send
any value there, so the prover would choose the value read.

Why §2's bounded-multiplicity rule is not needed for these sends: it stops a
send of count `p − 1` from subtracting a token that a second sender re-adds.
Here no second slot at `a` exists, so a negative count on `W(a)` cannot be
offset. That is why (U′) must cover padding rows and absent slots, which were
harmless before only because their counts were pinned to 0.

**Error terms.** The counts are base-field columns bound before `(z, α)` (§1).
The LogUp term is of the same order as without the lever, and the lanes gates
add five degree-2 zerocheck terms; both are over the challenge extension (the
cubic, and the quartic in the 160-bit build, `ext4`) and negligible. §7's total
is unchanged.

**`B2L_HEAD`** (the BLAKE2b suites' compression): in design B's 160-bit build
(`blake2b-320` with `canon-tiers`) the lever is on, and `check_witness_mult`
counts `B2L_HEAD`'s send slots as `B3L_HEAD`'s (the validator's own rule, as
above). Under `blake2b-256`, and under `blake2b-320` without `canon-tiers`,
the lever is off (`LEVEL1_WITNESS_MULT` is false) and the send counts stay
program text.
