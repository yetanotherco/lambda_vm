#import "/book.typ": book-page
#show: book-page("recursive_verifier.typ")

The verifier program fixes which groups, table shapes, public inputs and
prepared roots it will check. An arena supplies the child proof's roots,
field messages and authentication paths in that order of use. Its lengths
follow from the plan derived from the block statement and the trusted ELF.
#footnote[`prover/src/lfm/whir_block.rs:12–39, 2449–2497, 3474–3482`]

= Replaying Fiat–Shamir

The LFM program absorbs the statement's bytes in order. Extension values
use three canonical field coordinates, each eight bytes big-endian. BLAKE3
roots use two words of four little-endian 32-bit lanes. Runtime appends
can straddle a four-byte boundary. A state digest hashes the current segment
without advancing it. A squeeze hashes the segment, reverses the 32 digest
bytes and starts a new segment containing those bytes.
#footnote[`prover/src/lfm/whir_transcript.rs:57–108, 119–126`,
`prover/src/lfm/transcript_replay.rs:159–179, 195–239`]

For each base coordinate the program consumes two 64-bit candidates, using
the first below $p=2^64-2^32+1$. When both miss, the straight-line program
has no satisfying execution for that transcript. It samples an extension
element in coordinate order 0, 1, 2. A power-of-two query range uses the low
bits of one raw candidate. For grinding factor $g>0$, the program hashes the fixed grinding prefix,
state digest and one-byte $g$. It hashes that result with the eight-byte
big-endian nonce and requires the first $g$ digest bits to be zero. It then
absorbs the nonce.
Zero grinding bits consume no nonce and leave the transcript alone.
#footnote[`prover/src/lfm/transcript_replay.rs:253–272, 294–327`,
`prover/src/lfm/whir_transcript.rs:80–109, 164–167, 283–297`, `prover/src/lfm/epoch.rs:12, 115–125, 143–178`]

= Verifying a group

+ *Common transcript.* Each leaf absorbs the same block statement, every
  carried root, the derived prepared roots, and every carried polynomial's
  commitment-time out-of-domain answer. It then draws the extension
  challenges $z,alpha,beta$ and records the state digest. This order binds
  the answers before the lookup challenges. #footnote[`prover/src/lfm/whir_block.rs:2449–2526`]
+ *Group fork.* A leaf checks each assigned group on a copy of the common
  transcript with the group index appended as a little-endian `u64`. If the
  group has local lookups, it checks them on the group's commitment-time
  transcript. After the roots and answers, it absorbs the local label and
  table digests, draws local lookup challenges and checks the local sum
  equals zero. It binds the resulting state to the group fork. The batched
  argument uses the derived table shapes and preprocessing routes, a GKR
  ladder per bin, and a shared constraint sumcheck. It produces fractions
  for the global lookup sum and column evaluations at reduced points.
  #footnote[`prover/src/lfm/whir_block.rs:2630–2680, 2799–2816, 3085–3092, 3141–3190, 3220–3259, 3392–3405`,
  `prover/src/lfm/whir_batch.rs:1–4`]
+ *Opening.* The leaf derives the group's commit-time point from its prefix
  and roots, checks that it is outside the domain, and uses the original
  answer cells in the stacked opening. For each prepared stack it checks the
  prefix evaluations at the corresponding tables' points against roots
  supplied as program constants. #footnote[`prover/src/lfm/whir_block.rs:2580–2627, 3268–3281, 3299–3350, 3353–3403`]

= WHIR chain

After the scheduled folding grind, each degree-two sumcheck step absorbs
$g(1)$ and $g(2)$, reconstructs $g(0)="claim"-g(1)$, and evaluates that
quadratic at the drawn challenge to get the next claim. A successor round absorbs the new
commitment and draws $z_0$. The program repeatedly squares $z_0$ to form its
point and inverts $z_0^(2^d)-1$ for a successor domain of size $2^d$.
It absorbs the claimed answer $y_0$, performs the scheduled out-of-domain
grind, samples $gamma$, and adds $gamma y_0$ to the claim before the query
grind. #footnote[`prover/src/lfm/whir_chain.rs:991–1026, 1091–1139, 1530–1570`, `prover/src/lfm/whir_poly.rs:147–195`]

At a sampled index the program hashes the opened values and authenticates the
leaf against the root or its authenticated Merkle cap. It folds opposite
points $a,c$ at $x,-x$ into
$(a+c)/2 + alpha (a-c)/(2x)$. In the round form, each folded query becomes
a claim on the successor at the powers of its folded-domain point. A fresh
challenge weights those claims by its successive powers. The terminal
scalar round compares the folded blocks directly with the absorbed final
value. #footnote[`prover/src/lfm/whir_open.rs:201–238, 258–280, 306–349`,
`prover/src/lfm/whir_fold.rs:48–74`, `prover/src/lfm/whir_chain.rs:1141–1197, 1651–1674, 1764–1795`]

The final weight includes the initial weight, the out-of-domain equality
weights and the successor-query weights. The verifier checks
$"final" = "claim" dot "weight"^(-1)$ with an explicit inverse, so a zero
weight fails. With a final polynomial, the verifier absorbs all its Boolean
hypercube values, checks the queried folds against its encoding and
evaluates it at the remaining sumcheck challenges.
#footnote[`prover/src/lfm/whir_chain.rs:1052–1085, 1200–1221, 1237–1274, 1584–1588`]

= Closing the lookup argument

For each global fraction $(p,q)$ the leaf computes $p dot q^(-1)$ using
$q dot q^(-1)=1$. Leaf zero subtracts the expected `Commit` contribution
of the statement's output, indexed from zero. A closed leaf checks that
the resulting sum vanishes. A range leaf publishes its share for the join.
The block identifier is Keccak-256 of the encoded statement, which includes
the guest ELF digest and the format tag. The common published words are
that identifier, the common transcript
state and the output packed into little-endian 32-bit halves with a
zero-padded last half. #footnote[`prover/src/lfm/whir_block.rs:72–83, 607–611, 824, 1623–1637, 3428–3469`, `prover/src/statement.rs:45–49`]
