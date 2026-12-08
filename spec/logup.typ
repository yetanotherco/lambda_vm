#import "/book.typ": book-page
#show: book-page("logup")

Every table describes its interactions as sends and receives on named buses.
The block proves that their signed multiplicities balance, with one public
counterparty for output bytes. A table can contribute to several buses.
The verifier compresses bus IDs and tuple elements into the same field, so
one global equality covers all global buses.#footnote[`crypto/stark/src/multilinear_logup.rs:19`,
`crypto/stark/src/multilinear_logup.rs:113`, `crypto/stark/src/multilinear_block.rs:7787`,
`prover/src/block_whir/verifier.rs:545`, `crypto/stark/src/multilinear_block.rs:7651`]

= From a row to a fraction

For an interaction on bus $b$, let $v_1,dots,v_l$ be its field elements in
declared order *after packing*. A packed value may expand to several
elements. A linear value contributes one affine combination of columns and
constants. For example, `Word2L` takes two limbs to $c_0+2^16 c_1$.
Let $m$ be the AIR's multiplicity evaluated on this row. Its numerator $N$
is $m$ for a send and $-m$ for a receive. Its denominator is
$ D = z - (b + sum_(j=1)^l alpha^j v_j). $
Both expressions are affine in the row. The verifier recovers their
constants at the zero row and their coefficients by evaluating on basis
rows. The proof opens the trace columns used by these expressions.#footnote[`crypto/stark/src/lookup.rs:545`,
`crypto/stark/src/multilinear_logup.rs:19`, `crypto/stark/src/multilinear_logup.rs:55`,
`crypto/stark/src/multilinear_logup.rs:102`, `crypto/stark/src/multilinear_block.rs:7808`]

A tree leaf holds $(N,D)$ with interaction-slot bits first and row bits last.
Unused slots hold $(0,1)$. Combine two children by fraction addition,
$ (N_0,D_0), (N_1,D_1) mapsto (N_0 D_1 + N_1 D_0, D_0 D_1). $
Thus the root ratio is the sum of leaf fractions. Only the trace stack is
needed to settle the leaf expressions. For each global root the verifier
requires an invertible denominator and adds its ratio to the block total.
This total must equal the positive public Commit sum. A local total must
equal zero within its own group.#footnote[`crypto/multilinear/src/logup.rs:160`,
`crypto/multilinear/src/gkr.rs:46`, `crypto/stark/src/multilinear_table.rs:1306`,
`crypto/stark/src/multilinear_block.rs:7651`, `prover/src/block_whir/verifier.rs:547`,
`crypto/stark/src/multilinear_table/batched.rs:3618`]

= Fraction trees in lockstep

The verifier derives the trees from the ordered interactions in each
lookup class. For $m>=1$ interactions and $2^n$ rows, choose a chunk of
$2^b$ adjacent slots, with $c=ceil(m/2^b)$ chunks. Minimize
$c 2^(n+b)+(c-1)2^22$ over $0<=b<=ceil(log_2 m)$, taking the larger $b$
on a tie. Keep all chunks of a table together. Pack tables by decreasing
total input cells, table order breaking ties, into the first bin that fits
$2^26$ cells. A table at or above that size takes a bin of its own. Process
bins in creation order and tables within a bin in table order.#footnote[`crypto/multilinear/src/whir_chain.rs:491`,
`crypto/multilinear/src/whir_chain.rs:587`, `crypto/stark/src/multilinear_table/batched.rs:116`,
`crypto/stark/src/multilinear_table/batched.rs:194`]

For each bin absorb every root's numerator then denominator. Start at the
roots and descend together. At a step, number the active trees from zero and
draw $mu$. For tree $a$, multiply its numerator and denominator claims by
$mu^(2a)$ and $mu^(2a+1)$. The shared sumcheck equates their sum to the
same weighted combination of child folds, multiplied by the multilinear
equality polynomial at the current point. A tree leaves the batch as soon as
the verifier reaches its input layer.#footnote[`crypto/stark/src/multilinear_table/batched.rs:3294`,
`crypto/multilinear/src/gkr_lockstep.rs:209`, `crypto/multilinear/src/gkr_lockstep.rs:1973`,
`crypto/multilinear/src/gkr_lockstep.rs:1991`]

The default step folds four grandchildren in pairs and then folds the two
results. The verifier checks the degree-five relation at the sumcheck point
against the supplied grandchild values. It absorbs those values and draws
two independent coordinates to interpolate the next numerator and denominator.
A tree with one layer left uses one binary fold (degree three) and one new
coordinate. For multiple chunks of one table, draw fresh high coordinates
after the ladder. Interpolate the chunks' final claims there, including a
unit denominator for each missing chunk. This gives one input claim per
table and class.#footnote[`prover/src/block_whir/format.rs:621`, `crypto/multilinear/src/gkr_lockstep.rs:28`,
`crypto/multilinear/src/gkr_lockstep.rs:157`,
`crypto/multilinear/src/gkr_lockstep.rs:2010`, `crypto/stark/src/multilinear_table/batched.rs:682`,
`crypto/stark/src/multilinear_table/batched.rs:704`]

= Checking local lookups

LocalAreBytes (46) and LocalByteAlu (47) use the group's own challenges
$(z_g,alpha_g)$. The verifier separates interactions by bus ID. Each group
with a local sender ends in exactly one LOCAL_BYTES table, in the order of
the groups with senders. Its $2^16$ rows enumerate byte pairs and their AND
and XOR. A local receiver's tuple can read only fixed columns and constants.
Its multiplicity can read the witness. The verifier checks the local ladders
and sum, absorbs the local transcript state on the group fork, and carries
the resulting input claims into the same constraint sumcheck as the global
ones.#footnote[`prover/src/tables/types.rs:424`, `prover/src/tables/local_bytes.rs:19`,
`prover/src/block_whir/verifier.rs:294`, `prover/src/block_whir/verifier.rs:335`,
`crypto/stark/src/multilinear_table/batched.rs:1004`, `crypto/stark/src/multilinear_table/batched.rs:3610`,
`crypto/stark/src/multilinear_table/batched.rs:3646`, `crypto/stark/src/multilinear_block.rs:7724`]

= One constraint sumcheck per group

Write $e(a,x)=product_j ((1-a_j)(1-x_j)+a_j x_j)$ for multilinear
equality. Split a tree's final point into slot coordinates $s$ and row
coordinates $v$. Its numerator rule at row $x$ is
$e(v,x) sum_i e(s,i) N_i(x)$, with $i$ written in binary. The denominator
rule uses $D_i(x)$ and includes the unused slots. Summing these rules over
Boolean rows must give the GKR input numerator and denominator. The AIR
rule has claimed sum zero. It weights constraint $j$ by $beta^j$ and the
row by equality to a fresh point $xi$ restricted to the table's height.#footnote[`crypto/multilinear/src/eq.rs:1`,
`crypto/multilinear/src/logup.rs:615`, `crypto/multilinear/src/logup.rs:656`,
`crypto/stark/src/multilinear_air.rs:509`, `crypto/stark/src/multilinear_table/batched.rs:855`,
`crypto/stark/src/multilinear_table/batched.rs:3172`, `crypto/multilinear/src/zerocheck.rs:1`]

After drawing $xi$, absorb the input pairs in table order, all global claims
first, then all local claims. Draw $lambda$. Table $t$ gets weight
$lambda^(d t)$, where $d=3$ in a group with only global interactions and
$d=5$ in a local group. Within that table the AIR, global numerator and
global denominator have powers 0, 1 and 2 of $lambda$. The local numerator
and denominator have powers 3 and 4. Absent pairs contribute nothing.#footnote[`crypto/stark/src/multilinear_table/batched.rs:803`,
`crypto/stark/src/multilinear_table/batched.rs:954`, `crypto/stark/src/multilinear_table/batched.rs:3172`]

For a table with $n$ variables, multiply its rules by the product of the
extra variables up to the maximum height in the group. Only the all-ones
corner of these extra bits contributes to the Boolean sum. Each sumcheck
round of degree $D$ sends $g(1),dots,g(D)$. Recover $g(0)$ as the incoming
claim minus $g(1)$, absorb the sent evaluations, draw $r$ and interpolate
$g(r)$ as the next claim. At the end the verifier evaluates each table's rules
at the first $n$ coordinates and multiplies by the product of the remaining
coordinates. It checks the sum against the residual, absorbs the claimed
factor values, reduces shifted reads where present, and passes the resulting
column claims to the group's WHIR opening.#footnote[`crypto/multilinear/src/front_loaded.rs:3`,
`crypto/multilinear/src/sumcheck.rs:347`, `crypto/stark/src/multilinear_table/batched.rs:3194`,
`crypto/stark/src/multilinear_table/batched.rs:3223`, `crypto/stark/src/multilinear_table/batched.rs:3235`,
`crypto/stark/src/multilinear_block.rs:7787`]
