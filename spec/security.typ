#import "/book.typ": book-page
#show: book-page("security")

The production query target is *128 bits*. The bound for the weakest
individual round is *129.06 bits* under the printed mutual correlated
agreement bound of BCHKS25, Theorem 4.6. The reported sum of errors for the
default published block proof corresponds to *about 123 bits*. The 256-bit
hash output gives a 128-bit collision ceiling.#footnote[`prover/src/security_posture.rs:7`,
`crypto/multilinear/src/whir_round_form_tests.rs:745`, `crypto/multilinear/src/whir_round_form_tests.rs:814`,
`docs/cryptography/security.md:3`]

= Default block parameters

#table(columns: (auto, 1fr),
  table.header([*Quantity*], [*Value*]),
  [Fields], [Trace field $FF_p$, $p=2^64-2^32+1$. The cubic challenge
    field has basis $(1,u,u^2)$ with $u^3=2$ and size $p^3$.#footnote[`crypto/math/src/field/goldilocks.rs:59`,
    `crypto/math/src/field/extensions_goldilocks.rs:297`, `crypto/multilinear/src/whir_hash.rs:52`]],
  [Hash and tree], [Seven-round BLAKE3 compression, 32-byte digests, binary
    trees, coset-ordered round-zero leaves, one tree per run.#footnote[`crypto/multilinear/src/whir_hash.rs:9`,
    `prover/src/lfm/levels.rs:143`]],
  [Rate and folds], [Initial rate $1/2$. Bind up to 6 data variables in the
    first round, then up to 4 per round. Shrink the domain by up to 3 bits per
    round.#footnote[`prover/src/zf_format.rs:122`, `prover/src/zf_format.rs:307`,
    `prover/src/block_whir/format.rs:586`, `crypto/multilinear/src/whir_chain.rs:1737`]],
  [Stack and index], [Up to 27 stack variables and 2 index variables. Four
    polynomials per indexed run. Final polynomial threshold 9 variables.
    Cap ceiling 8.#footnote[`prover/src/zf_format.rs:313`, `crypto/multilinear/src/whir_chain.rs:1242`,
    `prover/src/block_whir/format.rs:519`, `prover/src/block_whir/format.rs:532`]],
  [Query budget], [128-bit target, seven scheduled rounds in the union bound,
    229 initial queries. Grind bits for folding, out-of-domain and queries
    are $(0,0,18)$.#footnote[`prover/src/multilinear_prove.rs:67`,
    `prover/src/zf_format.rs:192`, `prover/src/zf_format.rs:349`, `prover/src/block_whir/format.rs:880`,
    `crypto/multilinear/src/whir_chain.rs:1649`]],
)

For round inverse rate $2^b$, use agreement $a=sqrt(2^(-b))+1/300$.
With target $S$, query grind $g$ and union bound over $R$ rounds, the query
count is $max(1,ceil(max(0,S+log_2 R-g)/(-log_2 a)))$. The verifier derives
this count using fixed-point integers. It fixes $R$ to the maximum full
schedule over stack heights 1 through 27, including rounds that may
ultimately need only sumcheck messages. Each queried round uses its own
rate. The chain checks both the configured initial count and the height
and round limits.#footnote[`crypto/multilinear/src/query_count.rs:13`, `crypto/multilinear/src/query_count.rs:121`,
`prover/src/block_whir/format.rs:614`, `prover/src/block_whir/format.rs:880`,
`crypto/multilinear/src/whir_chain.rs:956`, `crypto/multilinear/src/whir_chain.rs:985`,
`crypto/multilinear/src/whir_chain.rs:1620`, `crypto/multilinear/src/whir_chain.rs:1649`]

For example, at $n=27$ the data folds are 6, 4, 4, 4, 4, 4, 1. The first
four rounds query 229, 57, 46 and 39 blocks at log inverse rates 1, 4, 5
and 6. After the fourth fold nine variables remain, so that round sends
512 final evaluations. The remaining three rounds perform sumcheck only.#footnote[`crypto/multilinear/src/whir_round_form_tests.rs:950`,
`crypto/multilinear/src/whir_chain.rs:1594`, `crypto/multilinear/src/whir_chain.rs:1718`,
`crypto/multilinear/src/whir_chain.rs:4182`]

For a query grind, let $H$ be the transcript's seven-round hash and $s$ the
32-byte state before the nonce. Compute the inner digest on the eight hex bytes
`01 23 45 67 89 ab cd ed`, then $s$, then one byte for the bit count $g$.
Hash the inner digest followed by the eight big-endian nonce bytes. The first
$g$ bits of the result must be zero. Append the accepted nonce in big-endian
order before drawing indices.
A zero-bit slot consumes no transcript bytes.#footnote[`crypto/crypto/src/grinding.rs:30`,
`crypto/crypto/src/grinding.rs:399`, `crypto/crypto/src/grinding.rs:430`, `crypto/crypto/src/grinding.rs:492`,
`crypto/multilinear/src/whir_chain.rs:233`, `crypto/multilinear/src/whir_chain.rs:261`]

= Limits checked by the block verifier

- At most $2^16$ tables and 1,024 groups. Each stated table has at most 27
  row variables. BITWISE has exactly 20. The per-group polynomial budget
  and the separate bound on indexed runs also apply.#footnote[`prover/src/block_whir/format.rs:318`,
  `prover/src/block_whir/format.rs:328`, `prover/src/block_whir.rs:2847`, `prover/src/block_whir.rs:2872`,
  `prover/src/block_whir/verifier.rs:245`, `crypto/multilinear/src/whir_chain.rs:4050`]
- Each CPU table has between 4 and $2^21$ rows and the sum of padded CPU
  heights is at most $2^30-1$. MEMW_R has a separate limit of $2^28$ total
  rows. Each of the seven word-memory families is limited to 21 row
  variables per table.#footnote[`prover/src/block_whir.rs:2784`, `prover/src/lib.rs:509`,
  `prover/src/tables/cpu.rs:62`, `prover/src/tables/cpu.rs:96`, `prover/src/block_whir.rs:2912`,
  `prover/src/tables/register_residual.rs:43`, `prover/src/block_whir.rs:3207`,
  `prover/src/block_whir/verifier.rs:178`]
- COPY_W, KECCAK_W, KECCAK_RND and ECDAS each admit up to 4,096 tables
  with at most 21, 17, 16 and 17 row variables, respectively. ECREC_W
  admits up to eight tables.#footnote[`prover/src/block_whir/format.rs:14`,
  `prover/src/block_whir/format.rs:48`, `prover/src/block_whir/format.rs:62`,
  `prover/src/block_whir/format.rs:77`, `prover/src/block_whir.rs:2800`,
  `prover/src/block_whir.rs:2837`, `prover/src/lfm/cluster_levels.rs:49`]
- Runtime ranges contain at most $2^14$ pages in total. The private page
  count is bounded separately by $ceil((2^29+4)/2^18)=2049$. The verifier
  rebuilds the page-table list with runs of up to 16 and checks names,
  positions and heights against that list.#footnote[`prover/src/block_whir/format.rs:311`,
  `prover/src/block_whir/format.rs:359`, `prover/src/tables/page.rs:10`, `prover/src/tables/page.rs:131`,
  `executor/src/vm/memory.rs:48`, `prover/src/block_whir/verifier.rs:70`,
  `prover/src/block_whir/verifier.rs:193`]

Call-table counts and log heights have the following maxima. The verifier
checks each named table's height and the number of instances matching each
stated kind. The cross-kind count relations are part of the block statement.#footnote[`prover/src/call_tables.rs:189`,
`prover/src/call_tables.rs:352`, `prover/src/call_tables.rs:538`, `prover/src/block_whir.rs:3155`]

#table(columns: (1fr, auto, auto), align: (left, right, right),
  table.header([*Kind*], [*Tables*], [*Log height*]),
  [SHA256, round, schedule#footnote[`prover/src/tables/sha256.rs:155`, `prover/src/tables/sha256.rs:164`]], [64, 4096, 4096], [17],
  [SHA256_K#footnote[`prover/src/call_tables.rs:209`, `prover/src/tables/sha256_k.rs:24`]], [1], [6],
  [Each ARITH256 kind#footnote[`prover/src/call_tables.rs:120`, `prover/src/tables/cpu.rs:62`]], [2048], [19],
  [BN254, ECDAS_BN254#footnote[`prover/src/call_tables.rs:308`, `prover/src/call_tables.rs:313`]], [64, 256], [16, 18],
  [Each field-call kind#footnote[`prover/src/call_tables.rs:238`, `prover/src/call_tables.rs:289`]], [128], [18],
  [JUMPDEST, JUMPDEST_STEP#footnote[`prover/src/call_tables.rs:248`, `prover/src/call_tables.rs:296`,
    `prover/src/tables/jumpdest_step.rs:30`]], [128 each], [17, 14],
)

= Scope of the estimate

The per-round calculation uses $p^3$ as its challenge space. For rate $r$
and slack $eta=1/j$ with $12<=j<=1000$, set $a=sqrt(r)+eta$ and
$L=floor(1/(2 eta sqrt(r)))$. Let $B$ be the largest fold-exception count
for the binary folds in the round, including any index folds. Compare
$(B+3L)/p^3$ with $a^Q 2^(-g)$. After round zero also include the
out-of-domain term $2^h L^2/(2p^3)$ and the batching term
$L (Q_("prev")+2)/p^3$, where $h$ is the current number of data variables.
For each round minimize the maximum of these terms over the scanned slacks.
For the default base the weakest value occurs at round zero with 27 stack
and two index variables, giving 129.057 bits. A term-by-term reconstruction
of the published aggregate is not verified.#footnote[`crypto/multilinear/src/whir_round_form_tests.rs:748`,
`crypto/multilinear/src/whir_round_form_tests.rs:765`, `crypto/multilinear/src/whir_round_form_tests.rs:794`,
`crypto/multilinear/src/whir_round_form_tests.rs:832`, `crypto/multilinear/src/whir_round_form_tests.rs:921`,
`prover/src/security_posture.rs:7`]

The prover crate's own unit-test build can select a 32-bit query target
and cap grinding at eight bits with the `test-security` feature. Non-test
builds select production parameters.#footnote[`prover/src/security_posture.rs:66`,
`prover/src/security_posture.rs:74`, `prover/src/security_posture.rs:90`]
