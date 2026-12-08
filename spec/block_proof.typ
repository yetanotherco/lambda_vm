#import "/book.typ": book-page
#show: book-page("block_proof")

A block proof commits all tables before drawing the challenges shared by
the block. A group is an ordered list of table indices. Each group proves
its row constraints and opens its columns on its own transcript fork. A
global lookup equality links the groups.#footnote[`crypto/stark/src/multilinear_block.rs:8`,
`crypto/stark/src/multilinear_block.rs:7581`, `crypto/stark/src/multilinear_block.rs:7630`]

= Table groups and stacked columns

The verifier reconstructs the AIR list from the ELF, counts, page layout and
format. It takes each width from the corresponding AIR and each log height
from the checked statement. The stated groups partition that list exactly.
The default budget is four stacked polynomials per group. A single table
may exceed the budget, and the terminal LOCAL_BYTES table is excluded from
the budget calculation. Both still enter the group's commitment.#footnote[`prover/src/block_whir/verifier.rs:147`,
`prover/src/block_whir/verifier.rs:223`, `prover/src/block_whir/verifier.rs:245`,
`prover/src/block_whir.rs:3252`, `prover/src/block_whir/format.rs:553`]

Treat a column of height $2^h$ as a multilinear polynomial given by its
Boolean evaluations. Let $C$ be the sum of column heights in a group. The
stack height in variables is $n=max(max_i h_i,min(27,ceil(log_2 C)))$.
In group table and column order, put each column at the next offset divisible
by its height in a polynomial with $2^n$ slots. If it would overrun, start a
new polynomial at offset zero. Fill gaps with zero. The high bits of the
offset select the column's subcube, and its last $h$ bits index rows.#footnote[`crypto/stark/src/multilinear_table.rs:704`,
`prover/src/zf_format.rs:313`, `crypto/multilinear/src/stacking.rs:80`,
`crypto/multilinear/src/stacking.rs:157`, `crypto/multilinear/src/commit_ood.rs:78`]

The verifier splits these polynomials into consecutive runs of at most four,
including a shorter final run. Each run has one WHIR chain and one round-zero
Merkle root. A joint leaf holds the coset blocks for the run's polynomials
in slot order. Thus a group can have one root and several out-of-domain
answers.#footnote[`crypto/multilinear/src/stacked_eval.rs:65`, `crypto/multilinear/src/stacked_eval.rs:81`,
`crypto/multilinear/src/whir_chain.rs:1242`, `crypto/multilinear/src/whir_hash.rs:59`]

= Phase A and the shared challenges

Commit each group's stacked trace columns. From that group's roots and
shape draw its commit-time scalar $u$ and evaluate each polynomial at
$(u,u^2,u^4,dots,u^(2^(n-1)))$. A column on subcube $s$ contributes its
value on the point's row suffix times the equality weight of $s$ on the
prefix. This gives one answer for each polynomial, including every member
of a joint tree. For a group with local lookups, its own roots, answers and
table descriptions already suffice to start its local GKR proof.#footnote[`crypto/stark/src/multilinear_block.rs:745`,
`crypto/multilinear/src/whir_chain.rs:112`, `crypto/multilinear/src/commit_ood.rs:94`,
`crypto/stark/src/multilinear_block.rs:825`, `crypto/stark/src/multilinear_block.rs:1104`]

The verifier computes the prepared roots from its own columns. Both sides
absorb the statement, all carried roots, all prepared roots and the
commit-time answers before drawing $z,alpha,beta$. The verifier derives
the required number of carried roots from the runs and the required number
of answers from the polynomial counts.#footnote[`prover/src/block_whir/verifier.rs:495`,
`prover/src/block_whir/verifier.rs:515`, `crypto/stark/src/multilinear_block.rs:7517`,
`crypto/stark/src/multilinear_block.rs:7581`]

= Phase B and prepared openings

On each indexed fork verify the batched lookup and constraint argument.
It gives a reduced point per table and a value for every column. The
group opens its committed stack at the corresponding column points and
includes all its commit-time answers in that opening. On the same fork it
then opens any prepared stack using the same reduced points and claimed
values for the selected columns. Across the groups the verifier adds the
global lookup contributions and compares with the public-output sum.#footnote[`crypto/stark/src/multilinear_block.rs:4389`,
`crypto/stark/src/multilinear_block.rs:7710`, `crypto/stark/src/multilinear_block.rs:7787`,
`crypto/stark/src/multilinear_block.rs:7824`, `crypto/stark/src/multilinear_block.rs:7651`]

_Preprocessed_ columns are fixed by the verifier. A _prepared_ opening
authenticates a selected prefix of them under a separate commitment.
The verifier obtains exactly the preprocessed columns the AIR declares.
It prepares DECODE's five fixed columns and the five columns of each dense
PAGE_W selected by the public genesis plan (word offset and four initial
16-bit limbs). The plan considers non-private pages and uses the total
savings of eligible pages to decide whether to prepare them. The selected
prefixes are collected in group order.#footnote[`prover/src/multilinear_prove.rs:335`,
`prover/src/tables/decode.rs:75`, `prover/src/block_whir.rs:3687`,
`prover/src/block_whir.rs:3717`, `prover/src/tables/page_w.rs:602`, `prover/src/genesis.rs:185`,
`prover/src/block_whir.rs:3584`]

Each prepared prefix must belong to its table's group, fit its declared
preprocessed width and be settled once. For every remaining fixed column
the verifier evaluates its own multilinear extension at the reduced point
and checks equality to the claimed value. Examples include BITWISE's eleven
fixed columns, REGISTER's six columns for addresses, initial and final words
and the PC selector, and LOCAL_BYTES' four byte columns.#footnote[`crypto/stark/src/multilinear_block.rs:2436`,
`crypto/stark/src/multilinear_block.rs:7544`, `crypto/stark/src/multilinear_block.rs:7796`,
`crypto/stark/src/multilinear_table.rs:1744`, `crypto/stark/src/multilinear_table.rs:1809`,
`prover/src/tables/bitwise.rs:100`, `prover/src/tables/register.rs:230`, `prover/src/tables/local_bytes.rs:23`]
