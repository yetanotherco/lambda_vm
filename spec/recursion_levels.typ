#import "/book.typ": book-page
#show: book-page("recursion_levels.typ")

A level is a WHIR block proof of an LFM program (W-LFM). In the default
two-level chain, level 1 verifies every group of the guest block and closes
its lookup sum. Level 2 verifies that W-LFM proof and publishes the same
block words followed by a digest of the instruction-column claims. The host
derives both verifier programs from the trusted ELF and the block statement.
It verifies the last proof. #footnote[`prover/src/lfm/levels.rs:1–32, 114–128, 2775–2808, 3164–3209`]

= The child statement

A parent embeds the child's program ID as a constant. This ID is a Keccak-256
digest covering the machine version, hash and chip tags, rate, table heights
and prefix counts, groups, stack bindings and WHIR format. Chunked tables
contribute their shapes. For the published chain's `Digested` and
`EvaluatedBound` modes, the ID includes a domain tag and the statement
binding. The actual instruction columns are checked by evaluation.
#footnote[`prover/src/lfm/wlfm.rs:3481–3546, 3550–3594`,
`prover/src/lfm/levels.rs:219–240`, `prover/src/lfm/wlfm_leg.rs:328–346`]

Before any root, the transcript absorbs these bytes in order.
#footnote[`prover/src/lfm/statement.rs:3`, `prover/src/lfm/wlfm.rs:117, 3622–3671, 4414–4421`]

+ `LAMBDAVM_LFM_WHIR_BLOCK_STATEMENT_V1/B3W`.
+ The 32-byte program ID.
+ Machine version 1 and the public word count, each a little-endian `u64`.
+ Each public word in position order, as four canonical eight-byte
  big-endian field elements. The verifier requires consecutive indices
  starting at zero.

The parent verifies the child's commitments, arguments and openings with the
same challenge order as the base verifier. To close the sum it computes one inverse denominator per public position $i$ and
word $v$. The denominator is
$z - (34 + alpha i + sum_(j=0)^3 alpha^(2+j) v_j)$, where 34 is the
`LfmPublic` bus ID. It requires the sum of the child's table fractions to
equal the sum of those inverses. Thus the words it republishes are
the words of the verified child. #footnote[`prover/src/lfm/wlfm_leg.rs:264–278, 328–358, 638–660, 965–980`,
`prover/src/lfm/per_table_aggregator.rs:15–47`, `prover/src/tables/types.rs:353`]

= How the host checks instruction columns

For each digested child, the parent uses a separate transcript. Its header
binds the child ID and the number of tables with a preprocessed prefix.
In order, it absorbs each such table's index, height and prefix width, its
reduced point and the prefix values claimed in the opening. It publishes
the resulting digest after the child's public words. The file carries group
points. The host expands them to the tables' points, evaluates its own
instruction columns there and rebuilds the digest used as public input to
the last proof. That proof's own prefixes are checked directly against the
host's columns at its reduced points.
#footnote[`prover/src/lfm/wlfm_leg.rs:36–48, 364–374, 965–980`,
`prover/src/lfm/wlfm.rs:161–185, 3144–3170, 4431–4443`, `prover/src/lfm/levels.rs:3103–3160, 3180–3209`]

= Last-level format

Intermediate levels use blowup 2. The compression profile selects the stopping rule and the final WHIR blowup.
All four profiles evaluate the last level's instruction columns on the
host, use first fold 4, domain shrink 2, and send the final polynomial when
at most nine variables remain. Profiles 3 and 4 set the batched argument's
bin log-cell limit to 30. For profiles 2–4, the candidate must fit one group
of at most two stacked polynomials under the final rate. The first candidate
is level 2. Failure to fit by level 8 rejects the chain.
#footnote[`prover/src/lfm/last_level.rs:69–75, 93–134, 231–236, 271–290`,
`prover/src/lfm/levels.rs:64–81, 114–116, 155, 279–307, 320–334`]

#table(
  columns: (auto, 1fr, auto),
  table.header([*Profile*], [*Last level*], [*Final blowup*]),
  [1 (default)], [Level 2], [4],
  [2], [First fitting level], [4],
  [3], [First fitting level], [8],
  [4], [First fitting level], [16],
)

The published file starts with `LVBLOCK3`, the version and profile, and
the block statement. The inner proof starts with `LVLF`, the version,
profile and tight encoding code 3. The ordinary version is 5. The host
checks these tags, reads one point set per digested level and derives
the final proof shape. It reconstructs its expected public words and
checks the final proof and the block ID and output. The published size cap
is 8 MiB. Point sets have at most 4096 group points in total and at most
64 coordinates per point.
#footnote[`prover/src/lfm/levels_file.rs:13–48, 180–193, 246–279`,
`prover/src/lfm/last_level.rs:527–543, 558–561, 671–706, 748–770, 813–840`,
`prover/src/lfm/levels.rs:3180–3209`]

= Range leaves and join

The range format uses version `0x83`. A nonempty map assigns one byte per
base group. It starts at leaf zero and can stay at the same leaf or move to
the next number. Each of the two to eight leaves therefore owns a nonempty
contiguous run and the runs cover every group once. A single leaf uses the
ordinary chain. The verifier checks the map against the statement's group
count before deriving the programs.
#footnote[`prover/src/lfm/last_level.rs:572–589`, `prover/src/lfm/cluster_levels.rs:48–107, 126–152, 1404–1432`]

For a map $M$ and leaf index $k$, the bound statement is Keccak-256 of the
following concatenation. The length and the index are 32-bit little-endian
integers. The join uses its own tag and omits the index.
#footnote[`prover/src/lfm/cluster_levels.rs:163–218`]

```text
leaf: "LAMBDAVM_CLUSTER_LEAF_BOUND_V1" || plan_id || len(M) || M || k
join: "LAMBDAVM_CLUSTER_JOIN_BOUND_V1" || plan_id || len(M) || M
```

Each leaf verifies its assigned groups using the common transcript described
in @recursive-verifier. The join verifies the leaf proofs, checks that
their block IDs, transcript states and output words agree, and asserts that
their lookup shares sum to zero. It publishes the block words and each
leaf's instruction-column digest in leaf order. The host derives every leaf's
digest from the range file's points, rebuilds the bound join and follows any
further levels required by the profile. It verifies the final proof against
those digests and the block claim.
#footnote[`prover/src/lfm/block_node.rs:107–153, 174–200`,
`prover/src/lfm/cluster_levels.rs:300–319, 365–391, 1431–1477, 1479–1497`]
