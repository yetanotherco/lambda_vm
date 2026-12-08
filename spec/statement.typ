#import "/book.typ": book-page
#show: book-page("statement")

The block statement binds the execution of an ELF to an ordered byte string.
The verifier loads the caller's ELF, takes the public output and table layout
from the statement, and constructs the AIRs for that program. The initial
register file uses the ELF entry point. In the halted file the PC is 1 and
x254 holds the output length. The verifier checks that length against the
1 MiB output limit before constructing the register file.#footnote[`prover/src/block_whir/verifier.rs:64`, `prover/src/block_whir/verifier.rs:147`,
`prover/src/lib.rs:472`, `prover/src/lib.rs:512`, `prover/src/tables/register.rs:128`,
`executor/src/vm/memory.rs:45`]

= Bytes before the first root

An unqualified integer below is an unsigned 64-bit little-endian word. A
length counts the items that follow it. Concatenate the fields in this
order.#footnote[`prover/src/block_whir/block_statement.rs:16`, `prover/src/block_whir.rs:3228`,
`prover/src/block_whir.rs:11243`]

+ The literal ASCII tag, then the 32-byte Keccak-256 digest of the entire ELF.
  The default tag is the concatenation of
  `LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V3` and
  `/B3R7/C8/F9/G4/W3/Cq/L2/LL1`. These suffixes bind the hash, cap ceiling,
  final width, group budget, round shrink, cap rule, two-layer GKR ladder and
  local lookups.#footnote[`prover/src/statement.rs:45`, `prover/src/statement.rs:371`,
  `prover/src/block_whir/format.rs:401`, `prover/src/block_whir/format.rs:594`,
  `prover/src/block_whir/format.rs:625`, `prover/src/block_whir/format.rs:678`,
  `prover/src/block_whir/format.rs:688`, `prover/src/block_whir/format.rs:722`]
+ The byte length of the public output, followed by the bytes themselves.#footnote[`prover/src/multilinear_prove.rs:161`]
+ The 23 table counts in the order below, each giving the number of tables of
  that kind. Both `cpu` and `memw_register` must be positive.
  The slots for `memw`, `memw_aligned`, `load`, `store`, `ecsm`, `hint`,
  `blake3` and `is_wh` must be zero.#footnote[`prover/src/statement.rs:272`,
  `prover/src/statement.rs:305`, `prover/src/statement.rs:349`, `prover/src/lib.rs:263`,
  `prover/src/block_whir.rs:2977`, `prover/src/block_whir.rs:3042`]
  ```
  cpu lt memw memw_aligned load mul dvrm shift branch memw_register
  eq bytewise store cpu32 keccak keccak_rnd ecsm ecdas hint copy
  blake3 is_wh ecrec
  ```
+ The eight ASCII bytes `MEMWORDS`, then the counts for
  `MEM_LOAD8`, `MEM_STORE8`, `MEM_LOADW`, `MEM_STOREW`, `MEM_LOAD2W`,
  `MEM_STORE2W`, `MEMW_W`. The separate `fused_memory` pair in the proof
  must equal `[0, 0]` and occupies zero bytes here.#footnote[`prover/src/block_whir.rs:2930`,
  `prover/src/block_whir.rs:2948`, `prover/src/block_whir.rs:2968`, `prover/src/tables/word_cpu.rs:27`]
+ The eight ASCII bytes `CALLTABS`, the number of listed kinds, then
  one pair (kind ID, table count) for each. An empty list still contributes
  the marker and a zero count.#footnote[`prover/src/call_tables.rs:61`, `prover/src/call_tables.rs:556`]
+ The number of private-input pages, the number of runtime page ranges,
  then (byte base, page count) for each range. The verifier combines these
  with the ELF pages. Runtime bases must be page-aligned, counts positive,
  the last byte representable, and every resulting page base unique.#footnote[`prover/src/multilinear_prove.rs:171`,
  `prover/src/tables/trace_builder.rs:8185`, `prover/src/tables/trace_builder.rs:8198`,
  `prover/src/tables/trace_builder.rs:8230`, `prover/src/tables/trace_builder.rs:8266`]
+ The number of table heights, then one *byte* per table in AIR order.
  A height $n$ means $2^n$ rows. The verifier reconstructs the widths
  from the AIRs.#footnote[`prover/src/multilinear_prove.rs:184`, `prover/src/block_whir/verifier.rs:169`,
  `prover/src/block_whir/verifier.rs:223`]
+ Three words giving the log inverse rate, fold word and initial query count.
  The default production values are 1, `0x8041fb9180070006` and 229.
  Append three individual grind bytes (fold, out-of-domain, query), here
  `00 00 12` in hex. Zero-pad the prefix through this trailer to a multiple
  of eight bytes.#footnote[`prover/src/multilinear_prove.rs:194`, `prover/src/statement.rs:178`,
  `prover/src/block_whir/format.rs:862`, `crypto/multilinear/src/whir_chain.rs:1452`,
  `prover/src/zf_format.rs:349`]
+ The number of groups, then for each group its table count and its table
  indices, all words. Groups are nonempty. Every index into the AIR list must
  occur exactly once. Group order and the order within a group determine
  the proof order.#footnote[`prover/src/block_whir.rs:3241`, `prover/src/block_whir.rs:3252`,
  `prover/src/block_whir/verifier.rs:235`]

= Call-table kinds

IDs must be strictly increasing. Each listed count is positive and at most
the kind's cap. The verifier rejects unknown and reserved kinds. The following
IDs name the table families in the statement.#footnote[`prover/src/call_tables.rs:67`,
`prover/src/call_tables.rs:162`, `prover/src/call_tables.rs:229`, `prover/src/call_tables.rs:503`,
`prover/src/tables/fp381.rs:48`]

#table(columns: (auto, 1fr), align: (right, left),
  table.header([*IDs*], [*Kinds in ID order*]),
  [1–4], [`SHA256`, `SHA256_ROUND`, `SHA256_SCHEDULE`, `SHA256_K`],
  [5–8], [`ARITH256`, `ARITH256_WIDE`, `ECDAS_BN254`, `BN254`],
  [9–12], [Reserved for P-256 steps, P-256 verification, BLAKE2b and its rounds],
  [13], [`ARITH256_DIV`],
  [14–17], [`FP381`, `FP2_381`, `FP254`, `FP2_254`],
  [18–19], [`JUMPDEST`, `JUMPDEST_STEP`],
)

There is exactly one SHA256_K if SHA256 is present and zero otherwise.
ECDAS_BN254 requires BN254. With $j>0$ JUMPDEST tables the step count
lies in $[1,j]$, and with $j=0$ it is zero.#footnote[`prover/src/call_tables.rs:352`,
`prover/src/call_tables.rs:379`]

= Closing the public output

A COPY_W write (ecall 64) sends one Commit tuple for each selected byte in
the source word. In lane $j$ the tuple is the low destination key plus
$j-8$, paired with byte $A_j$. The verifier supplies the receiver for the
concatenated output $b_0, dots, b_(L-1)$. At block challenges $z,alpha$ its
expected net *sender* contribution is
$ O = sum_(i=0)^(L-1) 1/(z - (21 + alpha i + alpha^2 b_i)). $
Here 21 is the Commit bus ID. An empty output gives $O=0$. A zero
denominator rejects. The sum of all verified global tree fractions must
equal $O$, so both the value and the position of each published byte enter
the check.#footnote[`prover/src/tables/copy_w.rs:60`, `prover/src/tables/copy_w.rs:81`,
`prover/src/tables/copy_w.rs:1066`, `prover/src/tables/types.rs:302`, `prover/src/lib.rs:1252`,
`prover/src/block_whir/verifier.rs:538`, `crypto/stark/src/multilinear_block.rs:7651`]
