#import "/book.typ": book-page
#show: book-page("transcript")

The block starts with an empty `WhirSponge`. Its hash $H$ is the
seven-round `Blake3Std` construction. It processes the entire message as a
single BLAKE3 chunk even past 1024 bytes. Compression starts at the BLAKE3
IV with counter zero. The first 64-byte block has `CHUNK_START`, the last
has `CHUNK_END | ROOT`, zero padding and its true byte length. The digest
is the first eight output words in little-endian order. The same $H$ is used
for WHIR trees and proof of work.#footnote[`crypto/multilinear/src/whir_hash.rs:36`,
`crypto/multilinear/src/whir_hash.rs:52`, `crypto/crypto/src/hash/blake3/chain.rs:1`,
`crypto/crypto/src/hash/blake3/chain.rs:354`]

= Absorbing and sampling

Appending bytes extends the current hash input and discards unused sampler
bytes. Appending a challenge-field element writes its three Goldilocks
coordinates in order, eight big-endian bytes each. A squeeze finalizes $H$,
reverses the 32 digest bytes and starts a new hash input containing just those
reversed bytes. Successive draws consume 64-bit big-endian words from this
output, four per squeeze. Reading `state()` finalizes a copy in digest order
and leaves the live sampler in place.#footnote[`crypto/crypto/src/fiat_shamir/default_transcript.rs:104`,
`crypto/crypto/src/fiat_shamir/default_transcript.rs:127`,
`crypto/crypto/src/fiat_shamir/default_transcript.rs:194`,
`crypto/crypto/src/fiat_shamir/default_transcript.rs:245`,
`crypto/crypto/src/fiat_shamir/transcript_hash.rs:97`, `crypto/math/src/field/extensions_goldilocks.rs:593`]

For each cubic-extension challenge, sample coordinates 0, 1 and 2. For
each coordinate consume *both* words of a candidate pair, use the first
strictly below $p=2^64-2^32+1$, and retry with another pair if neither
qualifies. To draw an index below $u>0$, take one word at a time, reject
words below $2^64 mod u$ and return the accepted word modulo $u$. WHIR
block counts are powers of two, so every index draw consumes one word.#footnote[`crypto/math/src/field/goldilocks.rs:542`,
`crypto/math/src/field/extensions_goldilocks.rs:600`, `crypto/crypto/src/fiat_shamir/transcript_hash.rs:107`,
`crypto/crypto/src/fiat_shamir/default_transcript.rs:149`,
`crypto/crypto/src/fiat_shamir/default_transcript.rs:252`, `crypto/multilinear/src/whir_round.rs:165`]

= Challenge order

+ *Commit-time point.* Each group starts a fresh transcript with the literal
  `LAMBDAVM_WHIR_BLOCK_COMMIT_OOD_1`, followed by five little-endian u64s
  giving its label, stack height in variables, stack polynomial count, log
  inverse rate and fold word. Append its round-zero roots in order, then draw
  one extension scalar $u$. Reject if $u^(2^(n+b))=1$, where $n$ is the stack
  height and $b$ the log inverse rate. The ordinary block's label is its
  zero-based group index. The range label packs the leaf index in the high
  32 bits and the group's index within that leaf in the low 32 bits.#footnote[`crypto/stark/src/multilinear_block.rs:680`,
  `crypto/stark/src/multilinear_block.rs:697`, `crypto/stark/src/multilinear_block.rs:713`,
  `crypto/stark/src/multilinear_block.rs:770`, `crypto/multilinear/src/whir_chain.rs:139`]
+ *Local lookups.* A group with local interactions continues that transcript
  after the draw. Append each of its polynomial answers, then
  `LAMBDAVM_WHIR_BLOCK_LOCAL_LOGUP1`, then the verifier's table digests in
  group order. Draw $z_g$ and $alpha_g$, in that order, and run the local
  fraction-tree argument. Each table digest is the state of a fresh transcript
  over `LAMBDAVM_WHIR_BLOCK_TABLE_DIGEST` and little-endian words encoding
  its height, width, preprocessed count, interaction count and each interaction's
  bus ID, direction, multiplicity and ordered values, including their packing
  or linear terms.#footnote[`crypto/stark/src/multilinear_block.rs:794`,
  `crypto/stark/src/multilinear_block.rs:844`, `crypto/stark/src/multilinear_block.rs:919`,
  `crypto/stark/src/multilinear_block.rs:974`, `crypto/stark/src/multilinear_block.rs:1198`,
  `crypto/stark/src/multilinear_block.rs:7724`]
+ *Global challenges.* On the main transcript append the encoded statement,
  all carried roots in group order, all verifier-derived prepared roots, then
  all carried polynomial answers in group and slot order. Draw three extension
  elements $z,alpha,beta$, for the global lookup denominator, tuple compression
  and AIR constraint batching. The public-output calculation replays the same
  prefix on a copy to obtain $z,alpha$.#footnote[`prover/src/block_whir/verifier.rs:498`,
  `prover/src/block_whir/verifier.rs:538`, `crypto/stark/src/multilinear_table.rs:1118`,
  `crypto/stark/src/multilinear_block.rs:1237`, `crypto/stark/src/multilinear_block.rs:7581`,
  `crypto/stark/src/multilinear_logup.rs:113`, `crypto/stark/src/multilinear_air.rs:509`]
+ *Group openings.* Clone the main transcript after all three draws and
  append the group's index as a little-endian u64. For a local group, append
  the final 32-byte state of its local argument. On this fork verify the
  global fraction trees, the joint constraint sumcheck, the carried WHIR
  opening and then the group's prepared opening if present. Each group starts
  from the same post-challenge transcript.#footnote[`crypto/stark/src/multilinear_block.rs:4389`,
  `crypto/stark/src/multilinear_block.rs:7630`, `crypto/stark/src/multilinear_block.rs:7746`,
  `crypto/stark/src/multilinear_table/batched.rs:3153`, `crypto/stark/src/multilinear_block.rs:7808`]
