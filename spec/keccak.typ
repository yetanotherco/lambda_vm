#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("keccak.typ")

= Keccak-256 of a byte string

ECALL −5 reads the byte string at x10, of length x11, and writes its 32-byte Keccak-256 digest at x12. The addresses may be unaligned and the ranges may overlap. The executor requires the low address word to accommodate all 136 bytes of each block window, including the padded block, and all 32 bytes of the output. For length $n$, even zero or a multiple of 136, the call makes $floor(n/136)+1$ permutations. (`executor/src/vm/instruction/execution.rs:132–176`)

== KECCAK_W

One active row absorbs one block. FIRST receives the call at time $T$, reads the three registers, binds the high word of the length to zero and starts block 0 with a zero state. On an active row the byte mask is a prefix. FULL selects all eight bytes of a lane, PART selects individual bytes 0 through 6 of an incomplete lane. Every non-final block has 136 input bytes. LAST takes COUNT bytes and leaves byte 135 outside the prefix. The link subtracts 136 from COUNT each time. The bound of $2^40$ rows keeps this count and the block index from wrapping in the field. (`prover/src/tables/keccak_w.rs:490–560`, `prover/src/tables/keccak.rs:148–163`, `prover/src/tables/keccak.rs:274–359`)

For a block at offset $o$ in its first aligned word, byte $i$ comes from byte $i+o$ of the concatenated covering words, multiplied by mask bit $s_i$. Word 0 is read when the block has input and is first or aligned. For subsequent words the first covered block byte must be input. An unaligned continuation inherits the preceding word 17 as its word 0. The sponge link carries $(T,j)$, the remaining count, the source and digest pointers, the 200 state bytes, the source offset and those eight overlapping bytes. The next source low word is the checked block end plus one. Reads at $T$ bind each used word to checked little-endian bytes. (`prover/src/tables/keccak_w.rs:174–185`, `prover/src/tables/keccak_w.rs:518–560`, `prover/src/tables/keccak_w.rs:599–630`, `prover/src/tables/keccak_w.rs:761–870`)

Put $s_(-1)=1$. The padded byte is `MSG[i] + s[i−1] − s[i]`, with a further `128·LAST` at byte 135. This inserts `0x01` and `0x80`, or `0x81` when both fall on the last byte. A byte XOR absorbs the padded block into the previous rate. The remaining 64 capacity bytes pass directly into the permutation input. The Keccak bus sends the input at round 0 and receives the output at round 24 with the same key $(T,j)$. Its state tuple traverses $x$, then $y$, then the eight little-endian bytes of lane $x+5y$. (`prover/src/tables/keccak_w.rs:402–426`, `prover/src/tables/keccak_w.rs:552–595`)

LAST writes the first four output lanes at $T+1$. Word 0 uses an old/new access, words 1 through 3 use writes, and word 4 uses an old/new access only at a nonzero digest offset. The offset selects the 32 digest bytes and preserves old bytes outside the digest. The old edge bytes and digest bytes are checked in pairs. The table has 1,031 columns and 271 interactions. (`prover/src/tables/keccak_w.rs:46–96`, `prover/src/tables/keccak_w.rs:187–213`, `prover/src/tables/keccak_w.rs:632–657`, `prover/src/tables/keccak_w.rs:692–704`)

#chip-table("keccak_w")

== KECCAK_RND

One row receives a state at round $r$, reads its eight constant bytes, and sends the next state at $r+1$. In θ, XOR the five lanes in each column to get its parity $C_x$. XOR $C_(x-1)$ with the one-bit left rotation of $C_(x+1)$, then XOR that result into each lane of column $x$ (indices modulo 5). Each of the four halfwords of a parity obeys `2·input = low + 65536·carry` on an active row. The carry is a bit and feeds the adjacent halfword cyclically. (`prover/src/tables/keccak_rnd.rs:656–810`, `prover/src/tables/keccak_rnd.rs:841–905`, `prover/src/tables/keccak_rnd.rs:1055–1071`)

For ρ, the low four bits $s$ of each lane's rotation give `2^s·input = left + 65536·right` on each active halfword. The higher rotation bits permute halfwords. The π lane at $(x,y)$ takes its rotated bytes from $((x+3y) mod 5,x)$. For χ each byte is `a XOR ((255 − b) AND c)` for three consecutive π lanes along $x$. For ι the eight constant bytes are XORed into lane $(0,0)$. (`prover/src/tables/keccak_rnd.rs:906–1036`, `prover/src/tables/keccak_rnd.rs:1066–1071`, `executor/src/vm/instruction/execution.rs:1313`)

The three forms share 1,480 columns and 141 polynomial constraints. Full sends 1,031 interactions, including 20 explicitly checking pairs of shifted θ bytes. Lean drops those 20. Its XOR operands bound each odd byte and each even byte plus its adjacent carry. The parity of the halfword identity excludes the remaining even-byte candidate −1. Both forms retain the 200 unconditional pairs checking the ρ pieces. The default block form, LeanLocal, routes all 1,008 remaining byte lookups to its own group. The other three interactions are the round input, round output and constant. (`prover/src/tables/keccak_rnd.rs:216–248`, `prover/src/tables/keccak_rnd.rs:634–655`, `prover/src/tables/keccak_rnd.rs:909–932`, `prover/src/tables/keccak_rnd.rs:1055–1071`, `prover/src/block_whir/format.rs:638–640`)

#chip-table("keccak_round")

== LOCAL_BYTES and KECCAK_RC

A group with local sends has a LOCAL_BYTES receiver. At row $x+256y$ its four fixed columns hold $x$, $y$, their AND and their XOR. Three independent multiplicities receive a byte pair or one of the two operations. Group-local balance uses that group's challenges. Even an all-zero padding round contributes its 200 unconditional range checks. (`prover/src/tables/local_bytes.rs:19–97`, `prover/src/tables/local_bytes.rs:169–185`, `prover/src/block_whir/format.rs:760–764`)

#chip-table("local_bytes")

KECCAK_RC has 32 rows. The fixed round index runs from 0 to 31. Indices 0 through 23 carry the Keccak-f constants, least-significant byte first, and indices 24 through 31 carry eight zeros. Its only witness column is the receiver multiplicity. (`prover/src/tables/keccak_rc.rs:24–64`, `prover/src/tables/keccak_rc.rs:132–144`, `executor/src/vm/instruction/execution.rs:1285`)

#chip-table("keccak_rc")
