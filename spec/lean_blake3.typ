#import "/book.typ": book-page
#import "/src.typ": load_chip, load_config
#import "/chip.typ": render_constraint_table
#show: book-page("lean_blake3.typ")

One `B3l` instruction proves one standard seven-round BLAKE3 compression
with counter zero. A program with compressions adds round chunks, head
chunks and one fixed byte table to its LFM proof. There is one head per
compression and seven round rows per head. The verifier derives the chunk
shapes from the program. A round and its successor can be in different
chunks because a lookup carries the entire round boundary.
#footnote[`prover/src/lfm/instr.rs:41–75`, `prover/src/lfm/b3l_tables.rs:1–8, 113–170, 223–236`]

= Compression boundary

The head tag is its zero-based row ordinal plus one. The program fixes the
block length (0–64), flags (one byte), IV selector and message mode. On a
real row, exactly one message mode is active. The head either starts from
the eight IV constants or reads two four-lane words of chaining value.
It reads a 64-byte block as four words of little-endian 32-bit lanes, or as
two words of four canonical field elements, eight big-endian bytes per
element. In field mode an all-ones high 32-bit half forces the low half to
zero. #footnote[`prover/src/lfm/validator.rs:539–567`, `prover/src/lfm/blake3_lean.rs:574–599, 707–732, 783–826`]

Write $h$ for the chaining value and $m$ for the sixteen little-endian
message words. The head sends round 0 with state
`[h[0..8], IV[0..4], 0, 0, block_len, flags]`. It receives round 7 with
the same tag and the message after seven schedule permutations. Digest word
$i$ is the XOR of final state words $i$ and $i+8$ for $0 <= i < 8$. The
head writes two four-lane digest words. It can also write two words from the
same digest bytes in reverse order. Each write has its own program-supplied
read count. #footnote[`prover/src/lfm/blake3_lean.rs:605–615, 624–674, 695–756, 759–765`]

= One round

The `B3lRound` token has 58 field elements in order. It holds the compression
tag and round index, state words 0–3, the sixteen bytes of words 4–7, state
words 8–11, the sixteen bytes of words 12–15, and sixteen message words. A real
round row receives that token and sends a token with the same tag, the next
index, the updated state and $m'_i=m_(P_i)$. The fixed permutation $P$ is
`[2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8]`.
#footnote[`prover/src/lfm/blake3_lean.rs:328–348, 365–413`, `crypto/crypto/src/hash/blake3/mod.rs:29–32`]

Each round applies four column mixes, then four diagonal mixes. Mix $j$ uses
$m_(2j)$ and $m_(2j+1)$. In the following equations, addition is modulo
$2^32$ and `rotr` rotates a 32-bit word right.
#footnote[`prover/src/lfm/blake3_lean.rs:55–66, 288–325, 415–458, 486–536`]

```text
a = a + b + m[2j]       d = rotr(d XOR a, 16)
c = c + d               b = rotr(b XOR c, 12)
a = a + b + m[2j+1]     d = rotr(d XOR a, 8)
c = c + d               b = rotr(b XOR c, 7)
```

The AIR checks the difference between each unreduced sum and its output.
For a two-input add it must be 0 or $2^32$. For a three-input add it may
also be $2 dot 2^32$. Byte XOR lookups bound the add outputs. Rotations by
16 and 8 rearrange bytes. The 12-bit rotation takes the two nibbles of each
XOR byte. The 7-bit rotation uses four boolean top bits and recomposes byte
$i$ as $2z_(i+1)-256t_(i+1)+t_i$ with indices modulo four. Downstream byte
lookups enforce the byte ranges of those results.
#footnote[`prover/src/lfm/blake3_lean.rs:10–21, 274–285, 415–458, 486–536`]

= Byte and halfword checks

#let config = load_config()
#let head-chip = load_chip("src/lfm/b3l_head.toml", config)
#let round-chip = load_chip("src/lfm/b3l_round.toml", config)
#let byte-chip = load_chip("src/lfm/b3l_xor.toml", config)

The I/O descriptions of #raw(head-chip.name) and #raw(round-chip.name) in
`src/lfm/` group adjacent lanes of a bus token into arrays. The round
description names wire values, including byte rotations and outputs of the
last four mixes. Several names can refer to the same trace columns.
#footnote[`prover/src/lfm/blake3_lean.rs:181–219, 288–348, 543–569`]

#raw(byte-chip.name) has $2^16$ rows. At row $a+256b$, its five fixed
columns hold $a,b,x,x mod 16,floor(x/16)$, where $x$ is the bytewise XOR
of $a$ and $b$. Each of the four query forms has its own witness count.
#footnote[`prover/src/lfm/blake3_lean.rs:40–48, 836–884, 938–949`]

In the lookup below, tags 0 and 1 check XOR, with tag 1 returning two nibbles.
Tag 2 checks a pair of bytes, and tag 3 checks a halfword. The multiplicities
are negative because the fixed table receives the queries.

#render_constraint_table(byte-chip, config)
