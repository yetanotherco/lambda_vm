#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("sha256.typ")

= Compression call

ECALL −1 compresses one 64-byte message block into an existing 32-byte SHA-256 state. The guest supplies the initial state, padding and block loop. x10 points to the eight state words and x11 to the sixteen message words, all big-endian. Both pointers must be 8-aligned and each operand must fit within one low 32-bit address range. (`executor/src/vm/instruction/execution.rs:113–124`)

SHA256 has 150 columns. At $T$ it reads both registers and eight aligned message words. At $T+1$ four old/new accesses replace the state, so overlapping input and state use the original message. Each memory word packs eight bytes little-endian as two 32-bit limbs. The same bytes in groups of four give big-endian compression words. All 128 input and output bytes are checked in pairs. (`prover/src/tables/sha256.rs:69–99`, `prover/src/tables/sha256.rs:252–323`)

The call supplies the initial sixteen schedule words. For word $i$ it offers one copy for the round and one for every $d$ in $\{2,7,15,16\}$ with $16 <= i+d < 64$. It sends the input state at index 0 and receives LAST at index 64 on ShaRound. The eight active feed-forward equations are `H[i] + LAST[i] = OUT[i] + 2^32·carry[i]`, with boolean carries and a boolean row multiplicity. (`prover/src/tables/sha256.rs:324–383`, `prover/src/tables/sha256_schedule.rs:62–69`)

#chip-table("sha256")

= Schedule and rounds

SHA256_SCHEDULE emits 48 witness rows per call, for indices 16 through 63. Each live row looks up the same timestamp's words at offsets −2, −7, −15 and −16. Its output satisfies `W[i] = W[i−16] + σ0(W[i−15]) + W[i−7] + σ1(W[i−2]) mod 2^32`. The two rotated operands are held as bits. Two checked halfwords hold the result. The carry and `i−16` share a byte-pair check. The AIR therefore permits active indices 16 through 271. AMOUNT is the field multiplicity of a produced word and must vanish on padding. Each round's constant lookup restricts the indices the compression uses. (`prover/src/tables/sha256_schedule.rs:20–30`, `prover/src/tables/sha256_schedule.rs:71–135`, `prover/src/tables/sha256_schedule.rs:173–198`)

#chip-table("sha256msgsched")

SHA256_ROUND receives $(T,i,a,b,c,d,e,f,g,h)$ and sends $(T,i+1,a',a,b,c,e',e,f,g)$. Each of its 64 rounds reads $W_i$ and $K_i$. Byte operations give `Ch = (e AND f) + ((NOT e) AND g)` and `Maj = (a AND b) + (c AND (a XOR b))`. The paired terms in either sum occupy disjoint bits. With `t1 = h + Σ1(e) + Ch + K + W` and `t2 = Σ0(a) + Maj`, the two identities reduce `t1+t2` and `d+t1` to $a'$ and $e'$. Each result has two checked halfwords and a byte carry. (`prover/src/tables/sha256_round.rs:110–179`, `prover/src/tables/sha256_round.rs:193–221`)

The four functions use triples of right rotations or shifts. In order, σ0 uses (7,18,3), σ1 uses (17,19,10), Σ0 uses (2,13,22), and Σ1 uses (6,11,25). Only the third term of each lowercase function is a logical shift. Bits are numbered from the least significant. A three-bit XOR is $x+y+z - 2(x y+x z+y z)+4x y z$. (`prover/src/tables/sha256_common.rs:87–123`)

#chip-table("sha256round")

== Round constants

SHA256_K has exactly 64 rows. The index and 32-bit constant are preprocessed, and the third column receives round lookups at the claimed multiplicity. (`prover/src/tables/sha256_k.rs:21–60`)

#chip-table("sha256consts")
