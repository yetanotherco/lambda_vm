#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("ecdas.typ")

= One secp256k1 ladder step

The default ECDAS table uses Halves, with 515 columns, 101 constraints and 242 interactions. The chain tuple contains curve id 0, the two timestamp words, the accumulator and base coordinates as little-endian bytes, the round $j$, and the operation. With weight MU the row receives $(A,G,j,o)$ and sends $(R,G,j+n-1,n)$ at the same key. With weight $n$ it sends the bit ticket for $j$. Here $o=0$ doubles, $o=1$ adds the base, and $n$ selects the next operation. MU, $o$, and $n$ are bits with $o n=0$ and $n(1-"MU")=0$. A double followed by an add stays at the same round. Every other transition decrements the round. (`prover/src/block_whir/format.rs:732`, `prover/src/tables/ecdas.rs:380–391`, `prover/src/tables/ecdas.rs:715–748`, `prover/src/tables/ecdas.rs:1387–1455`, `prover/src/tables/ecdas.rs:1487–1499`)

Write $A=(a,b)$, $G=(g,d)$, $R=(x,y)$ and let $m$ be the slope. The step checks three residuals modulo $p$.
#list(
  [Slope. `2bm − 3a²` for a double, `m(g−a) + b−d` for an add.],
  [Abscissa. `m² − a − v − x`, where $v=a$ for a double and $v=g$ for an add.],
  [Ordinate. `m(a−x) − b − y`.],
)
For each residual $F$ the row proves `F + MU·3p² − q·p = 0`, with a 33-byte quotient. Pairs of little-endian bytes form 16-bit limbs. At each of 32 positions the residual coefficient plus the incoming carry equals $2^16$ times the outgoing carry. Boundary carries are zero. Each of the 31 stored carries is `lo + 65536·hi − 2^23`, including on padding. Padding uses operation 1, zero quotients and high carry parts 128. (`prover/src/tables/ecdas.rs:794–810`, `prover/src/tables/ecdas.rs:1335–1342`, `prover/src/tables/ecdas.rs:1552–1637`)

The range lookups pair the 196 bytes of the round, slope, three quotients and two result coordinates. For each relation they also check 31 low carry limbs and 16 pairs of high bytes, pairing the final byte with zero. The accumulator and base bytes come from the preceding chain message. The Bytes form uses the same step interface and a different carry decomposition. (`prover/src/tables/ecdas.rs:715–723`, `prover/src/tables/ecdas.rs:1348–1429`)

#chip-table("ecdas")
