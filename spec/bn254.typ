#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("bn254.typ")

= G1 scalar multiplication

ECALL −17 takes a finite BN254 point $P$ at x11, a 256-bit scalar $K$ at x12 and the operation 1 in x13. It writes $R=[K]P$ at x10. A point is $x$ then $y$, each four little-endian 64-bit words. The 552-column call row reads $P$ at $T$, reads $K$ and the operation at $T+1$, then writes $R$ at $T+2$. These ordered accesses allow overlapping operands. Each operand is 8-aligned and fits in one low 32-bit address range. (`executor/src/bn254.rs:6–29`, `prover/src/tables/bn254.rs:331–373`, `prover/src/tables/bn254.rs:816–896`)

Let $p$ and $r$ be the BN254 field modulus and group order. The row proves $x_P,y_P,x_R,y_R<p$ and uses a 256-bit witness $U$ in `xP² − U = Qx·p` and `yP² − xP·U − 3 = Qy·p`. This places $P$ on $y^2=x^3+3$. It decomposes $K=q r+k$ at 16-bit positions with byte carries and zero boundary carries. Three bits encode $q$ and exclude 6 and 7. The 254 bits of $k$ are zero on padding. A fifth strict bound gives $k<r$. For each strict bound, a checked 16-limb difference and the overflow of an eight-word addition enforce the comparison. (`crypto/ecsm/src/bn254.rs:37–53`, `prover/src/tables/bn254.rs:1058–1169`)

The call sends one BnBit ticket for the leading bit $h$ and receives one per bit position $i$ at weight $k_i$. BnChain uses curve id 1, the two timestamp words, accumulator and base coordinates as 16 halfwords apiece, round and operation. The call seeds $(P,P,h-1,0)$ and drains $(R,P,-1,0)$. A zero reduced scalar has no leading ticket. For $k=1$ the seed balances the drain directly and $R=P$. (`prover/src/tables/bn254.rs:19–34`, `prover/src/tables/bn254.rs:93`, `prover/src/tables/bn254.rs:784–810`, `prover/src/tables/bn254.rs:897–933`)

#chip-table("bn254")

== ECDAS_BN254

A step receives $(A,G,j,o)$, sends $(R,G,j+n-1,n)$ and sends a BnBit ticket for $j$ at weight $n$. MU, $o$ and $n$ are bits. An add cannot request another add, and padding cannot issue a ticket. A double precedes any add for its round. The rank $2j+1-o$ decreases along the chain, so tickets tie the additions to the set bits below $h$. (`prover/src/tables/bn254.rs:19–34`, `prover/src/tables/bn254_steps.rs:398–451`, `prover/src/tables/bn254_steps.rs:540–570`)

For $A=(a,b)$, $G=(g,d)$ and $R=(x,y)$, a double uses `2bm − 3a²` and an add uses `m(g−a) − (d−b)` as the slope residual. The other residuals are `m² − a − v − x` and `m(a−x) − b − y`, where $v=a$ for a double and $v=g$ for an add. Each is an integer multiple of $p$. Incoming coordinates inherit their limb bounds from the chain. Each step bounds its output limbs, slope, quotients and carries. Only the call checks the final representative below $p$. (`prover/src/tables/bn254_steps.rs:5–26`, `prover/src/tables/bn254_steps.rs:413–430`, `prover/src/tables/bn254_steps.rs:571–644`)

Both tables prove these multiples of $p$ two limb positions at a time. Subtract the convolution of $Q$ and $p$ from the residual coefficients $S$. Each pair obeys `S[2i] + 65536·S[2i+1] + carry[i−1] = 2^32·carry[i]` for $i=0$ through 15 with zero boundary carries. The seventeenth quotient halfword is biased by `2^15·MU`, and each internal carry uses `lo + 65536·hi − 2^23·MU`. The checked ranges keep the pair equations within integer range. (`prover/src/tables/bn254.rs:36–48`, `prover/src/tables/bn254.rs:285–324`)

#chip-table("bn254_steps")
