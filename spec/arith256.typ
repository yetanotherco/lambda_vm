#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("arith256.typ")

= Three integer operations

Each call occupies one row. Each 256-bit memory value is four aligned little-endian 64-bit words and stays within the low 32-bit address range of its pointer. Each word message adds its byte offset to the pointer's low word. The row splits each word into four checked 16-bit limbs. (`executor/src/arith.rs:5–53`, `prover/src/tables/arith256.rs:493–514`, `prover/src/tables/arith256_wide.rs:334–411`, `prover/src/tables/arith256_div.rs:333–411`)

== ARITH256

ECALL −13 reads $Y$ from x11 at $T$, reads the modulus $M$ from x12 and the operation from x13 at $T+1$, then replaces $X$ at x10 with $D$ at $T+2$. Any operands may alias. The three operation bits sum to MU and encode x13 as `add + 2·sub`. The selected numerator $N$ is $X Y$, $X+Y$, or $X+M-Y$ for operations 0, 1 or 2. The row proves $N=Q M+D$ with $0<=D<M$. The unsigned 17-limb quotient requires $Q<2^272$. A zero modulus, a negative subtraction numerator and a quotient exceeding that bound cannot produce a row. (`executor/src/arith.rs:21–34`, `prover/src/tables/arith256.rs:514–607`, `prover/src/tables/arith256.rs:699–772`)

#chip-table("arith256")

== ARITH256_WIDE

ECALL −14 reads $X$ at x12 at $T$ and $Y$ at x13 at $T+1$. At $T+2$ it replaces $C$ at x10 with $L$ and $E$ at x11 with $H$. It proves $X Y+C+E=H dot 2^256+L$. Each of the six values has 16 limbs. The two output regions must be disjoint, and either input may overlap an output. The largest possible sum is $2^512-1$. (`executor/src/arith.rs:36–44`, `prover/src/tables/arith256_wide.rs:334–405`, `prover/src/tables/arith256_wide.rs:448–500`)

#chip-table("arith256_wide")

== ARITH256_DIV

ECALL −15 reads $M$ at x12 at $T+1$. At $T+2$ it replaces the high dividend at x10 with the quotient $Q$, and the low dividend at x11 with the remainder $D$. The equation is `Nhi·2^256 + Nlo = Q·M + D` with $D<M$. The quotient must fit in 256 bits, so $N_"hi"<M$. The two destinations must be disjoint and $M$ may overlap either. (`executor/src/arith.rs:46–53`, `prover/src/tables/arith256_div.rs:333–403`, `prover/src/tables/arith256_div.rs:441–511`)

#chip-table("arith256_div")

== Integer equalities

In all three tables let $S_k$ be limb coefficient $k$ of the stated left side less its right side, expanding products by convolution. At positions 0 through 31 the constraint is `S[k] + carry[k−1] = 65536·carry[k]`, with the two boundary carries zero. The 31 internal carries use `lo + 65536·hi − 2^23·MU` with a checked halfword and byte. The coefficient and carry bounds keep each residual below the field modulus in magnitude. Summing with weights $2^(16k)$ proves the integer identity. For modular operations and division a separate eight-word carry chain proves `M + SUB = D + 2^256` on active rows. SUB has 16 checked limbs, seven carries are bits and the last carry equals MU. (`prover/src/tables/arith256.rs:32–61`, `prover/src/tables/arith256.rs:595–624`, `prover/src/tables/arith256_div.rs:23–28`, `prover/src/tables/arith256_wide.rs:21–34`)
