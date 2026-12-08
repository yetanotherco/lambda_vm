#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("ecrec.typ")

= Public-key recovery

ECALL −12 recovers a secp256k1 public key. At $T$ the row reads the 64-byte signature $r,s$ at x11. At $T+1$ it reads the 32-byte hash $z$ at x12 and the requested parity bit from x13. At $T+2$ it writes nine aligned words at x10. The first 64 bytes encode the key's $x$ and $y$, in that order, each big-endian. The last word holds status in byte 0 with seven zero bytes. Inputs use the same big-endian integer encoding. The word messages pack each eight memory bytes into two little-endian 32-bit limbs. ECREC_W adds 80 byte-pair lookups at MU on $r,s,z,x_Q,y_Q$. (`prover/src/tables/ecrec.rs:914–1058`, `prover/src/tables/ecrec_w.rs:114–182`)

On an active row status is `1 − OK + NQR + 2·INF`. Status 0 supplies the recovered key. Status 1 supplies a zero key and permits a bail on any input. The caller must compute recovery in software. Status 2 supplies a zero key and proves one of the two cases below. The wrapper binds STATUS with one equation in addition to the 1,155 recovery constraints. (`prover/src/tables/ecrec.rs:3–17`, `prover/src/tables/ecrec.rs:1379–1416`, `prover/src/tables/ecrec_w.rs:185–204`)

== Scalars and curve point

Let $p$ be the secp256k1 field modulus and $N$ the group order. On OK, bounds and zero lookups give $0<r,s<N$, $0<=u_1<N$ and $0<u_2<N$. Three integer identities give `r·w − 1 = qw·N`, `z·w + u1 = qz·N` and `s·w − u2 = qu·N`. The 256 bits of each scalar also supply the ladder's bit multiplicities. Z0 is set exactly when $u_1=0$ on a computed row. (`crypto/ecsm/src/lib.rs:40–51`, `prover/src/tables/ecrec.rs:1117–1146`, `prover/src/tables/ecrec.rs:1366–1393`, `prover/src/tables/ecrec.rs:1574–1647`)

For $R=(r,y_R)$ the two curve identities on OK are `r² − x2 = q0·p` and `yR² + p² − r·x2 − 7 = q1·p`. The bound on $y_R$ and `byte0(yR) = 2H + PAR` select the requested root. Under NQR the signs of `x2` in the first equation and 7 in the second reverse. This gives $y_R^2 equiv -(r^3+7) mod p$. Here −1 is a nonsquare and the curve has no point of order two. NQR thus certifies that $r$ cannot be the $x$ coordinate. The curve byte and carry checks have weight OK + NQR. The scalar checks have weight OK. The carry equations use 64 base-256 positions with terminal carry zero. Each strict bound uses a 256-bit subtraction witness and eight word carries, ending in one. (`prover/src/tables/ecrec.rs:41–48`, `prover/src/tables/ecrec.rs:1060–1115`, `prover/src/tables/ecrec.rs:1454–1542`, `prover/src/tables/ecrec.rs:1597–1653`)

== Obtaining the key

At key $T$, ECREC_W seeds and drains the ECDAS ladder for $A=u_1 G$ at weight OK − Z0. At $T+1$ it does the same for $B=u_2 R$ at weight OK. For each ladder it sends the ticket for the leading set bit and receives one ticket per scalar bit at that bit's value. The initial accumulator is the base, at the round just below the leading bit. The drain is at round −1 and operation 0. The CPU's timestamp stride of four separates the two ladders and the finishing operation from the next call. (`prover/src/tables/ecrec.rs:50–55`, `prover/src/tables/ecrec.rs:1147–1248`)

Under Z0 the output is $B$. Otherwise a finite result uses one ECDAS step at $T+2$ with weight OK − Z0 − INF. For a chord, an inverse witness on the eight word differences ensures distinct canonical $x$ coordinates. For DBL the inputs agree byte for byte and the step doubles $A$. For INF the inputs have equal $x$ and their $y$ coordinates sum to $p$ over the integers. Their sum is infinity, so that row writes status 2 and skips the finishing step. The result coordinates on a computed row are bounded below $p$. (`prover/src/tables/ecrec.rs:29–39`, `prover/src/tables/ecrec.rs:1247–1282`, `prover/src/tables/ecrec.rs:1389–1416`, `prover/src/tables/ecrec.rs:1648–1738`)

#chip-table("ecrec_w")
