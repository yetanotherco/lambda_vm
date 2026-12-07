#import "/book.typ": book-page, todo

#show: book-page("ecrec.typ")

#let ecrec = raw("ECREC")
#let ecdas = raw("ECDAS")

The ECDSA recovery accelerator returns the secp256k1 public key of a signature
in one call: given $(r, s)$, the message hash $z$ and the parity of $R$'s $y$, the
key $Q = r^(-1) (s R - z G) = u_1 G + u_2 R$ with $u_1 = -z r^(-1)$ and
$u_2 = s r^(-1) mod N$. It reuses the elliptic-curve machinery of the `ECSM`
call: the two scalar multiplications are two double-and-add chains of #ecdas
rows, and the final step is one more #ecdas row: a chord $A + B$, or the
doubling of $A$ when $A = B$. When $u_1 = 0$ there is no first chain and no
final step: the key is $B$. When no key exists the chip proves that instead:
$A = -B$ (the key at infinity), or $r$ is no curve point's $x$. The #ecrec chip
proves the scalar arithmetic modulo $N$, the decompression of $R$, and binds the
#ecdas conversations to the call.

#todo[
  No `src/ecrec.toml` yet: the listings below are prose, and the code
  (`prover/src/tables/ecrec.rs`) is the reference.
]

= The call

ECALL number $-12$ (`u64::MAX - 11`).

/ `x10`: address of the output, 72 bytes: $Q_x$ and $Q_y$ (32 bytes each,
  big-endian), then a status doubleword (little-endian).
/ `x11`: address of the signature $r || s$, 64 bytes, each big-endian.
/ `x12`: address of the hash $z$, 32 bytes, big-endian.
/ `x13`: the parity of $R$'s $y$ (0 or 1), as a value.

Status 0: the output holds the key. Status 2: no key exists, proven; the key
bytes are zero. Status 1: the call *bailed*; the key bytes are zero and the
caller recovers the key another way. A bail proves nothing and needs nothing
proven: the caller's own path decides. The executor answers status 2 when $r$
is not the $x$ of a curve point or when $u_1 G = -u_2 R$ ($Q$ at infinity), and
bails exactly when $r$ or $s$ is not in $[1, N)$. It computes the key for
$z equiv 0 mod N$ ($Q = u_2 R$) and for $u_1 G = u_2 R$ ($Q = 2 u_1 G$). It
stops with an error when `x13` is
above 1, or when an address's low
32-bit limb plus its operand's last offset (71, 63, 31) reaches $2^32$. The
signature and hash regions may overlap: the signature is read at $T$ and the
hash at $T + 1$, both as memory holds them.
It also stops with an error when any of the three addresses (`x10`, `x11`,
`x12`) is not a multiple of 8, under every memory format. The guest wrapper
takes its software path for such buffers, so a guest built before this rule
must be rebuilt.

= #ecrec

One row per call, all-zero padding rows ($mu = 0$). $"OK"$ is a bit with
$"OK" <= mu$; $mu - "OK" + "NQR" + 2 "INF"$ is the status byte written. Every
relation below is multiplied by $"OK"$, and every range check is sent with
multiplicity $"OK"$, except the two curve relations on $(r, y_R)$ and their
checks, which hold under $"OK" + "NQR"$.
Two flags say how a computed row finishes: $Z_0$ ($u_1 = 0$) and $"DBL"$
($A = B$). $Z_0 (1 - "OK") = 0$; on a computed row $Z_0$ is the `Zero`
table's answer for $u_1$, so it is a bit. $"DBL"$ is a bit because a nonzero
$"DBL"$ forces $x_A = x_B$, and then the inverse witness below makes
$"DBL" = "OK" - Z_0 - "INF"$. $"INF"$ ($A = -B$) is a bit by a constraint, and
$"INF" (1 - "OK" + Z_0) = 0$ puts it only on a computed row without $Z_0$, so
there $"DBL" = 0$. Neither may be left to the $y$ sum below: off a computed row
$y_A$, $y_B$ are no chain's answer and nothing checks their bytes, and
$"INF" = -1$, $"DBL" = 1$ would write status 0 with a key of the prover's
choice. $"NQR"$ (no curve $x$) is a bit by a constraint, and
$"NQR" (1 - mu + "OK") = 0$ puts it only on a written row that did not compute
the key, so the status is 0, 1 or 2 and a padding row holds $"NQR" = 0$.

== Memory

$r$, $s$ (eight doubleword reads) and the `x11` register at $T$; `x12`, `x13`
(whose value must be $("PAR", 0)$) and $z$ (four reads) at $T + 1$; `x10` and
the nine output doubleword writes at $T + 2$. A big-endian memory byte $m$ of a
value is its little-endian limb $31 - m$, a column permutation.

== Relations, under OK

Byte-limb convolutions with 64 carries and a closing carry of zero, as `ECSM`'s:

- $r w - 1 - q_w N = 0$: $w = r^(-1)$;
- $z w + u_1 - q_z N = 0$: $u_1 = -z w$ ($z$ as read, unreduced);
- $s w - u_2 - q_u N = 0$;
- $x_2 = r^2 mod p$ and $y_R^2 + p^2 - r x_2 - 7 - q_1 p = 0$: $R = (r, y_R)$
  is on the curve; under $"NQR"$ the signs of $x_2$ and of 7 switch:
  $r^2 + x_2 - q_0 p = 0$ and $y_R^2 + p^2 - r x_2 + 7 - q_1 p = 0$, so
  $y_R^2 equiv -(r^3 + 7)$;
- $y_R[0] = 2 H + "PAR"$ with $H$ a byte: the requested root.

$u_1$ and $u_2$ are 256 bit columns each (all zero unless $"OK"$). Bounds by
the overflow-carry chains: $r, s, u_1, u_2 < N$ and
$y_R, x_A, x_B, Q_x, Q_y < p$; $r, s, u_2 eq.not 0$ by `Zero` lookups, and
$u_1$'s `Zero` lookup answers $Z_0$. With $d_c$ the eight 32-bit word
differences of $x_B - x_A$ and witnesses $"DINV"_c$,
$sum_c d_c "DINV"_c = "OK" - Z_0 - "DBL" - "INF"$: a chord needs
$x_A eq.not x_B$. Byte for byte, $Z_0 (Q_i - B_i) = 0$,
$"DBL" (A_i - B_i) = 0$ and $"INF" (x_(A,i) - x_(B,i)) = 0$; under $"INF"$ the
eight 32-bit word carries of $y_A + y_B - p$ are bits and the last is zero.
On a bail and on status 2, $(mu - "OK" + "INF") dot Q_i = 0$ for every key
byte.

== The three conversations

- First chain $A = u_1 G$ at key $T$: seed $[0, T, G, G, ell_1 - 1, 0]$,
  drain $[0, T, A, G, -1, 0]$, the top bit $[T, ell_1]$ self-sent, each with
  multiplicity $"OK" - Z_0$; `Bit` receives $[T, i]$ with multiplicity
  $u_(1,i)$ (all zero under $Z_0$).
- Second chain $B = u_2 R$ at key $T + 1$, the same shape on $R = (r, y_R)$,
  with multiplicity $"OK"$.
- Final step at key $T + 2$, multiplicity $"OK" - Z_0 - "INF"$: send
  $[0, T + 2, A, B, 0, 1 - "DBL"]$, receive $[0, T + 2, Q, B, -1, 0]$: one
  #ecdas row, a chord ($"op" = 1$) or the doubling of $A$ ($"op" = 0$, which
  reads $A$ and $lambda$ only and passes $B$ through).

= Soundness

Under $"OK"$, $R$ is the curve point with $x = r$ and the requested parity;
$u_1, u_2$ are the reduced scalars of $(r, s, z)$; each chain is the
double-and-add of its scalar on its point, non-degenerate by `ECSM`'s argument
($0 < u < N$, prime order). Under $Z_0$, $u_1 = 0$ forces $z equiv 0 mod N$
($w$ is invertible), so $Q = u_2 R = B$. Otherwise the chord is non-degenerate
by $x_A eq.not x_B$ on canonical $x_A, x_B$, and the doubling by $y_A
eq.not 0$ ($A$ is a point of a group of odd order), with $A = B$ byte for byte:
$A = -B$ cannot claim it, since $y_A = y_B$ and $y_A + y_B equiv 0$ give
$y_A equiv 0$. A doubling row that asked for a next bit would send `Bit` at
$T + 2$, which nothing receives. The key is canonical.

Status 2 is proven. Under $"INF"$, $y_A + y_B = p$ over the integers with both
below $2^256$ and neither $equiv 0$ puts both in $(0, p)$ with
$y_B = p - y_A$; with $x_A = x_B$ that is $B = -A$, so $Q$ is the point at
infinity. Under $"NQR"$, $p equiv 3 mod 4$ makes $-1$ a non-square and
$r^3 + 7$ is never 0 (no point has $y = 0$: the group has odd order), so
$-(r^3 + 7)$ is a square exactly when $r^3 + 7$ is not: no point has
$x = r$. The claim needs nothing of $s$ or $z$; the guest checks $r, s$ in
range before the call, so status 2 always stands for the software path's
"recovery failed". The keys
$T, T + 1, T + 2$ cannot meet another call's: every ECALL timestamp is a
multiple of 4, because the CPU's preprocessed timestamp column holds $4 (i + 1)$
and each CPU table adds its base $4 dot S_k$, four times the rows of the tables
before it, which the verifier computes from the heights (the offsets 1 and 2 are
checked against the stride 4 when the prover is built), every #ecdas row
inherits its key from a seed, and only `ECSM`, #ecdas and #ecrec use the `Ecdas`
and `Bit` buses. Without the offset of the second chain, the two chains' `Bit`
messages would be one multiset and a prover could swap their scalars.
