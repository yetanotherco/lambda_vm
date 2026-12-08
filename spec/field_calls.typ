#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": total_nr_instantiated_columns, get_constraint_interaction_count
#show: book-page("field_calls.typ")

= Prime and quadratic-extension fields

Four calls share one AIR. The table kind fixes the modulus $p$, the halfwords per component $L$, and the component count $c$. In memory a component consists of $L/4$ aligned little-endian 64-bit words. An extension element stores the constant coefficient first, then the coefficient of $u$ with $u^2=-1$. The input may occupy the full storage width. (`executor/src/fp381.rs:6–23`, `prover/src/tables/fp381.rs:87–139`, `prover/src/tables/fp381.rs:178–209`)

#let config = load_config()
#let kinds = (("fp381", -19, 24, 1), ("fp2_381", -20, 24, 2),
              ("fp254", -21, 16, 1), ("fp2_254", -22, 16, 2))
#table(columns: (auto, auto, auto, auto, auto, 1fr),
  table.header([*Table*], [*ECALL*], [*$L$*], [*$c$*], [*Columns*], [*Lookups per row*]),
  ..kinds.map(((file, call, limbs, count)) => {
    let chip = load_chip("/src/" + file + ".toml", config)
    let lookups = chip.constraints.values().flatten().filter(r => r.kind == "interaction")
    (raw(chip.name), [#call], [#limbs], [#count],
     [#total_nr_instantiated_columns(chip, config)],
     [#lookups.map(get_constraint_interaction_count).sum()])
  }).flatten(),
)
The 381-bit field is BLS12-381's base field, and the 254-bit field is BN254's base field. (`executor/src/fp381.rs:49–55`, `executor/src/fp381.rs:103–133`)

x11 points to $X$ read at $T$. x12 points to $Y$ read at $T+1$, when x13 selects multiply (0), add (1), subtract (2) or invert (3). At $T+2$ x10 supplies the address written with $D$. All operands may alias. The register and word messages have weight MU, including the read of $X$ for inversion. The executor requires 8-byte alignment and a single low 32-bit address range per operand. The four operation bits sum to the active bit. (`executor/src/fp381.rs:10–40`, `prover/src/tables/fp381.rs:711–789`, `prover/src/tables/fp381.rs:870–910`)

For multiplication, addition and subtraction, component $i$ proves $N_i=Q_i p+D_i$ where $N$ is the selected operation over the integers. Extension multiplication uses $(x_0 y_0-x_1 y_1,x_0 y_1+x_1 y_0)$. For inversion the relation is instead `(D·Y)[i] − [i=0] = Q[i]·p`. It admits precisely nonzero residues of $Y$. Canonical output requires $0<=D_i<p$ in every case. (`prover/src/tables/fp381.rs:5–23`, `prover/src/tables/fp381.rs:910–975`)

Each component uses $L+1$ quotient limbs, with bias `2^15·MU` in the top limb. At each of $2L$ positions a residual coefficient plus the incoming carry equals $2^16$ times the outgoing carry. Boundary carries are zero. Internal carries split as `lo + 65536·hi − 2^23·MU`. The bounds keep the residuals below $2^40$ in magnitude. A separate word addition proves `p·MU + SUB = D + 2^(16L)·MU` per component. Intermediate carries are bits, the last equals MU, and SUB fits in $L$ limbs. These bounds give the unique reduced result. (`prover/src/tables/fp381.rs:12–23`, `prover/src/tables/fp381.rs:790–812`, `prover/src/tables/fp381.rs:933–996`)
