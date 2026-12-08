#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("dvrm.typ")
#let config = load_config()
#let chip = load_chip("src/dvrm.toml", config)

DVRM receives quotient and remainder requests for the same numerator,
denominator and signed mode. A single unconditional ARE_BYTES lookup checks
their two counts. Their sum gates the range checks on all four halfwords of
each input, quotient, remainder and low difference. Sign extraction instead
uses the signed flag. The row has 34 columns and 19 arithmetic equations.
`prover/src/tables/dvrm.rs:26`, `prover/src/tables/dvrm.rs:257`,
`prover/src/tables/dvrm.rs:368`, `prover/src/tables/dvrm.rs:465`,
`prover/src/tables/dvrm.rs:1065`, `prover/src/tables/dvrm.rs:1149`.

#render_chip_variable_table(chip, config)

= Quotient and remainder

Four carries relate the extended values through `n = (n − r) + r`.
Two MUL lookups bind both halves of the product `d × q` to the extended
difference. A nonzero remainder must have the numerator's sign. Conditional
negation gives the unsigned magnitudes for the LT check, whose result must
equal one minus the divide-by-zero indicator.
`prover/src/tables/dvrm.rs:518`, `prover/src/tables/dvrm.rs:562`,
`prover/src/tables/dvrm.rs:620`, `prover/src/tables/dvrm.rs:1022`,
`prover/src/tables/dvrm.rs:1071`.

#render_constraint_table(chip, config, groups: ("range", "defs", "sign_equality", "abs_diff", "n_sub_r", "equality", ))

= Exceptional results

A ZERO lookup on the denominator limb sum selects division by zero. It
forces all quotient limbs to 65535, and the product relation gives `r = n`.
The signed minimum divided by minus one sets the overflow bit. In that case
MUL treats the quotient as unsigned, admitting the bit pattern for the
minimum signed result, with remainder zero. The ALU dispatch returns the
selected quotient or remainder.
`prover/src/tables/dvrm.rs:818`, `prover/src/tables/dvrm.rs:874`,
`prover/src/tables/dvrm.rs:907`, `prover/src/tables/dvrm.rs:1112`,
`prover/src/tables/dvrm.rs:1149`.

#render_constraint_table(chip, config, groups: ("overflow", "div_by_zero", "output", ))
