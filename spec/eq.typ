#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("eq.typ")
#let config = load_config()
#let chip = load_chip("src/eq.toml", config)

EQ receives two 64-bit operands and returns equality, optionally inverted,
as a low-word bit with high word zero. Each operation gets its own row with
unit weight. The fifth arithmetic constraint makes the multiplicity a bit.
Padding has weight zero.
`prover/src/tables/eq.rs:38`, `prover/src/tables/eq.rs:117`,
`prover/src/tables/eq.rs:163`, `prover/src/tables/eq.rs:257`.

#render_chip_variable_table(chip, config)

= Equality

For canonical operand words, subtract the second operand from the first with two carry checks. Four
checked halfwords represent the difference. Their sum fits in 20 bits and
vanishes exactly when the operands agree. ZERO supplies the equality bit
and the final equation applies the optional inversion.
`prover/src/tables/eq.rs:163`, `prover/src/tables/eq.rs:248`,
`prover/src/constraints/templates.rs:323`.

#render_constraint_table(chip, config, groups: ("all", ))
