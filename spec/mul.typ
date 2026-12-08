#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("mul.typ")
#let config = load_config()
#let chip = load_chip("src/mul.toml", config)

MUL computes the low 128 bits of the product of two independently signed
or unsigned 64-bit operands. Distinct counts serve low- and high-result
requests. An unconditional ARE_BYTES lookup bounds each count to 255. The
sum gates the operand, result and carry range checks. Sign lookups run at
their respective signed flags.
`prover/src/tables/mul.rs:57`, `prover/src/tables/mul.rs:296`,
`prover/src/tables/mul.rs:396`, `prover/src/tables/mul.rs:438`.

#render_chip_variable_table(chip, config)

= Product

The sign bits extend each four-halfword operand to eight halfwords. Four
raw products collect the limb convolutions in adjacent pairs of radix-$2^16$
positions. Subtracting each packed output word, with the previous carry
added, and dividing by $2^32$ gives the next carry. IS_B20 bounds each of
the four carries. The ALU selector distinguishes low and high result halves.
`prover/src/tables/mul.rs:512`, `prover/src/tables/mul.rs:688`,
`prover/src/tables/mul.rs:754`, `prover/src/tables/mul.rs:839`.

#render_constraint_table(chip, config, groups: ("def", "prod", "lookup", ))
