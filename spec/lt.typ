#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("lt.typ")
#let config = load_config()
#let chip = load_chip("src/lt.toml", config)

LT compares two 64-bit operands as signed or unsigned integers and optionally
inverts the result. A row can answer up to 255 identical requests.
A unit-weight ARE_BYTES lookup bounds its multiplicity, including on padding.
`prover/src/tables/lt.rs:43`, `prover/src/tables/lt.rs:184`,
`prover/src/tables/lt.rs:331`, `prover/src/tables/types.rs:623`.

#render_chip_variable_table(chip, config)

= Comparison

Two bit carries bind the four-halfword difference to the operands. The high
carry gives unsigned less-than. MSB16 checks each operand's top halfword
and supplies its sign bit. The signed relation combines those signs with the
unsigned carry, then the invert bit selects the comparison or its complement.
The ALU result has high word zero.
`prover/src/tables/lt.rs:243`, `prover/src/tables/lt.rs:400`,
`prover/src/tables/lt.rs:443`.

#render_constraint_table(chip, config, groups: ("range", "sub", "defs", "output", ))
