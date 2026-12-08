#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("bytewise.typ")
#let config = load_config()
#let chip = load_chip("src/bytewise.toml", config)

BYTEWISE unpacks both operands and the result into eight little-endian bytes.
Each lane sends a BYTE_ALU lookup with the same operation selector. The ALU
receiver packs each group of eight into a pair of 32-bit words. Identical
operations may share a row. A tenth lookup, ARE_BYTES on the count and zero,
runs at weight one even on padding.
`prover/src/tables/bytewise.rs:30`, `prover/src/tables/bytewise.rs:106`,
`prover/src/tables/bytewise.rs:153`, `prover/src/tables/types.rs:623`.

#render_chip_variable_table(chip, config)

= Lookup relations

The eight byte results and their range checks come from the fixed byte table.
There are no row arithmetic equations.
`prover/src/tables/bytewise.rs:153`, `prover/src/tables/bitwise.rs:1089`, `prover/src/table_airs.rs:315`.

#render_constraint_table(chip, config, groups: ("all", ))
