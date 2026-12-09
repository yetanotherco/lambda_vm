#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("bitwise.typ")
#let config = load_config()
#let chip = load_chip("src/bitwise.toml", config)

The fixed table enumerates $2^20$ rows. Index $x + 256y + 65536z$ selects
two bytes and a four-bit shift. Eleven preprocessed columns hold the inputs,
the three byte logic results, the two sign bits, the zero test and the two
halfword-shift outputs. The other ten columns count requests for these
relations and the range checks.
`prover/src/tables/bitwise.rs:45`, `prover/src/tables/bitwise.rs:93`,
`prover/src/tables/bitwise.rs:116`.

#render_chip_variable_table(chip, config)

= Lookup relations

Each receiver takes its own count. BYTE_ALU selects AND, OR or XOR with
operation codes 0, 1 or 2. ARE_BYTES checks two bytes with a single lookup.
A caller checks one byte by sending it paired with zero. The 16- and 20-bit
checks use the packed row index components.
`prover/src/tables/bitwise.rs:942`, `prover/src/tables/types.rs:244`,
`prover/src/tables/types.rs:690`.

#render_constraint_table(chip, config, groups: ("contributions", ))
