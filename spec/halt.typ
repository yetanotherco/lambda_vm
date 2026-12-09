#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("halt.typ")
#let config = load_config()
#let chip = load_chip("src/halt.toml", config)

HALT has one row and four columns. Its ECALL receiver binds the timestamp
and syscall number 93. The row sends 31 register requests at $2^32-1$.
Registers x1 through x9 and x11 through x31 receive zero. The x10 request
requires the old value to be zero and writes zero, enforcing a successful exit.
`prover/src/tables/halt.rs:18`, `prover/src/tables/halt.rs:42`,
`prover/src/tables/halt.rs:182`.

#render_chip_variable_table(chip, config)

= Final PC

At one tick past the exit instruction, HALT consumes the CPU's next PC on
x255 and produces the sentinel value one on the same key and timestamp.
Padding can then carry the sentinel to REGISTER's final time. The ECALL,
register requests and PC pair give 34 interactions.
`prover/src/tables/halt.rs:139`, `prover/src/tables/cpu.rs:75`,
`prover/src/tables/register.rs:279`.

#render_constraint_table(chip, config, groups: ("lookup", "all", ))
