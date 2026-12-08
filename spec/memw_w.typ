#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("memw_w.typ")
#let config = load_config()

MEMW_W receives one accelerator request per active row. The leading message
kind selects a write (1) or an access (0). A write carries the new word. An
access carries both words, equal for a read. Both kinds consume the old RAM
token and produce the new one at the request's address and timestamp. A write
obtains the old value from the consumed token alone.
`prover/src/tables/word_memory.rs:20`, `prover/src/tables/word_memory.rs:67`, `prover/src/tables/word_memory.rs:86`, `prover/src/tables/memw_w.rs:220`.

The two message selectors and their sum are bits. Their sum gates both
timestamp-limb checks and both word tokens. Padding sets both selectors to
zero. The caller supplies canonical new halves. The page and word chain fixes
the alignment and the old halves.
`prover/src/tables/memw_w.rs:21`, `prover/src/tables/memw_w.rs:184`, `prover/src/tables/memw_w.rs:253`, `prover/src/tables/word_memory.rs:15`, `prover/src/tables/word_memory.rs:140`.

#let chip = load_chip("src/memw_w.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)
