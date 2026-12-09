#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("page_w.typ")
#let config = load_config()

A page spans $2^18$ bytes and has $2^15$ word rows. Row `offset` supplies
the key `(base_lo + 8 × offset, base_hi)`. The base is aligned to the entire
table span, which divides $2^32$, so this addition fits the low word.
Each row receives the initial token at time zero and sends the final token.
`prover/src/tables/page.rs:10`, `prover/src/tables/page_w.rs:25`, `prover/src/tables/page_w.rs:217`, `prover/src/tables/page_w.rs:672`.

= Program pages (PAGE_W)

The four initial halfwords are little-endian. The verifier derives them from
program bytes with zero fill and preprocesses them together with the offset.
The two final words and final timestamp are witness columns.
`prover/src/tables/page_w.rs:36`, `prover/src/tables/page_w.rs:307`, `prover/src/tables/page_w.rs:604`, `prover/src/tables/page_w.rs:672`.

#let chip = load_chip("src/page_w.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

= Page runs

The default maximum run has 16 pages. From the strictly increasing page list,
keep each nonzero program page separate. Within each contiguous run of zero
pages or private pages take the largest aligned power-of-two block that fits
the remaining run and the configured cap. An offset counts words from the
start of its block. A run limit of zero in the log-size parameter selects
individual PAGE_W tables for every page. In that form a private page follows
the PAGE_P relations below and has only its offset preprocessed.
`prover/src/block_whir/format.rs:311`, `prover/src/block_whir/format.rs:733`, `prover/src/tables/page_w.rs:192`, `prover/src/tables/page_w.rs:235`, `prover/src/tables/page_w.rs:638`.

== Zero pages (PAGE_Z)

The initial value is the constant zero. Only the offset is preprocessed.
The final word pair and timestamp complete the four-column row.
`prover/src/tables/page_w.rs:432`, `prover/src/tables/page_w.rs:723`.

#let chip = load_chip("src/page_z.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

== Private pages (PAGE_P)

The offset is preprocessed. The four initial halfwords are witness columns,
each checked by one `IS_HALF` send at unit weight on every row. The token packs
each adjacent pair into a 32-bit word. The final columns and the two token
interactions have the same form as on a program page.
`prover/src/tables/page_w.rs:53`, `prover/src/tables/page_w.rs:638`, `prover/src/tables/page_w.rs:672`, `prover/src/tables/page_w.rs:723`.

#let chip = load_chip("src/page_p.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)
