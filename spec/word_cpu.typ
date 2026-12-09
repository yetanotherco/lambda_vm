#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("word_cpu.typ")
#let config = load_config()

The CPU sends `(T, 0, address_lo, address_hi, value_lo, value_hi, flags,
result_lo, result_hi)` on `MemoryOp`. A load supplies zero for the source value.
A store supplies zero for the result. Flags encode the store bit at bit 0,
signed load at bit 1, and widths 2, 4 and 8 at bits 2, 3 and 4. An active row
receives the dispatch at weight one. Its word tokens and checked step limbs
follow the memory argument. Padding sets the access multiplicity to zero.
`prover/src/tables/word_cpu.rs:27`, `prover/src/tables/word_cpu.rs:92`, `prover/src/tables/word_memory.rs:140`, `prover/src/tables/cpu.rs:1168`.

#table(columns: (auto, auto, 1fr),
  table.header([*Load*], [*Store*], [*Byte window*]),
  [`MEM_LOAD8`], [`MEM_STORE8`], [Eight bytes at offset zero.],
  [`MEM_LOADW`], [`MEM_STOREW`], [One, two or four bytes that fit in one word.],
  [`MEM_LOAD2W`], [`MEM_STORE2W`], [Two, four or eight bytes that cross into the next word.],
)

For a partial or crossing access the eight offset selectors are bits and sum
to the activity bit. Subtracting the selected offset from the dispatched low
address must give an aligned page key. A crossing row has an independent
previous timestamp for each word. Its second key adds eight and propagates a
bit carry to the high word. A carry requires first low key $2^32-8$. At that
key, only the carry gives a canonical second low word. A second word beyond
the 64-bit address space has no page token.
`prover/src/tables/word_cpu.rs:60`, `prover/src/tables/word_cpu.rs:131`, `prover/src/tables/word_cpu.rs:143`, `prover/src/tables/word_cpu.rs:248`.

= Aligned eight-byte loads

The address itself is the word key. The result is the consumed token's value.
The row produces the same value at $T$. Its only arithmetic constraint makes
the access weight a bit.
`prover/src/tables/mem_load8.rs:17`, `prover/src/tables/mem_load8.rs:162`, `prover/src/tables/mem_load8.rs:193`.

#let chip = load_chip("src/mem_load8.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

= Aligned eight-byte stores

The source is four checked halfwords. Their two packed halves are both the
dispatch value and the new token value. The consumed token supplies the old
word. The access weight is a bit.
`prover/src/tables/mem_store8.rs:22`, `prover/src/tables/mem_store8.rs:198`, `prover/src/tables/mem_store8.rs:241`.

#let chip = load_chip("src/mem_store8.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

= Loads within one word

Four byte-pair lookups bind all eight memory bytes. The offset selects the low
result bytes. The width flags exclude positions where the selected bytes would
cross. MSB8 reads the top selected byte at the weight for that width. Every
byte above the width equals 255 times the signed flag times that top bit.
The high result word encodes four such bytes.
`prover/src/tables/mem_loadw.rs:23`, `prover/src/tables/mem_loadw.rs:247`, `prover/src/tables/mem_loadw.rs:314`, `prover/src/tables/word_cpu.rs:265`.

#let chip = load_chip("src/mem_loadw.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

= Stores within one word

Four byte-pair lookups check the old word and two check the low source word.
The high source word passes through the dispatch. For each output half, the
row adds the selected byte differences to the old half at their little-endian
weights. Only bytes inside the store window change.
`prover/src/tables/mem_storew.rs:24`, `prover/src/tables/mem_storew.rs:232`, `prover/src/tables/mem_storew.rs:275`, `prover/src/tables/word_cpu.rs:280`.

#let chip = load_chip("src/mem_storew.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

= Loads across two words

The width flags sum to the access bit. The two-byte case requires offset seven,
the four-byte case offset five through seven, and the eight-byte case any
nonzero offset. Both words pass through unchanged. The result selects bytes
from their concatenation. MSB8 checks the top selected byte for the two- and
four-byte widths. An eight-byte load uses all eight result bytes directly.
`prover/src/tables/mem_load2w.rs:28`, `prover/src/tables/mem_load2w.rs:280`, `prover/src/tables/mem_load2w.rs:351`, `prover/src/tables/word_cpu.rs:265`.

#let chip = load_chip("src/mem_load2w.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

= Stores across two words

The same crossing windows apply. Eight byte-pair lookups check the two old
words and four check the source. Placement equations for all four output halves
replace the selected bytes. Both new tokens use the dispatch timestamp.
`prover/src/tables/mem_store2w.rs:28`, `prover/src/tables/mem_store2w.rs:275`, `prover/src/tables/mem_store2w.rs:347`, `prover/src/tables/word_cpu.rs:280`.

#let chip = load_chip("src/mem_store2w.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)
