#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("cpu32.typ")
#let config = load_config()
#let chip = load_chip("src/cpu32.toml", config)

CPU32 executes delegated word instructions. A live row receives
`(timestamp, pc, half_length)` and looks up its own decode with the word flag
set. It has 38 columns. The CPU retains the PC transition. CPU32 schedules
its two reads and write through MEMW_R at offsets zero, one and two.
`prover/src/tables/cpu32.rs:37`, `prover/src/tables/cpu32.rs:291`,
`prover/src/tables/cpu32.rs:364`, `prover/src/tables/cpu32.rs:465`,
`prover/src/constraints/cpu.rs:230`.

#render_chip_variable_table(chip, config)

= Decode and range

The read, write, ALU, ADD, SUB and activity flags are bits. Reading rs2
forces both immediate words to zero. At the active weight, five single-byte
checks send `(x, 0)`. Eight halfword checks bind the low source words and
the full result.
`prover/src/tables/cpu32.rs:364`, `prover/src/tables/cpu32.rs:433`,
`prover/src/tables/cpu32.rs:614`, `prover/src/tables/cpu32.rs:706`.

#render_constraint_table(chip, config, groups: ("logup", "decode", "assumptions", "range", ))

= Execution and writeback

BYTE_ALU extracts bit 5 of the ALU flags. Signed input operands use the top
bit of their low word to fill the upper word. Unsigned input signs are zero.
Unread source limbs vanish. The second extended operand also includes the
immediate. ADD and SUB use the two carry constraints and other ALU operations
send the extended operands and checked result. The destination always
sign-extends the low 32 bits of the result. The result MSB16 lookup runs
on every active row.
`prover/src/tables/cpu32.rs:474`, `prover/src/tables/cpu32.rs:528`,
`prover/src/tables/cpu32.rs:631`, `prover/src/tables/cpu32.rs:651`.

#render_constraint_table(chip, config, groups: ("mem", "ext", "alu", ))

= Padding

With activity zero the two read enables, write enable, signed flag, result
sign and ALU enable must be zero. These six gates complete the 33 row
equations. The trace uses zero-filled padding. `prover/src/tables/cpu32.rs:206`,
`prover/src/tables/cpu32.rs:594`, `prover/src/tables/cpu32.rs:713`.
