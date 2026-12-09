#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("shift.typ")
#let config = load_config()
#let chip = load_chip("src/shift.toml", config)

SHIFT receives one operation per active row. A full-width shift uses the low
six bits of the count and a word shift uses the low five. ARE_BYTES checks the
bottom two count bytes together on every row. On active rows, IS_HALF checks
the rest of the low count word and each of the four input limbs. The high
count word travels in the ALU tuple.
`prover/src/tables/shift.rs:32`, `prover/src/tables/shift.rs:399`,
`prover/src/tables/shift.rs:611`, `prover/src/tables/shift.rs:663`.

#render_chip_variable_table(chip, config)

= Bit shift

The direction bit selects right shift. Its complement within the activity
weight selects left shift. BYTE_ALU extracts the intra-halfword shift or its
complement modulo 16. ZERO identifies a zero shift. MSB16 supplies the top
input bit on signed rows, and the unsigned gate forces the extension to zero.
Both the zero-shift flag and the activity weight are unconditionally boolean.
`prover/src/tables/shift.rs:463`, `prover/src/tables/shift.rs:863`,
`prover/src/tables/shift.rs:924`.

#render_constraint_table(chip, config, groups: ("input", "left_flag", "is_negative", "bit_shift", ))

= Halfword placement

For a nonzero bit shift HWSL splits each shifted input limb into a low
halfword and a carry. A fifth HWSL lookup shifts the fill limb. At a zero
bit shift the row places the original limbs directly. Four bit selectors
with sum one encode the whole-halfword displacement. The mask on the count
binds this displacement. Combining the selected limbs gives the low and high
output words. The row has 22 arithmetic constraints.
`prover/src/tables/shift.rs:551`, `prover/src/tables/shift.rs:755`,
`prover/src/tables/shift.rs:773`, `prover/src/tables/shift.rs:863`.

#render_constraint_table(chip, config, groups: ("intra_limb_shift", "limb_shifting", "lookups", ))

= Padding

The trace sets the zero-shift flag to one and all other stored fields to zero.
`prover/src/tables/shift.rs:449`.
