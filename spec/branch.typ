#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("branch.typ")
#let config = load_config()
#let chip = load_chip("src/branch.toml", config)

BRANCH returns the aligned branch target. The JALR selector chooses the
register base or the current PC. The caller supplies canonical operand words. Two gated carry pairs check the sum of the
chosen base and the offset. BYTE_ALU clears the low bit with mask 254.
Three halfword checks and the low bytes bind the packed target.
`prover/src/tables/branch.rs:44`, `prover/src/tables/branch.rs:243`,
`prover/src/tables/branch.rs:390`, `prover/src/tables/branch.rs:443`.

#render_chip_variable_table(chip, config)

= Target and multiplicity

The provider can aggregate equal requests. A single ARE_BYTES lookup on
every row checks the count and the second byte of the target at weight
one. The target computations use the row's count for their lookups.
`prover/src/tables/branch.rs:164`, `prover/src/tables/branch.rs:243`,
`prover/src/tables/types.rs:623`.

#render_constraint_table(chip, config, groups: ("assumptions", "all", "output", ))
