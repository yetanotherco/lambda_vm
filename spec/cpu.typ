#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("cpu.typ")
#let config = load_config()
#let chip = load_chip("src/cpu.toml", config)

One CPU row advances the PC by one instruction and coordinates its decode,
register accesses and dispatches. The row has 42 columns, including one
preprocessed timestamp and five witness columns for the register tokens.
It has 41 row equations and 24 bus interactions. Table $k$ adds four times
the total height of all preceding CPU tables to its local clock, $4(i+1)$
on zero-based row $i$. Across all tables the padded height $N$ is at most
$2^30-1$, so even the last destination slot fits below the HALT finalization
timestamp. On two-word dispatches the clock is sent as `(T, 0)`.
`prover/src/tables/cpu.rs:48`, `prover/src/tables/cpu.rs:75`,
`prover/src/tables/cpu.rs:125`, `prover/src/tables/cpu.rs:142`,
`prover/src/tables/cpu.rs:240`, `prover/src/tables/cpu.rs:969`,
`prover/src/constraints/cpu.rs:248`.

#render_chip_variable_table(chip, config)

= Decode and operands

A regular row looks up its PC, immediate and packed decode. A word-instruction
row instead sends its clock, PC and half length to CPU32. On that row the main
CPU's two read enables, destination write enable, MEMORY, BRANCH, ECALL and
ALU are zero. On all rows MEMORY and BRANCH are mutually exclusive. When
both are zero, reading the second register forces each immediate limb to
zero. Outside memory operations the memory flags field is a bit. Three byte
pairs bind the register numbers, half length and operation flags. Four
halfword checks bind the result before it is packed into words.
`prover/src/tables/types.rs:801`, `prover/src/tables/cpu.rs:1078`,
`prover/src/tables/cpu.rs:1237`, `prover/src/constraints/cpu.rs:18`,
`prover/src/constraints/cpu.rs:248`.

#render_constraint_table(chip, config, groups: ("assumptions", "decode", "range", ))

= Arithmetic and writeback

The second argument is the immediate on memory rows, the second source on
branch rows, and their sum on other rows. ADD and SUB check the two carries
locally. An ALU row delegates both arguments, flags and the result. Unless
MEMORY or BRANCH is active, the destination equals the checked result. A memory
row sends that result as the address and the second register as the store
operand, with the destination as the dispatch result.
`prover/src/constraints/cpu.rs:94`, `prover/src/constraints/cpu.rs:136`,
`prover/src/constraints/cpu.rs:283`, `prover/src/constraints/templates.rs:323`,
`prover/src/tables/cpu.rs:1123`, `prover/src/tables/cpu.rs:1168`.

#render_constraint_table(chip, config, groups: ("alu", ))

= Registers and memory

For slot $k=0,1,2$ the enabled register is respectively rs1, rs2 or rd.
The slot consumes a Reg token at its previous timestamp, produces a token
at $T+k$ and checks $T+k-"prev"-1$ as one halfword. A read returns the same
word pair. A write consumes the witnessed old destination and produces the
writeback. An unread source is forced to zero. These three slots use nine
interactions. The PC uses two more on every row. Its old token time is
$T-3+3 d$, where $d$ is the PC double-read bit. When rs1 reads x255, its
slot advances the token to $T$ before the PC consumes it. The CPU then
produces `next_pc` at $T+1$.
`prover/src/tables/cpu.rs:873`, `prover/src/tables/cpu.rs:969`,
`prover/src/tables/cpu.rs:1000`, `prover/src/tables/cpu.rs:1047`,
`prover/src/constraints/cpu.rs:81`.

#render_constraint_table(chip, config, groups: ("mem", ))

= Control flow

A taken branch delegates its target to BRANCH. Otherwise the next PC advances
by twice the half instruction length. A branch row computes the return address
in the destination using the same addition. For a jump, both words of the link
also equal the checked result. An ECALL sends the clock and the syscall number
from the first source.
`prover/src/constraints/cpu.rs:152`, `prover/src/constraints/cpu.rs:186`,
`prover/src/constraints/cpu.rs:215`, `prover/src/tables/cpu.rs:1190`,
`prover/src/tables/cpu.rs:1277`.

#render_constraint_table(chip, config, groups: ("branch", "sys", ))

= Padding

Padding advances the clock. PC and next PC are both one, the half length and
flags are zero, and the PC chain continues through the last padded row. HALT
supplies the first sentinel PC. `prover/src/tables/cpu.rs:878`,
`prover/src/tables/halt.rs:139`.
