#import "/book.typ": book-page
#import "/src.typ": load_config, load_chip
#import "/chip.typ": render_chip_variable_table, render_constraint_table

#show: book-page("register.typ")
#let config = load_config()

REGISTER fixes the endpoints of each register chain. It has 64 rows. The first
34 hold x0 through x31, the output index x254 and the PC x255. Six columns are
preprocessed. They give the register number, initial and final value pairs and
the PC flag. The seventh holds the last timestamp. On program entry, x2 holds
`STACK_TOP`, x255 holds the entry point and the other registers start at zero.
At a halted boundary, x254 holds the public output length, x255 holds one and
the general-purpose registers are zero. A continuation boundary uses the
register snapshot for that boundary.
`prover/src/tables/register.rs:92`, `prover/src/tables/register.rs:128`, `prover/src/tables/register.rs:138`, `prover/src/tables/register.rs:182`, `prover/src/tables/register.rs:220`.

An initial token has time one. The final PC time is $4N+1$ for $N$ CPU rows,
including padding. Other final tokens use the timestamp column. Padding rows
have zero preprocessed values and witness timestamp one, so their initial and
final tokens cancel.
`prover/src/tables/register.rs:241`, `prover/src/tables/register.rs:279`, `prover/src/tables/cpu.rs:75`.

#let chip = load_chip("src/register.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)

= Residual register accesses (MEMW_R)

A residual row selects a read message, a write message, a keep-alive or padding.
Each selector and their sum is a bit. Read messages carry both the old and new
values, allowing a call to read and update a register in one request. A plain
read supplies the same value twice. A write message supplies the new value.
Both encode register $r$ at address $(2r,0)$, with six unused value lanes zero.
A keep-alive has no requester and equates both old and new limbs.
`prover/src/tables/register_residual.rs:70`, `prover/src/tables/register_residual.rs:137`, `prover/src/tables/cpu32.rs:308`, `prover/src/tables/copy_w.rs:981`.

The register token packs the request's timestamp words into one field element.
Two checked halfwords encode the step less one. The cap of $2^28$ residual
rows per block, together with the shorter CPU steps, bounds any register's
total advance below $2^61$. Padding has all three selectors zero.
`prover/src/tables/register_residual.rs:37`, `prover/src/tables/register_residual.rs:49`, `prover/src/tables/register_residual.rs:110`, `prover/src/tables/register_residual.rs:258`, `prover/src/block_whir.rs:2907`.

#let chip = load_chip("src/memw_r.toml", config)
#render_chip_variable_table(chip, config)

#render_constraint_table(chip, config)
