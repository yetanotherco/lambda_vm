#import "/book.typ": book-page

#show: book-page("memory.typ")

RAM is byte-addressed. The proof tracks one token per aligned eight-byte word.
A token on `MemWord` contains five field elements, in order
`(address_lo, address_hi, timestamp, value_lo, value_hi)`.
Each address and value has two little-endian 32-bit halves. Keeping the address
halves separate distinguishes all 64-bit addresses in the Goldilocks field.
`prover/src/tables/word_memory.rs:5`, `prover/src/tables/word_memory.rs:55`.

= The lifetime of a word

The page row for an address produces its initial word at time zero and consumes
its final word at the time of its last access. An untouched word has final time
zero and the two tokens cancel directly. The address comes from a page-aligned
public base and a preprocessed word offset. Program data and zero pages have
verifier-derived initial values. Private pages supply four checked halfwords.
`prover/src/tables/page_w.rs:70`, `prover/src/tables/page_w.rs:459`,
`prover/src/tables/page_w.rs:638`, `prover/src/tables/page_w.rs:672`.

At time $T$ an active access sends its old token and receives its new token on
the same address. These signs correspond to consuming the old value and
producing the new one. Two `IS_HALF` lookups bind the limbs of
$T - T_"old" - 1$, so the step is an integer from 1 through $2^32$.
The access uses the same multiplicity on both tokens and both range checks.
Following a word back through its earlier tokens reaches its initial page row.
`prover/src/tables/word_memory.rs:10`, `prover/src/tables/word_memory.rs:140`.

A CPU load preserves the touched words. A store writes the checked source
halfwords or replaces just the selected bytes. An accelerator sends an access
or write message to `MEMW_W` and supplies the range checks for the new word.
This keeps the two 32-bit halves canonical at each step of the chain.
`prover/src/tables/word_memory.rs:15`, `prover/src/tables/word_memory.rs:67`,
`prover/src/tables/word_cpu.rs:280`, `prover/src/tables/mem_store8.rs:198`.

= Registers and the PC

A register token on `Reg` contains `(register, timestamp, value_lo, value_hi)`.
REGISTER supplies the first token at time one and consumes the final value.
CPU rows bind the two source registers, destination and PC directly. CPU32,
HALT and call tables send register requests on `Memw`. The residual table
`MEMW_R` translates these requests into register tokens and can advance an
unchanged register between distant accesses. The PC is register 255 and the
public-output byte count is register 254. HALT replaces the last real next PC
with the padding PC at the same timestamp.
`prover/src/tables/register.rs:173`, `prover/src/tables/register.rs:279`,
`prover/src/tables/cpu.rs:969`, `prover/src/tables/register_residual.rs:18`,
`prover/src/tables/register_residual.rs:70`, `prover/src/tables/halt.rs:139`.
