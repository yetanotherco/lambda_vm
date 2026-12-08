#import "/book.typ": book-page
#import "/src.typ": load_chip, load_config
#show: book-page("lfm.typ")

The Lambda Field Machine (LFM) executes the verifier program inside a recursive
proof. Its instructions form a straight-line dataflow graph with statically assigned operands. A cell holds four
Goldilocks field elements. A base operand occupies lane 0. An extension operand
occupies lanes 0–2 and represents a polynomial modulo $w^3 - 2$. The memory
token supplies zero in the unused lanes of either representation.
#footnote[`prover/src/lfm/mod.rs:1–14`, `prover/src/lfm/word.rs:6–20`, `prover/src/lfm/instr.rs:1–38`, `prover/src/lfm/chips.rs:62–84, 254–267`]

= Write-once memory

For address $a$ and word $v$, the writer sends $(a,v_0,v_1,v_2,v_3)$ on
`LfmMem` once for each use of the cell. A reader receives that tuple once per
active operand. Addresses, selectors and write multiplicities come from the
verifier's program. For example, an ALU row reads A and B under the selector
sum, reads C under the multiply-add selector, and sends its result under the
output read count. A result with zero uses contributes zero.
#footnote[`prover/src/lfm/layout.rs:13–44`, `prover/src/lfm/chips.rs:126–149, 227–249`]

Admission checks that an address has at most one writer, that each operand has
a writer, and that each operand address precedes every output of its
instruction. It counts instruction reads and checks each declared write count.
It checks arena bounds, instruction-group row counts, selectors, and zero
padding in preprocessed instruction rows. It also bounds each preprocessed
write count by the smaller of the program-wide upper bound on reads and
$2^32-1$. This bound matters because the bus identity is in a field.
#footnote[`prover/src/lfm/validator.rs:88–109, 128–161, 217–310, 319–377, 398–438, 454–476, 624–679`]

Fix one address with $m$ uses. There is one writer tuple at that address and
the program gives it multiplicity $m$. The $m$ readers have the same fixed
address. Multiset balance therefore forces each of their four lanes to equal
the writer's, up to the lookup argument's soundness error. The address order
lets this reasoning proceed from inputs to outputs. A hint is a free input
word. Its use in the verifier must bind it, for example by absorbing it before
a challenge, authenticating it in a Merkle opening, or checking an equality.
#footnote[`prover/src/lfm/chips.rs:782–794`, `prover/src/lfm/whir_block.rs:2467–2526`,
`prover/src/lfm/whir_open.rs:1–10`, `prover/src/lfm/SOUNDNESS.md:73–92, 122–130`]

= Instruction tables

The table gives the number of preprocessed and witness columns per row, in
the fixed AIR order. Each row specification in `spec/src/lfm/` records the
column types, row equations and signed bus multiplicities. A positive
multiplicity sends a tuple. #footnote[`prover/src/lfm/airs.rs:31–46`, `prover/src/lfm/chips.rs:93–147, 169–206, 227–249, 275–322, 344–399, 624–674, 744–772, 788–844`,
`prover/src/lfm/layout.rs:228–234`]

#let config = load_config()
#let columns(v) = if type(v.type) == array { v.type.at(1) } else { 1 }
#let inventory(entries) = table(
  columns: (auto, auto, auto, 1fr),
  table.header([*Table*], [*Fixed*], [*Witness*], [*Row relation*]),
  ..entries.map(((name, relation)) => {
    let chip = load_chip("src/lfm/" + name + ".toml", config)
    let cols = chip.variables.pairs().filter(p => p.first() != "virtual").map(p => p.last()).flatten()
    let fixed = cols.filter(v => v.at("precomputed", default: false)).map(columns).sum(default: 0)
    (raw(chip.name), str(fixed), str(cols.map(columns).sum() - fixed), relation)
  }).flatten(),
)

#inventory((
  ("lfm_const", [Send the address and four constant lanes with their read count. The main column is unused.]),
  ("lfm_balu", [Select add, subtract, multiply, divide or multiply-add over the base field.]),
  ("lfm_xalu", [The same five operations in the cubic extension, plus multiplication by a base scalar.]),
  ("lfm_select", [Read a bit and two words. Swap the words when the bit is one and write both results.]),
  ("lfm_bitdec", [Read a canonical base value. Write the requested bits and optionally its two byte-swapped 32-bit halves, high half first.]),
  ("lfm_lanes", [Pack four base cells into a word or unpack a word into four base cells. Both sides of each lookup use the same lane columns.]),
  ("lfm_hint", [Send four arena-supplied lanes at the output address.]),
  ("lfm_public", [Receive a word from memory and send its position and the same four lanes on `LfmPublic`.]),
  ("lfm_range", [Receive the preprocessed row value on `LfmRange` with the row's witness count. The table has one row per 16-bit integer.]),
))

*Arithmetic.* With one selected opcode, write $o=a+b$, $a-b$, $a b$ or
$a b+c$. Division enforces $b o=a$. A nonzero numerator at zero divisor has
no solution. At $a=b=0$ the AIR leaves $o$ free. Equality assertions use
division of the difference by zero and discard the quotient. Both ALUs
constrain their selector sum to be boolean. `MulBase` forces the two higher
lanes of B to zero and multiplies each coordinate of A by its low lane.
#footnote[`prover/src/lfm/instr.rs:1–6`, `prover/src/lfm/chips.rs:169–206, 254–322`]

*Selection.* For each lane of inputs $l,r$, the two outputs are
$l+b(r-l)$ and $r+b(l-r)$, with $b(1-b)=0$. The compiler can use `LEAN_MUX` when only one output is read. Its row
receives the same three inputs and writes the chosen word.
#footnote[`prover/src/lfm/chips.rs:381–400, 421–447, 458–484`, `prover/src/lfm/instr.rs:156–165`]

*Canonical bits.* `LFM_BITDEC` receives the base token with value
$sum_(i=0)^63 2^i b_i$. Every $b_i$ is boolean. Let $H,L$ be the high and
low 32-bit limbs and $g=2^32-1-H$. The chip imposes $z g=0$,
$"real"(1-z-g dot "inv")=0$, and $z L=0$. On a real row with maximal $H$,
this forces $L=0$, so the integer lies below the Goldilocks modulus.
#footnote[`prover/src/lfm/chips.rs:624–674, 684–720`]

== Lean selection and cap tables

The W-LFM builder can append these tables alongside the lean hash tables.
Cap admission assigns a unique tag and contiguous node indices to each cap.
A read at an index outside that cap has no matching row.
#footnote[`prover/src/lfm/b3l_tables.rs:223–236`, `prover/src/lfm/validator.rs:571–621`,
`prover/src/lfm/chips.rs:421–447, 458–484, 508–563, 580–605`]

#inventory((
  ("lean_mux", [Select one four-lane word. The row reads the bit and both inputs and sends the selected output.]),
  ("lean_cap", [Read an authenticated node from memory. Receive its tag, index and four lanes on `CapLookup` with the witness count. Index zero also writes the tag to the handle. Padding count is zero.]),
  ("lean_cap_read", [Read the handle and index cells, send the tag, index and output lanes on `CapLookup`, and write the selected word to memory.]),
))

= Binding the program

The verifier derives the preprocessed prefixes from the program. For a
prepared stack it checks coverage of every prefix and opens the stack against
its derived roots. For the published recursion chain the intermediate proofs
use `Digested` and the host uses `EvaluatedBound` at the last level. The
column evaluations and the public words that bind them are specified in
@recursion-levels. #footnote[`prover/src/lfm/wlfm.rs:161–185, 1810–1858, 4431–4455`,
`prover/src/lfm/levels.rs:219–240`]
