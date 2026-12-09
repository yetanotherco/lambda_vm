#import "/book.typ": book-page
#import "/src.typ": load_config

#show: book-page("variables.typ")

#let config = load_config()

A trace cell is an element of the Goldilocks field with modulus
$2^64-2^32+1$. A full RV64 value uses limbs in increasing order of
significance. For example, `DWordHL` occupies four trace cells. On the ALU
bus these pack into two field elements by combining adjacent halfwords in
radix $2^16$. A type gives the intended representation. Each chip states
which equations, lookups or preprocessed values enforce its bounds.
`prover/src/tables/types.rs:24`, `crypto/stark/src/lookup.rs:176`,
`crypto/stark/src/lookup.rs:303`, `prover/src/tables/mul.rs:452`.

The CPU's preprocessed `Timestamp` occupies one cell. On local row $i$ it
equals $4(i+1)$. The CPU adds a public table base for the absolute clock.
The register and RAM token buses use that single field element. A CPU32,
ECALL or MemoryOp dispatch carries the absolute clock followed by zero.
`prover/src/tables/cpu.rs:81`, `prover/src/tables/cpu.rs:125`,
`prover/src/tables/cpu.rs:1147`, `prover/src/tables/cpu.rs:1277`,
`prover/src/tables/types.rs:373`.

#table(
  columns: (auto, 1fr, auto),
  inset: 7pt,
  align: (top+left, top+left, top+center, ),
  table.header([*Name*], [*Description*], [*\#Columns*]),
  ..for type in config.variables.types {
    ([#raw(type.label)], [#eval(type.desc, mode: "markup")], [#type.subtypes.len()])
  },
)
