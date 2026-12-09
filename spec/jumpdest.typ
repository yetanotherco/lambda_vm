#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("jumpdest.typ")

= EVM jump-destination bitmap

ECALL −23 takes the output pointer in x10, the code pointer in x11, and the byte count $n$ in x12. The range is $1<=n<=2^17$. Bit $i mod 64$ of output word $floor(i/64)$ is one exactly for an opcode byte `0x5b` at $i<n$ outside PUSH data. Bits past the end are zero. Both operands are 8-aligned and each rounded word range stays within one low 32-bit address range. The call reads code at $T$ and writes the bitmap at $T+1$, so the output may overlap the code. (`executor/src/jumpdest.rs:5–30`, `executor/src/jumpdest.rs:37–64`)

== JUMPDEST_STEP

The fixed table enumerates all 64 states and 256 byte values at row `256·state + byte`. A positive state consumes one pending PUSH data byte, decrements the state, and returns hit 0. At state zero, bytes `0x60` through `0x7f` set the state to `byte − 0x5f`. All other opcodes leave the state zero, with hit 1 only for `0x5b`. PUSH0 has no data bytes. States above 32 fill out the fixed domain. The four tuple columns are preprocessed and the fifth column receives lookups. (`executor/src/jumpdest.rs:67–79`, `prover/src/tables/jumpdest_step.rs:5–19`, `prover/src/tables/jumpdest_step.rs:74–94`)

#chip-table("jumpdest_step")

== JUMPDEST

One 271-column row covers 64 byte lanes. The first row receives the call and reads the three registers at $T$. It starts with state zero and `R = n − 1`. R is a checked halfword plus $2^16$ times a bit. The low address words use two checked halfwords apiece. At weight A, all 64 lanes look up `(s[i], b[i], s[i+1], h[i])`, including lanes outside the final prefix. With $v_i$ the prefix bits and $U=sum_i v_i$, an active row starts with $v_0=1$. A continuing row has $U=64$ and a final row has $U=R+1$. For each word $j$, $v_(8j)$ gates the read of all eight bytes at `source + 8j`. The two written limbs are the little-endian sums of $v_i h_i$ in their respective 32 lanes. The final state is discarded, so a truncated PUSH contributes no spurious hit. (`prover/src/tables/jumpdest.rs:418–488`, `prover/src/tables/jumpdest.rs:501–508`, `prover/src/tables/jumpdest.rs:566–620`)

At weight A − F a continuation receives `(T, Slo, Shi, Dlo, Dhi, R, s[0])`. At weight A − E a non-final row sends the same tuple with source low word advanced by 64, destination low word by eight, $R$ reduced by 64 and state `s[64]`. Checked counts and the final prefix force exactly $ceil(n/64)$ output words and $ceil(n/8)$ code-word reads. The row has 139 polynomial constraints and 84 interactions. (`prover/src/tables/jumpdest.rs:21–48`, `prover/src/tables/jumpdest.rs:116–118`, `prover/src/tables/jumpdest.rs:468–490`)

#chip-table("jumpdest")
