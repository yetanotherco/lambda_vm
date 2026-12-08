#import "/book.typ": book-page
#import "/templates/accelerator.typ": chip-table
#show: book-page("copy_w.typ")

= Copy, fill and public output

COPY_W uses one row per destination window of at most eight bytes. ECALL −30 reads x12 bytes from the address in x11 at time $T$ and writes them to the address in x10 at $T+1$, giving snapshot semantics for overlapping buffers. ECALL −31 copies forward with `dst = src + 8`, writes at $T$ and reads at $T+1$. This repeats the eight seed bytes already in memory. The executor limits either DMA call to 256 bytes. The AIR enforces the word access, gap and count relations independently of the executor's buffer limit. (`prover/src/tables/copy_w.rs:1–39`, `executor/src/vm/instruction/execution.rs:926–1013`)

The first row receives the call and reads x11 and x12. For a memory destination it reads x10 unchanged. A zero-length call has one first-and-last row and no window. Otherwise START, LAST and SHIFT each select one position. The window includes both endpoints. Every continuation starts at byte 0 and every non-final window ends at byte 7. The starting count is the checked remaining count plus the window width. The last remaining count is zero. (`prover/src/tables/copy_w.rs:782–798`, `prover/src/tables/copy_w.rs:918–1010`, `prover/src/tables/copy_w.rs:1175–1256`)

For destination byte $j$ inside the window take byte $j+s$ of the concatenated source words A and B, where $s$ is the selected shift. Outside it take the old byte. Only the first row may need to read A. Every continuing row needs B, and the last row reads B if its window reaches into it. CopyWordNext carries B into the next A, advances both keys by eight, and carries time, remaining count, mode and shift. The first row binds the source pointer to its aligned key plus start plus shift. Key carries can only occur at low word `0xfffffff8`. Six low/count limbs and the bytes of each word actually read or replaced are range-checked. (`prover/src/tables/copy_w.rs:859–935`, `prover/src/tables/copy_w.rs:1012–1089`, `prover/src/tables/copy_w.rs:1244–1294`)

ECALL 64 reads the source with zero shift and emits `Commit(dst_low + j − 8, A[j])` for each window byte. The first row advances x254 from `dst + start − 8` by the full count and changes x10 from file descriptor 1 to that count. At halt x254 has high word zero and low word equal to the output length. The verifier reconstructs the indexed bytes from public output, capped at 1 MiB. The biased destination key lets the first source word start before byte zero of the output interval. (`prover/src/tables/copy_w.rs:26–31`, `prover/src/tables/copy_w.rs:983–1010`, `prover/src/tables/copy_w.rs:1066–1077`, `prover/src/tables/register.rs:128–143`, `prover/src/lib.rs:512–519`, `prover/src/lib.rs:1245–1275`, `executor/src/vm/memory.rs:45`)

#chip-table("copy_w")
