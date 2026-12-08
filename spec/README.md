# Lambda VM specification

The [book index](book.typ) lists the proof system, VM tables, constraint templates and accelerator chapters. Start with the [block statement](statement.typ) and [proof structure](block_proof.typ). The [WHIR chapter](whir.typ) covers openings and the [security chapter](security.typ) gives the parameters. [COPY_W](copy_w.typ) binds the public output, and the [ECALL chapter](about_ecalls.typ) lists the guest accelerators.

The recursion part follows a block from its execution proof to the file checked by the host.

- [LFM instructions and write-once memory](lfm.typ)
- [Lean BLAKE3 tables](lean_blake3.typ)
- [WHIR verification inside LFM](recursive_verifier.typ)
- [Recursion levels and range proofs](recursion_levels.typ)

The [word-memory argument](memory.typ) supersedes the byte-memory design of MEMW, LOAD and STORE. The [page tables](page_w.typ) initialize aligned eight-byte RAM words. The [CPU memory tables](word_cpu.typ) prove loads and stores, [MEMW_W](memw_w.typ) handles accelerator requests, and [REGISTER and MEMW_R](register.typ) handle register boundaries and residual accesses.

## Render the book

From `spec/`, render the complete PDF with [Typst](https://typst.app/).

```sh
typst compile ebook.typ
```

For the HTML book, [install shiroa](https://myriad-dreamin.github.io/shiroa/guide/installation.html) and run `./build_shiroa.sh` on Linux. The script queries the PDF chapter metadata before rendering the site. For a live preview from this directory, run the same query and start the server.

```sh
typst query ebook.typ '<interaction_count>' --field value > interaction_count.json
shiroa serve
```

## Check the table descriptions

The [execution tables](src/) and [recursion tables](src/lfm/) use separate lookup signatures. From the repository root, run both checks with Python 3.12 or later.

```sh
python3 spec/tooling/chip.py spec/src/config.toml spec/src/signatures.toml spec/src/*.toml
python3 spec/tooling/chip.py spec/src/config.toml spec/src/lfm/signatures.toml spec/src/lfm/*.toml
```
