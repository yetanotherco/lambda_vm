# Making a tuned release of the Ethereum guest

Any program can be proved with a package that `cli program-key` makes from its ELF
([README, Release files](../README.md#release-files)). A **tuned release** is an optional second way, for
the Ethereum guest (`ethrex_gp2`) only: a few larger files, recorded once, that let the verifier check a
block with less work. This page says how such a release is made, so that another person can make it again
and compare.

**ROM** (read-only memory, by analogy): a pre-made table of level-1 code pieces (bodies), looked up by id,
pinned by the program key and only ever read. This is not the guest program's ROM in the sense other zkVMs
use the word (the table of the guest's own instructions); it holds pieces of the recursion's level-1
program.

The commands below were run in this order. What was not run is marked **not run**.

## What it buys

One card, compression 4, mainnet blocks 25475471, 25481021 and 26427147, two runs each, on a 16-core
desktop CPU with 60 GiB of memory and one RTX 5090. Both packages are of commit `5c105eca7`; "generic" is
the package of `program-key` over a shared ROM and macro library.

| Mean of the three blocks | Generic | Tuned |
|---|---|---|
| Proving | 8.89 s | 8.88 s |
| Proof | 264,459 B | 264,730 B |
| First verify of a process, 1 thread | 946 ms | 640 ms |
| A second verify in it, 1 thread | 557 ms | 204 ms |
| First verify, 12 threads | 448 ms | 367 ms |
| A second verify, 12 threads | 229 ms | 114 ms |
| Verifier's peak memory, 1 thread / 12 threads | 1.09 / 1.87 GiB | 1.02 / 1.26 GiB |
| Package, with both bundles | 131 MB | 214 MB (211 MB in the release below) |

Proving and proof size do not change (the differences are smaller than those between two runs): the
program that is proved is the same, row for row. The gain is in the verifier, which replays recorded
pieces of level 1 where it would derive them. Use the generic package unless many blocks are verified
and the verify time or memory matters: a tuned release has to be made again after every change of the
prover's source.

## What goes in

| Input | Value | Who chose it |
|---|---|---|
| Source | the commit the release is for, unchanged | |
| Guest | `ethrex_gp2.elf`, 13,817,024 bytes, BLAKE3 `aad5a928d1d2cb69d7349ad7854b4a627e055432986954a32355a0aca16fba7a`, built by this repository's CI. The ELF holds the path it was built under, so a build elsewhere has other bytes, and with them other files and another key | |
| Synthetic statements | 424 (one card), listed in the source: `release_specs` and `release_blocks` in `prover/src/lfm/designb_host.rs` | people: the list's heights, table counts and mixes |
| Release constants | the words in `prover/src/lfm/l1_release.rs`, taken from the three blocks above when the list was made | a recorded list |
| Recorded blocks | 51 mainnet blocks: 25475471, 25481021, 26427147, and 26605583 to 26605630 | people: any blocks do, but see the tier file's coverage below |
| Tier rungs | 4 entries above the largest block (`--tier-rungs 4`) | people |

No file is written or edited by hand: every file is a program's output from these inputs. The numbers people
chose that are part of the format, not of a release, are in the source: above all the ladder of table sizes
a tier is cut to, and the block shape it is scaled from (`prover/src/lfm/wlfm/canon_tiers.rs`).

**The 424 statements are shapes, not blocks.** Each says how many tables of which kind and height a block
has; no block is read. 66 are one height (0 to 21) for every kind of table, grouped in three ways. 358 are
block-like: 7 page layouts, 15 at one height each, 16 with many pages, 114 with 1 to 32 CPU tables at 19
heights, 50 mixes of CPU, Keccak and elliptic-curve tables, 48 that end in a partial Keccak group, 96 with
a short Keccak group, and 12 whole blocks.

**Blocks to record from.** The recordings give the bundle its pieces and the tier file its sizes. More and
more varied blocks give the verifier fewer pieces to derive, the prover less padding, and fewer blocks that
are refused for their size. They cannot make a wrong proof pass.

## The steps

The builds, from a clean checkout of the commit (1 to 5 minutes each):

```sh
cargo build --release --locked -p cli                                   # the verifier's build: no card
cp target/release/cli cli-v
cargo build --release --locked -p lambda-vm-prover --example lean_plan --features designb-v3
cp target/release/examples/lean_plan lp-v
cargo build --release --locked -p cli --features cuda                   # the prover's build
cp target/release/cli cli-c
cargo build --release --locked -p lambda-vm-prover --example lean_plan --features designb-v3,cuda
cp target/release/examples/lean_plan lp-c
cargo build --release --locked -p cli --features release-tools          # the verifier's build with the gate
cp target/release/cli cli-gate
cargo test --release --locked -p lambda-vm-prover --lib --features designb-v3 --no-run
cp <the path it prints> ut                                              # the tools that are ignored tests
```

A tool that is an ignored test is run as `ut --ignored --nocapture --exact <name>`. `G` is the guest,
`HEIGHTS` is `0,1,2,...,21`. Sizes and times are those of the run described below.

**1. The VM key.** The two builds that will read the package.

```sh
cli-v vm-key -o vm.key --prover-stamp $(cli-c build-stamp)
```

**2. The tier file.** Runs the guest on every block to size level 1, then builds the upper levels' roots
for each size. 35 entries, 15 KB, about 7 minutes for 51 blocks (3 s a run, 7 s an entry).

```sh
cli-v program-key vm.key $G --ethrex --input <block 1> --input <block 2> ... --tier-rungs 4 -o tiers.pkg
cp tiers.pkg/files/one-card.tiers .
```

A tier file of an older version is refused by name, and `lean_plan tierrebuild` refuses it too: it cannot
be converted.

**3. The ROM** of level-1 bodies, from the synthetic statements. 698 bodies, 85.8 MB, about 7 minutes. 5 workers were run on a machine
with 60 GiB of memory; use fewer on a smaller one. The job file is one line, `<block>` TAB `<guest>` TAB `<a proof of this format>`; the proof
is only used at the end, to check that the ROM holds every body it needs. Any proof of a block under a
generic package will do: `cli-c prove-program tiers.pkg --input <block> -o first.proof`.

```sh
DBH_TWO=0 DBH_HEIGHTS=$HEIGHTS DBH_JOBS=jobs.tsv DBH_WORKERS=5 DBH_ROM_OUT=rom.bin \
  ut ... lfm::designb_host::tests::designb_rom_release
```

It ends with `DBH RELEASE SUMMARY ... PASS`. If the ROM lacks a body that the job file's proof needs, the
summary says `FAIL` and the tool fails; the file is written all the same, so do not use it.

**4. The macro library,** from the same statements walked against that ROM: a record of a group is kept
when a second statement gives the same one. A group whose statements
disagree gets none. 31 records (5 of Keccak groups, 25 of CPU groups, 1 of elliptic-curve groups), 33.5 MB,
about 1 minute.

```sh
DBH_TWO=0 DBH_HEIGHTS=$HEIGHTS S2_ROM=rom.bin S2_ELF=$G S2_MEMO_OUT=memo S2_MEMO_CLASSES=KCE \
  S2_SPEC_WORKERS=4 S2_WORKERS=3 ut ... lfm::designb_host::sched2::tests::sched2_memo_release
S2_MEMO=memo S2_MACRO_OUT=macros.bin S2_MACRO_CLASSES=KCE \
  ut ... lfm::designb_host::sched2::tests::sched2_macros_out
```

**5. The recordings.** Each block proved with no bundle. About 7 minutes for the 51.

```sh
LAMBDA_DESIGNB_TIERS=one-card.tiers LAMBDA_DESIGNB_MACROS=macros.bin \
  cli-c prove $G --input <block> --output rec/<block>.proof --compression 4 --no-kc-bundle
```

**6. The key without a bundle.** It pins the ROM, the tier file and the macro library.

```sh
cli-v verifier-key $G -o k0.key
lp-v rompin k0.key rom.bin k1.key
lp-v keypin k1.key one-card.tiers k2.key
S2_MEMO=memo S2_MACRO_OUT=macros-again.bin S2_MACRO_CLASSES=KCE S2_KEY_IN=k2.key S2_KEY_OUT=none.key \
  ut ... lfm::designb_host::sched2::tests::sched2_macros_out
```

**7. The two bundles,** one by each build, from the same recordings in the same order. 38.9 MB and 50 seconds
each. They differ in the 32 bytes of the build's stamp.

```sh
export LAMBDA_DESIGNB_KEY=rom.bin LAMBDA_DESIGNB_MACROS=macros.bin LAMBDA_DESIGNB_TIERS=one-card.tiers
lp-v kcbundle none.key $G bundle-verifier.bin rec/*.proof
lp-c kcbundle none.key $G bundle-prover.bin rec/*.proof
lp-v kcpin none.key bundle-verifier.bin verifier.key
lp-v kcpin none.key bundle-prover.bin prover.key
```

**8. The package.** Each file is held to its pin and copied.

```sh
LAMBDA_DESIGNB_KC_BUNDLE=bundle-verifier.bin cli-v import-release vm.key $G --verifier-key verifier.key \
  --compression 4 --prover-key prover.key --prover-bundle bundle-prover.bin -o ethrex.pkg
```

**9. The gate.** The recorded blocks are proved again, now with the bundle, and every proof is checked with
each recorded piece held to the full derivation it stands for. The gate takes no other environment word.

```sh
LAMBDA_DESIGNB_KEY=rom.bin LAMBDA_DESIGNB_MACROS=macros.bin LAMBDA_DESIGNB_TIERS=one-card.tiers \
  LAMBDA_DESIGNB_KC_BUNDLE=bundle-prover.bin \
  cli-c prove $G --input <block> --output fin/<block>.proof --compression 4         # every block
env -i PATH=$PATH LAMBDA_DESIGNB_KEY=rom.bin LAMBDA_DESIGNB_MACROS=macros.bin \
  LAMBDA_DESIGNB_TIERS=one-card.tiers LAMBDA_DESIGNB_KC_BUNDLE=bundle-verifier.bin \
  cli-gate kc-release-gate $G --verifier-key verifier.key --prover-bundle bundle-prover.bin fin/*.proof
```

It ends with `PASS`: here 7 of 7 records visited by 51 proofs, 523 groups equal, 0 differences, and 1,735 of
1,740 piece templates stamped (the other 5 hold no leaf and cannot be). About 7 minutes to prove and
1.5 to check.

**10. The check of each build that will verify.** The verifier derives the body of every leaf it emits, and
uses its own where the ROM holds none. So a build that derives wrong bodies is not stopped by the ROM. Run
this once for every build, on the kind of machine it will run on:

```sh
DBH_TWO=0 DBH_HEIGHTS=$HEIGHTS DBH_JOBS=jobs.tsv DBH_WORKERS=5 DBH_ROM_IS=rom.bin \
  ut ... lfm::designb_host::tests::designb_rom_release
```

It makes the ROM's bodies again from the statements and reads the file named whole, as a verifier does, so an
older or damaged file is refused. Then it compares the two pins, prints
`DBH ROM CHECK: rom.bin: Ok("pinned <pin>, as this build's sweep")`, or an `Err` with both pins, and fails
unless they are equal. About 7 minutes. It runs the test build of the same source and features, not the `cli` that
ships. What runs in the shipped code's own library is the gate of step 9, which fails on any body the ROM
lacks, for the blocks it is given.

In service, `cli verify` and `cli verify-program` print for each proof how many bodies they derived in
no file, and a program that links the library reads the count from `prover::bodies_derived()`. That one
is cumulative: it counts every verify of the process, and a body kept from an earlier proof again for
each proof that needs it. The commands print it for a proof that verifies; for a refused one, read the
log line `DBV LOCAL BODIES`. A few on a rare block mean that the statement list missed a form. Some on
every block mean that the build does not match the release.

## What comes out, and what two people can compare

The release made this way from commit `6b468a6e2` (every digest is BLAKE3). Its tier file and recordings were
made by builds a few commits older, of the same proof format. Commit `84e4c62e6` changed how the ROM's digest
is made: from there on the ROM's bodies, the macro library and the tier file are the same bytes, and the ROM's
pin, the bundles, the keys and the package are others:

| Output | Bytes | What the key pins, or the file's digest | The same for a second person? |
|---|---:|---|---|
| ROM | 85,790,552 | index digest `241d24e6ef8bb8c810fbccc0ba06458b973a7b8fae4c064e6c1db007b6ac2c55` | Yes: the same bytes with 4 workers as with 5 |
| Macro library | 33,484,611 | header digest `b52d83591482b7cadb6342ae581c89ec3442fc0559acefc48409387f57f5b30b` | Yes: the same bytes with 1, 4 and 6 statements at once |
| Tier file | 15,304 | `3f0def0a70caddd034780ece8880fa89095d659ae56f23ba3091dcc70851b8fc` | Yes from the same blocks in the same order (shown on a package of one block, made twice) |
| Recordings | about 264,000 each | not pinned | No: a proof's bytes vary from run to run |
| Bundles | 38,894,296 each | verifier `2368525d4656c150eb3274d3cf14a94c8026f49a4e87262ea5e365864a9f1932`, prover `1db0fb8a0802d0576fdc12b4707ceede91391083bfbe7be52e6c00bcf5b416e0` | Yes, but for the 32 bytes of the stamp: two recordings of the same 51 blocks, made by two builds, gave the same bundle |
| Keys | 337 each | they hold the pins above and the guest's prepared roots | As the files they pin |
| Package | 210,896,635 | program key `53dc9337da4feed95b3e78badbe79b406d98435b239099899eadc36fa26fdb22` | As the files it holds |

The build stamps were `7a031bf613ae4c625a935a321d5c0550f012e33752256ed7338355b1768e5c7b` (verifier's build) and
`ff4e821fbf18c84eede0813163578392799a43a1159cf0df58692cebb133df72` (prover's): a digest of the sources, the lock
file, the toolchain file and the features, so another person's builds of the same commit have the same ones.

## Checking a release someone else made

| File | What checks it | What stays trusted |
|---|---|---|
| ROM | Step 10 with `DBH_ROM_IS` naming their file, which it reads: your build's own sweep must give its pin. A verify compares every body it derives with the ROM's in full | A body that only a record names is held to its id and to the key's pin |
| Macro library, bundle | `kc-release-gate`: every macro record's structure, and every bundle record and piece that some given proof uses, against the full derivation | Records no given proof uses. The gate says which records it visited |
| Prepared roots | `cli-v verifier-key $G` derives them again from the ELF | |
| Tier file | `check-package` derives every entry again, on a package made by `program-key` with this file as `--tiers` | |
| Package | Each file is held to the pin in the program key; compare that key's digest with the publisher's | The key itself, as the ELF is |

`check-package` refuses the package of a tuned release by name, because its files are not made from the ELF
alone; use the rows above.

## How well the shapes cover blocks they were not made from

170 mainnet blocks that neither the statements nor the recordings saw (26609735 to 26609808, 26610039 to
26610089 and 26622128 to 26622177, a few numbers missing), about 4,000 to 16,500 blocks after the recorded
ones. Measured on the release that the times above are of, made from the same statements and blocks. Blocks
months away were not tried.

| | Blocks |
|---|---:|
| Level-1 bodies the ROM lacks | 0 of 170 |
| Proved and verified | 158 of 170 |
| Not proved: their memory forecast, 49 GiB, is past what a 60 GiB machine allows | 12 |
| A shape no entry of this 35-entry tier file covers | 4 of 170, all among those 12 |
| Exact tier entry / a larger one, of the 158 | 83 / 75, with 6.6 % more rows on average and 33 % at most |

So a release sizes its tier file from many more blocks than these 51, with the largest among them (a ladder
that reaches a stated bound without any block is being worked on): `program-key`
runs a block to size its entry and proves nothing, and it did so for all 12 on that machine.

The list of statements is not proved complete: that every body a block can need is in the ROM is measured,
not derived. An earlier version of the list missed one body in 38 of 989 unseen blocks, and statements were
added. What a miss does:

| Missing | Effect | What to do |
|---|---|---|
| A shape no tier entry covers | The prover refuses the block by name and writes no proof, about a minute after level 1's size is known. A verifier would refuse it too | Make the tier file again with that block as one more `--input`, then steps 6 to 8 with the old bundles |
| A body the ROM lacks | Nothing is refused: the verifier derives it itself, and prints how many it took (`DBV LOCAL BODIES`). With 3 missing, no time difference was measured; with 35, about 6 ms on a first verify at 1 thread. The release gate fails on one | Add a statement that has it for the next release |
| A macro record or a recorded piece | Nothing is refused: that part is derived in full, and the verify is slower | Record more blocks |

## The ROM and macro library that programs share

The generic path's `--rom` and `--macros` files are made by steps 3 and 4 and then gated with two guests or
more: the statements are walked under each guest, every walk is held to its full derivation, and the gate
passes when two guests use every record. The first run writes the records that two guests use, the second
gates those alone and writes the library.

```sh
DBH_TWO=0 S2_ROM=rom.bin S2_MACROS=macros.bin S2_ELFS=<guest 1>:<guest 2>:<guest 3> S2_MACROS_KEEP=kept.bin \
  ut ... lfm::designb_host::sched2::tests::a_shared_macro_library_serves_two_programs
DBH_TWO=0 S2_ROM=rom.bin S2_MACROS=kept.bin S2_ELFS=<the same> S2_MACROS_OUT=shared-macros.bin \
  ut ... lfm::designb_host::sched2::tests::a_shared_macro_library_serves_two_programs
```

Here the Ethereum guest, a Keccak guest and a KZG guest used 30 of the 31 records, and the library keeps those
(31.6 MB, 3 minutes a run). The first run ends with a failure code when it leaves records out: that is what
the second is for.

## What to make again, and when

| Change | Make again |
|---|---|
| Any file under the `src` of the prover, of a crate it depends on or of the cli, a manifest, the lock file, the toolchain or a feature: the build's stamp moves | The VM key, both bundles, their two keys and the package. The recordings can be kept if the proof format did not change, the macro library and the tier file if the step that made them gives the same bytes, and the ROM if the new build passes `DBH_ROM_IS` |
| A change of level 1's program or of the bodies' ids | Everything |
| Another guest ELF | Everything but the tier file, whose entries hold for any program of this version |
| A block of a larger shape than any entry | The tier file and what pins it: the keys and the package |

## Limits

- Ethereum only: `import-release` takes a guest whose output is the Ethereum guest's 192 bytes.
- The program's decoded code and dense pages must fit one proof group; the README gives the bound. The
  Ethereum guest is far below it.
- One card only in this version. The range tier file and design W's list for two cards: **not run**.
- A bundle for another program: **not run**. The 160-bit build: **not run**.
