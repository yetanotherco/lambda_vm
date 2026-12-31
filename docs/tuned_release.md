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
desktop CPU with 60 GiB of memory and one RTX 5090. Both packages are of commit `ff69867c0`, with the same tier
file; "generic" is the package of `program-key` over a shared ROM and macro library.

| Mean of the three blocks | Generic | Tuned |
|---|---|---|
| Proving | 8.93 s | 8.98 s |
| Proof | 264,729 B | 263,950 B |
| First verify of a process, 1 thread | 951 ms | 659 ms |
| A second verify in it, 1 thread | 560 ms | 204 ms |
| First verify, 12 threads | 450 ms | 376 ms |
| A second verify, 12 threads | 228 ms | 113 ms |
| Verifier's peak memory, 1 thread / 12 threads | 1.10 / 1.91 GiB | 1.06 / 1.29 GiB |
| Package, with both bundles | 131 MB | 226 MB |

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
| Recorded blocks | 151 mainnet blocks: 25475471, 25481021, 26427147, 26605583 to 26605630, and 100 of 26609735 to 26610068 | people: any blocks do |
| Tier file | The VM's own, from its source (step 2) | people: how its entries are placed, in `prover/src/lfm/ladder.rs` |

No file is written or edited by hand: every file is a program's output from these inputs. The numbers people
chose that are part of the format, not of a release, are in the source: above all the ladder of table sizes
a tier is cut to, and the block shape it is scaled from (`prover/src/lfm/wlfm/canon_tiers.rs`).

**The 424 statements are shapes, not blocks.** Each says how many tables of which kind and height a block
has; no block is read. 66 are one height (0 to 21) for every kind of table, grouped in three ways. 358 are
block-like: 7 page layouts, 15 at one height each, 16 with many pages, 114 with 1 to 32 CPU tables at 19
heights, 50 mixes of CPU, Keccak and elliptic-curve tables, 48 that end in a partial Keccak group, 96 with
a short Keccak group, and 12 whole blocks.

**Blocks to record from.** The recordings give the bundle its pieces. More and more varied blocks give the
verifier fewer pieces to derive. None of them can make a wrong proof pass.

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

**2. The tier file.** The VM's own, which `program-key` takes from its own source: the same for every
guest, with an entry for the largest run the prover is known to make (README, Release files). No block is run.

```sh
cli-v program-key vm.key $G --ethrex -o tiers.pkg
cp tiers.pkg/files/one-card.tiers .
```

The release below was made one step earlier, with a ladder of 161 entries that the VM's own file replaces
(BLAKE3 `a0b9e13c97aa03de52cbe4b4ad9d552b0e45f7c833f5abc7f9761cc4689a0976`; its proportions were taken from 224 mainnet
blocks). **The release has not been made again with the VM's file.** Made now, its tier
file, bundles, keys and package have other digests; nothing that goes into the ROM or the macro library changed.

### Making the VM's tier files again

This is for whoever changes the programs of the recursion's upper levels, or wants to check the files. A release does not
need it. The files are `prover/src/lfm/ladder/compression-<1 to 4>.tiers`, pinned in `prover/src/lfm/ladder.rs`:

| Compression | Entries | Bytes | BLAKE3 |
|---|---:|---:|---|
| 1 | 725 | 285,123 | `ecfb7cb2188aec99f93c84f46c309fd787a2ba655e7b8c29a4050d749fbeeaa5` |
| 2 | 992 | 507,626 | `177aef3e281d1dcaccf5f4799cedd0fa5894777c448aa8bdc7436c6f8a90f495` |
| 3 | 992 | 507,656 | `e7e9e67da1eecf408055c1770b5aeacab14b83ff421acf3e700d4c6db4fc2586` |
| 4 | 992 | 522,465 | `dc3671efe067e5b9d73b8893faba6fd4357f065abab1ec9c1f54a8539793e0e5` |

`lean_plan ladder` makes one entry a process and `lean_plan tiermerge` joins them, in any order. `<elf>` is any program that
runs on no input, for example one of `make compile-programs-asm`: no entry depends on it. Do it in a shell with no
`LAMBDA_DESIGNB_*` word set (step 7 sets some; the tool refuses `LAMBDA_DESIGNB_TIERS`).

```sh
mkdir entries
lp-v ladder <elf> 4 count                                  # how many sizes: 992, the smallest first
lp-v ladder <elf> 4 <index> entries/<index>.tiers          # each index from 0 to 991
lp-v tiermerge one-card.tiers new entries/*.tiers          # prints the file's BLAKE3
cmp one-card.tiers prover/src/lfm/ladder/compression-4.tiers
```

The most memory an entry took, by the size it is made for:

| Level-1 rows | Index at compressions 2 to 4 | Memory |
|---|---|---:|
| Under 20 M | 0 to 525 | 10.8 GB |
| 20 to 100 M | 526 to 922 | 12.4 GB |
| 100 to 300 M | 923 to 965 | 26.1 GB |
| 300 to 700 M | 966 to 985 | 41.1 GB |
| 700 M to 1,000 M | 986 to 990 | 59.5 GB |
| 1,216 M | 991 | 78.3 GB |

So run several at once, as many as the memory holds by this table, and the last one alone (about 135 seconds on 32 threads).
On a machine with 16 cores, 32 threads and 125 GB, compressions
4, 3, 2 and 1 took 36.7, 32.1, 24.3 and 11.1 hours of processor time; compression 2 took 73 minutes and 3 took 89.

Of the 992 sizes, compression 1 refuses the 267 that one chain does not close. By index: 669, 689, 691,
698-699, 702, 704, 710-711, 716-717, 719, 721-723, 725-726, 728, 730, 734-735, 738, 741, 743, 745-761, 763, 765, 767 and
769-991. The tool says so, writes no file and ends with code 1, after up to 43 GB of memory for the largest. The
other 725 are merged.

**Every change of a pinned tier-file digest gets a full derivation on another machine**: every entry of the file made
again there from the same source, and the digest equal. A wrong entry lets a false proof verify, and nobody can see one by
reading the file. For the four one-card files that was done: a second machine, from a fresh clone and with another `<elf>`, gave
the same bytes. It shows that the files are what the source makes. It does not show that the source is right, since the
source, the toolchain and the kind of processor were the same, nor that the sizes cover every run.

CI builds again only the smallest entry of each number of levels: 2, 3 and 4 at compressions 2 and 3, 2 to 5 at compression
4, and 2 at compression 1, which has no other. The smallest entries of 5 levels at compressions 2 and 3 are too large for it.

**The files for two cards.** In a proof made on two cards each card makes a level 1 of its own, a leaf, over its
part of the block, and a wrap over it; one more level joins the two wraps. Such a proof is checked against two
files, at compression 3 only, pinned in `ladder.rs` beside the others:

| File in `prover/src/lfm/ladder/` | An entry for | Entries | Bytes | BLAKE3 |
|---|---|---:|---:|---|
| `two-cards-3.list` | each size of a leaf | 745 | 333,445 | `4d4d18a52b61fec6d6267144082a07f0aad8fb6350adadf0497252bb5ba5ff55` |
| `two-cards-3.pairs` | each ordered pair of the list's 49 wrap shapes | 2,398 | 1,293,779 | `085eb606469a785ac0d2fc8d069c88929c9c2253a315ce8352840d69dc6a0657` |

`program-key` puts both in every package, whatever its one-card compression, and its key pins the pair file, whose rule names
the list. The list has the dense sizes below but for 20, whose wraps have a shape that at most two
sizes give, since the pair file grows with the square of the shapes; and a coarse size each time the groups double, to
512 groups, 468 M rows. No block and no program is behind an entry.

**Two cards do not cover every block.** Two kinds of block have no entry:

- One with a leaf that no size has room for in every chip. The largest size has 468 M rows, but a leaf with fewer can be
  past it in one chip. The next size, and the largest run, are left out: they need a chain of five levels even beside the
  smallest wrap, and the builder makes four. That is checked only by a test run by hand,
  `sizes_past_the_two_card_list_join_nothing`: run it after any change of how a wrap or a join is built.
- One whose leaves give one of three pairs of the 2,401. With A the wrap over the leaf of 235 M rows and B the one over the
  leaf of 468 M: (A, B), (B, A) and (B, B). They too need a fifth level. An entry would not help today: the two leaves have
  234 and 460 tables, and a worker's leaf may have 140.

Both follow from the rows of the two leaves. The coordinator counts them beside the commitments, before a leaf is proved,
looks the entries up as a verifier does, and proves such a block alone at the package's own compression. It does the same
where a worker's leaf has too many tables, or where the block passes a cap only because it is cut in ranges. That one card
can prove the largest of these blocks is not shown: nothing above an entry of 306 M rows has been.

**A worker that leaves.** If the worker is lost while a block is proved, `prove-program` and a series (`prove --inputs`)
try the block once more and then report it as failed; `prove --topology` for one block reports it at once. With a line
`fallback local` in the topology file it proves the block itself instead, more slowly. The line is not there by default,
so add it where every block must be proved.

The list comes first, since the rule of the pair file names its digest:

```sh
mkdir wraps pairs
lp-v two-cards wrap count                                  # 745 and the rows of each leaf, the smallest first
lp-v two-cards wrap <index> wraps/<index>.tiers            # each index from 0 to 744
lp-v tiermerge two-cards-3.list new wraps/*.tiers
lp-v two-cards pair two-cards-3.list count                 # 2,401 and the rows of each of the 49 wrap shapes
lp-v two-cards pair two-cards-3.list <index> pairs/<index>.tiers   # each index from 0 to 2,400
lp-v tiermerge two-cards-3.pairs new pairs/*.tiers
```

For a pair it leaves out the tool says `LEFT OUT`, writes no file and ends with code 0.

On a machine with 16 cores, 32 threads and 125 GB the list took about 9 hours of processor time, with up to 32 GB for
the largest entry, and the pairs 55, with up to 16 GB: about two and a half hours in all.

**The derivation on another machine was done for these two files too**: from a fresh clone, on another processor model and
with another thread count, all 745 and 2,398 entries came out equal, by key and byte for byte, and so did both files. A
change of either file asks for it again. CI checks the identity every entry states, and builds five again: the smallest wrap, the middle one, the smallest
join that ends at level 3 and at level 4, and a join of two shapes, one of them among the largest.

**How the entries are placed.** 255 are coarse, for any mix of tables, up to the largest run. 737 are dense, on the rungs the
format itself cuts a level's tables to, where Ethereum blocks lie: 2,226 mainnet blocks told which rungs to take, and no
entry is a block's own size. So the padding figures on those blocks, below, are in-sample.

**What `check-package` does with a tier file.** It compares the package's with the one in its own source, byte for byte, and
derives the entries of any other file. `check-package --derive-tiers` derives the entries of the VM's own too, one after the
other, which takes some hours (not timed). It needs one run of the program: give an `--input`, any that the program accepts,
if it does not run on the empty one. The Ethereum guest does not.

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

**5. The recordings.** Each block proved with no bundle. About 19 minutes for the 151.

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

**7. The two bundles,** one by each build, from the same recordings in the same order. 46.6 MB and 2.3
minutes each. They differ in the 32 bytes of the build's stamp.

```sh
export LAMBDA_DESIGNB_KEY=rom.bin LAMBDA_DESIGNB_MACROS=macros.bin LAMBDA_DESIGNB_TIERS=one-card.tiers   # not for step 2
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

It ends with `PASS`: here 7 of 7 records visited by 151 proofs, 1,447 groups equal, 0 differences, and 2,220 of
2,225 piece templates stamped (the other 5 hold no leaf and cannot be). About 19 minutes to prove and
4.5 to check.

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

The release made this way from commit `ff69867c0` (every digest is BLAKE3), all of it by builds of that commit but
the tier file (step 2):

| Output | Bytes | What the key pins, or the file's digest | The same for a second person? |
|---|---:|---|---|
| ROM | 85,790,552 | index digest `da49a633aa19fa3ebdad46533b2cc1bce991b3c6593e12329f9bf530d2709a56` | Yes: the same bytes with 4 workers as with 5 (shown on an earlier commit) |
| Macro library | 33,484,611 | header digest `b52d83591482b7cadb6342ae581c89ec3442fc0559acefc48409387f57f5b30b` | Yes: the same bytes with 1, 4 and 6 statements at once (shown on an earlier commit) |
| Tier file: the 161-entry one, now replaced (step 2) | 164,850 | `a0b9e13c97aa03de52cbe4b4ad9d552b0e45f7c833f5abc7f9761cc4689a0976` | No tool here makes the file. An entry can be made again from it: 7 of the 161 were, and are equal |
| Recordings | about 264,000 each | not pinned | No: a proof's bytes vary from run to run |
| Bundles | 46,560,481 each | verifier `6f5293841b431f9e19749cc28da701b20c54b48a8e7fd14bbd57a02b9e32b496`, prover `d1821764c5a768461b2703fa1ae506cc614edd7ffed623e5d7d6079dff9383f7` | Yes, but for the 32 bytes of the stamp: on an earlier commit two recordings of the same 51 blocks, made by two builds, gave the same bundle |
| Keys | 337 each | they hold the pins above and the guest's prepared roots | As the files they pin |
| Package | 226,378,551 | program key `b719d9608bb43d79c6b4798c989b52a29f3fd74f997325d7531059fe638439ac` | As the files it holds |

The build stamps were `96525d463cf24c0209ae59732512ff2c24b0e12cea9a1486fac2ebbcc9c71ad8` (verifier's build) and
`43a0badb1d354d98fcda4b655062cc2d000db33bf4e2bc21da6455f045c4269a` (prover's): a digest of the sources, the lock
file, the toolchain file and the features, so another person's builds of the same commit have the same ones.

## Checking a release someone else made

| File | What checks it | What stays trusted |
|---|---|---|
| ROM | Step 10 with `DBH_ROM_IS` naming their file, which it reads: your build's own sweep must give its pin. A verify compares every body it derives with the ROM's in full | A body that only a record names is held to its id and to the key's pin |
| Macro library, bundle | `kc-release-gate`: every macro record's structure, and every bundle record and piece that some given proof uses, against the full derivation | Records no given proof uses. The gate says which records it visited |
| Prepared roots | `cli-v verifier-key $G` derives them again from the ELF | |
| Tier file | It is the VM's own, byte for byte (`cmp` with step 2's). `check-package --derive-tiers`, on a package made by `program-key`, derives every entry; `lean_plan ladder` makes the file again (step 2) | Nothing, once every entry was derived |
| Package | Each file is held to the pin in the program key; compare that key's digest with the publisher's | The key itself, as the ELF is |

`check-package` refuses the package of a tuned release by name, because its files are not made from the ELF
alone; use the rows above.

## How well the shapes cover blocks they were not made from

70 mainnet blocks that neither the statements nor the recordings saw, all later than every recorded one: 26610069
to 26610089 without 26610087, and 26622128 to 26622177. Measured on the release above. Blocks months away were
not tried.

| | Blocks |
|---|---:|
| Level-1 bodies the ROM lacks | 0 of the 57 that proved, counted by their verifies. 0 of the other 13, which were not proved here: `program-key` ran them and derived their bodies |
| Proved and verified | 57 of 70 |
| Not proved: their memory forecast, 49 to 52 GiB, is past what a 60 GiB machine allows | 13 |
| A shape no entry of the tier file covers | 0 of 70, the 13 sized without proving them. **Not an independent test:** these blocks are among the 224 the ladder's mixes are from |
| Exact tier entry / a larger one, of the 57 | 15 / 42, with 5.6 % more rows on average and 22.5 % at most |

These are the 161-entry file's figures. On 2,000 mainnet blocks of five other days, run, sized and derived but not
proved, it left none without an entry, none needed a body the ROM lacks, and it added 3.7 % rows on average. The VM's
own file adds 0.45 % on average over the same 2,000 and 20.9 % at most, computed from their sizes. **That is not an
independent test:** those blocks are among the ones that told where its entries are dense.

A tier file made from the blocks alone covers less: the 35 entries of 51 blocks missed 4 of the 13.

The list of statements is not proved complete: that every body a block can need is in the ROM is measured,
not derived. An earlier version of the list missed one body in 38 of 989 unseen blocks, and statements were
added. What a miss does:

| Missing | Effect | What to do |
|---|---|---|
| A shape no tier entry covers: none is known, since the last entry holds the most rows of every chip that a run can have (a bound from measured parts, not a proof) | The prover refuses the block by name and writes no proof. A verifier would refuse it too | Report it: the VM's tier file has to be made again (`prover/src/lfm/ladder.rs`) |
| A body the ROM lacks | Nothing is refused: the verifier derives it itself, and prints how many it took (`DBV LOCAL BODIES`). With 3 missing, no time difference was measured; with 35, about 6 ms on a first verify at 1 thread. The release gate fails on one | Add a statement that has it for the next release |
| A macro record or a recorded piece | Nothing is refused: that part is derived in full, and the verify is slower | Record more blocks |

**A record or piece that is held but does not fit its group** is another matter: the verifier takes both by
their key alone. No block is known that does this: 2,071 blocks that no record was made from had none. One is a
fault of the release, so report it. The verifier says so where it can tell, with a line `DBV REPLAY MISFIT` that
names the group, both keys and what differed, and the commands print the count (`prover::replay_misfits()`).

| What does not fit | A valid proof is |
|---|---|
| A K / C record of another structure than its macro record, or whose recipes do not give its lanes | Accepted: the group's own capture is used |
| A piece whose stamped run fails | Accepted: the group is derived in full |
| One whose rows no tier entry covers (none is known, see above); one that changes the number or the heights of level 1's points, or the shape of the last level; that breaks a memory premise, an item or the evaluation; or that makes the check panic, if the panic unwinds | Accepted by a second pass, which checks the file once more with every group derived in full: level 1 or a level above it is refused, before the last proof is checked. A line `DBV BY KEY` gives the first pass's reason, and how many records were taken by key |
| Any other, one that changes the count of rows within a tier entry included | Accepted by a second pass too: the last proof's layer relation fails |
| Any piece, at the prover | **Not proved:** the prover holds every piece to its template and hands out no proof that differs (`the prover's check beside its proof`) |

How many rows a misfit can add or lose before level 1 has another shape depends on the chip and the block.
Under the VM's own tier file, over 203 mainnet blocks, the chip nearest its edge had room for 37,000 rows more in the median, 0.4 % of level 1.
In the tightest block it was 490 rows more, or 62 fewer. The PUBLIC chip is not counted: it has no room for another
row in any of these blocks, but no group writes to it, so no misfit can.

**Order of deployment:** update every verifier of a tuned release before the coordinators, since an older verifier
refuses a file whose misfit a newer one accepts. A file accepted only after level 1 itself was refused is also refused
by a verifier whose second pass follows the layer relation alone.

`DBV_CROSS=1` derives every group in full beside the ordinary walk and holds both, so it needs much more memory:
10 GB for the two-card file of an ordinary block, and up to 30 GB for the heaviest of 2,200 blocks (at 6 threads).
Run it without `--memory-mode low`: a walk in batches is not held leaf by leaf, so a K / C record with a wrong value is
refused by level 1's columns alone, which name a count of tables and no group.

A second pass costs time and memory: about what a generic verify costs, on top of the first. Measured on the
one-card file of mainnet block 25481021 with a piece that does not fit, against the same file under the right bundle:

| Threads | In one pass | With `--memory-mode low` |
|---|---|---|
| 1 | 1.9 s and 1.3 GB, against 0.55 s and 0.95 GB | 3.7 s and 1.1 GB, against 0.74 s and 0.8 GB |
| 32 | 1.0 s and 4.9 GB, against 0.36 s and 1.3 GB | 1.9 s and 4.8 GB, against 0.48 s and 1.5 GB |

A wrong proof gets
one too when it is refused after the walk took a record by key and before the last proof's checks that follow the
layer relation, and so does a valid proof made with another bundle than the key pins. Both are refused by it again.
The full check and the release gate have no second pass and refuse every record that does not fit. A failed
allocation or a stack overflow is not a panic that unwinds: it ends the process, with no verdict and no second pass.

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

## Limits

- Ethereum only: `import-release` takes a guest whose output is the Ethereum guest's 192 bytes.
- The program's decoded code and dense pages must fit one proof group; the README gives the bound. The
  Ethereum guest is far below it.
- One card only in this version. The range tier file and design W's list for two cards: **not run**.
- The security accounting ([SOUNDNESS.md](../prover/src/lfm/SOUNDNESS.md), section 7) sums the errors of a whole proof. Every opening chain targets 128 bits and has the same size and query counts under every tier entry; what grows with the proof is the number of chains, M. With proven bounds only the sum is about 129.3 - log2 M bits (DKT26 Theorem 4.4), or 122.4 - log2 M under BCHKS25 Theorem 4.6 as printed. The largest of 2,224 mainnet blocks planned under these files has 130 chains: 122.3 bits (115.4). For statements our prover makes, a proof under the largest entry has up to 1,367 chains: 118.9 bits (112.0). The format allows more. No proof has been made above a level 1 of about 306 million rows (about 980 chains: 119.4 bits, 112.5).
- **Blocks with very many call tables are packed another way.** The slot plan has one place in a group for each of the two large
  SHA-256 table kinds, and one for BSWAP64, which PUSH opcodes fill. A block full of either would get about one such table a
  group, and level 1 grows with the groups. A block whose call tables ask for more than 128 slot groups is packed the ordinary way
  instead, from its table counts alone: it has the same packing on every machine. BLAKE2b's round tables do not count, since two
  fill a group either way. No mainnet block we have read comes near: the highest of 2,224 has 18. A block switches from about 4
  million gas of 4 KiB hashes on, or 52 million of PUSH.
  - The verifier derives such a block's part of level 1 itself: on one thread about 2 to 3 s for SHA-256 blocks and 4 s for PUSH.
  - Its memory follows the number of its tables. SHA-256 blocks of 60 million gas, with inputs of 0 bytes to the longest, peak at
    51 to 66 GiB and are admitted from hosts of 78 to 86. With 31.5 million gas of 4 KiB hashes a block peaks at 36 and needs a
    host of 55. In slot groups (1,012 of them) it did not fit a host of 120: a prove was stopped at 117 GiB. 60 million gas of
    PUSH32 peak at 72 GiB, and at 94 in slot groups.
  - What a packing of its own could still gain: SHA-256 groups in the slot plan, as CPU and KECCAK_RND have, about 31 groups by
    estimate, would keep the prepared shapes and so the fast verify. It changes the slot list, and with it the format, the key
    version and the recorded release files, so it belongs with the next change of format.
- The rows a block is padded up to its tier entry are known only once level 1's program exists, so the memory forecast made
  before the tables are built does not hold them. The prover forecasts level 1 again there, with its padding, prints it,
  and warns if that forecast, without its margin, passes the target and the 10 GiB it leaves. It refuses nothing: this forecast
  often reads too high. 71 million gas of BLS G1 MSM is forecast there at 120.6 GiB and was proved on a host of 120, with a peak
  of 111.5. A block can peak above its target: the most seen is 2.6 GiB, on 60 million gas of BLS G1 MSM on a host of 104.
- A bundle for another program: **not run**. The 160-bit build: **not run**; the VM's tier files are for chains of 128 bits
  with BLAKE3 and the cubic extension, and a build with `security-160`, `blake2b-256` or `ext4` does not take them: it needs
  `--tiers` with entries made in that build.
