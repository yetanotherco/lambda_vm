# Executor Test Fixtures

## Ethrex private inputs

The `ethrex_*.bin` files are rkyv-serialized `ethrex_guest_program::l1::ProgramInput`
values consumed by the ethrex guest (`executor/programs/rust/ethrex`).

The native-reference tests live in `tooling/ethrex-tests` (a detached
workspace: ethrex pins rkyv `unaligned`, which must not feature-unify with the
main workspace's aligned proof format).

The ethrex guest, the native test reference, and the fixture generator are all
pinned to the same ethrex revision — a commit on ethrex `main`:

```text
https://github.com/lambdaclass/ethrex.git
797df5540c7d35cafd69b6971a74b2a49c67d1dd
```

Five manifests carry that pin, not one. `scripts/set_ethrex_rev.sh --show` prints
it and fails if they ever disagree.

The guest builds its ethrex crates from a fork of that commit: a `[patch]` in
`executor/programs/rust/ethrex/Cargo.toml` points them at yetanotherco/ethrex, branch
`lambda-vm/jumpmap` (the pinned commit plus two that keep jump destinations as a bitmap).
`ProgramInput` is the same in both, so the fixtures and the native reference stay on the
pin and also check the forked guest against unpatched ethrex. `--show` fails unless the
fork's recorded base (`# ethrex-fork-base:` in that manifest) is the pin, and a re-pin to
another commit refuses until the fork is rebased onto it.

### Generation

These blobs are generated reproducibly by the in-repo tool `tooling/ethrex-fixtures`
(in-memory, offline — no RPC). It builds a synthetic block with N signed ETH
transfers from a funded genesis account and serializes the resulting
`ProgramInput`:

```bash
cd tooling/ethrex-fixtures
cargo run --release -- 0  ../../executor/tests/ethrex_empty_block.bin   # empty block
cargo run --release -- 1  ../../executor/tests/ethrex_simple_tx.bin     # 1 transfer
cargo run --release -- 10 ../../executor/tests/ethrex_10_transfers.bin  # 10 transfers
cargo run --release -- 4  ../../executor/tests/ethrex_bench_4.bin distinct  # recursion profile
cargo run --release -- 1  ../../executor/tests/ethrex_pre_osaka_modexp.bin modexp-failure
```

`ethrex_pre_osaka_modexp.bin` is one transaction to a contract that calls MODEXP
with 97 bytes of input declaring a 2^48-byte base and reverts if the call
succeeds. The block is built under Osaka rules (whose operand cap fails the call
before anything is sized) and its input's configuration then leaves Osaka out,
so the guest judges it under Prague, where the lengths are uncapped: the guest
must fail the call and accept the block, not die allocating the base
(`tooling/ethrex-tests/tests/pre_osaka_modexp.rs`).

`ethrex_bench_4.bin` is the odd one out: `distinct` mode, and it is read by the
recursion profile target rather than the executor tests (see the Makefile's
`recursion-profile-block-input`). It is committed like the rest, so it is
regenerated and checksummed with them — a rev bump makes every one of these
undecodable, not just the three the executor reads.

It is also the only committed fixture nothing decodes in PR-blocking CI: the other three
go through `rkyv::from_bytes` in `tooling/ethrex-tests`, while this one's single in-repo
reader (`prover/src/tests/page_offset_forgery_poc.rs`) only reads its length.

To regenerate after an ethrex rev bump, re-pin with
`scripts/set_ethrex_rev.sh <40-char-sha>` (all five manifests at once), regenerate the
five locks, then run `make regen-ethrex-fixtures` from the repo root.

The checksums below are refreshed by that same run, so they catch a hand-edited `.bin`
but never one that is stale against the pinned rev. `--show` is what catches the cause.

Known fixtures:

```text
ethrex_empty_block.bin
  sha256: 8d6f6061c71c23fad1d5dee26242d631efe0bff8d7f49422c2ba4cde9d4be919
  contents: stateless ethrex empty block ProgramInput (0 transactions)

ethrex_simple_tx.bin
  sha256: c40bce364f22758ab7fa6fe8b45ce4c305dee5add4536ef6dca0e74e410e2729
  contents: stateless ethrex block with one plain ETH transfer transaction

ethrex_10_transfers.bin
  sha256: 4d862e8537284729ff11c7bcf91c971e562dd6bbce2a1e181ba5bf48cb6b65cf
  contents: stateless ethrex block with ten plain ETH transfer transactions

ethrex_bench_4.bin
  sha256: 03ed0d175622af6ef9a981d7652ba7c86630b9473f49cae17edf649724b704e1
  contents: stateless ethrex block with four plain ETH transfers, `distinct` mode
            (N senders -> N recipients); read by the recursion profile target

ethrex_pre_osaka_modexp.bin
  sha256: 6729b606e6be7f75df597f9211a3e6f907f5848f55d5ddf19da6d6bff6707a76
  contents: stateless ethrex block with one call to a contract whose MODEXP call
            declares a 2^48-byte base, under a configuration without Osaka
```

## Real-block fixtures

The blocks above are synthetic (N plain ETH transfers over a small genesis).
For a representative workload — real contract execution, real trie depth, real
bytecode — `make ethrex-real-block-fixture` downloads
`ethrex_mainnet_25368371_797df554.bin` (1,110,183 B) from the `bench-fixtures-v1` release
and verifies it against `ETHREX_REAL_BLOCK_FIXTURE_SHA256` in the Makefile before
moving it into place. It is gitignored rather than committed, so the checksum
lives next to the URL in the Makefile rather than in the table above (the checksum
script only covers committed fixtures). See
`tooling/ethrex-block-converter/README.md` for how the fixture is produced and
repointed.
