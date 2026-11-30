# Test vectors for KZG point evaluation (0x0a) and the BLS12-381 precompiles (0x0b-0x11)

The provider's host tests (`src/tests/`) and the guest tests (`executor/tests/kzg_bls.rs`) run
these through the precompiles, byte for byte: the output on success, an exceptional halt on
failure, and the gas. Every file except the two go-ethereum MultiExp subsets is the upstream
file byte for byte, gzipped (`gzip -9 -n`); `src/tests/vectors.rs` checks each decompressed
file's sha256 against the upstream file's (table there).

## eip-2537/

`github.com/ethereum/EIPs`, commit `b747d44e474129ddc4f70e34eb1e61e7e97f5d8a`,
`assets/eip-2537/*.json`: all 18 vector files (the `*.md` notes are not vectors). The
`mul_G*` files run through the MSM precompiles with one pair, as the EIP says.

## go-ethereum/

`github.com/ethereum/go-ethereum`, commit `6fe8b63d41be9218808adb9b25d6b21c55b37b54`,
`core/vm/testdata/precompiles/`: `pointEvaluation.json` and every `bls*.json` and
`fail-bls*.json` file (19 files).

`blsG1MultiExp.json` (3.6 MB, sha256 `b2603f68…f33a`) and `blsG2MultiExp.json` (2.5 MB, sha256
`f9b3fabe…d926`) are too large to keep whole, so `*-subset.json.gz` keep, in upstream order and
otherwise unchanged, every case of at most 128 pairs except the random `matter_g*_multiexp_N`
cases with `N >= 10` (90 a file, 16 pairs each): 59 of 154 G1 cases and 60 of 153 G2 cases. Left out: those, and
`g1msm-{256,512,1024,2048,4877}-jwasinger` and `g2msm-{256,512,1024}-jwasinger`. The
discount-table cases of `eip-2537/msm_G*_bls.json` cover every gas-relevant size (1 to 149
pairs), and the random differential test covers large sizes. The full upstream files run on a
build server through `GETH_MULTIEXP_DIR` (the BLS12-381 host tests).

Subset rule, in Python, over the upstream file:

```python
keep = lambda x: len(x["Input"]) // 2 // pair_len <= 128 and not (
    re.fullmatch(r"matter_g[12]_multiexp_(\d+)", x["Name"])
    and int(re.fullmatch(r"matter_g[12]_multiexp_(\d+)", x["Name"])[1]) >= 10)
open(out, "w").write(json.dumps([x for x in cases if keep(x)], indent=2) + "\n")
```

with `pair_len` 160 (G1) or 288 (G2), gzipped with mtime 0.

## kzg/

`verify_kzg_proof.txt`: the consensus specs' `verify_kzg_proof` vectors (kzg-mainnet), all
122 cases, as `github.com/ethereum/c-kzg-4844` carries them at commit
`e125905e5e01186e6ccb7a0ced4845bf7eddbcfe` (tag v2.1.8), `tests/verify_kzg_proof/kzg-mainnet/
<case>/data.yaml`. One case a line: the case's directory name, then its `commitment`, `z`, `y`
and `proof` (hex without `0x`) and its `output` (`true`, `false` or `null`), cases in name
order.
