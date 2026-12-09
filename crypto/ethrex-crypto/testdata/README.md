# Test vectors for KZG point evaluation (0x0a), the BLS12-381 precompiles (0x0b-0x11) and P256VERIFY (0x100)

The provider's host tests (`src/tests/`) and the guest tests (`tooling/ethrex-tests/tests/kzg_bls.rs`) run
these through the precompiles, byte for byte: the output on success, an exceptional halt on
failure, and the gas. The EIP-2537 and go-ethereum JSON files are gzipped upstream files
(`gzip -9 -n`), with two MultiExp subsets. `src/tests/vectors.rs` checks the upstream files'
decompressed SHA-256 digests.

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
pairs), and the random differential test covers large sizes. Set `GETH_MULTIEXP_DIR` to the
directory containing the two full upstream JSON files to run them on the host and in the
guest. Both test suites check the full files' SHA-256 digests before running them.

Subset rule, in Python, over the upstream file:

```python
keep = lambda x: len(x["Input"]) // 2 // pair_len <= 128 and not (
    re.fullmatch(r"matter_g[12]_multiexp_(\d+)", x["Name"])
    and int(re.fullmatch(r"matter_g[12]_multiexp_(\d+)", x["Name"])[1]) >= 10)
open(out, "w").write(json.dumps([x for x in cases if keep(x)], indent=2) + "\n")
```

with `pair_len` 160 (G1) or 288 (G2), gzipped with mtime 0.

## bls_edge_cases.json

Local EIP-2537 regressions in the upstream JSON layout, with the precompile address in
`Address`. One G1 input lies off the curve and must halt in addition, MSM and pairing.
Sixteen field elements map through the G1 isogeny's kernel and must return infinity.
Three MAP_FP_TO_G1 inputs hit the SWU map's exceptional case (u = 0 and the two square
roots of -1/11). Four MSM inputs put a point outside the subgroup (G1 and G2) behind
scalar 0 or scalar r and must halt.
The host checks these against blst, and the same cases run in the guest.

## kzg/

`verify_kzg_proof.txt`: the consensus specs' `verify_kzg_proof` vectors (kzg-mainnet), all
122 cases, as `github.com/ethereum/c-kzg-4844` carries them at commit
`e125905e5e01186e6ccb7a0ced4845bf7eddbcfe` (tag v2.1.8), `tests/verify_kzg_proof/kzg-mainnet/
<case>/data.yaml`. One case a line: the case's directory name, then its `commitment`, `z`, `y`
and `proof` (hex without `0x`) and its `output` (`true`, `false` or `null`), cases in name
order.

`point_evaluation_edge_cases.txt` uses the same layout for local encoding and subgroup
regressions and their valid controls. Both the host differential against c-kzg and the
guest vector test read this file.

The opt-in `test_ethrex_real_block_vm_kzg` test uses the two mainnet witnesses in
`KZG_BLOCK_FIXTURES`. It pins their digests and block hashes and compares the guest's
committed output with native ethrex. Run it on the build server after building the ethrex
guest.

```sh
cargo test --manifest-path tooling/ethrex-tests/Cargo.toml --locked --release \
    --test kzg_mainnet -- --ignored --nocapture
```

## BN254 (0x06–0x08)

The three `go-ethereum/bn256*.json.gz` files contain all 16 addition, 19 multiplication and
14 pairing vectors from the geth revision above. Their uncompressed SHA-256 digests
are `a5e6e81aceb187e41006a14583a7feebcb03060f9b9f083613271477b9091fae`,
`aed562c718b07d13363748b1311614b5c709b9517a230eb86e347c78bfbdae19` and
`1011b31345f6470ebc409b674f0f4a9318ac23e9a0fab5052aee3b77901310f1`, respectively.

`execution-specs/bn254.json.gz` contains 371 precompile calls from the
[execution-specs Byzantium tests](https://github.com/ethereum/execution-specs/tree/b4520550591e1fdac0d18424f10c7d34e9cb3887/tests/byzantium).
The inputs and expected results are the Cartesian products of the pytest parameters in
`eip196_ec_add_mul/{test_ecadd,test_ecmul,test_gas}.py` and
`eip197_ec_pairing/{test_ecpairing,test_ecpairing_fuzzed,test_gas}.py`, serialized with
each family's point and scalar encodings. Each row names its source module, test and parameters.
The projected gas tests specify Osaka costs, including the exact and one-gas-short boundaries.
`StartGas` carries the forwarded gas where the upstream case specifies it. Empty failure
returndata is encoded as `ExpectedError`. The host and guest runners exercise LEVM's
precompile entry. The uncompressed SHA-256 is
`35567fb476edffa4c72a1bb48a4efe4a7e8b6026edb9a2939e20ca6b8a6cbf09`.

## p256/

P256VERIFY (`0x100`, EIP-7951), run by `src/secp256r1/tests.rs` (gzipped with `gzip -9 -n`;
the tests check each upstream file's SHA-256 after decompressing):

- `p256Verify.json.gz`: `github.com/ethereum/go-ethereum`, commit
  `b3131f00a38e1e886433cb877ad3b9701b596ed5`, `core/vm/testdata/precompiles/p256Verify.json`
  (782 cases, sha256 `72be7195…214d`).
- `eip-7951-test-vectors.json.gz`: `github.com/ethereum/EIPs`, commit
  `d386b29b5a31bd5cfd8d21bbf4e8a0c87734085e`, `assets/eip-7951/test-vectors.json` (781 cases,
  sha256 `6ed75dff…1d6d`; its gas, 3450, is the earlier RIP-7212 price).
- `ecdsa_secp256r1_sha256_p1363_test.json.gz`: `github.com/C2SP/wycheproof`, commit
  `878e5366008753df2064d40c49f8e2f50f9c6af7`, `testvectors_v1/ecdsa_secp256r1_sha256_p1363_test.json`
  (262 tests, sha256 `c60de693…c986`).

`pairing-witness/` contains raw mainnet precompile calldata used in the pairing
residue tests. The BN254 and KZG calls come from the archived block traces. The
BLS call is from the GP2 replay of 26358276 (transaction 182, trace address
`[0,197]`). SHA-256 prefixes over the uncompressed calldata are
`9c392d553f684a44` (26427147 BN254), `53e19286d5744c81` (26427147 KZG),
`c437b3e14f8aef5a` (26358276 BLS) and `56416586f4d9d5b9`
(26428022 BN254, 145 terms returning zero).
