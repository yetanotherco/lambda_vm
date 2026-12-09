# S3 and S2 FRI vectors (group-leaf FRI layers, one-row openings)

Test vectors for the S3 proof-format lever (`LAMBDA_VM_ZF_FRI=dp`,
`ProofFormat.fri_mode = FriMode::Dp`): committed FRI layer `j` folds by
`2^{d_j}` and commits groups of `2^{d_j}` consecutive values per leaf. They are
the oracle for the device prover (group-leaf commits, multi-fold kernels, query
gathers) and the in-guest verifier (group folds, group-leaf walks, slot checks).

The generator (`crypto/stark/src/fri/vectors.rs`) and its staleness test went
with the univariate prover; the files are frozen. Their remaining reader is
math-cuda's card test `tests/fri_group_tree.rs`.

## Conventions

- Field: Goldilocks `p = 2^64 − 2^32 + 1`. An extension element is `[c0, c1, c2]`
  (canonical `u64` limbs) of `Degree3GoldilocksExtensionField`.
- A layer of length `n = 2^b` on the coset `o·⟨ω_n⟩` is stored in
  **bit-reversed order**: position `p` holds `f(o·ω_n^{br_b(p)})`, where
  `ω_n = F::get_primitive_root_of_unity(b)` (the LDE domain's root).
- Binary fold (unchanged, `fri_functions::fold_evaluations_in_place`): for the
  pair at positions `(2j, 2j+1)` = points `(x_j, −x_j)`,
  `out[j] = (lo + hi) + x_j⁻¹·ζ·(lo − hi)` (no ½: the terminal polynomial
  absorbs the `2^{total_folds}`). Then the coset squares: offset `o → o²`.
- **Group fold** of exponent `d` with challenge `ζ`: `d` binary folds with
  `ζ, ζ², ζ⁴, …, ζ^{2^{d−1}}`. It equals `2^d·Σ_{i<2^d} ζ^i f_i(Y)` for
  `f(X) = Σ X^i f_i(X^{2^d})`.
- **Group leaf** `g` of a layer with exponent `d` = the values at positions
  `g·2^d .. (g+1)·2^d` (the fiber `x_g·⟨ω_{2^d}⟩`, bit-reversed), hashed as ONE
  leaf with the configuration's `Batched` leaf backend over those `2^d` ext
  values in position order (`hash_data_from_slices(group, [])`). Parents use
  the configuration's parent hash (as every STARK tree). At `d = 1` this is
  exactly today's pair leaf (the `StarkHash` two-element invariant).
- A query with pair index `ι` (sampled as today, `sample_u64(lde/2)`) sits at
  position `p_1 = ι` of committed layer 1 (fold 0 is the uncommitted binary
  fold of the DEEP pair `p₀(υ), p₀(−υ)`, `υ` = LDE point at position `2ι`).
  At committed layer `j`: `leaf = p_j >> d_j`, `slot = p_j & (2^{d_j} − 1)`,
  `p_{j+1} = p_j >> d_j`. The terminal position is `ι >> Σ d_j`.
- Checks per layer: the group hashes to the leaf and authenticates at `leaf`
  with a path of exactly `layer_log_len − d_j` siblings; `group[slot] == v`
  (the value the previous fold produced); `v ← group fold with ζ_{j+1}`,
  using `x_g⁻¹ = y⁻¹·ω_{2^d}^{br_d(slot)}` (`y` = the query's point at this
  layer). Finally `terminal[p] == v`.
- Transcript (unchanged in form): `γ` → per committed layer: sample `ζ_j`,
  append `root_{j+1}` → sample the final `ζ` (if anything folds) → terminal
  coefficients → grinding nonce → `ι`s. `zetas` has `layers + 1` entries.
- Proof encoding: under `dp` the flat `layers_evaluations_sym` of each query
  carries every layer's FULL group (`Σ 2^{d_j}` values, the query's own value
  included); under `pair` (today) one sibling per layer.

## Files

**(a) `a_schedules.json`** — the fold-schedule DP (`fri::schedule::fri_schedule`)
at terminal logs `T ∈ {4, 9, 10}`, queries `Q ∈ {3, 110}`, cap `off`/`auto`,
LDE log `B = 6..24`, chains `s3` (from `b0 = B − 1`, row-pair openings) and
`s2` (from `b0 = B`, for S2 later). `cost_q_ns` is `Q ×` the per-query
cost-law price (`weights_ns` in the file header). Production:
base legs `T = 9`, LFM proofs `T = 10`, `Q = 110`.

**(b) `b_group_folds.json`** — the KAT codeword: `2^7` ext values on the coset
`3·⟨ω_128⟩` (bit-reversed). Value `i` = three consecutive SplitMix64 outputs
(each reduced mod p) from state `0x5a4646524933` (`fri::vectors::splitmix64`:
`s += 0x9e3779b97f4a7c15; z = s; z = (z ^ z>>30)·0xbf58476d1ce4e5b9;
z = (z ^ z>>27)·0x94d049bb133111eb; out = z ^ z>>31`). For `d = 1..6`:
`zeta` (SplitMix64 from state `0x5a4646524933 + d`) and `folded`, the codeword
after `d` folds (length `2^{7−d}`, bit-reversed on the coset `3^{2^d}·⟨ω⟩`).
The generator asserts the verifier's group fold of every group reproduces it.

**(c) `c_leaf_digests_{keccak,blake3}.json`** — for `d = 1..6`: the leaf
digest of the KAT codeword's first group (values `0 .. 2^d`), and the root of
the whole KAT codeword committed as a group-leaf layer tree (`2^{7−d}` leaves).
Digests are the 32-byte node encoding, hex.

**(d) `d_proof_{keccak,blake3}_{pair,dp,dp_3_1_3,cap_pair,cap_dp}.{json,rkyv}`** — one small
proof per format: `LogReadOnlyRAP<Goldilocks, Goldilocks³>` (one aux column),
`2^10` rows of reads `(i % 5 + 1, 10·(i % 5 + 1))`, blowup 4 (so `B = 12`),
`fri_final_poly_log_degree = 2` (`T = 4`), 3 queries (20 for the `cap_*`
formats), grinding 0, coset
offset 3, proved with `DefaultTranscript::new(&[])` by `GenericProver<…, H>`.
`.rkyv` is the proof's rkyv bytes (`StarkProof`, the wire format of record).
The JSON has the layout (`schedule`, `legacy_encoding`, `total_folds`,
`terminal_len`), the FRI `fri_roots`, all `zetas` and `terminal_coeffs`, and
per query `iota`, the DEEP pair (`deep` = p₀(υ), `deep_sym` = p₀(−υ)),
`terminal_position`, and per layer `position`, `leaf`, `slot`, the opened
`values` (the full group under dp; the single sibling under pair) and the
authentication `path_len`. Formats: `pair` (today, all-ones schedule),
`dp` (the DP's schedule at `Q = 3`, cap off: `[3, 2, 2]`), `dp_3_1_3` (an
explicit uneven schedule via the test hook `fri_schedule_override`: unequal
neighbouring exponents are what catch a fold-count off-by-one), and the
Merkle-cap pair: `cap_pair` (`LAMBDA_VM_ZF_CAP=auto`, today's
FRI) and `cap_dp` (`auto` cap and the DP's schedule), at `Q = 20` so that
`auto` caps every tree at height 3. Their JSON adds `merkle_cap`,
`trace_tree_depth`, `trace_cap`, `fri_tree_depths` and `fri_caps` (the
verifier's `StarkCaps`); each capped tree's `2^c` cap nodes ride at the end of
query 0's authentication path (the owner path, `D − c + 2^c` nodes; every
other query carries `D − c`). The cap changes no transcript value: `cap_dp`'s
roots and `zetas` equal `dp`'s.

**(e) S2 — one-row openings with a committed FRI input.**

`e_leaf_digests_{keccak,blake3}.json` — one-row trace-tree leaves: a KAT
base matrix (16 rows × 5 columns, SplitMix64 from `KAT_SEED + 100`, one output
per value, reduced mod p) and an ext3 matrix (16 rows × 2 columns, from
`KAT_SEED + 200`, three outputs per value), each read as bit-reversed LDE
columns and committed at `rows_per_leaf = 1` (leaf `i` = the row at
bit-reversed position `i`) and, for comparison, at `rows_per_leaf = 2` (today:
rows `2i`, `2i + 1`). Every leaf digest and both roots per layout. A leaf
hashes the row's values column by column (`leaves_bit_reversed_grouped`, the
same stream the verifier's `hash_data_from_slices(evaluations, [])` hashes).

`e_proof_{keccak,blake3}_{one_row_pair,one_row_3_2_1_2}.{json,rkyv}` — the
(d) proof shape (same AIR, trace, blowup 4, `B = 12`, `T = 4`, `Q = 3`,
grinding 0) proved with `ProofFormat.one_row = On`:
- every trace, aux and composition tree commits ONE row per leaf and is
  `B = 12` deep (`trace_tree_depth`); a query index `r` is uniform over the
  whole LDE (`query_bound = 4096`, not 2048) and opens leaf `r` of every trace
  tree (`trace_leaf`, `trace_path_len`); openings carry no symmetric row;
- `deep` is DEEP at the ONE point `x_r` = the LDE point at bit-reversed
  position `r` (there is no `deep_sym`);
- FRI layer 0 is the INPUT tree: the DEEP codeword itself (`2^12` values,
  bit-reversed), committed with groups of `2^{d_0}` values; its root is
  `fri_roots[0]` and is absorbed BEFORE the first folding challenge. Transcript:
  `γ` → append `root_0` → per later layer: sample `ζ`, append its root → sample
  the final `ζ` → coefficients → nonce → `r`s. So `zetas` has one entry per
  layer (layer `j` folds with `zetas[j]`), against `layers + 1` for row pairs;
- per layer `j`: `position = r >> Σ_{i<j} d_i`, `leaf = position >> d_j`,
  `slot = position & (2^{d_j} − 1)`; layer 0's slot check is the input-slot
  check `group₀[slot] == deep`; the terminal position is `r >> Σ d_j`.
- Formats: `one_row_pair` (fri = pair: the all-ones schedule from `B`, eight
  pair layers, group encoding), `one_row_3_2_1_2` (an explicit uneven schedule,
  `Σ = 8 = B − T`).

## Not here yet

- A capped vector under one-row openings (the cap composes with one_row on
  the host, `one_row_tests::cap_fri_one_row_matrix_round_trips`, but only the
  row-pair `cap_pair` / `cap_dp` files are exported).
