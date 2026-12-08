# Roadmap

The [public roadmap](https://yetanotherco.github.io/lambda_vm_roadmap/) tracks planned work.

| Implemented component | Description |
| --- | --- |
| Guest execution | The CPU dispatches memory, arithmetic and accelerator operations to trace tables. [VM tables](../prover/src/lib.rs#L547) |
| Base proof | BLAKE3 WHIR commits groups of polynomials. A batched argument checks the tables and their LogUp lookups. [Block format](../prover/src/block_whir/format.rs#L712) |
| Recursion | The default two-level chain verifies the base block and then its verifier. Range proofs can split groups across leaves and join their claims. [Levels](../prover/src/lfm/levels.rs#L1) · [Range verifier](../prover/src/lfm/cluster_levels.rs#L1387) |
| Security target | The parameter analysis gives the weakest-round estimate and the error summed across the published block proof. [Production proof security](cryptography/security.md) |
