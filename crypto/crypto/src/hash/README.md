# Hash functions

This folder contains the hash functions the proof system uses:
- [BLAKE3](./blake3/): the single-chunk `Blake3Chain` used for Merkle trees and the transcript, with its platform seam in [`platform_blake3.rs`](./platform_blake3.rs)
- [Keccak-256](./sha3/mod.rs), with its platform seam in [`platform_keccak.rs`](./platform_keccak.rs)
- [Poseidon](./poseidon/), a generic algebraic hash ([paper](https://eprint.iacr.org/2019/458.pdf)), and [Poseidon1 at width 16](./poseidon1_w16/), the constants of the recursion levels' hash socket

For an introduction to hash functions, see [this intro](https://blog.alignedlayer.com/introduction-hash-functions-in-cryptography/) and [its follow-up](https://blog.alignedlayer.com/design-strategies-how-to-construct-a-hashing-mode-2/).
