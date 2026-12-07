# Hash functions

This folder contains the hash functions the proof system uses:
- [BLAKE3](./blake3/): the single-chunk `Blake3Chain` used for Merkle trees and the transcript
- Keccak-256, through its platform seam in [`platform_keccak.rs`](./platform_keccak.rs)

For an introduction to hash functions, see [this intro](https://blog.alignedlayer.com/introduction-hash-functions-in-cryptography/) and [its follow-up](https://blog.alignedlayer.com/design-strategies-how-to-construct-a-hashing-mode-2/).
