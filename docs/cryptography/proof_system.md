# Proof system

The prover commits the execution tables in groups with WHIR over BLAKE3. After the commitments and their out-of-domain answers enter the transcript, the prover and verifier derive common challenges. Each group proves its AIR constraints and LogUp contributions and opens the committed columns. The verifier checks the total contribution against the indexed bytes of public output. [Default format](../../prover/src/block_whir/format.rs#L712) · [Block protocol](../../crypto/stark/src/multilinear_block.rs#L1) · [Public output check](../../prover/src/block_whir/verifier.rs#L547)

The default compression profile has two recursion levels. The first verifies the base block. The second verifies the first proof. The host derives the verifier programs from the trusted guest ELF and the statement, checks their instruction columns, and verifies the final proof. [Recursion specification](../../spec/recursion_levels.typ) · [Level derivation](../../prover/src/lfm/levels.rs#L119) · [File verification](../../prover/src/lfm/levels.rs#L2775)

The production target is 128 bits. The weakest round has 129.06 bits under the stated proximity bound. Summing the errors in the default published block proof gives about 123 bits. [Security assumptions and estimates](security.md) · [Production parameters](../../prover/src/security_posture.rs#L7)
