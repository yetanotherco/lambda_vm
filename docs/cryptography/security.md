# Production proof security

**128-bit target.** The weakest round has 129.06 bits under [BCHKS25 Theorem 4.6](https://www.math.toronto.edu/swastik/rs-proximity-gaps-2025.pdf#page=28)
(mutual correlated agreement up to the Johnson radius). The sum of all errors in the compression
profile 1 block proof corresponds to about 123 bits. BLAKE3's 256-bit output caps the claim at
128 bits.

The theorem's own proof in BCHKS25 is an outline. Its bound is proven in full, and in fact
improved, in [DKT26 Theorem 5.12](https://eprint.iacr.org/2026/2056), and the printed line and curve bounds are machine-checked in Lean in
[ArkLib](https://github.com/Verified-zkEVM/ArkLib) (standard axioms only). The figure uses the theorem as printed. Its `m` is twice what
the proof needs (the authors confirm the missing factor of 2), so the figure is conservative:
the corrected `m` gives a few bits more. The fully proved bound that is already peer reviewed
(BCGM, CCC 2026) is quadratic in the domain size and gives about 87 bits at the same parameters.
