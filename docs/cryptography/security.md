# Production proof security

**128-bit target.** The weakest round has a proven bound of 129.06 bits given mutual correlated
agreement up to the Johnson radius. The sum of all errors in the default published block proof
corresponds to about 123 bits. BLAKE3's 256-bit output caps the claim at 128 bits. [BCHKS25 Theorem 4.6](https://www.math.toronto.edu/swastik/rs-proximity-gaps-2025.pdf#page=28)
