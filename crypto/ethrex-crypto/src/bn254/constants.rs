//! Canonical little-endian BN254 parameters. Frobenius acts on w with w⁶ = 9+u.
use super::field::{Fp, Fp2};

/// p, little-endian words.
pub(super) const MODULUS: [u64; 4] = [
    0x3c208c16d87cfd47,
    0x97816a916871ca8d,
    0xb85045b68181585d,
    0x30644e72e131a029,
];
pub(crate) const X: u64 = 4965661367192848881;
pub(super) const SIX_X_SQUARED: [u8; 16] = [
    111, 77, 130, 72, 238, 184, 89, 251, 248, 62, 150, 130, 232, 124, 253, 70,
];
pub(super) const ATE_DIGITS: [i8; 65] = [
    0, -1, 0, 1, 0, 0, 0, -1, 0, -1, 0, 0, 0, -1, 0, 1, 0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0,
    -1, 0, 1, 0, 0, -1, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, -1, 0, -1, 0, 0, 1, 0, 0, 0, -1, 0, 0, -1,
    0, 1, 0, 1, 0, 0, 0,
];
pub(super) const TWIST_B: Fp2 = Fp2(
    Fp([
        0x3267e6dc24a138e5,
        0xb5b4c5e559dbefa3,
        0x81be18991be06ac3,
        0x2b149d40ceb8aaae,
    ]),
    Fp([
        0xe4a2bd0685c315d2,
        0xa74fa084e52d1852,
        0xcd2cafadeed8fdf4,
        0x009713b03af0fed4,
    ]),
);
pub(super) const HALF: Fp2 = Fp2(
    Fp([
        0x9e10460b6c3e7ea4,
        0xcbc0b548b438e546,
        0xdc2822db40c0ac2e,
        0x183227397098d014,
    ]),
    Fp([
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
    ]),
);
// FROB[k-1] = (9+u)^(k*(p-1)/6), for k=1..5.
pub(super) const FROB: [Fp2; 5] = [
    Fp2(
        Fp([
            0xd60b35dadcc9e470,
            0x5c521e08292f2176,
            0xe8b99fdd76e68b60,
            0x1284b71c2865a7df,
        ]),
        Fp([
            0xca5cf05f80f362ac,
            0x747992778eeec7e5,
            0xa6327cfe12150b8e,
            0x246996f3b4fae7e6,
        ]),
    ),
    Fp2(
        Fp([
            0x99e39557176f553d,
            0xb78cc310c2c3330c,
            0x4c0bec3cf559b143,
            0x2fb347984f7911f7,
        ]),
        Fp([
            0x1665d51c640fcba2,
            0x32ae2a1d0b7c9dce,
            0x4ba4cc8bd75a0794,
            0x16c9e55061ebae20,
        ]),
    ),
    Fp2(
        Fp([
            0xdc54014671a0135a,
            0xdbaae0eda9c95998,
            0xdc5ec698b6e2f9b9,
            0x063cf305489af5dc,
        ]),
        Fp([
            0x82d37f632623b0e3,
            0x21807dc98fa25bd2,
            0x0704b5a7ec796f2b,
            0x07c03cbcac41049a,
        ]),
    ),
    Fp2(
        Fp([
            0x848a1f55921ea762,
            0xd33365f7be94ec72,
            0x80f3c0b75a181e84,
            0x05b54f5e64eea801,
        ]),
        Fp([
            0xc13b4711cd2b8126,
            0x3685d2ea1bdec763,
            0x9f3a80b03b0b1c92,
            0x2c145edbe7fd8aee,
        ]),
    ),
    Fp2(
        Fp([
            0x2ea2c810eab7692f,
            0x425c459b55aa1bd3,
            0xe93a3661a4353ff4,
            0x0183c1e74f798649,
        ]),
        Fp([
            0x24c6b8ee6e0c2c4b,
            0xb080cb99678e2ac0,
            0xa27fb246c7729f7d,
            0x12acf2ca76fd0675,
        ]),
    ),
];
