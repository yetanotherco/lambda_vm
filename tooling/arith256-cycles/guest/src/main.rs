//! Prices the 256-bit modular arithmetic call in the guest: each case runs
//! through the block guest's crypto provider (`LambdaVmEcsmCrypto`, label `acc`)
//! and through ethrex's software defaults (`Software`, label `sw`).
//!
//! Cases: the MULMOD opcode's hook `mulmod256` on 32-byte big-endian operands;
//! the hook as the opcode handler wraps it (`op`: the `U256` arguments to bytes
//! and back, ethrex's `OpMulModHandler` without the stack and the gas); and
//! MODEXP's provider method.
//!
//! A case first checks the provider's answer against the software default's,
//! then runs once, then `reps` times, with a commit after each of the three, so
//! the host reads one call's cycles as `(third − second) / (reps − 1)` (the
//! commit and the record cancel). Record (32 bytes): the case's name (24 bytes,
//! zero-padded), the phase (0 checked, 1 once, 2 repeated), 1 when the answers
//! agree, `reps` (u16). After the last case, `b"DONE"`.

use core::hint::black_box;

use ethrex_common::U256;
use ethrex_crypto::Crypto;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
use lambda_vm_syscalls::syscalls;

/// The `Crypto` trait's defaults: what the block guest ran before the call.
#[derive(Debug)]
struct Software;

impl Crypto for Software {}

fn record(name: &str, phase: u8, ok: bool, reps: u16) {
    let mut r = [0u8; 32];
    let n = name.len().min(24);
    r[..n].copy_from_slice(&name.as_bytes()[..n]);
    r[24] = phase;
    r[25] = u8::from(ok);
    r[26..28].copy_from_slice(&reps.to_le_bytes());
    syscalls::commit(&r);
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// `len` deterministic bytes from `seed`, the first byte `top`.
fn bytes_of(seed: u64, len: usize, top: u8) -> Vec<u8> {
    let mut x = seed;
    let mut out: Vec<u8> = (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect();
    if let Some(first) = out.first_mut() {
        *first = top;
    }
    out
}

fn b32(s: &str) -> [u8; 32] {
    let v = hex(s);
    let mut out = [0u8; 32];
    out[32 - v.len()..].copy_from_slice(&v);
    out
}

/// ethrex's `OpMulModHandler` on its three popped words, without the stack and
/// the gas.
fn mulmod_op(crypto: &dyn Crypto, x: U256, y: U256, m: U256) -> U256 {
    if m.is_zero() || x.is_zero() || y.is_zero() {
        return U256::zero();
    }
    let r = crypto.mulmod256(&x.to_big_endian(), &y.to_big_endian(), &m.to_big_endian());
    U256::from_big_endian(&r)
}

/// Runs one case for one provider: check, once, `reps` times.
fn measure(name: &str, reps: u16, ok: bool, mut run: impl FnMut()) {
    record(name, 0, ok, reps);
    run();
    record(name, 1, ok, reps);
    for _ in 0..reps {
        run();
    }
    record(name, 2, ok, reps);
}

pub fn main() {
    let providers: [(&str, &dyn Crypto); 2] = [("acc", &LambdaVmEcsmCrypto), ("sw", &Software)];

    // secp256k1's p; a top-bit odd modulus; a 64-bit modulus; 2^256 − 1.
    let p = b32("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f");
    let m_top = b32("c8a2d3f1e5b7a9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c5");
    let m_small = b32("f1e2d3c4b5a69788");
    let m_max = [0xFFu8; 32];
    let a = b32("7d5e3c1b2a4f6e8d9c0b1a2f3e4d5c6b7a8f9e0d1c2b3a4f5e6d7c8b9a0f1e2d");
    let b = b32("2b4d6f8a0c1e3f5a7b9c1d3e5f7a9b0c2d4e6f8a1b3c5d7e9f0a2b4c6d8e0f1a");
    let big = [0xFEu8; 32];

    let mulmods: [(&str, [u8; 32], [u8; 32], [u8; 32]); 4] = [
        ("mm-reduced", a, b, p),
        ("mm-unreduced", big, big, m_top),
        ("mm-small-m", a, b, m_small),
        ("mm-max", big, big, m_max),
    ];
    for (name, x, y, m) in mulmods {
        let want = Software.mulmod256(&x, &y, &m);
        for (label, crypto) in providers {
            let ok = crypto.mulmod256(&x, &y, &m) == want;
            let case = format!("{name}-{label}");
            measure(&case, 20, ok, || {
                black_box(crypto.mulmod256(black_box(&x), black_box(&y), black_box(&m)));
            });
            let (ux, uy, um) = (
                U256::from_big_endian(&x),
                U256::from_big_endian(&y),
                U256::from_big_endian(&m),
            );
            let ok = mulmod_op(crypto, ux, uy, um) == U256::from_big_endian(&want);
            let case = format!("op-{name}-{label}");
            measure(&case, 20, ok, || {
                black_box(mulmod_op(
                    crypto,
                    black_box(ux),
                    black_box(uy),
                    black_box(um),
                ));
            });
        }
    }

    let ff32 = vec![0xFFu8; 32];
    let modexps: [(&str, Vec<u8>, Vec<u8>, Vec<u8>, u16); 6] = [
        ("me-32-exp3", a.to_vec(), vec![3], m_top.to_vec(), 20),
        (
            "me-32-exp36",
            b.to_vec(),
            hex(&"9c".repeat(36)),
            m_top.to_vec(),
            5,
        ),
        ("me-32-exp256", a.to_vec(), ff32.clone(), m_top.to_vec(), 5),
        (
            "me-8-exp256",
            a.to_vec(),
            ff32.clone(),
            hex("f1e2d3c4b5a69787"),
            5,
        ),
        (
            "me-32-even",
            a.to_vec(),
            ff32.clone(),
            p.map(|v| v & 0xFE).to_vec(),
            5,
        ),
        (
            "me-32-exp1024",
            b.to_vec(),
            vec![0xFF; 1024],
            m_top.to_vec(),
            3,
        ),
    ];
    // Many digits: the census's sizes (base as long as the modulus, the
    // modulus's top bit set), an even modulus, a modulus whose top digit is
    // small (its normalization shifts by 255 bits).
    let ff = |n: usize| vec![0xFFu8; n];
    let mut modexps = modexps.to_vec();
    for (name, len, exp, top, even, reps) in [
        ("me-33-exp256", 33, ff(32), 0xC5u8, false, 3u16),
        ("me-33-exp256-even", 33, ff(32), 0xC5, true, 3),
        ("me-33-exp256-low", 33, ff(32), 0x01, false, 3),
        ("me-64-exp256", 64, ff(32), 0xC5, false, 3),
        ("me-128-exp3", 128, vec![3], 0xC5, false, 5),
        ("me-128-exp256", 128, ff(32), 0xC5, false, 2),
        ("me-256-exp3", 256, vec![3], 0xC5, false, 5),
        ("me-256-exp256", 256, ff(32), 0xC5, false, 2),
        ("me-512-exp3", 512, vec![3], 0xC5, false, 3),
        ("me-1024-exp3", 1024, vec![3], 0xC5, false, 3),
        ("me-1024-exp256", 1024, ff(32), 0xC5, false, 2),
    ] {
        let mut modulus = bytes_of(len as u64 * 7 + 1, len, top);
        let last = modulus.len() - 1;
        if even {
            modulus[last] &= 0xFE;
        } else {
            modulus[last] |= 1;
        }
        let base = bytes_of(len as u64 * 13 + 5, len, 0x7A);
        modexps.push((name, base, exp, modulus, reps));
    }
    for (name, base, exp, modulus, reps) in &modexps {
        let want = Software.modexp(base, exp, modulus).unwrap();
        for (label, crypto) in providers {
            let ok = matches!(crypto.modexp(base, exp, modulus), Ok(v) if v == want);
            let case = format!("{name}-{label}");
            measure(&case, *reps, ok, || {
                black_box(
                    crypto
                        .modexp(black_box(base), black_box(exp), black_box(modulus))
                        .is_ok(),
                );
            });
        }
    }

    syscalls::commit(b"DONE");
}
