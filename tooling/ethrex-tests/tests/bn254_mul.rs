//! ecMul (`0x07`) in the VM on the bn254 multiplication call: the
//! `bn254_mul_cases` guest (the block guest's crypto provider, whose ecMul is
//! the call) runs ethrex's precompile entry on
//! - the ecMul calls of mainnet blocks 26427147 and 26551942 (their recorded
//!   outputs, `crypto/ecsm/testdata`);
//! - the inputs that must never reach the call: infinity with any scalar, the
//!   scalar zero and its multiples of `r` (on a valid point and on an invalid
//!   one), points off the curve, a coordinate at, below or above `p`, short and
//!   long inputs;
//! - random multiples of the generator with random scalars.
//!
//! Each call's output and gas (or its failure) is checked against ethrex's
//! native provider, and the VM never stops: every input the call refuses is
//! answered before it. The guest instructions a call are printed against the
//! scalar-one control: the same provider in `kzg_bls_cases` on the same points
//! with `K = 1` (`BN254 MUL INSTRUCTIONS` line).

#[path = "common/precompile_call.rs"]
#[allow(dead_code)]
mod precompile_call;

use ark_bn254::{Fr, G1Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInteger, PrimeField};
use executor::elf::Elf;
use executor::vm::execution::Executor;
use precompile_call::Outcome;

const CASES_ELF: &str = "../../executor/program_artifacts/rust/bn254_mul_cases.elf";
const CONTROL_ELF: &str = "../../executor/program_artifacts/rust/kzg_bls_cases.elf";
const FRAMES: [&str; 2] = [
    "../../crypto/ecsm/testdata/bn254-ecmul-block-26427147.bin",
    "../../crypto/ecsm/testdata/bn254-ecmul-block-26551942.bin",
];
const START_GAS: u64 = 1 << 40;
const ECMUL: u8 = 7;

const P_BE: &str = "30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47";
const R_BE: &str = "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001";

/// What the guest recorded for a call.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Guest {
    Success { output: Vec<u8>, gas: u64 },
    Halt,
    Internal,
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// `v + d` on 32 big-endian bytes (`d` may be negative; no wrap expected).
fn add_be(v: &[u8], d: i64) -> Vec<u8> {
    let mut out = v.to_vec();
    let mut carry = d as i128;
    for b in out.iter_mut().rev() {
        let t = *b as i128 + carry;
        *b = t.rem_euclid(256) as u8;
        carry = t.div_euclid(256);
        if carry == 0 {
            break;
        }
    }
    assert_eq!(carry, 0, "no wrap");
    out
}

/// `q·v` on 32 big-endian bytes (no wrap expected).
fn times_be(v: &[u8], q: u64) -> Vec<u8> {
    let mut out = vec![0u8; 32];
    let mut carry = 0u64;
    for i in (0..32).rev() {
        let t = v[i] as u64 * q + carry;
        out[i] = t as u8;
        carry = t >> 8;
    }
    assert_eq!(carry, 0, "no wrap");
    out
}

fn be32(v: u64) -> Vec<u8> {
    let mut out = vec![0u8; 32];
    out[24..].copy_from_slice(&v.to_be_bytes());
    out
}

fn point_be(p: G1Affine) -> Vec<u8> {
    [
        p.x.into_bigint().to_bytes_be(),
        p.y.into_bigint().to_bytes_be(),
    ]
    .concat()
}

/// The inputs that must not reach the call, and the edges around them.
fn boundary_inputs() -> Vec<(String, Vec<u8>)> {
    let p = unhex(P_BE);
    let r = unhex(R_BE);
    let g = [be32(1), be32(2)].concat();
    let neg_g = [be32(1), add_be(&p, -2)].concat();
    let infinity = [0u8; 64];
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    let mut scalars: Vec<(String, Vec<u8>)> = vec![
        ("0".into(), be32(0)),
        ("1".into(), be32(1)),
        ("2".into(), be32(2)),
        ("5".into(), be32(5)),
        ("2^256-1".into(), vec![0xff; 32]),
    ];
    // 3·2^252 − 1: the most steps a call takes.
    let mut most = vec![0u8; 32];
    most[0] = 0x30;
    scalars.push(("3*2^252-1".into(), add_be(&most, -1)));
    for q in 1..=5u64 {
        let qr = times_be(&r, q);
        scalars.push((format!("{q}r-1"), add_be(&qr, -1)));
        scalars.push((format!("{q}r"), qr.clone()));
        scalars.push((format!("{q}r+1"), add_be(&qr, 1)));
    }
    for (name, k) in &scalars {
        out.push((format!("G*{name}"), [&g[..], k].concat()));
        out.push((format!("-G*{name}"), [&neg_g[..], k].concat()));
        out.push((format!("inf*{name}"), [&infinity[..], k].concat()));
    }
    // Off the curve, with a zero scalar too: the point is checked first.
    for (name, point) in [
        ("(1,1)", [be32(1), be32(1)].concat()),
        ("(0,1)", [be32(0), be32(1)].concat()),
        ("(1,0)", [be32(1), be32(0)].concat()),
        ("(p-1,2)", [add_be(&p, -1), be32(2)].concat()),
        ("(p,2)", [p.clone(), be32(2)].concat()),
        ("(p+1,2)", [add_be(&p, 1), be32(2)].concat()),
        ("(1,p)", [be32(1), p.clone()].concat()),
        ("(1,p+2)", [be32(1), add_be(&p, 2)].concat()),
        ("(0,p)", [be32(0), p.clone()].concat()),
    ] {
        for k in [be32(0), be32(5), r.clone()] {
            out.push((format!("{name}*k"), [&point[..], &k].concat()));
        }
    }
    // Short and long inputs: zero-padded on the right, the rest ignored.
    let full = [&g[..], &vec![0x7f; 32][..]].concat();
    for len in [0, 1, 32, 63, 64, 65, 95] {
        out.push((format!("len {len}"), full[..len].to_vec()));
    }
    out.push(("len 97".into(), [&full[..], &[0xAB]].concat()));
    out.push(("len 128".into(), [&full[..], &[0xCD; 32]].concat()));
    out
}

/// Random multiples of the generator with random scalars.
fn random_inputs(n: usize) -> Vec<(String, Vec<u8>)> {
    let mut state = 0x5eed_0b25_4c0d_e001u64;
    let mut scalar = || -> Vec<u8> {
        (0..4)
            .flat_map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_be_bytes()
            })
            .collect()
    };
    (0..n)
        .map(|i| {
            let a = Fr::from_be_bytes_mod_order(&scalar());
            let point = point_be((G1Affine::generator() * a).into_affine());
            (format!("random {i}"), [point, scalar()].concat())
        })
        .collect()
}

/// The mainnet frames: input and recorded output.
fn mainnet_frames() -> Vec<(Vec<u8>, Vec<u8>)> {
    FRAMES
        .iter()
        .flat_map(|path| {
            let data = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert_eq!(data.len() % 160, 0);
            data.chunks_exact(160)
                .map(|f| (f[..96].to_vec(), f[96..].to_vec()))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The ecMul calls `inputs` in one run of `elf`: each call's record, and the
/// run's instructions.
fn run(elf: &str, inputs: &[&[u8]]) -> (Vec<Guest>, u64) {
    let bytes =
        std::fs::read(elf).unwrap_or_else(|e| panic!("{elf} (make compile-programs-rust): {e}"));
    let program = Elf::load(&bytes).unwrap();
    let mut private = START_GAS.to_le_bytes().to_vec();
    for input in inputs {
        private.push(ECMUL);
        private.extend_from_slice(&(input.len() as u32).to_le_bytes());
        private.extend_from_slice(input);
    }
    let mut executor = Executor::new(&program, private).unwrap();
    let mut cycles = 0u64;
    // The VM must never stop: an error here is a refused call.
    while let Some(logs) = executor.resume().expect("the VM never stops") {
        cycles += logs.len() as u64;
    }
    let output = executor.finish().unwrap().memory_values;
    (decode(&output, inputs.len()), cycles)
}

fn decode(mut output: &[u8], calls: usize) -> Vec<Guest> {
    let mut out = Vec::with_capacity(calls);
    while !output.is_empty() {
        let status = output[0];
        let gas = u64::from_le_bytes(output[1..9].try_into().unwrap());
        let len = u32::from_le_bytes(output[9..13].try_into().unwrap()) as usize;
        let body = output[13..13 + len].to_vec();
        output = &output[13 + len..];
        out.push(match status {
            0 => Guest::Success { output: body, gas },
            1 => Guest::Halt,
            2 => Guest::Internal,
            _ => panic!("unknown status {status}"),
        });
    }
    assert_eq!(out.len(), calls, "one record a call");
    out
}

fn same(guest: &Guest, native: &Outcome) -> bool {
    match (guest, native) {
        (Guest::Success { output, gas }, Outcome::Success { output: o, gas: g }) => {
            output == o && gas == g
        }
        (Guest::Halt, Outcome::Halt) => true,
        (Guest::Internal, Outcome::Internal(_)) => true,
        _ => false,
    }
}

fn native(input: &[u8]) -> Outcome {
    precompile_call::call(ECMUL, input, &ethrex_crypto::NativeCrypto)
}

/// ★ Every input, in the VM, as ethrex's native provider answers it; the
/// mainnet frames also as recorded; the VM never stops.
#[test]
fn bn_guest_reaches_no_refusal() {
    let mut cases = boundary_inputs();
    cases.extend(random_inputs(64));
    for (i, (input, _)) in mainnet_frames().into_iter().enumerate() {
        cases.push((format!("mainnet {i}"), input));
    }
    let recorded: Vec<Vec<u8>> = mainnet_frames().into_iter().map(|(_, out)| out).collect();
    let mut frame = 0;
    for chunk in cases.chunks(256) {
        let inputs: Vec<&[u8]> = chunk.iter().map(|(_, input)| input.as_slice()).collect();
        let (got, _) = run(CASES_ELF, &inputs);
        for ((name, input), got) in chunk.iter().zip(&got) {
            let want = native(input);
            assert!(same(got, &want), "{name}: guest {got:?}, native {want:?}");
            if name.starts_with("mainnet") {
                assert_eq!(
                    got,
                    &Guest::Success {
                        output: recorded[frame].clone(),
                        gas: 6000
                    },
                    "{name}"
                );
                frame += 1;
            }
        }
    }
    assert_eq!(frame, 1449, "every frame checked");
}

/// The guest instructions an ecMul call takes on the call against the
/// scalar-one control (`kzg_bls_cases`, `K = 1`, the same points), on block
/// 26427147's 1,008 calls: this guest's calls, and the same calls in
/// `kzg_bls_cases` (the block guest's provider as it builds by default), must
/// each be within 300 instructions a call of the control. A provider that
/// multiplied in software would be tens of thousands over.
#[test]
fn bn_guest_instructions_a_call() {
    let frames: Vec<(Vec<u8>, Vec<u8>)> = mainnet_frames().into_iter().take(1008).collect();
    let real: Vec<&[u8]> = frames.iter().map(|(input, _)| input.as_slice()).collect();
    let ones: Vec<Vec<u8>> = frames
        .iter()
        .map(|(input, _)| [&input[..64], &be32(1)[..]].concat())
        .collect();
    let ones: Vec<&[u8]> = ones.iter().map(|v| v.as_slice()).collect();
    let n = real.len() as u64;
    let (_, empty_new) = run(CASES_ELF, &[]);
    let (_, empty_old) = run(CONTROL_ELF, &[]);
    let (_, new) = run(CASES_ELF, &real);
    let (_, control) = run(CONTROL_ELF, &ones);
    let (_, old) = run(CONTROL_ELF, &real);
    let per = |total: u64, empty: u64| (total - empty) as f64 / n as f64;
    let (new, control, old) = (
        per(new, empty_new),
        per(control, empty_old),
        per(old, empty_old),
    );
    println!(
        "BN254 MUL INSTRUCTIONS per call over {n} calls: call path {new:.1}, scalar-one control {control:.1}, block provider {old:.1}, call path less control {:.1}",
        new - control
    );
    assert!(
        new - control <= 300.0,
        "the call path is {:.1} over the control",
        new - control
    );
    assert!(
        old - control <= 300.0,
        "the block provider is {:.1} over the control",
        old - control
    );
}
