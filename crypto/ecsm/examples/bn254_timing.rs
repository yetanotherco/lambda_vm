//! Timing of the bn254 call's host work on the ecMul calls of two mainnet
//! blocks: the executor's result-only multiplication and the witness's
//! ladder (affine results and slopes, one inversion a chain), one thread.
//! Run: cargo run --release --example bn254_timing -p ecsm

use std::hint::black_box;
use std::time::Instant;

use ecsm::bn254::{Affine, Step, U256, ladder_into, mul};

fn frames(data: &[u8]) -> Vec<(Affine, U256, Affine)> {
    let be = |s: &[u8]| -> U256 {
        std::array::from_fn(|i| u64::from_be_bytes(s[24 - 8 * i..32 - 8 * i].try_into().unwrap()))
    };
    data.chunks_exact(160)
        .map(|f| {
            (
                Affine {
                    x: be(&f[..32]),
                    y: be(&f[32..64]),
                },
                be(&f[64..96]),
                Affine {
                    x: be(&f[96..128]),
                    y: be(&f[128..160]),
                },
            )
        })
        .collect()
}

fn main() {
    for (name, data) in [
        (
            "26427147",
            &include_bytes!("../testdata/bn254-ecmul-block-26427147.bin")[..],
        ),
        (
            "26551942",
            &include_bytes!("../testdata/bn254-ecmul-block-26551942.bin")[..],
        ),
    ] {
        let calls = frames(data);
        let mut steps: Vec<Step> = Vec::new();
        for rep in 0..6 {
            let t = Instant::now();
            for (p, k, want) in &calls {
                let r = mul(black_box(p), black_box(k)).unwrap();
                assert_eq!(&r, want);
            }
            let exec = t.elapsed();
            let t = Instant::now();
            let mut rows = 0usize;
            for (p, k, want) in &calls {
                ladder_into(black_box(p), black_box(k), &mut steps).unwrap();
                rows += steps.len();
                assert_eq!(&steps.last().map_or(*p, |s| s.result), want);
            }
            let witness = t.elapsed();
            println!(
                "block={name} rep={rep} calls={} rows={rows} mul_us_per_call={:.3} ladder_us_per_row={:.4} ladder_ms={:.3}",
                calls.len(),
                exec.as_secs_f64() * 1e6 / calls.len() as f64,
                witness.as_secs_f64() * 1e6 / rows as f64,
                witness.as_secs_f64() * 1e3,
            );
        }
    }
}
