//! Micro-benchmark: quartic vs cubic Goldilocks extension, one core.
//!
//! `cargo bench -p math --bench ext4_vs_ext3` prints ns per op for
//! independent multiplies (throughput), a dependent multiply chain (latency),
//! squaring, inversion, and an ext x base multiply. Median of 7 runs.

use std::hint::black_box;
use std::time::Instant;

use math::field::element::FieldElement;
use math::field::extensions_goldilocks::{
    Degree3GoldilocksExtensionField, Degree4GoldilocksExtensionField,
};
use math::field::goldilocks::GoldilocksField;
use math::field::traits::{IsField, IsSubFieldOf};
use rand::{RngCore, SeedableRng};

type B = FieldElement<GoldilocksField>;

const N: usize = 1 << 16;
const REPS: usize = 7;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time_ns<F: FnMut() -> usize>(mut f: F) -> f64 {
    median(
        (0..REPS)
            .map(|_| {
                let t = Instant::now();
                let ops = f();
                t.elapsed().as_nanos() as f64 / ops as f64
            })
            .collect(),
    )
}

fn run<E>(
    name: &str,
    rng: &mut rand_chacha::ChaCha20Rng,
    mk: fn(&mut rand_chacha::ChaCha20Rng) -> E::BaseType,
) -> [f64; 5]
where
    E: IsField,
    GoldilocksField: IsSubFieldOf<E>,
{
    let a: Vec<FieldElement<E>> = (0..N).map(|_| FieldElement::new(mk(rng))).collect();
    let b: Vec<FieldElement<E>> = (0..N).map(|_| FieldElement::new(mk(rng))).collect();
    let s: Vec<B> = (0..N).map(|_| B::from(rng.next_u64())).collect();
    let mut out = vec![FieldElement::<E>::zero(); N];

    let mul_tp = time_ns(|| {
        for r in 0..8 {
            for i in 0..N {
                out[i] = black_box(&a[i]) * black_box(&b[(i + r) % N]);
            }
        }
        black_box(&out);
        8 * N
    });
    let mul_lat = time_ns(|| {
        let mut x = a[0].clone();
        for bi in &b {
            x = &x * bi;
        }
        black_box(x);
        N
    });
    let sq = time_ns(|| {
        for r in 0..8 {
            for i in 0..N {
                out[i] = black_box(&a[(i + r) % N]).square();
            }
        }
        black_box(&out);
        8 * N
    });
    let inv = time_ns(|| {
        for i in 0..N / 4 {
            out[i] = black_box(&a[i]).inv().unwrap();
        }
        black_box(&out);
        N / 4
    });
    let base_mul = time_ns(|| {
        for r in 0..8 {
            for i in 0..N {
                out[i] = black_box(&s[(i + r) % N]) * black_box(&a[i]);
            }
        }
        black_box(&out);
        8 * N
    });
    println!(
        "{name}: mul {mul_tp:.2} ns (independent), mul {mul_lat:.2} ns (dependent chain), square {sq:.2} ns, inv {inv:.1} ns, base*ext {base_mul:.2} ns"
    );
    [mul_tp, mul_lat, sq, inv, base_mul]
}

fn main() {
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(9001);
    let e3 = run::<Degree3GoldilocksExtensionField>("cubic  ", &mut rng, |r| {
        core::array::from_fn(|_| B::from(r.next_u64()))
    });
    let e4 = run::<Degree4GoldilocksExtensionField>("quartic", &mut rng, |r| {
        core::array::from_fn(|_| B::from(r.next_u64()))
    });
    let names = ["mul indep", "mul chain", "square", "inv", "base*ext"];
    for (i, n) in names.iter().enumerate() {
        println!("ratio quartic/cubic {n}: {:.2}x", e4[i] / e3[i]);
    }
}
