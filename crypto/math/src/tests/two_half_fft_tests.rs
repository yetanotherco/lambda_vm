use crate::fft::two_half_fft::{TwoHalfTwiddles, fft_batch_two_half};
use crate::field::element::FieldElement;
use crate::field::goldilocks::GoldilocksField;
use alloc::vec::Vec;

type F = GoldilocksField;

fn sample(n: usize, m: usize) -> Vec<FieldElement<F>> {
    (0..n * m)
        .map(|i| FieldElement::<F>::from((i as u64).wrapping_mul(2654435761) ^ 0x9e37))
        .collect()
}

/// Mismatched twiddle size must error rather than silently misbehave.
#[test]
fn wrong_twiddle_size_errors() {
    let m = 4;
    let mut buf = sample(1 << 6, m);
    let tw = TwoHalfTwiddles::<F>::new(5, false).unwrap();
    assert!(fft_batch_two_half::<F, F>(&mut buf, m, &tw).is_err());
}
