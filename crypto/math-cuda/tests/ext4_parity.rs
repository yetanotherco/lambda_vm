//! Direct CUDA entry points. Every extension input uses all four coordinates.
#![cfg(feature = "ext4")]

use cudarc::driver::{LaunchConfig, PushKernelArg};
use math::field::element::FieldElement;
use math::field::extensions_goldilocks::{Degree4GoldilocksExtensionField as Ext4, Fp4E};
use math::field::goldilocks::{GOLDILOCKS_PRIME, GoldilocksField};
use math::traits::ByteConversion;
use math_cuda::EXT_DEGREE;
use multilinear::mle::Mle;
use multilinear::whir::{Domain, fold_codeword_k_on_host};
use sha3::{Digest, Keccak256};

type Base = FieldElement<GoldilocksField>;

fn element(seed: u64) -> Fp4E {
    Fp4E::new(std::array::from_fn(|i| {
        Base::from_raw(
            seed.wrapping_mul(0xc13f_a9a9_02a6_328f)
                .rotate_left((7 + 11 * i) as u32)
                .wrapping_add((i + 1) as u64),
        )
    }))
}

fn raw(values: &[Fp4E]) -> Vec<u64> {
    values
        .iter()
        .flat_map(|v| v.value().map(|x| x.to_raw()))
        .collect()
}

fn decode(values: &[u64]) -> Vec<Fp4E> {
    assert!(values.len().is_multiple_of(EXT_DEGREE));
    values
        .chunks_exact(EXT_DEGREE)
        .map(|words| Fp4E::new(std::array::from_fn(|i| Base::from_raw(words[i]))))
        .collect()
}

fn slabs(columns: &[Vec<Fp4E>]) -> Vec<u64> {
    columns
        .iter()
        .flat_map(|column| {
            (0..EXT_DEGREE)
                .flat_map(move |limb| column.iter().map(move |v| v.value()[limb].to_raw()))
        })
        .collect()
}

#[test]
fn multiply_and_square() {
    let mut a: Vec<_> = (1..=513).map(element).collect();
    let mut b: Vec<_> = (1001..=1513).map(element).collect();
    a[0] = Fp4E::new([u64::MAX, GOLDILOCKS_PRIME, u64::MAX - 1, u64::MAX].map(Base::from_raw));
    b[0] = Fp4E::new([u64::MAX; EXT_DEGREE].map(Base::from_raw));
    // 121 pairs of raw limbs at 0, near 2^32, near p and near 2^64: they drive the 192-bit sums,
    // their carries and the times-7 wrap to their extremes.
    let p = GOLDILOCKS_PRIME;
    let edges = [
        0,
        1,
        7,
        (1 << 32) - 1,
        1 << 32,
        p - 1,
        p,
        p + 1,
        1 << 63,
        u64::MAX - 1,
        u64::MAX,
    ];
    for i in 0..edges.len() * edges.len() {
        let limbs =
            |seed: usize| std::array::from_fn(|k| edges[(seed + 3 * k * (k + 1)) % edges.len()]);
        a.push(Fp4E::new(limbs(i / edges.len()).map(Base::from_raw)));
        b.push(Fp4E::new(limbs(i % edges.len() + 5).map(Base::from_raw)));
    }
    let want: Vec<_> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
    assert_eq!(
        decode(&math_cuda::ext3_mul_u64(&raw(&a), &raw(&b)).unwrap()),
        want
    );

    let backend = math_cuda::device::backend().unwrap();
    let stream = backend.next_stream();
    let input = stream.clone_htod(&raw(&a)).unwrap();
    let mut output = stream.alloc_zeros::<u64>(input.len()).unwrap();
    let n = a.len() as u64;
    unsafe {
        stream
            .launch_builder(&backend.extension_square)
            .arg(&input)
            .arg(&mut output)
            .arg(&n)
            .launch(LaunchConfig::for_num_elems(n as u32))
            .unwrap();
    }
    let got = stream.clone_dtoh(&output).unwrap();
    assert_eq!(decode(&got), a.iter().map(Fp4E::square).collect::<Vec<_>>());
}

#[test]
fn scan_and_rowwise_inverse() {
    use math_cuda::inverse::{DenomSign, batch_inverse_ext3, invert_denoms_rowwise_dev};

    let a: Vec<_> = (1..=513).map(element).collect();
    for n in [2, 255, 256, 257, 513] {
        let input = &a[..n];
        let got = decode(&batch_inverse_ext3(&raw(input)).unwrap());
        assert_eq!(got.len(), n);
        for (i, (inverse, x)) in got.iter().zip(input).enumerate() {
            assert_eq!(*inverse, x.inv().unwrap(), "scan inverse: n={n}, row={i}");
        }
    }

    let backend = math_cuda::device::backend().unwrap();
    let stream = backend.next_stream();
    let points: Vec<_> = (1..=513).collect();
    let points_dev = stream.clone_htod(&points).unwrap();
    for k in 1..=8 {
        let poles = &a[..k];
        for sign in [DenomSign::ZMinusX, DenomSign::XMinusZ] {
            let out =
                invert_denoms_rowwise_dev(&points_dev, &raw(poles), points.len(), k, sign, &stream)
                    .unwrap();
            let got = stream.clone_dtoh(&out).unwrap();
            let want: Vec<_> = poles
                .iter()
                .flat_map(|z| {
                    points.iter().map(move |&p| {
                        let d = *z - Fp4E::from(p);
                        let d = match sign {
                            DenomSign::ZMinusX => d,
                            DenomSign::XMinusZ => -d,
                        };
                        d.inv().unwrap()
                    })
                })
                .collect();
            let got = decode(&got);
            assert_eq!(got.len(), want.len());
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(got, want, "rowwise inverse: k={k}, cell={i}");
            }
        }
    }
}

#[test]
fn whir_base_and_extension_folds() {
    let domain = Domain::<GoldilocksField>::new(10).unwrap();
    let base: Vec<_> = (1..=1024).map(|i| element(i).value()[0]).collect();
    let extension: Vec<_> = (1..=1024).map(element).collect();
    let alphas: Vec<_> = (2001..=2006).map(element).collect();
    let two_inv = Base::from(2u64).inv().unwrap().to_raw();
    let mut generator = domain.generator().inv().unwrap();
    let g_invs: Vec<_> = alphas
        .iter()
        .map(|_| {
            let v = generator.to_raw();
            generator = generator.square();
            v
        })
        .collect();
    let base_raw: Vec<_> = base.iter().map(|v| v.to_raw()).collect();
    let got =
        math_cuda::whir::fold_codeword_base(&base_raw, two_inv, &g_invs, &raw(&alphas)).unwrap();
    let want =
        fold_codeword_k_on_host::<GoldilocksField, GoldilocksField, Ext4>(&base, &domain, &alphas)
            .unwrap()
            .0;
    assert_eq!(decode(&got), want);
    let got =
        math_cuda::whir::fold_codeword_ext3(&raw(&extension), two_inv, &g_invs, &raw(&alphas))
            .unwrap();
    let want = fold_codeword_k_on_host::<GoldilocksField, Ext4, Ext4>(&extension, &domain, &alphas)
        .unwrap()
        .0;
    assert_eq!(decode(&got), want);
}

#[test]
fn whir_lean_opening_with_unbound_prefix() {
    use math_cuda::whir_open::{LeanMessage, LeanRound0, LeanShare, TileSpec};

    let n = 12;
    let half_width = 1 << (n / 2);
    let high: Vec<_> = (1..=half_width as u64).map(element).collect();
    let low: Vec<_> = (101..101 + half_width as u64).map(element).collect();
    let scale = element(211);
    let column: Vec<u64> = (1..=1 << n).collect();
    let shares = [LeanShare {
        stack_offset: 0,
        num_vars: n,
        lo_bits: n / 2,
        hi_at: 0,
        lo_at: half_width,
        scale: scale.value().map(|limb| limb.to_raw()),
    }];
    let eq = [raw(&high), raw(&low)].concat();
    let parts = [(&column[..], 0)];
    let weight: Vec<_> = high
        .iter()
        .flat_map(|hi| low.iter().map(move |lo| scale * hi * lo))
        .collect();
    let message: Vec<_> = column.iter().map(|&v| Fp4E::from(v)).collect();
    let nodes = [element(307), element(419)];
    let half = column.len() / 2;
    let expected: Vec<Fp4E> = nodes
        .iter()
        .map(|t| {
            (0..half)
                .map(|i| {
                    let w = weight[i] + t * (weight[i + half] - weight[i]);
                    let m = message[i] + t * (message[i + half] - message[i]);
                    w * m
                })
                .sum()
        })
        .collect();

    let tile = TileSpec {
        tile_bits: n / 2,
        lean_rounds: 1,
        slots: 1,
        wide: true,
        check: false,
    };
    for tiles in [None, Some(tile)] {
        let mut opening =
            LeanRound0::with_tiles(&shares, &eq, n, LeanMessage::Parts(&parts), tiles)
                .unwrap()
                .expect("lean opening");
        assert_eq!(decode(&opening.round(&raw(&nodes)).unwrap()), expected);
        let (card_weight, card_message) = opening.materialize().unwrap().tables_to_host().unwrap();
        assert_eq!(decode(&card_weight), weight);
        assert_eq!(decode(&card_message), message);
    }
}

#[test]
fn barycentric_base_and_extension_columns() {
    let n = 513;
    let columns: Vec<Vec<_>> = (0..3)
        .map(|c| (1..=n as u64).map(|r| element(3 * r + c)).collect())
        .collect();
    let denoms: Vec<_> = (1..=n as u64)
        .map(|i| element(2000 + i).inv().unwrap())
        .collect();
    let points: Vec<_> = (1..=n as u64).collect();
    let base: Vec<_> = columns
        .iter()
        .flatten()
        .map(|x| x.value()[0].to_raw())
        .collect();
    let bary = &raw(&denoms);
    let got_base =
        math_cuda::barycentric::barycentric_base(&base, n, &points, bary, n, columns.len())
            .unwrap();
    let got_ext = math_cuda::barycentric::barycentric_ext3(
        &slabs(&columns),
        n,
        &points,
        bary,
        n,
        columns.len(),
    )
    .unwrap();
    for (i, column) in columns.iter().enumerate() {
        let dot = |lift: fn(&Fp4E) -> Fp4E| {
            (0..n).fold(Fp4E::zero(), |acc, j| {
                acc + Base::from(points[j]) * (lift(&column[j]) * denoms[j])
            })
        };
        assert_eq!(
            decode(&got_base)[i],
            dot(|x| x.value()[0].to_extension::<Ext4>())
        );
        assert_eq!(decode(&got_ext)[i], dot(|x| *x));
    }
}

#[test]
fn sumcheck_round_and_fold() {
    let mut left = Mle::new((1..=1024).map(element).collect()).unwrap();
    let mut right = Mle::new((2001..=3024).map(element).collect()).unwrap();
    // Var 0 -> slot 0, Var 1 -> slot 1, Mul 0 1 -> slot 2.
    let nodes = [1, 0, 1 | (1u64 << 32), 1u64 << 32, 4, 1 | (2u64 << 32)];
    let factors = [&raw(left.evals())[..], &raw(right.evals())[..]];
    let mut session =
        math_cuda::sumcheck::SumcheckSession::new(&factors, &nodes, &[], 3, 2).unwrap();
    let nodes = [Fp4E::from(1u64), Fp4E::from(2u64), element(7149)];
    for round in 0..2 {
        let want: Vec<_> = nodes
            .iter()
            .map(|t| {
                let half = left.len() / 2;
                let at = |factor: &Mle<Ext4>, i: usize| {
                    let lo = factor.evals()[i];
                    lo + (factor.evals()[i + half] - lo) * t
                };
                (0..half).fold(Fp4E::zero(), |acc, i| acc + at(&left, i) * at(&right, i))
            })
            .collect();
        assert_eq!(decode(&session.round(&raw(&nodes)).unwrap()), want);
        let challenge = element(4127 + round);
        session.fold(&raw(&[challenge])).unwrap();
        left.fix_first_variable_in_place(&challenge).unwrap();
        right.fix_first_variable_in_place(&challenge).unwrap();
        let folded = session.download().unwrap();
        assert_eq!(decode(&folded[0]), left.evals());
        assert_eq!(decode(&folded[1]), right.evals());
    }
}

#[test]
fn leaf_bytes_match_keccak_and_blake3() {
    let rows = 16usize;
    let columns: Vec<Vec<_>> = (0..5)
        .map(|c| (1..=rows as u64).map(|r| element(5 * r + c)).collect())
        .collect();
    let data = slabs(&columns);
    for group in [1, 2] {
        let keccak =
            math_cuda::merkle::keccak_leaves_ext3(&data, rows, columns.len(), rows, group).unwrap();
        let blake3 =
            math_cuda::blake3::leaves_ext3(&data, rows, columns.len(), rows, group).unwrap();
        for leaf in 0..rows / group {
            let bytes: Vec<_> = (0..group)
                .flat_map(|offset| {
                    let row =
                        (leaf * group + offset).reverse_bits() >> (usize::BITS - rows.ilog2());
                    columns
                        .iter()
                        .flat_map(move |column| column[row].to_bytes_be())
                })
                .collect();
            assert_eq!(
                &keccak[32 * leaf..32 * (leaf + 1)],
                &Keccak256::digest(&bytes)[..]
            );
            assert_eq!(
                &blake3[32 * leaf..32 * (leaf + 1)],
                blake3::hash(&bytes).as_bytes()
            );
        }
    }
}
