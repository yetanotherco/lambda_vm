//! Known answers for the lean BLAKE2b tables ([`super::blake2b_lean`]): every row's constraints
//! read zero, every byte-table lookup is a table row, the round chain and the chaining-value
//! memory balance, and the head's digest is the `blake2` crate's, for one compression and for full
//! BLAKE2b-256 / BLAKE2b-320 hashes. Then one tampered cell of each kind is refused.

use std::collections::HashMap;

use blake2::Digest;
use blake2::digest::consts::{U32, U40};
use stark::constraints::builder::ConstraintSet;
use stark::lookup::BusInteraction;

use crate::tables::types::{BusId, FE, GoldilocksExtension, GoldilocksField};

use super::blake2b_lean::*;
use super::blake3_lean::{OP_PAIR, OP_XOR, XOR_BUS};

type F = GoldilocksField;
type E = GoldilocksExtension;

fn eval_row<S: ConstraintSet<F, E>>(set: &S, row: &[FE]) -> Vec<FE> {
    use math::field::element::FieldElement;
    use stark::constraints::builder::ProverEvalFolder;
    use stark::frame::Frame;
    use stark::table::TableView;
    use stark::traits::TransitionEvaluationContext;
    let n = set.meta().len();
    let frame = Frame::<F, E>::new(vec![TableView::new(vec![row.to_vec()], vec![vec![]])]);
    let no_e: Vec<FieldElement<E>> = vec![];
    let offset_e = FieldElement::<E>::zero();
    let ctx =
        TransitionEvaluationContext::new_prover(frame.as_row_frame(), &no_e, &no_e, &offset_e);
    let mut base = vec![FE::zero(); n];
    let mut ext = vec![FieldElement::<E>::zero(); n];
    let mut folder = ProverEvalFolder::new(&ctx, &mut base, &mut ext);
    set.eval(&mut folder);
    base
}

struct Built {
    heads: Vec<Vec<FE>>,
    rounds: Vec<Vec<FE>>,
    outputs: Vec<[u64; 8]>,
}

fn build(ops: &[B2lOp]) -> Built {
    let mut out = Built {
        heads: vec![],
        rounds: vec![],
        outputs: vec![],
    };
    for (i, op) in ops.iter().enumerate() {
        let tag = 1 + i as u64;
        let mut rows = vec![FE::zero(); ROUNDS * round::NUM_COLUMNS];
        let fs = fill_rounds(&mut rows, tag, &op.v0(), &op.message());
        for r in 0..ROUNDS {
            let row = rows[r * round::NUM_COLUMNS..(r + 1) * round::NUM_COLUMNS].to_vec();
            let prep = round_prep(tag, r);
            for (c, &p) in prep.iter().enumerate() {
                assert_eq!(row[c], FE::from(p), "round {r}: the fill's prep cell {c}");
            }
            out.rounds.push(row);
        }
        let mut head_row = vec![FE::zero(); head::NUM_COLUMNS];
        fill_head(&mut head_row, &op.prep(tag), op, &fs);
        out.heads.push(head_row);
        out.outputs.push(op.output());
    }
    out
}

type Tuple = (u64, Vec<u64>);

/// Every interaction of `set` on `row` with a nonzero multiplicity: `(tuple, signed count)`.
fn emit(row: &[FE], set: &[BusInteraction], into: &mut Vec<(Tuple, bool, FE)>) {
    for i in set {
        let mult = i.multiplicity.evaluate_with(|c| row[c]);
        if mult == FE::zero() {
            continue;
        }
        let values: Vec<u64> = i
            .values
            .iter()
            .flat_map(|v| v.combine_from(|c| row[c]))
            .map(|x| x.canonical())
            .collect();
        into.push(((i.bus_id, values), i.is_sender, mult));
    }
}

/// The first broken relation, or `Ok`: constraints, byte lookups, chain and chaining-value
/// memory balance.
fn check(b: &Built, outlen: usize) -> Result<(), String> {
    let rc = RoundConstraints {};
    let hc = HeadConstraints::new(outlen);
    for (n, row) in b.rounds.iter().enumerate() {
        if let Some(k) = eval_row(&rc, row).iter().position(|x| *x != FE::zero()) {
            return Err(format!("round row {n}: constraint {k}"));
        }
    }
    for (n, row) in b.heads.iter().enumerate() {
        if let Some(k) = eval_row(&hc, row).iter().position(|x| *x != FE::zero()) {
            return Err(format!("head row {n}: constraint {k}"));
        }
    }
    let (ri, hi) = (round_interactions(), head_interactions());
    assert_eq!(ri.len(), round::NUM_INTERACTIONS);
    assert_eq!(hi.len(), HEAD_INTERACTIONS);
    let mut all = Vec::new();
    for row in &b.rounds {
        emit(row, &ri, &mut all);
    }
    for row in &b.heads {
        emit(row, &hi, &mut all);
    }
    let mut balance: HashMap<Tuple, FE> = HashMap::new();
    for ((bus, values), sender, mult) in &all {
        if *bus == XOR_BUS {
            if !*sender || *mult != FE::one() {
                return Err(format!("byte lookup with count {mult:?}"));
            }
            let ok = match (values[0] as i64, &values[1..]) {
                (OP_XOR, &[a, c, x]) => a < 256 && c < 256 && x == a ^ c,
                (OP_PAIR, &[a, c]) => a < 256 && c < 256,
                _ => false,
            };
            if !ok {
                return Err(format!("not a byte-table row: {values:?}"));
            }
            continue;
        }
        let message_read = *bus == u64::from(BusId::LfmMem) && !*sender && values[0] >= 1_000_000;
        if message_read {
            continue;
        }
        let e = balance.entry((*bus, values.clone())).or_insert(FE::zero());
        *e = if *sender { *e + *mult } else { *e - *mult };
    }
    if let Some((t, m)) = balance.iter().find(|(_, m)| **m != FE::zero()) {
        return Err(format!("unbalanced on bus {}: {:?} by {m:?}", t.0, &t.1[..3]));
    }
    Ok(())
}

/// The head's `h'` bytes, read back from its row.
fn head_output(row: &[FE]) -> [u64; 8] {
    core::array::from_fn(|i| {
        (0..8).fold(0u64, |acc, k| {
            acc | (row[head::OB + 8 * i + k].canonical() << (8 * k))
        })
    })
}

fn reference(msg: &[u8], outlen: usize) -> Vec<u8> {
    match outlen {
        32 => blake2::Blake2b::<U32>::digest(msg).to_vec(),
        40 => blake2::Blake2b::<U40>::digest(msg).to_vec(),
        _ => unreachable!(),
    }
}

/// The digest the tables prove for `msg`, after checking every relation.
fn proved_digest(msg: &[u8], outlen: usize) -> Vec<u8> {
    let ops = hash_ops(msg, outlen, 100);
    let b = build(&ops);
    check(&b, outlen).unwrap_or_else(|e| panic!("{} bytes, outlen {outlen}: {e}", msg.len()));
    let last = head_output(b.heads.last().expect("one head"));
    assert_eq!(&last, b.outputs.last().unwrap(), "the head's h' is the compression's");
    digest_bytes(&last, outlen)
}

#[test]
fn b2l_hash_known_answers_against_the_blake2_crate() {
    let parent: Vec<u8> = (0..80u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect();
    let long: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let cases: [(&str, &[u8]); 8] = [
        ("empty", b""),
        ("abc", b"abc"),
        ("64-byte parent", &parent[..64]),
        ("80-byte parent", &parent),
        ("127", &long[..127]),
        ("128", &long[..128]),
        ("129", &long[..129]),
        ("300", &long),
    ];
    for outlen in [32usize, 40] {
        for (name, msg) in cases {
            assert_eq!(
                proved_digest(msg, outlen),
                reference(msg, outlen),
                "{name}, outlen {outlen}"
            );
        }
    }
    // The published vectors (D-160BIT-BLAKE2B-astra.md §3, hashlib).
    let hex = |v: Vec<u8>| v.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(
        hex(proved_digest(b"abc", 32)),
        "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319"
    );
    assert_eq!(
        hex(proved_digest(b"abc", 40)),
        "8ad6d6166cdc8c2ffd5f25c5e7f957513b4a0e6661e998c3744a101363ac6e352858b0d412d5c322"
    );
    assert_eq!(
        hex(proved_digest(&[0u8; 80], 40)),
        "3bdb5b9b4e92e8f3f32fc35e9edd060c2052617d820e43e7b885d3df296b7eeea87afe87b9964baf"
    );
    eprintln!(
        "B2L cells: ROUND {} cols ({} prep + {} main) x {ROUNDS} rows = {} a compression \
         ({} main); HEAD {} cols ({} prep + {} main); compression total {} ({} main); \
         interactions round {} head {}; constraints round {} head {}",
        round::NUM_COLUMNS,
        round::PREP_WIDTH,
        round::MAIN_COLUMNS,
        round::NUM_COLUMNS * ROUNDS,
        round::MAIN_COLUMNS * ROUNDS,
        head::NUM_COLUMNS,
        head::PREP_WIDTH,
        head::MAIN_COLUMNS,
        round::NUM_COLUMNS * ROUNDS + head::NUM_COLUMNS,
        round::MAIN_COLUMNS * ROUNDS + head::MAIN_COLUMNS,
        round::NUM_INTERACTIONS,
        HEAD_INTERACTIONS,
        round::NUM_CONSTRAINTS,
        HEAD_CONSTRAINTS,
    );
}

/// One compression's tables against the reference compression at a non-IV chaining value and a
/// non-final block.
#[test]
fn b2l_one_compression_matches_the_reference() {
    let mut op = hash_ops(&[7u8; 128], 40, 100).remove(0);
    op.iv = false;
    op.h = core::array::from_fn(|i| 0x0123_4567_89ab_cdefu64.rotate_left(7 * i as u32));
    op.h_addr = [500, 501, 502, 503];
    op.out_cnt = [0; 4];
    let b = build(core::slice::from_ref(&op));
    // The h read is the only unbalanced memory tuple (its writer is not here).
    let err = check(&b, 40).expect_err("the h read has no writer in this test");
    assert!(err.contains("unbalanced on bus 32"), "{err}");
    let mut h = op.h;
    executor::blake2::compress(12, &mut h, &op.message(), [op.t, 0], op.last);
    assert_eq!(head_output(&b.heads[0]), h);
}

/// One tampered cell of each kind is refused.
#[test]
fn b2l_tampered_cells_are_refused() {
    let ops = hash_ops(&[0u8; 200], 40, 100);
    let honest = build(&ops);
    check(&honest, 40).expect("honest");
    let one = FE::one();
    // A round's carry.
    let mut b = build(&ops);
    b.rounds[5][round::G0 + guest_k()] += one;
    assert!(check(&b, 40).is_err(), "a carry");
    // A round's XOR output byte.
    let mut b = build(&ops);
    b.rounds[3][round::G0 + 8] += one;
    assert!(check(&b, 40).is_err(), "a XOR byte");
    // The digest.
    let mut b = build(&ops);
    b.heads[1][head::OB + 3] += one;
    assert!(check(&b, 40).is_err(), "a digest byte");
    // The IV under IVF.
    let mut b = build(&ops);
    b.heads[0][head::HB] += one;
    assert!(check(&b, 40).is_err(), "the IV");
    // The IV pin is load-bearing for the parameter block: wrong outlen refused.
    assert!(check(&honest, 32).is_err(), "a 40-byte hash read as 32");
    // The final flag.
    let mut b = build(&ops);
    b.heads[1][head::FINAL] = FE::zero();
    assert!(check(&b, 40).is_err(), "the final flag");
    // The chaining value between blocks.
    let mut b = build(&ops);
    b.heads[1][head::HB + 9] += one;
    assert!(check(&b, 40).is_err(), "the carried chaining value");
}

/// `K`'s offset inside a G (the guest round's).
fn guest_k() -> usize {
    crate::tables::blake2b_round::K
}
