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
    /// What memory holds at each block word the ops read.
    memory: HashMap<u64, [u64; 4]>,
}

fn build(ops: &[B2lOp]) -> Built {
    let mut out = Built {
        heads: vec![],
        rounds: vec![],
        outputs: vec![],
        memory: HashMap::new(),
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
        let h = op.output();
        out.outputs.push(h);
        out.memory.extend(op.block_reads());
        for (w, &a) in op.out_addr.iter().enumerate() {
            let word: [u64; 4] = core::array::from_fn(|l| {
                let j = 4 * w + l;
                (h[j / 2] >> (32 * (j % 2))) & 0xFFFF_FFFF
            });
            out.memory.insert(a, word);
        }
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
    buses(b)
}

/// [`check`]'s bus relations alone: byte and spread lookups, the chain, memory.
fn buses(b: &Built) -> Result<(), String> {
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
        if *bus == SPREAD_BUS {
            if !*sender || *mult != FE::one() {
                return Err(format!("spread lookup with count {mult:?}"));
            }
            if spread_row(values[0], values[1]).is_none() {
                return Err(format!("not a spread-table row: {values:?}"));
            }
            continue;
        }
        // Every memory read and write is of what memory holds there.
        if *bus == u64::from(BusId::LfmMem) {
            if b.memory.get(&values[0]).map(|w| &w[..]) != Some(&values[1..]) {
                return Err(format!(
                    "a memory {} of {values:?} that memory does not hold",
                    if *sender { "write" } else { "read" }
                ));
            }
            continue;
        }
        let e = balance.entry((*bus, values.clone())).or_insert(FE::zero());
        *e = if *sender { *e + *mult } else { *e - *mult };
    }
    if let Some((t, m)) = balance.iter().find(|(_, m)| **m != FE::zero()) {
        return Err(format!(
            "unbalanced on bus {}: {:?} by {m:?}",
            t.0,
            &t.1[..3]
        ));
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
    assert_eq!(
        &last,
        b.outputs.last().unwrap(),
        "the head's h' is the compression's"
    );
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
    assert!(err.contains("memory read"), "{err}");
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
    b.rounds[5][round::G0 + round::K] += one;
    assert!(check(&b, 40).is_err(), "a carry");
    // A round's XOR output plane, in each stored form: whole, split, and ZX's pieces.
    for off in [
        round::D1X,
        round::B1X + 2,
        round::D2X + 5,
        round::ZX + 1,
        round::ZX + 4,
    ] {
        for g in [0, 6] {
            let mut b = build(&ops);
            b.rounds[3][round::g_base(g) + off] += one;
            assert!(check(&b, 40).is_err(), "a XOR plane at G {g} offset {off}");
        }
    }
    // An incoming b plane: the chain's half moves with it, so the received token differs.
    let mut b = build(&ops);
    b.rounds[2][round::BP + 1] += one;
    assert!(check(&b, 40).is_err(), "an incoming plane");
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

/// `ops` with every op in the data-counter mode: its counter word at `addr` holding `base(i)`
/// (the op's own counter minus a transition below `2^32`).
fn counted(mut ops: Vec<B2lOp>, addr: u64, base: impl Fn(usize, u64) -> u64) -> Vec<B2lOp> {
    for (i, op) in ops.iter_mut().enumerate() {
        let b = base(i, op.t);
        assert!(b <= op.t && op.t - b < 1 << 32);
        op.ctr = Some(B2lCounter {
            addr: addr + i as u64,
            base: b,
        });
    }
    ops
}

/// The data-counter mode: the byte counter is the counter word's count plus the transition, at
/// counts the immediate mode would need a separate program for. One compression at many absolute
/// counts (a carry out of the low `u32` into a nonzero high one, the largest transition, a zero
/// one, equal residues mod 128 at different counts, final and not) satisfies every relation and
/// is the reference compression at that count; whole hashes in the data-counter mode are the
/// `blake2` crate's digests; and the immediate rows of a data-mode build leave the counter
/// columns zero.
#[test]
fn b2l_data_counter_matches_the_reference_at_any_count() {
    let block: [u8; BLOCK_BYTES] = core::array::from_fn(|i| (i as u8).wrapping_mul(53) ^ 0x2c);
    let cases: [(u64, u64); 8] = [
        (0, 128),
        (128, 72),
        (1 << 20, 128),
        (0x0000_0000_FFFF_FF80, 0x100),
        (0x0000_0001_2345_6780, 128),
        (0x0000_0007_FFFF_FFFF, 0xFFFF_FFFF),
        (0x0123_4567_89AB_CDEF, 0),
        (0x0123_4567_89AB_CDEF - 128, 128),
    ];
    let mut outputs = Vec::new();
    for (base, delta) in cases {
        for last in [false, true] {
            let mut op = hash_ops(&block, 40, 100).remove(0);
            op.t = base + delta;
            op.last = last;
            op.ctr = Some(B2lCounter { addr: 900, base });
            let b = build(core::slice::from_ref(&op));
            check(&b, 40).unwrap_or_else(|e| panic!("base {base:#x} + {delta:#x}: {e}"));
            let mut h = param_iv(40);
            executor::blake2::compress(12, &mut h, &op.message(), [op.t, 0], last);
            assert_eq!(head_output(&b.heads[0]), h, "base {base:#x} + {delta:#x}");
            let carry = ((base & 0xFFFF_FFFF) + delta) >> 32;
            assert_eq!(b.heads[0][head::CY], FE::from(carry));
            outputs.push(h);
        }
    }
    // Equal residues (the same block and chaining value) at different counts differ.
    outputs.sort_unstable();
    outputs.dedup();
    assert_eq!(
        outputs.len(),
        2 * cases.len() - 2,
        "only the two equal counts agree"
    );
    // Whole hashes in the data-counter mode, from zero words and from nonzero ones.
    let long: Vec<u8> = (0..700u32).map(|i| (i * 11 + 5) as u8).collect();
    for len in [0usize, 3, 128, 129, 300, 700] {
        for outlen in [32usize, 40] {
            for ops in [
                counted(hash_ops(&long[..len], outlen, 100), 900, |_, _| 0),
                counted(hash_ops(&long[..len], outlen, 100), 900, |_, t| t / 3),
            ] {
                let b = build(&ops);
                check(&b, outlen).unwrap_or_else(|e| panic!("{len} bytes: {e}"));
                let last = head_output(b.heads.last().expect("a head"));
                assert_eq!(digest_bytes(&last, outlen), reference(&long[..len], outlen));
            }
        }
    }
    let immediate = build(&hash_ops(&long, 40, 100));
    for row in &immediate.heads {
        assert!(
            row[head::CTR..head::PREP_WIDTH]
                .iter()
                .all(|x| *x == FE::zero())
        );
        assert!(row[head::TB..].iter().all(|x| *x == FE::zero()));
    }
}

/// A data-counter row's counter is the program's: an honest trace for another count (its
/// bytes, `v12` and rounds all consistent) is refused by the counter word's read, and so are a
/// counter byte, a `v12` byte, the carry, the word, the final flag and the transition moved
/// alone. On an immediate row, nonzero `VB` bytes that turn the preprocessed `v12` into another
/// count's (the rounds filled for that count) are refused by the `(1 − CTR)·VB` constraints
/// alone. The executor refuses a counter word that is not two `u32` lanes and two zeros.
#[test]
fn b2l_data_counter_tampering_is_refused() {
    let msg: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let ops = counted(hash_ops(&msg, 40, 100), 900, |_, t| t - 72);
    let honest = build(&ops);
    check(&honest, 40).expect("honest");
    let one = FE::one();
    // Another count's honest trace (the final block's, whose digest no later row reads) under
    // this program's rows (`CADDR`, `DT`) and memory: only the counter word's read sees it.
    let mut moved = ops.clone();
    moved[2].t += 128;
    moved[2].ctr = Some(B2lCounter {
        addr: 902,
        base: ops[2].t + 128 - 72,
    });
    let mut b = build(&moved);
    assert_eq!(
        b.heads[2][..head::PREP_WIDTH],
        honest.heads[2][..head::PREP_WIDTH]
    );
    b.memory = honest.memory.clone();
    let err = check(&b, 40).expect_err("another count");
    assert!(err.contains("memory read"), "{err}");
    let tamper = |what: &str, f: &dyn Fn(&mut Built)| {
        let mut b = build(&ops);
        f(&mut b);
        assert!(check(&b, 40).is_err(), "{what}");
    };
    tamper("a counter byte", &|b| b.heads[1][head::TB] += one);
    tamper("a high counter byte", &|b| b.heads[1][head::TB + 5] += one);
    tamper("a v12 byte", &|b| b.heads[1][head::VB + 2] += one);
    tamper("the carry", &|b| b.heads[1][head::CY] = one);
    tamper("the transition", &|b| b.heads[1][head::DT] += one);
    tamper("the final flag", &|b| b.heads[2][head::FINAL] = FE::zero());
    tamper("the counter word", &|b| {
        b.memory.get_mut(&902).expect("the word")[0] += 1;
    });
    // An immediate row (the final one) moved to another count through `VB`: the rounds are
    // that count's, every bus balances, and only the constraints on `VB` see it.
    let imm = hash_ops(&msg, 40, 100);
    let mut other = imm.clone();
    other[2].t += 128;
    let mut b = build(&other);
    let iv4 = executor::blake2::IV[4];
    let (v_honest, v_other) = (iv4 ^ imm[2].t, iv4 ^ other[2].t);
    for h in 0..2 {
        let (a, c) = ((v_honest >> (32 * h)) as u32, (v_other >> (32 * h)) as u32);
        b.heads[2][head::V12 + h] = FE::from(u64::from(a));
        b.heads[2][head::VB + 4 * h] = FE::from(u64::from(c)) - FE::from(u64::from(a));
    }
    assert_eq!(
        b.heads[2][..head::PREP_WIDTH],
        build(&imm).heads[2][..head::PREP_WIDTH],
        "the program's rows"
    );
    buses(&b).expect("the moved count balances every bus");
    let err = check(&b, 40).expect_err("VB on an immediate row");
    let first_vb = 64 + 48;
    assert!(
        (first_vb..first_vb + 8).any(|k| err == format!("head row 2: constraint {k}")),
        "{err}"
    );
    // The executor: a counter word with a lane past `u32`, a field-wrapped count (`p − 3`, the
    // field's `−3`), or a nonzero third lane.
    for bad in [
        [FE::from(1u64 << 32), FE::zero(), FE::zero(), FE::zero()],
        [
            FE::zero() - FE::from(3u64),
            FE::zero(),
            FE::zero(),
            FE::zero(),
        ],
        [FE::from(7u64), FE::zero(), FE::one(), FE::zero()],
    ] {
        use crate::lfm::builder::{B2Count, B2Cv, B2Half};
        let mut b = crate::lfm::builder::LfmBuilder::new();
        let base = b.digest_const(bad).as_cell();
        let w = lane_consts(&mut b, &[0u8; BLOCK_BYTES]);
        let o = b.b2_compress_at(
            crate::lfm::b3l_tables::b2l_outlen() as u8,
            B2Cv::Iv,
            [
                B2Half::Lanes([w[0], w[1], w[2], w[3]]),
                B2Half::Lanes([w[4], w[5], w[6], w[7]]),
            ],
            B2Count::Word { base, delta: 5 },
            true,
            false,
            false,
        );
        for c in o.words {
            b.public(c);
        }
        let program = crate::lfm::compiler::compile(b.finish());
        crate::lfm::validator::validate(&program).expect("admissible");
        assert!(matches!(
            crate::lfm::executor::execute(&program, &[]),
            Err(crate::lfm::executor::LfmExecError::B2lBadCounter { .. })
        ));
    }
}

/// ★ The read bound counts the data-counter word: one compression reads one zero word thirteen
/// times (its four chaining words, its eight block words, the counter word), and those are the
/// program's only reads. The word's count, 13, is honest, and the bound on any count (the reads
/// the program's rows can make, `validator::mult_bound_of_rows`) must take it.
#[test]
fn one_compression_reading_one_word_thirteen_times_is_admitted() {
    use crate::lfm::builder::{B2Count, B2Cv, B2Half};
    let mut b = crate::lfm::builder::LfmBuilder::new();
    let z = b.digest_const([FE::zero(); 4]).as_cell();
    b.b2_compress_at(
        crate::lfm::b3l_tables::b2l_outlen() as u8,
        B2Cv::Words([z; 4]),
        [B2Half::Lanes([z; 4]), B2Half::Lanes([z; 4])],
        B2Count::Word { base: z, delta: 1 },
        true,
        false,
        false,
    );
    let program = crate::lfm::compiler::compile(b.finish());
    let g = &program.groups.const_;
    assert_eq!(g.real_rows, 1, "one constant");
    assert_eq!(
        *g.at(0, crate::lfm::layout::const_::MULT),
        FE::from(13u64),
        "read thirteen times"
    );
    crate::lfm::validator::validate(&program).expect("an honest program is admitted");
}

/// A joint leaf (`whir_hash::joint_leaf` under BLAKE2b: its 64-byte prefix, then each value's
/// canonical big-endian bytes) with the prefix as a lanes half and the values as felts halves;
/// a plain leaf (felts only); the reversed digest and the tail word read back.
#[test]
fn b2l_joint_leaf_and_sample_words() {
    use crypto::merkle_tree::backends::blake3_joint::joint_leaf_prefix;
    let vals: Vec<u64> = (0..40u64)
        .map(|i| {
            if i % 7 == 3 {
                0xFFFF_FFFF_0000_0000 - i
            } else {
                i.wrapping_mul(0x9E37_79B9_7F4A_7C15) % 0xFFFF_FFFF_0000_0001
            }
        })
        .collect();
    let be: Vec<u8> = vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    for outlen in [32usize, 40] {
        // Joint: 5 blocks of 8 felts, 8 bytes each.
        let mut msg = joint_leaf_prefix(5, 8, 8).to_vec();
        msg.extend_from_slice(&be);
        let ops = hash_ops_with(&msg, outlen, 100, |i| {
            if i == 0 {
                [Half::Lanes, Half::Felts]
            } else {
                [Half::Felts; 2]
            }
        });
        let b = build(&ops);
        check(&b, outlen).unwrap_or_else(|e| panic!("joint, {outlen}: {e}"));
        let last = head_output(b.heads.last().unwrap());
        assert_eq!(
            digest_bytes(&last, outlen),
            reference(&msg, outlen),
            "joint {outlen}"
        );
        // Plain: the values alone, every half felts.
        let ops = hash_ops_with(&be, outlen, 100, |_| [Half::Felts; 2]);
        let b = build(&ops);
        check(&b, outlen).unwrap_or_else(|e| panic!("plain, {outlen}: {e}"));
        let row = b.heads.last().unwrap();
        let d = digest_bytes(&head_output(row), outlen);
        assert_eq!(d, reference(&be, outlen), "plain {outlen}");
        // The reversed first 32 bytes and the tail word, as the bus carries them (the three
        // sends before the data-counter mode's nine interactions, which close the list).
        let hi = head_interactions();
        let end = hi.len() - 9;
        let words: Vec<Vec<u64>> = hi[end - 3..end]
            .iter()
            .map(|i| {
                i.values
                    .iter()
                    .flat_map(|v| v.combine_from(|c| row[c]))
                    .map(|x| x.canonical())
                    .collect()
            })
            .collect();
        let lanes = |bytes: &[u8]| -> Vec<u64> {
            bytes
                .chunks(4)
                .map(|c| u64::from(u32::from_le_bytes(c.try_into().unwrap())))
                .collect()
        };
        let mut rev = d[..32].to_vec();
        rev.reverse();
        assert_eq!(&words[1][1..], &lanes(&rev[..16])[..], "reversed word 0");
        assert_eq!(&words[2][1..], &lanes(&rev[16..])[..], "reversed word 1");
        if outlen == 40 {
            assert_eq!(&words[0][1..3], &lanes(&d[32..40])[..], "the tail");
        }
    }
}

/// A felt whose bytes encode `v + p` is refused by the canonicity triple.
#[test]
fn b2l_non_canonical_felt_is_refused() {
    let p = 0xFFFF_FFFF_0000_0001u64;
    let v = 5u64;
    let mut be = vec![0u8; 128];
    be[8..16].copy_from_slice(&(v + p).to_be_bytes());
    let ops = hash_ops_with(&be, 32, 100, |_| [Half::Felts; 2]);
    let b = build(&ops);
    // The block's memory word holds the felt `v`: the head's linear form reads `v + p = v`.
    let mut b2 = b;
    for w in b2.memory.values_mut() {
        for x in w.iter_mut() {
            *x %= p;
        }
    }
    let err = check(&b2, 32).expect_err("a non-canonical felt");
    assert!(err.contains("head row 0: constraint"), "{err}");
}

/// Words of four `u32` lanes holding `bytes` little-endian (zero past the end), as constants.
fn lane_consts(
    b: &mut crate::lfm::builder::LfmBuilder,
    bytes: &[u8],
) -> Vec<crate::lfm::builder::Cell> {
    bytes
        .chunks(16)
        .map(|c| {
            let mut w = [0u8; 16];
            w[..c.len()].copy_from_slice(c);
            let lanes: crate::lfm::word::LfmWord = core::array::from_fn(|l| {
                FE::from(u64::from(u32::from_le_bytes(
                    w[4 * l..4 * l + 4].try_into().unwrap(),
                )))
            });
            b.digest_const(lanes).as_cell()
        })
        .collect()
}

/// An unkeyed BLAKE2b of `msg` as the machine chains it: lanes blocks, `h'` carried as four
/// words; the last block also writes its tail and reversed words.
fn emit_hash(
    b: &mut crate::lfm::builder::LfmBuilder,
    msg: &[u8],
    outlen: u8,
) -> crate::lfm::builder::B2Out {
    emit_hash_with(b, msg, outlen, |_| false)
}

/// [`emit_hash`] with block `i` in the data-counter mode when `data(i)`: every such block's
/// counter is one shared counter word's count `B` plus its own transition (`B` half the first
/// such block's count, so the word and every transition are nonzero but for a one-byte block).
fn emit_hash_with(
    b: &mut crate::lfm::builder::LfmBuilder,
    msg: &[u8],
    outlen: u8,
    data: impl Fn(usize) -> bool,
) -> crate::lfm::builder::B2Out {
    use crate::lfm::builder::{B2Count, B2Cv, B2Half};
    let n = msg.len().div_ceil(BLOCK_BYTES).max(1);
    let count = |i: usize| msg.len().min(BLOCK_BYTES * (i + 1)) as u64;
    let base = (0..n).find(|&i| data(i)).map(|i| count(i) / 2);
    let base_cell = base.map(|v| {
        b.digest_const([
            FE::from(v & 0xFFFF_FFFF),
            FE::from(v >> 32),
            FE::zero(),
            FE::zero(),
        ])
        .as_cell()
    });
    let mut padded = msg.to_vec();
    padded.resize(n * BLOCK_BYTES, 0);
    let words = lane_consts(b, &padded);
    let mut cv = B2Cv::Iv;
    let mut out = None;
    for i in 0..n {
        let w = &words[8 * i..8 * i + 8];
        let last = i == n - 1;
        let at = match (base, base_cell) {
            (Some(v), Some(cell)) if data(i) => B2Count::Word {
                base: cell,
                delta: u32::try_from(count(i) - v).expect("a short test message"),
            },
            _ => B2Count::Imm(count(i)),
        };
        let o = b.b2_compress_at(
            outlen,
            cv,
            [
                B2Half::Lanes([w[0], w[1], w[2], w[3]]),
                B2Half::Lanes([w[4], w[5], w[6], w[7]]),
            ],
            at,
            last,
            last,
            last,
        );
        cv = B2Cv::Words(o.words);
        out = Some(o);
    }
    out.expect("a block")
}

/// The instruction end to end on the CPU: a program hashing through `Instr::B2l` compiles,
/// validates and executes to the `blake2` crate's digest (and its tail and reversed words), and
/// the B2L tables filled from the compiled `B2L_HEAD` group and the executor's records satisfy
/// every relation, every memory tuple matching what the run wrote.
#[test]
fn b2l_instruction_executes_and_fills_the_tables() {
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    let parent: Vec<u8> = (0..80u8).map(|i| i.wrapping_mul(29) ^ 0x33).collect();
    let long: Vec<u8> = (0..300u32).map(|i| (i * 13 + 1) as u8).collect();
    // Every block immediate, every other block and every block in the data-counter mode.
    let modes: [fn(usize) -> bool; 3] = [|_| false, |i| i % 2 == 1, |_| true];
    // The build's length alone: the builder refuses the other (the row tests cover both).
    for (outlen, data) in modes
        .into_iter()
        .map(|d| (crate::lfm::b3l_tables::b2l_outlen() as u8, d))
    {
        for msg in [&b"abc"[..], &parent[..64], &parent, &long] {
            let mut b = crate::lfm::builder::LfmBuilder::new();
            let o = emit_hash_with(&mut b, msg, outlen, data);
            for c in o
                .words
                .iter()
                .chain(o.tail.iter())
                .chain(o.rev.iter().flatten())
            {
                b.public(*c);
            }
            let program = compile(b.finish());
            crate::lfm::validator::validate(&program).expect("admissible");
            let exec = execute(&program, &[]).expect("executes");
            let word = |c: crate::lfm::builder::Cell| -> Vec<u64> {
                exec.memory
                    .get(c.addr())
                    .expect("written")
                    .iter()
                    .map(|x| x.canonical())
                    .collect()
            };
            let le = |ws: &[u64]| -> Vec<u8> {
                ws.iter().flat_map(|x| (*x as u32).to_le_bytes()).collect()
            };
            let mut bytes = le(&o.words.iter().flat_map(|c| word(*c)).collect::<Vec<_>>());
            bytes.truncate(usize::from(outlen));
            let mut want = reference(msg, usize::from(outlen));
            let what = format!("{} bytes, outlen {outlen}", msg.len());
            assert_eq!(bytes[..32], want[..32], "{what}");
            if outlen == 40 {
                assert_eq!(
                    le(&word(o.tail.unwrap())[..2]),
                    want[32..40],
                    "tail, {what}"
                );
            }
            want.truncate(32);
            want.reverse();
            let rev = le(&o
                .rev
                .unwrap()
                .iter()
                .flat_map(|c| word(*c))
                .collect::<Vec<_>>());
            assert_eq!(rev, want, "reversed, {what}");

            // The tables from the program's group and the run's records.
            let g = &program.groups.b2l;
            assert_eq!(g.real_rows, exec.records.b2l.len());
            let mut built = Built {
                heads: vec![],
                rounds: vec![],
                outputs: vec![],
                memory: HashMap::new(),
            };
            for (r, values) in exec.records.b2l.iter().enumerate() {
                let prep: Vec<FE> = (0..head::PREP_WIDTH).map(|c| *g.at(r, c)).collect();
                let mut head_row = vec![FE::zero(); head::NUM_COLUMNS];
                let mut rows = vec![FE::zero(); ROUNDS * round::NUM_COLUMNS];
                fill_compression(&mut head_row, &mut rows, &prep, values);
                built.heads.push(head_row);
                for k in 0..ROUNDS {
                    let row = &rows[k * round::NUM_COLUMNS..(k + 1) * round::NUM_COLUMNS];
                    built.rounds.push(row.to_vec());
                }
            }
            // Memory as the run left it, at every address a head row names.
            for row in &built.heads {
                let cols = (head::HADDR..head::HADDR + 4)
                    .chain(head::MADDR..head::MADDR + 8)
                    .chain(head::OADDR..head::OADDR + 4)
                    .chain([head::TADDR, head::RADDR, head::RADDR + 1, head::CADDR]);
                for c in cols {
                    let a = row[c].canonical();
                    if let Some(w) = exec.memory.get(crate::lfm::instr::Addr(a)) {
                        built
                            .memory
                            .insert(a, core::array::from_fn(|l| w[l].canonical()));
                    }
                }
            }
            check(&built, usize::from(outlen)).unwrap_or_else(|e| panic!("{what}: {e}"));
        }
    }
}

/// The eDSL's BLAKE2b constructions (`edsl::blake2b_*`) execute to the `blake2` crate's digests:
/// a byte stream (with its reversed digest), a felt leaf, a joint leaf after its 64-byte prefix,
/// and a 256 parent.
#[test]
fn b2l_edsl_constructions_match_the_blake2_crate() {
    use crate::lfm::builder::{Cell, LfmBuilder};
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl;
    use crate::lfm::executor::execute;
    use crypto::merkle_tree::backends::blake3_joint::joint_leaf_prefix;
    let vals: Vec<u64> = (0..21u64)
        .map(|i| (i + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) % 0xFFFF_FFFF_0000_0001)
        .collect();
    let be: Vec<u8> = vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    let bytes: Vec<u8> = (0..201u32).map(|i| (i * 11 + 5) as u8).collect();
    // The build's length alone: the builder refuses the other (the row tests cover both).
    for outlen in [crate::lfm::b3l_tables::b2l_outlen() as u8] {
        let mut b = LfmBuilder::new();
        let felts: Vec<_> = vals.iter().map(|&v| b.felt_const(FE::from(v))).collect();
        let stream: Vec<_> = bytes
            .chunks(4)
            .map(|c| {
                let mut w = [0u8; 4];
                w[..c.len()].copy_from_slice(c);
                b.felt_const(FE::from(u64::from(u32::from_le_bytes(w))))
            })
            .collect();
        let s = edsl::blake2b_bytes(&mut b, outlen, &stream, bytes.len(), true);
        let leaf = edsl::blake2b_felts(&mut b, outlen, None, &felts);
        let prefix_bytes = joint_leaf_prefix(3, 7, 8);
        let pw = lane_consts(&mut b, &prefix_bytes);
        let joint = edsl::blake2b_felts(&mut b, outlen, Some([pw[0], pw[1], pw[2], pw[3]]), &felts);
        let mut outs: Vec<Cell> = Vec::new();
        for o in [&s, &leaf, &joint] {
            outs.extend(o.words);
            outs.extend(o.tail);
            outs.extend(o.rev.iter().flatten());
        }
        let pair =
            (outlen == 32).then(|| edsl::blake2b_pair(&mut b, &leaf.words[..2], &s.words[..2]));
        if let Some(p) = &pair {
            outs.extend(p.iter().copied());
        }
        for c in &outs {
            b.public(*c);
        }
        let program = compile(b.finish());
        crate::lfm::validator::validate(&program).expect("admissible");
        let exec = execute(&program, &[]).expect("executes");
        let le = |cells: &[Cell]| -> Vec<u8> {
            cells
                .iter()
                .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
                .flat_map(|x| (x.canonical() as u32).to_le_bytes())
                .collect()
        };
        let digest = |o: &crate::lfm::builder::B2Out| -> Vec<u8> {
            let mut d = le(&o.words);
            d.truncate(32);
            if outlen == 40 {
                d.extend_from_slice(&le(&[o.tail.unwrap()])[..8]);
            }
            d
        };
        let n = usize::from(outlen);
        assert_eq!(digest(&s), reference(&bytes, n), "bytes, {outlen}");
        let mut rev = reference(&bytes, n)[..32].to_vec();
        rev.reverse();
        assert_eq!(le(&s.rev.unwrap()), rev, "reversed, {outlen}");
        assert_eq!(digest(&leaf), reference(&be, n), "leaf, {outlen}");
        let mut jm = prefix_bytes.to_vec();
        jm.extend_from_slice(&be);
        assert_eq!(digest(&joint), reference(&jm, n), "joint, {outlen}");
        if let Some(p) = pair {
            let mut pm = reference(&be, 32);
            pm.extend_from_slice(&reference(&bytes, 32));
            assert_eq!(le(&p), reference(&pm, 32), "parent");
        }
    }
}

/// ★ Under `blake2b-256` / `blake2b-320` the recursion's hash seam is the base proof's: an
/// in-circuit leaf, parent, joint leaf and byte hash equal `WhirBackend`'s leaf and parent,
/// `whir_hash::joint_leaf` and the transcript digest over the same bytes. Under 320 a node is
/// three words whose ten halves are the 40 bytes and whose last two lanes are zero, and the
/// parent hashes two such nodes (80 bytes).
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn b2l_wrap_seam_is_the_base_backend() {
    use crate::lfm::builder::{Cell, LfmBuilder};
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl::{self, WrapHash};
    use crate::lfm::executor::execute;
    use crypto::merkle_tree::traits::IsMerkleTreeBackend;
    use digest::Digest;
    type Bk = multilinear::whir_hash::WhirBackend<GoldilocksField>;
    type Th = <multilinear::whir_hash::WhirTranscriptHash as crypto::fiat_shamir::transcript_hash::TranscriptHash>::Digest;
    let nb = multilinear::whir_hash::WHIR_DIGEST_BYTES;
    let vals: Vec<FE> = (0..24u64)
        .map(|i| FE::from((i + 9).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .collect();
    let bytes: Vec<u8> = (0..150u32).map(|i| (i * 7 + 2) as u8).collect();
    let host_leaf = Bk::hash_data(&vals);
    let host_leaf2 = Bk::hash_data(&vals[..5].to_vec());
    let host_parent = Bk::hash_new_parent(&host_leaf, &host_leaf2);
    let host_grand = Bk::hash_new_parent(&host_parent, &host_leaf);
    let host_joint = multilinear::whir_hash::joint_leaf(&vals, 3).expect("a joint leaf");
    let host_bytes: Vec<u8> = Th::digest(&bytes).to_vec();
    assert_eq!(host_leaf.len(), nb);
    assert_eq!(host_bytes.len(), 32, "a transcript digest is 32 bytes");

    let mut b = LfmBuilder::new();
    let felts: Vec<_> = vals.iter().map(|v| b.felt_const(*v)).collect();
    let stream: Vec<_> = bytes
        .chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            b.felt_const(FE::from(u64::from(u32::from_le_bytes(w))))
        })
        .collect();
    let leaf = WrapHash::Blake3.leaf_hash(&mut b, &felts);
    let leaf2 = WrapHash::Blake3.leaf_hash(&mut b, &felts[..5]);
    let parent = WrapHash::Blake3.hash_pair(&mut b, leaf, leaf2);
    let grand = WrapHash::Blake3.hash_pair(&mut b, parent, leaf);
    let joint = crate::lfm::whir_open::emit_blake3_joint_leaf(&mut b, &felts, 3);
    let byte = edsl::wrap_hash_bytes(&mut b, &stream, bytes.len());
    for d in [leaf, leaf2, parent, grand, joint] {
        assert_eq!(d.len(), edsl::NODE_WORDS, "a node's words");
    }
    assert_eq!(byte.len(), 2, "a transcript digest is two words");
    let all: Vec<Cell> = [leaf, leaf2, parent, grand, joint, byte]
        .iter()
        .flat_map(|d| d.iter().copied().collect::<Vec<_>>())
        .collect();
    for c in &all {
        b.public(*c);
    }
    let program = compile(b.finish());
    crate::lfm::validator::validate(&program).expect("admissible");
    let exec = execute(&program, &[]).expect("executes");
    let words = |d: &edsl::WrapDigest| -> Vec<u8> {
        d.iter()
            .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
            .flat_map(|x| (x.canonical() as u32).to_le_bytes())
            .collect()
    };
    // A node's bytes; past them (a 40-byte node's last two lanes) every byte is zero.
    let node = |d: &edsl::WrapDigest| -> Vec<u8> {
        let w = words(d);
        assert!(
            w[nb..].iter().all(|&x| x == 0),
            "a node's padding lanes are zero"
        );
        w[..nb].to_vec()
    };
    assert_eq!(node(&leaf), host_leaf.to_vec(), "leaf");
    assert_eq!(node(&leaf2), host_leaf2.to_vec(), "short leaf");
    assert_eq!(node(&parent), host_parent.to_vec(), "parent");
    assert_eq!(node(&grand), host_grand.to_vec(), "parent of a parent");
    assert_eq!(node(&joint), host_joint.to_vec(), "joint leaf");
    assert_eq!(words(&byte), host_bytes, "transcript digest");
    // The arena words the host writes a node as are the words the machine computes.
    let arena: Vec<u8> =
        crate::lfm::proof_arena::commitment_words_for(&host_parent[..], WrapHash::Blake3)
            .iter()
            .flatten()
            .flat_map(|x| (x.canonical() as u32).to_le_bytes())
            .collect();
    assert_eq!(
        arena,
        words(&parent),
        "commitment_words_for is the machine's node layout"
    );
}

/// ★ A transcript STEP under the build's BLAKE2b sponge equals the host's: seed, a node absorbed
/// (40 bytes under 320: ten halves of three words), a squeeze, more bytes, a second squeeze, a
/// candidate drawn off it, the state, and the published (binding) state: all 40 bytes of the
/// BLAKE2b-320 digest under 320 (`IsTranscript::binding_state`). Under `blake2b-320` the second squeeze is over the
/// carried 8 bytes, the reversed first squeeze and the new bytes (`Blake2b320Sponge`), so a
/// replay that drops the carry differs from the host here.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn b2l_transcript_step_is_the_host_sponge() {
    use crate::lfm::builder::{Cell, LfmBuilder};
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl::{self, WrapHash};
    use crate::lfm::executor::execute;
    use crate::lfm::transcript_replay::TranscriptReplay;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::merkle_tree::traits::IsMerkleTreeBackend;
    type Bk = multilinear::whir_hash::WhirBackend<GoldilocksField>;
    let vals: Vec<FE> = (0..7u64)
        .map(|i| FE::from((i + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)))
        .collect();
    let host_root = Bk::hash_data(&vals);
    let extra: Vec<u8> = (0..24u32).map(|i| (i * 13 + 1) as u8).collect();
    let seed = b"b2l seam";

    let mut h = multilinear::whir_hash::whir_sponge();
    h.append_bytes(seed);
    h.append_bytes(&host_root);
    let s1 = h.sample();
    h.append_bytes(&extra);
    let s2 = h.sample();
    h.append_bytes(&extra[..8]);
    let st = h.state();
    let wide = h.binding_state();
    assert_eq!(wide.len(), multilinear::whir_hash::WHIR_DIGEST_BYTES);
    assert_eq!(
        &wide[..32],
        &st[..],
        "the squeeze is the binding state's first 32 bytes"
    );
    assert_eq!(
        multilinear::whir_hash::sponge_state(&h).to_vec(),
        wide,
        "the published state is the binding state"
    );

    let mut b = LfmBuilder::new();
    let felts: Vec<_> = vals.iter().map(|v| b.felt_const(*v)).collect();
    let extra_halves: Vec<_> = extra
        .chunks(4)
        .map(|c| {
            b.felt_const(FE::from(u64::from(u32::from_le_bytes(
                c.try_into().unwrap(),
            ))))
        })
        .collect();
    let root = WrapHash::Blake3.leaf_hash(&mut b, &felts);
    let mut t = TranscriptReplay::new(seed);
    t.append_root_cells(&mut b, root.cells());
    let r1 = t.sample(&mut b);
    t.append_halves(&extra_halves);
    let r2 = t.sample(&mut b);
    t.append_halves(&extra_halves[..2]);
    let state = t.state(&mut b);
    let state_wide = t.state_wide(&mut b);
    let outs: Vec<Cell> = [r1, r2, state, state_wide]
        .iter()
        .flat_map(|d| d.cells().to_vec())
        .collect();
    for c in &outs {
        b.public(*c);
    }
    let program = compile(b.finish());
    crate::lfm::validator::validate(&program).expect("admissible");
    let exec = execute(&program, &[]).expect("executes");
    let le = |d: &edsl::WrapDigest| -> Vec<u8> {
        d.iter()
            .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
            .flat_map(|x| (x.canonical() as u32).to_le_bytes())
            .collect()
    };
    assert_eq!(le(&r1), s1.to_vec(), "first squeeze");
    assert_eq!(
        le(&r2),
        s2.to_vec(),
        "second squeeze (over the carry under 320)"
    );
    assert_eq!(le(&state), st.to_vec(), "state");
    // The published state: the whole node-width digest, its padding lanes zero.
    let got = le(&state_wide);
    assert_eq!(
        got[..wide.len()],
        wide[..],
        "the in-circuit binding state is the host's (40 bytes under 320)"
    );
    assert!(got[wide.len()..].iter().all(|&x| x == 0), "padding lanes");
}

/// A group's fork absorbs the local argue's state as the host's does
/// (`fork.append_bytes(&own.binding_state())`): the whole node-width state, 40 bytes under
/// `blake2b-320`. The fork's own state after the absorb, in-circuit, equals the host's, so the
/// two absorbed the same bytes; a 32-byte absorb (or a three-word root's padding) would differ.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn a_group_fork_absorbs_the_local_state_as_the_host_does() {
    use crate::lfm::builder::{Cell, LfmBuilder};
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::whir_transcript::WhirTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    let bytes: Vec<u8> = (0..40u8)
        .map(|i| i.wrapping_mul(29).wrapping_add(5))
        .collect();
    let tag = 7u64.to_le_bytes();

    let mut own = multilinear::whir_hash::whir_sponge();
    own.append_bytes(&bytes);
    let mut fork = multilinear::whir_hash::whir_sponge();
    fork.append_bytes(&tag);
    fork.append_bytes(&own.binding_state());
    let host = fork.binding_state();

    let mut b = LfmBuilder::new();
    let mut own_c = WhirTranscript::for_builder(&mut b);
    own_c.absorb_const_bytes(&bytes);
    let local = own_c.state_digest_wide(&mut b);
    let mut fork_c = WhirTranscript::for_builder(&mut b);
    fork_c.absorb_const_bytes(&tag);
    fork_c.absorb_state(&mut b, local);
    let after = fork_c.state_digest_wide(&mut b);
    let outs: Vec<Cell> = after.cells().to_vec();
    for c in &outs {
        b.public(*c);
    }
    let program = compile(b.finish());
    crate::lfm::validator::validate(&program).expect("admissible");
    let exec = execute(&program, &[]).expect("executes");
    let got: Vec<u8> = after
        .iter()
        .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
        .flat_map(|x| (x.canonical() as u32).to_le_bytes())
        .collect();
    assert_eq!(
        got[..host.len()],
        host[..],
        "the fork absorbed the host's bytes"
    );
}

/// The local challenges emitted as `whir_block::emit_local_challenges` does
/// (the commit-time prefix and roots, `z0`, the answers, the label, then every
/// table digest by `absorb_const_bytes`, whole), with `z_g`, `α_g` and the wide
/// state published: the program and its outputs (`z_g`, `α_g`, the binding
/// state's bytes).
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
fn local_challenges_in_circuit(
    prefix: &[u8],
    roots: &[multilinear::whir_commit::Commitment],
    answers: &[crate::tables::types::FEE],
    digests: &[stark::multilinear_block::TableDigest],
) -> (
    crate::tables::types::FEE,
    crate::tables::types::FEE,
    Vec<u8>,
) {
    use crate::lfm::builder::LfmBuilder;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::whir_transcript::WhirTranscript;
    use crate::lfm::word::word_as_ext;
    let mut b = LfmBuilder::new();
    let mut own = WhirTranscript::for_builder(&mut b);
    own.absorb_const_bytes(prefix);
    for root in roots {
        own.absorb_const_bytes(root);
    }
    let _z0 = own.sample_ext(&mut b);
    for answer in answers {
        let cell = b.ext_const(answer);
        own.absorb_ext(&mut b, cell);
    }
    own.absorb_const_bytes(stark::multilinear_block::LOCAL_LOGUP_LABEL);
    for digest in digests {
        own.absorb_const_bytes(digest);
    }
    let z = own.sample_ext(&mut b);
    let alpha = own.sample_ext(&mut b);
    let state = own.state_digest_wide(&mut b);
    b.public(z.as_cell());
    b.public(alpha.as_cell());
    let program = compile(b.finish());
    crate::lfm::validator::validate(&program).expect("admissible");
    let exec = execute(&program, &[]).expect("executes");
    let words: Vec<_> = exec.public_words.iter().map(|(_, w)| *w).collect();
    let wide: Vec<u8> = state
        .iter()
        .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
        .flat_map(|x| (x.canonical() as u32).to_le_bytes())
        .collect();
    (
        word_as_ext(&words[0]).expect("z_g"),
        word_as_ext(&words[1]).expect("alpha_g"),
        wide,
    )
}

/// ★ A local group's `(z_g, α_g)` and its binding state, in-circuit, are the
/// host's (`multilinear_block::local_challenges`) on real table digests one
/// node wide (40 bytes with hash-output tails under `blake2b-320`); a digest
/// with its last byte flipped moves both sides alike, so the circuit absorbs
/// every digest byte as the host does.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn local_challenges_absorb_every_table_digest_byte_as_the_host_does() {
    use crate::tables::types::{FEE, GoldilocksExtension};
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use multilinear::whir_chain::{ChainConfig, ChainFormat, GrindBits};
    use multilinear::whir_hash::{WHIR_DIGEST_BYTES, WhirSponge};
    use stark::multilinear_block::{commit_ood_prefix, local_challenges, table_digest};
    use stark::multilinear_table::batched::LocalBinding;
    let layout = multilinear::stacking::StackedLayout::build(&[4, 4, 4], 5).unwrap();
    let config = ChainConfig {
        log_blowup: 2,
        log_folding: 2,
        num_queries: 3,
        grind: GrindBits::default(),
        format: ChainFormat::DEFAULT,
    }
    .with_test_round_form(24);
    let trees = multilinear::stacked_eval::round0_trees(layout.num_polys(), &config).len();
    let roots: Vec<multilinear::whir_commit::Commitment> = (0..trees)
        .map(|k| core::array::from_fn(|i| (i as u8).wrapping_mul(31).wrapping_add(k as u8 + 1)))
        .collect();
    let answers: Vec<FEE> = (0..layout.num_polys())
        .map(|k| FEE::from(3 + 2 * k as u64))
        .collect();
    let digests = vec![
        table_digest::<GoldilocksExtension, WhirSponge>(4, 7, 0, &[]),
        table_digest::<GoldilocksExtension, WhirSponge>(5, 9, 2, &[]),
    ];
    for digest in &digests {
        assert_eq!(digest.len(), WHIR_DIGEST_BYTES);
        #[cfg(feature = "blake2b-320")]
        assert_ne!(
            digest[32..],
            [0u8; 8],
            "a 40-byte digest's tail is hash output"
        );
    }
    let prefix = commit_ood_prefix(2, &layout, &config);
    let host = |digests: &[stark::multilinear_block::TableDigest]| {
        let (z, alpha, own) = local_challenges::<GoldilocksExtension, WhirSponge>(
            2,
            &layout,
            &roots,
            &answers,
            digests,
            &config,
            LocalBinding::ALL,
        )
        .expect("the host's local challenges");
        (z, alpha, own.binding_state())
    };
    let check = |digests: &[stark::multilinear_block::TableDigest]| {
        let (z, alpha, wide) = host(digests);
        let (cz, calpha, cwide) = local_challenges_in_circuit(&prefix, &roots, &answers, digests);
        assert_eq!((cz, calpha), (z, alpha), "the circuit's (z_g, alpha_g)");
        assert_eq!(cwide[..wide.len()], wide[..], "the circuit's binding state");
        (z, alpha)
    };
    let base = check(&digests);
    let mut moved = digests.clone();
    moved[1][WHIR_DIGEST_BYTES - 1] ^= 1;
    let flipped = check(&moved);
    assert_ne!(flipped.0, base.0, "the last digest byte moves z_g");
    assert_ne!(flipped.1, base.1, "the last digest byte moves alpha_g");
}

/// ★ The combined suite (`blake2b-320` with `ext4`) in one host/circuit
/// vector: a 40-byte BLAKE2b-320 leaf root absorbed from its three in-circuit
/// words, an absorbed quartic value with a nonzero fourth coordinate, two
/// ordered four-coordinate draws, a bounded draw, then the 40-byte binding
/// state with its nonzero tail. Each matches the host's `whir_sponge()`.
#[cfg(all(feature = "blake2b-320", feature = "ext4"))]
#[test]
fn the_quartic_320_replay_matches_the_host_sponge() {
    use crate::lfm::builder::{Cell, LfmBuilder};
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl::{NODE_WORDS, WrapHash};
    use crate::lfm::executor::execute;
    use crate::lfm::whir_transcript::WhirTranscript;
    use crate::lfm::word::word_as_ext;
    use crate::tables::types::{EXT_DEGREE, FEE};
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::merkle_tree::traits::IsMerkleTreeBackend;
    type Bk = multilinear::whir_hash::WhirBackend<GoldilocksField>;
    assert_eq!(EXT_DEGREE, 4);
    assert_eq!(NODE_WORDS, 3);
    let vals: Vec<FE> = (0..7u64)
        .map(|i| FE::from((i + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .collect();
    let host_root = Bk::hash_data(&vals);
    assert_eq!(host_root.len(), 40, "a BLAKE2b-320 node");
    let value = FEE::new([
        FE::from(0x1111_2222u64),
        FE::from(0x3333_4444u64),
        FE::from(0x5555_6666u64),
        FE::from(0x7777_8888_9999u64),
    ]);
    let seed = b"quartic 320 vector";
    const NBITS: usize = 13;

    let mut h = multilinear::whir_hash::whir_sponge();
    h.append_bytes(seed);
    h.append_bytes(&host_root);
    h.append_field_element(&value);
    let c1: FEE = h.sample_field_element();
    let c2: FEE = h.sample_field_element();
    let q = h.sample_u64(1 << NBITS);
    let wide = h.binding_state();
    assert_eq!(wide.len(), 40);
    assert_ne!(wide[32..], [0u8; 8], "the state's tail is hash output");
    assert!(
        [c1, c2]
            .iter()
            .any(|c| c.value()[EXT_DEGREE - 1] != FE::zero()),
        "a draw reaches the fourth coordinate"
    );

    let mut b = LfmBuilder::new();
    let felts: Vec<_> = vals.iter().map(|v| b.felt_const(*v)).collect();
    let root = WrapHash::Blake3.leaf_hash(&mut b, &felts);
    assert_eq!(root.cells().len(), NODE_WORDS, "three root words");
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(seed);
    t.absorb_root(&mut b, root);
    let x = b.ext_const(&value);
    t.absorb_ext(&mut b, x);
    let d1 = t.sample_ext(&mut b);
    let d2 = t.sample_ext(&mut b);
    let bits = t.sample_u64_pow2(&mut b, NBITS);
    let state = t.state_digest_wide(&mut b);
    b.public(d1.as_cell());
    b.public(d2.as_cell());
    for bit in &bits {
        b.public(bit.as_cell());
    }
    let outs: Vec<Cell> = state.cells().to_vec();
    let program = compile(b.finish());
    crate::lfm::validator::validate(&program).expect("admissible");
    let exec = execute(&program, &[]).expect("executes");
    let words: Vec<_> = exec.public_words.iter().map(|(_, w)| *w).collect();
    // The draws in order, every coordinate in order.
    assert_eq!(word_as_ext(&words[0]), Some(c1), "first quartic draw");
    assert_eq!(word_as_ext(&words[1]), Some(c2), "second quartic draw");
    let got_q = (0..NBITS).fold(0u64, |acc, k| {
        acc | (u64::from(words[2 + k][0] == FE::one()) << k)
    });
    assert_eq!(got_q, q, "the bounded draw");
    let got: Vec<u8> = outs
        .iter()
        .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
        .flat_map(|x| (x.canonical() as u32).to_le_bytes())
        .collect();
    assert_eq!(got[..40], wide[..], "the 40-byte binding state");
    assert!(got[40..].iter().all(|&x| x == 0), "padding lanes");
}

/// A lean program whose only compressions are BLAKE2b ones turns a select
/// with one unread output into a one-output select (`Instr::Mux`), the rule
/// the pieces' fold applies (`lean_selects` counts B3L or B2L rows). Without
/// it a level built whole has no `LEAN_MUX` rows while the verifier's fold of
/// the same level has them, the next level's programs differ, and the
/// published file's last level decodes against the wrong shape.
#[test]
fn a_blake2b_only_lean_program_keeps_one_output_selects() {
    use crate::lfm::builder::LfmBuilder;
    use crate::lfm::edsl;
    use crate::lfm::instr::Instr;
    let mut b = LfmBuilder::new().with_b3_lean(true);
    let felts: Vec<_> = (0..8u64).map(|v| b.felt_const(FE::from(v + 1))).collect();
    let leaf = edsl::blake2b_felts(&mut b, edsl::B2_OUTLEN, None, &felts);
    let bit = b.bit_const(true);
    let (kept, _unread) = b.select(bit, leaf.words[0], leaf.words[1]);
    b.public(kept);
    let source = b.finish();
    assert!(source.instrs.iter().any(|i| matches!(i, Instr::B2l(_))));
    assert!(!source.instrs.iter().any(|i| matches!(i, Instr::B3l(_))));
    assert!(
        source.instrs.iter().any(|i| matches!(i, Instr::Mux { .. })),
        "the select with one unread output stays two-output"
    );
}

/// The B2L chunks filled narrow block by block (`b2l_fill_narrow`, the production path) hold the
/// same cells and byte-table counts as the wide fill (`b2l_fill_wide`), on a chain of blocks cut
/// into several chunks (`B2L_FILL_N` blocks, 600 by default). Each fill prints the process's
/// peak-RSS growth over it and its held narrow bytes; the first fill's growth is its own peak
/// (`B2L_FILL_FIRST=wide` runs the wide fill first).
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn b2l_narrow_fill_matches_the_wide_fill() {
    use crate::lfm::b3l_tables::{B3lHold, HeldTable, b2l_fill_narrow, b2l_fill_wide};
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    let n: usize = std::env::var("B2L_FILL_N")
        .ok()
        .map(|v| v.parse().expect("a block count"))
        .unwrap_or(600);
    let msg: Vec<u8> = (0..n * BLOCK_BYTES)
        .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9) >> 24) as u8)
        .collect();
    let mut b = crate::lfm::builder::LfmBuilder::new();
    let o = emit_hash(&mut b, &msg, crate::lfm::b3l_tables::b2l_outlen() as u8);
    for c in &o.words {
        b.public(*c);
    }
    let program = compile(b.finish());
    let exec = execute(&program, &[]).expect("executes");
    let records = &exec.records.b2l;
    assert_eq!(records.len(), n);
    let max_rss = || {
        let mut u: libc::rusage = unsafe { core::mem::zeroed() };
        // SAFETY: `u` is a valid out-pointer for `getrusage`.
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
        let scale = if cfg!(target_os = "macos") { 1 } else { 1024 };
        u.ru_maxrss as u64 * scale
    };
    let held = |t: &[HeldTable]| -> usize {
        t.iter()
            .map(|h| match h {
                HeldTable::Narrow(p) => p.data().len(),
                _ => panic!("held narrow"),
            })
            .sum()
    };
    let run = |wide: bool| {
        let before = max_rss();
        let t = std::time::Instant::now();
        let out = if wide {
            b2l_fill_wide(&program, records, B3lHold::Narrow)
        } else {
            b2l_fill_narrow(&program, records).expect("every value fits its column")
        };
        println!(
            "B2L fill {} n={n}: peak RSS growth {} bytes · held {} + {} narrow bytes · {:.3}s",
            if wide { "wide" } else { "narrow" },
            max_rss().saturating_sub(before),
            held(&out.0),
            held(&out.1),
            t.elapsed().as_secs_f64()
        );
        out
    };
    let (narrow, wide) = if std::env::var("B2L_FILL_FIRST").as_deref() == Ok("wide") {
        let w = run(true);
        (run(false), w)
    } else {
        let nw = run(false);
        (nw, run(true))
    };
    assert!(narrow.0.len() > 1, "several round chunks");
    for (a, b) in narrow
        .0
        .iter()
        .zip(&wide.0)
        .chain(narrow.1.iter().zip(&wide.1))
    {
        assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
        for c in 0..a.cols() {
            assert!(a.column(c) == b.column(c), "column {c} differs");
        }
    }
    assert_eq!(narrow.0.len(), wide.0.len());
    assert_eq!(narrow.1.len(), wide.1.len());
    assert!(narrow.2.counts == wide.2.counts, "byte-table counts differ");
}

/// The B2L tables in the W-LFM machine: a program hashing 300 bytes through `Instr::B2l` proves
/// and verifies (round, head, byte and `B2L_SPREAD` tables balanced), and one spread
/// multiplicity off by one is refused.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn b2l_tables_prove_and_verify_in_the_machine() {
    use crate::lfm::b3l_tables::HeldTable;
    use crate::lfm::compiler::compile;
    use crate::lfm::hash::HasherKind;
    use crate::lfm::wlfm::{
        WlfmRate, build_wlfm, execute_and_fill, prove_wlfm_filled, test_format, verify_wlfm,
    };
    let _fast = test_format::set(Some(2));
    let msg: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let mut b = crate::lfm::builder::LfmBuilder::new();
    // The head's AIR pins the build's digest length. The first block immediate, the other two
    // in the data-counter mode (one shared counter word).
    let outlen = crate::lfm::b3l_tables::b2l_outlen() as u8;
    let o = emit_hash_with(&mut b, &msg, outlen, |i| i >= 1);
    for c in &o.words {
        b.public(*c);
    }
    let program = compile(b.finish());
    let build = build_wlfm(&program, HasherKind::Poseidon1W16, WlfmRate::Two).expect("builds");
    let hasher = build.artifacts.hasher;
    let filled = execute_and_fill(&program, &[], hasher).expect("fills");
    let proof = prove_wlfm_filled(&build, filled).expect("proves");
    verify_wlfm(&build.artifacts, &proof, &proof.public_words).expect("verifies");

    let mut filled = execute_and_fill(&program, &[], hasher).expect("fills");
    let t = filled.b3l_mut().expect("lean tables");
    let spread = t.spread.as_ref().expect("the spread table");
    let (rows, cols) = (spread.rows(), spread.cols());
    let columns: Vec<Vec<FE>> = (0..cols).map(|c| spread.column(c)).collect();
    let mut data: Vec<FE> = (0..rows)
        .flat_map(|r| columns.iter().map(move |c| c[r]))
        .collect();
    data[3 * cols + spread::M] += FE::one();
    t.spread = Some(HeldTable::Wide(Box::new(
        stark::trace::TraceTable::new_main(data, cols, 1),
    )));
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        prove_wlfm_filled(&build, filled)
            .and_then(|p| verify_wlfm(&build.artifacts, &p, &p.public_words).map(drop))
    }));
    match refused {
        Ok(Ok(())) => panic!("a spread multiplicity off by one is accepted"),
        Ok(Err(e)) => println!("B2L spread tamper refused: {e}"),
        Err(_) => println!("B2L spread tamper refused: the prover panicked"),
    }
}

/// The other digest length than the build's (`b2l_outlen`): its parameter-block IV.
fn off_suite_outlen() -> u8 {
    if crate::lfm::b3l_tables::b2l_outlen() == 40 {
        32
    } else {
        40
    }
}

/// `B2L_HEAD`'s IV constraint enforces the build's digest length alone and the compiled rows
/// carry no length, so an `Instr::B2l` naming the other length would hash one IV in the executor
/// and prove another. The builder refuses to emit one.
#[test]
#[should_panic(expected = "the build's B2L digest length")]
fn an_off_suite_b2l_length_is_refused_at_emission() {
    let mut b = crate::lfm::builder::LfmBuilder::new();
    emit_hash(&mut b, b"abc", off_suite_outlen());
}

/// An `Instr::B2l` whose length is not the build's, put in a compiled program past the builder,
/// is refused by admission (`validate`) and by the executor: the prepared rows are the same at
/// either length, so only these checks tie the instruction to the head's IV.
#[test]
fn an_off_suite_b2l_length_is_refused_by_admission_and_execution() {
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::instr::Instr;
    let mut b = crate::lfm::builder::LfmBuilder::new();
    let o = emit_hash(&mut b, b"abc", crate::lfm::b3l_tables::b2l_outlen() as u8);
    for c in &o.words {
        b.public(*c);
    }
    let mut program = compile(b.finish());
    crate::lfm::validator::validate(&program).expect("admissible at the build's length");
    execute(&program, &[]).expect("executes at the build's length");
    let mut swapped = 0;
    for i in &mut program.instrs {
        if let Instr::B2l(k) = i {
            k.outlen = off_suite_outlen();
            swapped += 1;
        }
    }
    assert_eq!(swapped, 1);
    let off = off_suite_outlen();
    assert!(
        matches!(
            crate::lfm::validator::validate(&program),
            Err(crate::lfm::validator::LfmViolation::B2lOffSuiteLength { outlen }) if outlen == off
        ),
        "admission refuses an off-suite B2L length"
    );
    assert!(
        matches!(
            execute(&program, &[]),
            Err(crate::lfm::executor::LfmExecError::B2lOffSuiteLength(o)) if o == off
        ),
        "the executor refuses an off-suite B2L length"
    );
}

/// Under BLAKE2b-320 a path-to-cap comparison is exact on every `u32` lane: a walked node whose
/// first lane pair `(1, 2^32 − 1)` packs to `p ≡ 0`, the packed value of the cap node's `(0, 0)`,
/// is refused. All ten lanes else agree; the cap node is authenticated against its own root, so
/// only the comparator decides. Every cap mode is checked (the comparison is the same under each).
#[cfg(feature = "blake2b-320")]
#[test]
fn a_320_cap_comparison_is_exact_on_every_lane() {
    use crate::lfm::builder::{Cell, LfmBuilder};
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl::{WrapDigest, WrapHash};
    use crate::lfm::executor::execute;
    use crate::lfm::merkle_cap::{CAP_MUX_OVERRIDE, CapCells, CapMux};
    let lanes =
        |b: &mut LfmBuilder, l: [u64; 4]| -> Cell { b.digest_const(l.map(FE::from)).as_cell() };
    for mode in [CapMux::Plain, CapMux::Packed, CapMux::Indexed] {
        CAP_MUX_OVERRIDE.with(|m| m.set(Some(mode)));
        for (lo, hi, agree) in [(0u64, 0u64, true), (1, 0xFFFF_FFFF, false)] {
            let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
            let n0 = WrapDigest::from_cells(&[
                lanes(&mut b, [0, 0, 5, 6]),
                lanes(&mut b, [7, 8, 9, 10]),
                lanes(&mut b, [11, 12, 0, 0]),
            ]);
            let n1 = WrapDigest::from_cells(&[
                lanes(&mut b, [21, 22, 23, 24]),
                lanes(&mut b, [25, 26, 27, 28]),
                lanes(&mut b, [29, 30, 0, 0]),
            ]);
            let root = crate::lfm::edsl::wrap_merkle_tree_root(&mut b, &[n0, n1]);
            let root_lanes: Vec<_> = root.iter().map(|w| b.unpack(*w)).collect();
            let cap = CapCells::authenticate(&mut b, &[n0, n1], &root_lanes);
            let leaf = WrapDigest::from_cells(&[
                lanes(&mut b, [lo, hi, 5, 6]),
                lanes(&mut b, [7, 8, 9, 10]),
                lanes(&mut b, [11, 12, 0, 0]),
            ]);
            let zero = b.felt_const(FE::from(0u64));
            let bit = b.bit_dec(zero, 1);
            cap.verify_path(&mut b, leaf, &bit, &[]);
            let program = compile(b.finish());
            let ran = execute(&program, &[]);
            assert_eq!(
                ran.is_ok(),
                agree,
                "{mode:?}: lanes ({lo}, {hi:#x}) against the cap node's (0, 0)"
            );
        }
    }
    CAP_MUX_OVERRIDE.with(|m| m.set(None));
}

/// `edsl::blake2b_bytes` hashes the declared `len_bytes` bytes alone: a final partial `u32` lane
/// with nonzero unused high bytes gives the digest of the clean lane (the `blake2` crate's over
/// the byte prefix), at each of the three partial residues.
#[test]
fn b2l_bytes_ignores_a_final_lanes_unused_bytes() {
    use crate::lfm::builder::LfmBuilder;
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl;
    use crate::lfm::executor::execute;
    let outlen = edsl::B2_OUTLEN;
    for len in [41usize, 130, 203] {
        let msg: Vec<u8> = (0..len as u32).map(|i| (i * 17 + 3) as u8).collect();
        let digest_of = |dirty: bool| -> Vec<u8> {
            let mut b = LfmBuilder::new();
            let n = msg.len().div_ceil(4);
            let stream: Vec<_> = (0..n)
                .map(|k| {
                    let mut w = [0u8; 4];
                    let c = &msg[4 * k..(4 * k + 4).min(msg.len())];
                    w[..c.len()].copy_from_slice(c);
                    if dirty && c.len() < 4 {
                        for x in &mut w[c.len()..] {
                            *x = 0xA5;
                        }
                    }
                    b.felt_const(FE::from(u64::from(u32::from_le_bytes(w))))
                })
                .collect();
            let o = edsl::blake2b_bytes(&mut b, outlen, &stream, len, false);
            for c in o.words.iter().chain(o.tail.iter()) {
                b.public(*c);
            }
            let program = compile(b.finish());
            crate::lfm::validator::validate(&program).expect("admissible");
            let exec = execute(&program, &[]).expect("executes");
            let mut d: Vec<u8> = o
                .words
                .iter()
                .chain(o.tail.iter())
                .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
                .flat_map(|x| (x.canonical() as u32).to_le_bytes())
                .collect();
            if outlen == 40 {
                let tail = d[64..72].to_vec();
                d.truncate(32);
                d.extend_from_slice(&tail);
            } else {
                d.truncate(32);
            }
            d
        };
        let want = reference(&msg, usize::from(outlen));
        assert_eq!(digest_of(false), want, "clean, {len} bytes");
        assert_eq!(digest_of(true), want, "dirty final lane, {len} bytes");
    }
}

/// A chain of `n` BLAKE2b blocks at an `outlen`-byte digest, compiled and executed: the program
/// and its B2L records.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
pub(super) fn b2l_chain(
    n: usize,
    outlen: u8,
    seed: u32,
) -> (crate::lfm::compiler::LfmProgram, Vec<B2lValues>) {
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    let msg: Vec<u8> = (0..n * BLOCK_BYTES)
        .map(|i| ((i as u32 ^ seed).wrapping_mul(0x9E37_79B9) >> 24) as u8)
        .collect();
    let mut b = crate::lfm::builder::LfmBuilder::new();
    // Every other block in the data-counter mode: the fills and the card see both.
    let o = emit_hash_with(&mut b, &msg, outlen, |i| i % 2 == 1);
    for c in &o.words {
        b.public(*c);
    }
    let program = compile(b.finish());
    let mut exec = execute(&program, &[]).expect("executes");
    let records = core::mem::take(&mut exec.records.b2l);
    assert_eq!(records.len(), n);
    (program, records)
}

/// The fills' counts without a heap allocation a row are the reference's, on a few hundred
/// compressions at the build's digest length (32 or 40 bytes): the spread counts from the words
/// ([`count_compression_spread`]) equal every round row filled and read back through the AIR's
/// wiring, and the compiled byte-table sends (`XorSends`) count each head and round row as the
/// interactions' own evaluation does.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn b2l_counts_without_allocating_are_the_references() {
    use crate::lfm::b3l_tables::{XorSends, count_xor_sends};
    use crate::lfm::blake3_lean::TableHist;
    // One digest length per build (`LfmBuilder::b2_compress` refuses the other).
    for (outlen, n) in [(32u8, 300usize), (40, 257)]
        .into_iter()
        .filter(|&(l, _)| usize::from(l) == crate::lfm::b3l_tables::b2l_outlen())
    {
        let (program, records) = b2l_chain(n, outlen, u32::from(outlen));
        let g = &program.groups.b2l;
        let prep = |k: usize| &g.data[k * g.width..(k + 1) * g.width];
        let (mut fast, mut slow) = (SpreadHist::default(), SpreadHist::default());
        for (k, r) in records.iter().enumerate() {
            count_compression_spread(prep(k), r, &mut fast);
            count_compression_spread_rows(prep(k), r, &mut slow);
        }
        assert!(
            fast.counts == slow.counts,
            "{outlen}-byte digest: the spread counts differ"
        );
        assert!(
            slow.counts[1].iter().sum::<u64>() > 0,
            "the residuals are counted"
        );
        let (head_sends, round_sends) = (
            XorSends::of(head_interactions()),
            XorSends::of(round_interactions()),
        );
        let xor = |v: Vec<BusInteraction>| -> Vec<BusInteraction> {
            v.into_iter().filter(|i| i.bus_id == XOR_BUS).collect()
        };
        let (head_ref, round_ref) = (xor(head_interactions()), xor(round_interactions()));
        assert!(
            round_ref.is_empty(),
            "the 461-column round sends nothing to the byte table"
        );
        let (mut fast, mut slow) = (TableHist::default(), TableHist::default());
        let mut head = vec![FE::zero(); head::NUM_COLUMNS];
        let mut rounds = vec![FE::zero(); ROUNDS * round::NUM_COLUMNS];
        for (k, r) in records.iter().enumerate() {
            head.fill(FE::zero());
            fill_compression(&mut head, &mut rounds, prep(k), r);
            head_sends.count(&head, &mut fast);
            count_xor_sends(&head_ref, &head, &mut slow);
            for row in rounds.chunks(round::NUM_COLUMNS) {
                round_sends.count(row, &mut fast);
                count_xor_sends(&round_ref, row, &mut slow);
            }
        }
        assert!(
            fast.counts == slow.counts,
            "{outlen}-byte digest: the byte counts differ"
        );
        assert!(
            slow.counts.iter().flatten().sum::<u64>() >= (192 * n) as u64,
            "every head's byte sends are counted"
        );
    }
}

/// The card's B2L records (`b2l_fill_records`: the round chunks and `B2L_SPREAD` held as the
/// compressions' round records) read on the host as the narrow path's columns, chunk by chunk,
/// with the same byte-table counts and the same spread table, at a 32- and a 40-byte digest.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn b2l_records_read_as_the_narrow_fill() {
    use crate::lfm::b3l_tables::{B3lHold, b2l_fill_narrow, b2l_fill_records, b2l_spread_table};
    // One digest length per build (`LfmBuilder::b2_compress` refuses the other).
    for (outlen, n) in [(32u8, 600usize), (40, 377)]
        .into_iter()
        .filter(|&(l, _)| usize::from(l) == crate::lfm::b3l_tables::b2l_outlen())
    {
        let (program, records) = b2l_chain(n, outlen, 7 + u32::from(outlen));
        let (rounds, heads, hist) =
            b2l_fill_narrow(&program, &records).expect("every value fits its column");
        let (c_rounds, c_heads, c_hist, c_spread) =
            b2l_fill_records(&program, &records).expect("the records path takes it");
        assert!(rounds.len() > 1, "several round chunks");
        assert_eq!(rounds.len(), c_rounds.len());
        assert_eq!(heads.len(), c_heads.len());
        for (i, (a, b)) in rounds.iter().zip(&c_rounds).enumerate() {
            assert!(b.is_records(), "round chunk {i} held as records");
            assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
            for c in 0..a.cols() {
                assert!(a.column(c) == b.column(c), "{outlen}: chunk {i} column {c}");
            }
        }
        for (a, b) in heads.iter().zip(&c_heads) {
            for c in 0..a.cols() {
                assert!(a.column(c) == b.column(c), "{outlen}: head column {c}");
            }
        }
        assert!(hist.counts == c_hist.counts, "{outlen}: the byte counts");
        let spread = b2l_spread_table(&program, &records, B3lHold::Narrow);
        assert!(c_spread.is_records());
        assert_eq!(
            (spread.rows(), spread.cols()),
            (c_spread.rows(), c_spread.cols())
        );
        for c in 0..spread.cols() {
            assert!(
                spread.column(c) == c_spread.column(c),
                "{outlen}: spread column {c}"
            );
        }
    }
}

/// [`plane`]'s shift and mask is the digit-by-digit definition on every bit pattern class.
#[test]
fn plane_is_the_digit_fold() {
    let fold = |x: u32, odd: u32| {
        (0..16).fold(0u64, |acc, i| {
            acc | (u64::from((x >> (2 * i + odd)) & 1) << (2 * i))
        })
    };
    let mut x = 0x1234_5678u32;
    for _ in 0..10_000 {
        x = x.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15);
        for v in [x, !x, x & 0xFF, x | 0x8000_0001, 0, u32::MAX] {
            for odd in 0..2 {
                assert_eq!(plane(v, odd), fold(v, odd), "{v:#x} odd {odd}");
            }
        }
    }
}
