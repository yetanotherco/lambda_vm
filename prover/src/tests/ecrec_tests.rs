//! Tests for the ECREC table: every constraint holds on generated traces (computed
//! rows, bailed rows, padding), and isolated negative checks, one per check the
//! table carries: the parity of R's root, the scalar relations, the bounds, the
//! `xA ≠ xB` witness, the zero key on a bail, the scalar bits off a computed row,
//! and the two ways a computed row finishes without a chord (a zero hash, equal
//! chain points).

use crate::tables::ecrec::{EcrecConstraints, EcrecOperation, NUM_CONSTRAINTS, cols};
use crate::tables::types::{FE, GoldilocksExtension, GoldilocksField};
use ecsm::{N_BYTES, P_BYTES, compute_ecrec_witness};
use math::field::element::FieldElement;
use stark::constraints::builder::{ConstraintSet, ProverEvalFolder};
use stark::frame::Frame;
use stark::table::TableView;
use stark::traits::TransitionEvaluationContext;

fn hex32(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
    }
    out
}

/// A signature `r ‖ s`, its hash, the parity of R's y, and its key's x and y, all
/// big-endian.
type Vector = ([u8; 64], [u8; 32], u8, [u8; 32], [u8; 32]);

/// Two fixed signatures and their keys.
fn vectors() -> Vec<Vector> {
    let v = |r: &str, s: &str, z: &str, par: u8, qx: &str, qy: &str| {
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&hex32(r));
        sig[32..].copy_from_slice(&hex32(s));
        (sig, hex32(z), par, hex32(qx), hex32(qy))
    };
    vec![
        v(
            "3284bae4a1b693dfbe8ac67400e4891f3b53681c5159a315561051f3d2c57139",
            "97d4b2f2f728a54ed562a12237f6b11d32d626e7fcc24c3470b0729e095bd057",
            "c0ffee0011223344556677889900aabbccddeeff00112233445566778899aabb",
            0,
            "8733750fdf82edb525a2c9f9d201ad1b26e163b8093f3c8f6eb83377d157edb2",
            "ce023840e38085bfcf2b27bd66be6a877f0ec281b073ca0f9ab31cfc0733b62a",
        ),
        v(
            "7962d45b38e8bcf82fa8efa8432a01f20c9a53e24c7d3f11df197cb8e70926da",
            "ecec6811812f04794c1f92be72948f95a6cda7874445a39db40aab31c835f2cd",
            "0000000000000000000000000000000000000000000000000000000000000042",
            1,
            "76d2fdf1302d1fa9556f4df94ec84cefba6d482e54f47c6c2a238c1baa560f0e",
            "b754ac7e7a3e09c44184cb451a4f5fb557f32053eb015dffebb655b5cfd54d8a",
        ),
    ]
}

fn op(sig: &[u8; 64], msg: &[u8; 32], parity: u8) -> EcrecOperation {
    EcrecOperation {
        timestamp: 444,
        addr_out: 0x1000,
        addr_sig: 0x2000,
        addr_msg: 0x3000,
        witness: compute_ecrec_witness(sig, msg, parity),
        pending: None,
        words: false,
    }
}

fn eval(main: Vec<FE>) -> Vec<FE> {
    let n = EcrecConstraints.meta().len();
    let frame = Frame::<GoldilocksField, GoldilocksExtension>::new(vec![TableView::new(
        vec![main],
        vec![vec![]],
    )]);
    let no_e: Vec<FieldElement<GoldilocksExtension>> = vec![];
    let offset_e = FieldElement::<GoldilocksExtension>::zero();
    let ctx =
        TransitionEvaluationContext::new_prover(frame.as_row_frame(), &no_e, &no_e, &offset_e);
    let mut base = vec![FE::zero(); n];
    let mut ext = vec![FieldElement::<GoldilocksExtension>::zero(); n];
    let mut folder = ProverEvalFolder::new(&ctx, &mut base, &mut ext);
    EcrecConstraints.eval(&mut folder);
    base
}

/// Row `row` of the table of `ops`, as values.
fn row_of(ops: &[EcrecOperation], row: usize) -> Vec<FE> {
    let trace = crate::tables::ecrec::generate_ecrec_trace(ops);
    (0..cols::NUM_COLUMNS)
        .map(|c| *trace.main_table.get(row, c))
        .collect()
}

fn failing(main: Vec<FE>) -> Vec<usize> {
    let v = eval(main);
    (0..v.len()).filter(|&i| v[i] != FE::zero()).collect()
}

/// A computed row of the first vector.
fn honest() -> Vec<FE> {
    let (sig, msg, par, ..) = vectors()[0];
    row_of(&[op(&sig, &msg, par)], 0)
}

fn set_bytes(main: &mut [FE], col: usize, bytes: &[u8]) {
    for (i, &b) in bytes.iter().enumerate() {
        main[col + i] = FE::from(b as u64);
    }
}

/// 981 → 1110: the zero hash and equal chain points are computed rows (`Z0`'s
/// gate, the key `Q = B` under `Z0`, `A = B` under `DBL`: 1 + 64 + 64).
/// 1110 → 1151: the two proven "no key" answers (`NQR` a bit, `xA = xB` and the
/// eight word carries of `yA + yB = p` under `INF`: 1 + 32 + 8).
/// 1151 → 1153: `INF` a bit, and only on a computed row without `Z0`.
/// 1153 → 1154: `NQR·(1 − MU + OK)`, so the status is 0, 1 or 2 and a padding
/// row holds `NQR = 0`.
/// 1154 → 1155: `IS_BIT(Z0)`, so the chain weights `OK − Z0` and
/// `OK − Z0 − INF` are 0 or 1 by the row itself.
#[test]
fn constraint_count() {
    assert_eq!(EcrecConstraints.meta().len(), NUM_CONSTRAINTS);
    assert_eq!(NUM_CONSTRAINTS, 1155);
}

/// Every constraint holds on a table of computed rows, bailed rows and padding,
/// and the computed rows' keys are the vectors'.
#[test]
fn constraints_hold_on_generated_trace() {
    let mut ops = Vec::new();
    for (sig, msg, par, qx, qy) in vectors() {
        let o = op(&sig, &msg, par);
        assert!(o.witness.ok);
        let (mut x, mut y) = (o.witness.x_q, o.witness.y_q);
        x.reverse();
        y.reverse();
        assert_eq!((x, y), (qx, qy), "the witness's key is the vector's");
        ops.push(o);
        // The other parity: a different R and key, still a computed row.
        ops.push(op(&sig, &msg, par ^ 1));
    }
    // Computed rows that do not finish with a chord: a hash of zero and of N
    // (`Z0`), equal chain points (`DBL`).
    let (sig, msg, par, ..) = vectors()[0];
    let mut n_be = N_BYTES;
    n_be.reverse();
    for m in [[0u8; 32], n_be] {
        let o = op(&sig, &m, par);
        assert!(o.witness.ok && o.witness.z0);
        ops.push(o);
    }
    let (same, same_msg, same_par) = degenerate(true);
    let o = op(&same, &same_msg, same_par);
    assert!(o.witness.ok && o.witness.dbl);
    ops.push(o);
    // Proven "no key" rows: opposite chain points (`INF`), an r that is no
    // curve x (`NQR`).
    let (opp, opp_msg, opp_par) = degenerate(false);
    let o = op(&opp, &opp_msg, opp_par);
    assert!(o.witness.ok && o.witness.inf);
    ops.push(o);
    let o = op(&no_x_sig(), &msg, par);
    assert!(o.witness.nqr && !o.witness.ok);
    ops.push(o);
    // Bailed rows: r = 0, s = N.
    let mut zero_r = sig;
    zero_r[..32].fill(0);
    let mut n_s = sig;
    n_s[32..].copy_from_slice(&n_be);
    for (s, m, p) in [(zero_r, msg, par), (n_s, msg, par)] {
        let o = op(&s, &m, p);
        assert!(!o.witness.ok && !o.witness.nqr);
        ops.push(o);
    }
    let trace = crate::tables::ecrec::generate_ecrec_trace(&ops);
    assert!(
        trace.num_rows() > ops.len(),
        "the table has padding rows too"
    );
    for row in 0..trace.num_rows() {
        let main: Vec<FE> = (0..cols::NUM_COLUMNS)
            .map(|c| *trace.main_table.get(row, c))
            .collect();
        let bad = failing(main);
        assert!(bad.is_empty(), "row {row}: constraints {bad:?}");
    }
}

/// ★ The bail contract: status 1 is "not computed", never "invalid". A row
/// may bail on a valid signature (the vectors' first, a computed row when
/// honest): every constraint holds, and the row writes status 1 with a zero
/// key. The guest then recovers the key in software (`ethrex-crypto`'s
/// `recover_key`, which on the host is exactly that path; its known-answer
/// tests give the signer's address).
#[test]
fn a_row_may_bail_on_a_valid_signature() {
    let (sig, msg, par, ..) = vectors()[0];
    assert!(
        op(&sig, &msg, par).witness.ok,
        "an honest row computes the key"
    );
    let le = |be: &[u8]| -> [u8; 32] {
        let mut v: [u8; 32] = be.try_into().expect("32 bytes");
        v.reverse();
        v
    };
    let mut bail = op(&sig, &msg, par);
    bail.witness = ecsm::EcrecWitness::unresolved(le(&sig[..32]), le(&sig[32..]), le(&msg), par);
    let main = row_of(&[bail], 0);
    assert_eq!(failing(main.clone()), Vec::<usize>::new());
    assert_eq!(main[cols::MU], FE::one());
    assert_eq!(main[cols::OK], FE::zero());
    assert_eq!(
        main[cols::NQR] + main[cols::INF],
        FE::zero(),
        "status MU - OK = 1"
    );
    for c in (cols::XQ..cols::XQ + 32).chain(cols::YQ..cols::YQ + 32) {
        assert_eq!(main[c], FE::zero(), "key byte {c}");
    }
}

/// The other root of R: no `H` makes `yR[0] = 2·H + PAR` hold for the opposite
/// parity, so R's sign is pinned by the x13 value.
#[test]
fn the_other_root_of_r_is_refused() {
    let base = honest();
    let par = base[cols::PAR];
    for h in 0..256u64 {
        let mut main = base.clone();
        main[cols::H] = FE::from(h);
        // Flip the parity bit the row claims; yR stays.
        main[cols::PAR] = FE::one() - par;
        assert!(failing(main).contains(&843), "H = {h}");
    }
    // The honest row's parity constraint holds.
    assert_eq!(eval(base)[843], FE::zero());
}

/// A wrong inverse, a wrong scalar bit of u1 or u2: the relation's carries no longer
/// close (some constraint of that relation fires).
#[test]
fn wrong_scalars_are_refused() {
    let base = honest();
    let mut w = base.clone();
    w[cols::W] += FE::one();
    assert!(failing(w).iter().any(|&i| (517..582).contains(&i)), "w");
    for (bits, range) in [(cols::U1, 582..647), (cols::U2, 647..712)] {
        let mut m = base.clone();
        m[bits + 9] = FE::one() - m[bits + 9];
        assert!(
            failing(m).iter().any(|i| range.contains(i)),
            "bits at {bits}"
        );
    }
}

/// `r ≥ N` on a computed row: the bound's overflow constraint fires.
#[test]
fn r_at_or_above_n_is_refused() {
    let mut main = honest();
    set_bytes(&mut main, cols::R, &N_BYTES);
    let bad = failing(main);
    // RLtN is the first bound: indices 844..852.
    assert!(bad.contains(&851), "{bad:?}");
}

/// `yR` and the key's coordinates must be below p: `p` itself is refused.
#[test]
fn coordinates_at_p_are_refused() {
    for (col, overflow) in [
        (cols::YR, 851 + 32),
        (cols::XQ, 851 + 56),
        (cols::YQ, 851 + 64),
    ] {
        let mut main = honest();
        set_bytes(&mut main, col, &P_BYTES);
        assert!(failing(main).contains(&overflow), "column {col}");
    }
}

/// `xA = xB` on a computed row (the chord undefined): no DINV satisfies the
/// non-degeneracy constraint.
#[test]
fn equal_chain_x_is_refused() {
    let mut main = honest();
    for i in 0..32 {
        main[cols::XB + i] = main[cols::XA + i];
    }
    for c in 0..8 {
        main[cols::DINV + c] = FE::from(12345u64 + c as u64);
    }
    assert!(failing(main).contains(&916));
}

/// A bail must write a zero key: OK = 0 with a key byte set fires.
#[test]
fn a_bail_writes_a_zero_key() {
    let (sig, msg, par, ..) = vectors()[0];
    let mut zero_r = sig;
    zero_r[..32].fill(0);
    let mut main = row_of(&[op(&zero_r, &msg, par)], 0);
    assert!(failing(main.clone()).is_empty(), "the honest bail holds");
    assert_eq!(main[cols::OK], FE::zero());
    main[cols::XQ + 5] = FE::from(7u64);
    assert!(failing(main).contains(&(917 + 5)));
}

/// Scalar bits on a row that computed nothing would fire phantom `Bit` receives.
#[test]
fn scalar_bits_off_a_computed_row_are_refused() {
    let (sig, msg, par, ..) = vectors()[0];
    let mut zero_r = sig;
    zero_r[..32].fill(0);
    let mut main = row_of(&[op(&zero_r, &msg, par)], 0);
    main[cols::U2 + 3] = FE::one();
    assert!(failing(main).contains(&516));
    // And OK on a padding row (MU = 0).
    let mut pad = vec![FE::zero(); cols::NUM_COLUMNS];
    pad[cols::OK] = FE::one();
    assert!(failing(pad).contains(&3));
}

/// The BITWISE lookups the builder counts for ECREC rows are exactly the ones the
/// table sends: every `AreBytes`, `IsHalfword` and `Zero` interaction evaluated on
/// every row (computed, bailed, padding), as a multiset.
#[test]
fn the_counted_lookups_are_the_tables_sends() {
    use crate::tables::bitwise::{BitwiseOperation, BitwiseOperationType};
    use crate::tables::types::BusId;
    use std::collections::HashMap;

    let mut ops: Vec<EcrecOperation> = vectors()
        .iter()
        .flat_map(|(sig, msg, par, ..)| [op(sig, msg, *par), op(sig, msg, par ^ 1)])
        .collect();
    let (sig, msg, par, ..) = vectors()[1];
    let mut zero_r = sig;
    zero_r[..32].fill(0);
    ops.push(op(&zero_r, &msg, par));
    // A zero hash (`Z0`: u1's lookup returns 1) and equal chain points.
    ops.push(op(&sig, &[0u8; 32], par));
    let (same, same_msg, same_par) = degenerate(true);
    ops.push(op(&same, &same_msg, same_par));
    assert!(ops[ops.len() - 2].witness.z0 && ops[ops.len() - 1].witness.dbl);
    // The two "no key" rows: the curve relations' checks at `OK + NQR`.
    let (opp, opp_msg, opp_par) = degenerate(false);
    ops.push(op(&opp, &opp_msg, opp_par));
    ops.push(op(&no_x_sig(), &msg, par));
    assert!(ops[ops.len() - 2].witness.inf && ops[ops.len() - 1].witness.nqr);
    let trace = crate::tables::ecrec::generate_ecrec_trace(&ops);
    let mut sent: HashMap<BitwiseOperation, u64> = HashMap::new();
    for row in 0..trace.num_rows() {
        let get = |c: usize| *trace.main_table.get(row, c);
        for bi in crate::tables::ecrec::bus_interactions() {
            let kind = match bi.bus_id {
                id if id == BusId::AreBytes as u64 => 0,
                id if id == BusId::IsHalfword as u64 => 1,
                id if id == BusId::Zero as u64 => 2,
                _ => continue,
            };
            let m = bi.multiplicity.evaluate_with(get).canonical();
            if m == 0 {
                continue;
            }
            assert_eq!(m, 1);
            let vals: Vec<u64> = bi
                .values
                .iter()
                .flat_map(|v| v.combine_from(get))
                .map(|f| f.canonical())
                .collect();
            let lookup = match kind {
                0 => {
                    assert_eq!(vals[1], 0);
                    BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, vals[0] as u8, 0)
                }
                1 => {
                    assert!(vals[0] < 1 << 16, "a halfword: {}", vals[0]);
                    BitwiseOperation::halfword(
                        BitwiseOperationType::IsHalf,
                        (vals[0] & 0xFF) as u8,
                        (vals[0] >> 8) as u8,
                    )
                }
                _ => {
                    assert_eq!(vals[1], u64::from(vals[0] == 0), "the table's answer");
                    BitwiseOperation::zero(vals[0] as u32)
                }
            };
            *sent.entry(lookup).or_default() += 1;
        }
    }
    let mut counted: HashMap<BitwiseOperation, u64> = HashMap::new();
    for l in crate::tables::trace_builder::collect_bitwise_from_ecrec(&ops) {
        *counted.entry(l).or_default() += 1;
    }
    assert!(!sent.is_empty());
    assert_eq!(sent, counted);
}

/// The swapped-chains forgery the block test refuses on the bus alone: its ECREC row
/// satisfies every ECREC constraint, and its chains' and addition's ECDAS rows every
/// ECDAS constraint — so the second chain's key is the only thing left to refuse it.
#[test]
fn the_swapped_chains_forgery_satisfies_every_constraint() {
    use crate::tables::ecdas::{EcdasConstraints, EcdasOperation, generate_ecdas_trace};
    let (sig, msg, par, ..) = vectors()[0];
    let mut forged = op(&sig, &msg, par);
    assert_eq!(
        forged.witness.r,
        crate::tables::trace_builder::FORGED_ECREC_R
    );
    let honest_key = (forged.witness.x_q, forged.witness.y_q);
    crate::tables::trace_builder::swap_ecrec_chains(&mut forged.witness);
    assert_ne!((forged.witness.x_q, forged.witness.y_q), honest_key);
    let row = row_of(std::slice::from_ref(&forged), 0);
    assert!(failing(row).is_empty(), "the forged ECREC row holds");

    let w = &forged.witness;
    let steps: Vec<EcdasOperation> = w
        .chain1
        .iter()
        .chain(&w.chain2)
        .chain(w.add.as_ref())
        .map(|step| EcdasOperation {
            timestamp: 444,
            step: step.clone(),
        })
        .collect();
    let trace = generate_ecdas_trace(&steps);
    let n = EcdasConstraints.meta().len();
    for r in 0..trace.num_rows() {
        let main: Vec<FE> = (0..crate::tables::ecdas::cols::NUM_COLUMNS)
            .map(|c| *trace.main_table.get(r, c))
            .collect();
        let frame = Frame::<GoldilocksField, GoldilocksExtension>::new(vec![TableView::new(
            vec![main],
            vec![vec![]],
        )]);
        let no_e: Vec<FieldElement<GoldilocksExtension>> = vec![];
        let offset_e = FieldElement::<GoldilocksExtension>::zero();
        let ctx =
            TransitionEvaluationContext::new_prover(frame.as_row_frame(), &no_e, &no_e, &offset_e);
        let mut base = vec![FE::zero(); n];
        let mut ext = vec![FieldElement::<GoldilocksExtension>::zero(); n];
        let mut folder = ProverEvalFolder::new(&ctx, &mut base, &mut ext);
        EcdasConstraints.eval(&mut folder);
        assert!(base.iter().all(|v| *v == FE::zero()), "ECDAS row {r}");
    }
}

/// The table's generator constants are G.
#[test]
fn the_generator_constants_are_g() {
    let (gx, gy) = ecsm::generator_le();
    let (sig, msg, par, ..) = vectors()[0];
    let w = op(&sig, &msg, par).witness;
    let first = &w.chain1[0];
    assert_eq!(
        (first.x_g, first.y_g),
        (gx, gy),
        "the first chain runs on G"
    );
    assert_eq!(
        crate::tables::ecrec::generator_le(),
        (gx, gy),
        "the table's seed and drain constants are G"
    );
}

// =============================================================================
// The `< N` bounds on s, u1 and u2 and the `< p` bounds on xA and xB: each is the
// only constraint refusing a row that is otherwise consistent (the relation's
// quotient and carries recomputed for the out-of-range value). Without u1 < N or
// u2 < N a prover takes the true scalar 2 (r = −z/2, or s = 2r), claims 2 + N, and
// the chain's last addition becomes G + G through ECDAS's chord branch, where λ
// is free; without s < N the signature (r, s + N), which Ethereum refuses,
// recovers the same key.
// =============================================================================

use crate::tables::ecrec::{Bound, CARRY_OFFSET_MODN};

/// Index of `bound`'s closing-carry constraint: the bounds are emitted in
/// `Bound::ALL` order from index 844, eight constraints each (seven carry bits,
/// then the carry out).
fn closing(bound: Bound) -> usize {
    let k = Bound::ALL
        .iter()
        .position(|b| std::mem::discriminant(b) == std::mem::discriminant(&bound))
        .expect("a bound");
    844 + 8 * k + 7
}

fn add_le(a: &[u8], b: &[u8], len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut carry = 0u16;
    for (i, o) in out.iter_mut().enumerate() {
        let s = *a.get(i).unwrap_or(&0) as u16 + *b.get(i).unwrap_or(&0) as u16 + carry;
        *o = s as u8;
        carry = s >> 8;
    }
    assert_eq!(carry, 0, "add overflow");
    out
}

fn sub_le(a: &[u8], b: &[u8], len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut borrow = 0i16;
    for (i, o) in out.iter_mut().enumerate() {
        let d = *a.get(i).unwrap_or(&0) as i16 - *b.get(i).unwrap_or(&0) as i16 - borrow;
        borrow = i16::from(d < 0);
        *o = d.rem_euclid(256) as u8;
    }
    assert_eq!(borrow, 0, "sub underflow");
    out
}

fn ge_le(a: &[u8], b: &[u8]) -> bool {
    let n = a.len().max(b.len());
    for i in (0..n).rev() {
        let (x, y) = (*a.get(i).unwrap_or(&0), *b.get(i).unwrap_or(&0));
        if x != y {
            return x > y;
        }
    }
    true
}

/// Big-endian of a little-endian 32-byte value.
fn be(le: &[u8]) -> [u8; 32] {
    std::array::from_fn(|i| le[31 - i])
}

/// `(2·x) mod N` for `x < N`, little-endian.
fn double_mod_n(x: &[u8; 32]) -> [u8; 32] {
    let d = add_le(x, x, 33);
    let r = if ge_le(&d, &N_BYTES) {
        sub_le(&d, &N_BYTES, 33)
    } else {
        d
    };
    r[..32].try_into().unwrap()
}

/// `N − x` for `0 < x < N`.
fn neg_mod_n(x: &[u8; 32]) -> [u8; 32] {
    sub_le(&N_BYTES, x, 32).try_into().unwrap()
}

/// Carries of `Σ_i S_i 256^i = 0` with `S_i = Σ a_j b_{i−j} − Σ q_j m_{i−j} + sign·c_i`.
fn carries(a: &[u8], b: &[u8], q: &[u8], m: &[u8], c: &[u8], sign: i128) -> [i64; 64] {
    let g = |v: &[u8], j: usize| *v.get(j).unwrap_or(&0) as i128;
    let mut out = [0i64; 64];
    let mut prev = 0i128;
    for (i, o) in out.iter_mut().enumerate() {
        let mut s = 0i128;
        for j in 0..=i {
            s += g(a, j) * g(b, i - j) - g(q, j) * g(m, i - j);
        }
        s += sign * g(c, i);
        let t = prev + s;
        assert_eq!(t.rem_euclid(256), 0, "relation does not hold at limb {i}");
        prev = t / 256;
        *o = prev as i64;
    }
    assert_eq!(out[63], 0, "relation does not close");
    out
}

fn fe_i64(c: i64) -> FE {
    if c >= 0 {
        FE::from(c as u64)
    } else {
        FE::zero() - FE::from((-c) as u64)
    }
}

/// A computed row of `sig`, `msg`, `parity` and its witness.
fn computed(sig: &[u8; 64], msg: &[u8; 32], parity: u8) -> (Vec<FE>, ecsm::EcrecWitness) {
    let o = op(sig, msg, parity);
    assert!(o.witness.ok, "the honest witness computes the key");
    let w = o.witness.clone();
    (row_of(&[o], 0), w)
}

fn set_bits(main: &mut [FE], col: usize, bytes: &[u8]) {
    for b in 0..256 {
        main[col + b] = FE::from(((bytes[b / 8] >> (b % 8)) & 1) as u64);
    }
}

fn set_carries(main: &mut [FE], col: usize, c: &[i64; 64]) {
    for (i, &v) in c.iter().enumerate() {
        if i < 63 {
            assert!(
                (0..1 << 16).contains(&(v + CARRY_OFFSET_MODN)),
                "carry {i} = {v} outside the IsHalfword window: the bus would refuse first"
            );
        }
        main[col + i] = fe_i64(v);
    }
}

fn set_halfwords(main: &mut [FE], col: usize, bytes: &[u8]) {
    for j in 0..16 {
        main[col + j] = FE::from(bytes[2 * j] as u64 + ((bytes[2 * j + 1] as u64) << 8));
    }
}

/// `r` and `s` of the first vector, big-endian.
fn r_s() -> ([u8; 32], [u8; 32]) {
    let (sig, ..) = vectors()[0];
    (sig[..32].try_into().unwrap(), sig[32..].try_into().unwrap())
}

fn sig_of(r_be: &[u8; 32], s_be: &[u8; 32]) -> [u8; 64] {
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(r_be);
    sig[32..].copy_from_slice(s_be);
    sig
}

fn two() -> [u8; 32] {
    let mut two = [0u8; 32];
    two[0] = 2;
    two
}

const Z: &str = "c0ffee0011223344556677889900aabbccddeeff00112233445566778899aabb";

/// `u1' = u1 + N` with `u1 = 2` (`z = −2r mod N`), `qz' = qz + 1`: the u1 relation
/// still closes, every bit is a bit, every carry is in its window; only U1LtN's
/// closing carry refuses the row.
#[test]
fn u1_plus_n_is_refused_only_by_its_bound() {
    let (r_be, s_be) = r_s();
    let z_le = neg_mod_n(&double_mod_n(&be(&r_be)));
    let (mut main, w) = computed(&sig_of(&r_be, &s_be), &be(&z_le), 0);
    assert_eq!(w.u1, two(), "u1 = 2");
    assert!(failing(main.clone()).is_empty(), "the honest row holds");

    let u1p = add_le(&w.u1, &N_BYTES, 32);
    let qzp = add_le(&w.qz, &[1], 32);
    let cz = carries(&w.z, &w.w, &qzp, &N_BYTES, &u1p, 1);
    set_bits(&mut main, cols::U1, &u1p);
    set_bytes(&mut main, cols::QZ, &qzp);
    set_carries(&mut main, cols::CZ, &cz);
    // The best sub witness the prover has: (u1' − N) mod 2^256 = 2.
    set_halfwords(&mut main, cols::U1_SUB_N, &two());
    main[cols::LEN1] = FE::from(255u64);
    assert_eq!(failing(main), vec![closing(Bound::U1LtN)]);
}

/// `u2' = u2 + N` with `u2 = 2` (`s = 2r mod N`), `qu' = qu − 1`: only U2LtN refuses.
#[test]
fn u2_plus_n_is_refused_only_by_its_bound() {
    let (r_be, _) = r_s();
    let s_le = double_mod_n(&be(&r_be));
    let (mut main, w) = computed(&sig_of(&r_be, &be(&s_le)), &hex32(Z), 0);
    assert_eq!(w.u2, two(), "u2 = 2");
    assert!(failing(main.clone()).is_empty(), "the honest row holds");

    let u2p = add_le(&w.u2, &N_BYTES, 32);
    let qup = sub_le(&w.qu, &[1], 32);
    let cu = carries(&w.s, &w.w, &qup, &N_BYTES, &u2p, -1);
    set_bits(&mut main, cols::U2, &u2p);
    set_bytes(&mut main, cols::QU, &qup);
    set_carries(&mut main, cols::CU, &cu);
    set_halfwords(&mut main, cols::U2_SUB_N, &two());
    main[cols::LEN2] = FE::from(255u64);
    assert_eq!(failing(main), vec![closing(Bound::U2LtN)]);
}

/// `s' = s + N` with `s = 5` (Ethereum refuses `s ≥ N`; the same key would come
/// out: `u2` unchanged, `qu' = qu + w`): only SLtN refuses.
#[test]
fn s_plus_n_is_refused_only_by_its_bound() {
    let (r_be, _) = r_s();
    let mut s_le = [0u8; 32];
    s_le[0] = 5;
    let (mut main, w) = computed(&sig_of(&r_be, &be(&s_le)), &hex32(Z), 0);
    assert!(failing(main.clone()).is_empty(), "the honest row holds");

    let sp = add_le(&w.s, &N_BYTES, 32);
    let qup = add_le(&w.qu, &w.w, 32);
    let cu = carries(&sp, &w.w, &qup, &N_BYTES, &w.u2, -1);
    set_bytes(&mut main, cols::S, &sp);
    set_bytes(&mut main, cols::QU, &qup);
    set_carries(&mut main, cols::CU, &cu);
    set_halfwords(&mut main, cols::S_SUB_N, &s_le);
    assert_eq!(failing(main), vec![closing(Bound::SLtN)]);
}

/// `xA` or `xB` set to `p` (a non-canonical 0), the `xA ≠ xB` inverse re-solved:
/// only that coordinate's bound refuses.
#[test]
fn a_chain_x_at_p_is_refused_only_by_its_bound() {
    let (sig, msg, par, ..) = vectors()[0];
    for (col, sub_col, bound) in [
        (cols::XA, cols::XA_SUB_P, Bound::XaLtP),
        (cols::XB, cols::XB_SUB_P, Bound::XbLtP),
    ] {
        let (mut main, _) = computed(&sig, &msg, par);
        set_bytes(&mut main, col, &P_BYTES);
        set_halfwords(&mut main, sub_col, &[0u8; 32]);
        let word = |m: &[FE], base: usize, c: usize| -> i64 {
            (0..4)
                .map(|k| (m[base + 4 * c + k].canonical() as i64) << (8 * k))
                .sum()
        };
        for c in 0..8 {
            main[cols::DINV + c] = FE::zero();
        }
        let c = (0..8)
            .find(|&c| word(&main, cols::XB, c) != word(&main, cols::XA, c))
            .expect("a nonzero word difference");
        let d = word(&main, cols::XB, c) - word(&main, cols::XA, c);
        main[cols::DINV + c] = fe_i64(d).inv().unwrap();
        assert_eq!(failing(main), vec![closing(bound)], "{bound:?}");
    }
}

// =============================================================================
// The `r < N` and `yR < p` bounds, each the only constraint refusing an
// otherwise consistent row. Without `r < N` a prover reads the signature's `r`
// as `r + N` (a different curve x when it is below p) and recovers the key of a
// different R; without `yR < p` a prover who requests the parity of a point
// with a tiny y claims `y + p` (32 bytes, the requested parity) instead of the
// root `p − y`, and recovers the key of −R.
// =============================================================================

use crate::tables::ecdas::{CARRY_OFFSET_X2, CARRY_OFFSET_YG};

/// Little-endian bytes of a big-endian hex string of `len` bytes.
fn le_hex(s: &str, len: usize) -> Vec<u8> {
    let s = format!("{s:0>width$}", width = 2 * len);
    let mut out: Vec<u8> = (0..len)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    out.reverse();
    out
}

/// `(v − m) mod 2^256`: the bound's sub witness the prover has for `v`.
fn wrap_sub(v: &[u8], m: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut borrow = 0i16;
    for (i, o) in out.iter_mut().enumerate() {
        let d = v[i] as i16 - m[i] as i16 - borrow;
        borrow = i16::from(d < 0);
        *o = d.rem_euclid(256) as u8;
    }
    out
}

/// Carries of the `yR` relation `yR² + p² − x2·r − q1·p − 7 = 0`.
fn yr_carries(yr: &[u8], x2: &[u8], r: &[u8], q1: &[u8]) -> [i64; 64] {
    let g = |v: &[u8], j: usize| *v.get(j).unwrap_or(&0) as i128;
    let mut out = [0i64; 64];
    let mut prev = 0i128;
    for (i, o) in out.iter_mut().enumerate() {
        let mut s = if i == 0 { -7 } else { 0 };
        for j in 0..=i {
            s += g(yr, j) * g(yr, i - j) + g(&P_BYTES, j) * g(&P_BYTES, i - j)
                - g(x2, j) * g(r, i - j)
                - g(q1, j) * g(&P_BYTES, i - j);
        }
        let t = prev + s;
        assert_eq!(t.rem_euclid(256), 0, "the yR relation fails at limb {i}");
        prev = t / 256;
        *o = prev as i64;
    }
    assert_eq!(out[63], 0, "the yR relation does not close");
    out
}

/// `c` into the carry columns at `col`, each inside its `IS_HALF` window at
/// `offset` (else the bus, not the bound, would refuse the row).
fn set_carries_at(main: &mut [FE], col: usize, c: &[i64; 64], offset: i64) {
    for (i, &v) in c.iter().enumerate() {
        if i < 63 {
            assert!(
                (0..1 << 16).contains(&(v + offset)),
                "carry {i} = {v} outside its IsHalfword window"
            );
        }
        main[col + i] = fe_i64(v);
    }
}

/// `r' = r + N` with `r = 2`: `N + 2` is below p and is itself a curve x, so
/// every relation is recomputed for it (`qw' = qw + w`, `w`, `u1`, `u2`
/// unchanged; `x2`, `q0`, `yR` (even root), `q1`, `H` of the point at x = N + 2),
/// every byte is a byte and every carry is in its window; only RLtN's closing
/// carry refuses the row. The point's values were computed off line (x = N + 2,
/// `x2 = x² mod p`, `q0 = (x² − x2)/p`, `yR² ≡ x³ + 7`, `q1 = (yR² + p² − x2·x −
/// 7)/p`); the carries below check that each relation closes.
#[test]
fn r_plus_n_is_refused_only_by_its_bound() {
    let (_, s_be) = r_s();
    let (mut main, w) = computed(&sig_of(&be(&two()), &s_be), &hex32(Z), 0);
    assert!(failing(main.clone()).is_empty(), "the honest row holds");

    let rp = add_le(&w.r, &N_BYTES, 32);
    let x2 = le_hex(
        "9d671cd581c69bc5e697f5e1d12ab7da62c24080e2e3decc0cab03cab713cd61",
        32,
    );
    let q0 = le_hex(
        "fffffffffffffffffffffffffffffffd755db9cd5e9140777fa4bd1aa06c8658",
        32,
    );
    let yr = le_hex(
        "c94e559d14883e68cfda34341568bf1127153254788dd974c6af9bb9cd962a5c",
        32,
    );
    let q1 = le_hex(
        "100e4fd9370d1894561df11e85f8d4db46a77bf7f4838ca829fcb0f28cbdfbf69",
        33,
    );
    assert_eq!(yr[0] % 2, 0, "the even root, the row's parity");
    assert!(q1[32] <= 1, "q1's top byte is a bit");

    let qwp = add_le(&w.qw, &w.w, 32);
    set_bytes(&mut main, cols::R, &rp);
    set_bytes(&mut main, cols::QW, &qwp);
    set_carries(
        &mut main,
        cols::CW,
        &carries(&rp, &w.w, &qwp, &N_BYTES, &[1], -1),
    );
    set_bytes(&mut main, cols::X2, &x2);
    set_bytes(&mut main, cols::Q0, &q0);
    set_carries_at(
        &mut main,
        cols::C0,
        &carries(&rp, &rp, &q0, &P_BYTES, &x2, -1),
        CARRY_OFFSET_X2,
    );
    set_bytes(&mut main, cols::YR, &yr);
    set_bytes(&mut main, cols::Q1, &q1);
    set_carries_at(
        &mut main,
        cols::C1,
        &yr_carries(&yr, &x2, &rp, &q1),
        CARRY_OFFSET_YG,
    );
    main[cols::H] = FE::from((yr[0] / 2) as u64);
    set_halfwords(&mut main, cols::YR_SUB_P, &wrap_sub(&yr, &P_BYTES));
    // The best sub witness the prover has: (r' − N) mod 2^256 = 2.
    set_halfwords(&mut main, cols::R_SUB_N, &wrap_sub(&rp, &N_BYTES));
    assert_eq!(failing(main), vec![closing(Bound::RLtN)]);
}

/// The tiny-y wrong root: R = (r, 1) is on the curve (`r³ + 7 ≡ 1`, r found off
/// line, below N). Requesting the even root, the honest `yR` is `p − 1`; the
/// forgery claims `p + 1` (even, 32 bytes, the same square mod p), with
/// `q1' = q1 + 4` (`(p + y)² − (p − y)² = 4yp`) and the carries recomputed. Every
/// other constraint holds; only YrLtP's closing carry refuses the row. Its
/// chain would compute `u2·(r, 1)`, the key of −R.
#[test]
fn a_tiny_y_root_plus_p_is_refused_only_by_its_bound() {
    let r_be: [u8; 32] = be(&le_hex(
        "146d3b65add9f54ccca28533c88e2cbc63f7443e1658783ab41f8ef97c2a10b5",
        32,
    ));
    let (_, s_be) = r_s();
    let (mut main, w) = computed(&sig_of(&r_be, &s_be), &hex32(Z), 0);
    assert!(failing(main.clone()).is_empty(), "the honest row holds");
    assert_eq!(
        w.y_r.to_vec(),
        sub_le(&P_BYTES, &[1], 32),
        "the honest even root is p − 1"
    );

    let yrp = add_le(&P_BYTES, &[1], 32);
    let q1p = add_le(&w.q1, &[4], 33);
    assert!(q1p[32] <= 1, "q1's top byte is a bit");
    set_bytes(&mut main, cols::YR, &yrp);
    set_bytes(&mut main, cols::Q1, &q1p);
    set_carries_at(
        &mut main,
        cols::C1,
        &yr_carries(&yrp, &w.x2, &w.r, &q1p),
        CARRY_OFFSET_YG,
    );
    main[cols::H] = FE::from((yrp[0] / 2) as u64);
    // The best sub witness the prover has: (yR' − p) mod 2^256 = 1.
    set_halfwords(&mut main, cols::YR_SUB_P, &wrap_sub(&yrp, &P_BYTES));
    assert_eq!(failing(main), vec![closing(Bound::YrLtP)]);
}

// =============================================================================
// Computed rows that do not finish with a chord. Under `Z0` (`u1 = 0`, a hash
// of zero or N) the key is the second chain's point, and neither the first
// chain nor the finishing row is sent; under `DBL` (`A = B`) the finishing
// row doubles `A`. Each forgery below is refused by the one check named.
// =============================================================================

use crate::tables::types::BusId;
use stark::lookup::{BusInteraction, Multiplicity};

/// Constraint indices of the zero-hash and equal-points checks (the index map
/// in `tables::ecrec`).
const INVERSE: usize = 916;
const Z0_GATE: usize = 981;
/// `Z0·(xQ_i − xB_i)` at `KEY_IS_B + i`, `Z0·(yQ_i − yB_i)` at `KEY_IS_B + 32 + i`.
const KEY_IS_B: usize = 982;
/// `DBL·(xA_i − xB_i)` at `A_IS_B + i`, `DBL·(yA_i − yB_i)` at `A_IS_B + 32 + i`.
const A_IS_B: usize = 1046;

/// 32 little-endian bytes of a value below 2^256.
fn le32(v: &num_bigint::BigUint) -> [u8; 32] {
    let mut out = [0u8; 32];
    let b = v.to_bytes_le();
    out[..b.len()].copy_from_slice(&b);
    out
}

/// A signature whose two chain points are equal (`same`) or opposite: R = t·G
/// with t = 0x1337, s = 0x51, and z = −s·t or s·t (mod N), so that
/// `u1·G = −z/r·G` is `±u2·R = ±s·t/r·G`. `r ‖ s` and `z` big-endian, and R's
/// parity.
fn degenerate(same: bool) -> ([u8; 64], [u8; 32], u8) {
    use num_bigint::BigUint;
    let n = BigUint::from_bytes_le(&N_BYTES);
    let (t, s) = (BigUint::from(0x1337u32), BigUint::from(0x51u32));
    let (gx, gy) = ecsm::generator_le();
    let (_, rx, ry) = ecsm::ecdas_chain(&le32(&t), &gx, &gy).expect("t·G");
    assert!(BigUint::from_bytes_le(&rx) < n, "R.x is below N");
    let st = (&s * &t) % &n;
    let z = if same { &n - &st } else { st };
    (sig_of(&be(&rx), &be(&le32(&s))), be(&le32(&z)), ry[0] & 1)
}

/// The ECDAS constraints on one row's values.
fn eval_ecdas(main: Vec<FE>) -> Vec<FE> {
    use crate::tables::ecdas::EcdasConstraints;
    let n = EcdasConstraints.meta().len();
    let frame = Frame::<GoldilocksField, GoldilocksExtension>::new(vec![TableView::new(
        vec![main],
        vec![vec![]],
    )]);
    let no_e: Vec<FieldElement<GoldilocksExtension>> = vec![];
    let offset_e = FieldElement::<GoldilocksExtension>::zero();
    let ctx =
        TransitionEvaluationContext::new_prover(frame.as_row_frame(), &no_e, &no_e, &offset_e);
    let mut base = vec![FE::zero(); n];
    let mut ext = vec![FieldElement::<GoldilocksExtension>::zero(); n];
    let mut folder = ProverEvalFolder::new(&ctx, &mut base, &mut ext);
    EcdasConstraints.eval(&mut folder);
    base
}

/// The ECDAS rows of `o`'s witness, at their keys: the first chain at `T`, the
/// second at `T + 1`, the finishing row at `T + 2`.
fn ecdas_trace_of(
    o: &EcrecOperation,
) -> stark::trace::TraceTable<GoldilocksField, GoldilocksExtension> {
    let mut w = o.witness.clone();
    let steps = crate::tables::ecrec::take_ecdas_ops(&mut w, o.timestamp);
    crate::tables::ecdas::generate_ecdas_trace(&steps)
}

/// The messages left unanswered on the `Ecdas` and `Bit` buses by one ECREC
/// row (sending `ecrec_ix`) and the ECDAS rows of its witness: each message
/// with its net count (sends minus receives), the zeros dropped.
fn unanswered(ecrec_ix: &[BusInteraction], o: &EcrecOperation) -> Vec<(u64, Vec<u64>, FE)> {
    unanswered_by(
        ecrec_ix,
        &row_of(std::slice::from_ref(o), 0),
        &ecdas_trace_of(o),
    )
}

/// [`unanswered`] for the ECREC row `ecrec_row` and the ECDAS rows of `trace`.
fn unanswered_by(
    ecrec_ix: &[BusInteraction],
    ecrec_row: &[FE],
    trace: &stark::trace::TraceTable<GoldilocksField, GoldilocksExtension>,
) -> Vec<(u64, Vec<u64>, FE)> {
    use std::collections::HashMap;
    let mut net: HashMap<(u64, Vec<u64>), FE> = HashMap::new();
    let mut add = |ix: &[BusInteraction], row: &dyn Fn(usize) -> FE| {
        for bi in ix {
            if bi.bus_id != BusId::Ecdas as u64 && bi.bus_id != BusId::Bit as u64 {
                continue;
            }
            let m = bi.multiplicity.evaluate_with(row);
            if m == FE::zero() {
                continue;
            }
            let vals: Vec<u64> = bi
                .values
                .iter()
                .flat_map(|v| v.combine_from(row))
                .map(|f| f.canonical())
                .collect();
            let e = net.entry((bi.bus_id, vals)).or_insert(FE::zero());
            *e = if bi.is_sender { *e + m } else { *e - m };
        }
    };
    add(ecrec_ix, &|c| ecrec_row[c]);
    let ecdas_ix = crate::tables::ecdas::bus_interactions();
    for r in 0..trace.num_rows() {
        add(&ecdas_ix, &|c| *trace.main_table.get(r, c));
    }
    net.into_iter()
        .filter(|(_, m)| *m != FE::zero())
        .map(|((bus, vals), m)| (bus, vals, m))
        .collect()
}

/// The `Zero` lookup of `u1`'s bytes on a row: the value it sends and the
/// table's answer it claims (the third `Zero` send: r, s, u1, u2).
fn u1_zero_lookup(main: &[FE]) -> (u64, u64) {
    let zero: Vec<BusInteraction> = crate::tables::ecrec::bus_interactions()
        .into_iter()
        .filter(|bi| bi.bus_id == BusId::Zero as u64)
        .collect();
    assert_eq!(zero.len(), 4);
    let vals: Vec<u64> = zero[2]
        .values
        .iter()
        .flat_map(|v| v.combine_from(|c| main[c]))
        .map(|f| f.canonical())
        .collect();
    (vals[0], vals[1])
}

/// `bytes` and their `(v − p) mod 2^256` witness into a coordinate's columns.
fn set_coord(main: &mut [FE], col: usize, sub_col: usize, bytes: &[u8; 32]) {
    set_bytes(main, col, bytes);
    set_halfwords(main, sub_col, &wrap_sub(bytes, &P_BYTES));
}

/// ★ A hash of zero or of N and equal chain points are computed rows: the key
/// is the call's reference answer, every ECREC constraint holds, the inverse
/// witness is zero, and every ECDAS row of the witness holds. Under `Z0` there
/// is no first chain and no finishing row and the key is `B`; under `DBL` the
/// finishing row doubles (`op = 0`).
#[test]
fn zero_hashes_and_equal_points_are_computed_rows() {
    let (sig, _, par, ..) = vectors()[0];
    let mut n_be = N_BYTES;
    n_be.reverse();
    let (same, same_msg, same_par) = degenerate(true);
    for (s, m, p, z0) in [
        (sig, [0u8; 32], par, true),
        (sig, n_be, par, true),
        (sig, [0u8; 32], par ^ 1, true),
        (same, same_msg, same_par, false),
    ] {
        let o = op(&s, &m, p);
        let w = &o.witness;
        assert!(w.ok && w.z0 == z0 && w.dbl != z0, "z0 {z0}");
        assert_eq!(ecsm::ecrecover(&s, &m, p), Some((be(&w.x_q), be(&w.y_q))));
        let main = row_of(std::slice::from_ref(&o), 0);
        assert_eq!(failing(main.clone()), Vec::<usize>::new(), "z0 {z0}");
        assert_eq!(
            (main[cols::Z0], main[cols::DBL]),
            (FE::from(z0 as u64), FE::from(!z0 as u64))
        );
        assert!((0..8).all(|c| main[cols::DINV + c] == FE::zero()));
        if z0 {
            assert!(w.chain1.is_empty() && w.add.is_none());
            assert_eq!((w.x_q, w.y_q), (w.x_b, w.y_b));
        } else {
            let add = w.add.as_ref().expect("the finishing row");
            assert_eq!((add.op, add.next_op, add.round), (0, 0, 0));
            assert_eq!((w.x_a, w.y_a), (w.x_b, w.y_b));
        }
        let trace = ecdas_trace_of(&o);
        for r in 0..trace.num_rows() {
            let row: Vec<FE> = (0..crate::tables::ecdas::cols::NUM_COLUMNS)
                .map(|c| *trace.main_table.get(r, c))
                .collect();
            assert!(
                eval_ecdas(row).iter().all(|v| *v == FE::zero()),
                "ECDAS row {r}"
            );
        }
    }
}

/// ★ The chain messages balance: for a chord, a zero hash, equal points and
/// opposite points (no finishing row), the ECREC row and its witness's ECDAS
/// rows leave no message unanswered on the `Ecdas` and `Bit` buses. With the
/// first chain's messages and the finishing row's (request and answer alike) at
/// `OK` instead of `OK − Z0` (`OK − Z0 − INF`), the zero-hash row leaves its
/// seed, its top bit and the finishing request unanswered, and waits for two
/// answers nobody sends: both the request and its answer must move.
#[test]
fn every_chain_message_is_answered() {
    let ix = crate::tables::ecrec::bus_interactions();
    let (sig, msg, par, ..) = vectors()[0];
    let (same, same_msg, same_par) = degenerate(true);
    let (opp, opp_msg, opp_par) = degenerate(false);
    for (s, m, p, what) in [
        (sig, msg, par, "a chord"),
        (sig, [0u8; 32], par, "a zero hash"),
        (same, same_msg, same_par, "equal points"),
        (opp, opp_msg, opp_par, "opposite points"),
    ] {
        let o = op(&s, &m, p);
        assert!(o.witness.ok);
        assert_eq!(unanswered(&ix, &o), vec![], "{what}");
    }
    let at_ok: Vec<BusInteraction> = ix
        .iter()
        .cloned()
        .map(|mut bi| {
            if chain_or_finish(&bi.multiplicity) {
                bi.multiplicity = Multiplicity::Column(cols::OK);
            }
            bi
        })
        .collect();
    assert_eq!(
        ix.iter()
            .filter(|bi| bi.multiplicity == Multiplicity::Diff(cols::OK, cols::Z0))
            .count(),
        3,
        "the first chain's bit, seed and answer"
    );
    assert_eq!(
        ix.iter().filter(|bi| bi.multiplicity == finish()).count(),
        2,
        "the finishing row's request and answer"
    );
    let left = unanswered(&at_ok, &op(&sig, &[0u8; 32], par));
    assert_eq!(left.len(), 5, "{left:?}");
    assert!(
        unanswered(&at_ok, &op(&sig, &msg, par)).is_empty(),
        "a chord row: the same"
    );
}

/// `Z0` claimed on a nonzero hash, with the key set to `B` and no inverse: every
/// ECREC constraint holds. `u1`'s `Zero` lookup then sends `(Σ u1 ≠ 0, 1)`, which
/// is no row of the table (it answers 1 only for 0): the lookup refuses it.
#[test]
fn z0_claimed_on_a_nonzero_hash_is_refused_by_the_lookup() {
    let (sig, msg, par, ..) = vectors()[0];
    let (mut main, w) = computed(&sig, &msg, par);
    assert!(!w.z0);
    main[cols::Z0] = FE::one();
    for c in 0..8 {
        main[cols::DINV + c] = FE::zero();
    }
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &w.x_b);
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &w.y_b);
    assert_ne!((w.x_q, w.y_q), (w.x_b, w.y_b), "a different key");
    assert_eq!(failing(main.clone()), Vec::<usize>::new());
    let (value, answer) = u1_zero_lookup(&main);
    assert!(value != 0 && answer == 1, "({value}, {answer})");
}

/// ★ `Z0 = 2` on a computed row (a nonzero hash and its chord), with the key
/// set to `B` and the inverse witness negated (`Σ d·DINV = OK − Z0 − DBL − INF
/// = −1`): every other constraint holds, and the weight `OK − Z0` of the first
/// chain and `OK − Z0 − INF` of the finishing request are −1, so the row would
/// take back the messages its chain sends. Only `IS_BIT(Z0)` refuses the row,
/// in ECREC and in ECREC_W; before it, only the `Zero` lookup (`u1`'s sum with
/// the answer 2, no row of that table) did.
#[test]
fn a_z0_of_two_is_refused_only_by_its_bit() {
    let (sig, msg, par, ..) = vectors()[0];
    let (mut main, w) = computed(&sig, &msg, par);
    assert!(w.ok && !w.z0, "a computed row on a nonzero hash");
    main[cols::Z0] = FE::from(2u64);
    for c in 0..8 {
        main[cols::DINV + c] = -main[cols::DINV + c];
    }
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &w.x_b);
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &w.y_b);
    assert_eq!(failing(main.clone()), vec![Z0_BIT]);
    let sent = crate::tables::ecrec::bus_interactions()
        .iter()
        .filter(|bi| chain_or_finish(&bi.multiplicity))
        .map(|bi| bi.multiplicity.evaluate_with(|c| main[c]))
        .collect::<Vec<FE>>();
    assert_eq!(sent, vec![-FE::one(); 5], "the chain's weights");
    let (value, answer) = u1_zero_lookup(&main);
    assert!(value != 0 && answer == 2, "({value}, {answer})");
    let mut word = main;
    word.push(FE::zero());
    assert_eq!(word.len(), crate::tables::ecrec_w::cols::NUM_COLUMNS);
    assert_eq!(word_failing(word), vec![Z0_BIT], "ECREC_W");
}

/// `Z0` denied on a zero hash: the row then needs a chord, so `xA` is given a
/// value other than `xB` with its inverse; every ECREC constraint holds. The
/// `Zero` lookup sends `(0, 0)`, no row of the table: the lookup refuses it.
#[test]
fn z0_denied_on_a_zero_hash_is_refused_by_the_lookup() {
    let (sig, _, par, ..) = vectors()[0];
    let (mut main, w) = computed(&sig, &[0u8; 32], par);
    assert!(w.z0);
    main[cols::Z0] = FE::zero();
    let (gx, _) = ecsm::generator_le();
    set_coord(&mut main, cols::XA, cols::XA_SUB_P, &gx);
    let word = |b: &[u8; 32], c: usize| -> i64 {
        i64::from(u32::from_le_bytes(b[4 * c..4 * c + 4].try_into().unwrap()))
    };
    let c = (0..8)
        .find(|&c| word(&w.x_b, c) != word(&gx, c))
        .expect("xB ≠ G.x");
    main[cols::DINV + c] = fe_i64(word(&w.x_b, c) - word(&gx, c)).inv().unwrap();
    assert_eq!(failing(main.clone()), Vec::<usize>::new());
    assert_eq!(u1_zero_lookup(&main), (0, 0));
}

/// Under `Z0`, each byte of the key changed (to another value below p, its
/// bound's witness recomputed): only that byte's `Z0·(Q − B)` refuses the row.
/// Without them the key of a zero-hash call would be the prover's choice.
#[test]
fn the_key_under_z0_is_refused_only_by_q_equals_b() {
    let (sig, _, par, ..) = vectors()[0];
    let (base, w) = computed(&sig, &[0u8; 32], par);
    assert!(w.z0);
    for (col, sub, first, honest) in [
        (cols::XQ, cols::XQ_SUB_P, KEY_IS_B, w.x_q),
        (cols::YQ, cols::YQ_SUB_P, KEY_IS_B + 32, w.y_q),
    ] {
        for i in 0..32 {
            let mut v = honest;
            v[i] = v[i].wrapping_add(1);
            if ge_le(&v, &P_BYTES) {
                v[i] = honest[i].wrapping_sub(1);
            }
            assert!(!ge_le(&v, &P_BYTES), "below p");
            let mut main = base.clone();
            set_coord(&mut main, col, sub, &v);
            assert_eq!(failing(main), vec![first + i], "byte {i} of column {col}");
        }
    }
}

/// `DBL` claimed on a chord row (`xA ≠ xB`), with no inverse and the key set to
/// `2·A`, the doubling row's answer: only the `DBL·(A − B)` constraints of the
/// bytes where `A` and `B` differ refuse the row.
#[test]
fn dbl_on_a_chord_row_is_refused_only_by_a_equals_b() {
    let (sig, msg, par, ..) = vectors()[0];
    let (mut main, w) = computed(&sig, &msg, par);
    main[cols::DBL] = FE::one();
    for c in 0..8 {
        main[cols::DINV + c] = FE::zero();
    }
    let (_, qx, qy) = ecsm::ecdas_chain(&two(), &w.x_a, &w.y_a).expect("2·A");
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &qx);
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &qy);
    let want: Vec<usize> = (0..32)
        .filter(|&i| w.x_a[i] != w.x_b[i])
        .map(|i| A_IS_B + i)
        .chain(
            (0..32)
                .filter(|&i| w.y_a[i] != w.y_b[i])
                .map(|i| A_IS_B + 32 + i),
        )
        .collect();
    assert!(!want.is_empty());
    assert_eq!(failing(main), want);
}

/// ★ The opposite-points forgery: a signature whose chain points are opposite
/// (`u1·G = −u2·R`) has no key, and the honest call says so. A prover who runs
/// the first chain honestly (it ends at `−B = (xB, p − yB)`) and claims `DBL`
/// would finish with the doubling row and write `2·(−B)`, a key for a
/// signature that has none. Every relation is recomputed for the opposite hash
/// (`u1' = −u1`, its quotient and carries, its bits and bound), so every
/// constraint holds but the `DBL·(yA − yB)` of the bytes where `p − yB` and
/// `yB` differ. They alone refuse it (`2·yA` is not `p`).
#[test]
fn dbl_at_opposite_points_is_refused_only_by_the_y_check() {
    use num_bigint::BigUint;
    use num_traits::Zero as _;
    let (same, same_msg, par) = degenerate(true);
    let (opp, opp_msg, opp_par) = degenerate(false);
    assert_eq!((same, par), (opp, opp_par), "one signature, two hashes");
    assert!(
        op(&opp, &opp_msg, par).witness.inf,
        "the honest call: no key"
    );
    let (mut main, w) = computed(&same, &same_msg, par);
    assert!(w.dbl);

    let n = BigUint::from_bytes_le(&N_BYTES);
    let zp = BigUint::from_bytes_be(&opp_msg);
    let u1p = &n - BigUint::from_bytes_le(&w.u1);
    let num = &zp * BigUint::from_bytes_le(&w.w) + &u1p;
    assert!(
        (&num % &n).is_zero(),
        "the u1 relation for the opposite hash"
    );
    let (zp_le, u1p_le, qzp) = (le32(&zp), le32(&u1p), le32(&(&num / &n)));
    set_bytes(&mut main, cols::Z, &zp_le);
    set_bits(&mut main, cols::U1, &u1p_le);
    set_bytes(&mut main, cols::QZ, &qzp);
    set_carries(
        &mut main,
        cols::CZ,
        &carries(&zp_le, &w.w, &qzp, &N_BYTES, &u1p_le, 1),
    );
    set_halfwords(&mut main, cols::U1_SUB_N, &wrap_sub(&u1p_le, &N_BYTES));
    main[cols::LEN1] = FE::from(u1p.bits() - 1);

    let (gx, gy) = ecsm::generator_le();
    let (_, ax, ay) = ecsm::ecdas_chain(&u1p_le, &gx, &gy).expect("u1'·G");
    assert_eq!(ax, w.x_b, "the first chain ends at x = xB");
    assert_eq!(ay.to_vec(), sub_le(&P_BYTES, &w.y_b, 32), "at y = p − yB");
    set_bytes(&mut main, cols::YA, &ay);
    let (_, qx, qy) = ecsm::ecdas_chain(&two(), &ax, &ay).expect("2·(−B)");
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &qx);
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &qy);

    let want: Vec<usize> = (0..32)
        .filter(|&i| ay[i] != w.y_b[i])
        .map(|i| A_IS_B + 32 + i)
        .collect();
    assert!(!want.is_empty());
    assert_eq!(failing(main), want);
}

/// Equal chain points finished as a chord (`DBL` = 0): ECDAS's chord branch
/// leaves λ free at `xA = xB`, so the key would be the prover's. Only the
/// inverse witness refuses it: `Σ d·DINV` is 0 and the row asks for 1. A
/// `DBL` of 2 is refused by the same constraint (it asks for −1).
#[test]
fn a_chord_at_equal_points_is_refused_only_by_the_inverse_witness() {
    let (same, same_msg, par) = degenerate(true);
    let (base, w) = computed(&same, &same_msg, par);
    assert!(w.dbl);
    for dbl in [0u64, 2] {
        let mut main = base.clone();
        main[cols::DBL] = FE::from(dbl);
        for c in 0..8 {
            main[cols::DINV + c] = FE::from(0x1234_5678u64 + c as u64);
        }
        assert_eq!(failing(main), vec![INVERSE], "DBL = {dbl}");
    }
}

/// `Z0` on a row that computed nothing (a bail; a padding row the same): `OK − Z0`
/// would send the first chain's messages and the finishing row's at
/// multiplicity −1, at a timestamp and with values of the prover's choosing.
/// With `xA ≠ xB` (free on such a row) the inverse witness holds; only
/// `Z0·(1 − OK)` refuses the row.
#[test]
fn z0_off_a_computed_row_is_refused_only_by_its_gate() {
    let (sig, msg, par, ..) = vectors()[0];
    let mut zero_r = sig;
    zero_r[..32].fill(0);
    let bail = row_of(&[op(&zero_r, &msg, par)], 0);
    let mut pad = vec![FE::zero(); cols::NUM_COLUMNS];
    pad[cols::TIMESTAMP_0] = FE::from(444u64);
    for (what, base) in [("a bail", bail), ("a padding row", pad)] {
        let mut main = base;
        main[cols::Z0] = FE::one();
        // d_0 = xB − xA = −1, DINV_0 = 1: Σ d·DINV = −1 = OK − Z0 − DBL.
        main[cols::XA] = FE::one();
        main[cols::DINV] = FE::one();
        assert_eq!(failing(main.clone()), vec![Z0_GATE], "{what}");
        let sent = crate::tables::ecrec::bus_interactions()
            .iter()
            .filter(|bi| chain_or_finish(&bi.multiplicity))
            .map(|bi| bi.multiplicity.evaluate_with(|c| main[c]))
            .collect::<Vec<FE>>();
        assert_eq!(sent, vec![-FE::one(); 5], "{what}");
    }
}

// =============================================================================
// The two proven "no key" answers (status 2). Under `INF` (opposite chain
// points) the row proves `xA = xB` and `yA + yB = p` and sends no finishing
// row; under `NQR` (with `OK = 0`) it proves `t² ≡ −(r³ + 7)`. Each forgery
// below is a false answer refused by the one check named.
// =============================================================================

/// `IS_BIT(NQR)`, then `INF·(xA_i − xB_i)` at `X_EQUAL + i`, then the eight
/// carries of `yA + yB = p` at `Y_SUM..Y_SUM + 8`.
const NQR_BIT: usize = 1110;
const X_EQUAL: usize = 1111;
const Y_SUM: usize = 1143;
/// `IS_BIT(INF)` and `INF·(1 − OK + Z0)`.
const INF_BIT: usize = 1151;
const INF_GATE: usize = 1152;
/// `NQR·(1 − MU + OK)`: `NQR` only on a written row that did not compute the
/// key.
const NQR_GATE: usize = 1153;
/// `IS_BIT(Z0)`.
const Z0_BIT: usize = 1154;
/// The X2 and Yr relations' carry constraints (65 each, after W, U1 and U2).
const CURVE_RELATIONS: std::ops::Range<usize> = 712..842;

/// `OK − Z0 − INF`, the finishing row's multiplicity.
fn finish() -> Multiplicity {
    use stark::lookup::LinearTerm;
    let col = |coefficient: i64, column: usize| LinearTerm::Column {
        coefficient,
        column,
    };
    Multiplicity::Linear(vec![
        col(1, cols::OK),
        col(-1, cols::Z0),
        col(-1, cols::INF),
    ])
}

/// The first chain's multiplicity or the finishing row's.
fn chain_or_finish(m: &Multiplicity) -> bool {
    *m == Multiplicity::Diff(cols::OK, cols::Z0) || *m == finish()
}

/// `r = 5` (no curve point's x: `5³ + 7` is no square mod p), `s = 1`.
fn no_x_sig() -> [u8; 64] {
    let mut sig = [0u8; 64];
    sig[31] = 5;
    sig[63] = 1;
    sig
}

/// The status byte the row writes (the memory write's byte 64).
fn status_of(main: &[FE]) -> u64 {
    let ix = crate::tables::ecrec::bus_interactions();
    let writes: Vec<&BusInteraction> = ix
        .iter()
        .filter(|bi| bi.bus_id == BusId::Memw as u64 && bi.values.len() == 16)
        .collect();
    assert_eq!(
        writes.len(),
        9,
        "the key's eight doublewords and the status"
    );
    writes[8].values[3].combine_from(|c| main[c])[0].canonical()
}

/// ★ Opposite chain points and an r that is no curve x are proven rows: every
/// constraint holds, the key is zero and the status 2; under `INF` both chains
/// run and no finishing row is sent, under `NQR` nothing but the two curve
/// relations is set. ECREC_W's `STATUS` is 2 and its constraint holds.
#[test]
fn no_key_rows_hold_and_write_status_2() {
    use crate::tables::ecrec_w::{self, EcrecWordConstraints};
    let (opp, opp_msg, opp_par) = degenerate(false);
    let (msg, par) = (vectors()[0].1, vectors()[0].2);
    for (sig, m, p, what) in [
        (opp, opp_msg, opp_par, "opposite points"),
        (no_x_sig(), msg, par, "no curve x"),
        (no_x_sig(), msg, par ^ 1, "no curve x, the other parity"),
    ] {
        assert_eq!(
            ecsm::ecrec_answer(&sig, &m, p),
            ecsm::EcrecAnswer::NoKey,
            "{what}"
        );
        let o = op(&sig, &m, p);
        let w = &o.witness;
        assert_eq!(w.status(), ecsm::ECREC_STATUS_NO_KEY, "{what}");
        let main = row_of(std::slice::from_ref(&o), 0);
        assert_eq!(failing(main.clone()), Vec::<usize>::new(), "{what}");
        assert_eq!(status_of(&main), 2, "{what}");
        assert!(
            (0..32).all(|i| main[cols::XQ + i] == FE::zero() && main[cols::YQ + i] == FE::zero()),
            "{what}: a zero key"
        );
        let flags = (main[cols::OK], main[cols::INF], main[cols::NQR]);
        if w.nqr {
            assert_eq!(flags, (FE::zero(), FE::zero(), FE::one()), "{what}");
            assert!(w.chain1.is_empty() && w.chain2.is_empty() && w.add.is_none());
        } else {
            assert_eq!(flags, (FE::one(), FE::one(), FE::zero()), "{what}");
            assert!(!w.chain1.is_empty() && !w.chain2.is_empty() && w.add.is_none());
        }
        let t = ecrec_w::generate_ecrec_w_trace(std::slice::from_ref(&o));
        let row: Vec<FE> = (0..ecrec_w::cols::NUM_COLUMNS)
            .map(|c| *t.main_table.get(0, c))
            .collect();
        assert_eq!(row[ecrec_w::cols::STATUS], FE::from(2u64), "{what}");
        assert!(
            eval_with(&EcrecWordConstraints, row)
                .iter()
                .all(|v| *v == FE::zero()),
            "{what}: ECREC_W"
        );
    }
}

/// The values of any constraint set on one row.
fn eval_with<C: ConstraintSet<GoldilocksField, GoldilocksExtension>>(
    set: &C,
    main: Vec<FE>,
) -> Vec<FE> {
    let n = set.meta().len();
    let frame = Frame::<GoldilocksField, GoldilocksExtension>::new(vec![TableView::new(
        vec![main],
        vec![vec![]],
    )]);
    let no_e: Vec<FieldElement<GoldilocksExtension>> = vec![];
    let offset_e = FieldElement::<GoldilocksExtension>::zero();
    let ctx =
        TransitionEvaluationContext::new_prover(frame.as_row_frame(), &no_e, &no_e, &offset_e);
    let mut base = vec![FE::zero(); n];
    let mut ext = vec![FieldElement::<GoldilocksExtension>::zero(); n];
    let mut folder = ProverEvalFolder::new(&ctx, &mut base, &mut ext);
    set.eval(&mut folder);
    base
}

/// `INF` claimed at equal chain points (a valid key, `2·A`), the key zero and no
/// inverse: `xA = xB` holds, so only the carries of `yA + yB = p` refuse it
/// (`2·yA` is not p).
#[test]
fn inf_at_equal_points_is_refused_only_by_the_y_sum() {
    let (same, same_msg, par) = degenerate(true);
    let (mut main, w) = computed(&same, &same_msg, par);
    assert!(w.dbl);
    main[cols::DBL] = FE::zero();
    main[cols::INF] = FE::one();
    for c in 0..8 {
        main[cols::DINV + c] = FE::zero();
    }
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &[0u8; 32]);
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &[0u8; 32]);
    assert_eq!(status_of(&main), 2, "the forged answer: no key");
    let bad = failing(main);
    assert!(
        !bad.is_empty() && bad.iter().all(|i| (Y_SUM..Y_SUM + 8).contains(i)),
        "{bad:?}"
    );
}

/// ★ `INF` claimed for a valid signature whose chain points have `yA + yB = p`
/// but `xA ≠ xB`: B is `−λ·A` for λ the eigenvalue of secp256k1's cube-root
/// endomorphism `(x, y) ↦ (β·x, y)`, so `yB = p − yA` and `xB = β·xA`. With
/// R = t·G and z = s·t/λ (mod N), `u2·R = s·t/r·G = −λ·u1·G`. The row's `y`
/// sum holds, so only `INF·(xA − xB)` refuses this false "no key", at the bytes
/// where xA and xB differ.
#[test]
fn inf_on_a_valid_key_with_mirrored_y_is_refused_only_by_x_equality() {
    use num_bigint::BigUint;
    let n = BigUint::from_bytes_le(&N_BYTES);
    let pp = BigUint::from_bytes_le(&P_BYTES);
    let lambda = BigUint::parse_bytes(
        b"5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72",
        16,
    )
    .unwrap();
    let beta = BigUint::parse_bytes(
        b"7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501ee",
        16,
    )
    .unwrap();
    let (gx, gy) = ecsm::generator_le();
    let (_, lgx, lgy) = ecsm::ecdas_chain(&le32(&lambda), &gx, &gy).expect("λ·G");
    assert_eq!(
        (BigUint::from_bytes_le(&lgx), lgy),
        ((&beta * BigUint::from_bytes_le(&gx)) % &pp, gy),
        "λ·G = (β·Gx, Gy)"
    );
    let (t, s) = (BigUint::from(0x1337u32), BigUint::from(0x51u32));
    let (_, rx, ry) = ecsm::ecdas_chain(&le32(&t), &gx, &gy).expect("t·G");
    let lambda_inv = lambda.modpow(&(&n - BigUint::from(2u8)), &n);
    let z = (&s * &t % &n) * lambda_inv % &n;
    let sig = sig_of(&be(&rx), &be(&le32(&s)));
    let (mut main, w) = computed(&sig, &be(&le32(&z)), ry[0] & 1);
    assert!(w.chord(), "the honest call computes the key");
    assert_ne!(w.x_a, w.x_b);
    assert_eq!(
        BigUint::from_bytes_le(&w.y_a) + BigUint::from_bytes_le(&w.y_b),
        pp,
        "yA + yB = p"
    );
    main[cols::INF] = FE::one();
    for c in 0..8 {
        main[cols::DINV + c] = FE::zero();
    }
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &[0u8; 32]);
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &[0u8; 32]);
    let want: Vec<usize> = (0..32)
        .filter(|&i| w.x_a[i] != w.x_b[i])
        .map(|i| X_EQUAL + i)
        .collect();
    assert!(!want.is_empty());
    assert_eq!(failing(main), want);
}

/// ★ `NQR` claimed for an r that IS a curve x (a valid signature's), with the
/// row's honest curve relations kept (`x2 = r² mod p`, `yR` the root): with the
/// signs of `x2` and of 7 switched, those relations no longer hold, and only the
/// two relations' carry constraints refuse the row. Without the switch they
/// would hold, and this would be a proven "no key" for a valid signature.
#[test]
fn nqr_on_a_curve_x_is_refused_only_by_the_curve_relations() {
    let (sig, msg, par, ..) = vectors()[0];
    let (honest, _) = computed(&sig, &msg, par);
    let mut main = vec![FE::zero(); cols::NUM_COLUMNS];
    for c in [
        cols::TIMESTAMP_0,
        cols::TIMESTAMP_1,
        cols::ADDR_OUT_0,
        cols::ADDR_OUT_1,
        cols::ADDR_SIG_0,
        cols::ADDR_SIG_1,
        cols::ADDR_MSG_0,
        cols::ADDR_MSG_1,
        cols::PAR,
        cols::MU,
    ] {
        main[c] = honest[c];
    }
    for (col, len) in [
        (cols::R, 32),
        (cols::S, 32),
        (cols::Z, 32),
        (cols::YR, 32),
        (cols::X2, 32),
        (cols::Q0, 32),
        (cols::C0, 64),
        (cols::Q1, 33),
        (cols::C1, 64),
    ] {
        main[col..col + len].copy_from_slice(&honest[col..col + len]);
    }
    main[cols::NQR] = FE::one();
    assert_eq!(status_of(&main), 2, "the forged answer: no key");
    let bad = failing(main);
    assert!(
        !bad.is_empty() && bad.iter().all(|i| CURVE_RELATIONS.contains(i)),
        "{bad:?}"
    );
}

/// A key byte set under status 2 (`INF`, or `NQR`): only that byte's
/// `(MU − OK + INF)·Q_i` refuses it (under `INF` the key's bound witness is
/// recomputed).
#[test]
fn a_key_under_no_key_is_refused_only_by_the_zero_key() {
    let (opp, opp_msg, opp_par) = degenerate(false);
    let (msg, par) = (vectors()[0].1, vectors()[0].2);
    for (o, what) in [
        (op(&opp, &opp_msg, opp_par), "INF"),
        (op(&no_x_sig(), &msg, par), "NQR"),
    ] {
        let base = row_of(std::slice::from_ref(&o), 0);
        assert!(failing(base.clone()).is_empty());
        for i in [0usize, 13, 31] {
            let mut main = base.clone();
            let mut key = [0u8; 32];
            key[i] = 1;
            set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &key);
            assert_eq!(failing(main), vec![917 + 32 + i], "{what}, y byte {i}");
        }
    }
}

/// `NQR = 2`, with the two relations solved for that value (the `x2` and `7`
/// terms then weighted by `1 − 2·2 = −3`: `r² + 3·x2 ≡ 0`, `yR² ≡ r·x2 − 21`):
/// every other constraint holds and the status would be 3; only `IS_BIT(NQR)`
/// refuses it, which keeps the status a value the guest knows.
#[test]
fn an_nqr_of_two_is_refused_only_by_its_bit() {
    use num_bigint::BigUint;
    let pp = BigUint::from_bytes_le(&P_BYTES);
    let inv3 = BigUint::from(3u8).modpow(&(&pp - BigUint::from(2u8)), &pp);
    let (sig, x2, yr) = (5u64..)
        .find_map(|x| {
            let r = BigUint::from(x);
            let x2 = (&pp - (&r * &r % &pp) * &inv3 % &pp) % &pp;
            let rhs = (&r * &x2 + &pp * 21u8 - BigUint::from(21u8)) % &pp;
            let t = rhs.modpow(&((&pp + BigUint::from(1u8)) >> 2u32), &pp);
            (&t * &t % &pp == rhs).then(|| {
                let mut sig = [0u8; 64];
                sig[24..32].copy_from_slice(&x.to_be_bytes());
                sig[63] = 1;
                (sig, x2, t)
            })
        })
        .unwrap();
    let r = BigUint::from_bytes_be(&sig[..32]);
    let q0 = (&r * &r + BigUint::from(3u8) * &x2) / &pp;
    assert_eq!(&q0 * &pp, &r * &r + BigUint::from(3u8) * &x2);
    let num = &yr * &yr + &pp * &pp + BigUint::from(21u8) - &r * &x2;
    assert_eq!(&num % &pp, BigUint::from(0u8));
    let q1 = &num / &pp;
    let (r_le, x2_le, yr_le, q0_le) = (le32(&r), le32(&x2), le32(&yr), le32(&q0));
    let mut q1_le = [0u8; 33];
    q1_le[..q1.to_bytes_le().len()].copy_from_slice(&q1.to_bytes_le());
    let (msg, par) = (vectors()[0].1, vectors()[0].2);
    let mut main = row_of(&[op(&no_x_sig(), &msg, par)], 0);
    set_bytes(&mut main, cols::R, &r_le);
    set_bytes(&mut main, cols::X2, &x2_le);
    set_bytes(&mut main, cols::Q0, &q0_le);
    set_carries_at(
        &mut main,
        cols::C0,
        &carries(&r_le, &r_le, &q0_le, &P_BYTES, &x2_le, 3),
        CARRY_OFFSET_X2,
    );
    set_bytes(&mut main, cols::YR, &yr_le);
    set_bytes(&mut main, cols::Q1, &q1_le);
    set_carries_at(
        &mut main,
        cols::C1,
        &yr_carries_with(&yr_le, &x2_le, &r_le, &q1_le, 21),
        CARRY_OFFSET_YG,
    );
    main[cols::NQR] = FE::from(2u64);
    assert_eq!(status_of(&main), 3);
    assert_eq!(failing(main), vec![NQR_BIT]);
}

/// Carries of `yR² + p² − x2·r − q1·p + k = 0` (the `yR` relation with the
/// constant `k` in place of −7).
fn yr_carries_with(yr: &[u8], x2: &[u8], r: &[u8], q1: &[u8], k: i128) -> [i64; 64] {
    let g = |v: &[u8], j: usize| *v.get(j).unwrap_or(&0) as i128;
    let mut out = [0i64; 64];
    let mut prev = 0i128;
    for (i, o) in out.iter_mut().enumerate() {
        let mut s = if i == 0 { k } else { 0 };
        for j in 0..=i {
            s += g(yr, j) * g(yr, i - j) + g(&P_BYTES, j) * g(&P_BYTES, i - j)
                - g(x2, j) * g(r, i - j)
                - g(q1, j) * g(&P_BYTES, i - j);
        }
        let t = prev + s;
        assert_eq!(t.rem_euclid(256), 0, "the yR relation fails at limb {i}");
        prev = t / 256;
        *o = prev as i64;
    }
    assert_eq!(out[63], 0, "the yR relation does not close");
    out
}

/// ★ The finishing row's answer `(Q, B, −1, 0)` at `T + 2` must be received at
/// the request's multiplicity. With only that receive left at `OK` (the request
/// moved), a zero-hash row (no finishing row sent) waits for exactly one answer
/// that nothing sends, so its block could not balance; a chord row is the same
/// either way. With the receive moved too, nothing is left (the honest set).
#[test]
fn the_finishing_answer_moves_with_its_request() {
    let ix = crate::tables::ecrec::bus_interactions();
    let reads_xq = |bi: &BusInteraction| {
        let mut cols_read = Vec::new();
        for v in &bi.values {
            if let stark::lookup::BusValue::Packed { start_column, .. } = v {
                cols_read.push(*start_column);
            }
        }
        cols_read.contains(&cols::XQ)
    };
    let answers: Vec<usize> = (0..ix.len())
        .filter(|&i| !ix[i].is_sender && ix[i].bus_id == BusId::Ecdas as u64 && reads_xq(&ix[i]))
        .collect();
    assert_eq!(
        answers.len(),
        1,
        "one receive of the finishing row's answer"
    );
    let mut at_ok = ix.clone();
    at_ok[answers[0]].multiplicity = Multiplicity::Column(cols::OK);

    let (sig, msg, par, ..) = vectors()[0];
    let zero_hash = op(&sig, &[0u8; 32], par);
    assert!(zero_hash.witness.z0);
    assert_eq!(unanswered(&ix, &zero_hash), vec![], "the honest set");
    let left = unanswered(&at_ok, &zero_hash);
    assert_eq!(left.len(), 1, "{left:?}");
    let (bus, tuple, net) = &left[0];
    assert_eq!(*bus, BusId::Ecdas as u64);
    assert_eq!(*net, -FE::one(), "a receive nothing answers");
    assert_eq!(tuple[1], 444 + 2, "keyed at T + 2");
    assert!(
        unanswered(&at_ok, &op(&sig, &msg, par)).is_empty(),
        "a chord row"
    );
}

/// The `INF`-off-a-computed-row forgery on a row with no key: the honest
/// `r = 5` row (no curve x: `OK = 0`, `NQR = 1`) with `INF = −1`, `DBL = 1`,
/// `A = B` byte for byte and `yA = yB` a vector whose word carries of
/// `yA + yB − p` are `(0, 1, 1, 1, 1, 1, 1, 0)` (byte 0 the field element
/// `0x7fff_ffff_ffff_fe18`, whose double is p's low word; bytes 1..3 zero;
/// words 1..6 `0xffff_ffff`; word 7 `0x7fff_ffff`), and a key of the prover's
/// choice (the first vector's). Its status `MU − OK + NQR + 2·INF` is 0, the
/// zero-key gate `MU − OK + INF` is 0, and the finishing request goes out at
/// `OK − Z0 − INF = 1` with `op = 1 − DBL = 0`. Off a computed row nothing
/// byte-checks `yA`, `yB`. The ECREC_W row (its `STATUS` 0) is returned too.
fn off_row_inf_forgery() -> (Vec<FE>, Vec<FE>) {
    let y = word_vector_doubling_to_p();
    use crate::tables::ecrec_w;
    let (msg, par) = (vectors()[0].1, vectors()[0].2);
    let o = op(&no_x_sig(), &msg, par);
    assert!(o.witness.nqr && !o.witness.ok, "the honest row: no curve x");
    let mut main = row_of(std::slice::from_ref(&o), 0);
    main[cols::INF] = -FE::one();
    main[cols::DBL] = FE::one();
    assert_eq!(main[cols::Z0], FE::zero());
    assert!((0..8).all(|c| main[cols::DINV + c] == FE::zero()));
    assert_eq!(main[cols::XA..cols::XA + 32], main[cols::XB..cols::XB + 32]);
    main[cols::YA..cols::YA + 32].copy_from_slice(&y);
    main[cols::YB..cols::YB + 32].copy_from_slice(&y);
    let (.., qx, qy) = vectors()[0];
    let le = |be: [u8; 32]| -> [u8; 32] { std::array::from_fn(|i| be[31 - i]) };
    set_bytes(&mut main, cols::XQ, &le(qx));
    set_bytes(&mut main, cols::YQ, &le(qy));
    assert_eq!(status_of(&main), 0, "the forged answer: a key");
    let ix = crate::tables::ecrec::bus_interactions();
    let request: Vec<&BusInteraction> = ix
        .iter()
        .filter(|bi| {
            bi.is_sender && bi.bus_id == BusId::Ecdas as u64 && bi.multiplicity == finish()
        })
        .collect();
    assert_eq!(request.len(), 1, "one finishing request");
    assert_eq!(
        request[0].multiplicity.evaluate_with(|c| main[c]),
        FE::one(),
        "the finishing request is sent"
    );
    let values: Vec<FE> = request[0]
        .values
        .iter()
        .flat_map(|v| v.combine_from(|c| main[c]))
        .collect();
    assert_eq!(values.last(), Some(&FE::zero()), "a doubling (op 0)");
    let mut word = main.clone();
    word.push(FE::zero());
    assert_eq!(word.len(), ecrec_w::cols::NUM_COLUMNS);
    (main, word)
}

/// 32 "bytes" (field elements) whose eight 32-bit words `w` give `2·w = p`
/// through the `y`-sum carries `(0, 1, 1, 1, 1, 1, 1, 0)`: byte 0 the field
/// element `0x7fff_ffff_ffff_fe18` (its double is p's low word), bytes 1..3
/// zero, words 1..6 `0xffff_ffff`, word 7 `0x7fff_ffff`. No byte vector does
/// this (`2·y = p` has no integer `y`).
fn word_vector_doubling_to_p() -> Vec<FE> {
    let mut y = vec![FE::zero(); 32];
    y[0] = FE::from(0x7fff_ffff_ffff_fe18u64);
    for byte in y.iter_mut().skip(4) {
        *byte = FE::from(0xffu64);
    }
    y[31] = FE::from(0x7fu64);
    y
}

/// The constraints a row of ECREC_W fails.
fn word_failing(word: Vec<FE>) -> Vec<usize> {
    use crate::tables::ecrec_w::EcrecWordConstraints;
    eval_with(&EcrecWordConstraints, word)
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != FE::zero())
        .map(|(i, _)| i)
        .collect()
}

/// ★ The off-row `INF` forgery ([`off_row_inf_forgery`]): a status-0 row with a
/// key of the prover's choice for a signature that has none. Before `INF` had
/// its own two constraints every ECREC and ECREC_W constraint held on it (and
/// only the bus refused it: the doubling request at `T + 2` has no ECDAS
/// answer); now exactly those two refuse it, in ECREC and in ECREC_W.
#[test]
fn an_inf_off_a_computed_row_is_refused_only_by_its_two_constraints() {
    let (main, word) = off_row_inf_forgery();
    assert_eq!(failing(main), vec![INF_BIT, INF_GATE]);
    assert_eq!(word_failing(word), vec![INF_BIT, INF_GATE], "ECREC_W");
}

/// Each `INF` constraint refuses a row alone. `INF = 1` off a computed row
/// (the `r = 5` row, `DBL = −1`, `A = B` with [`word_vector_doubling_to_p`]
/// as both y): every other constraint holds (status 4, a zero key); only
/// `INF·(1 − OK + Z0)` refuses it. `INF = 2` on a computed row (the honest
/// opposite-points row, `DBL = −1`, the same y): every other constraint holds
/// (status 4, a zero key); only `IS_BIT(INF)` refuses it.
#[test]
fn each_inf_constraint_refuses_a_row_alone() {
    let y = word_vector_doubling_to_p();
    let (msg, par) = (vectors()[0].1, vectors()[0].2);
    let mut off = row_of(&[op(&no_x_sig(), &msg, par)], 0);
    off[cols::INF] = FE::one();
    off[cols::DBL] = -FE::one();
    off[cols::YA..cols::YA + 32].copy_from_slice(&y);
    off[cols::YB..cols::YB + 32].copy_from_slice(&y);
    assert_eq!(status_of(&off), 4);
    assert_eq!(failing(off), vec![INF_GATE], "INF = 1 off a computed row");

    let (opp, opp_msg, opp_par) = degenerate(false);
    let mut on = row_of(&[op(&opp, &opp_msg, opp_par)], 0);
    assert_eq!(on[cols::INF], FE::one(), "the honest row: no key");
    on[cols::INF] = FE::from(2u64);
    on[cols::DBL] = -FE::one();
    on[cols::YA..cols::YA + 32].copy_from_slice(&y);
    on[cols::YB..cols::YB + 32].copy_from_slice(&y);
    assert_eq!(status_of(&on), 4);
    assert_eq!(failing(on), vec![INF_BIT], "INF = 2 on a computed row");
}

/// ★ `OK` and `NQR` together: the `r = 5` row (no curve x) with every
/// relation of a computed row filled in (`w = 5⁻¹`, `u1`, `u2` and their bits,
/// the bounds' witnesses, `H` and `PAR` for its root, distinct canonical `xA`,
/// `xB` with their inverse, and a key of the prover's choice). The curve
/// relations hold under `NQR`'s signs, so every other constraint holds and the
/// row would write status `1 − 1 + 1 = 1` with a key; only
/// `NQR·(1 − MU + OK)` refuses it (its factor is 1 on a computed row), which
/// keeps the status 0, 1 or 2.
#[test]
fn ok_with_nqr_is_refused_only_by_the_nqr_gate() {
    use num_bigint::BigUint;
    let n = BigUint::from_bytes_le(&N_BYTES);
    let msg = vectors()[0].1;
    let sig = no_x_sig();
    let mut main = row_of(&[op(&sig, &msg, 0)], 0);
    assert_eq!((main[cols::OK], main[cols::NQR]), (FE::zero(), FE::one()));
    let le_of = |be: &[u8]| -> [u8; 32] { std::array::from_fn(|i| be[31 - i]) };
    let (r, s, z) = (le_of(&sig[..32]), le_of(&sig[32..]), le_of(&msg));
    let big = |v: &[u8]| BigUint::from_bytes_le(v);
    let w = big(&r).modpow(&(&n - BigUint::from(2u8)), &n);
    let qw = (big(&r) * &w - BigUint::from(1u8)) / &n;
    let u1 = (&n - big(&z) * &w % &n) % &n;
    let qz = (big(&z) * &w + &u1) / &n;
    let u2 = big(&s) * &w % &n;
    let qu = (big(&s) * &w - &u2) / &n;
    let (w, qw, u1, qz, u2, qu) = (
        le32(&w),
        le32(&qw),
        le32(&u1),
        le32(&qz),
        le32(&u2),
        le32(&qu),
    );
    main[cols::OK] = FE::one();
    set_bytes(&mut main, cols::W, &w);
    set_bytes(&mut main, cols::QW, &qw);
    set_carries(
        &mut main,
        cols::CW,
        &carries(&r, &w, &qw, &N_BYTES, &[1], -1),
    );
    set_bits(&mut main, cols::U1, &u1);
    set_bytes(&mut main, cols::QZ, &qz);
    set_carries(&mut main, cols::CZ, &carries(&z, &w, &qz, &N_BYTES, &u1, 1));
    set_bits(&mut main, cols::U2, &u2);
    set_bytes(&mut main, cols::QU, &qu);
    set_carries(
        &mut main,
        cols::CU,
        &carries(&s, &w, &qu, &N_BYTES, &u2, -1),
    );
    for (v, sub) in [
        (r, cols::R_SUB_N),
        (s, cols::S_SUB_N),
        (u1, cols::U1_SUB_N),
        (u2, cols::U2_SUB_N),
    ] {
        set_halfwords(&mut main, sub, &wrap_sub(&v, &N_BYTES));
    }
    let t: Vec<u8> = (0..32)
        .map(|i| main[cols::YR + i].canonical() as u8)
        .collect();
    set_halfwords(&mut main, cols::YR_SUB_P, &wrap_sub(&t, &P_BYTES));
    main[cols::PAR] = FE::from(u64::from(t[0] & 1));
    main[cols::H] = FE::from(u64::from(t[0] >> 1));
    let (mut xa, mut xb) = ([0u8; 32], [0u8; 32]);
    (xa[0], xb[0]) = (1, 2);
    set_coord(&mut main, cols::XA, cols::XA_SUB_P, &xa);
    set_coord(&mut main, cols::XB, cols::XB_SUB_P, &xb);
    main[cols::DINV] = FE::one();
    let (.., qx, qy) = vectors()[0];
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &le_of(&qx));
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &le_of(&qy));
    assert_eq!(status_of(&main), 1, "a key under status 1");
    assert_eq!(failing(main), vec![NQR_GATE]);
}

/// ★ `NQR` on a padding row: the `r = 5` row (no curve x, status 2) with its
/// valid curve-relation cells, `MU` set to 0. With `OK = 0` every other
/// constraint still holds (the curve relations and their range checks run at
/// `OK + NQR`, the zero key at `MU − OK + INF`), so the row would run the
/// curve relations and send range lookups from a row no call wrote, and make
/// ECREC_W's status read 1 there; only `NQR·(1 − MU + OK)` refuses it. The
/// control, the same cells with `MU = 1`, is the honest "no key" row.
#[test]
fn nqr_on_a_padding_row_is_refused_only_by_its_gate() {
    let msg = vectors()[0].1;
    let control = row_of(&[op(&no_x_sig(), &msg, 0)], 0);
    assert_eq!(
        (control[cols::MU], control[cols::OK], control[cols::NQR]),
        (FE::one(), FE::zero(), FE::one())
    );
    assert_eq!(status_of(&control), 2);
    assert!(failing(control.clone()).is_empty(), "the control holds");
    let mut padding = control;
    padding[cols::MU] = FE::zero();
    assert_eq!(
        failing(padding),
        vec![NQR_GATE],
        "MU = 0, OK = 0, NQR = 1: only 1153 refuses it"
    );
}

/// ★ A doubling finishing row that asks for a next bit, then an add at the
/// finishing key: on equal chain points the finishing row (`op = 0`, round 0)
/// sets `next_op = 1`, and an ECDAS add row keyed at `T + 2` takes
/// `(2·A, B, 0, 1)` and answers `(2·A + B, B, −1, 0)`, `3·A`, which the ECREC
/// row receives as its key. Every ECREC and ECDAS constraint holds on these
/// rows (`op·next_op = 0` binds only a chord); the one message left
/// unanswered is the doubling row's `Bit (T + 2, 0)`, which no table receives
/// ([`no_bit_receiver_sits_at_the_finishing_key`]).
#[test]
fn a_doubling_then_an_add_at_the_finishing_key_leaves_its_bit_unanswered() {
    use crate::tables::ecdas::EcdasOperation;
    let (same, same_msg, par) = degenerate(true);
    let o = op(&same, &same_msg, par);
    assert!(o.witness.dbl);
    let (w, t) = (o.witness.clone(), o.timestamp);
    let mut steps = crate::tables::ecrec::take_ecdas_ops(&mut w.clone(), t);
    let finish = steps.last_mut().expect("the finishing row");
    assert_eq!(finish.timestamp, t + 2);
    assert_eq!(
        (finish.step.op, finish.step.next_op, finish.step.round),
        (0, 0, 0)
    );
    finish.step.next_op = 1;
    let (x2, y2) = (finish.step.x_r, finish.step.y_r);
    let add = ecsm::ecdas_add_step(&x2, &y2, &w.x_b, &w.y_b).expect("2·A + B");
    let mut three = [0u8; 32];
    three[0] = 3;
    let (_, x3, y3) = ecsm::ecdas_chain(&three, &w.x_a, &w.y_a).expect("3·A");
    assert_eq!((add.x_r, add.y_r), (x3, y3), "the add answers 3·A");
    steps.push(EcdasOperation {
        timestamp: t + 2,
        step: add,
    });
    let trace = crate::tables::ecdas::generate_ecdas_trace(&steps);
    for r in 0..trace.num_rows() {
        let row: Vec<FE> = (0..crate::tables::ecdas::cols::NUM_COLUMNS)
            .map(|c| *trace.main_table.get(r, c))
            .collect();
        assert!(
            eval_ecdas(row).iter().all(|v| *v == FE::zero()),
            "ECDAS row {r}"
        );
    }
    let mut main = row_of(std::slice::from_ref(&o), 0);
    set_coord(&mut main, cols::XQ, cols::XQ_SUB_P, &x3);
    set_coord(&mut main, cols::YQ, cols::YQ_SUB_P, &y3);
    assert_eq!(failing(main.clone()), Vec::<usize>::new(), "ECREC");
    let left = unanswered_by(&crate::tables::ecrec::bus_interactions(), &main, &trace);
    assert_eq!(
        left,
        vec![(BusId::Bit as u64, vec![t + 2, 0, 0], FE::one())],
        "only the doubling row's next bit"
    );
}

/// ★ The `Bit` census: every `Bit` receiver of every table (the production
/// tables, the word tables, ECDAS in both forms) is ECREC's or ECREC_W's,
/// and is keyed at the row's timestamp column plus a constant: 0 and
/// `CHAIN2_KEY` (the two chains). None is keyed at `ADD_KEY`, so a finishing row's `Bit` message is
/// never answered ([`a_doubling_then_an_add_at_the_finishing_key_leaves_its_bit_unanswered`]).
#[test]
fn no_bit_receiver_sits_at_the_finishing_key() {
    use crate::tables::ecrec::{ADD_KEY, CHAIN2_KEY};
    use std::collections::{BTreeMap, BTreeSet};
    let opts = stark::proof::options::ProofOptions::default_test_options();
    let mut airs: Vec<(String, crate::VmAir)> = crate::test_utils::production_airs(&opts)
        .into_iter()
        .map(|(name, air)| (name.to_string(), air))
        .collect();
    airs.extend(
        crate::lfm::whir_air_tests::word_airs()
            .into_iter()
            .map(|(name, air)| (name.to_string(), air)),
    );
    airs.push((
        "ECDAS~halves".to_string(),
        Box::new(crate::test_utils::create_ecdas_halves_air(&opts)),
    ));
    let mut keys: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    for (name, air) in &airs {
        for bi in air.bus_interactions() {
            if bi.is_sender || bi.bus_id != BusId::Bit as u64 {
                continue;
            }
            let key_at = |ts: u64| {
                bi.values[0].combine_from(|c| if c == 0 { FE::from(ts) } else { FE::zero() })[0]
            };
            let offset = key_at(0);
            assert_eq!(
                key_at(1000) - offset,
                FE::from(1000u64),
                "{name}: keyed at the timestamp column plus a constant"
            );
            keys.entry(name.clone())
                .or_default()
                .insert(offset.canonical());
        }
    }
    let chains: BTreeSet<u64> = [0, CHAIN2_KEY as u64].into();
    let want: BTreeMap<String, BTreeSet<u64>> = [
        ("ECREC".to_string(), chains.clone()),
        ("ECREC_W".to_string(), chains),
    ]
    .into();
    assert_eq!(keys, want);
    assert!(keys.values().all(|k| !k.contains(&(ADD_KEY as u64))));
}

/// `R = 0x1337·G` (little-endian `x` and `y`), an x below N.
fn small_multiple_of_g() -> ([u8; 32], [u8; 32]) {
    use num_bigint::BigUint;
    let (gx, gy) = ecsm::generator_le();
    let (_, rx, ry) = ecsm::ecdas_chain(&le32(&BigUint::from(0x1337u32)), &gx, &gy).expect("t·G");
    assert!(
        BigUint::from_bytes_le(&rx) < BigUint::from_bytes_le(&N_BYTES),
        "R.x is below N"
    );
    (rx, ry)
}

/// 1 as a little-endian 256-bit value.
fn le_one() -> [u8; 32] {
    let mut one = [0u8; 32];
    one[0] = 1;
    one
}

/// ★ A scalar of one, where a chain has no ECDAS row and its seed is its own
/// answer: `s = r` (`u2 = 1`: no second chain, `B = R`) and `z ≡ −r mod N`
/// (`u1 = 1`: no first chain, `A = G`). Each is a computed row whose key is
/// the reference's, and the row and its ECDAS rows leave no `Ecdas` or `Bit`
/// message unanswered.
#[test]
fn a_scalar_of_one_has_no_chain_and_its_seed_is_its_answer() {
    use num_bigint::BigUint;
    let n = BigUint::from_bytes_le(&N_BYTES);
    let ix = crate::tables::ecrec::bus_interactions();
    let (rx, ry) = small_multiple_of_g();
    let (gx, gy) = ecsm::generator_le();
    let parity = ry[0] & 1;
    let key_of = |sig: &[u8; 64], msg: &[u8; 32], w: &ecsm::EcrecWitness| {
        assert_eq!(
            ecsm::ecrec_answer(sig, msg, parity),
            ecsm::EcrecAnswer::Key(be(&w.x_q), be(&w.y_q)),
            "the reference's key"
        );
    };

    // u2 = 1: s = r.
    let sig = sig_of(&be(&rx), &be(&rx));
    let msg = be(&le32(&BigUint::from(0x42u32)));
    let o = op(&sig, &msg, parity);
    let w = &o.witness;
    assert!(w.ok && !w.z0 && !w.dbl && !w.inf, "a chord row");
    assert_eq!(w.u2, le_one(), "u2 = 1");
    assert_eq!(w.len2, 0, "the second scalar's top bit is bit 0");
    assert!(w.chain2.is_empty(), "no second chain row");
    assert_eq!((w.x_b, w.y_b), (rx, ry), "B is R, the seed");
    assert_eq!(unanswered(&ix, &o), vec![], "s = r");
    key_of(&sig, &msg, w);

    // u1 = 1: z ≡ −r.
    let r = BigUint::from_bytes_le(&rx);
    let sig = sig_of(&be(&rx), &be(&le32(&BigUint::from(0x51u32))));
    let msg = be(&le32(&(&n - &r)));
    let o = op(&sig, &msg, parity);
    let w = &o.witness;
    assert!(w.ok && !w.z0 && !w.dbl && !w.inf, "a chord row");
    assert_eq!(w.u1, le_one(), "u1 = 1");
    assert_eq!(w.len1, 0, "the first scalar's top bit is bit 0");
    assert!(w.chain1.is_empty(), "no first chain row");
    assert_eq!((w.x_a, w.y_a), (gx, gy), "A is G, the seed");
    assert_eq!(unanswered(&ix, &o), vec![], "z = −r");
    key_of(&sig, &msg, w);
}

/// ★ On the `s = r` row (`u2 = 1`, no second chain), `B` set to another
/// curve point (`G`), its bound and the chord's inverse witness redone: every
/// ECREC constraint holds, and the buses do not balance (the second chain's
/// seed `R` no longer meets its answer `B`, and the finishing request names
/// `A + G`). So `B = R` on such a row comes from the bus, as no constraint
/// says it.
#[test]
fn a_scalar_of_one_with_another_seed_point_is_refused_by_the_bus() {
    use num_bigint::BigUint;
    let ix = crate::tables::ecrec::bus_interactions();
    let (rx, ry) = small_multiple_of_g();
    let (gx, gy) = ecsm::generator_le();
    let parity = ry[0] & 1;
    let sig = sig_of(&be(&rx), &be(&rx));
    let msg = be(&le32(&BigUint::from(0x42u32)));
    let o = op(&sig, &msg, parity);
    let (mut main, w) = computed(&sig, &msg, parity);
    assert!(w.chain2.is_empty() && w.u2 == le_one(), "u2 = 1");
    assert_eq!(failing(main.clone()), Vec::<usize>::new(), "the honest row");
    set_coord(&mut main, cols::XB, cols::XB_SUB_P, &gx);
    set_bytes(&mut main, cols::YB, &gy);
    let word = |m: &[FE], col: usize, c: usize| {
        (0..4).fold(FE::zero(), |acc, k| {
            acc + m[col + 4 * c + k] * FE::from(1u64 << (8 * k))
        })
    };
    for c in 0..8 {
        main[cols::DINV + c] = FE::zero();
    }
    let c = (0..8)
        .find(|&c| word(&main, cols::XB, c) != word(&main, cols::XA, c))
        .expect("xA ≠ xG");
    main[cols::DINV + c] = (word(&main, cols::XB, c) - word(&main, cols::XA, c))
        .inv()
        .expect("a nonzero word difference");
    assert_eq!(
        failing(main.clone()),
        Vec::<usize>::new(),
        "every ECREC constraint holds with B = G"
    );
    let left = unanswered_by(&ix, &main, &ecdas_trace_of(&o));
    assert!(!left.is_empty(), "the buses refuse B = G");
    println!("SCALAR ONE, B = G: {} messages unanswered", left.len());
}
