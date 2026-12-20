//! Witness multiplicities proved (`WlfmLevers::witness_mult`, `SOUNDNESS.md` §8): a level whose
//! `LfmMem` send counts are the prover's, verified on the host with those counts free
//! (`TableStatement::free`). The control, then the forgeries a free count invites: a wrong count,
//! a read no write sends, a padding row's send (at the sink: harmless; at a live address: the
//! pinned address column refuses it), and `LFM_LANES`' self-cancel (and the mutation that drops its
//! gates). Each forgery edits the PROVER's copy of the program (its counts are the prover's own
//! columns now) or its execution; the verifier's build is the honest program's.

use math::field::traits::IsPrimeField;

use crate::tables::types::FE;

use super::builder::LfmBuilder;
use super::chips::lanes::test_gate;
use super::compiler::{LfmProgram, compile};
use super::executor::{LfmExecution, execute};
use super::hash::HasherKind;
use super::layout;
use super::proof::lfm_fill_executed_under;
use super::wlfm::{
    WlfmBuild, WlfmLevers, WlfmPrep, WlfmProof, WlfmRate, build_wlfm_under, prove_wlfm_traces,
    test_format, verify_wlfm,
};
use super::word::LfmWord;

const HASHER: HasherKind = HasherKind::Poseidon1W16;

/// The word the lanes round trip carries, and the felt constants published after it.
const W: u64 = 9;
const FELTS: [u64; 4] = [5, 6, 7, 8];

fn word(v: u64) -> LfmWord {
    [
        FE::from(v),
        FE::from(v + 1),
        FE::from(v + 2),
        FE::from(v + 3),
    ]
}

/// A sink-reserving program: a word constant unpacked into lanes and packed back (both of
/// `LFM_LANES`' directions), the packed word published first, then four felt constants (five
/// constants: the constants' table has padding rows).
fn program() -> LfmProgram {
    let mut b = LfmBuilder::new().with_witness_mult();
    let c = b.digest_const(word(W));
    let lanes = b.unpack(c.as_cell());
    let w = b.pack_word(lanes);
    b.public(w);
    for v in FELTS {
        let x = b.felt_const(FE::from(v));
        b.public(x.as_cell());
    }
    compile(b.finish())
}

fn levers() -> WlfmLevers {
    WlfmLevers {
        prep: WlfmPrep::Evaluated,
        witness_mult: true,
        ..WlfmLevers::DEFAULT
    }
}

fn build(program: &LfmProgram) -> WlfmBuild {
    build_wlfm_under(program, HASHER, WlfmRate::Two, levers(), true)
        .unwrap_or_else(|e| panic!("the W-LFM build under witness multiplicities: {e}"))
}

/// Proves `exec` over the PROVER's `program` (its counts as it set them), unchecked.
fn prove(build: &WlfmBuild, program: &LfmProgram, exec: LfmExecution) -> WlfmProof {
    let filled = lfm_fill_executed_under(program, exec, HASHER, 0.0);
    prove_wlfm_traces(build, filled, false).expect("the prover does not check the counts")
}

fn verifies(build: &WlfmBuild, proof: &WlfmProof) -> bool {
    verify_wlfm(&build.artifacts, proof, &proof.public_words).is_ok()
}

/// The constants' row holding the cell at `addr`.
fn const_row(program: &LfmProgram, addr: u64) -> usize {
    let g = &program.groups.const_;
    (0..g.real_rows)
        .find(|&r| *g.at(r, layout::const_::ADDR) == FE::from(addr))
        .unwrap_or_else(|| panic!("no constant at {addr}"))
}

fn set_const_mult(program: &mut LfmProgram, row: usize, m: FE) {
    program.groups.const_.set(row, layout::const_::MULT, m);
}

/// The address public word `k` reads.
fn public_addr(program: &LfmProgram, k: usize) -> u64 {
    let g = &program.groups.public;
    let a = *g.at(k, layout::public::IN_ADDR);
    crate::tables::types::GoldilocksField::canonical(a.value())
}

/// Public word `k` forged to `w` in the execution (its record and the statement).
fn forge_public(exec: &mut LfmExecution, k: usize, w: LfmWord) {
    exec.records.public[k] = w;
    exec.public_words[k].1 = w;
}

/// The honest program proves and verifies under the lever, the free columns being exactly the
/// send counts: the control every forgery departs from.
#[test]
fn witness_mult_round_trip() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _fast = test_format::set(Some(2));
    let program = program();
    super::validator::check_witness_mult(&program).expect("the sink and one send slot an address");
    let build = build(&program);
    assert!(build.artifacts.witness_mult);
    let exec = execute(&program, &[]).expect("executes");
    let proof = prove(&build, &program, exec);
    assert!(verifies(&build, &proof), "the honest proof verifies");
}

/// ★ FORGERY: a wrong count. The word constant's count (one read) raised to two, then dropped
/// to zero: each leaves its token unbalanced and is refused.
#[test]
fn a_wrong_count_is_refused() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _fast = test_format::set(Some(2));
    let honest = program();
    let build = build(&honest);
    let row = const_row(&honest, public_addr(&honest, 1));
    for m in [FE::from(2u64), FE::zero()] {
        let mut forged = program();
        assert_eq!(
            *forged.groups.const_.at(row, layout::const_::MULT),
            FE::one()
        );
        set_const_mult(&mut forged, row, m);
        let exec = execute(&forged, &[]).expect("executes");
        assert!(
            !verifies(&build, &prove(&build, &forged, exec)),
            "a count of {m:?} under one read is refused"
        );
    }
}

/// ★ FORGERY: a read no write sends. Public word 1 (felt 5) forged to a word no instruction
/// writes and its constant's count dropped to zero (no true read left): refused, the forged
/// receive having no send. Then the same with a padding row of the constants made to send the
/// forged word at that address with a count of one, which balances the bus: refused all the same,
/// the padding row's address and value being the program's (only the counts are free).
#[test]
fn a_read_with_no_write_is_refused() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _fast = test_format::set(Some(2));
    let honest = program();
    let build = build(&honest);
    let addr = public_addr(&honest, 1);
    let row = const_row(&honest, addr);
    let fake = word(99);

    let mut forged = program();
    set_const_mult(&mut forged, row, FE::zero());
    let mut exec = execute(&forged, &[]).expect("executes");
    forge_public(&mut exec, 1, fake);
    assert!(!verifies(&build, &prove(&build, &forged, exec)));

    let mut forged = program();
    set_const_mult(&mut forged, row, FE::zero());
    let g = &mut forged.groups.const_;
    let pad = g.real_rows;
    assert!(g.padded_rows > pad, "the constants have a padding row");
    g.set(pad, layout::const_::ADDR, FE::from(addr));
    for (j, v) in fake.iter().enumerate() {
        g.set(pad, layout::const_::V0 + j, *v);
    }
    g.set(pad, layout::const_::MULT, FE::one());
    let mut exec = execute(&forged, &[]).expect("executes");
    forge_public(&mut exec, 1, fake);
    assert!(
        !verifies(&build, &prove(&build, &forged, exec)),
        "a padding row's address and value stay pinned"
    );
}

/// ★ A padding row's send lands at the sink, which nothing reads. One padding constant sending
/// its (sink, zero) token once is unbalanced and refused; two sending it with counts +1 and -1
/// cancel at the sink and the proof verifies with every public word the honest one: whatever
/// reaches address 0 balances only against other sends there.
#[test]
fn a_padding_rows_send_to_the_sink_does_no_harm() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _fast = test_format::set(Some(2));
    let honest = program();
    let build = build(&honest);
    let want = execute(&honest, &[]).expect("executes").public_words;
    let g = &honest.groups.const_;
    let pad = g.real_rows;
    assert!(g.padded_rows >= pad + 2, "two padding rows");
    assert_eq!(*g.at(pad, layout::const_::ADDR), FE::zero());
    assert_eq!(*g.at(pad + 1, layout::const_::ADDR), FE::zero());

    let mut forged = program();
    set_const_mult(&mut forged, pad, FE::one());
    let exec = execute(&forged, &[]).expect("executes");
    assert!(!verifies(&build, &prove(&build, &forged, exec)));

    let mut forged = program();
    set_const_mult(&mut forged, pad, FE::one());
    set_const_mult(&mut forged, pad + 1, -FE::one());
    let exec = execute(&forged, &[]).expect("executes");
    let proof = prove(&build, &forged, exec);
    assert!(
        verifies(&build, &proof),
        "sends at the sink cancel among themselves"
    );
    assert_eq!(proof.public_words, want, "and move no public word");
}

/// One BLAKE2b compression of a zero block under the lever, its first output word published (its
/// count one): `B2L_HEAD`'s send counts free, as the 160-bit suite's design B build takes them.
#[cfg(feature = "blake2b-320")]
fn b2l_program() -> LfmProgram {
    use super::builder::{B2Cv, B2Half};
    let mut b = LfmBuilder::new().with_witness_mult();
    let z = b.digest_const([FE::zero(); 4]).as_cell();
    let out = b.b2_compress(
        super::b3l_tables::b2l_outlen() as u8,
        B2Cv::Iv,
        [B2Half::Lanes([z; 4]), B2Half::Lanes([z; 4])],
        128,
        true,
        false,
        false,
    );
    b.public(out.words[0]);
    compile(b.finish())
}

/// ★ FORGERY at 160 bits: a wrong count of a `B2L_HEAD` output. The honest program proves and
/// verifies with the counts free; the published word's count (one read) raised to two, then dropped
/// to zero, leaves its token unbalanced and is refused.
#[cfg(feature = "blake2b-320")]
#[test]
fn a_wrong_b2l_count_is_refused() {
    use super::blake2b_lean::head as h;
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _fast = test_format::set(Some(2));
    let honest = b2l_program();
    super::validator::check_witness_mult(&honest).expect("the sink and one send slot an address");
    let build = build(&honest);
    assert!(build.artifacts.witness_mult);
    let exec = execute(&honest, &[]).expect("executes");
    assert!(
        verifies(&build, &prove(&build, &honest, exec)),
        "the honest proof verifies"
    );
    assert_eq!(*honest.groups.b2l.at(0, h::OCNT), FE::one());
    for m in [FE::from(2u64), FE::zero()] {
        let mut forged = b2l_program();
        forged.groups.b2l.set(0, h::OCNT, m);
        let exec = execute(&forged, &[]).expect("executes");
        assert!(
            !verifies(&build, &prove(&build, &forged, exec)),
            "a B2L count of {m:?} under one read is refused"
        );
    }
}

/// The `LFM_LANES` rows of `program`: (unpack row, pack row).
fn lanes_rows(program: &LfmProgram) -> (usize, usize) {
    let g = &program.groups.lanes;
    let find = |col: usize| {
        (0..g.real_rows)
            .find(|&r| *g.at(r, col) == FE::one())
            .expect("a row of the mode")
    };
    (
        find(layout::lanes::MODE_UNPACK),
        find(layout::lanes::MODE_PACK),
    )
}

/// The lanes self-cancel, proved under the lanes gates or with them dropped: the unpack row
/// reads a forged word `V'` and also SENDS `(WORD_ADDR, V')` once (its word count set to one),
/// cancelling its own read; the true word's constant drops its count to zero; the lanes, the
/// packed word and public word 0 all carry `V'`. The proof when it verifies.
fn self_cancel(drop_gate: bool) -> Option<WlfmProof> {
    let _gate = drop_gate.then(test_gate::drop_gate);
    let honest = program();
    let build = build(&honest);
    let fake = word(77);
    let mut forged = program();
    // The word constant: the cell the unpack reads.
    let (unpack, _) = lanes_rows(&forged);
    let input = crate::tables::types::GoldilocksField::canonical(
        forged
            .groups
            .lanes
            .at(unpack, layout::lanes::WORD_ADDR)
            .value(),
    );
    let c_row = const_row(&forged, input);
    set_const_mult(&mut forged, c_row, FE::zero());
    forged
        .groups
        .lanes
        .set(unpack, layout::lanes::WORD_MULT, FE::one());
    let mut exec = execute(&forged, &[]).expect("executes");
    for w in exec.records.lanes.iter_mut() {
        *w = fake;
    }
    forge_public(&mut exec, 0, fake);
    let proof = prove(&build, &forged, exec);
    verifies(&build, &proof).then_some(proof)
}

/// ★ FORGERY + MUTATION: the lanes self-cancel. Refused under the gates
/// (`WORD_MULT·(1 − MODE_PACK) = 0` on the unpack row); with the gates dropped (the lever still
/// on), the forged word is accepted as public word 0.
#[test]
fn the_lanes_self_cancel_is_refused_and_its_gate_is_load_bearing() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _fast = test_format::set(Some(2));
    assert!(
        self_cancel(false).is_none(),
        "the lanes gate refuses the self-cancel"
    );
    let proof = self_cancel(true).expect("with the gates dropped the self-cancel is accepted");
    assert_eq!(proof.public_words[0].1, word(77));
}

/// ★ F4(a), level 1 as production checks it: level 2's leg digests level 1's prefix values at the
/// file's points (`wlfm_leg`: each table's kept columns by `digested_columns` over its prove
/// layout's interactions) and the host compares them with its own (`check_digested` /
/// `digest_of_values`), under one mask. Each column the mask keeps (an address, a gate, a value)
/// forged alone is refused; a free send count forged alone moves neither digest, and all of them
/// forged at once neither. Not a proof: the values are the host's own at seeded points.
#[test]
fn the_digest_refuses_a_forged_pinned_column_and_leaves_the_free_counts_out() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::wlfm::{
        DigestedTable, StackPlace, check_digested, derive_digest_words, digest_of_values,
        digest_words, digested_columns, digested_columns_digest, evaluate_columns_at, prepare_wlfm,
        witness_mult_columns,
    };
    use crate::multilinear_prove::layout_of;
    use crate::tables::types::{FEE, fee3};

    let program = program();
    let levers = WlfmLevers {
        prep: WlfmPrep::Digested,
        witness_mult: true,
        ..WlfmLevers::DEFAULT
    };
    let mut pre =
        prepare_wlfm(&program, HASHER, WlfmRate::Two, levers).expect("the digested prebuild");
    pre.bind(core::array::from_fn(|i| i as u8 + 1))
        .expect("bound to a statement");
    let build = pre.commit(StackPlace::Host).expect("the digested build");
    let a = &build.artifacts;
    assert!(a.witness_mult && a.prep == WlfmPrep::Digested);
    let tables = a.digested_tables();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        FE::from(state >> 1)
    };
    let points: Vec<Vec<FEE>> = tables
        .iter()
        .map(|&(_, n, _)| (0..n).map(|_| fee3([next(), next(), next()])).collect())
        .collect();
    let values: Vec<Vec<FEE>> = tables
        .iter()
        .zip(&points)
        .map(|(&(t, _, _), p)| evaluate_columns_at(&a.evaluated[t], p).expect("the host's values"))
        .collect();
    let airs = a.airs();
    let shapes = a.shapes(&airs);
    let refs = airs.air_refs();
    // The leg's side, by its own inputs: each table's prove layout's interactions.
    let leg = |values: &[Vec<FEE>]| -> Vec<LfmWord> {
        let kept: Vec<Vec<FEE>> = tables
            .iter()
            .zip(values)
            .map(|(&(t, _, count), v)| {
                let (columns, height) = shapes[t];
                let layout = layout_of(refs[t], columns, height).expect("the table's layout");
                digested_columns(true, layout.interactions(), count)
                    .expect("the kept columns")
                    .iter()
                    .map(|&c| v[c])
                    .collect()
            })
            .collect();
        let entries: Vec<DigestedTable<'_>> = tables
            .iter()
            .zip(&points)
            .zip(&kept)
            .map(|((&(table, num_vars, _), point), values)| DigestedTable {
                table,
                num_vars,
                point,
                values,
            })
            .collect();
        digest_words(&digested_columns_digest(&a.program_id, &entries).expect("the digest"))
    };
    let honest = leg(&values);
    assert_eq!(
        honest,
        derive_digest_words(a, &points).expect("the host's words"),
        "the leg's rule is the host's"
    );
    check_digested(a, &points, &honest).expect("the honest values pass");
    let (mut pinned, mut free_total, mut const_seen) = (0usize, 0usize, false);
    let mut all_free = values.clone();
    for (k, &(t, _, count)) in tables.iter().enumerate() {
        let free = witness_mult_columns(refs[t].bus_interactions(), count).expect("send counts");
        if refs[t].name() == "LFM_CONST" {
            // Named: the constants' address and value are pinned, their count free.
            assert!(!free.contains(&layout::const_::ADDR) && !free.contains(&layout::const_::V0));
            assert!(free.contains(&layout::const_::MULT));
            const_seen = true;
        }
        for c in 0..count {
            let mut forged = values.clone();
            forged[k][c] += FEE::one();
            let words = leg(&forged);
            assert_eq!(
                words,
                digest_of_values(a, &tables, &points, &forged).expect("the host's rule"),
                "table {t} column {c}: one mask on both sides"
            );
            let verdict = check_digested(a, &points, &words);
            if free.contains(&c) {
                assert_eq!(words, honest, "table {t}: free count {c} leaves the digest");
                assert!(verdict.is_ok(), "table {t}: free count {c}: {verdict:?}");
                all_free[k][c] += FEE::one();
                free_total += 1;
            } else {
                assert!(
                    verdict.is_err(),
                    "table {t}: forged pinned column {c} accepted"
                );
                pinned += 1;
            }
        }
    }
    println!("WM DIGEST {pinned} pinned columns refused, {free_total} free counts left out");
    assert!(
        pinned > 0 && free_total > 0 && const_seen,
        "both kinds exercised"
    );
    assert_eq!(leg(&all_free), honest, "every free count forged at once");
    check_digested(a, &points, &leg(&all_free)).expect("every free count forged at once");
}
