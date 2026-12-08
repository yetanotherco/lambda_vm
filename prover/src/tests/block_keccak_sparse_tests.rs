//! The sparse-byte Keccak round on real blocks ([`KeccakRndForm::Sparse`]):
//! a block proves and verifies, each group with a KECCAK_RND table closing
//! with its LOCAL_SPARSE table at 2^20 rows, the family's last table the
//! adapter; each format's verifier refuses the other's proof; the frame
//! refuses LOCAL_SPARSE out of place; and a prover's wrong sparse witness
//! (the review's R2, R5, R7, R9, R10, R11, R12) is refused by the verifier.
//!
//! Every test that proves a block is `#[ignore]`d (box tier): run them with
//! `--ignored --test-threads=1`, which shares one proof per format and keeps
//! the process-wide fault ([`keccak_sparse::fault`]) to one test at a time.

use crate::block_whir::{
    self, BlockFormat, BlockWhirProof, Deviations, prove_block_whir_local_with, verify_block_whir,
};
use crate::tables::keccak_rnd::KeccakRndForm;
use crate::tables::keccak_sparse::{
    self, DICT_LOG_ROWS, SparseCounts, adapt_cols, cols,
    fault::{self, SparseFault},
};
use crate::tables::local_bytes::LocalKind;
use crate::test_utils::asm_elf_bytes;
use crate::tests::block_whir_b3_tests::{many_groups, options};
use multilinear::whir_chain::ArgueFormat;
use stark::proof::options::{BaseFormat, ProofOptions};

fn format(keccak_rnd: KeccakRndForm) -> BlockFormat {
    BlockFormat {
        argue: ArgueFormat::BATCHED,
        keccak_rnd,
        ..many_groups(BaseFormat::B3_WHIR)
    }
}

fn sparse() -> BlockFormat {
    format(KeccakRndForm::Sparse)
}

fn local() -> BlockFormat {
    format(KeccakRndForm::LeanLocal)
}

fn opts() -> ProofOptions {
    ProofOptions::default_test_options()
}

fn block_options() -> block_whir::BlockOptions {
    let mut o = options(0);
    o.window_log2 = Some(3);
    o
}

fn elf() -> Vec<u8> {
    asm_elf_bytes("test_keccak256")
}

fn prove(f: &BlockFormat) -> Result<BlockWhirProof, String> {
    prove_block_whir_local_with(
        &elf(),
        &[],
        &opts(),
        f,
        &block_options(),
        &Deviations::default(),
    )
    .map(|(proof, _)| proof)
    .map_err(|e| format!("{e:?}"))
}

/// The block proved once under the sparse form, shared.
fn prove_sparse() -> BlockWhirProof {
    static PROOF: std::sync::OnceLock<BlockWhirProof> = std::sync::OnceLock::new();
    PROOF
        .get_or_init(|| {
            fault::set(None);
            let t = std::time::Instant::now();
            let proof = prove(&sparse()).expect("prove");
            eprintln!("sparse prove: {:.1}s", t.elapsed().as_secs_f64());
            proof
        })
        .clone()
}

fn verify(proof: &BlockWhirProof, f: &BlockFormat) -> bool {
    verify_block_whir(proof, &elf(), &opts(), f).unwrap_or(false)
}

/// The sparse form argues locally, into LOCAL_SPARSE; the byte forms keep
/// theirs. Every local bus of one kind is the other's never.
#[test]
fn the_sparse_format_closes_its_groups_with_local_sparse() {
    assert!(sparse().local_lookups());
    assert_eq!(sparse().local_kind(), Some(LocalKind::Sparse));
    assert_eq!(local().local_kind(), Some(LocalKind::Bytes));
    assert_eq!(format(KeccakRndForm::Lean).local_kind(), None);
    assert_eq!(format(KeccakRndForm::Full).local_kind(), None);
    assert_eq!(
        LocalKind::Sparse.shape(),
        (keccak_sparse::dict_cols::NUM_COLUMNS, DICT_LOG_ROWS)
    );
    assert_eq!(LocalKind::Sparse.table_name(3), "LOCAL_SPARSE[3]");
    for bus in LocalKind::Sparse.buses() {
        assert!(!LocalKind::Bytes.buses().contains(bus));
    }
}

/// ★ A block with KECCAK_RND proves and verifies under the sparse form: the
/// family's last table is the adapter; each group with a KECCAK_RND table
/// ends with its LOCAL_SPARSE table, the `j`-th such group with table
/// `N + j`, at 2^20 rows, and carries a non-empty local argue.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn a_sparse_block_proves_and_verifies() {
    let proof = prove_sparse();
    let verdict = block_whir::verify_block_whir_traced(
        &proof,
        &elf(),
        &opts(),
        &sparse(),
        stark::multilinear_table::batched::VerifierChecks::ALL,
    );
    assert!(
        matches!(verdict, Ok(Ok(()))),
        "the sparse verifier: {verdict:?}"
    );
    let frame =
        block_whir::block_frame(proof.statement(), &elf(), &opts(), &sparse()).expect("frame");
    let base = frame.local_base.expect("a local frame");
    let refs = frame.airs.air_refs();
    let family: Vec<usize> = (0..base)
        .filter(|&i| refs[i].name().starts_with("KECCAK_RND["))
        .collect();
    assert!(family.len() >= 2, "rounds and the adapter: {family:?}");
    let last = *family.last().unwrap();
    assert_eq!(refs[last].trace_layout().0, adapt_cols::NUM_COLUMNS);
    for &i in &family[..family.len() - 1] {
        assert_eq!(refs[i].trace_layout().0, cols::NUM_COLUMNS);
    }
    let mut j = 0;
    for (g, group) in proof.groups.iter().enumerate() {
        let keccak = group
            .iter()
            .any(|&i| refs[i as usize].name().starts_with("KECCAK_RND["));
        if keccak {
            assert_eq!(*group.last().unwrap() as usize, base + j, "group {g}");
            assert!(!proof.local[g].is_empty(), "group {g}");
            j += 1;
        } else {
            assert!(group.iter().all(|&i| (i as usize) < base), "group {g}");
            assert!(proof.local[g].is_empty(), "group {g}");
        }
    }
    assert!(j > 0, "the block holds KECCAK_RND");
    assert_eq!(proof.table_num_vars.len(), base + j);
    assert!(
        proof.table_num_vars[base..]
            .iter()
            .all(|&n| usize::from(n) == DICT_LOG_ROWS)
    );
    assert!(
        refs[base..]
            .iter()
            .all(|air| air.name().starts_with("LOCAL_SPARSE["))
    );
    eprintln!(
        "sparse keccak block: {} tables, {} groups, {j} with local lookups, {} KECCAK_RND tables",
        proof.table_num_vars.len(),
        proof.groups.len(),
        family.len()
    );
}

/// Format confusion both ways: the byte forms' verifiers refuse a sparse
/// proof (its last KECCAK_RND table adapter-shaped, LOCAL_SPARSE closing its
/// groups), and the sparse verifier refuses a local-bytes proof. The verifier
/// takes the form from its own format.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn each_formats_verifier_refuses_the_others_proof() {
    let sparse_proof = prove_sparse();
    assert!(
        verify(&sparse_proof, &sparse()),
        "the sparse proof verifies"
    );
    for other in [
        KeccakRndForm::LeanLocal,
        KeccakRndForm::Lean,
        KeccakRndForm::Full,
    ] {
        assert!(
            !verify(&sparse_proof, &format(other)),
            "the {other:?} verifier refuses a sparse proof"
        );
    }
    let local_proof = prove(&local()).expect("the local-bytes proof");
    assert!(verify(&local_proof, &local()), "the local proof verifies");
    assert!(
        !verify(&local_proof, &sparse()),
        "the sparse verifier refuses a local-bytes proof"
    );
}

/// The frame refuses LOCAL_SPARSE out of place: at another height, moved out
/// of its group, not last, and one too many.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn the_frame_refuses_local_sparse_out_of_place() {
    let honest = prove_sparse();
    let frame =
        block_whir::block_frame(honest.statement(), &elf(), &opts(), &sparse()).expect("frame");
    let base = frame.local_base.expect("a local frame");
    let k: Vec<usize> = (0..honest.groups.len())
        .filter(|&g| honest.groups[g].iter().any(|&i| i as usize >= base))
        .collect();
    let plain = (0..honest.groups.len())
        .find(|g| !k.contains(g))
        .expect("a group with no local sender");
    let refused = |edit: &dyn Fn(&mut BlockWhirProof), what: &str| {
        let mut p = honest.clone();
        edit(&mut p);
        assert!(
            block_whir::block_frame(p.statement(), &elf(), &opts(), &sparse()).is_err(),
            "{what}"
        );
        assert!(!verify(&p, &sparse()), "{what}");
    };
    let first = k[0];
    for log_rows in [DICT_LOG_ROWS - 1, DICT_LOG_ROWS + 1, 16] {
        refused(
            &|p| {
                let last = p.table_num_vars.len() - 1;
                p.table_num_vars[last] = log_rows as u8;
            },
            &format!("LOCAL_SPARSE at 2^{log_rows} rows"),
        );
    }
    refused(
        &|p| {
            let local = p.groups[first].pop().unwrap();
            p.groups[plain].push(local);
        },
        "LOCAL_SPARSE moved to a group with no local sender",
    );
    refused(
        &|p| {
            let local = p.groups[first].pop().unwrap();
            p.groups[first].insert(0, local);
        },
        "LOCAL_SPARSE not last",
    );
    refused(
        &|p| {
            let extra = p.table_num_vars.len() as u32;
            p.table_num_vars.push(DICT_LOG_ROWS as u8);
            p.groups[first].push(extra);
        },
        "two LOCAL_SPARSE in one group",
    );
}

/// A block proved with `wrong` in place of the honest sparse witness: the
/// sparse verifier refuses it (or the prover cannot finish).
fn refused_with(wrong: SparseFault, what: &str) {
    fault::set(Some(wrong));
    let proved = prove(&sparse());
    fault::set(None);
    match proved {
        Ok(proof) => assert!(!verify(&proof, &sparse()), "{what}: verified"),
        Err(e) => eprintln!("{what}: the prover stopped: {e}"),
    }
}

/// R2: the parity split's high half off by one (the low half's key then
/// leaves its dictionary).
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn r2_a_wrong_parity_split_is_refused() {
    refused_with(
        SparseFault::Round(3, |r| r[cols::par_h(1, 2)] += 1),
        "R2 parity split",
    );
}

/// R5: one digit of θ's output flipped.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn r5_a_wrong_theta_output_is_refused() {
    refused_with(
        SparseFault::Round(11, |r| r[cols::theta(3, 1, 6)] ^= 1 << 9),
        "R5 theta output",
    );
}

/// R7: one χ output digit flipped.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn r7_a_wrong_chi_output_is_refused() {
    refused_with(
        SparseFault::Round(13, |r| r[cols::chi(2, 2, 2)] ^= 1 << 12),
        "R7 chi output",
    );
}

/// R9: a state message with one digit changed; a round skipped (μ zero).
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn r9_a_broken_round_chain_is_refused() {
    refused_with(
        SparseFault::Round(9, |r| r[cols::chi(1, 4, 3)] ^= 1),
        "R9 state message",
    );
    refused_with(
        SparseFault::Round(12, |r| r[cols::MU] = 0),
        "R9 round skipped",
    );
}

/// R10: the adapter's sparse value of another byte, at the input and at the
/// output.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn r10_a_wrong_adapter_is_refused() {
    refused_with(
        SparseFault::Adapt(0, |r| {
            let b = r[adapt_cols::BYTE_IN + 17] as u8;
            r[adapt_cols::SPARSE_IN + 17] = keccak_sparse::sparse(b ^ 1);
        }),
        "R10 adapter input",
    );
    refused_with(
        SparseFault::Adapt(0, |r| r[adapt_cols::BYTE_OUT + 199] ^= 0x80),
        "R10 adapter output",
    );
}

/// R11: μ = 2 and μ = −1, on a round row and on the adapter.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn r11_mu_not_a_bit_is_refused() {
    const MINUS_ONE: u64 = 0xFFFF_FFFF_0000_0000;
    refused_with(SparseFault::Round(5, |r| r[cols::MU] = 2), "R11 round mu 2");
    refused_with(
        SparseFault::Round(5, |r| r[cols::MU] = MINUS_ONE),
        "R11 round mu -1",
    );
    refused_with(
        SparseFault::Adapt(0, |r| r[adapt_cols::MU] = 2),
        "R11 adapter mu 2",
    );
}

/// R12: one count moved between two shapes' columns; one count off by one.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn r12_wrong_local_counts_are_refused() {
    refused_with(
        SparseFault::Counts(
            |c: &mut SparseCounts| match c.theta[1].iter().position(|&m| m != 0) {
                Some(r) => {
                    c.theta[1][r] -= 1;
                    c.theta[2][r] += 1;
                }
                None => c.theta[2][0] += 1,
            },
        ),
        "R12 count moved",
    );
    refused_with(
        SparseFault::Counts(|c: &mut SparseCounts| c.chi[0] += 1),
        "R12 count off by one",
    );
}
