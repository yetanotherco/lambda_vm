//! The bn254 multiplication's tables on blocks (`tables::bn254`, kinds 7 and
//! 8): blocks that make ECALL −17 prove and verify under the word memory
//! format, through the streamed prove and through a windowed build; a block
//! whose calls all have `k = 1` states the call table and no step table; a
//! block with ECREC beside them keeps each chain on its own tables; the steps
//! cross step tables at a small cut; the streamed walk refuses a run over a
//! kind's cap as its windows arrive, and takes the run at the cap; a call or
//! step table left out, or a call row's result moved, is refused.

use crate::block_whir::{
    self, BlockFormat, BlockWhirProof, Deviations, prove_block_whir_with, verify_block_whir,
};
use crate::call_tables::CallTable;
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use ecsm::bn254::{Affine, U256};
use executor::bn254::{point_of_words, words_of_point};
use stark::multilinear_table::batched::VerifierChecks;
use stark::proof::options::ProofOptions;

fn words_format() -> BlockFormat {
    BlockFormat::production().with_page_run(0)
}

/// `elf` proved as a streamed block under the word format, with `deviations`.
fn prove_with(elf: &[u8], deviations: &Deviations) -> Result<BlockWhirProof, crate::Error> {
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    prove_block_whir_with(
        elf,
        &[],
        &ProofOptions::default_test_options(),
        &words_format(),
        &options,
        deviations,
    )
    .map(|(proof, _)| proof)
}

fn verifies(proof: &BlockWhirProof, elf: &[u8], format: &BlockFormat) -> bool {
    verify_block_whir(proof, elf, &ProofOptions::default_test_options(), format).unwrap_or(false)
}

/// `elf`'s traces from a windowed build under the word format (windows of
/// 1000 cycles), its streamed chunks put back.
pub(super) fn windowed_build(elf: &[u8]) -> crate::tables::trace_builder::Traces {
    windowed_finish(elf, false, None).expect("the last window")
}

/// [`windowed_build`] with BLAKE2B_ROUND cut at `rows` rows a table.
pub(super) fn windowed_build_round_cut(
    elf: &[u8],
    rows: usize,
) -> crate::tables::trace_builder::Traces {
    windowed_finish(elf, false, Some(rows)).expect("the last window")
}

/// [`windowed_build`]'s finish, its refusal returned; with `fault`, the first
/// bn254 call's result moved in the lists the finish builds from.
fn windowed_finish(
    elf: &[u8],
    fault: bool,
    round_cut: Option<usize>,
) -> Result<crate::tables::trace_builder::Traces, crate::Error> {
    use crate::tables::trace_builder::WindowedTraceBuilder;
    use crate::tables::trace_builder::in_row_forgery_tests::with_verifier_files;
    let format = words_format();
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let logs = executor::vm::execution::Executor::new(&program, vec![])
        .expect("the executor")
        .run()
        .expect("the run")
        .logs;
    let mut builder = WindowedTraceBuilder::new(&program, &[], &MaxRowsConfig::small())
        .map(|b| b.keccak_rnd_form(format.keccak_rnd))
        .map(|b| b.ecdas_form(format.ecdas))
        .and_then(|b| b.page_run_log2(format.page_run_log2))
        .map(|b| if fault { b.bn254_result_fault() } else { b })
        // `test_blake2b`'s rounds are admitted on any host.
        .map(|b| b.blake2b_admission_target(u64::MAX))
        .and_then(|b| match round_cut {
            Some(rows) => b.blake2b_round_cut(rows),
            None => Ok(b),
        })
        .expect("the builder");
    let window = 1000;
    let body = logs.len() - 1;
    let cut = body - body % window;
    let mut chunks = Vec::new();
    for w in logs[..cut].chunks(window) {
        chunks.extend(builder.push(w).expect("a window"));
    }
    let mut traces = builder.finish(&logs[cut..])?;
    traces
        .insert_streamed(chunks)
        .expect("every chunk has a placeholder");
    with_verifier_files(&program, &mut traces);
    Ok(traces)
}

/// `traces` proved as a block under the word format.
fn prove_built(
    elf: &[u8],
    traces: &mut crate::tables::trace_builder::Traces,
) -> Result<BlockWhirProof, crate::Error> {
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    let mut stamps = block_whir::BlockStamps::default();
    block_whir::prove_traces(
        &program,
        elf,
        traces,
        &ProofOptions::default_test_options(),
        &words_format(),
        &options,
        &Deviations::default(),
        true,
        &|_, _| {},
        &mut stamps,
    )
}

/// Whether the verifier takes `proof`, every check on or the bus balance
/// off.
fn verdict(proof: &BlockWhirProof, elf: &[u8], checks: VerifierChecks) -> bool {
    matches!(
        block_whir::verify_block_whir_traced(
            proof,
            elf,
            &ProofOptions::default_test_options(),
            &words_format(),
            checks,
        ),
        Ok(Ok(()))
    )
}

const G: Affine = Affine {
    x: [1, 0, 0, 0],
    y: [2, 0, 0, 0],
};

/// `r + 1` and the large scalar of `test_bn254_mul.s`.
const R_PLUS_ONE: U256 = [
    0x43e1f593f0000002,
    0x2833e84879b97091,
    0xb85045b68181585d,
    0x30644e72e131a029,
];
const K_BIG: U256 = [
    0x0123456789abcdef,
    0xfedcba9876543210,
    0x0f1e2d3c4b5a6978,
    0xf0e1d2c3b4a59687,
];

fn mul(p: &Affine, k: &U256) -> Affine {
    ecsm::bn254::mul(p, k).expect("a call the executor takes")
}

/// `test_bn254_mul.s`'s 256 committed bytes, its seven calls replayed on its
/// 32 result words.
fn mul_output() -> Vec<u8> {
    let neg_g = Affine {
        x: G.x,
        y: [
            0x3c208c16d87cfd45,
            0x97816a916871ca8d,
            0xb85045b68181585d,
            0x30644e72e131a029,
        ],
    };
    let mut out = [0u64; 32];
    let put = |out: &mut [u64; 32], at: usize, r: &Affine| {
        out[at..at + 8].copy_from_slice(&words_of_point(r));
    };
    let point = |out: &[u64; 32], at: usize| point_of_words(&out[at..at + 8].try_into().unwrap());
    let k45: U256 = [45, 0, 0, 0];
    put(&mut out, 0, &mul(&G, &[1, 0, 0, 0]));
    put(&mut out, 8, &mul(&G, &k45));
    put(&mut out, 16, &mul(&neg_g, &K_BIG));
    put(&mut out, 24, &mul(&G, &R_PLUS_ONE));
    let p = point(&out, 8);
    put(&mut out, 8, &mul(&p, &k45));
    let k: U256 = out[16..20].try_into().unwrap();
    put(&mut out, 16, &mul(&G, &k));
    let p = point(&out, 0);
    put(&mut out, 4, &mul(&p, &k45));
    out.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The steps `test_bn254_mul.s`'s calls make, in call order.
fn mul_steps() -> usize {
    let elf = asm_elf_bytes("test_bn254_mul");
    let traces = windowed_build(&elf);
    traces
        .call_tables
        .iter()
        .filter(|(kind, _)| *kind == CallTable::Bn254Steps)
        .flat_map(|(_, tables)| tables)
        .map(|t| {
            let mu = crate::tables::bn254_steps::cols::MU;
            (0..t.num_rows())
                .filter(|&r| t.get_main(r, mu).canonical_u64() == 1)
                .count()
        })
        .sum()
}

/// ★ A word block of bn254 multiplications proves and verifies, streamed and
/// from a windowed build: seven calls (`k = 1` twice, a scalar above `4r` on
/// `−G`, the result over the point, the scalar inside the result, the result
/// half over the point); the proof states one step table and one call
/// table, its public output is the calls' replayed here, and it is refused
/// under the split and fused formats. BITWISE's lookups of its rows counted
/// by the tables' jobs or by phase 4, the block is the same and verifies.
#[test]
fn a_bn254_block_proves_and_verifies() {
    let elf = asm_elf_bytes("test_bn254_mul");
    let words = words_format();
    let proof = prove_with(&elf, &Deviations::default()).expect("the block proves");
    assert_eq!(
        proof.call_tables,
        vec![[CallTable::Bn254Steps.id(), 1], [CallTable::Bn254.id(), 1]]
    );
    assert_eq!(proof.public_output, mul_output());
    assert!(
        verifies(&proof, &elf, &words),
        "the streamed block verifies"
    );
    // BITWISE's lookups of the bn254 rows counted by their tables' jobs as
    // they make the rows, or by phase 4 from the calls: the same block.
    for from_tables in [false, true] {
        let other = prove_with(
            &elf,
            &Deviations {
                bitwise_from_tables: Some(from_tables),
                ..Deviations::default()
            },
        )
        .expect("the block proves");
        assert_eq!(other.call_tables, proof.call_tables);
        assert_eq!(other.public_output, proof.public_output);
        assert!(verifies(&other, &elf, &words), "from tables {from_tables}");
    }
    let mut traces = windowed_build(&elf);
    let calls: Vec<_> = traces
        .call_tables
        .iter()
        .map(|(kind, tables)| (*kind, tables.len()))
        .collect();
    assert_eq!(calls, [(CallTable::Bn254Steps, 1), (CallTable::Bn254, 1)]);
    let built = prove_built(&elf, &mut traces).expect("the windowed build proves");
    assert_eq!(built.call_tables, proof.call_tables);
    assert_eq!(built.public_output, proof.public_output);
    assert!(
        verifies(&built, &elf, &words),
        "the windowed build verifies"
    );
}

/// ★ A block whose bn254 calls all have `k = 1` (`K = 1` and `K = r + 1`)
/// states the call table and no step table
/// (`bn_calls_stated_without_steps_accepted` on a block), and verifies.
#[test]
fn a_block_of_k_one_calls_states_no_step_table() {
    let elf = asm_elf_bytes("test_bn254_k_one");
    let proof = prove_with(&elf, &Deviations::default()).expect("the block proves");
    assert_eq!(proof.call_tables, vec![[CallTable::Bn254.id(), 1]]);
    let g = words_of_point(&G);
    let want: Vec<u8> = g.iter().chain(&g).flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(proof.public_output, want);
    assert!(verifies(&proof, &elf, &words_format()));
}

/// ★ ECREC and bn254 calls in one block: each chain on its own step table
/// (ECDAS's, ECDAS_BN254's) and bus, the block proves and verifies, and its
/// bn254 output is the calls' replayed here.
#[test]
fn ecrec_and_bn254_calls_prove_in_one_block() {
    let _free = crate::tables::trace_builder::ecrec_forge_free();
    let elf = asm_elf_bytes("test_bn254_ecrec");
    let proof = prove_with(&elf, &Deviations::default()).expect("the block proves");
    assert_eq!(
        proof.call_tables,
        vec![[CallTable::Bn254Steps.id(), 1], [CallTable::Bn254.id(), 1]]
    );
    assert!(proof.table_counts.ecdas > 0, "ECREC's steps");
    let k: U256 = [
        0x0123456789abcdef,
        0xfedcba9876543210,
        0x0f1e2d3c4b5a6978,
        0x2f1e2d3c4b5a6978,
    ];
    let first = mul(&G, &k);
    let points: Vec<u8> = words_of_point(&first)
        .iter()
        .chain(&words_of_point(&mul(&first, &k)))
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(proof.public_output[72..], points[..]);
    assert!(verifies(&proof, &elf, &words_format()));
}

/// ★ The steps of a call cross step tables: cut at 64 rows, the block's
/// steps fill as many tables as they need (more than one), each call's
/// chain running from one table into the next, and the block verifies.
#[test]
fn bn254_chains_cross_step_table_cuts() {
    let elf = asm_elf_bytes("test_bn254_mul");
    let proof = prove_with(
        &elf,
        &Deviations {
            bn254_steps_cut: Some(64),
            ..Deviations::default()
        },
    )
    .expect("the block proves");
    let steps = mul_steps();
    assert_eq!(
        proof.call_tables,
        vec![
            [CallTable::Bn254Steps.id(), steps.div_ceil(64) as u64],
            [CallTable::Bn254.id(), 1]
        ]
    );
    assert!(steps > 3 * 64, "{steps} steps cross tables");
    assert!(verifies(&proof, &elf, &words_format()));
}

/// ★ The streamed walk's bn254 budget (`bn_last_call_under_the_cap_and_first_over`):
/// `test_bn254_mul.s` makes seven calls; under a cap of one call table of 7
/// rows the block proves and verifies, under one of 6 rows it is refused
/// with the plan's message (`BN254 count is 2 — a block takes at most 1`).
/// Its steps the same way: under one step table at a cut of 64 rows it is
/// refused naming ECDAS_BN254, under as many tables as its steps fill it
/// proves.
#[test]
fn the_bn254_budget_takes_the_last_call_under_the_cap_and_refuses_the_first_over() {
    let elf = asm_elf_bytes("test_bn254_mul");
    let run = |cap: (usize, usize, usize), cut: Option<usize>| {
        prove_with(
            &elf,
            &Deviations {
                bn254_cap: Some(cap),
                bn254_steps_cut: cut,
                ..Deviations::default()
            },
        )
    };
    let refusal = |result: Result<BlockWhirProof, crate::Error>| match result {
        Err(crate::Error::InvalidTableCounts(why)) => why,
        Err(e) => panic!("not a count refusal: {e:?}"),
        Ok(_) => panic!("a run over the cap proved"),
    };
    let proof = run((7, 1, 256), None).expect("seven calls under a cap of seven");
    assert!(verifies(&proof, &elf, &words_format()));
    assert_eq!(
        refusal(run((6, 1, 256), None)),
        "BN254 count is 2 — a block takes at most 1"
    );
    let tables = mul_steps().div_ceil(64);
    let proof = run((1 << 16, 1, tables), Some(64)).expect("the steps at their cap");
    assert!(verifies(&proof, &elf, &words_format()));
    assert_eq!(
        refusal(run((1 << 16, 1, tables - 1), Some(64))),
        format!(
            "ECDAS_BN254 count is {tables} — a block takes at most {}",
            tables - 1
        )
    );
}

/// ★ A block that made bn254 calls and states no step table, or neither
/// kind's table, is refused by the bus balance alone (the CPU's calls, the
/// words' messages, the chain and the bit tickets then have no
/// counterpart); with that one check off it verifies. Its steps stated
/// without its calls are refused by the statement's rule before anything is
/// proved (`bn_steps_stated_without_calls_refused` on a block). And a call
/// row's result moved (its first limb) is refused.
/// ★ The block's own caps on a guest (`test_bn254_dense`, mode 1: a seed
/// call, then `count` calls with `K = 1`): `MAX_CALLS` calls in all run to
/// the halt on both engines, and one call more is refused at that call, by
/// name, the same on both (about 4.2 M calls a run).
#[test]
fn the_dense_guest_runs_at_the_call_cap_and_is_refused_one_over() {
    use executor::bn254::{MAX_CALLS, MAX_STEPS};
    use executor::vm::execution::{Executor, ExecutorError};
    use executor::vm::fast::FastExecutor;
    let program =
        executor::elf::Elf::load(&asm_elf_bytes("test_bn254_dense")).expect("the ELF loads");
    let input = |count: u64| {
        let count = u32::try_from(count).expect("a count the guest reads");
        [count.to_le_bytes(), 1u32.to_le_bytes()].concat()
    };
    let run = |count: u64| -> [Result<(), String>; 2] {
        let mut fast = FastExecutor::new(&program, input(count)).expect("the fast engine");
        let fast = (|| {
            while fast.resume_with_limit(1 << 20)?.is_some() {}
            Ok::<_, ExecutorError>(())
        })();
        let mut reference = Executor::new(&program, input(count)).expect("the executor");
        let reference = (|| {
            while reference.resume_with_limit(1 << 20)?.is_some() {}
            Ok::<_, ExecutorError>(())
        })();
        [fast, reference].map(|r| r.map_err(|e| format!("{e:?}")))
    };
    // The seed call (a dense scalar, its steps) and MAX_CALLS - 1 calls of K = 1.
    for r in run(MAX_CALLS - 1) {
        assert_eq!(r, Ok(()), "at the cap");
    }
    let refused = run(MAX_CALLS);
    assert_eq!(refused[0], refused[1], "both engines alike");
    let why = refused[0].clone().expect_err("one call over the cap");
    assert!(
        why.contains(&format!("OverBudget {{ calls: {}, ", MAX_CALLS + 1))
            && why.contains(&format!(
                "max_calls: {MAX_CALLS}, max_steps: {MAX_STEPS} }}"
            )),
        "{why}"
    );
}

/// A call whose result is not `[K]P` in the finish's lists (a test's fault:
/// no executor-accepted run makes one) is refused by name in a windowed
/// build, whose finish counts BITWISE's lookups before any table job: the
/// count skips the call it cannot make rows for, and the call's table job
/// names it. The guest's first call is `[1]G`, so the call table's job is
/// the one. No panic.
#[test]
fn a_moved_result_in_the_finish_is_refused_by_name() {
    let elf = asm_elf_bytes("test_bn254_mul");
    let why = match std::panic::catch_unwind(|| windowed_finish(&elf, true, None)) {
        Ok(Err(e)) => e.to_string(),
        Ok(Ok(_)) => panic!("the finish built a moved result"),
        Err(_) => panic!("the finish panicked instead of refusing"),
    };
    assert!(
        why.contains("BN254 call 0") && why.contains("the result is not P"),
        "{why}"
    );
    assert!(windowed_finish(&elf, false, None).is_ok());
}

#[test]
fn a_bn254_table_left_out_or_a_result_moved_is_refused() {
    let elf = asm_elf_bytes("test_bn254_mul");
    let fixture = windowed_build(&elf);
    for left_out in [
        vec![CallTable::Bn254Steps],
        vec![CallTable::Bn254Steps, CallTable::Bn254],
    ] {
        let mut forged = fixture.clone();
        forged
            .call_tables
            .retain(|(kind, _)| !left_out.contains(kind));
        let proof = prove_built(&elf, &mut forged).expect("the forged build proves");
        assert!(
            !verdict(&proof, &elf, VerifierChecks::ALL),
            "{left_out:?} left out"
        );
        assert!(
            verdict(
                &proof,
                &elf,
                VerifierChecks {
                    balance: false,
                    ..VerifierChecks::ALL
                }
            ),
            "{left_out:?} left out: only the balance refuses"
        );
    }
    let mut forged = fixture.clone();
    forged
        .call_tables
        .retain(|(kind, _)| *kind != CallTable::Bn254);
    match prove_built(&elf, &mut forged) {
        Err(crate::Error::InvalidTableCounts(why)) => assert_eq!(
            why,
            "ECDAS_BN254 is stated without BN254: its rows chain from its calls"
        ),
        Err(e) => panic!("{e:?}"),
        Ok(_) => panic!("the steps without their calls proved"),
    }
    let mut forged = fixture.clone();
    let (_, tables) = forged
        .call_tables
        .iter_mut()
        .find(|(kind, _)| *kind == CallTable::Bn254)
        .expect("the call table");
    let rx = crate::tables::bn254::cols::RX;
    let moved = tables[0].get_main(1, rx).canonical_u64() ^ 1;
    tables[0]
        .main_table
        .set(1, rx, crate::tables::types::FE::from(moved));
    let refused = match prove_built(&elf, &mut forged) {
        Err(_) => true,
        Ok(proof) => !verdict(&proof, &elf, VerifierChecks::ALL),
    };
    assert!(refused, "a moved result is refused");
}
