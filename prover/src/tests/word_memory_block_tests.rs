//! The word memory format on blocks. Its proof field
//! (`BlockWhirProof::word_memory`): a split and a fused proof are the bytes
//! before the field then its seven zero counts; any nonzero count on a split
//! or fused proof is refused (and verifies with the refusal taken out, so the
//! rule is what refuses it); a split or fused proof does not verify under the
//! word format. Its proofs: chip-free runs prove and verify under it (and not
//! under the split or fused format), their word tables the ones the walk
//! counts; a word row moved later is refused by the bus balance alone; a
//! hand-built proof stating a chip's table is refused by the chip rule alone.
//! Runs that call the COPY chip (memcpy and memmove, memset, the commit
//! syscall) prove and verify under it, COPY's tables COPY_W's and MEMW_W
//! taking their word accesses; a COPY_W row moved later is refused by the
//! bus balance alone. Runs that call keccak256 and ECREC prove and verify
//! under it. A forger's block under the 32-bit register tokens is refused
//! by the retired-table rule alone; PAGE_W's preprocessed columns, private
//! pages and the prepared tables' dense arm hold on real proofs; word
//! families cut into several tables prove.
//! The proving tests run where a block can be proved (the box's lib run and
//! CI). The word format's statement checks on hand-built statements are
//! `tables::word_memory_tests`', its walk's on the builders' traces
//! `tables::trace_builder::word_walk_tests`'.

use crate::block_whir::{
    self, BlockFormat, BlockWhirProof, CHIP_COUNTS_UNCHECKED, Deviations, WORD_COUNTS_UNCHECKED,
    prove_block_whir_with, verify_block_whir,
};
use crate::tables::MaxRowsConfig;
use crate::tables::fused_memory::MemoryFormat;
use crate::test_utils::asm_elf_bytes;
use stark::multilinear_table::batched::VerifierChecks;
use stark::proof::options::ProofOptions;

/// The production format with `memory`'s loads and stores, its pages one
/// table a page (the page-run tests below name their runs).
fn format(memory: MemoryFormat) -> BlockFormat {
    BlockFormat::production()
        .with_memory(memory)
        .with_page_run(0)
}

/// `elf` proved as a streamed block under `format`.
fn prove(elf: &[u8], format: &BlockFormat) -> BlockWhirProof {
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    prove_block_whir_with(
        elf,
        &[],
        &ProofOptions::default_test_options(),
        format,
        &options,
        &Deviations::default(),
    )
    .expect("prove")
    .0
}

fn verifies(proof: &BlockWhirProof, elf: &[u8], format: &BlockFormat) -> bool {
    verify_block_whir(proof, elf, &ProofOptions::default_test_options(), format).unwrap_or(false)
}

/// [`BlockWhirProof`] as it was before the word memory format: every field
/// but the last, in its order.
#[derive(rkyv::Archive, rkyv::Serialize)]
struct BeforeWords {
    proof: stark::multilinear_table::MultiProof<crate::test_utils::F, crate::test_utils::E>,
    table_num_vars: Vec<u8>,
    runtime_page_ranges: Vec<crate::RuntimePageRange>,
    table_counts: crate::TableCounts,
    public_output: Vec<u8>,
    num_private_input_pages: usize,
    groups: Vec<Vec<u32>>,
    prepared:
        Vec<multilinear::stacked_eval::StackedProof<crate::test_utils::F, crate::test_utils::E>>,
    argues: Vec<stark::multilinear_table::BatchedArgue<crate::test_utils::E>>,
    commit_ood: Vec<math::field::element::FieldElement<crate::test_utils::E>>,
    fused_memory: [u64; 2],
}

impl BeforeWords {
    fn of(proof: &BlockWhirProof) -> Self {
        let p = proof.clone();
        Self {
            proof: p.proof,
            table_num_vars: p.table_num_vars,
            runtime_page_ranges: p.runtime_page_ranges,
            table_counts: p.table_counts,
            public_output: p.public_output,
            num_private_input_pages: p.num_private_input_pages,
            groups: p.groups,
            prepared: p.prepared,
            argues: p.argues,
            commit_ood: p.commit_ood,
            fused_memory: p.fused_memory,
        }
    }
}

/// Each proof covers the word-count wire layout and its cross-format refusal.
mod split_and_fused_block_proofs {
    use super::MemoryFormat;

    macro_rules! cases {
        ($name:ident) => {
            mod $name {
                #[test]
                fn split() {
                    super::super::assert_split_or_fused_block(
                        stringify!($name),
                        super::MemoryFormat::Split,
                    );
                }

                #[test]
                fn fused() {
                    super::super::assert_split_or_fused_block(
                        stringify!($name),
                        super::MemoryFormat::Fused,
                    );
                }
            }
        };
    }

    cases!(fused_mem_cases);
    cases!(test_commit_split);
    cases!(test_keccak256);
    cases!(test_ecrec);
}

fn assert_split_or_fused_block(name: &str, memory: MemoryFormat) {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let elf = asm_elf_bytes(name);
    let f = format(memory);
    let proof = prove(&elf, &f);
    assert_split_or_fused_wire_bytes(name, memory, &proof);
    assert!(verifies(&proof, &elf, &f), "{name} {memory:?}");
    if name == "fused_mem_cases" {
        assert_unbound_word_counts_refused(&proof, &elf, &f);
    }
    let refused = verify_block_whir(
        &proof,
        &elf,
        &ProofOptions::default_test_options(),
        &format(MemoryFormat::Words),
    );
    let why = match (name, memory) {
        ("fused_mem_cases", MemoryFormat::Split) => "states no LOAD table",
        ("fused_mem_cases", MemoryFormat::Fused) => "states no fused table",
        _ => "the word memory format states no",
    };
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(w)) if w.contains(why)),
        "{name} {memory:?}: {refused:?}"
    );
}

/// The split or fused proof appends 56 zero bytes of word counts to the
/// previous wire format, then the call tables' list head (none stated).
/// Moving a group index changes the prefix.
fn assert_split_or_fused_wire_bytes(name: &str, memory: MemoryFormat, proof: &BlockWhirProof) {
    if name != "fused_mem_cases" {
        let c = &proof.table_counts;
        assert!(
            c.copy + c.keccak + c.ecrec > 0,
            "{name}: COPY, KECCAK or ECREC tables, the chips' own"
        );
    }
    assert_eq!(proof.word_memory, [0; 7], "{memory:?}");
    let all = rkyv::to_bytes::<rkyv::rancor::Error>(proof).expect("serialize");
    let now = crate::tests::block_whir_tests::before_call_tables(proof, &all)
        .unwrap_or_else(|| panic!("{memory:?}: no call table stated"));
    let before = rkyv::to_bytes::<rkyv::rancor::Error>(&BeforeWords::of(proof)).expect("serialize");
    assert_eq!(now.len(), before.len() + 56, "{memory:?}: 56 bytes after");
    assert_eq!(
        &now[..before.len()],
        &before[..],
        "{memory:?}: the bytes before"
    );
    assert_eq!(
        &now[before.len()..],
        &[0u8; 56],
        "{memory:?}: the counts, zero"
    );
    // The comparison's mutant: a proof with one byte moved before the
    // counts is not the struct before them, the counts still zero.
    let mut moved = proof.clone();
    moved.groups[0][0] ^= 1;
    let moved_all = rkyv::to_bytes::<rkyv::rancor::Error>(&moved).expect("serialize");
    let moved_now = crate::tests::block_whir_tests::before_call_tables(&moved, &moved_all)
        .expect("no call table stated");
    assert_eq!(
        moved_now.len(),
        now.len(),
        "{memory:?}: the moved proof's length"
    );
    assert_ne!(
        &moved_now[..before.len()],
        &before[..],
        "{memory:?}: a moved byte parts the prefix"
    );
    assert_eq!(&moved_now[before.len()..], &[0u8; 56], "{memory:?}");
}

/// ★ A split or fused proof stating word tables is refused: the counts are
/// absorbed nowhere under those formats, so no value may ride in a proof. One
/// family at 1, and one at `2^32 − 1`, on an honest proof are each refused;
/// with the refusal taken out (a control mutant) each verifies, the counts
/// unbound.
fn assert_unbound_word_counts_refused(honest: &BlockWhirProof, elf: &[u8], format: &BlockFormat) {
    for stated in [
        [1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, u64::from(u32::MAX)],
    ] {
        let mut forged = honest.clone();
        forged.word_memory = stated;
        assert!(
            !verifies(&forged, elf, format),
            "{:?} {stated:?} refused",
            format.memory
        );
        WORD_COUNTS_UNCHECKED.with(|c| c.set(true));
        let control = verifies(&forged, elf, format);
        WORD_COUNTS_UNCHECKED.with(|c| c.set(false));
        assert!(
            control,
            "{:?} {stated:?}: without the refusal it verifies",
            format.memory
        );
    }
}

fn word_build(elf: &[u8], format: &BlockFormat) -> crate::tables::trace_builder::Traces {
    word_build_with(elf, format, &[])
}

/// [`word_build`] of a run given `private` input.
fn word_build_with(
    elf: &[u8],
    format: &BlockFormat,
    private: &[u8],
) -> crate::tables::trace_builder::Traces {
    word_build_rows(elf, format, private, &MaxRowsConfig::small(), 1000)
}

/// [`word_build_with`] with its tables at most `max_rows` rows, walked in
/// windows of `window` cycles.
fn word_build_rows(
    elf: &[u8],
    format: &BlockFormat,
    private: &[u8],
    max_rows: &MaxRowsConfig,
    window: usize,
) -> crate::tables::trace_builder::Traces {
    use crate::tables::trace_builder::WindowedTraceBuilder;
    use crate::tables::trace_builder::in_row_forgery_tests::with_verifier_files;
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let logs = executor::vm::execution::Executor::new(&program, private.to_vec())
        .expect("the executor")
        .run()
        .expect("the run")
        .logs;
    let mut builder = WindowedTraceBuilder::new(&program, private, max_rows)
        .and_then(|b| b.register_format(format.registers))
        .and_then(|b| b.memw_aligned_order(format.memw_aligned))
        .map(|b| b.keccak_rnd_form(format.keccak_rnd))
        .map(|b| b.ecdas_form(format.ecdas))
        .and_then(|b| b.memory_format(format.memory))
        .and_then(|b| b.page_run_log2(format.page_run_log2))
        .expect("the builder");
    let body = logs.len() - 1;
    let cut = body - body % window;
    let mut chunks = Vec::new();
    for w in logs[..cut].chunks(window) {
        chunks.extend(builder.push(w).expect("a window"));
    }
    let mut traces = builder.finish(&logs[cut..]).expect("the last window");
    traces
        .insert_streamed(chunks)
        .expect("every chunk has a placeholder");
    if format.registers == crate::tables::register::RegisterFormat::InRow {
        with_verifier_files(&program, &mut traces);
    }
    traces
}

/// `traces` proved as a block under `format`: the prover takes any trace.
fn prove_built(
    elf: &[u8],
    traces: &mut crate::tables::trace_builder::Traces,
    format: &BlockFormat,
) -> Result<BlockWhirProof, crate::Error> {
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    prove_built_with(elf, traces, format, &options)
}

/// [`prove_built`] under `options`.
fn prove_built_with(
    elf: &[u8],
    traces: &mut crate::tables::trace_builder::Traces,
    format: &BlockFormat,
    options: &block_whir::BlockOptions,
) -> Result<BlockWhirProof, crate::Error> {
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let mut stamps = block_whir::BlockStamps::default();
    block_whir::prove_traces(
        &program,
        elf,
        traces,
        &ProofOptions::default_test_options(),
        format,
        options,
        &Deviations::default(),
        true,
        &|_, _| {},
        &mut stamps,
    )
}

/// The verifier's verdict on `proof` under `format` and `checks`.
fn verdict(
    proof: &BlockWhirProof,
    elf: &[u8],
    format: &BlockFormat,
    checks: VerifierChecks,
) -> Result<Result<(), block_whir::BlockRefusal>, String> {
    block_whir::verify_block_whir_traced(
        proof,
        elf,
        &ProofOptions::default_test_options(),
        format,
        false,
        checks,
    )
    .map_err(|e| format!("{e:?}"))
}

/// ★ Word blocks prove and verify: every chip-free program, proved as a
/// streamed block under the word memory format (the production register
/// format and MEMW_A order; the prove's own walk, record mode and walkers),
/// verifies under it and under neither the split nor the fused format. No
/// retired table is stated and no fused or MEMW_W table; the word tables are
/// the ones the walk makes of the run (each family's count the windowed
/// build's), so every load and store is one row of one of them; on
/// `fused_mem_cases` every CPU family holds a table.
fn assert_word_block_verifies(name: &str) {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes(name);
    let proof = prove(&elf, &words);
    assert!(verifies(&proof, &elf, &words), "{name}");
    // Under the split and fused formats the word counts are absorbed
    // nowhere: refused by that rule (every program here holds a word
    // table but `all_instructions_64`, which loads and stores nothing).
    for other in [MemoryFormat::Split, MemoryFormat::Fused] {
        let refused = verify_block_whir(
            &proof,
            &elf,
            &ProofOptions::default_test_options(),
            &format(other),
        );
        let by_rule = matches!(
            &refused,
            Err(crate::Error::InvalidTableCounts(w)) if w.contains("states no word table")
        );
        assert!(
            by_rule || (proof.word_memory == [0; 7] && !matches!(refused, Ok(true))),
            "{name}: under {other:?}: {refused:?}"
        );
    }
    let c = &proof.table_counts;
    assert_eq!(
        (c.load, c.store, c.memw, c.memw_aligned),
        (0, 0, 0, 0),
        "{name}: no retired table"
    );
    assert_eq!(proof.fused_memory, [0, 0], "{name}");
    assert_eq!(proof.word_memory[6], 0, "{name}: no MEMW_W");
    let built = word_build(&elf, &words).word_counts().map(|n| n as u64);
    assert_eq!(proof.word_memory, built, "{name}: the walk's word tables");
    if name == "fused_mem_cases" {
        assert!(
            proof.word_memory[..6].iter().all(|&n| n > 0),
            "{name}: {:?}",
            proof.word_memory
        );
    }
    println!("WORD BLOCK {name}: word tables {:?}", proof.word_memory);
}

mod a_word_block_proves_and_verifies {
    macro_rules! cases {
        ($($name:ident),+ $(,)?) => {
            $(
                #[test]
                fn $name() {
                    super::assert_word_block_verifies(stringify!($name));
                }
            )+
        };
    }

    cases!(
        fused_mem_cases,
        cross_4gib,
        all_loadstore_32,
        all_instructions_64,
        misalign_ld,
        misalign_lh,
        misalign_lhu,
        misalign_lw,
        misalign_lwu,
        misalign_sd,
        misalign_sh,
        misalign_sw,
    );
}

/// The honest build verifies. Each edited word family still produces a proof
/// that the verifier refuses by the bus balance alone.
mod a_word_block_with_a_moved_word_row_is_refused_by_the_balance_alone {
    use super::*;
    use crate::tables::{mem_load2w, mem_load8, mem_loadw, mem_store2w, mem_store8, mem_storew};

    #[test]
    fn honest() {
        let words = format(MemoryFormat::Words);
        let elf = asm_elf_bytes("fused_mem_cases");
        let mut honest = word_build(&elf, &words);
        let proof = prove_built(&elf, &mut honest, &words).expect("the honest build proves");
        assert!(verifies(&proof, &elf, &words), "the honest build verifies");
    }

    macro_rules! cases {
        ($($family:ident = $index:literal),+ $(,)?) => {
            $(
                #[test]
                fn $family() {
                    super::assert_moved_word_row_refused($index, $family::cols::TIMESTAMP);
                }
            )+
        };
    }

    cases!(
        mem_load8 = 0,
        mem_store8 = 1,
        mem_loadw = 2,
        mem_storew = 3,
        mem_load2w = 4,
        mem_store2w = 5,
    );
}

fn assert_moved_word_row_refused(family: usize, ts: usize) {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let mut forged = word_build(&elf, &words);
    let table = &mut forged.word_tables[family][0];
    let moved = table.get_main(0, ts).canonical_u64() + 16;
    table
        .main_table
        .set(0, ts, crate::tables::types::FE::from(moved));
    let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
    let all = verdict(&proof, &elf, &words, VerifierChecks::ALL);
    let off = verdict(
        &proof,
        &elf,
        &words,
        VerifierChecks {
            balance: false,
            ..VerifierChecks::ALL
        },
    );
    let named = matches!(
        &all,
        Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
    );
    assert!(
        named && matches!(&off, Ok(Ok(()))),
        "{}: every check {all:?} · without the balance {off:?}",
        block_whir::WORD_TABLES[family]
    );
}

/// ★ A hand-built word block stating the table of a chip the format takes no
/// call of yet is refused by the chip rule alone: an honest chip-free build
/// with one HINT table of padding rows added (every interaction at
/// multiplicity zero, so every bus still balances) proves, and the verifier
/// refuses it for stating HINT; with the chip rule taken out (a control
/// mutant) it verifies. The verifier does not leave such a chip's table under
/// the word format to the bus.
#[test]
fn a_word_block_stating_a_chip_table_is_refused_by_the_chip_rule_alone() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let mut forged = word_build(&elf, &words);
    forged.hints = vec![crate::tables::hint::generate_hint_trace(&[])];
    let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
    assert_eq!(
        proof.table_counts.hint, 1,
        "the proof states one HINT table"
    );
    let refused = verify_block_whir(&proof, &elf, &ProofOptions::default_test_options(), &words);
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why)) if why.contains("no HINT table")),
        "refused by the chip rule: {refused:?}"
    );
    CHIP_COUNTS_UNCHECKED.with(|c| c.set(true));
    let control = verifies(&proof, &elf, &words);
    CHIP_COUNTS_UNCHECKED.with(|c| c.set(false));
    assert!(control, "without the chip rule the forged block verifies");
}

/// ★ A hand-built word block stating a call table whose kind has not landed
/// is refused by the call-table rule alone: an honest chip-free build with
/// one stand-in table of padding rows added as the BLAKE2B kind's (the
/// stand-in AIR is HINT's under the kind's name, every interaction at
/// multiplicity zero, so every bus still balances) is refused by the prover
/// by name, proves with the rule taken out, and the verifier refuses it by
/// name; with the rule taken out (the control mutant) it verifies. The
/// verifier leaves no stated kind's table to the bus.
#[test]
fn a_word_block_stating_a_call_table_is_refused_by_the_call_rule_alone() {
    use crate::call_tables::{CALL_TABLES_UNCHECKED, CallTable};
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let mut forged = word_build(&elf, &words);
    forged.call_tables = vec![(
        CallTable::Blake2b,
        vec![crate::tables::hint::generate_hint_trace(&[])],
    )];
    let why = "the word memory format takes no BLAKE2B call yet: no BLAKE2B table, not 1";
    let refused = prove_built(&elf, &mut forged, &words);
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(w)) if w == why),
        "the prover refuses it by the call-table rule: {:?}",
        refused.err()
    );
    assert_eq!(
        forged.call_tables.len(),
        1,
        "the refusal left the build as it was"
    );
    CALL_TABLES_UNCHECKED.with(|c| c.set(true));
    let proof = prove_built(&elf, &mut forged, &words);
    CALL_TABLES_UNCHECKED.with(|c| c.set(false));
    let proof = proof.expect("the forged build proves under the mutant");
    assert_eq!(proof.call_tables, vec![[CallTable::Blake2b.id(), 1]]);
    let refused = verify_block_whir(&proof, &elf, &ProofOptions::default_test_options(), &words);
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why))
            if why == "the word memory format takes no BLAKE2B call yet: no BLAKE2B table, not 1"),
        "refused by the call-table rule: {refused:?}"
    );
    CALL_TABLES_UNCHECKED.with(|c| c.set(true));
    let control = verifies(&proof, &elf, &words);
    CALL_TABLES_UNCHECKED.with(|c| c.set(false));
    assert!(
        control,
        "without the call-table rule the forged block verifies"
    );
}

/// ★ The verifier's copy of a table's preprocessed columns is as long as the
/// AIR DECLARES, never as long as the list the AIR hands: an AIR with no
/// preprocessed columns and one that hands what it declares (SHA256_K's two)
/// pass; one that declares a column by count alone (no column builder: it
/// hands none) and one that hands more than it declares are refused by name.
#[test]
fn the_verifiers_preprocessed_columns_are_the_airs_declared_count() {
    use crate::multilinear_prove::verifier_preprocessed_mles;
    use crate::tables::types::FE;
    let opts = ProofOptions::default_test_options();
    let hint = || crate::test_utils::create_hint_air(&opts);
    let plain = verifier_preprocessed_mles(&hint()).expect("no columns declared, none handed");
    assert!(plain.is_empty());
    let k = crate::tables::sha256::k_air(&opts);
    assert_eq!(
        verifier_preprocessed_mles(&k).map(|c| c.len()).ok(),
        Some(2),
        "SHA256_K hands the two columns it declares"
    );
    let count_alone = hint().with_preprocessed([0u8; 32], 1);
    let refused = verifier_preprocessed_mles(&count_alone).map(|c| c.len());
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why))
            if why == "HINT: the AIR declares 1 preprocessed columns and hands 0"),
        "a count with no columns: {refused:?}"
    );
    let two: std::sync::Arc<dyn Fn() -> Vec<Vec<FE>> + Send + Sync> =
        std::sync::Arc::new(|| vec![vec![FE::zero(); 4], vec![FE::zero(); 4]]);
    let more = hint().with_preprocessed_columns([0u8; 32], 1, two);
    let refused = verifier_preprocessed_mles(&more).map(|c| c.len());
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why))
            if why == "HINT: the AIR declares 1 preprocessed columns and hands 2"),
        "more columns than declared: {refused:?}"
    );
}

/// ★ A hand-built word block whose call table's AIR declares a preprocessed
/// column by count alone (no column builder, so it hands the verifier no copy)
/// is refused by the block verifier by name, before any proof byte is read:
/// the stand-in table of the BLAKE2B kind (HINT's AIR under the kind's name,
/// under the call-table control mutant so the kind is taken) declaring one
/// fixed column proves, and the verifier refuses it for the column it was
/// not handed. Taken as handed, the statement would check no column and the
/// table's "fixed" column would be the prover's (the mutant run with the
/// declared-count check taken out verifies this proof).
#[test]
fn a_call_table_declaring_fixed_columns_it_does_not_hand_is_refused() {
    use crate::call_tables::{CALL_TABLES_UNCHECKED, CallTable, STAND_IN_DECLARED};
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let mut forged = word_build(&elf, &words);
    forged.call_tables = vec![(
        CallTable::Blake2b,
        vec![crate::tables::hint::generate_hint_trace(&[])],
    )];
    CALL_TABLES_UNCHECKED.with(|c| c.set(true));
    STAND_IN_DECLARED.with(|c| c.set(Some(1)));
    let proof = prove_built(&elf, &mut forged, &words);
    let opts = ProofOptions::default_test_options();
    let verdict = match &proof {
        Ok(proof) => Some(verify_block_whir(proof, &elf, &opts, &words)),
        Err(_) => None,
    };
    STAND_IN_DECLARED.with(|c| c.set(None));
    CALL_TABLES_UNCHECKED.with(|c| c.set(false));
    let proof = proof.expect("the stand-in declaring a fixed column proves");
    assert_eq!(proof.call_tables, vec![[CallTable::Blake2b.id(), 1]]);
    let verdict = verdict.expect("verified");
    assert!(
        matches!(&verdict, Err(crate::Error::InvalidTableCounts(why))
            if why == "BLAKE2B[0]: the AIR declares 1 preprocessed columns and hands 0"),
        "refused by the declared count: {verdict:?}"
    );
}

/// ★ A word block that makes no call-table call commits what it committed
/// before the call tables: proved twice by this build from the same run, once
/// under the statement before them (`STATEMENT_BEFORE_CALL_TABLES`: the
/// `…_V2` tag, no call-table words) and once under today's, the two proofs
/// state the same tables, heights, groups, counts and output and commit the
/// same roots and the same commit-time answers (drawn from the roots alone);
/// only the statement (the tag and the two words `[CALLTABS, 0]`) differs,
/// and so the arguments, whose challenges follow it. Each verifies under its
/// own statement and is refused under the other's.
#[test]
fn a_call_free_word_block_commits_what_it_did_before_the_call_tables() {
    use crate::block_whir::STATEMENT_BEFORE_CALL_TABLES;
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let old_statement = |on: bool| STATEMENT_BEFORE_CALL_TABLES.with(|c| c.set(on));
    let now = prove_built(&elf, &mut word_build(&elf, &words), &words).expect("today's proves");
    old_statement(true);
    let old = prove_built(&elf, &mut word_build(&elf, &words), &words);
    let old_verifies = old.as_ref().is_ok_and(|old| verifies(old, &elf, &words));
    let now_under_old = verifies(&now, &elf, &words);
    old_statement(false);
    let old = old.expect("the old statement's proves");
    assert!(verifies(&now, &elf, &words), "today's verifies");
    assert!(old_verifies, "the old statement's verifies under it");
    assert!(!now_under_old, "today's is refused under the old statement");
    assert!(
        !verifies(&old, &elf, &words),
        "the old statement's is refused today"
    );

    assert!(now.call_tables.is_empty() && old.call_tables.is_empty());
    assert_eq!(
        old.table_num_vars, now.table_num_vars,
        "the tables' heights"
    );
    assert_eq!(old.groups, now.groups, "the groups");
    assert_eq!(
        format!("{:?}", old.table_counts),
        format!("{:?}", now.table_counts),
        "the counts"
    );
    assert_eq!(old.word_memory, now.word_memory, "the word tables");
    assert_eq!(old.fused_memory, now.fused_memory);
    assert_eq!(old.public_output, now.public_output);
    assert_eq!(old.proof.roots, now.proof.roots, "the committed roots");
    // Each group's commit-time answers are drawn from its own roots alone
    // (`stark::multilinear_block::commit_ood_point`), never the statement.
    assert_eq!(old.commit_ood, now.commit_ood, "the commit-time answers");
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(&p.argues)
            .expect("serialize")
            .to_vec()
    };
    assert!(
        !now.argues.is_empty(),
        "the production format argues by group"
    );
    assert_ne!(
        bytes(&old),
        bytes(&now),
        "the arguments after the statement"
    );
}

fn rust_elf_bytes(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../executor/program_artifacts/rust")
        .join(format!("{name}.elf"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// ★ Word blocks that call the COPY chip prove and verify: each run, proved
/// as a streamed block under the word memory format, verifies under it and
/// under neither the split nor the fused format; it states COPY_W tables in
/// COPY's place and MEMW_W tables (the walk's count), no retired or fused
/// table; and its public output is the run's.
mod a_word_block_calling_the_copy_chip_proves_and_verifies {
    macro_rules! cases {
        ($load:ident: $($name:ident),+ $(,)?) => {
            $(
                #[test]
                fn $name() {
                    let name = stringify!($name);
                    super::assert_copy_block_verifies(name, &super::$load(name));
                }
            )+
        };
    }

    cases!(asm_elf_bytes: test_copy_ecalls, copy_4gib, test_copy_overlaps, test_commit_split);
    cases!(rust_elf_bytes: dma_memcpy_cases, dma_memmove_cases, dma_memset_cases, commit);
}

fn assert_copy_block_verifies(name: &str, elf: &[u8]) {
    let words = format(MemoryFormat::Words);
    let proof = prove(elf, &words);
    assert!(verifies(&proof, elf, &words), "{name}");
    for other in [MemoryFormat::Split, MemoryFormat::Fused] {
        assert!(
            !verifies(&proof, elf, &format(other)),
            "{name}: verifies under {other:?}"
        );
    }
    let c = &proof.table_counts;
    assert_eq!(
        (c.load, c.store, c.memw, c.memw_aligned),
        (0, 0, 0, 0),
        "{name}: no retired table"
    );
    assert_eq!(proof.fused_memory, [0, 0], "{name}");
    assert!(
        c.copy > 0 && proof.word_memory[6] > 0,
        "{name}: COPY_W and MEMW_W"
    );
    let build = word_build(elf, &words);
    assert_eq!(
        proof.word_memory,
        build.word_counts().map(|n| n as u64),
        "{name}: the walk's word tables"
    );
    assert_eq!(
        proof.public_output, build.public_output_bytes,
        "{name}: the run's public output"
    );
    println!(
        "WORD COPY BLOCK {name}: COPY_W tables {}, word tables {:?}, output {} bytes",
        c.copy,
        proof.word_memory,
        proof.public_output.len()
    );
}

/// ★ A word block whose first COPY_W row is moved four cycles later (its
/// call, its chain and its word messages then name no one's), proved from the
/// built traces, is refused by the bus balance, and verifies with that one
/// check off: no constraint reads the call's timestamp. The honest build
/// proves and verifies.
#[test]
fn a_word_block_with_a_moved_copy_row_is_refused_by_the_balance_alone() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("test_copy_ecalls");
    let mut honest = word_build(&elf, &words);
    let proof = prove_built(&elf, &mut honest, &words).expect("the honest build proves");
    assert!(verifies(&proof, &elf, &words), "the honest build verifies");
    let mut forged = word_build(&elf, &words);
    let ts = crate::tables::copy_w::cols::TIMESTAMP;
    let table = &mut forged.copies[0];
    let moved = table.get_main(0, ts).canonical_u64() + 16;
    table
        .main_table
        .set(0, ts, crate::tables::types::FE::from(moved));
    let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
    let all = verdict(&proof, &elf, &words, VerifierChecks::ALL);
    let off = verdict(
        &proof,
        &elf,
        &words,
        VerifierChecks {
            balance: false,
            ..VerifierChecks::ALL
        },
    );
    assert!(
        matches!(
            &all,
            Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
        ),
        "every check: {all:?}"
    );
    assert!(matches!(&off, Ok(Ok(()))), "without the balance: {off:?}");
}

/// ★ Word blocks that call keccak256 and ECREC prove and verify: each run (an
/// asm program of every keccak256 shape, one of ECREC calls with aligned
/// operands), proved as a streamed block under the word memory format,
/// verifies under it and under neither the split nor the fused format; it
/// states KECCAK_W or ECREC_W tables in their chips' places and MEMW_W tables
/// (the walk's count), no retired or fused table; and its public output is
/// the run's.
mod a_word_block_calling_keccak256_and_ecrec_proves_and_verifies {
    #[test]
    fn keccak256() {
        super::assert_word_chip_block_verifies("test_keccak256");
    }

    #[test]
    fn ecrec() {
        let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
        super::assert_word_chip_block_verifies("test_ecrec");
    }
}

fn assert_word_chip_block_verifies(name: &str) {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes(name);
    let proof = prove(&elf, &words);
    assert!(verifies(&proof, &elf, &words), "{name}");
    for other in [MemoryFormat::Split, MemoryFormat::Fused] {
        assert!(
            !verifies(&proof, &elf, &format(other)),
            "{name}: verifies under {other:?}"
        );
    }
    let c = &proof.table_counts;
    assert_eq!(
        (c.load, c.store, c.memw, c.memw_aligned),
        (0, 0, 0, 0),
        "{name}: no retired table"
    );
    assert_eq!(proof.fused_memory, [0, 0], "{name}");
    assert!(
        (c.keccak > 0 || c.ecrec > 0) && proof.word_memory[6] > 0,
        "{name}: KECCAK_W or ECREC_W, and MEMW_W"
    );
    let build = word_build(&elf, &words);
    assert_eq!(
        proof.word_memory,
        build.word_counts().map(|n| n as u64),
        "{name}: the walk's word tables"
    );
    assert_eq!(
        proof.public_output, build.public_output_bytes,
        "{name}: the run's public output"
    );
    println!(
        "WORD CHIP BLOCK {name}: KECCAK_W {} ECREC_W {} ECDAS {}, word tables {:?}, output {} bytes",
        c.keccak,
        c.ecrec,
        c.ecdas,
        proof.word_memory,
        proof.public_output.len()
    );
}

/// One input case of the `ecrecover_cases` guest
/// (`executor/programs/rust/ecrecover_cases`): its operands aligned, the
/// recovery id, then `r`, `s` and the hash `z`, 32 bytes big-endian each.
fn ecrecover_case(recid: u8, r: [u8; 32], s: [u8; 32], z: [u8; 32]) -> Vec<u8> {
    let mut case = vec![0, recid];
    for value in [r, s, z] {
        case.extend_from_slice(&value);
    }
    case
}

/// `case` with its operands placed `shift` bytes past an 8-aligned address: the
/// provider copies them to an aligned place before the ECREC call.
fn shifted(mut case: Vec<u8>, shift: u8) -> Vec<u8> {
    case[0] = shift;
    case
}

/// A 32-byte big-endian value with `low` in its last byte.
fn be_small(low: u8) -> [u8; 32] {
    let mut value = [0u8; 32];
    value[31] = low;
    value
}

/// A 32-byte value from 64 hex digits.
fn hex32(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

/// The curve order N, big-endian.
const ORDER_BE: &str = "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141";

/// A fixed valid signature (the first of [`super::ecrec_tests`]' vectors): `r`,
/// `s`, the hash, and its key's x and y, big-endian, the parity of R's y 0.
const VALID_SIGNATURE: [&str; 5] = [
    "3284bae4a1b693dfbe8ac67400e4891f3b53681c5159a315561051f3d2c57139",
    "97d4b2f2f728a54ed562a12237f6b11d32d626e7fcc24c3470b0729e095bd057",
    "c0ffee0011223344556677889900aabbccddeeff00112233445566778899aabb",
    "8733750fdf82edb525a2c9f9d201ad1b26e163b8093f3c8f6eb83377d157edb2",
    "ce023840e38085bfcf2b27bd66be6a877f0ec281b073ca0f9ab31cfc0733b62a",
];

/// [`VALID_SIGNATURE`]'s address hash: keccak256 of its key `x ‖ y`.
fn valid_signature_address() -> [u8; 32] {
    use tiny_keccak::{Hasher, Keccak};
    let mut keccak = Keccak::v256();
    keccak.update(&hex32(VALID_SIGNATURE[3]));
    keccak.update(&hex32(VALID_SIGNATURE[4]));
    let mut out = [0u8; 32];
    keccak.finalize(&mut out);
    out
}

/// [`VALID_SIGNATURE`] as an `ecrecover_cases` case.
fn valid_signature_case() -> Vec<u8> {
    let [r, s, z, ..] = VALID_SIGNATURE.map(hex32);
    ecrecover_case(0, r, s, z)
}

/// `r = 5`, no curve point's x (`5³ + 7` is a non-residue mod p, the smallest
/// such x), with `s = 1`: the ECREC call proves that no key exists (status 2),
/// the software path's `RecoveryFailed`.
fn not_a_curve_x_case() -> Vec<u8> {
    ecrecover_case(0, be_small(5), be_small(1), be_small(0x42))
}

/// The signing payload of a plain transfer, encoded by hand (the executor's
/// `test_ecrecover_cases` and the provider's tests hold the same bytes): the
/// EIP-1559 type byte, then the RLP list [chain id 1, nonce 0, tip 1 gwei, fee
/// cap 30 gwei, gas 21,000, to 0x11…11, value 1 ether, no data, no access list].
#[cfg(feature = "test-security")]
const TRANSFER_PAYLOAD: [u8; 50] = [
    0x02, 0xf0, 0x01, 0x80, 0x84, 0x3b, 0x9a, 0xca, 0x00, 0x85, 0x06, 0xfc, 0x23, 0xac, 0x00, 0x82,
    0x52, 0x08, 0x94, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
    0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x88, 0x0d, 0xe0, 0xb6, 0xb3, 0xa7, 0x64, 0x00, 0x00,
    0x80, 0xc0,
];

/// Keccak-256 of the concatenated `parts`.
#[cfg(feature = "test-security")]
fn keccak(parts: &[&[u8]]) -> [u8; 32] {
    use tiny_keccak::{Hasher, Keccak};
    let mut keccak = Keccak::v256();
    for part in parts {
        keccak.update(part);
    }
    let mut out = [0u8; 32];
    keccak.finalize(&mut out);
    out
}

/// 32 big-endian bytes of a value below 2^256.
#[cfg(feature = "test-security")]
fn be32_of(v: &num_bigint::BigUint) -> [u8; 32] {
    let mut out = [0u8; 32];
    let b = v.to_bytes_be();
    out[32 - b.len()..].copy_from_slice(&b);
    out
}

/// `k·G` for `0 < k < N`, big-endian `x` and `y`.
#[cfg(feature = "test-security")]
fn times_g(k: &num_bigint::BigUint) -> ([u8; 32], [u8; 32]) {
    let mut k_le = be32_of(k);
    k_le.reverse();
    let (gx, gy) = ecsm::generator_le();
    let (_, mut x, mut y) = ecsm::ecdas_chain(&k_le, &gx, &gy).expect("k·G");
    x.reverse();
    y.reverse();
    (x, y)
}

/// The transfer of [`TRANSFER_PAYLOAD`] signed by a key chosen from its hash so
/// that its two chain points are equal (`u1·G = u2·R`): z = keccak(payload),
/// R = k·G, `d = −2·z/r`, `s = (z + r·d)/k = −z/k`, flipped to low s as a
/// transaction's must be. The ECREC call computes its key with the doubling
/// finishing row. The case, and the sender's address hash (keccak of `d·G`).
#[cfg(feature = "test-security")]
fn doubling_key_transfer_case() -> (Vec<u8>, [u8; 32]) {
    use num_bigint::BigUint;
    let n = BigUint::from_bytes_be(&hex32(ORDER_BE));
    let inv = |v: &BigUint| v.modpow(&(&n - BigUint::from(2u8)), &n);
    let hash = keccak(&[&TRANSFER_PAYLOAD]);
    let z = BigUint::from_bytes_be(&hash) % &n;
    let k = BigUint::from(0x5eed_0bad_c0de_0001u64);
    let (rx, ry) = times_g(&k);
    let r = BigUint::from_bytes_be(&rx);
    assert!(r < n, "R.x is below N");
    let d = (&n - (&z * 2u8) % &n) * inv(&r) % &n;
    let mut s = inv(&k) * ((&z + &r * &d) % &n) % &n;
    let mut parity = ry[31] & 1;
    if s > &n >> 1u32 {
        s = &n - &s;
        parity ^= 1;
    }
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rx);
    sig[32..].copy_from_slice(&be32_of(&s));
    let (qx, qy) = times_g(&d);
    assert_eq!(
        ecsm::ecrec_answer(&sig, &hash, parity),
        ecsm::EcrecAnswer::Key(qx, qy),
        "the key is d·G"
    );
    assert!(
        ecsm::compute_ecrec_witness(&sig, &hash, parity).dbl,
        "equal chain points: the finishing row doubles"
    );
    (
        ecrecover_case(parity, rx, be32_of(&s), hash),
        keccak(&[&qx, &qy]),
    )
}

/// A signature whose two chain points are opposite (`u1·G = −u2·R`, the key at
/// infinity): R = k·G, `z = k·s` (mod N). The ECREC call proves that no key
/// exists (status 2), the software path's `RecoveryFailed`.
#[cfg(feature = "test-security")]
fn opposite_points_case() -> Vec<u8> {
    use num_bigint::BigUint;
    let n = BigUint::from_bytes_be(&hex32(ORDER_BE));
    let (k, s) = (
        BigUint::from(0x0bad_f00d_1337_cafeu64),
        BigUint::from(0x1234_5678_9abc_def1u64),
    );
    let (rx, ry) = times_g(&k);
    let parity = ry[31] & 1;
    let z = be32_of(&(&k * &s % &n));
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rx);
    sig[32..].copy_from_slice(&be32_of(&s));
    assert_eq!(
        ecsm::ecrec_answer(&sig, &z, parity),
        ecsm::EcrecAnswer::NoKey
    );
    assert!(
        ecsm::compute_ecrec_witness(&sig, &z, parity).inf,
        "opposite chain points: no key, both chains run"
    );
    ecrecover_case(parity, rx, be32_of(&s), z)
}

/// The `ecrecover_cases` input of [`a_word_block_decides_every_ecrecover_in_software_or_by_ecrec`],
/// the first nine cases of the executor's `test_ecrecover_cases` byte for byte
/// (which checks each answer against ethrex's own software recovery): the valid
/// signature, which the ECREC call recovers, then `r` no curve point's x (the
/// call proves that no key exists), `r = 0`, `r = N`, `s = 0`, `s = N` (the guest
/// refuses them before any call); the valid signature over a hash of zero
/// (`u1 = 0`), whose key the call computes from its second chain alone; then the
/// valid signature and the bad `r` with their operands 3 bytes off an 8-aligned
/// address, which the provider copies to an aligned place before the call.
fn ethrex_ecrecover_input() -> Vec<u8> {
    let [r, s, z, ..] = VALID_SIGNATURE.map(hex32);
    let n = hex32(ORDER_BE);
    [
        valid_signature_case(),
        not_a_curve_x_case(),
        ecrecover_case(0, [0; 32], be_small(1), z),
        ecrecover_case(0, n, be_small(1), z),
        ecrecover_case(0, r, [0; 32], z),
        ecrecover_case(0, r, n, z),
        ecrecover_case(0, r, s, [0; 32]),
        shifted(valid_signature_case(), 3),
        shifted(not_a_curve_x_case(), 3),
    ]
    .concat()
}

/// `elf` given `private` input, proved as a streamed block under `format`,
/// its tables at most 2^16 rows: a recovery in software is about 1.6 M
/// cycles, more tables than a block states at the small heights.
fn prove_with(
    elf: &[u8],
    private: &[u8],
    format: &BlockFormat,
) -> Result<BlockWhirProof, crate::Error> {
    let options = super::block_whir_tests::streamed(MaxRowsConfig::uniform(1 << 16), 3, 12);
    prove_block_whir_with(
        elf,
        private,
        &ProofOptions::default_test_options(),
        format,
        &options,
        &Deviations::default(),
    )
    .map(|(proof, _)| proof)
}

/// ★ The ethrex guest's ecrecover (its own crypto provider, through the
/// `ecrecover_cases` guest) proves and verifies under the word memory format
/// on a valid signature, a zero hash, an r that is no curve x and r or s out of
/// range ([`ethrex_ecrecover_input`]), at aligned and unaligned operands: one
/// ECREC call a case with r and s in range and no HINT or ECSM call (no HINT or
/// ECSM table), the valid signature's key and the zero hash's recovered by the
/// ECREC call, `r = 5` answered "no key" by it (`RecoveryFailed`), and `r` or `s`
/// at 0 or N refused by the guest before any call (`InvalidSignature`), the
/// public output the run's.
#[test]
fn a_word_block_decides_every_ecrecover_in_software_or_by_ecrec() {
    use executor::vm::instruction::decoding::Instruction;
    use executor::vm::instruction::execution::{
        ECREC_SYSCALL_NUMBER, ECSM_SYSCALL_NUMBER, HINT_SYSCALL_NUMBER,
    };
    let elf = rust_elf_bytes("ecrecover_cases");
    let input = ethrex_ecrecover_input();
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let run = executor::vm::execution::Executor::new(&program, input.clone())
        .expect("the executor")
        .run()
        .expect("the run");
    let calls = |number| {
        run.logs
            .iter()
            .filter(|log| {
                log.src1_val == number
                    && matches!(
                        run.instructions.get(&log.current_pc),
                        Some(Instruction::EcallEbreak)
                    )
            })
            .count()
    };
    assert_eq!(
        [
            ECREC_SYSCALL_NUMBER,
            HINT_SYSCALL_NUMBER,
            ECSM_SYSCALL_NUMBER
        ]
        .map(calls),
        // 9 → 5: the guest refuses r or s out of range (the four cases at 0 or
        // N) before any call, as the software path does.
        [5, 0, 0],
        "one ECREC call a case with r and s in range, no HINT or ECSM call"
    );
    let output = &run.return_values.memory_values;
    let tags: Vec<u8> = output.chunks(33).map(|answer| answer[0]).collect();
    assert_eq!(tags, [0, 2, 1, 1, 1, 1, 0, 0, 2], "the answers' kinds");
    assert_eq!(output[1..33], valid_signature_address(), "the valid key");
    assert_ne!(output[6 * 33 + 1..7 * 33], [0u8; 32], "the zero hash's key");
    assert_eq!(
        output[7 * 33..8 * 33],
        output[..33],
        "the valid key at unaligned operands"
    );

    let words = format(MemoryFormat::Words);
    let proof = prove_with(&elf, &input, &words).expect("the word block proves");
    assert!(verifies(&proof, &elf, &words), "the word block verifies");
    let c = &proof.table_counts;
    assert!(
        c.ecrec > 0 && c.hint == 0 && c.ecsm == 0,
        "ECREC_W, no HINT or ECSM table: {c:?}"
    );
    assert_eq!(&proof.public_output, output, "the run's public output");
    println!(
        "WORD ECRECOVER BLOCK: {} cycles, ECREC_W {} ECDAS {}, word tables {:?}",
        run.logs.len(),
        c.ecrec,
        c.ecdas,
        proof.word_memory
    );
}

/// ★ A call whose key is `R` itself, with no ECDAS row at all: `s = r`
/// (`u2 = 1`, the second chain's seed is its answer) and a zero hash (`u1 =
/// 0`, no first chain and no finishing row), `R = 0x1337·G`. Through the
/// `ecrecover_cases` guest it proves and verifies as a word block: one ECREC
/// call, the answer a key, the address hash `keccak(R)`, as the software
/// reference recovers it.
#[cfg(feature = "test-security")]
#[test]
fn a_word_block_recovers_a_key_with_no_chain_row() {
    use executor::vm::instruction::decoding::Instruction;
    use executor::vm::instruction::execution::ECREC_SYSCALL_NUMBER;
    let (rx, ry) = times_g(&num_bigint::BigUint::from(0x1337u32));
    let parity = ry[31] & 1;
    let zero = [0u8; 32];
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rx);
    sig[32..].copy_from_slice(&rx);
    assert_eq!(
        ecsm::ecrec_answer(&sig, &zero, parity),
        ecsm::EcrecAnswer::Key(rx, ry),
        "the reference's key is R"
    );
    let w = ecsm::compute_ecrec_witness(&sig, &zero, parity);
    assert!(
        w.ok && w.z0 && w.chain1.is_empty() && w.chain2.is_empty() && w.add.is_none(),
        "a computed row with no ECDAS row"
    );
    let elf = rust_elf_bytes("ecrecover_cases");
    let input = ecrecover_case(parity, rx, rx, zero);
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let run = executor::vm::execution::Executor::new(&program, input.clone())
        .expect("the executor")
        .run()
        .expect("the run");
    let ecrec_calls = run
        .logs
        .iter()
        .filter(|log| {
            log.src1_val == ECREC_SYSCALL_NUMBER
                && matches!(
                    run.instructions.get(&log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
        })
        .count();
    assert_eq!(ecrec_calls, 1, "one ECREC call");
    let output = &run.return_values.memory_values;
    let mut want = vec![0u8];
    want.extend_from_slice(&keccak(&[&rx, &ry]));
    assert_eq!(output, &want, "a key, R's address hash");
    let words = format(MemoryFormat::Words);
    let proof = prove_with(&elf, &input, &words).expect("the word block proves");
    assert!(verifies(&proof, &elf, &words), "the word block verifies");
    assert!(proof.table_counts.ecrec > 0, "an ECREC_W table");
    assert_eq!(&proof.public_output, output, "the run's public output");
}

/// ★ The default block entry over the ethrex guest's ecrecover, through the
/// guest's crypto provider (`ecrecover_cases`), on four signatures each
/// answered by the ECREC call with no software recovery: `r = 5` (no curve
/// point's x: "no key", status 2), [`VALID_SIGNATURE`] (a chord), a transfer
/// signed by `d = −2z/r` (equal chain points: the doubling finishing row,
/// [`doubling_key_transfer_case`]) and opposite chain points (`INF`: "no
/// key", [`opposite_points_case`]). `prove_blake3_block_compression`, what
/// `prove` runs (the BLAKE3 base under the word memory format and its
/// two levels), proves the block; `verify_blake3_block_compression`, what
/// `verify` runs, accepts its last-level file; the public output is
/// `RecoveryFailed`, the valid key's address hash, the transfer's sender's,
/// then `RecoveryFailed`; the run is short (a software recovery alone is
/// about 1.6 M cycles); the statement holds word tables and ECREC_W, no HINT
/// or ECSM table. The same file is refused for a statement with another
/// public output, by the last proof (the block's words and level 1's
/// columns digest are its public input).
/// The default prover installs the process format, so the block is proved
/// in a process of its own
/// ([`a_block_with_a_bailing_ecrecover_in_a_process_of_its_own`]).
#[cfg(feature = "test-security")]
#[test]
fn a_block_with_a_bailing_ecrecover_proves_through_the_default_entry() {
    let (ok, stdout, stderr) = crate::lfm::default_block_tests::child(
        "tests::word_memory_block_tests::a_block_with_a_bailing_ecrecover_in_a_process_of_its_own",
        &[(
            crate::lfm::levels::DEFAULT_BLOCK_CHILD_ENV,
            "ecrecover".to_string(),
        )],
    );
    for line in stdout.lines() {
        if let Some(at) = line.find("DEFAULT ENTRY ECRECOVER BLOCK") {
            println!("{}", &line[at..]);
        }
    }
    assert!(ok, "the ecrecover block's child:\n{stdout}\n{stderr}");
}

/// Run by [`a_block_with_a_bailing_ecrecover_proves_through_the_default_entry`].
#[cfg(feature = "test-security")]
#[test]
#[ignore = "run in a process of its own by a_block_with_a_bailing_ecrecover_proves_through_the_default_entry"]
fn a_block_with_a_bailing_ecrecover_in_a_process_of_its_own() {
    use crate::lfm::last_level::{ProofCompression, compression_file};
    use crate::lfm::levels::{
        DEFAULT_BLOCK_CHILD_ENV, prove_blake3_block_compression, verify_blake3_block_compression,
    };
    let level = ProofCompression::DEFAULT;
    assert_eq!(
        std::env::var(DEFAULT_BLOCK_CHILD_ENV).as_deref(),
        Ok("ecrecover"),
        "run by its parent"
    );
    let elf = rust_elf_bytes("ecrecover_cases");
    let (transfer, sender) = doubling_key_transfer_case();
    let input = [
        not_a_curve_x_case(),
        valid_signature_case(),
        transfer,
        opposite_points_case(),
    ]
    .concat();
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let cycles = executor::vm::execution::Executor::new(&program, input.clone())
        .expect("the executor")
        .run()
        .expect("the run")
        .logs
        .len();
    assert!(
        cycles < 200_000,
        "{cycles} cycles: no software recovery (one is about 1.6 M)"
    );
    let run = prove_blake3_block_compression(&elf, &input, level, true)
        .expect("the default entry proves the block");
    let statement = run.base_proof.statement();
    let mut output = vec![2u8];
    output.extend_from_slice(&[0u8; 32]);
    output.push(0);
    output.extend_from_slice(&valid_signature_address());
    output.push(0);
    output.extend_from_slice(&sender);
    output.push(2);
    output.extend_from_slice(&[0u8; 32]);
    assert_eq!(statement.public_output, output, "the answers");
    let c = statement.table_counts;
    assert!(
        c.ecrec > 0 && c.hint == 0 && c.ecsm == 0,
        "ECREC_W, no HINT or ECSM table: {c:?}"
    );
    assert!(
        statement.word_memory.iter().any(|&n| n > 0),
        "word tables: {:?}",
        statement.word_memory
    );
    let file = compression_file(&run, level).expect("the file");
    verify_blake3_block_compression(&elf, statement, &file, level)
        .expect("the default verifier accepts the block");
    let mut other = output.clone();
    other[0] = 1;
    let claimed = crate::block_whir::BlockStatement {
        public_output: &other,
        ..statement
    };
    let refused = verify_blake3_block_compression(&elf, claimed, &file, level);
    assert!(
        refused
            .as_ref()
            .is_err_and(|e| e.starts_with("the last level does not verify")),
        "another public output is refused by the last proof, whose public input it moves: \
         {refused:?}"
    );
    println!(
        "DEFAULT ENTRY ECRECOVER BLOCK: {cycles} cycles, {} levels, last-level file {} bytes, \
         word tables {:?}; another output: {}",
        run.proofs.len(),
        file.len(),
        statement.word_memory,
        refused.unwrap_err()
    );
}

/// ★ The word memory format under the 32-bit register tokens, which the
/// prover refuses (the walk and the prove's gate): a forger's walk skips the
/// refusal (on this thread), and its block proves. The build states a MEMW_A
/// table (the register accesses MEMW_R cannot take), and the verifier
/// refuses the proof by the retired-table rule, under either register
/// format; with that rule taken out (a control mutant) it verifies under
/// the 32-bit tokens, so the rule is the one check.
#[test]
fn a_word_block_under_the_32_bit_registers_is_refused_by_the_retired_table_rule_alone() {
    use crate::tables::register::RegisterFormat;
    use crate::tables::trace_builder::WORDS_UNDER_TOKENS32;
    let tokens32 = BlockFormat {
        registers: RegisterFormat::Tokens32,
        ..format(MemoryFormat::Words)
    };
    for name in ["all_instructions_64", "fused_mem_cases"] {
        let elf = asm_elf_bytes(name);
        WORDS_UNDER_TOKENS32.with(|c| c.set(true));
        let mut forged = word_build(&elf, &tokens32);
        WORDS_UNDER_TOKENS32.with(|c| c.set(false));
        let proof = prove_built(&elf, &mut forged, &tokens32).expect("the forged build proves");
        assert_eq!(
            proof.table_counts.memw_aligned, 1,
            "{name}: one MEMW_A table"
        );
        for registers in [RegisterFormat::Tokens32, RegisterFormat::InRow] {
            let f = BlockFormat {
                registers,
                ..format(MemoryFormat::Words)
            };
            let refused =
                verify_block_whir(&proof, &elf, &ProofOptions::default_test_options(), &f);
            assert!(
                matches!(&refused, Err(crate::Error::InvalidTableCounts(why)) if why.contains("states no MEMW_A table")),
                "{name} {registers:?}: {refused:?}"
            );
        }
        block_whir::RETIRED_COUNTS_UNCHECKED.with(|c| c.set(true));
        let control = verifies(&proof, &elf, &tokens32);
        block_whir::RETIRED_COUNTS_UNCHECKED.with(|c| c.set(false));
        assert!(
            control,
            "{name}: without the retired-table rule it verifies"
        );
    }
}

/// [`prove_built`] with the prover's own check of the preprocessed columns
/// off: a forger's prover, so the verifier is what answers for them.
fn prove_forged(
    elf: &[u8],
    traces: &mut crate::tables::trace_builder::Traces,
    format: &BlockFormat,
) -> Result<BlockWhirProof, crate::Error> {
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    let mut stamps = block_whir::BlockStamps::default();
    block_whir::prove_traces(
        &program,
        elf,
        traces,
        &ProofOptions::default_test_options(),
        format,
        &options,
        &Deviations {
            unchecked_preprocessed: true,
            ..Deviations::default()
        },
        true,
        &|_, _| {},
        &mut stamps,
    )
}

/// The last row of PAGE_W table `page` no access touched (final timestamp
/// 0), not the page's last row.
fn untouched(traces: &crate::tables::trace_builder::Traces, page: usize) -> usize {
    use crate::tables::page_w::cols as pw;
    let t = &traces.pages[page];
    (1..t.num_rows() - 1)
        .rev()
        .find(|&r| t.get_main(r, pw::TIMESTAMP).canonical_u64() == 0)
        .expect("an untouched word")
}

/// One edit of a PAGE_W row no access touched (its first and last tokens are
/// one token, made and taken by the row, so every bus still balances
/// whatever the row's key or word): `"offset"`, its `OFFSET` one more (the
/// next word's key); `"init"`, its initial word one more (its final with
/// it); `"half"`, its initial low half `2^16` more (a private half past 16
/// bits).
fn edit_page(
    traces: &mut crate::tables::trace_builder::Traces,
    page: usize,
    row: usize,
    edit: &str,
) {
    use crate::tables::page_w::cols as pw;
    use crate::tables::types::FE;
    let t = &mut traces.pages[page];
    let mut bump = |col: usize, by: u64| {
        let v = *t.get_main(row, col);
        t.main_table.set(row, col, v + FE::from(by));
    };
    match edit {
        "offset" => bump(pw::OFFSET, 1),
        "init" => {
            bump(pw::INIT[0], 1);
            bump(pw::FINI_LO, 1);
        }
        _ => {
            bump(pw::INIT[0], 1 << 16);
            bump(pw::FINI_LO, 1 << 16);
        }
    }
}

/// Whether the verifier refuses: a refusal or an error.
fn refused(said: &Result<Result<(), block_whir::BlockRefusal>, String>) -> bool {
    matches!(said, Ok(Err(_)) | Err(_))
}

/// ★ PAGE_W's preprocessed columns are the verifier's on a real proof. On
/// `fused_mem_cases`, a word block whose zero page or ELF page has one
/// untouched row's `OFFSET` moved (a key minted twice) or its initial word
/// changed, proved from the edited traces by a prover that skips its own
/// check: refused by the verifier; with the preprocessed check off (a
/// control) each verifies, so that check is the one that answers.
mod page_w_columns_are_the_verifiers_at_proof_level {
    #[test]
    fn zero_page_offset() {
        super::assert_page_w_columns_are_bound(false, "offset");
    }

    #[test]
    fn zero_page_init() {
        super::assert_page_w_columns_are_bound(false, "init");
    }

    #[test]
    fn elf_page_offset() {
        super::assert_page_w_columns_are_bound(true, "offset");
    }

    #[test]
    fn elf_page_init() {
        super::assert_page_w_columns_are_bound(true, "init");
    }
}

fn assert_page_w_columns_are_bound(elf_page: bool, edit: &str) {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let mut forged = word_build(&elf, &words);
    let page = forged
        .page_configs
        .iter()
        .position(|c| !c.is_private_input && c.init_values.is_some() == elf_page)
        .expect("the requested zero or ELF page");
    let row = untouched(&forged, page);
    edit_page(&mut forged, page, row, edit);
    assert!(
        prove_built(&elf, &mut word_edit(&elf, &words, page, row, edit), &words).is_err(),
        "page {page} {edit}: the honest prover refuses the edited traces"
    );
    let proof = prove_forged(&elf, &mut forged, &words).expect("the forger proves");
    let all = verdict(&proof, &elf, &words, VerifierChecks::ALL);
    assert!(refused(&all), "page {page} {edit}: {all:?}");
    let without = verdict(
        &proof,
        &elf,
        &words,
        VerifierChecks {
            preprocessed: false,
            ..VerifierChecks::ALL
        },
    );
    assert!(
        matches!(without, Ok(Ok(()))),
        "page {page} {edit}: control: {without:?}"
    );
}

/// `elf`'s word build with one page edit (see [`edit_page`]).
fn word_edit(
    elf: &[u8],
    words: &BlockFormat,
    page: usize,
    row: usize,
    edit: &str,
) -> crate::tables::trace_builder::Traces {
    let mut t = word_build(elf, words);
    edit_page(&mut t, page, row, edit);
    t
}

/// ★ Completeness and the private input: a word block given private input
/// proves and verifies (its private pages are PAGE_W tables whose initial
/// halves are main columns under `IS_HALF`), by the prove's own walk and
/// from the built traces. A private row's initial half `2^16` more on an
/// untouched row is refused by the balance (the `IS_HALF` lookup) and
/// verifies with the balance off; a private row's `OFFSET` moved is refused
/// by the preprocessed check and verifies with it off.
#[test]
fn a_word_block_with_private_input_proves_and_its_private_rows_are_held() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let private: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    let opts = ProofOptions::default_test_options();
    let (proof, _) = prove_block_whir_with(
        &elf,
        &private,
        &opts,
        &words,
        &options,
        &Deviations::default(),
    )
    .expect("the prove's own walk proves");
    assert_eq!(proof.num_private_input_pages, 1);
    assert!(matches!(
        verify_block_whir(&proof, &elf, &opts, &words),
        Ok(true)
    ));
    let mut honest = word_build_with(&elf, &words, &private);
    let page = honest
        .page_configs
        .iter()
        .position(|c| c.is_private_input)
        .expect("a private page");
    let proof = prove_built(&elf, &mut honest, &words).expect("the built traces prove");
    assert!(matches!(
        verify_block_whir(&proof, &elf, &opts, &words),
        Ok(true)
    ));
    for (edit, off) in [
        (
            "half",
            VerifierChecks {
                balance: false,
                ..VerifierChecks::ALL
            },
        ),
        (
            "offset",
            VerifierChecks {
                preprocessed: false,
                ..VerifierChecks::ALL
            },
        ),
    ] {
        let mut forged = word_build_with(&elf, &words, &private);
        let row = untouched(&forged, page);
        edit_page(&mut forged, page, row, edit);
        let proof = prove_forged(&elf, &mut forged, &words).expect("the forger proves");
        let all = verdict(&proof, &elf, &words, VerifierChecks::ALL);
        assert!(refused(&all), "{edit}: {all:?}");
        let control = verdict(&proof, &elf, &words, off);
        assert!(
            matches!(control, Ok(Ok(()))),
            "{edit}: control: {control:?}"
        );
    }
}

/// ★ The split memory format's private pages: a split block given private
/// input holds them in byte PAGE tables whose one preprocessed column is
/// `OFFSET` (the row's address; `INIT` is the input, a main column). A
/// private row's `OFFSET` one more on an untouched row (its initial and final
/// tokens are one token, so every bus still balances) is refused, and the
/// same proof verifies with the preprocessed check alone off.
#[test]
fn a_split_block_with_private_input_holds_its_private_offsets() {
    use crate::tables::page::cols as byte_page;
    use crate::tables::types::FE;
    let split = format(MemoryFormat::Split);
    let elf = asm_elf_bytes("fused_mem_cases");
    let private: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let opts = ProofOptions::default_test_options();
    let mut honest = word_build_with(&elf, &split, &private);
    let page = honest
        .page_configs
        .iter()
        .position(|c| c.is_private_input)
        .expect("a private page");
    let proof = prove_built(&elf, &mut honest, &split).expect("the built traces prove");
    assert_eq!(proof.num_private_input_pages, 1);
    assert!(matches!(
        verify_block_whir(&proof, &elf, &opts, &split),
        Ok(true)
    ));

    let mut forged = word_build_with(&elf, &split, &private);
    let t = &mut forged.pages[page];
    assert!(t.narrow_main().is_none(), "the edit is on a wide table");
    let untouched = |r: usize| {
        t.get_main(r, byte_page::TIMESTAMP_LO).canonical_u64() == 0
            && t.get_main(r, byte_page::TIMESTAMP_HI).canonical_u64() == 0
    };
    let row = (1..t.num_rows() - 1)
        .rev()
        .find(|&r| untouched(r))
        .expect("an untouched byte");
    let offset = *t.get_main(row, byte_page::OFFSET);
    t.main_table
        .set(row, byte_page::OFFSET, offset + FE::from(1u64));
    let proof = prove_forged(&elf, &mut forged, &split).expect("the forger proves");
    let all = verdict(&proof, &elf, &split, VerifierChecks::ALL);
    assert!(refused(&all), "a private OFFSET moved: {all:?}");
    let control = verdict(
        &proof,
        &elf,
        &split,
        VerifierChecks {
            preprocessed: false,
            ..VerifierChecks::ALL
        },
    );
    assert!(
        matches!(control, Ok(Ok(()))),
        "a private OFFSET moved, the preprocessed check off: {control:?}"
    );
}

/// ★ The dense arm of the prepared tables under the word format, which no
/// test program reaches on its own (a page is dense only past about 11,700
/// nonzero bytes): with every page that has initial data settled by the
/// prepared opening on both sides (on this thread), a word block proves and
/// verifies with a prepared opening, and an ELF page's `OFFSET` moved or
/// initial word changed on an untouched row is refused by that opening, with
/// or without the preprocessed check.
#[test]
fn a_word_block_with_dense_pages_proves_and_holds_its_pages() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    block_whir::DENSE_PAGES_FORCED.with(|c| c.set(true));
    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut honest = word_build(&elf, &words);
        let proof = prove_built(&elf, &mut honest, &words).expect("the honest build proves");
        assert!(!proof.prepared.is_empty(), "a prepared opening");
        let said = verdict(&proof, &elf, &words, VerifierChecks::ALL);
        assert!(matches!(said, Ok(Ok(()))), "the honest block: {said:?}");
        let page = honest
            .page_configs
            .iter()
            .position(|c| !c.is_private_input && c.init_values.is_some())
            .expect("an ELF page");
        for edit in ["offset", "init"] {
            let mut forged = word_build(&elf, &words);
            let row = untouched(&forged, page);
            edit_page(&mut forged, page, row, edit);
            let proof = prove_forged(&elf, &mut forged, &words).expect("the forger proves");
            for checks in [
                VerifierChecks::ALL,
                VerifierChecks {
                    preprocessed: false,
                    ..VerifierChecks::ALL
                },
            ] {
                let said = verdict(&proof, &elf, &words, checks);
                assert!(refused(&said), "{edit}: {said:?}");
            }
        }
    }));
    block_whir::DENSE_PAGES_FORCED.with(|c| c.set(false));
    if let Err(panic) = checked {
        std::panic::resume_unwind(panic);
    }
}

/// ★ Completeness: a word block whose word families are cut into several
/// tables (at most 4 rows a table) proves and verifies.
#[test]
fn a_word_block_with_cut_word_families_proves_and_verifies() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("fused_mem_cases");
    let tiny = MaxRowsConfig {
        mem_load: 4,
        mem_store: 4,
        ..MaxRowsConfig::small()
    };
    let options = super::block_whir_tests::streamed(tiny, 3, 9);
    let opts = ProofOptions::default_test_options();
    let (proof, _) =
        prove_block_whir_with(&elf, &[], &opts, &words, &options, &Deviations::default())
            .expect("the cut block proves");
    assert!(
        proof.word_memory.iter().any(|&n| n > 1),
        "{:?}",
        proof.word_memory
    );
    assert!(matches!(
        verify_block_whir(&proof, &elf, &opts, &words),
        Ok(true)
    ));
}

/// ★ A word block whose word families stream in chunks as the walk fills
/// them (`Deviations::word_stream`, the knob `LAMBDA_VM_WORD_STREAM=1`)
/// proves and verifies, and states what the finish-built block states: the
/// same table counts, word tables, heights and public output; so does one
/// whose streamed ops are dropped as handed out and whose word chunks leave
/// as the windows' parts their rows lie in (`Deviations::word_chunks`, the
/// knob `LAMBDA_VM_WORD_CHUNKS=part`). At word caps of 4 rows, so every
/// family with rows cuts into chunks; on a CPU run and on runs that call
/// COPY, keccak256 and ECREC.
fn assert_streamed_word_families(name: &str) {
    use crate::tables::trace_builder::StreamTable;

    let _ecrec = (name == "test_ecrec_stream").then(crate::tables::trace_builder::ecrec_forge_free);
    let words = format(MemoryFormat::Words);
    let tiny = MaxRowsConfig {
        mem_load: 4,
        mem_store: 4,
        ..MaxRowsConfig::small()
    };
    let opts = ProofOptions::default_test_options();
    let elf = asm_elf_bytes(name);
    let prove_with = |stream: bool, in_place: bool| {
        let mut options = super::block_whir_tests::streamed(tiny.clone(), 3, 3);
        options.drop_streamed_ops = in_place;
        prove_block_whir_with(
            &elf,
            &[],
            &opts,
            &words,
            &options,
            &Deviations {
                word_stream: Some(stream),
                word_chunks: Some(if in_place {
                    crate::block_whir::WordChunks::Parts
                } else {
                    crate::block_whir::WordChunks::Copy
                }),
                ..Deviations::default()
            },
        )
        .unwrap_or_else(|e| panic!("{name} stream {stream} in place {in_place}: {e:?}"))
    };
    let (built, built_stamps) = prove_with(false, false);
    match name {
        "test_keccak256_stream" => assert!(built.table_counts.keccak_rnd > 1),
        "test_ecrec_stream" => {
            assert!(built.table_counts.ecrec > 0 && built.table_counts.ecdas > 0)
        }
        "test_arith256" => assert_eq!(built.call_tables, arithmetic_counts()),
        _ => {}
    }
    for in_place in [false, true] {
        let (streamed, stamps) = prove_with(true, in_place);
        assert!(
            stamps.streamed.1 > built_stamps.streamed.1,
            "{name} {in_place}: word chunks handed out during the walk"
        );
        if in_place {
            let handout = &stamps.windows.handout;
            assert!(
                StreamTable::WORDS
                    .iter()
                    .any(|table| handout.chunks[table.position()] > 0),
                "{name}: word chunks handed out as parts"
            );
            assert!(
                StreamTable::WORDS
                    .iter()
                    .all(|table| handout.copied[table.position()] == 0),
                "{name}: word chunks copy no rows"
            );
        }
        assert!(
            matches!(verify_block_whir(&streamed, &elf, &opts, &words), Ok(true)),
            "{name} {in_place}"
        );
        assert_eq!(
            format!("{:?}", streamed.table_counts),
            format!("{:?}", built.table_counts),
            "{name}: the counts"
        );
        assert_eq!(
            streamed.call_tables, built.call_tables,
            "{name}: the call tables"
        );
        assert_eq!(
            streamed.word_memory, built.word_memory,
            "{name}: the word tables"
        );
        assert_eq!(
            streamed.table_num_vars, built.table_num_vars,
            "{name}: the heights"
        );
        assert_eq!(
            streamed.public_output, built.public_output,
            "{name}: the output"
        );
        assert!(
            streamed.word_memory.iter().any(|&n| n > 1),
            "{name}: a family cut into several tables"
        );
    }
}

mod a_word_block_with_streamed_word_families_states_the_finish_built_block {
    macro_rules! guests {
        ($($name:ident),+ $(,)?) => {$(
            #[test]
            fn $name() {
                super::assert_streamed_word_families(stringify!($name));
            }
        )+};
    }

    guests!(
        fused_mem_cases,
        test_copy_ecalls,
        test_keccak256_stream,
        test_ecrec_stream,
        test_arith256
    );
}

/// Two pages of private input.
pub(super) fn two_pages_of_input() -> Vec<u8> {
    (0..(crate::tables::page::DEFAULT_PAGE_SIZE as u32 + 300))
        .map(|i| (i * 7 + 3) as u8)
        .collect()
}

/// Each page grouping proves by the streamed walk and from the built traces.
/// The streamed proof is also checked against the other groupings.
mod a_word_block_with_page_runs_proves_and_verifies {
    macro_rules! cases {
        ($($streamed:ident, $built:ident = $run_log2:literal),+ $(,)?) => {
            $(
                #[test]
                fn $streamed() {
                    super::assert_streamed_page_run($run_log2);
                }

                #[test]
                fn $built() {
                    super::assert_built_page_run($run_log2);
                }
            )+
        };
    }

    cases!(
        streamed_off,
        built_off = 0,
        streamed_2,
        built_2 = 1,
        streamed_16,
        built_16 = 4
    );
}

fn assert_streamed_page_run(run_log2: u8) {
    let elf = asm_elf_bytes("page_runs");
    let opts = ProofOptions::default_test_options();
    let words = format(MemoryFormat::Words).with_page_run(run_log2);
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    let (proof, _) = prove_block_whir_with(
        &elf,
        &two_pages_of_input(),
        &opts,
        &words,
        &options,
        &Deviations::default(),
    )
    .expect("the prove's own walk proves");
    assert!(matches!(
        verify_block_whir(&proof, &elf, &opts, &words),
        Ok(true)
    ));
    assert_eq!(proof.num_private_input_pages, 2);
    let frame = block_whir::block_frame(proof.statement(), &elf, &opts, &words).expect("frames");
    assert_eq!(
        frame.page_tables,
        crate::tables::page_w::page_tables(&frame.page_configs, run_log2).expect("cut")
    );
    use crate::tables::page_w::PageTableKind;
    let blocks = |kind| {
        frame
            .page_tables
            .iter()
            .filter(|t| t.kind == kind && t.pages() > 1)
            .count()
    };
    if run_log2 == 0 {
        assert_eq!(frame.page_tables.len(), frame.page_configs.len());
    } else {
        assert!(
            blocks(PageTableKind::Zero) > 0,
            "at 2^{run_log2}: a zero block"
        );
        assert_eq!(blocks(PageTableKind::Private), 1, "at 2^{run_log2}");
    }
    let built = word_build_with(&elf, &words, &two_pages_of_input());
    assert_eq!(
        built.pages.len(),
        frame.page_tables.len(),
        "at 2^{run_log2}"
    );
    for other in [0, 1, 4].into_iter().filter(|&other| other != run_log2) {
        let their_cut =
            crate::tables::page_w::page_tables(&frame.page_configs, other).expect("other cut");
        assert_ne!(
            frame.page_tables, their_cut,
            "the cuts at 2^{run_log2} and 2^{other} differ"
        );
        assert!(
            !matches!(
                verify_block_whir(&proof, &elf, &opts, &words.with_page_run(other)),
                Ok(true)
            ),
            "proved at 2^{run_log2}, refused at 2^{other}"
        );
    }
}

fn assert_built_page_run(run_log2: u8) {
    let elf = asm_elf_bytes("page_runs");
    let opts = ProofOptions::default_test_options();
    let words = format(MemoryFormat::Words).with_page_run(run_log2);
    let mut built = word_build_with(&elf, &words, &two_pages_of_input());
    let proof = prove_built(&elf, &mut built, &words).expect("the built traces prove");
    assert!(matches!(
        verify_block_whir(&proof, &elf, &opts, &words),
        Ok(true)
    ));
}

/// The last row of page table `page` no access touched (final timestamp 0),
/// not its last row: a zero block's timestamp is its fourth column.
fn untouched_row(traces: &crate::tables::trace_builder::Traces, page: usize) -> usize {
    use crate::tables::page_w::{cols as pw, zero_cols as zw};
    let t = &traces.pages[page];
    let ts = if t.main_table.width == zw::NUM_COLUMNS {
        zw::TIMESTAMP
    } else {
        pw::TIMESTAMP
    };
    (1..t.num_rows() - 1)
        .rev()
        .find(|&r| t.get_main(r, ts).canonical_u64() == 0)
        .expect("an untouched word")
}

/// ★ A page block's columns are the verifier's on a real proof, at runs of 16
/// pages: a zero block's and a private block's untouched row's `OFFSET` moved
/// (a key minted twice), proved by a forger: refused, and verifying with the
/// preprocessed check off (the control); a private block's untouched row's
/// initial half `2^16` more: refused, and verifying with the balance off.
#[test]
fn page_block_columns_are_the_verifiers_at_proof_level() {
    use crate::tables::page_w::{self, PageTableKind};
    let words = format(MemoryFormat::Words).with_page_run(4);
    let elf = asm_elf_bytes("page_runs");
    let input = two_pages_of_input();
    let honest = word_build_with(&elf, &words, &input);
    let tables = page_w::page_tables(&honest.page_configs, 4).expect("cut");
    let block = |kind| {
        tables
            .iter()
            .position(|t| t.kind == kind && t.pages() > 1)
            .expect("a block of the class")
    };
    let off = |preprocessed: bool| VerifierChecks {
        preprocessed: !preprocessed,
        balance: preprocessed,
        ..VerifierChecks::ALL
    };
    for (page, edit) in [
        (block(PageTableKind::Zero), "offset"),
        (block(PageTableKind::Private), "offset"),
        (block(PageTableKind::Private), "half"),
    ] {
        let mut forged = word_build_with(&elf, &words, &input);
        let row = untouched_row(&forged, page);
        edit_page(&mut forged, page, row, edit);
        let proof = prove_forged(&elf, &mut forged, &words).expect("the forger proves");
        let all = verdict(&proof, &elf, &words, VerifierChecks::ALL);
        assert!(refused(&all), "{page} {edit}: {all:?}");
        let control = verdict(&proof, &elf, &words, off(edit == "offset"));
        assert!(
            matches!(control, Ok(Ok(()))),
            "{page} {edit}: control: {control:?}"
        );
    }
}

/// ★ The dense arm under page runs: with every page that has initial data
/// settled by the prepared opening on both sides (on this thread, so the
/// prover is the built traces' prove, which derives its prepared tables on the
/// calling thread: the streamed prove derives them on its layout thread, where
/// this thread's switch is off), `page_runs` proves and verifies with runs off
/// and at runs of 16 pages, and its opening settles the same tables (by name,
/// a page of data among them) with the same columns at both.
#[test]
fn a_word_block_with_page_runs_holds_its_dense_pages() {
    block_whir::DENSE_PAGES_FORCED.with(|c| c.set(true));
    let checked = std::panic::catch_unwind(|| {
        let opts = ProofOptions::default_test_options();
        let elf = asm_elf_bytes("page_runs");
        let mut settled = Vec::new();
        for run_log2 in [0u8, 4] {
            let words = format(MemoryFormat::Words).with_page_run(run_log2);
            let mut built = word_build_with(&elf, &words, &two_pages_of_input());
            let proof = prove_built(&elf, &mut built, &words).expect("the built traces prove");
            assert!(!proof.prepared.is_empty(), "a prepared opening");
            let said = verify_block_whir(&proof, &elf, &opts, &words);
            assert!(matches!(said, Ok(true)), "at 2^{run_log2}: {said:?}");
            let frame =
                block_whir::block_frame(proof.statement(), &elf, &opts, &words).expect("frames");
            let refs = frame.airs.air_refs();
            let names: Vec<(String, Vec<Vec<crate::tables::types::FE>>)> =
                block_whir::prepared_tables(&frame.airs, &frame.page_configs, &words)
                    .expect("prepared")
                    .into_iter()
                    .map(|(t, columns)| (refs[t].name().to_string(), columns))
                    .collect();
            assert!(
                names
                    .iter()
                    .any(|(n, _)| n.starts_with(crate::tables::page_w::NAME_PREFIX)),
                "at 2^{run_log2}: a page of data settled by the opening"
            );
            settled.push(names);
        }
        assert!(settled[0] == settled[1], "the same tables settled");
    });
    block_whir::DENSE_PAGES_FORCED.with(|c| c.set(false));
    if let Err(panic) = checked {
        std::panic::resume_unwind(panic);
    }
}

fn arithmetic_output() -> Vec<u8> {
    let mut output = vec![0; 64];
    output[0] = 8;
    output[32] = 2;
    output
}

fn arithmetic_counts() -> [[u64; 2]; 3] {
    use crate::call_tables::CallTable;
    [
        CallTable::Arith256,
        CallTable::Arith256Wide,
        CallTable::Arith256Div,
    ]
    .map(|kind| [kind.id(), 1])
}

#[test]
fn an_arithmetic_block_proves_with_both_finishes() {
    let elf = asm_elf_bytes("test_arith256");
    let words = format(MemoryFormat::Words);
    let built = prove_built(&elf, &mut word_build(&elf, &words), &words).expect("whole finish");
    let streamed = prove(&elf, &words);
    for mut proof in [built, streamed] {
        assert_eq!(proof.call_tables, arithmetic_counts());
        assert_eq!(proof.public_output, arithmetic_output());
        assert!(verifies(&proof, &elf, &words));
        proof.public_output[0] ^= 1;
        assert!(!verifies(&proof, &elf, &words), "tampered public output");
    }
}

/// ★ What a user sees proving a 256-bit arithmetic call under the split
/// format (the tree pipeline's default memory format): the trace builder's
/// refusal, naming the call and the format it needs, before any table is
/// built.
#[test]
fn an_arithmetic_call_under_the_split_format_is_refused_by_name() {
    let elf = asm_elf_bytes("test_arith256");
    let refused = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &format(MemoryFormat::Split),
        &super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9),
        &Deviations::default(),
    );
    let why = match refused {
        Err(err) => format!("{err:?}"),
        Ok(_) => panic!("an arithmetic call proves under the split format"),
    };
    assert!(
        why.contains("arithmetic syscall 0x") && why.contains(" requires word memory"),
        "{why}"
    );
}

#[cfg(feature = "test-security")]
#[test]
fn an_arithmetic_block_proves_through_the_default_entry() {
    let (ok, stdout, stderr) = crate::lfm::default_block_tests::child(
        "tests::word_memory_block_tests::an_arithmetic_block_in_its_own_process",
        &[(
            crate::lfm::levels::DEFAULT_BLOCK_CHILD_ENV,
            "arithmetic".to_string(),
        )],
    );
    for line in stdout
        .lines()
        .filter(|line| line.contains("ARITHMETIC BLOCK"))
    {
        println!("{line}");
    }
    assert!(ok, "{stdout}\n{stderr}");
}

#[cfg(feature = "test-security")]
#[test]
#[ignore = "run by an_arithmetic_block_proves_through_the_default_entry"]
fn an_arithmetic_block_in_its_own_process() {
    use crate::lfm::last_level::{ProofCompression, compression_file};
    use crate::lfm::levels::{prove_blake3_block_compression, verify_blake3_block_compression};
    let level = ProofCompression::DEFAULT;
    let elf = asm_elf_bytes("test_arith256");
    let run = prove_blake3_block_compression(&elf, &[], level, true).expect("default entry");
    assert_eq!(run.proofs.len(), 2);
    let statement = run.base_proof.statement();
    assert_eq!(statement.call_tables, arithmetic_counts());
    assert_eq!(statement.public_output, arithmetic_output());
    let file = compression_file(&run, level).expect("last-level file");
    verify_blake3_block_compression(&elf, statement, &file, level).expect("verify both levels");

    let mut tampered = arithmetic_output();
    tampered[0] ^= 1;
    let claimed = block_whir::BlockStatement {
        public_output: &tampered,
        ..statement
    };
    let refused =
        verify_blake3_block_compression(&elf, claimed, &file, level).expect_err("tampered output");
    println!(
        "ARITHMETIC BLOCK: {} levels, {} bytes, {:?}; tampered output: {refused}",
        run.proofs.len(),
        file.len(),
        statement.call_tables
    );
}

/// The index of `kind`'s entry in a build's call tables.
fn call_table_at(
    traces: &crate::tables::trace_builder::Traces,
    kind: crate::call_tables::CallTable,
) -> usize {
    traces
        .call_tables
        .iter()
        .position(|(k, _)| *k == kind)
        .unwrap_or_else(|| panic!("the build holds {kind:?}"))
}

/// ★ A block that made SHA-256 calls and states none of the four SHA-256
/// tables (the statement then states no SHA-256 kind, which the kind
/// relation allows) is refused by the bus balance alone: the CPU's `Ecall`
/// sends, the register reads and the word messages of each call have no
/// counterpart. With that one check off it verifies. So leaving a called
/// kind out is refused by the call's own bus, the argument every call kind
/// leans on.
#[test]
fn a_sha256_block_stating_no_sha256_table_is_refused_by_the_balance_alone() {
    use crate::call_tables::CallTable;
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("test_sha256");
    let mut forged = word_build(&elf, &words);
    for kind in [
        CallTable::Sha256,
        CallTable::Sha256Round,
        CallTable::Sha256Schedule,
        CallTable::Sha256K,
    ] {
        let at = call_table_at(&forged, kind);
        forged.call_tables.remove(at);
    }
    assert!(
        forged.call_tables.is_empty(),
        "test_sha256 calls SHA-256 only"
    );
    let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
    assert!(
        proof.call_tables.is_empty(),
        "the statement states no call table"
    );
    let (all, off) = verdicts_with_and_without_balance(&proof, &elf, &words);
    assert!(
        matches!(
            &all,
            Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
        ),
        "every check: {all:?}"
    );
    assert!(matches!(&off, Ok(Ok(()))), "without the balance: {off:?}");
}

/// ★ Two forged SHA-256 compressions through the real block verifier, each
/// with memory left as the honest run's:
///
/// 1. a constraint alone: one feed-forward carry of the first call's core
///    row flipped (still a bit; no bus reads `CARRY`), so that word's
///    identity `H + LAST = OUT + 2^32·CARRY` fails. Refused; with the
///    constraint check off it verifies.
/// 2. a lookup alone: the call's round 63 output `a'` moved by `2^32` in its
///    high half (the round's carry the other way), the core's `LAST` word
///    moved with it and its feed-forward carry absorbing it, so every
///    constraint holds and memory gets the true result. Refused by the bus
///    balance alone (the moved half is no halfword); with that one check off
///    it verifies.
#[test]
fn a_forged_sha256_row_is_refused_by_the_check_it_breaks() {
    use crate::call_tables::CallTable;
    use crate::tables::types::FE;
    use crate::tables::{sha256, sha256_round as round};
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("test_sha256");

    // 1. The constraint.
    let mut forged = word_build(&elf, &words);
    let core_at = call_table_at(&forged, CallTable::Sha256);
    let core = &mut forged.call_tables[core_at].1[0];
    assert_eq!(core.get_main(0, sha256::MU).canonical_u64(), 1, "a call");
    let carry = core.get_main(0, sha256::CARRY).canonical_u64();
    core.main_table.set(0, sha256::CARRY, FE::from(carry ^ 1));
    let refused = match prove_built(&elf, &mut forged, &words) {
        Err(e) => panic!("the forged build proves: {e:?}"),
        Ok(proof) => {
            let all = verdict(&proof, &elf, &words, VerifierChecks::ALL);
            let off = verdict(
                &proof,
                &elf,
                &words,
                VerifierChecks {
                    constraint: false,
                    ..VerifierChecks::ALL
                },
            );
            assert!(
                matches!(&off, Ok(Ok(()))),
                "a carry flipped, without the constraint check: {off:?}"
            );
            all
        }
    };
    assert!(
        !matches!(&refused, Ok(Ok(()))),
        "a carry flipped, every check: {refused:?}"
    );
    println!("SHA256 FORGED CARRY: refused by {refused:?}");

    // 2. The lookup.
    let mut forged = word_build(&elf, &words);
    let core_at = call_table_at(&forged, CallTable::Sha256);
    let round_at = call_table_at(&forged, CallTable::Sha256Round);
    let ts = *forged.call_tables[core_at].1[0].get_main(0, sha256::TS);
    let up = forged.call_tables[core_at].1[0]
        .get_main(0, sha256::CARRY)
        .canonical_u64()
        == 0;
    let moved = |x: FE, k: u64| if up { x + FE::from(k) } else { x - FE::from(k) };
    let back = |x: FE, k: u64| if up { x - FE::from(k) } else { x + FE::from(k) };
    let table = &mut forged.call_tables[round_at].1[0];
    let row = (0..table.num_rows())
        .find(|&r| {
            *table.get_main(r, round::TS) == ts
                && table.get_main(r, round::INDEX).canonical_u64() == 63
                && table.get_main(r, round::MU).canonical_u64() == 1
        })
        .expect("the first call's round 63");
    let hi = moved(*table.get_main(row, round::OUT_A + 1), 1 << 16);
    table.main_table.set(row, round::OUT_A + 1, hi);
    let c = back(*table.get_main(row, round::CARRY_A), 1);
    assert!(c.canonical_u64() < 256, "the round's carry stays a byte");
    table.main_table.set(row, round::CARRY_A, c);
    let core = &mut forged.call_tables[core_at].1[0];
    let last = moved(*core.get_main(0, sha256::LAST), 1 << 32);
    core.main_table.set(0, sha256::LAST, last);
    let fed = moved(*core.get_main(0, sha256::CARRY), 1);
    core.main_table.set(0, sha256::CARRY, fed);
    let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
    let (all, off) = verdicts_with_and_without_balance(&proof, &elf, &words);
    assert!(
        matches!(
            &all,
            Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
        ),
        "round 63's a' half moved, every check: {all:?}"
    );
    assert!(
        matches!(&off, Ok(Ok(()))),
        "round 63's a' half moved, without the balance: {off:?}"
    );
}

/// The three arithmetic kinds in the order a block states them, with each
/// table's `MU`, `TIMESTAMP_0` and first result limb (`D`, `L`, `Q`).
fn arithmetic_kinds() -> [(crate::call_tables::CallTable, usize, usize, usize); 3] {
    use crate::call_tables::CallTable;
    use crate::tables::{arith256, arith256_div, arith256_wide};
    [
        (
            CallTable::Arith256,
            arith256::cols::MU,
            arith256::cols::TIMESTAMP_0,
            arith256::cols::D,
        ),
        (
            CallTable::Arith256Wide,
            arith256_wide::cols::MU,
            arith256_wide::cols::TIMESTAMP_0,
            arith256_wide::cols::L,
        ),
        (
            CallTable::Arith256Div,
            arith256_div::cols::MU,
            arith256_div::cols::TIMESTAMP_0,
            arith256_div::cols::Q,
        ),
    ]
}

/// A verifier's verdict, as [`verdict`] returns it.
type Verdict = Result<Result<(), block_whir::BlockRefusal>, String>;

/// The verdicts on `proof` with every check and with the bus balance off.
fn verdicts_with_and_without_balance(
    proof: &BlockWhirProof,
    elf: &[u8],
    format: &BlockFormat,
) -> (Verdict, Verdict) {
    let all = verdict(proof, elf, format, VerifierChecks::ALL);
    let off = verdict(
        proof,
        elf,
        format,
        VerifierChecks {
            balance: false,
            ..VerifierChecks::ALL
        },
    );
    (all, off)
}

/// ★ A block that made a 256-bit arithmetic call and states no table for its
/// kind is refused by the bus balance alone (the CPU's call, the register
/// reads and the word messages then have no counterpart), for each of the
/// three kinds left out; with that one check off it verifies. The arithmetic
/// kinds' counterpart of
/// `a_field_call_table_left_out_is_refused_by_the_balance_alone`, through the
/// real block verifier.
#[test]
fn an_arithmetic_call_table_left_out_is_refused_by_the_balance_alone() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("test_arith256");
    let kinds = arithmetic_kinds();
    for (left_out, &(kind, ..)) in kinds.iter().enumerate() {
        let mut forged = word_build(&elf, &words);
        assert_eq!(forged.call_tables[left_out].0, kind, "the build's order");
        forged.call_tables.remove(left_out);
        let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
        assert_eq!(proof.call_tables.len(), kinds.len() - 1);
        let (all, off) = verdicts_with_and_without_balance(&proof, &elf, &words);
        assert!(
            matches!(
                &all,
                Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
            ),
            "{kind:?} left out, every check: {all:?}"
        );
        assert!(
            matches!(&off, Ok(Ok(()))),
            "{kind:?} left out, without the balance: {off:?}"
        );
    }
}

/// ★ An arithmetic call's row moved four cycles later (its call, its
/// register reads and its word messages then name no one's), proved from the
/// built traces, is refused by the bus balance alone, in each of the three
/// tables; with that one check off it verifies.
#[test]
fn a_moved_arithmetic_call_row_is_refused_by_the_balance_alone() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("test_arith256");
    for (k, &(kind, mu, ts, _)) in arithmetic_kinds().iter().enumerate() {
        let mut forged = word_build(&elf, &words);
        assert_eq!(forged.call_tables[k].0, kind, "the build's order");
        let table = &mut forged.call_tables[k].1[0];
        assert_eq!(table.get_main(0, mu).canonical_u64(), 1, "{kind:?}: a call");
        let moved = table.get_main(0, ts).canonical_u64() + 16;
        table
            .main_table
            .set(0, ts, crate::tables::types::FE::from(moved));
        let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
        let (all, off) = verdicts_with_and_without_balance(&proof, &elf, &words);
        assert!(
            matches!(
                &all,
                Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
            ),
            "{kind:?}, every check: {all:?}"
        );
        assert!(
            matches!(&off, Ok(Ok(()))),
            "{kind:?}, without the balance: {off:?}"
        );
    }
}

/// ★ An arithmetic call's row with a wrong result (the low bit of the first
/// limb of `D` in ARITH256, `L` in ARITH256_WIDE, `Q` in ARITH256_DIV
/// flipped, the word it writes with it), proved from the built traces, is
/// refused by the real block verifier, in each table, by two checks each of
/// which refuses it alone: the row's identity (with the bus balance off, the
/// constraint check refuses it) and the buses (with the constraint check
/// off, the balance refuses it: the written word is not memory's).
#[test]
fn an_arithmetic_call_row_with_a_wrong_result_is_refused() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("test_arith256");
    for (k, &(kind, mu, _, result)) in arithmetic_kinds().iter().enumerate() {
        let mut forged = word_build(&elf, &words);
        assert_eq!(forged.call_tables[k].0, kind, "the build's order");
        let table = &mut forged.call_tables[k].1[0];
        assert_eq!(table.get_main(0, mu).canonical_u64(), 1, "{kind:?}: a call");
        let moved = table.get_main(0, result).canonical_u64() ^ 1;
        table
            .main_table
            .set(0, result, crate::tables::types::FE::from(moved));
        let proof = prove_built(&elf, &mut forged, &words).expect("the forged build proves");
        let (all, no_balance) = verdicts_with_and_without_balance(&proof, &elf, &words);
        let no_constraint = verdict(
            &proof,
            &elf,
            &words,
            VerifierChecks {
                constraint: false,
                ..VerifierChecks::ALL
            },
        );
        assert!(
            !matches!(&all, Ok(Ok(()))),
            "{kind:?}, every check: {all:?}"
        );
        assert!(
            matches!(
                &no_balance,
                Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BatchMismatch
            ),
            "{kind:?}, without the balance: the constraint check refuses it: {no_balance:?}"
        );
        assert!(
            matches!(
                &no_constraint,
                Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
            ),
            "{kind:?}, without the constraint check: the balance refuses it: {no_constraint:?}"
        );
    }
}

// =========================================================================
// The BLS12-381 and BN254 field calls
// =========================================================================

const FIELD_KINDS: [crate::call_tables::CallTable; 4] = [
    crate::call_tables::CallTable::Fp381,
    crate::call_tables::CallTable::Fp2Bls381,
    crate::call_tables::CallTable::Fp254,
    crate::call_tables::CallTable::Fp2Bn254,
];

/// The extension-width result for one curve, replayed on the executor reference.
fn field_calls_output(base: executor::fp381::Field, extension: executor::fp381::Field) -> Vec<u8> {
    use executor::fp381::{FieldOp, Value, field_op};
    let mut x: Value = [
        [
            0xffff_ffff_ffff_fffa,
            0x5555_5555_5555_5555,
            99,
            7,
            11,
            0x0fff_ffff_ffff_fffd,
        ],
        [3, 0, 0x1234, 0, 0, 0x0800_0000_0000_0000],
    ];
    let y: Value = [
        [
            0xdead_beef,
            0xffff_ffff_ffff_ffff,
            0xabcd,
            0,
            5,
            0x0fff_ffff_ffff_fff0,
        ],
        [9, 8, 7, 6, 5, 4],
    ];
    let mut d: Value = [[0; 6]; 2];
    // A base-field call reads and writes the first component only.
    let fp = |op, a: &Value, b: &Value| field_op(base, op, a, b).unwrap().d[0];
    let fp2 = |op, a: &Value, b: &Value| field_op(extension, op, a, b).unwrap().d;
    d[0] = fp(FieldOp::Mul, &x, &y);
    x[0] = fp(FieldOp::Add, &x, &y);
    d[0] = fp(FieldOp::Sub, &x, &d);
    d[0] = fp(FieldOp::Mul, &d, &d);
    d = fp2(FieldOp::Mul, &d, &y);
    x = fp2(FieldOp::Sub, &y, &x);
    d = fp2(FieldOp::Add, &d, &x);
    d = fp2(FieldOp::Mul, &d, &d);
    d[0] = fp(FieldOp::Inv, &x, &d);
    d = fp2(FieldOp::Inv, &x, &d);
    // The last call writes one word along, across the component boundary.
    let width = base.words();
    let mut flat: Vec<u64> = d.iter().flat_map(|c| c[..width].iter().copied()).collect();
    let shifted = fp(FieldOp::Mul, &d, &x);
    flat[1..=width].copy_from_slice(&shifted[..width]);
    flat.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn a_field_call_block_verifies_and_refuses_each_tamper() {
    let words = format(MemoryFormat::Words);
    let elf = asm_elf_bytes("test_fp381_calls");
    let traces = word_build(&elf, &words);
    a_word_block_with_field_calls_proves_and_verifies(&elf, &words, &traces);
    a_field_call_table_left_out_is_refused_by_the_balance_alone(&elf, &words, &traces);
    a_moved_field_call_row_is_refused_by_the_balance_alone(&elf, &words, &traces);
    a_field_call_row_with_a_wrong_result_is_refused(&elf, &words, &traces);
    a_field_call_row_failing_only_a_range_lookup_is_refused_by_the_balance_alone(
        &elf, &words, &traces,
    );
}

/// ★ A word block that makes the four kinds of field calls proves and verifies.
/// Each curve runs six base-field and five extension calls, with the result
/// apart, over either operand, over both, and one word along. The proof states
/// one table per kind and MEMW_W rows for their words. Its public output is the
/// reference's; and the statement is refused under the split and fused
/// formats.
fn a_word_block_with_field_calls_proves_and_verifies(
    elf: &[u8],
    words: &BlockFormat,
    fixture: &crate::tables::trace_builder::Traces,
) {
    use executor::fp381::Field;
    let mut built = fixture.clone();
    let kinds: Vec<_> = built
        .call_tables
        .iter()
        .map(|(kind, tables)| (*kind, tables.len()))
        .collect();
    assert_eq!(kinds, FIELD_KINDS.map(|kind| (kind, 1)));
    let mu = crate::tables::fp381::cols::MU;
    let calls: Vec<usize> = built
        .call_tables
        .iter()
        .map(|(_, tables)| {
            let t = &tables[0];
            (0..t.num_rows())
                .filter(|&r| t.get_main(r, mu).canonical_u64() == 1)
                .count()
        })
        .collect();
    assert_eq!(calls, [6, 5, 6, 5], "calls a field");
    let proof = prove_built(elf, &mut built, words).expect("the block proves");
    assert_eq!(proof.call_tables, FIELD_KINDS.map(|kind| [kind.id(), 1]));
    assert!(verifies(&proof, elf, words), "the block verifies");
    let expected = [
        field_calls_output(Field::Fp, Field::Fp2),
        field_calls_output(Field::Fp254, Field::Fp2Bn254),
    ]
    .concat();
    assert_eq!(proof.public_output, expected);
    assert!(proof.word_memory[6] > 0, "MEMW_W tables");
    let streamed = prove(elf, words);
    assert_eq!(streamed.call_tables, proof.call_tables);
    assert_eq!(streamed.public_output, proof.public_output);
    assert!(
        verifies(&streamed, elf, words),
        "the streamed block verifies"
    );
    for other in [MemoryFormat::Split, MemoryFormat::Fused] {
        assert!(
            !verifies(&proof, elf, &format(other)),
            "refused under {other:?}"
        );
    }
}

/// ★ The streamed walk refuses a field-call kind over its cap as the windows
/// arrive, with the plan's message, instead of holding its calls to the
/// finish: under a cap of 2 tables of 2 rows a kind (4 calls),
/// `test_fp381_calls` (6, 5, 6 and 5 calls a kind, in windows of 8 cycles) is
/// refused naming a kind and that cap, whichever way the word chunks leave.
/// (The finish's plan holds the statement's cap of 128, so "at most 2" is the
/// walk's refusal.) At 2 tables of 3 rows (6 calls, exactly its largest
/// kinds') the same run proves and verifies.
#[test]
fn a_field_call_kind_over_its_cap_is_refused_as_the_windows_arrive() {
    use crate::block_whir::WordChunks;
    let elf = asm_elf_bytes("test_fp381_calls");
    let words = format(MemoryFormat::Words);
    let run = |cap: (usize, usize), in_place: bool| {
        let mut options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 3);
        options.drop_streamed_ops = in_place;
        prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &words,
            &options,
            &Deviations {
                field_call_cap: Some(cap),
                word_stream: Some(true),
                word_chunks: Some(if in_place {
                    WordChunks::Parts
                } else {
                    WordChunks::Copy
                }),
                ..Deviations::default()
            },
        )
    };
    for in_place in [false, true] {
        let why = match run((2, 2), in_place) {
            Err(e) => format!("{e:?}"),
            Ok(_) => panic!("in place {in_place}: a kind over its cap proved"),
        };
        assert!(
            why.contains(" count is ") && why.contains(" — a block takes at most 2"),
            "in place {in_place}: {why}"
        );
        let (proof, _) = run((3, 2), in_place)
            .unwrap_or_else(|e| panic!("in place {in_place}: at the cap: {e:?}"));
        assert!(verifies(&proof, &elf, &words), "in place {in_place}");
    }
}

/// The builder of [`word_build_rows`] under the word format, its field calls
/// capped at 2 tables of 2 rows a kind (4 calls); `in_place` streams the
/// word tables, drops the streamed ops and hands the word chunks out as their
/// windows' parts.
fn field_capped_builder(
    program: &executor::elf::Elf,
    in_place: bool,
) -> crate::tables::trace_builder::WindowedTraceBuilder<'_> {
    use crate::tables::trace_builder::WindowedTraceBuilder;
    let words = format(MemoryFormat::Words);
    let builder = WindowedTraceBuilder::new(program, &[], &MaxRowsConfig::small())
        .and_then(|b| b.register_format(words.registers))
        .and_then(|b| b.memw_aligned_order(words.memw_aligned))
        .map(|b| b.keccak_rnd_form(words.keccak_rnd))
        .map(|b| b.ecdas_form(words.ecdas))
        .and_then(|b| b.memory_format(words.memory))
        .and_then(|b| b.page_run_log2(words.page_run_log2))
        .expect("the builder")
        .field_call_cap(2, 2);
    if in_place {
        builder
            .drop_streamed_ops()
            .and_then(|b| b.stream_word_tables())
            .and_then(|b| b.word_chunks_in_place())
            .expect("the builder in place")
    } else {
        builder
    }
}

/// `test_fp381_calls`'s run, and the field calls a kind (in
/// [`executor::fp381::Field::ALL`] order) each of its ECALLs makes.
fn fp381_calls_run() -> (
    executor::elf::Elf,
    Vec<executor::vm::logs::Log>,
    Vec<Option<usize>>,
) {
    use executor::fp381::Field;
    use executor::vm::instruction::decoding::Instruction;
    let elf = asm_elf_bytes("test_fp381_calls");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let run = executor::vm::execution::Executor::new(&program, vec![])
        .expect("the executor")
        .run()
        .expect("the run");
    let kinds = run
        .logs
        .iter()
        .map(|log| {
            let ecall = matches!(
                run.instructions.get(&log.current_pc),
                Some(Instruction::EcallEbreak)
            );
            Field::ALL
                .iter()
                .position(|field| ecall && log.src1_val == field.syscall_number())
        })
        .collect();
    (program, run.logs, kinds)
}

/// ★ The window whose field calls take a kind over its cap refuses itself:
/// pushed window by window (8 cycles each) under a cap of 2 tables of 2 rows
/// a kind, `test_fp381_calls` hands out every window before the one holding
/// its fifth FP381 call (counted here from the run's ECALLs), that window's
/// own push returns exactly `FP381 count is 3 — a block takes at most 2`
/// long before the last window, and every later push returns it again,
/// including the windows that would fit under the cap on their own (the
/// refusal is latched); whichever way the word chunks leave.
#[test]
fn the_window_that_takes_a_field_call_kind_over_its_cap_refuses_itself() {
    use executor::fp381::Field;
    const WANT: &str = "FP381 count is 3 — a block takes at most 2";
    let (program, logs, kinds) = fp381_calls_run();
    let window = 8;
    let body = logs.len() - 1;
    let cut = body - body % window;
    let windows: Vec<_> = (0..cut).step_by(window).collect();
    // The first window whose calls take a kind's running count past 4.
    let mut running = [0usize; Field::ALL.len()];
    let crossing = windows
        .iter()
        .position(|&start| {
            for kind in kinds[start..start + window].iter().flatten() {
                running[*kind] += 1;
            }
            running.iter().any(|&calls| calls > 4)
        })
        .expect("a kind crosses its cap before the last window");
    assert_eq!(
        running[Field::Fp.index()],
        5,
        "FP381 crosses, by one call: {running:?}"
    );
    assert!(
        crossing + 2 < windows.len(),
        "windows walked after the crossing: {crossing} of {}",
        windows.len()
    );
    // The windows after it that a budget without the latch would hand out:
    // each kind's calls kept so far, plus the window's, within the cap (a kind
    // over it has its window's calls dropped, as the budget drops them).
    let mut kept = [0usize; Field::ALL.len()];
    let mut unlatched = 0;
    for (i, &start) in windows.iter().enumerate() {
        let mut calls = [0usize; Field::ALL.len()];
        for kind in kinds[start..start + window].iter().flatten() {
            calls[*kind] += 1;
        }
        let mut over = false;
        for (kept, calls) in kept.iter_mut().zip(calls) {
            if *kept + calls > 4 {
                over = true;
            } else {
                *kept += calls;
            }
        }
        unlatched += usize::from(i > crossing && !over);
    }
    assert!(
        unlatched > 0,
        "a window after the crossing only the latch refuses"
    );
    for in_place in [false, true] {
        let mut builder = field_capped_builder(&program, in_place);
        for (i, &start) in windows.iter().enumerate() {
            let pushed = builder.push_jobs(&logs[start..start + window]);
            match (i < crossing, pushed) {
                (true, Ok(_)) => {}
                (true, Err(e)) => panic!("in place {in_place}: window {i} under the cap: {e:?}"),
                (false, Err(crate::Error::InvalidTableCounts(why))) => {
                    assert_eq!(why, WANT, "in place {in_place}: window {i}")
                }
                (false, Err(e)) => panic!("in place {in_place}: window {i}: {e:?}"),
                (false, Ok(_)) => {
                    panic!("in place {in_place}: window {i} handed out after the crossing")
                }
            }
        }
    }
}

/// ★ A kind that crosses its cap in the last window alone is refused by the
/// finish with the same message: under a cap of 2 tables of 2 rows a kind,
/// `test_fp381_calls` pushed in windows of 8 cycles up to the window holding
/// its fifth FP381 call hands every window out, and the finish, whose window
/// holds that call and the rest of the run, returns exactly
/// `FP381 count is 3 — a block takes at most 2`; whichever way the word
/// chunks leave.
#[test]
fn a_field_call_kind_over_its_cap_in_the_last_window_is_refused_by_the_finish() {
    const WANT: &str = "FP381 count is 3 — a block takes at most 2";
    let (program, logs, kinds) = fp381_calls_run();
    let window = 8;
    let fifth = kinds
        .iter()
        .enumerate()
        .filter(|(_, kind)| **kind == Some(executor::fp381::Field::Fp.index()))
        .nth(4)
        .map(|(at, _)| at)
        .expect("a fifth FP381 call");
    let cut = fifth - fifth % window;
    assert!(cut > 0, "windows pushed before the last");
    let under: usize = kinds[..cut].iter().filter(|kind| kind.is_some()).count();
    assert!(under > 0, "field calls in the pushed windows");
    for in_place in [false, true] {
        let mut builder = field_capped_builder(&program, in_place);
        for (i, w) in logs[..cut].chunks(window).enumerate() {
            if let Err(e) = builder.push_jobs(w) {
                panic!("in place {in_place}: window {i} under the cap: {e:?}");
            }
        }
        match builder.finish(&logs[cut..]) {
            Err(crate::Error::InvalidTableCounts(why)) => {
                assert_eq!(why, WANT, "in place {in_place}")
            }
            Err(e) => panic!("in place {in_place}: {e:?}"),
            Ok(_) => panic!("in place {in_place}: the finish took a kind over its cap"),
        }
    }
}

/// ★ A block that made a field call and states no table for it is refused by
/// the bus balance alone (the CPU's call, the words' messages and the
/// register reads then have no counterpart), for any one kind left out; with
/// that one check off it verifies. So a statement that leaves the kind out
/// is sound: the call's own bus refuses it.
fn a_field_call_table_left_out_is_refused_by_the_balance_alone(
    elf: &[u8],
    words: &BlockFormat,
    fixture: &crate::tables::trace_builder::Traces,
) {
    for left_out in 0..FIELD_KINDS.len() {
        let mut forged = fixture.clone();
        forged.call_tables.remove(left_out);
        let proof = prove_built(elf, &mut forged, words).expect("the forged build proves");
        assert_eq!(proof.call_tables.len(), FIELD_KINDS.len() - 1);
        let all = verdict(&proof, elf, words, VerifierChecks::ALL);
        let off = verdict(
            &proof,
            elf,
            words,
            VerifierChecks {
                balance: false,
                ..VerifierChecks::ALL
            },
        );
        assert!(
            matches!(
                &all,
                Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
            ),
            "kind {left_out} left out, every check: {all:?}"
        );
        assert!(matches!(&off, Ok(Ok(()))), "without the balance: {off:?}");
    }
}

/// ★ A field-call row moved four cycles later (its call, its register reads
/// and its word messages then name no one's), proved from the built traces,
/// is refused by the bus balance alone, in each table.
fn a_moved_field_call_row_is_refused_by_the_balance_alone(
    elf: &[u8],
    words: &BlockFormat,
    fixture: &crate::tables::trace_builder::Traces,
) {
    for kind in 0..FIELD_KINDS.len() {
        let mut forged = fixture.clone();
        let ts = crate::tables::fp381::cols::TIMESTAMP_0;
        let table = &mut forged.call_tables[kind].1[0];
        let moved = table.get_main(1, ts).canonical_u64() + 16;
        table
            .main_table
            .set(1, ts, crate::tables::types::FE::from(moved));
        let proof = prove_built(elf, &mut forged, words).expect("the forged build proves");
        let all = verdict(&proof, elf, words, VerifierChecks::ALL);
        let off = verdict(
            &proof,
            elf,
            words,
            VerifierChecks {
                balance: false,
                ..VerifierChecks::ALL
            },
        );
        assert!(
            matches!(
                &all,
                Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
            ),
            "kind {kind}, every check: {all:?}"
        );
        assert!(matches!(&off, Ok(Ok(()))), "without the balance: {off:?}");
    }
}

/// ★ A field-call row with a wrong result (one limb of `D` moved, the word it
/// writes with it) is refused: no row with another residue satisfies the
/// table's constraints, whatever the buses say.
fn a_field_call_row_with_a_wrong_result_is_refused(
    elf: &[u8],
    words: &BlockFormat,
    fixture: &crate::tables::trace_builder::Traces,
) {
    for kind in 0..FIELD_KINDS.len() {
        let mut forged = fixture.clone();
        let field = forged.call_tables[kind].0.field().expect("a field kind");
        let d = crate::tables::fp381::Layout::of(field).d(0);
        let table = &mut forged.call_tables[kind].1[0];
        let moved = table.get_main(0, d).canonical_u64() ^ 1;
        table
            .main_table
            .set(0, d, crate::tables::types::FE::from(moved));
        let proof = prove_built(elf, &mut forged, words);
        let refused = match &proof {
            Err(_) => true,
            Ok(proof) => !matches!(verdict(proof, elf, words, VerifierChecks::ALL), Ok(Ok(()))),
        };
        assert!(refused, "kind {kind}: a wrong result is refused");
    }
}

/// ★ A field-call row whose only fault is a range lookup, through the real
/// block verifier: in the widest kind (FP2_381) and its last component, one
/// 32-bit word of the canonicality witness `SUB` held as `lo + 2^16` and
/// `hi − 1` (the word, and so every constraint, unchanged; nothing on a
/// memory bus reads `SUB`). Refused by the bus balance alone (`lo + 2^16` is
/// no halfword); with that one check off it verifies. So the table's late
/// `IS_HALF` lookups are enforced by the verifier, not only by the bench.
fn a_field_call_row_failing_only_a_range_lookup_is_refused_by_the_balance_alone(
    elf: &[u8],
    words: &BlockFormat,
    fixture: &crate::tables::trace_builder::Traces,
) {
    use crate::call_tables::CallTable;
    use crate::tables::fp381::{Layout, cols};
    use crate::tables::types::FE;
    let mut forged = fixture.clone();
    let kind = FIELD_KINDS
        .iter()
        .position(|k| *k == CallTable::Fp2Bls381)
        .expect("FP2_381 is a field kind");
    assert_eq!(forged.call_tables[kind].0, CallTable::Fp2Bls381);
    let field = forged.call_tables[kind].0.field().expect("a field kind");
    let layout = Layout::of(field);
    let c = layout.components - 1;
    let table = &mut forged.call_tables[kind].1[0];
    assert_eq!(table.get_main(0, cols::MU).canonical_u64(), 1, "a call");
    let w = (0..layout.limbs() / 2)
        .find(|&w| table.get_main(0, layout.sub(c) + 2 * w + 1).canonical_u64() >= 1)
        .expect("a SUB word with a nonzero high halfword");
    let (lo, hi) = (layout.sub(c) + 2 * w, layout.sub(c) + 2 * w + 1);
    let (lo_v, hi_v) = (
        table.get_main(0, lo).canonical_u64(),
        table.get_main(0, hi).canonical_u64(),
    );
    table.main_table.set(0, lo, FE::from(lo_v + (1 << 16)));
    table.main_table.set(0, hi, FE::from(hi_v - 1));
    let proof = prove_built(elf, &mut forged, words).expect("the forged build proves");
    let (all, off) = verdicts_with_and_without_balance(&proof, elf, words);
    assert!(
        matches!(
            &all,
            Ok(Err(block_whir::BlockRefusal::Proof(e))) if *e == multilinear::Error::BusImbalance
        ),
        "SUB word {w} of component {c} re-split, every check: {all:?}"
    );
    assert!(
        matches!(&off, Ok(Ok(()))),
        "SUB word {w} of component {c} re-split, without the balance: {off:?}"
    );
}

/// The `kzg_bls_cases` guest's input for one point-evaluation call (`0x0a`):
/// the consensus specs' vector `correct_proof_6_5` as the precompile takes it
/// (versioned hash, z, y, commitment, proof).
fn point_evaluation_input() -> Vec<u8> {
    let hex = [
        "01ad7666ef9d8f53b5adf54f029b13b6f171b1d0bd346a2ede315d3e243484ef",
        "564c0a11a0f704f4fc3e8acfe0f8245f0ad1347b378fbf96e206da11a5d36306",
        "0000000000000000000000000000000000000000000000000000000000000000",
        "93efc82d2017e9c57834a1246463e64774e56183bb247c8fc9dd98c56817e878",
        "d97b05f5c8d900acf1fbbbca6f146556a256a681861974cdf6b116467044aa75",
        "c85b01076423a92c3335b93d10bf2fcb99b943a53adc1ab8feb6b475c4688948",
    ]
    .concat();
    let calldata: Vec<u8> = (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
        .collect();
    let mut input = 50_000u64.to_le_bytes().to_vec();
    input.push(0x0a);
    input.extend_from_slice(&(calldata.len() as u32).to_le_bytes());
    input.extend(calldata);
    input
}

/// ★ A KZG point evaluation proves and verifies with the field calls'
/// tables: the `kzg_bls_cases` guest (ethrex's precompile entry with the
/// block guest's crypto provider, as a block runs it) on a valid proof of the
/// consensus specs' vectors, built under the word memory format and proved
/// from its traces. The run makes the call's base-field and extension calls,
/// the SHA-256 compressions of the commitment's versioned hash, and no HINT
/// or ECSM call; the proof states the four SHA-256 kinds, FP381 and FP2_381
/// through the call-table list and verifies; its public output is the run's: success,
/// 50,000 gas, the precompile's 64 bytes. Run on a build server:
///   cargo test -p lambda-vm-prover --release --features test-security --lib \
///     a_kzg_point_evaluation_proves_with_the_field_call_tables -- --ignored --nocapture
#[test]
#[ignore = "a 0.3 M-cycle guest run proved whole; run explicitly on a build server"]
fn a_kzg_point_evaluation_proves_with_the_field_call_tables() {
    use crate::call_tables::CallTable;
    let elf = rust_elf_bytes("kzg_bls_cases");
    let input = point_evaluation_input();
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let run = executor::vm::execution::Executor::new(&program, input.clone())
        .expect("the executor")
        .run()
        .expect("the run");
    let output = &run.return_values.memory_values;
    assert_eq!(output[0], 0, "the call succeeds");
    assert_eq!(output[1..9], 50_000u64.to_le_bytes(), "its gas");
    assert_eq!(output[9..13], 64u32.to_le_bytes(), "its output's length");

    let words = format(MemoryFormat::Words);
    let max_rows = MaxRowsConfig::uniform(1 << 16);
    let start = std::time::Instant::now();
    let mut built = word_build_rows(&elf, &words, &input, &max_rows, 1 << 12);
    let rows: Vec<(CallTable, usize, usize)> = built
        .call_tables
        .iter()
        .map(|(kind, tables)| {
            (
                *kind,
                tables.len(),
                tables.iter().map(|t| t.num_rows()).sum(),
            )
        })
        .collect();
    let built_in = start.elapsed();
    let options = super::block_whir_tests::streamed(max_rows, 3, 12);
    let proof = prove_built_with(&elf, &mut built, &words, &options).expect("the block proves");
    let proved_in = start.elapsed() - built_in;
    assert_eq!(
        proof.call_tables,
        [
            CallTable::Sha256,
            CallTable::Sha256Round,
            CallTable::Sha256Schedule,
            CallTable::Sha256K,
            CallTable::Fp381,
            CallTable::Fp2Bls381,
        ]
        .map(|kind| [kind.id(), 1])
    );
    let c = &proof.table_counts;
    assert!(c.hint == 0 && c.ecsm == 0, "no HINT or ECSM table: {c:?}");
    let start = std::time::Instant::now();
    assert!(verifies(&proof, &elf, &words), "the block verifies");
    assert_eq!(&proof.public_output, output, "the run's public output");
    println!(
        "KZG POINT EVALUATION BLOCK: {} cycles, call tables {rows:?}, word tables {:?}, \
         built in {built_in:.1?}, proved in {proved_in:.1?}, verified in {:.1?}",
        run.logs.len(),
        proof.word_memory,
        start.elapsed()
    );
}
