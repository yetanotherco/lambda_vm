//! What the block verifier holds as its own constants, from the prover crate
//! (whose tests CI runs): a WHIR chain's domain against the configured rate,
//! the query count every accepted format and statement derives, and BITWISE's
//! fixed height, which holds that count at the production one.

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField as F;
use multilinear::mle::Mle;
use multilinear::whir::Domain;
use multilinear::whir_chain::{
    ArgueFormat, ChainConfig, ChainFormat, GrindBits, GroupFold, StackVars, commit, prove, verify,
};
use multilinear::whir_hash::KeccakWhir;
use stark::proof::options::ProofOptions;

use crate::block_whir::{self, BlockFormat, BlockOptions, Deviations, prove_block_whir_with};
use crate::multilinear_prove::chain_config_under;
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use crate::zf_format::ZfFormat;

type FE = FieldElement<F>;

/// ★ A WHIR chain verified against a domain off its configuration's rate is
/// refused by name (`Error::DomainRateMismatch`), one size smaller or one
/// larger; against its own domain it verifies.
#[test]
fn a_chain_on_a_domain_off_its_rate_is_refused() {
    let cfg = ChainConfig {
        log_blowup: 1,
        log_folding: 2,
        num_queries: 3,
        grind: GrindBits::default(),
        format: ChainFormat::DEFAULT,
    };
    let num_vars = 6;
    let f = Mle::new(
        (0..1u64 << num_vars)
            .map(|i| FE::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 13))
            .collect(),
    )
    .expect("a cube");
    let z: Vec<FE> = (0..num_vars).map(|i| FE::from(101 + i as u64)).collect();
    let y = f.evaluate(&z).expect("a point of the cube");
    let transcript = || DefaultTranscript::<F>::new(b"a chain's domain");
    let (commitment, domain) = commit::<F, KeccakWhir>(&f, &cfg, true).expect("commits");
    let proof = prove::<F, F, _, KeccakWhir>(&f, &z, &commitment, &domain, &cfg, &mut transcript())
        .expect("proves");
    let rate = num_vars + cfg.log_blowup;
    let check = |domain: &Domain<F>| {
        verify::<F, F, _, KeccakWhir>(
            &proof,
            &commitment.root(),
            &z,
            y,
            domain,
            &cfg,
            &mut transcript(),
        )
    };
    for log_size in [rate - 1, rate + 1] {
        assert_eq!(
            check(&Domain::<F>::new(log_size).expect("a domain")),
            Err(multilinear::Error::DomainRateMismatch {
                expected: rate,
                got: log_size
            }),
            "a domain of 2^{log_size} points"
        );
    }
    assert_eq!(check(&domain), Ok(()), "its own domain");
}

/// ★ The query count from the code's own rule, at the default format, by
/// tallest stack: 229 from 23 variables, 228 from 15 to 22, fewer below. A
/// one-column table of `n` variables has a stack of `n`, so `[(1, n)]` makes
/// the tallest stack exactly `n`; BITWISE (21 columns of 2^20 rows) stacks to
/// 25.
#[test]
#[cfg_attr(feature = "test-security", ignore = "requires production posture")]
fn the_query_count_by_tallest_stack_at_the_default() {
    let q = |shapes: &[(usize, usize)]| chain_config_under(&ZfFormat::DEFAULT, shapes).num_queries;
    assert_eq!(q(&[(21, 20)]), 229);
    assert_eq!(q(&[(1, 23)]), 229);
    assert_eq!(q(&[(1, 22)]), 228);
    assert_eq!(q(&[(1, 15)]), 228);
    assert_eq!(q(&[(1, 14)]), 227);
    assert_eq!(q(&[(1, 7)]), 226);
    assert_eq!(q(&[(1, 6)]), 224);
    // BITWISE at 2^17: a stack of 22, the first height at 228.
    assert_eq!(q(&[(21, 18)]), 229);
    assert_eq!(q(&[(21, 17)]), 228);
}

/// ★ Every WHIR format `ZfFormat::from_lookup` accepts that moves the query
/// count — blowup, grind bits, grind placement, fold schedule and stack — at
/// BITWISE's stack (25) and at 27: the count is the (blowup, grind bits) pair's
/// alone, 229 / 225 / 114 / 112.
#[test]
#[cfg_attr(feature = "test-security", ignore = "requires production posture")]
fn every_accepted_format_runs_its_query_count() {
    for blowup in ["2", "4"] {
        for bits in ["18", "20"] {
            for grind in ["query", "all"] {
                for folds in ["uniform4", "first5", "first6"] {
                    for stack in ["25", "26", "27"] {
                        let pairs = [
                            (crate::zf_format::ENV_WHIR_BLOWUP, blowup),
                            (crate::zf_format::ENV_WHIR_GRIND_BITS, bits),
                            (crate::zf_format::ENV_WHIR_GRIND, grind),
                            (crate::zf_format::ENV_WHIR_FOLDS, folds),
                            (crate::zf_format::ENV_WHIR_STACK, stack),
                        ];
                        let f = ZfFormat::from_lookup(|k| {
                            pairs
                                .iter()
                                .find(|(n, _)| *n == k)
                                .map(|(_, v)| v.to_string())
                        })
                        .expect("an accepted format");
                        let at25 = chain_config_under(&f, &[(21, 20)]).num_queries;
                        let at27 = chain_config_under(&f, &[(21, 20), (64, 21)]).num_queries;
                        let want = match (blowup, bits) {
                            ("2", "18") => 229,
                            ("2", "20") => 225,
                            ("4", "18") => 114,
                            _ => 112,
                        };
                        assert_eq!(
                            (at25, at27),
                            (want, want),
                            "blowup {blowup} bits {bits} grind {grind} folds {folds} stack {stack}"
                        );
                    }
                }
            }
        }
    }
}

fn small_format() -> BlockFormat {
    let mut zf = ZfFormat::DEFAULT;
    zf.whir_stack = StackVars::new(10).expect("a valid stack");
    BlockFormat {
        zf,
        group_polys: block_whir::BLOCK_GROUP_POLYS,
        b3_rounds: crate::block_whir::B3Rounds::Fri,
        max_groups: block_whir::BLOCK_MAX_GROUPS,
        prepared: true,
        argue: ArgueFormat::PerTable,
        group: GroupFold::Indexed,

        leaf_query: crate::lfm::whir_chain::LeafQuery::V1,
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Full,
        memw_aligned: crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        registers: crate::tables::register::RegisterFormat::Tokens32,
        memory: crate::tables::fused_memory::MemoryFormat::Split,
        ecdas: crate::tables::ecdas::EcdasForm::Bytes,
        page_run_log2: 0,
    }
}

fn small_options() -> BlockOptions {
    BlockOptions {
        max_rows: MaxRowsConfig::default(),
        keccak_rnd_rows_log2: 16,
        ecdas_rows_log2: block_whir::BLOCK_ECDAS_ROWS_LOG2,
        keccak_rows_log2: block_whir::BLOCK_KECCAK_ROWS_LOG2,
        ecsm_rows_log2: block_whir::BLOCK_ECSM_ROWS_LOG2,
        copy_rows_log2: block_whir::BLOCK_COPY_ROWS_LOG2,
        drop_levels: multilinear::whir_commit::TreeDrop::uniform(3),
        window_log2: None,
        drop_streamed_ops: false,
        layout_workers: 0,
        layout_ahead: Some(2),
        narrow: stark::multilinear_block::Narrowing::Card { min_cells: 0 },
        upload_ahead: true,
        memlog: false,
        finish_keccak_rnd_chunks: true,
        finish_cuts: true,
        finish_stream: true,
        rest_layout_bytes: Some(1 << 20),
        rest_build_bytes: None,
        pack_finished: true,
        gpack: true,
        regen: None,
        phase_b_overlap: stark::multilinear_block::PhaseBOverlap::Off,
    }
}

/// ★ The frame holds BITWISE to its fixed 2^20 rows, so the query count stays
/// 229 by a rule of its own: the honest statement frames at 229; one with every
/// table at four rows, BITWISE included, or with BITWISE alone at 2^17 (which
/// would derive 226 and 228) is refused by name; and one with every other
/// table small but BITWISE at its height frames, still at 229.
#[test]
#[cfg_attr(feature = "test-security", ignore = "requires production posture")]
fn the_frame_refuses_a_bitwise_table_off_its_fixed_height() {
    let elf = asm_elf_bytes("sub");
    let format = small_format();
    let opts = ProofOptions::default_test_options();
    let proof = prove_block_whir_with(
        &elf,
        &[],
        &opts,
        &format,
        &small_options(),
        &Deviations::default(),
    )
    .expect("the block proves")
    .0;
    let honest = block_whir::block_frame(proof.statement(), &elf, &opts, &format).expect("frame");
    assert_eq!(
        honest.airs.air_refs()[block_whir::BITWISE_TABLE].name(),
        "BITWISE",
        "BITWISE is the first table"
    );
    assert_eq!(honest.shapes[block_whir::BITWISE_TABLE], (21, 20));
    assert_eq!(honest.config.num_queries, 229);

    let frame_at = |heights: &[u8]| {
        block_whir::block_frame(
            block_whir::BlockStatement {
                table_num_vars: heights,
                ..proof.statement()
            },
            &elf,
            &opts,
            &format,
        )
    };
    let refused_by_name = |heights: &[u8]| match frame_at(heights) {
        Err(crate::Error::InvalidTableCounts(why)) => why.starts_with("BITWISE states"),
        _ => false,
    };
    assert!(
        refused_by_name(&vec![2u8; proof.table_num_vars.len()]),
        "every table at four rows"
    );
    let small: Vec<u8> = proof.table_num_vars.iter().map(|&h| h.min(12)).collect();
    let mut bitwise_17 = small.clone();
    bitwise_17[block_whir::BITWISE_TABLE] = 17;
    assert!(refused_by_name(&bitwise_17), "BITWISE alone at 2^17");
    let mut bitwise_20 = small;
    bitwise_20[block_whir::BITWISE_TABLE] = 20;
    let frame = frame_at(&bitwise_20).expect("BITWISE at its height frames");
    assert_eq!(frame.config.num_queries, 229, "BITWISE holds the count");
}

/// Format knobs a verifier's process could carry, each off the default: the
/// WHIR blowup, grind bits and folds, the leaves' query check and scale, the
/// leaves' share form, the GKR packing, the KECCAK_RND, MEMW_A and ECDAS forms, the
/// register format and the memory format. The memory word is `split`, off the
/// production format's fused tables; the parent also runs the child under
/// `fused` ([`MEMORY_WORDS`]), off the verifier's pinned split format, so each
/// side sees a word off its own default.
const OFF_DEFAULT: [(&str, &str); 12] = [
    (crate::zf_format::ENV_WHIR_BLOWUP, "4"),
    (crate::zf_format::ENV_WHIR_GRIND_BITS, "20"),
    (crate::zf_format::ENV_WHIR_FOLDS, "uniform4"),
    (crate::lfm::whir_block::LEAF_QUERY_ENV, "v1"),
    ("LFM_WHIR_SHARE_INVERSE", "0"),
    ("BLOCK_WHIR_ARGUE_PACK", "off"),
    ("BLOCK_WHIR_KECCAK_RND", "full"),
    ("BLOCK_WHIR_MEMW_A", "lt"),
    ("BLOCK_WHIR_ECDAS", "bytes"),
    ("BLOCK_WHIR_REGISTERS", "tokens32"),
    ("BLOCK_WHIR_MEMORY", "split"),
    ("BLOCK_WHIR_PAGE_RUN", "2"),
];

/// The memory words the child runs under: `split`, off the production
/// format's default, and `fused`, off the pinned format's.
const MEMORY_WORDS: [&str; 2] = ["split", "fused"];

/// ★ The block verifier reads no format from its environment. In a process of
/// its own whose environment sets every knob in [`OFF_DEFAULT`]
/// ([`the_pinned_presets_hold_under_an_environment_off_the_default`]), the
/// prover's format follows the environment while the verifier's presets stay
/// the pinned constants. So a verifier left with `LAMBDA_VM_ZF_WHIR_BLOWUP=4`
/// still checks a proof at the production format: it verifies a production
/// proof and refuses one made at blowup 4, whose statement binds the other
/// rate.
#[test]
#[cfg_attr(feature = "test-security", ignore = "requires production posture")]
fn the_block_verifier_reads_no_format_from_its_environment() {
    let name =
        "tests::verifier_pin_tests::the_pinned_presets_hold_under_an_environment_off_the_default";
    for memory in MEMORY_WORDS {
        let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args([
                "--exact",
                name,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .envs(OFF_DEFAULT)
            .env("BLOCK_WHIR_MEMORY", memory)
            .output()
            .expect("the test binary runs");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "the child under the knobs, BLOCK_WHIR_MEMORY={memory}:\n{stdout}\n{stderr}"
        );
    }
}

/// Run by [`the_block_verifier_reads_no_format_from_its_environment`] in a
/// process whose environment is [`OFF_DEFAULT`]; refuses to run anywhere else.
#[test]
#[ignore = "run in a process of its own by the_block_verifier_reads_no_format_from_its_environment"]
fn the_pinned_presets_hold_under_an_environment_off_the_default() {
    use crate::lfm::whir_block::{pinned_verifier_presets, share_inverse, verifier_presets_at};
    use crate::lfm::whir_chain::LeafQuery;
    use crate::zf_format::WhirBlowup;
    use multilinear::whir_chain::LeafOrder;
    let memory = std::env::var("BLOCK_WHIR_MEMORY").unwrap_or_default();
    assert!(
        OFF_DEFAULT
            .iter()
            .filter(|(k, _)| *k != "BLOCK_WHIR_MEMORY")
            .all(|(k, v)| std::env::var(k).as_deref() == Ok(*v))
            && MEMORY_WORDS.contains(&memory.as_str()),
        "run by its parent, under the knobs"
    );
    let knob = match memory.as_str() {
        "split" => crate::tables::fused_memory::MemoryFormat::Split,
        _ => crate::tables::fused_memory::MemoryFormat::Fused,
    };
    // The prover's format is the environment's.
    let production = BlockFormat::production();
    assert_eq!(production.zf.whir_blowup, 4);
    assert_eq!(production.zf.whir_grind_bits, 20);
    assert_ne!(production.zf.whir_folds, ZfFormat::DEFAULT.whir_folds);
    assert_eq!(production.leaf_query, LeafQuery::V1);
    assert!(!share_inverse());
    let harness = crate::lfm::block_settings::BlockSettings::from_env().expect("the knobs read");
    assert_eq!(
        harness.format.argue,
        multilinear::whir_chain::ArgueFormat::Batched {
            bin_log_cells: 26,
            pack: multilinear::whir_chain::GkrPack::Off,
            ladder: multilinear::whir_chain::GkrLadder::Single,
        },
        "the harness's argue follows its packing knob"
    );
    assert_eq!(
        harness.format.keccak_rnd,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
        "the harness's KECCAK_RND follows its knob"
    );
    assert_eq!(
        harness.format.memw_aligned,
        crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        "the harness's MEMW_A follows its knob"
    );
    assert_eq!(
        production.memw_aligned,
        crate::tables::memw_aligned::MemwAlignedOrder::Limbs,
        "the prover's own production format reads no MEMW_A knob"
    );
    assert_eq!(
        harness.format.ecdas,
        crate::tables::ecdas::EcdasForm::Bytes,
        "the harness's ECDAS form follows its knob"
    );
    assert_eq!(
        production.ecdas,
        crate::tables::ecdas::EcdasForm::Halves,
        "the prover's own production format reads no ECDAS knob"
    );
    assert_eq!(
        harness.format.registers,
        crate::tables::register::RegisterFormat::Tokens32,
        "the harness's register format follows its knob"
    );
    assert_eq!(
        production.registers,
        crate::tables::register::RegisterFormat::InRow,
        "the prover's own production format reads no register knob"
    );
    assert_eq!(
        harness.format.memory, knob,
        "the harness's memory format follows its knob"
    );
    assert_eq!(
        crate::lfm::block_settings::memory_setting(Some(&memory), true),
        Ok(knob),
        "a base-only process's memory format follows its knob"
    );
    assert_eq!(
        production.memory,
        crate::tables::fused_memory::MemoryFormat::Fused,
        "the prover's own production format reads no memory knob"
    );
    assert_eq!(
        harness.format.page_run_log2, 2,
        "the harness's page runs follow their knob"
    );
    assert_eq!(
        production.page_run_log2,
        crate::block_whir::BLOCK_PAGE_RUN_LOG2,
        "the prover's own production format reads no page-run knob"
    );

    // The verifier's is not.
    let debug = |o: &ProofOptions| format!("{o:?}");
    let pinned = pinned_verifier_presets(GroupFold::Indexed);
    assert_eq!(pinned.format.zf, ZfFormat::DEFAULT);
    assert_eq!(pinned.format.leaf_query, LeafQuery::Lean);
    assert_eq!(pinned.format.group, GroupFold::Indexed);
    assert_eq!(
        pinned.format.argue,
        multilinear::whir_chain::ArgueFormat::BATCHED,
        "the verifier's packing is its named constant, not the environment's"
    );
    assert_eq!(
        pinned.format.keccak_rnd,
        crate::tables::keccak_rnd::KeccakRndForm::Lean,
        "the verifier's KECCAK_RND form is its named constant, not the environment's"
    );
    assert_eq!(
        pinned.format.memw_aligned,
        crate::tables::memw_aligned::MemwAlignedOrder::Limbs,
        "the verifier's MEMW_A form is its named constant, not the environment's"
    );
    assert_eq!(
        pinned.format.ecdas,
        crate::tables::ecdas::EcdasForm::Halves,
        "the verifier's ECDAS form is its named constant, not the environment's"
    );
    assert_eq!(
        pinned.format.registers,
        crate::tables::register::RegisterFormat::InRow,
        "the verifier's register format is its named constant, not the environment's"
    );
    assert_eq!(
        pinned.format.memory,
        crate::tables::fused_memory::MemoryFormat::Split,
        "the verifier's memory format is its named constant, not the environment's"
    );
    assert_eq!(
        pinned.format.page_run_log2,
        crate::block_whir::BLOCK_PAGE_RUN_LOG2,
        "the verifier's page runs are its named constant, not the environment's"
    );
    assert!(pinned.share_inverse);
    assert_eq!(
        debug(&pinned.base_options),
        debug(&crate::lfm::proof::block_base_options_under(
            &ZfFormat::DEFAULT
        ))
    );
    assert_eq!(
        debug(&pinned.wrap_options),
        debug(&crate::lfm::proof::aggregation_wrap_options_under(
            &ZfFormat::DEFAULT
        ))
    );

    // The named-choice form sets its five and pins the rest, folds and grind
    // included.
    let at = verifier_presets_at(
        GroupFold::Indexed,
        WhirBlowup::Four,
        LeafOrder::Natural,
        multilinear::whir_chain::Round0Trees::Each,
        LeafQuery::V1,
        multilinear::whir_chain::GkrPack::PRODUCTION,
        crate::tables::fused_memory::MemoryFormat::Split,
        0,
    )
    .expect("named choices");
    assert_eq!(
        at.format.zf,
        ZfFormat {
            whir_blowup: 4,
            whir_leaves: LeafOrder::Natural,
            whir_trees: multilinear::whir_chain::Round0Trees::Each,
            ..ZfFormat::DEFAULT
        }
    );
    assert_eq!(at.format.leaf_query, LeafQuery::V1);
    assert_eq!(
        at.format.argue,
        multilinear::whir_chain::ArgueFormat::BATCHED,
        "the packing named PRODUCTION is the production argue"
    );
    assert_eq!(
        at.format.keccak_rnd,
        crate::tables::keccak_rnd::KeccakRndForm::Lean,
        "the named-choice presets hold the pinned KECCAK_RND form"
    );
    assert!(at.share_inverse);

    // The concrete case: a blowup-4 proof is not taken for a production block
    // proof. Over one statement (the median mix's), the plan the verifier
    // derives is the pinned format's, and its block id, which a top must claim
    // (`top_claims`), is neither the one a blowup-4 prover's plan publishes
    // (the pinned format at blowup 4) nor the one the environment's format
    // would give; so the top of a tree proved at blowup 4 claims another
    // block, and the verifier refuses it.
    use crate::lfm::whir_block::{WhirBlockPlan, verifier_plan};
    let elf: &[u8] = include_bytes!("../lfm/testdata/poc_rodata_commit.elf");
    let pinned_format = pinned.format;
    let statement = median_statement(elf, &pinned.base_options, &pinned_format);
    let verifier = verifier_plan(elf, statement.view(), &pinned).expect("the verifier's plan");
    let prover_at = |format: &BlockFormat| {
        WhirBlockPlan::derive(
            elf,
            &crate::lfm::proof::block_base_options_under(&format.zf),
            format,
            statement.view(),
            None,
        )
        .expect("the prover's plan")
    };
    let blowup_4 = BlockFormat {
        zf: ZfFormat {
            whir_blowup: 4,
            ..ZfFormat::DEFAULT
        },
        ..pinned_format
    };
    assert_ne!(
        verifier.id(),
        prover_at(&blowup_4).id(),
        "a blowup-4 tree claims another block"
    );
    assert_ne!(
        verifier.id(),
        prover_at(&production).id(),
        "the environment's format claims another block"
    );
    assert_eq!(
        verifier.id(),
        prover_at(&pinned_format).id(),
        "a production prover's plan claims the verifier's block"
    );

    // The round-0 trees are a named choice like the rest: the verifier at the
    // other one derives another block, a prover of that one claims it, and
    // one tree a run under the natural order has no presets at all.
    use multilinear::whir_chain::Round0Trees;
    let other = match pinned_format.zf.whir_trees {
        Round0Trees::Each => Round0Trees::One,
        Round0Trees::One => Round0Trees::Each,
    };
    let named = verifier_presets_at(
        GroupFold::Indexed,
        WhirBlowup::Two,
        LeafOrder::Coset,
        other,
        pinned_format.leaf_query,
        multilinear::whir_chain::GkrPack::PRODUCTION,
        crate::tables::fused_memory::MemoryFormat::Split,
        0,
    )
    .expect("the other trees");
    assert_eq!(named.format.zf.whir_trees, other);
    let other_verifier = verifier_plan(elf, statement.view(), &named).expect("the other plan");
    assert_ne!(
        other_verifier.id(),
        verifier.id(),
        "the other trees claim another block"
    );
    assert_eq!(
        other_verifier.id(),
        prover_at(&named.format).id(),
        "a prover of the other trees claims that verifier's block"
    );
    assert!(
        verifier_presets_at(
            GroupFold::Indexed,
            WhirBlowup::Two,
            LeafOrder::Natural,
            Round0Trees::One,
            pinned_format.leaf_query,
            multilinear::whir_chain::GkrPack::PRODUCTION,
            crate::tables::fused_memory::MemoryFormat::Split,
            0,
        )
        .is_err(),
        "one tree a run under the natural order is refused"
    );
}

/// A hand-built block statement for `sub` under the pinned format: `counts`
/// (and one fused memory table of each kind when the format fuses memory),
/// every table at four rows but BITWISE at its fixed 2^20, each table a group
/// of its own but every table after BITWISE in one group.
fn frame_counts(
    elf: &[u8],
    counts: &crate::TableCounts,
) -> Result<block_whir::BlockFrame, crate::Error> {
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &program,
        &[],
        0,
        usize::MAX,
    )
    .expect("pages")
    .len();
    let format = BlockFormat::pinned();
    // One MEM_LOAD and one MEM_STORE table under the fused memory format.
    let fused: [u64; 2] = match format.memory {
        crate::tables::fused_memory::MemoryFormat::Fused => [1, 1],
        crate::tables::fused_memory::MemoryFormat::Split
        | crate::tables::fused_memory::MemoryFormat::Words => [0, 0],
    };
    let tables = counts.total().expect("a total")
        + crate::FIXED_TABLE_COUNT
        + pages
        + (fused[0] + fused[1]) as usize;
    let mut heights = vec![2u8; tables];
    heights[block_whir::BITWISE_TABLE] = crate::tables::bitwise::NUM_VARS as u8;
    let groups: Vec<Vec<u32>> = vec![vec![0], (1..tables as u32).collect()];
    block_whir::block_frame(
        block_whir::BlockStatement {
            table_num_vars: &heights,
            runtime_page_ranges: &[],
            table_counts: counts,
            public_output: &[],
            num_private_input_pages: 0,
            groups: &groups,
            fused_memory: fused,
            word_memory: [0; 7],
            call_tables: &[],
        },
        elf,
        &ProofOptions::default_test_options(),
        &format,
    )
}

/// ★ The block's caps on its chunked families hold through the frame, not only
/// in the helper: a statement one table over the cap of COPY, KECCAK,
/// KECCAK_RND, ECSM or ECDAS is refused by the frame, by name, while the same
/// statement at one table of each frames.
#[test]
fn the_frame_refuses_a_chunked_family_over_its_cap() {
    let elf = asm_elf_bytes("sub");
    let one_each = crate::TableCounts {
        cpu: 1,
        lt: 1,
        memw: 1,
        memw_aligned: 2,
        load: 1,
        mul: 1,
        dvrm: 1,
        shift: 1,
        branch: 1,
        memw_register: 1,
        eq: 1,
        bytewise: 1,
        store: 1,
        cpu32: 1,
        keccak: 1,
        keccak_rnd: 1,
        ecsm: 1,
        ecdas: 1,
        hint: 1,
        copy: 1,
        blake3: 1,
        is_wh: 1,
        ecrec: 1,
    };
    frame_counts(&elf, &one_each).expect("one table of each frames");
    type Count = fn(&mut crate::TableCounts) -> &mut usize;
    let families: [(&str, usize, Count); 5] = [
        ("copy", block_whir::BLOCK_MAX_COPY, |c| &mut c.copy),
        ("keccak", block_whir::BLOCK_MAX_KECCAK, |c| &mut c.keccak),
        ("keccak_rnd", block_whir::BLOCK_MAX_KECCAK_RND, |c| {
            &mut c.keccak_rnd
        }),
        ("ecsm", block_whir::BLOCK_MAX_ECSM, |c| &mut c.ecsm),
        ("ecdas", block_whir::BLOCK_MAX_ECDAS, |c| &mut c.ecdas),
    ];
    for (name, cap, count) in families {
        let mut over = one_each.clone();
        *count(&mut over) = cap + 1;
        let why = match frame_counts(&elf, &over) {
            Err(crate::Error::InvalidTableCounts(why)) => why,
            Err(other) => panic!("{name}: {} tables refused otherwise: {other:?}", cap + 1),
            Ok(_) => panic!("{name}: {} tables framed", cap + 1),
        };
        assert_eq!(
            why,
            format!("{name} count is {} — a block takes at most {cap}", cap + 1),
            "{name}: refused by its cap"
        );
    }
}

use crate::block_whir::OwnedBlockStatement;

const MEDIAN_MIX: &[(&str, &[(usize, usize)])] = &[
    // COMMIT's table then; COPY sits in its place now, and the old guest wrote its
    // 160-byte output through it in one table of this height.
    ("COPY", &[(256, 1)]),
    ("KECCAK", &[(1 << 17, 1)]),
    ("KECCAK_RND", &[(1 << 16, 35), (1 << 15, 1)]),
    ("ECSM", &[(2048, 1)]),
    ("ECDAS", &[(1 << 17, 4)]),
    ("HINT", &[(1024, 1)]),
    ("CPU", &[(1 << 21, 142), (1 << 20, 1)]),
    // LT's tables as the median block makes them with MEMW_A's timestamp order
    // by the step's limbs (no MEMW_A comparison in LT; the guest 938c3699, its
    // 38 tables' heights in AIR order 20 ×3, 17, 15, 18, 19 ×11, 17, 15, 16 ×2,
    // 18, 19 ×12, 18 ×2, 19, 17), the rest of the mix as above.
    (
        "LT",
        &[
            (1 << 20, 3),
            (1 << 19, 24),
            (1 << 18, 4),
            (1 << 17, 3),
            (1 << 16, 2),
            (1 << 15, 2),
        ],
    ),
    ("SHIFT", &[(1 << 21, 10), (1 << 20, 1)]),
    ("MEMW", &[(1 << 21, 5)]),
    ("MEMW_A", &[(1 << 21, 50), (1 << 17, 1)]),
    ("LOAD", &[(1 << 21, 31)]),
    ("MUL", &[(1 << 20, 1), (1 << 17, 1)]),
    ("DVRM", &[(1 << 14, 1)]),
    (
        "BRANCH",
        &[(1 << 19, 11), (1 << 18, 1), (1 << 17, 1), (1 << 14, 2)],
    ),
    ("PAGE", &[]),
    ("MEMW_R", &[(1 << 21, 292), (1 << 19, 1)]),
    (
        "EQ",
        &[(1 << 18, 4), (1 << 17, 1), (1 << 15, 1), (1 << 14, 2)],
    ),
    (
        "BYTEWISE",
        &[(1 << 20, 7), (1 << 19, 1), (1 << 18, 1), (1 << 17, 2)],
    ),
    ("STORE", &[(1 << 21, 23), (1 << 17, 1)]),
    ("CPU32", &[(1 << 20, 1)]),
];
const MEDIAN_PAGES: usize = 198;
/// MEMW_R's slot under the in-row register format (the production one): the
/// residual register table, one table (the median block's 1.24 M rows of
/// word instructions', chips', HALT's accesses and keep-alives), in place of
/// [`MEDIAN_MIX`]'s MEMW_R tables.
const MEDIAN_RESIDUAL: &[(usize, usize)] = &[(1 << 21, 1)];
const RUNTIME_PAGE_BASE: u64 = 0x4000_0000;

/// The statement of [`MEDIAN_MIX`] over `elf_bytes`, its groups packed as the
/// prover packs them ([`stark::multilinear_block::block_groups`]), its tables
/// in `format`'s register form (under the in-row one, MEMW_R's slot is
/// [`MEDIAN_RESIDUAL`] and the CPU, REGISTER and HALT take their in-row AIRs).
fn median_statement(
    elf_bytes: &[u8],
    opts: &crate::ProofOptions,
    format: &BlockFormat,
) -> OwnedBlockStatement {
    let elf = executor::elf::Elf::load(elf_bytes).expect("load the ELF");
    let elf_pages = crate::tables::trace_builder::Traces::page_configs_from_elf(&elf).len();
    let mut counts = crate::TableCounts {
        cpu: 0,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 0,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 0,
        keccak_rnd: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    };
    let in_row = format.registers == crate::tables::register::RegisterFormat::InRow;
    let mut rows: Vec<usize> = vec![32; crate::FIXED_TABLE_COUNT];
    for &(kind, runs) in MEDIAN_MIX {
        let runs = if in_row && kind == "MEMW_R" {
            MEDIAN_RESIDUAL
        } else {
            runs
        };
        if kind == "PAGE" {
            // Every page table is one row a byte of its page (`page::DEFAULT_PAGE_SIZE`).
            rows.extend(std::iter::repeat_n(
                crate::tables::page::DEFAULT_PAGE_SIZE,
                elf_pages,
            ));
            rows.extend(std::iter::repeat_n(1 << 18, MEDIAN_PAGES - elf_pages));
            continue;
        }
        let n: usize = runs.iter().map(|&(_, c)| c).sum();
        rows.extend(runs.iter().flat_map(|&(r, c)| std::iter::repeat_n(r, c)));
        let slot = match kind {
            "COPY" => &mut counts.copy,
            "KECCAK" => &mut counts.keccak,
            "KECCAK_RND" => &mut counts.keccak_rnd,
            "ECSM" => &mut counts.ecsm,
            "ECDAS" => &mut counts.ecdas,
            "HINT" => &mut counts.hint,
            "CPU" => &mut counts.cpu,
            "LT" => &mut counts.lt,
            "SHIFT" => &mut counts.shift,
            "MEMW" => &mut counts.memw,
            "MEMW_A" => &mut counts.memw_aligned,
            "LOAD" => &mut counts.load,
            "MUL" => &mut counts.mul,
            "DVRM" => &mut counts.dvrm,
            "BRANCH" => &mut counts.branch,
            "MEMW_R" => &mut counts.memw_register,
            "EQ" => &mut counts.eq,
            "BYTEWISE" => &mut counts.bytewise,
            "STORE" => &mut counts.store,
            "CPU32" => &mut counts.cpu32,
            other => panic!("{other}"),
        };
        *slot = n;
    }
    let ranges = vec![crate::RuntimePageRange {
        base: RUNTIME_PAGE_BASE,
        count: (MEDIAN_PAGES - elf_pages) as u64,
    }];
    let page_configs = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &elf,
        &ranges,
        0,
        rows.len(),
    )
    .expect("page configs");
    let mut airs = crate::VmAirs::new(
        &elf,
        opts,
        false,
        &page_configs,
        &counts,
        &vec![4; counts.cpu],
        None,
        true,
        None,
        crate::test_utils::halted_register_commitment(opts, &elf, &[]).preprocessed(),
    );
    if in_row {
        let inputs = crate::BlockAirInputs::new(opts, &elf, vec![4; counts.cpu], &[])
            .expect("the block's inputs");
        airs.swap_in_row_registers(opts, &inputs);
    }
    if format.ecdas != crate::tables::ecdas::EcdasForm::Bytes {
        airs.ecdases = (0..airs.ecdases.len())
            .map(|i| {
                crate::test_utils::create_ecdas_air_for(opts, format.ecdas, &format!("ECDAS[{i}]"))
            })
            .collect();
    }
    // The fixed tables at their preprocessed columns' heights, so group 0
    // emits too (HALT, which has none, stays at the placeholder).
    for (i, air) in airs
        .air_refs()
        .iter()
        .enumerate()
        .take(crate::FIXED_TABLE_COUNT)
    {
        if let Some(column) = air.precomputed_columns().first() {
            rows[i] = column.len();
        }
    }
    println!("CENSUS FIXED ROWS: {:?}", &rows[..crate::FIXED_TABLE_COUNT]);
    let shapes: Vec<(usize, usize)> = airs
        .air_refs()
        .iter()
        .zip(&rows)
        .map(|(air, &r)| (air.trace_layout().0, r.trailing_zeros() as usize))
        .collect();
    let config = format.chain_config(&shapes);
    let sizes =
        stark::multilinear_block::block_groups(&shapes, config.format.stack, format.group_polys)
            .expect("groups");
    let mut at = 0u32;
    let groups: Vec<Vec<u32>> = sizes
        .iter()
        .map(|&size| {
            let g = (at..at + size as u32).collect();
            at += size as u32;
            g
        })
        .collect();
    OwnedBlockStatement {
        table_num_vars: rows.iter().map(|r| r.trailing_zeros() as u8).collect(),
        runtime_page_ranges: ranges,
        table_counts: counts,
        public_output: vec![0; 4],
        num_private_input_pages: 0,
        groups,
        fused_memory: [0, 0],
        word_memory: [0; 7],
        call_tables: Vec::new(),
    }
}
