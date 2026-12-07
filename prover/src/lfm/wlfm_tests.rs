//! Laptop gates for the W-LFM proof ([`super::wlfm`]): round trips at each
//! rate, and one named refusal per way a W-LFM proof can fail to bind its
//! program or its words.
//!
//! ⚠ The fixture is a small program and a FORGED twin of it: the same
//! program with one constant changed, so every table keeps its height and the
//! execution completes. The twin's proof is a valid proof of a DIFFERENT
//! program — exactly what the preprocessed columns must refuse, and nothing else
//! about it can.

use crate::tables::types::{FE, FEE};

use super::builder::{Cell, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::hash::HasherKind;
#[cfg(not(feature = "test-security"))]
use super::wlfm::WLFM_B64_STACK;
use super::wlfm::{
    WlfmBuild, WlfmLevers, WlfmPrep, WlfmProof, WlfmRate, build_wlfm, build_wlfm_under,
    check_coverage, prove_wlfm, verify_wlfm, wlfm_config, wlfm_config_under,
};
use super::word::LfmWord;

pub(super) const HASHER: HasherKind = HasherKind::Poseidon1W16;

fn word(seed: u64) -> [FE; 4] {
    core::array::from_fn(|i| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i as u64))
}

/// The fixture's arena: four arbitrary words.
pub(super) fn arenas() -> Vec<Vec<LfmWord>> {
    vec![(0..4u64).map(|i| word(1_000 + i)).collect()]
}

/// A program touching every WHIR recursion chip: the base ALU, the extension
/// ALU, a bit decomposition driving two selects over hinted words, and four
/// published words. `y` is the constant the
/// forged twin changes (`q = (x + y)·x / (x + y) = x` for any `y`).
fn program(y: u64) -> LfmProgram {
    let mut b = LfmBuilder::new();
    let arena = b.declare_arena(4);
    let h: Vec<Cell> = (0..4).map(|i| b.hint_word(arena, i)).collect();
    let x = b.felt_const(FE::from(7u64));
    let yc = b.felt_const(FE::from(y));
    let s = b.add(x, yc);
    let m = b.mul(s, x);
    let q = b.div(m, s);
    b.assert_eq(q, x);
    let e1 = b.ext_const(&FEE::new([FE::from(1u64), FE::from(2u64), FE::from(3u64)]));
    let e2 = b.ext_const(&FEE::new([FE::from(4u64), FE::from(5u64), FE::from(6u64)]));
    let p = b.emul(e1, e2);
    let pm = b.emul_add(p, e1, e2);
    let pb = b.emul_base(pm, q);
    let bits = b.bit_dec(m, 8);
    let (l, _) = b.select(bits[4], h[0], h[1]);
    let (l2, _) = b.select(bits[0], l, h[2]);
    b.public(l2);
    b.public(h[3]);
    b.public(pb.as_cell());
    b.public(m.as_cell());
    compile(b.finish())
}

pub(super) fn honest() -> LfmProgram {
    program(9)
}

pub(super) fn build(program: &LfmProgram, rate: WlfmRate) -> WlfmBuild {
    build_wlfm(program, HASHER, rate).unwrap_or_else(|e| panic!("the W-LFM build: {e}"))
}

pub(super) fn prove(program: &LfmProgram, build: &WlfmBuild) -> WlfmProof {
    prove_wlfm(program, build, &arenas()).unwrap_or_else(|e| panic!("the W-LFM prove: {e}"))
}

// =============================================================================
// Round trips and the format
// =============================================================================

/// ★ THE ANCHOR: an honest W-LFM proof at the production config — Poseidon1,
/// the base's chain format, grinding included — verifies, and carries one
/// commit-time answer per root and one opening per prepared stack.
#[test]
fn the_fixture_round_trips_at_the_production_config() {
    let program = honest();
    assert_eq!(program.hasher(HASHER), HASHER, "the levels' socket");
    let build = build(&program, WlfmRate::Two);
    let a = &build.artifacts;
    assert_eq!(
        a.config.grind.query,
        if cfg!(feature = "test-security") {
            crate::security_posture::TEST_GRIND_BITS
        } else {
            crate::zf_format::PRODUCTION_WHIR_GRIND_BITS
        }
    );
    assert_eq!(a.config.log_blowup, 1);
    assert!(!a.stacks.is_empty(), "the program's prefixes are stacked");
    let proof = prove(&program, &build);
    assert_eq!(proof.commit_ood.len(), proof.proof.roots.len());
    assert_eq!(proof.prepared.len(), a.stacks.len());
    assert_eq!(proof.argues.len(), a.sizes.len());
    verify_wlfm(a, &proof, &proof.public_words)
        .unwrap_or_else(|e| panic!("the honest W-LFM proof must verify: {e}"));
}

/// The blowup-64 arm (the second compression step's rate) under the 2^24
/// stack, and its query-grind lever: `None` is the format's grind and today's
/// config at every rate; a set grind moves the query count by the production
/// rule. At a 2^23 stack (six rounds under first6 + 4s, charged log2 6):
/// grind 18 runs Q 39, 22 runs 37, 26 runs 36, each ≥ 128 + log2 6 bits at
/// the Johnson bound.
#[test]
#[cfg(not(feature = "test-security"))]
fn the_blowup_64_arm_and_its_grind_follow_the_production_rule() {
    use multilinear::whir_chain::FinalPoly;
    let shapes = [(1usize, 23usize)];
    let at = |grind| wlfm_config_under(WlfmRate::SixtyFour, FinalPoly::Off, None, grind, &shapes);
    let today = at(None);
    assert_eq!(today.log_blowup, 6);
    assert_eq!(today.format.stack.get(), WLFM_B64_STACK);
    assert_eq!(
        today.grind.query,
        crate::zf_format::PRODUCTION_WHIR_GRIND_BITS
    );
    assert_eq!(
        today,
        at(Some(crate::zf_format::PRODUCTION_WHIR_GRIND_BITS))
    );
    let johnson = -(0.125f64 + 1.0 / 300.0).log2();
    for (grind, q) in [(18u8, 39usize), (22, 37), (26, 36)] {
        let c = at(Some(grind));
        assert_eq!(c.grind.query, grind);
        assert_eq!(c.num_queries, q, "grind {grind}");
        let bits = q as f64 * johnson + f64::from(grind);
        assert!(bits >= 128.0 + 6f64.log2(), "grind {grind}: {bits}");
        assert!((q - 1) as f64 * johnson + f64::from(grind) < 128.0 + 6f64.log2());
    }
    for rate in [
        WlfmRate::Two,
        WlfmRate::Four,
        WlfmRate::Sixteen,
        WlfmRate::SixtyFour,
    ] {
        assert_eq!(
            wlfm_config(rate, &shapes),
            wlfm_config_under(rate, FinalPoly::Off, None, None, &shapes)
        );
    }
}

#[cfg(feature = "test-security")]
#[test]
fn the_wlfm_query_rule_uses_the_test_posture() {
    use multilinear::whir_chain::FinalPoly;
    let shapes = [(1, 23)];
    for rate in [
        WlfmRate::Two,
        WlfmRate::Four,
        WlfmRate::Sixteen,
        WlfmRate::SixtyFour,
    ] {
        let cfg = wlfm_config(rate, &shapes);
        let rounds = (1..=23).map(|vars| cfg.rounds(vars)).max().unwrap();
        assert_eq!(cfg.grind.query, 8);
        assert_eq!(
            cfg.num_queries,
            multilinear::query_count::num_queries(cfg.log_blowup, rounds, 32, 8)
        );
        for grind in [18, 22, 26] {
            assert_eq!(
                wlfm_config_under(rate, FinalPoly::Off, None, Some(grind), &shapes),
                cfg,
                "test posture caps the grind at rate {rate:?}"
            );
        }
    }
}

// =============================================================================
// Refusals
// =============================================================================

/// The coverage rule names each way a plan can leave a prefix unbound.
#[test]
fn the_coverage_rule_refuses_every_unbound_plan() {
    let counts = [2usize, 0, 3];
    let sizes = [2usize, 1];
    assert!(check_coverage(&counts, &sizes, &[(0, &[(0, 2)]), (1, &[(2, 3)])]).is_ok());
    for (stacks, why) in [
        (vec![(0usize, vec![(0usize, 2usize)])], "no stack settles"),
        (vec![(0, vec![(0, 1)]), (1, vec![(2, 3)])], "settles 1"),
        (
            vec![(0, vec![(0, 2), (1, 1)]), (1, vec![(2, 3)])],
            "no preprocessed",
        ),
        (vec![(0, vec![(0, 2), (2, 3)])], "is in group 1"),
        (
            vec![(0, vec![(0, 2)]), (1, vec![(2, 3)]), (1, vec![(2, 3)])],
            "twice",
        ),
    ] {
        let plan: Vec<(usize, &[(usize, usize)])> =
            stacks.iter().map(|(g, t)| (*g, t.as_slice())).collect();
        let e = check_coverage(&counts, &sizes, &plan).expect_err(why);
        assert!(e.contains(why), "{why}: {e}");
    }
}

// =============================================================================
// The evaluated binding (the verifier evaluates the instruction columns)
// =============================================================================

// =============================================================================
// The final polynomial (the chains stop committing once few variables remain)
// =============================================================================

pub(super) fn under(program: &LfmProgram, rate: WlfmRate, levers: WlfmLevers) -> WlfmBuild {
    build_wlfm_under(program, HASHER, rate, levers, false)
        .unwrap_or_else(|e| panic!("the W-LFM build under {levers:?}: {e}"))
}

pub(super) fn folds_levers(prep: WlfmPrep) -> WlfmLevers {
    WlfmLevers {
        final_poly: multilinear::whir_chain::FinalPoly::Vars(10),
        fold: Some(5),
        ..WlfmLevers::with_prep(prep)
    }
}

/// The final polynomial is the compression step's alone: the base block's
/// chain, the default ZF format and a W-LFM proof at the default levers (the
/// formats a parent verifies in-guest) all keep `Off`.
#[test]
fn only_an_opted_in_wlfm_proof_stops_at_a_final_polynomial() {
    use multilinear::whir_chain::FinalPoly;
    let shapes = [(329usize, 18usize), (23, 21), (25, 20)];
    assert_eq!(
        crate::block_whir::BlockFormat::pinned()
            .group_chain_config(&shapes)
            .format
            .final_poly,
        FinalPoly::Off
    );
    assert_eq!(
        crate::zf_format::ZfFormat::DEFAULT
            .chain_format()
            .final_poly,
        FinalPoly::Off
    );
    for rate in [WlfmRate::Two, WlfmRate::Four, WlfmRate::Sixteen] {
        assert_eq!(wlfm_config(rate, &shapes).format.final_poly, FinalPoly::Off);
    }
    assert_eq!(WlfmLevers::DEFAULT.final_poly, FinalPoly::Off);
}

// =============================================================================
// The compact wire encoding
// =============================================================================

// =============================================================================
// The byte-minimising schedule (fold 5 after round 0, a final polynomial of 10)
// =============================================================================

/// ★ The chain format's identity text under a batched argue on today's
/// one-layer GKR ladder is the text it was before the ladder existed (the
/// literal below, printed by the format's `Debug` then, less its round form,
/// with the retired 4-ary cap every W-LFM config set); a two-layer ladder
/// names itself in the text, so it moves the identity.
#[test]
fn the_identity_text_of_a_one_layer_ladder_is_unmoved() {
    use multilinear::whir_chain::{ArgueFormat, ChainFormat, GkrLadder, GkrPack};
    let format = |argue: ArgueFormat| ChainFormat {
        argue,
        ..ChainFormat::DEFAULT
    };
    assert_eq!(
        super::wlfm::format_identity_text(&format(ArgueFormat::BATCHED)),
        "ChainFormat { cap: Off, folds: Uniform, stack: StackVars(25), nonces: Three, argue: \
         Batched { bin_log_cells: 26, pack: Chunks { tree_log_cells: 22 } }, arity4_cap: \
         Fixed(2), group: PerPoly, leaves: Natural, round0: Each, final_poly: Off }"
    );
    let off = ArgueFormat::Batched {
        bin_log_cells: 25,
        pack: GkrPack::Off,
        ladder: GkrLadder::Single,
    };
    assert_eq!(
        super::wlfm::format_identity_text(&format(off)),
        "ChainFormat { cap: Off, folds: Uniform, stack: StackVars(25), nonces: Three, argue: \
         Batched { bin_log_cells: 25, pack: Off }, arity4_cap: Fixed(2), group: PerPoly, \
         leaves: Natural, round0: Each, final_poly: Off }"
    );
    let double = super::wlfm::format_identity_text(&format(
        ArgueFormat::BATCHED.with_ladder(GkrLadder::Double),
    ));
    assert!(double.contains("ladder: Double"), "{double}");
    assert_ne!(
        double,
        super::wlfm::format_identity_text(&format(ArgueFormat::BATCHED))
    );
}

/// The format is the code's constant: neither module reads the environment or
/// the process's format, so a verifier's environment cannot choose the config
/// it checks a proof under.
#[test]
fn the_wlfm_format_reads_no_environment() {
    for (name, src) in [("wlfm.rs", include_str!("wlfm.rs"))] {
        for forbidden in ["std::env", "ZfFormat::global", "env::var"] {
            assert!(!src.contains(forbidden), "{name} reads `{forbidden}`");
        }
    }
    let shapes = [(329usize, 18usize), (23, 21), (25, 20)];
    let config = wlfm_config(WlfmRate::Two, &shapes);
    let base =
        crate::multilinear_prove::chain_config_under(&crate::zf_format::ZfFormat::DEFAULT, &shapes);
    assert_eq!(config.num_queries, base.num_queries);
    assert_eq!(config.log_blowup, base.log_blowup);
    assert_eq!(
        config.format.argue,
        multilinear::whir_chain::ArgueFormat::BATCHED
    );
}

// =============================================================================
// The chip-set tag
// =============================================================================

/// ★ The chip-set byte every W-LFM program's identity folds keeps the retired
/// mask's frozen layout (`0b1100`: no keccak family, no `LFM_BLAKE3`, `BITWISE`
/// and `LFM_HASH` dropped), and a build states it under the levels' socket's
/// tag (5, unchanged): the two bytes `wlfm_program_id` folds after its tag.
#[test]
fn a_wlfm_build_folds_the_frozen_chip_and_socket_bytes() {
    assert_eq!(super::airs::WLFM_CHIP_TAG, 0b1100, "the W-LFM chip byte");
    let a = build(&honest(), WlfmRate::Two).artifacts;
    assert_eq!(a.hasher, crate::hash_pin::LEVELS_HASH_SOCKET);
    assert_eq!(a.hasher.as_tag(), 5, "the levels' socket's tag");
}
