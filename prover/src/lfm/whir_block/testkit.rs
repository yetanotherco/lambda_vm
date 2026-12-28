//! Test-only items of the WHIR block plan.

use super::*;

/// The record kinds whose height the fixed program pins (review R-ROUTE2-LEGS L1): their tables
/// sit at exactly this log height (their kind's capacity).
pub(crate) const R2_FIXED_HEIGHT_KINDS: [&str; 4] =
    ["KECCAK_RC", "SHA256_K", "REGISTER", "JUMPDEST_STEP"];

/// Governance's kind heights: every table's kind has a capacity
/// (`l1_phase_c::kind_capacity`, what the typed walk refuses past) and the table's log height
/// is at most it and at least its kind's floor (`l1_phase_c::kind_lo`: one row for HALT, two
/// for every other kind); a kind of [`R2_FIXED_HEIGHT_KINDS`] sits exactly at its capacity.
pub(crate) fn r2_check_kind_heights(frame: &BlockFrame) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    // Review R-ROUTE2-EMITINPUTS M2: REGISTER present (the fixed program's REGISTER leg holds the
    // entry point and the committed bytes as constants; an absent REGISTER is not governed).
    if !frame
        .order
        .iter()
        .any(|&air| crate::block_whir::slot_plan::kind_of(refs[air].name()) == "REGISTER")
    {
        return Err("no REGISTER table: the fixed program's REGISTER leg needs one".into());
    }
    for &air in &frame.order {
        let kind = crate::block_whir::slot_plan::kind_of(refs[air].name());
        let h = frame.shapes[air].1;
        let cap = super::super::l1_phase_c::kind_capacity(&kind)
            .ok_or_else(|| format!("{}: kind {kind} has no capacity", refs[air].name()))?;
        if h > cap {
            return Err(format!(
                "{} at 2^{h} rows is above its kind's capacity 2^{cap}",
                refs[air].name()
            ));
        }
        let lo = super::super::l1_phase_c::kind_lo(&kind);
        if h < lo {
            return Err(format!(
                "{} at 2^{h} rows is below its kind's floor 2^{lo}",
                refs[air].name()
            ));
        }
        if R2_FIXED_HEIGHT_KINDS.contains(&kind.as_str()) && h != cap {
            return Err(format!(
                "{} at 2^{h} rows, not its kind's fixed height 2^{cap}",
                refs[air].name()
            ));
        }
    }
    Ok(())
}

thread_local! {
    /// Governance's mutants: on this thread, the rules of [`R2_GOV_RULES`] whose bits are set
    /// left out.
    pub(crate) static R2_GOV_SKIP_FOR_TEST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The panic guard's test: on this thread, governance panics (as a rule would).
    pub(crate) static R2_GOV_PANIC_FOR_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

thread_local! {
    /// The pin's mutant: every output length governed (a non-192 output then reaches descriptor
    /// v5's plan-time refusal).
    pub(crate) static R2_OUTPUT_PIN_OFF_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

thread_local! {
    /// Test only (kcsound stage 2): the K / C path's ported pieces that dispatch take their
    /// pre-port form on this thread (the port tests' oracle).
    pub(crate) static KC_LEGACY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound item 3): the classifier takes no cached digest on this thread (every
    /// digest computed from the shapes and the pool), the oracle of its caches.
    pub(crate) static KC_CACHE_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound stage 2): each K / C arm's group and the rows its body took
    /// ([`KcRows`]), in emission order.
    pub(crate) static KC_ROWS_TAKEN: std::cell::RefCell<Vec<(usize, KcRows)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Test only (kcsound stage 2): the K / C arm flips its first DAG constant's row (a release
    /// row taken as fresh, a fresh one as row 0) on this thread: the body must be refused.
    pub(crate) static KC_ROW_FLIP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound stage 2): the decoded arm flips one bit of its first table's keyed DAG
    /// digest on this thread: its table must be refused.
    pub(crate) static KC_IR_FLIP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound stage 2): the decoded arm flips its first keyed affine term's unit flag
    /// on this thread: the body must follow the key, not the values.
    pub(crate) static KC_AFF_FLIP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound9): [`KcRows::of`] takes its first code constant (1) or its first own bus
    /// id (2) as fresh on this thread, as if the closed prologue lacked it: the group must not be
    /// admitted; or moves its first code constant's row by one (3): its body must be refused
    /// (0: off).
    pub(crate) static KC_PROLOGUE_DROP: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Test only (kcsound9): the decoded arm flips its key's prologue digest (1), its entry
    /// transcript's cursor (2) or its commit label (3) on this thread: refused (1, 2) or a moved
    /// body (3).
    pub(crate) static KC_ENTRY_FLIP: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Tests only: plan derivations that measured their groups' chip rows
/// ([`chip_loads_by_emission`]), since the process started. A lap of the
/// probes' stamp is never exactly zero (the clock's own read), so a test asks
/// this count whether the probes ran.
pub(super) static PLAN_PROBES_FOR_TEST: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Tests only: [`PLAN_PROBES_FOR_TEST`]'s count.
pub(crate) fn plan_probes_for_test() -> usize {
    PLAN_PROBES_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed)
}

std::thread_local! {
    /// Census harnesses (tests only): a program emitted under the census keeps its marks for
    /// the census; [`finish_leaf_program`] does not take them to page the program.
    pub(crate) static CENSUS_KEEPS_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The levels verifier's presets: [`BlockFormat::pinned_with`] `group`
/// with the named choices set (the GKR packing through
/// [`BlockFormat::with_pack`], the page runs through
/// [`BlockFormat::with_page_run`]), the coset order refused under a base whose
/// trees do not take it and one tree a run refused under the natural order
/// ([`crate::zf_format::ZfFormat::check_trees`]), whatever the two were set to.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verifier_presets_at(
    group: GroupFold,
    blowup: crate::zf_format::WhirBlowup,
    leaves: multilinear::whir_chain::LeafOrder,
    trees: multilinear::whir_chain::Round0Trees,
    leaf_query: LeafQuery,
    pack: multilinear::whir_chain::GkrPack,
    page_run_log2: u8,
) -> Result<VerifierPresets, String> {
    let mut format = BlockFormat::pinned_with(group)
        .with_pack(pack)
        .with_page_run(page_run_log2);
    format.zf.whir_blowup = blowup.factor();
    format.zf.whir_leaves = leaves;
    format.zf.whir_trees = trees;
    format.leaf_query = leaf_query;
    format.zf.check_leaves()?;
    format.zf.check_trees()?;
    Ok(verifier_presets(format))
}

/// What the public block verifiers check a top against, every field a constant
/// of the code ([`verifier_presets`]): the block format, the base's and the
/// tree's proof options under its WHIR format, and the leaves' share form.
pub(crate) struct VerifierPresets {
    pub(crate) format: BlockFormat,
    #[cfg(test)]
    pub(crate) base_options: crate::ProofOptions,
    #[cfg(test)]
    pub(crate) wrap_options: crate::ProofOptions,
}

/// The presets for a verifier that checks under `format`: the options under
/// `format.zf` (never the process's format).
pub(crate) fn verifier_presets(format: BlockFormat) -> VerifierPresets {
    VerifierPresets {
        #[cfg(test)]
        base_options: super::super::proof::block_base_options_under(&format.zf),
        #[cfg(test)]
        wrap_options: super::super::proof::aggregation_wrap_options_under(&format.zf),
        format,
    }
}

/// The pinned presets with the given group opening.
pub(crate) fn pinned_verifier_presets(group: GroupFold) -> VerifierPresets {
    verifier_presets(BlockFormat::pinned_with(group))
}

/// Derive the closed level plan under the verifier's fixed settings.
pub(crate) fn verifier_plan(
    elf_bytes: &[u8],
    statement: BlockStatement<'_>,
    presets: &VerifierPresets,
) -> Result<WhirBlockPlan, String> {
    WhirBlockPlan::derive_blake3_with_share(
        elf_bytes,
        &presets.base_options,
        &presets.format,
        statement,
        1,
        None,
        true,
        None,
    )
}

/// The front alone, publishing `z, α, β` and then group `g`'s fork's first
/// draw — what a test compares against the host's transcript.
pub(crate) fn front_program(plan: &WhirBlockPlan, g: usize) -> LfmProgram {
    let mut b = plan.leaf_builder();
    let arena = b.declare_arena(0);
    let mut at = 0u32;
    let front = emit_front(&mut b, plan, arena, &mut at);
    for e in [front.z, front.alpha, front.beta] {
        b.public(e.as_cell());
    }
    let mut fork = front.transcript.clone();
    fork.absorb_const_bytes(
        &super::super::builder::census_hook::absorbed_fork(g as u64).to_le_bytes(),
    );
    let first = fork.sample_ext(&mut b);
    b.public(first.as_cell());
    // Group `g`'s commit-time point, from the front's root cells.
    let layout = &plan.frame.stack_layouts[g];
    let dw = plan.digest_words();
    let root_at = plan.root_start(g);
    let point = emit_commit_ood_point(
        &mut b,
        &stark::multilinear_block::commit_ood_prefix(
            plan.commit_label(g),
            layout,
            &plan.frame.config,
        ),
        &front.carried[dw * root_at..dw * (root_at + plan.trees(layout).len())],
        layout.n_stack(),
        layout.n_stack() + plan.frame.config.log_blowup,
    );
    b.public(point[0].as_cell());
    b.set_arena_len(arena, at);
    compile(b.finish())
}

/// [`emit_commit_ood_transcript_labelled`] for a label cell (tests only: route 2's leaf).
pub(super) fn emit_commit_ood_transcript_cell(
    b: &mut LfmBuilder,
    label: CommitLabel,
    layout: &multilinear::stacking::StackedLayout,
    config: &multilinear::whir_chain::ChainConfig,
    roots: &[Cell],
) -> (Vec<Ext>, WhirTranscript) {
    let (n_stack, log_size) = (layout.n_stack(), layout.n_stack() + config.log_blowup);
    assert!(n_stack <= log_size, "the stack lies inside its domain");
    let mut transcript = WhirTranscript::for_builder(b);
    label.absorb(b, &mut transcript);
    // The prefix's words after the label, as `commit_ood_prefix` writes them.
    let mut rest = Vec::with_capacity(32);
    for word in [
        layout.n_stack() as u64,
        layout.num_polys() as u64,
        config.log_blowup as u64,
        config.fold_word(),
    ] {
        rest.extend_from_slice(&word.to_le_bytes());
    }
    transcript.absorb_const_bytes(&rest);
    let dw = super::super::edsl::digest_words(b) as usize;
    for root in roots.chunks(dw) {
        transcript.absorb_root(b, super::super::edsl::WrapDigest::from_cells(root));
    }
    let z0 = transcript.sample_ext(b);
    let mut powers = Vec::with_capacity(log_size + 1);
    powers.push(z0);
    for j in 0..log_size {
        let squared = b.emul(powers[j], powers[j]);
        powers.push(squared);
    }
    let one = b.ext_const(&FEE::one());
    super::super::whir_chain::emit_require_out_of_domain(b, powers[log_size], one);
    powers.truncate(n_stack);
    (powers, transcript)
}

/// Route 2, the front at data shape (H1-CLOSING M1): a bounded local group's continuation
/// `answers[..t] ‖ suffix` (the label and the table digests, constants) as ONE bounded tail of
/// the local sponge's segment: each reachable `t`'s byte string built from the answer slots'
/// halves and the suffix's, the strings muxed by `t`'s one-hot (`(t, bit)` pairs, the
/// descriptor's opening cells), the length `24·t + |suffix|` the same one-hot's sum. A dead slot
/// enters no candidate (the answer share holds it zero).
pub(crate) fn emit_r2_local_tail(
    b: &mut LfmBuilder,
    own: &mut WhirTranscript,
    answers: &[Ext],
    suffix: &[u8],
    t_onehot: &[(usize, super::super::builder::Felt)],
) -> Result<(), String> {
    use super::super::transcript_replay::felt_be_halves;
    const PER_EXT: usize = 24;
    // The strings below take three coordinates (24 bytes) an answer: the cubic's. Under the
    // quartic the native local sponge absorbs four, so this tail would draw `z_g` and `α_g` from
    // another transcript than the prover's. The data-shape tail
    // ([`super::super::route2_digests::emit_local_digest_tail`]) is the one written for both; this one
    // is refused there by name, not emitted.
    if crate::tables::types::EXT_DEGREE != 3 {
        return Err(
            "route 2: the local continuation's tail absorbs three coordinates an answer, the \
             cubic's: not emitted under the quartic extension"
                .into(),
        );
    }
    if !suffix.len().is_multiple_of(4) {
        return Err(format!(
            "route 2: the local continuation's suffix of {} bytes is not whole halves",
            suffix.len()
        ));
    }
    let t_max = t_onehot.iter().map(|x| x.0).max().unwrap_or(0);
    if t_max > answers.len() || t_onehot.iter().any(|x| x.0 == 0) {
        return Err(format!(
            "route 2: the local continuation's t one-hot over {:?}, {} answer slots",
            t_onehot.iter().map(|x| x.0).collect::<Vec<_>>(),
            answers.len()
        ));
    }
    let ans: Vec<Vec<super::super::builder::Felt>> = answers[..t_max]
        .iter()
        .map(|a| {
            let lanes = b.unpack(a.as_cell());
            lanes[..3]
                .iter()
                .flat_map(|&c| felt_be_halves(b, c))
                .collect()
        })
        .collect();
    let sfx: Vec<super::super::builder::Felt> = suffix
        .chunks_exact(4)
        .map(|c| {
            let v = u32::from_le_bytes(c.try_into().expect("four bytes"));
            b.felt_const(FE::from(u64::from(v)))
        })
        .collect();
    let total = ans.len() * PER_EXT / 4 + sfx.len();
    let zero = b.felt_const(FE::zero());
    let mut out: Vec<Option<super::super::builder::Felt>> = vec![None; total];
    let mut len = zero;
    let mut reachable = Vec::with_capacity(t_onehot.len());
    for &(t, bit) in t_onehot {
        let cand = ans[..t].iter().flatten().chain(&sfx);
        for (i, &h) in cand.enumerate() {
            let w = b.mul(bit, h);
            out[i] = Some(match out[i] {
                None => w,
                Some(acc) => b.add(acc, w),
            });
        }
        let bytes = PER_EXT * t + suffix.len();
        let c = b.felt_const(FE::from(bytes as u64));
        len = b.mul_add(bit, c, len);
        reachable.push(bytes);
    }
    let halves: Vec<super::super::builder::Felt> =
        out.into_iter().map(|h| h.unwrap_or(zero)).collect();
    own.absorb_halves_bounded(&halves, len, &reachable);
    Ok(())
}

/// Test only: the front, then group `g`'s local challenges, publishing
/// `(z_g, α_g)` — what a test compares against the host's
/// `local_challenges`. Its arena is the front's alone (every root, then
/// every commit-time answer). Refused for a group that argues no local
/// lookup.
pub(crate) fn local_challenges_program(
    plan: &WhirBlockPlan,
    g: usize,
) -> Result<LfmProgram, String> {
    let local = plan.local.as_ref().ok_or("a plan without local lookups")?;
    if plan.local_classes(g).is_none() {
        return Err(format!("group {g} argues no local lookup"));
    }
    let mut b = plan.leaf_builder();
    let arena = b.declare_arena(0);
    let mut at = 0u32;
    let front = emit_front(&mut b, plan, arena, &mut at);
    let layout = &plan.frame.stack_layouts[g];
    let dw = plan.digest_words();
    let root_at = plan.root_start(g);
    let answer_at = plan.answer_start(g);
    let roots = &front.carried[dw * root_at..dw * (root_at + plan.trees(layout).len())];
    let answers = &front.answers[answer_at..answer_at + layout.num_polys()];
    let label = CommitLabel::Const(plan.commit_label(g) as u64);
    let drawn = emit_local_challenges(&mut b, plan, g, local, roots, answers, label)?;
    for e in [drawn.z, drawn.alpha] {
        b.public(e.as_cell());
    }
    b.set_arena_len(arena, at);
    Ok(compile(b.finish()))
}

/// [`emit_block_leaf`] under a weakened check set — a mutation, test-only.
pub(crate) fn leaf_program_with(
    plan: &WhirBlockPlan,
    k: usize,
    checks: LeafChecks,
) -> Result<LfmProgram, String> {
    let mut b = plan.leaf_builder();
    emit_leaf(&mut b, plan, k, checks)?;
    Ok(finish(b)?
        .with_greedy_lean_tail(plan.greedy_lean_tail)
        .with_lean_tail(super::super::levels::level_lean_tail(1)))
}

/// Mutant carrier assignment for the cluster join's binding tests.
#[cfg(feature = "test-security")]
pub(crate) fn leaf_program_as_carrier(
    plan: &WhirBlockPlan,
    k: usize,
    carrier: bool,
) -> Result<LfmProgram, String> {
    let mut b = plan.leaf_builder();
    emit_leaf_over(
        &mut b,
        plan,
        plan.partition.leaf(k),
        carrier,
        false,
        LeafChecks::ALL,
        None,
    )?;
    Ok(finish(b)?
        .with_greedy_lean_tail(plan.greedy_lean_tail)
        .with_lean_tail(super::super::levels::level_lean_tail(1)))
}

/// A part of the closed block program ([`WhirBlockPlan::emit_closed_block_parts`]).
pub(crate) enum ClosedPart<'a> {
    /// The front: every group's roots and answers, the statement, `z, α, β`.
    Front,
    /// A group, with its bus fractions' cells.
    Group { outputs: &'a [(Ext, Ext)] },
    /// The shares, the closure and the publishes.
    Tail,
}

/// Route 2, the front at data shape: the main transcript's absorb of the commit-time answers.
/// The live slots (`None` always, `Some(a)` the boolean `[t > p]`) are compacted in slot order
/// ([`super::super::l1_routing::emit_compact_exts`]) and absorbed as ONE bounded tail of `Σ live`
/// values, the segment's last piece before the draws: the native bytes (the live answers, group
/// by group, nothing between) in the native order. The tail's length is hashed into the sponge
/// (the bounded segment's length binding), so another count is another state.
pub(crate) fn emit_front_answer_tail(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    answers: &[Ext],
    live: &[Option<super::super::builder::Felt>],
) {
    assert_eq!(live.len(), answers.len(), "a live bit an answer slot");
    let items: Vec<(Ext, Option<super::super::builder::Felt>)> =
        answers.iter().copied().zip(live.iter().copied()).collect();
    let (packed, count) = super::super::l1_routing::emit_compact_exts(b, &items);
    let fixed = live.iter().filter(|l| l.is_none()).count();
    let reachable: Vec<usize> = (fixed..=live.len()).collect();
    transcript.absorb_exts_bounded(b, &packed, count, &reachable);
}

/// M4 (reviews R-ROUTE2-BYPOS M4, R-ROUTE2-D10B M2): every list position's preprocessed leg in
/// data form, by KIND ([`super::super::l1_phase_c::SlotLeg`]), with today's per-table routes
/// (`routes`, member order) kept as an EMISSION-TIME differential: a present slot's leg must
/// check exactly the columns its table's route checks (no instruction). The constants:
/// KECCAK_RC / SHA256_K the canonical kind AIR's (block-independent); REGISTER the skeleton of
/// the ELF's entry point (from the present REGISTER instance: ELF data, C1's catalog entry) with
/// ONE committed-bytes cell (`plan.public_output`'s length: a program constant today, the
/// statement's cell with the statement calls as cells, a C row); PAGE_W slot `i` the ELF's `i`-th
/// data page (`page_kind` = Page: a nonzero byte; fixed per ELF), its presence and aux pinned in
/// the program. Fail closed: a kind with preprocessed columns and no leg is an error.
/// M4: a kind's leg class, data-independent (what [`r2_slot_legs`] builds for a slot of it) and
/// the preprocessed columns that leg covers (all of them: a prepared kind's by its opening). ONE
/// function: the builder and the laptop test that every kind of every class list has its leg
/// (`kind_airs_tests::every_typed_kind_has_its_preprocessed_leg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KindLeg {
    None,
    Prepared,
    Ramp,
    Timestamp,
    Bitwise,
    LocalBytes,
    JumpdestStep,
    /// KECCAK_RC / SHA256_K: the canonical body's constant columns.
    Const,
    Register,
    PageW,
}

pub(crate) fn kind_leg(kind: &str, npre: usize) -> Result<KindLeg, String> {
    let (leg, covers) = match kind {
        "PAGE_Z" | "PAGE_P" => (KindLeg::Ramp, 1),
        "CPU" => (KindLeg::Timestamp, crate::tables::cpu::NUM_PRECOMPUTED_COLS),
        "PAGE_W" => (KindLeg::PageW, crate::tables::page_w::NUM_PREPROCESSED_COLS),
        "BITWISE" => (
            KindLeg::Bitwise,
            crate::tables::bitwise::NUM_PRECOMPUTED_COLS,
        ),
        "LOCAL_BYTES" => (
            KindLeg::LocalBytes,
            crate::tables::local_bytes::NUM_PRECOMPUTED_COLS,
        ),
        "JUMPDEST_STEP" => (
            KindLeg::JumpdestStep,
            crate::tables::jumpdest_step::NUM_PRECOMPUTED_COLS,
        ),
        "KECCAK_RC" | "SHA256_K" => (KindLeg::Const, npre),
        "REGISTER" => (
            KindLeg::Register,
            crate::tables::register::inrow::NUM_PREPROCESSED_COLS,
        ),
        "DECODE" => (KindLeg::Prepared, npre),
        _ => (KindLeg::None, 0),
    };
    if covers != npre {
        return Err(format!(
            "route 2 M4: {kind}'s body declares {npre} preprocessed columns, its leg ({leg:?}) \
             covers {covers}"
        ));
    }
    Ok(leg)
}

/// M4's emission-time differential, one slot: its data-form leg checks exactly what its present
/// table's per-table route checks (no instruction; a pure function, tested on the laptop:
/// `kind_airs_tests::a_slot_leg_checks_its_tables_route`).
pub(crate) fn r2_leg_checks_route(
    leg: &super::super::l1_phase_c::SlotLeg,
    route: &Route,
    npre: usize,
    committed: u32,
) -> bool {
    use super::super::l1_phase_c::{FixedLeg, SlotLeg};
    match (leg, route) {
        (SlotLeg::None, Route::None) => true,
        (SlotLeg::Prepared, Route::Prepared { settled, .. }) => *settled == npre,
        (SlotLeg::Ramp, Route::Page(cols)) => cols.len() == 1,
        // A dense ELF page: the prepared stack settles all five columns.
        (
            SlotLeg::Fixed {
                form: FixedLeg::PageWPrepared { .. },
                ..
            },
            Route::Prepared { settled, .. },
        ) => *settled == npre,
        (SlotLeg::Timestamp, Route::Timestamp) => true,
        (
            SlotLeg::Fixed {
                form: FixedLeg::PageW { init, .. },
                ..
            },
            Route::Page(cols),
        ) => cols.len() == 1 + init.len() && cols[1..] == init[..],
        (
            SlotLeg::Fixed {
                form: FixedLeg::Const(c),
                ..
            },
            Route::ConstMle(cols),
        ) => c == cols,
        (
            SlotLeg::Fixed {
                form: FixedLeg::Register { columns, .. },
                ..
            },
            Route::ConstMle(cols),
        ) => {
            let mut want = columns.clone();
            want[crate::tables::register::inrow::cols::FINI_0]
                [crate::tables::register::X254_INDEX / 2] = FE::from(u64::from(committed));
            &want == cols
        }
        (
            SlotLeg::Fixed {
                form: FixedLeg::Bitwise,
                ..
            },
            Route::Bitwise,
        )
        | (
            SlotLeg::Fixed {
                form: FixedLeg::LocalBytes,
                ..
            },
            Route::LocalBytes,
        )
        | (
            SlotLeg::Fixed {
                form: FixedLeg::JumpdestStep,
                ..
            },
            Route::JumpdestStep,
        ) => true,
        _ => false,
    }
}

pub(super) fn r2_cpu_ts_host(cpu_rows: &std::collections::BTreeMap<usize, u64>, rec: usize) -> u64 {
    crate::tables::cpu::TIMESTAMP_STRIDE * cpu_rows.range(..rec).map(|(_, &r)| r).sum::<u64>()
}

/// ★ Review R-ROUTE2-D10B M1 (a) (C4's admission list; a statement rule of
/// [`crate::block_whir::slot_plan::r2_statement_checks`], run by governance, D14): every CPU, REGISTER and PAGE_* table of the statement is
/// its kind's canonical D10 body ([`d10_bodies`]) plus its derived value times the kind's `δ`
/// ([`r2_instance_deltas`]: the compiled body, the interactions, every element constant), at the
/// values the fixed program's cells compute from B1: a CPU record's `ts_base` = 4·Σ rows of the
/// CPU records before it (B1 record order, `member_slots`), REGISTER's `final_pc_ts` = 4·Σ rows of
/// every CPU record + 1, a page's two halves of its base (the base admitted, [`crate::block_whir::
/// slot_plan::page_base_admitted`], and equal to its aux word's). The per-block emission check of
/// [`r2_cpu_d10`] as a statement check that survives the fixed program (a verifier that no longer
/// emits the leaf per block still runs it).
pub(crate) fn r2_admit_d10_instances(
    frame: &BlockFrame,
    member_slots: &[Vec<usize>],
    proof_options: &crate::ProofOptions,
) -> Result<(), String> {
    use crate::block_whir::slot_plan::{kind_of, page_base_admitted, page_base_of_aux};
    let refs = frame.airs.air_refs();
    if member_slots.len() != frame.sizes.len() {
        return Err(format!(
            "route 2 D10 admission: {} member slot lists for {} groups",
            member_slots.len(),
            frame.sizes.len()
        ));
    }
    // Each table's B1 record (group order, then member order).
    let mut record_of: std::collections::BTreeMap<usize, usize> = Default::default();
    let mut at = 0usize;
    for (g, &size) in frame.sizes.iter().enumerate() {
        let members = frame
            .order
            .get(at..at + size)
            .ok_or_else(|| format!("route 2 D10 admission: group {g} past the order"))?;
        if member_slots[g].len() != size {
            return Err(format!(
                "route 2 D10 admission: group {g}: {} slots for {size} members",
                member_slots[g].len()
            ));
        }
        for (m, &t) in members.iter().enumerate() {
            record_of.insert(t, member_slots[g][m]);
        }
        at += size;
    }
    let cpu_rows: std::collections::BTreeMap<usize, u64> = record_of
        .iter()
        .filter(|(t, _)| kind_of(refs[**t].name()) == "CPU")
        .map(|(&t, &rec)| (rec, 1u64 << frame.shapes[t].1))
        .collect();
    let fpts = crate::tables::cpu::TIMESTAMP_STRIDE * cpu_rows.values().sum::<u64>() + 1;
    let first_page =
        crate::block_whir::first_page_index(&frame.airs).map_err(|e| format!("{e:?}"))?;
    let bodies = d10_bodies(proof_options)?;
    for (&t, &rec) in &record_of {
        let kind = kind_of(refs[t].name());
        let (width, vars) = frame.shapes[t];
        let named =
            |e: String| format!("route 2 D10 admission: {kind} table {t} (record {rec}): {e}");
        if let Some(airs) = bodies.pages.get(kind.as_str()) {
            let base = t
                .checked_sub(first_page)
                .and_then(|i| frame.page_tables.get(i))
                .ok_or_else(|| named("not a page table".into()))?
                .base;
            page_base_admitted(base).map_err(named)?;
            if page_base_of_aux((base >> 12) as u32) != base {
                return Err(named(format!("base {base:#x} is not its aux word's")));
            }
            let (lo, hi) = crate::tables::word_memory::halves(base);
            r2_instance_deltas(
                &*airs[0],
                &[(&*airs[1], 1 << 18), (&*airs[2], 1)],
                refs[t],
                width,
                vars,
                &[u64::from(lo), u64::from(hi)],
            )
            .map_err(named)?;
        } else if kind == "REGISTER" {
            let reg = &bodies.register;
            r2_cpu_instance_delta(&*reg[0], &*reg[1], refs[t], width, vars, fpts).map_err(named)?;
        } else if kind == "CPU" {
            let ts = r2_cpu_ts_host(&cpu_rows, rec);
            let cpu = &bodies.cpu;
            r2_cpu_instance_delta(&*cpu[0], &*cpu[1], refs[t], width, vars, ts).map_err(named)?;
        }
    }
    Ok(())
}

/// D10 (CPU), one instance against the canonical pair: `canon` (the CPU AIR at `ts_base` 0),
/// `unit` (the same at `ts_base` 1) and the instance `inst`, each laid out at (`width`, `vars`).
/// Checks, each can fail: the three compile one constraint program (review R-ROUTE2-D10 M2: the
/// compiled DAG, its roots' steps and selectors, the public selectors, the degree and height, the
/// factor kinds and slots, the column and preprocessed counts; so the canonical body's zerocheck is
/// the instance's); their buses have the same interactions, bus ids, numerators and element terms;
/// `ts_base` 1 moves an element's constant by 0 or 1 (`δ`); the instance's constants are the
/// canonical's plus `ts·δ`. Returns `δ` per interaction and the canonical's bus.
pub(crate) fn r2_cpu_instance_delta<'a>(
    canon: &'a DynAir<'a>,
    unit: &'a DynAir<'a>,
    inst: &'a DynAir<'a>,
    width: usize,
    vars: usize,
    ts: u64,
) -> Result<(Vec<Vec<bool>>, Vec<InteractionShape<GoldilocksExtension>>), String> {
    let (mut deltas, bus) = r2_instance_deltas(canon, &[(unit, 1)], inst, width, vars, &[ts])?;
    Ok((deltas.swap_remove(0), bus))
}

/// D10's emission check for an instance kind with one or more instance parameters (CPU's
/// `ts_base`, REGISTER's `final_pc_ts`: one; a page table's base halves: two). `units[k]` is the
/// canonical AIR with parameter `k` moved by `step_k` (the others at 0): every element constant
/// moves by 0 or `step_k`, and `δ_k` marks the latter (slope one in the parameter). The instance
/// must be the canonical body (constraint program, selectors, preprocessed count) and its every
/// element constant the canonical one plus `Σ_k values_k·δ_k`. Returns the `δ_k` and the
/// canonical bus shapes.
#[allow(clippy::type_complexity)]
pub(crate) fn r2_instance_deltas<'a>(
    canon: &'a DynAir<'a>,
    units: &[(&'a DynAir<'a>, u64)],
    inst: &'a DynAir<'a>,
    width: usize,
    vars: usize,
    values: &[u64],
) -> Result<
    (
        Vec<Vec<Vec<bool>>>,
        Vec<InteractionShape<GoldilocksExtension>>,
    ),
    String,
> {
    use crate::tables::types::FEE;
    if units.len() != values.len() {
        return Err("one value a parameter".into());
    }
    let built = |air: &'a DynAir<'a>| Shapes::build(&[air], &[(width, vars)], &[0]);
    let mut c = built(canon)?;
    let i = built(inst)?;
    let us = units
        .iter()
        .map(|&(u, _)| built(u))
        .collect::<Result<Vec<_>, _>>()?;
    if !r2_same_body(&c, &i) || us.iter().any(|u| !r2_same_body(&c, u)) {
        return Err("the instance's constraint program is not the canonical body's".into());
    }
    let (canon_b, inst_b) = (&c.buses[0], &i.buses[0]);
    if canon_b.len() != inst_b.len() || us.iter().any(|u| u.buses[0].len() != canon_b.len()) {
        return Err("interaction counts differ".into());
    }
    let mut deltas: Vec<Vec<Vec<bool>>> = vec![Vec::with_capacity(canon_b.len()); units.len()];
    for (j, (c, i)) in canon_b.iter().zip(inst_b).enumerate() {
        if c.elements.len() != i.elements.len()
            || c.bus_id != i.bus_id
            || c.numerator.terms() != i.numerator.terms()
            || c.numerator.constant_term() != i.numerator.constant_term()
        {
            return Err(format!("interaction {j}: shapes differ"));
        }
        let mut rows: Vec<Vec<bool>> = vec![Vec::with_capacity(c.elements.len()); units.len()];
        for (p, (ce, ie)) in c.elements.iter().zip(&i.elements).enumerate() {
            if ce.terms() != ie.terms() {
                return Err(format!("interaction {j} element {p}: terms differ"));
            }
            let mut want = FEE::zero();
            for (k, ((u, &(_, step)), &value)) in us.iter().zip(units).zip(values).enumerate() {
                let ue = u.buses[0][j]
                    .elements
                    .get(p)
                    .ok_or_else(|| format!("interaction {j} element {p}: a unit's shape"))?;
                if ue.terms() != ce.terms() {
                    return Err(format!("interaction {j} element {p}: terms differ"));
                }
                let du = *ue.constant_term() - *ce.constant_term();
                let on = du == FEE::from(step);
                if !on && du != FEE::zero() {
                    return Err(format!(
                        "interaction {j} element {p}: parameter {k} moved by {step} moves it by \
                         {du:?}"
                    ));
                }
                if on {
                    want += FEE::from(value);
                }
                rows[k].push(on);
            }
            let di = *ie.constant_term() - *ce.constant_term();
            if di != want {
                return Err(format!(
                    "interaction {j} element {p}: the instance's constant moves by {di:?}, \
                     {values:?} expected"
                ));
            }
        }
        for (k, r) in rows.into_iter().enumerate() {
            deltas[k].push(r);
        }
    }
    Ok((deltas, c.buses.swap_remove(0)))
}

/// The compiled body of a one-table [`Shapes`] (review R-ROUTE2-D10 M2): the compiled DAG, its
/// roots' steps and selectors, the public selectors, the degree and height, the factor kinds and
/// slots, the column and preprocessed counts. Two tables with equal bodies run one zerocheck.
/// ONE function for both emission checks ([`r2_cpu_instance_delta`], [`r2_kind_air_check`]).
pub(super) fn r2_same_body(x: &Shapes<'_>, y: &Shapes<'_>) -> bool {
    let body = |s: &Shapes<'_>| {
        let l = &s.layouts[0];
        let ir = l.shape();
        // `Op` compares only through its operands (`PartialEq` on `Op<E>` needs the field type's).
        let ops: Vec<(
            u8,
            u32,
            u32,
            Option<math::field::element::FieldElement<GoldilocksExtension>>,
        )> = ir
            .steps_as_ops()
            .into_iter()
            .map(|op| {
                use multilinear::program::Op;
                match op {
                    Op::Fixed(c) => (0, 0, 0, Some(c)),
                    Op::Var(v) => (1, v, 0, None),
                    Op::Add(a, b) => (2, a, b, None),
                    Op::Sub(a, b) => (3, a, b, None),
                    Op::Mul(a, b) => (4, a, b, None),
                    Op::Neg(a) => (5, a, 0, None),
                }
            })
            .collect();
        (
            ops,
            ir.root_steps().to_vec(),
            ir.selector_of_root().to_vec(),
            ir.public_selectors().to_vec(),
            (ir.degree(), ir.num_vars()),
            l.kinds().to_vec(),
            l.slot_of().to_vec(),
            (l.num_columns(), l.preprocessed_count()),
        )
    };
    if x.layouts.len() != 1 || y.layouts.len() != 1 {
        return false;
    }
    #[cfg_attr(not(test), allow(unused_mut))]
    let mut by = body(y);
    // Test-only mutant (review R-ROUTE2-KINDAIRS (b)): one root's selector dropped on the
    // instance's side.
    #[cfg(test)]
    if R2_KIND_MUTANT.with(std::cell::Cell::get) == R2KindMutant::Selector {
        by.2.pop();
    }
    body(x) == by
}

thread_local! {
    pub(crate) static R2_KIND_MUTANT: std::cell::Cell<R2KindMutant> =
        const { std::cell::Cell::new(R2KindMutant::Honest) };
}

/// Whether the test-only mutant `m` is set (never outside tests).
pub(super) fn r2_kind_moved(m: R2KindMutant) -> bool {
    #[cfg(test)]
    return R2_KIND_MUTANT.with(std::cell::Cell::get) == m;
    #[cfg(not(test))]
    {
        let _ = m;
        false
    }
}

/// Route 2, piece A (8t A.1), THE EMISSION CHECK: table `inst` at (`width`, `vars`) is its kind's
/// canonical AIR `canon` at the same shape: one compiled body ([`r2_same_body`]), the same bus
/// (interaction count, bus ids, numerators and elements, terms AND constants), the same
/// preprocessed count and the same table digest at the table's height
/// ([`stark::multilinear_block::table_digest`]: what the local lookups read of a table; FRONT M1
/// reads local digests per (kind, height) from this check). A named refusal otherwise.
pub(crate) fn r2_kind_air_check<'a>(
    canon: &'a DynAir<'a>,
    inst: &'a DynAir<'a>,
    width: usize,
    vars: usize,
) -> Result<(), String> {
    type T = crypto::fiat_shamir::default_transcript::DefaultTranscript<
        GoldilocksExtension,
        crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash,
    >;
    let kind = crate::block_whir::slot_plan::kind_of(inst.name());
    let refuse = |what: &str| {
        Err(format!(
            "route 2: {} is not its kind {kind}'s canonical AIR ({what}; C4: refuse at admission)",
            inst.name()
        ))
    };
    if crate::block_whir::slot_plan::kind_of(canon.name()) != kind {
        return refuse("another kind");
    }
    let moved = r2_kind_moved;
    // Review R-ROUTE2-KINDAIRS (b): the declared trace layout (main width and the rest), not
    // only the frame's width both sides are built at.
    let mut inst_layout = stark::traits::AIR::trace_layout(inst);
    if moved(R2KindMutant::TraceLayout) {
        inst_layout.0 += 1;
    }
    if stark::traits::AIR::trace_layout(canon) != inst_layout {
        return refuse("trace layout");
    }
    let built = |air: &'a DynAir<'a>| Shapes::build(&[air], &[(width, vars)], &[0]);
    let (c, i) = (built(canon)?, built(inst)?);
    if !r2_same_body(&c, &i) {
        return refuse("constraint program");
    }
    // Review R-ROUTE2-KINDAIRS L2: the fixed program compiles the body at the kind's capacity:
    // equal there too.
    if let Some(cap) = super::super::l1_phase_c::kind_capacity(&kind).filter(|&cap| cap != vars) {
        let at_cap = |air: &'a DynAir<'a>| Shapes::build(&[air], &[(width, cap)], &[0]);
        if !r2_same_body(&at_cap(canon)?, &at_cap(inst)?) {
            return refuse("constraint program at the kind's capacity");
        }
    }
    let (cb, ib) = (&c.buses[0], &i.buses[0]);
    let same_affine = |x: &multilinear::logup::Affine<GoldilocksExtension>,
                       y: &multilinear::logup::Affine<GoldilocksExtension>| {
        x.terms() == y.terms() && x.constant_term() == y.constant_term()
    };
    if cb.len() != ib.len()
        || cb.iter().zip(ib).any(|(x, y)| {
            x.bus_id != y.bus_id
                || !same_affine(&x.numerator, &y.numerator)
                || x.elements.len() != y.elements.len()
                || x.elements
                    .iter()
                    .zip(&y.elements)
                    .any(|(a, b)| !same_affine(a, b))
        })
    {
        return refuse("bus interactions");
    }
    let pre = |a: &DynAir<'_>| {
        if a.is_preprocessed() {
            a.num_precomputed_columns()
        } else {
            0
        }
    };
    // Review R-ROUTE2-KINDAIRS L3: the body already compares the layout's preprocessed count;
    // kept as a named defence on the AIR's declared count (the table digest's input).
    if pre(canon) != pre(inst) + usize::from(moved(R2KindMutant::PreCount)) {
        return refuse("preprocessed count");
    }
    let digest = |a: &DynAir<'_>, vars: usize| {
        stark::multilinear_block::table_digest::<GoldilocksExtension, T>(
            vars,
            width,
            pre(a),
            a.bus_interactions(),
        )
    };
    let inst_vars = vars + usize::from(moved(R2KindMutant::DigestHeight));
    if digest(canon, vars) != digest(inst, inst_vars) {
        return refuse("table digest");
    }
    Ok(())
}

/// The emission check over a block: every table of the frame whose kind is not an instance kind
/// ([`R2_INSTANCE_KINDS`]) has a canonical AIR and is it ([`r2_kind_air_check`]).
///
/// The tables are checked on the plan's threads ([`on_plan_threads`]): each check reads only its
/// table and its kind's AIR, and the first refusal in table order is the one returned, so the
/// verdict and its reason are the serial loop's.
pub(crate) fn r2_check_kind_airs(frame: &BlockFrame, kinds: &KindAirs) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    let check = |t: usize| -> Result<(), String> {
        let air = refs[t];
        let kind = crate::block_whir::slot_plan::kind_of(air.name());
        if R2_INSTANCE_KINDS.contains(&kind.as_str()) {
            return Ok(());
        }
        let canon = kinds
            .get(&kind)
            .map_err(|e| format!("{e} (table {t}; C4: refuse at admission)"))?;
        let (width, vars) = frame.shapes[t];
        r2_kind_air_check(canon, air, width, vars)
    };
    on_plan_threads(refs.len(), |t| Ok(check(t)))?
        .into_iter()
        .collect()
}

/// D12.3b (the lead's condition 1; review R-ROUTE2-LOCALARGUE M2): a group's `any_local` from its
/// local units' presences (`KECCAK_RND x (n - 1)` then LOCAL_BYTES, boolean B1 cells): LOCAL_BYTES'
/// presence, with `prefix` the KECCAK_RND presences asserted non-increasing (the one structural
/// check with its own effect: without it `[0, 1, 0, 0]` gives `any = 0` with a local table
/// present) and `tie` LOCAL_BYTES' presence asserted equal to the first KECCAK_RND's (REDUNDANT,
/// KEPT: the local stream asserts bin 0's liveness = `any`, `l1_routing.rs`
/// `emit_routed_stream_entry`). With both, `any` is the OR of every local presence.
pub(super) fn emit_local_any(
    b: &mut LfmBuilder,
    presence: &[crate::lfm::builder::Felt],
    prefix: bool,
    tie: bool,
) -> crate::lfm::builder::Felt {
    let _cs = super::super::builder::census_hook::Scope::new("emit_local_any");
    let n = presence.len();
    assert!(n >= 2, "KECCAK_RND units then LOCAL_BYTES");
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    if prefix {
        for u in 0..n - 2 {
            let gap = b.sub(one, presence[u]);
            let bad = b.mul(presence[u + 1], gap);
            b.assert_eq(bad, zero);
        }
    }
    let any = presence[n - 1];
    if tie {
        b.assert_eq(any, presence[0]);
    }
    any
}

/// Test only (`lfm::kc_gates_tests`): `c` with one field changed, for each field (planning, blowup,
/// fold word, chain shape fields, domain, trees, label, digests), named.
#[cfg(feature = "parallel")]
pub(crate) fn kc_config_variants(c: &KcConfigIn) -> Vec<(&'static str, KcConfigIn)> {
    use multilinear::whir_chain::{GkrLadder, GkrPack};
    let mut out = Vec::new();
    let mut with = |name: &'static str, f: &dyn Fn(&mut KcConfigIn)| {
        let mut v = c.clone();
        f(&mut v);
        out.push((name, v));
    };
    with("bin_log_cells", &|v| v.planning.bin_log_cells ^= 1);
    with("pack", &|v| {
        v.planning.pack = match v.planning.pack {
            GkrPack::Off => GkrPack::PRODUCTION,
            GkrPack::Chunks { .. } => GkrPack::Off,
        }
    });
    with("ladder", &|v| {
        v.planning.ladder = match v.planning.ladder {
            GkrLadder::Single => GkrLadder::Double,
            _ => GkrLadder::Single,
        }
    });
    with("log_blowup", &|v| v.log_blowup += 1);
    with("fold_word", &|v| v.fold_word ^= 1);
    with("query", &|v| {
        v.chain.query = match v.chain.query {
            LeafQuery::V1 => LeafQuery::Lean,
            LeafQuery::Lean => LeafQuery::V1,
        }
    });
    with("schedule", &|v| v.chain.schedule.push(1));
    with("domain_log", &|v| v.chain.domain_log.push(1));
    with("num_vars", &|v| v.chain.num_vars += 1);
    with("num_queries", &|v| v.chain.num_queries += 1);
    with("round_queries", &|v| v.chain.round_queries.push(1));
    with("grind", &|v| v.chain.grind.1 += 1);
    with("caps", &|v| v.chain.caps.push(1));
    with("trees", &|v| v.chain.trees += 1);
    with("digest_words", &|v| v.chain.digest_words += 1);
    with("final_at", &|v| {
        v.chain.final_at = match v.chain.final_at {
            None => Some((0, 0)),
            Some(_) => None,
        }
    });
    with("domain", &|v| {
        v.domain = Domain::new(v.domain.log_size() + 1).expect("a smaller two-adic domain");
    });
    with("tree_ranges", &|v| v.trees.push(0..1));
    with("logup_label", &|v| v.logup_label = [7; 32]);
    with("digests", &|v| v.digests.push([0; 32]));
    out
}

/// Test only: the arena of [`WhirBlockPlan::first_groups_program_marked`]'s
/// program over `k` groups: the front (every root and its commit-time
/// answers, as leaf 0's), then the first `k` groups' words.
pub(crate) fn first_groups_arena(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
) -> Result<Vec<Vec<LfmWord>>, String> {
    plan.first_groups(k)?;
    let mut groups = block_leaf_groups(plan, proof, 0)?;
    groups.truncate(k);
    Ok(leaf_arena_under(
        &proof.proof.roots,
        &proof.commit_ood,
        &[],
        groups,
        plan.wrap_hash(),
    ))
}

/// Test only: the host's sum of `p/q` over the first `k` groups' bus outputs,
/// read from the base proof as its verifier reads them (each batched argue's),
/// as one published word: what
/// [`WhirBlockPlan::first_groups_program_marked`]'s program publishes last.
pub(crate) fn first_groups_bus_sum(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
) -> Result<LfmWord, String> {
    use stark::multilinear_table::contribution;
    let mut sum = FEE::zero();
    for &g in plan.first_groups(k)? {
        let outputs = &proof
            .argues
            .get(g)
            .ok_or("the proof is short of batched argues")?
            .bus_outputs;
        for output in outputs {
            sum += contribution(output).ok_or(format!("group {g}: a bus denominator is zero"))?;
        }
    }
    Ok(super::super::word::ext_word(&sum))
}

thread_local! {
    pub(super) static KEPT_ROOTS: KeptRootsCache = KeptRootsCache::new(KEPT_BYTES);
    /// Tests opt in to a cache private to this thread.
    pub(crate) static KEEP_ROOTS_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

pub(crate) fn kept_roots_for_test() -> usize {
    with_kept_roots(|cache| cache.entries.lock().expect("the kept roots").lru.len())
}

pub(crate) const KEPT_STACKS_FOR_TEST: usize = KEPT_STACKS;

impl BlockPartition {
    /// Lists taken as given, with none of [`Self::new`]'s checks: what an
    /// adversarial prover may emit leaves over. Only the tests that show such a
    /// tree is refused at the final check build one.
    #[cfg(feature = "test-security")]
    pub(crate) fn unvalidated(leaves: Vec<Vec<usize>>, num_units: usize) -> Self {
        Self { leaves, num_units }
    }
}

impl WhirBlockPlan {
    pub(crate) fn derive(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: Option<usize>,
    ) -> Result<Self, String> {
        Self::derive_blake3_with_share(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves.unwrap_or(1),
            None,
            true,
            None,
        )
    }

    /// ★ [`Self::closed_block_program`]'s instructions emitted on `b` (a
    /// builder of [`Self::closed_block_builder`]) part by part, the same
    /// stream: `part` is called on the builder after the front, after each
    /// group (with the cells its bus fractions sit in, the only cells of the
    /// group a later part reads besides its constants), and after the tail.
    /// The builder is not finished. Refused unless the plan is one leaf over
    /// every group.
    pub(crate) fn emit_closed_block_parts(
        &self,
        b: &mut LfmBuilder,
        part: impl FnMut(&mut LfmBuilder, ClosedPart<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.emit_parts(PartsOf::Closed, b, part)
    }

    /// [`Self::emit_closed_block_parts`] for the program `of` names: the
    /// closed block program, or range leaf `k`'s
    /// ([`Self::leaf_program`], the same stream).
    pub(crate) fn emit_parts(
        &self,
        of: PartsOf,
        b: &mut LfmBuilder,
        mut part: impl FnMut(&mut LfmBuilder, ClosedPart<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let (groups, carrier, closed) = self.parts_of(of)?;
        let mut at = 0u32;
        let front = emit_leaf_front(b, self, &mut at)?;
        part(b, ClosedPart::Front)?;
        let mut outputs: Vec<(Ext, Ext)> = Vec::new();
        for &g in groups {
            let group = emit_leaf_group(b, self, &front, g, LeafChecks::ALL, &mut at)?;
            part(b, ClosedPart::Group { outputs: &group })?;
            outputs.extend(group);
        }
        emit_leaf_tail(
            b,
            self,
            &front,
            &outputs,
            carrier,
            closed,
            LeafChecks::ALL,
            at,
            None,
        );
        part(b, ClosedPart::Tail)
    }

    /// fpwexp census (test only): group `g`'s tables in group order as
    /// (family, width, log height, page position, AIR index, first column's stack cell), the
    /// cell being `poly << n_stack | offset` when the layout's columns follow the tables' widths.
    #[cfg(feature = "parallel")]
    #[allow(clippy::type_complexity)]
    #[allow(dead_code)]
    pub(crate) fn fpwexp_tables(
        &self,
        g: usize,
    ) -> Result<Vec<(String, usize, usize, Option<usize>, usize, Option<u64>)>, String> {
        let refs = self.frame.airs.air_refs();
        let first_page = first_page_index(&self.frame.airs).map_err(|e| format!("{e:?}"))?;
        let place = self.frame.stack_layouts[g].placements();
        let widths: usize = self.groups[g].iter().map(|&t| self.frame.shapes[t].0).sum();
        let mut col = 0usize;
        Ok(self.groups[g]
            .iter()
            .map(|&t| {
                let name = refs[t].name();
                let fam = name.split(['[', ':']).next().unwrap_or(name).to_string();
                let page = t
                    .checked_sub(first_page)
                    .filter(|_| fam.starts_with("PAGE"));
                let (w, v) = self.frame.shapes[t];
                let cell = (widths == place.len())
                    .then(|| place[col])
                    .map(|p| ((p.poly as u64) << p.n_stack) | p.offset as u64);
                col += w;
                (fam, w, v, page, t, cell)
            })
            .collect())
    }

    /// ★ The count pass: each part of [`Self::closed_block_program`] counted
    /// by emitting it alone after the front, on a builder of its own (the
    /// front, then group `g`; the front, then the tail over stand-in bus
    /// fractions), on up to `workers` threads (one: on this thread). What
    /// each part allocates, its rows, the constants it uses, its arena words
    /// and its reads of the front's cells ([`super::super::pieces::PartCount`]).
    /// The emitters carry nothing from one group to the next but the
    /// builder's addresses, its constants and its arena position, so a
    /// part's count alone is its count in the whole program once the
    /// constants an earlier part made are taken out
    /// ([`super::super::pieces::plan_pieces`]); each piece is held to it as it is
    /// folded.
    pub(crate) fn count_closed_block_parts(
        &self,
        workers: usize,
    ) -> Result<super::super::pieces::ClosedCounts, String> {
        self.count_parts(PartsOf::Closed, workers)
    }

    /// [`Self::count_closed_block_parts`] with each group and the tail
    /// counted as they are emitted, a chunk of `chunk` instructions at a
    /// time ([`super::super::pieces::ChunkCounter`]), or held whole and counted at
    /// the end (`None`): the same counts either way. The verifier always
    /// passes a chunk; the held count is kept as the tests' oracle.
    pub(crate) fn count_closed_block_parts_chunked(
        &self,
        workers: usize,
        chunk: Option<usize>,
    ) -> Result<super::super::pieces::ClosedCounts, String> {
        self.count_parts_chunked(PartsOf::Closed, workers, chunk)
    }

    /// [`Self::closed_block_program`] under `checks`, with its bus assert
    /// kept or not (`closed = false` publishes the sum instead): a test's
    /// mutation, to show the assert is what refuses a block whose bus does not
    /// close.
    pub(crate) fn closed_block_program_with(
        &self,
        checks: LeafChecks,
        closed: bool,
    ) -> Result<LfmProgram, String> {
        let mut b = self.leaf_builder();
        emit_leaf_over(
            &mut b,
            self,
            self.partition.leaf(0),
            true,
            closed,
            checks,
            None,
        )?;
        finish(b)
    }

    /// Test only, a measurement's program: level 1 over the FIRST `k` groups
    /// of a one-leaf plan. The leaf walk over groups `0..k`, the COMMIT-bus
    /// target left out, the bus left open: it publishes the groups' sum of
    /// `p/q` as a non-carrier leaf does instead of asserting a closure it
    /// cannot see. No verifier derives it; it sizes level 1's prove at a
    /// chosen number of base groups. Returns its arena's marks as
    /// [`Self::closed_block_program_marked`] does; its arena is
    /// [`first_groups_arena`]'s.
    pub(crate) fn first_groups_program_marked(
        &self,
        k: usize,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        let groups = self.first_groups(k)?;
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        emit_leaf_over(
            &mut b,
            self,
            groups,
            false,
            false,
            LeafChecks::ALL,
            Some(&mut marks),
        )?;
        let program = finish(b)?;
        if marks.arena_ends.len() != k + 1
            || marks.arena_ends.last().copied() != program.arena_schema.lens.first().copied()
        {
            return Err(format!(
                "the first {k} groups' program: its arena's marks {:?} are not its front, its \
                 groups and its length {:?}",
                marks.arena_ends, program.arena_schema.lens
            ));
        }
        Ok((program, marks.arena_ends))
    }

    /// The first `k` groups of a one-leaf plan, in its order; refused for
    /// `k = 0`, more groups than the plan has, or a plan of several leaves.
    pub(super) fn first_groups(&self, k: usize) -> Result<&[usize], String> {
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "the first groups of a one-leaf plan; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        let all = self.partition.leaf(0);
        if k == 0 || k > all.len() {
            return Err(format!(
                "the first {k} groups of a plan of {} groups",
                all.len()
            ));
        }
        Ok(&all[..k])
    }

    /// Test only: each group's class of a one-leaf plan, in its emission order
    /// ([`Self::emit_closed_block_parts`]), `'?'` for an unclassed group.
    pub(crate) fn leaf_classes_for_test(&self) -> Vec<char> {
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        self.partition
            .leaf(0)
            .iter()
            .map(|&g| classes[g].unwrap_or('?'))
            .collect()
    }

    /// kcreplay (test only): group `g`'s CPU tables' timestamp bases, in its table order, from
    /// [`crate::tables::cpu::timestamp_bases`] over every CPU table's height in table order (the
    /// frame's own rule).
    pub(crate) fn kc_cpu_ts_bases(&self, g: usize) -> Vec<u64> {
        let refs = self.frame.airs.air_refs();
        let cpu: Vec<usize> = (0..refs.len())
            .filter(|&t| refs[t].name().split('[').next() == Some("CPU"))
            .collect();
        let heights: Vec<usize> = cpu
            .iter()
            .map(|&t| 1usize << self.frame.shapes[t].1)
            .collect();
        let bases = crate::tables::cpu::timestamp_bases(&heights);
        self.groups[g]
            .iter()
            .filter_map(|t| cpu.iter().position(|c| c == t).map(|k| bases[k]))
            .collect()
    }

    /// kcreplay (test only): each group's label replaced, as a range map would label it.
    pub(crate) fn kc_relabel(&mut self, labels: Vec<usize>) {
        assert_eq!(labels.len(), self.groups.len());
        self.commit_labels = Some(labels);
    }

    /// Test only: the plan with each group's label replaced, for the
    /// programs of a prover that committed under other labels.
    #[cfg(feature = "test-security")]
    pub(crate) fn with_commit_labels(mut self, labels: Vec<usize>) -> Self {
        assert_eq!(labels.len(), self.groups.len());
        self.commit_labels = Some(labels);
        self
    }

    /// Replace the range partition for a verifier refusal test.
    #[cfg(feature = "test-security")]
    pub(crate) fn with_partition(mut self, partition: BlockPartition) -> Self {
        assert_eq!(partition.num_units(), self.groups.len());
        self.partition = partition;
        self
    }
}

impl KindAirs {
    /// The catalog's kinds.
    pub(crate) fn kinds(&self) -> impl Iterator<Item = &str> {
        self.by_kind.keys().map(String::as_str)
    }
}

impl WhirBlockPlan {
    /// Design B verifier, the schedule's stand-in ([`super::super::designb_host::verify`]): level 1's
    /// instructions as the prover's paged compile receives them (the closed block's walk, census
    /// marks on), its address count and the census marks. Not compiled: no row, no page order.
    #[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
    pub(crate) fn closed_block_source_marked(
        &self,
    ) -> Result<
        (
            Vec<super::super::instr::Instr>,
            u64,
            Vec<(usize, &'static str, bool)>,
        ),
        String,
    > {
        use super::super::builder::census_hook as hook;
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "a closed block program covers every group in one leaf; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        hook::ON.with(|o| o.set(true));
        hook::N.with(|n| n.set(0));
        hook::MARKS.with(|m| m.borrow_mut().clear());
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        let made = emit_leaf_over(
            &mut b,
            self,
            self.partition.leaf(0),
            true,
            true,
            LeafChecks::ALL,
            Some(&mut marks),
        );
        let source = made.map(|()| b.finish());
        hook::ON.with(|o| o.set(false));
        let census = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
        let source = source?;
        Ok((source.instrs, source.num_addrs, census))
    }
}
