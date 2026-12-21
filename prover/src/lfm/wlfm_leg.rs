//! ★ The W-leg: an LFM program's in-guest verifier of one W-LFM proof
//! ([`super::wlfm`]).
//!
//! A W-LFM proof is a block proof of an LFM program's tables, so its verifier
//! is the block leaf's walk ([`super::whir_block`]'s `emit_leaf_over`) over
//! every group of the child, with two things swapped:
//!
//! 1. **The statement** is the child's ([`super::wlfm::absorb_wlfm_statement`]):
//!    the tag, the child's program id — a PROGRAM CONSTANT of the parent, which
//!    pins the program and its format — the machine version with the word
//!    count, then each hinted public word as one 32-byte call of its four lanes.
//! 2. **The closure** is the `LfmPublic` balance of those words
//!    ([`emit_public_balance`]): `Σ p·(1/q)` over the child's tables must equal
//!    it, which ties "the proof verifies" to "it published these words". A zero
//!    `q` has no satisfying assignment ([`emit_share`]'s inverse form).
//!
//! The rest is the leaf's, call for call: the roots (one a round-0 tree) and the
//! commit-time answers (one a stacked polynomial) hinted in the front and
//! absorbed after the statement and the derived prepared roots, `(z, α, β)`,
//! then per group its fork, its batched argue, its opening against its own root
//! cells carrying its answers at its own commit-time point, and its prepared
//! stack against the derived roots, held as constants.
//!
//! # ⛔ Every preprocessed prefix settled
//!
//! An in-guest table shape carries no preprocessed count, and the table walk's
//! `PreprocessedRoute::None` checks nothing. So a stacked child's
//! ([`WlfmPrep::Stacked`]) table prefixes are bound here only by their
//! prepared stack's opening, and the leg refuses — at emit time — a child
//! whose stacks do not settle each table's AIR count exactly
//! ([`check_coverage`]). A digested child's are bound in-guest by nothing
//! (below): only the host's comparison binds them. A child under
//! [`WlfmPrep::Evaluated`] has no stacks at all and is refused: only the host
//! can evaluate its columns.
//!
//! # A digested child
//!
//! A child under [`WlfmPrep::Digested`] has no stacks either, and its prefixes
//! are checked nowhere in-guest (they are still committed and opened as the
//! leading columns of each table's trace): the leg absorbs, on a transcript
//! of its own, every table with instruction columns (its index, height and
//! column count, its reduced point, its prefix's claimed values, the cells
//! the walk checks) and the program publishes that transcript's state after
//! the child's words ([`super::wlfm::digested_columns_digest`]). The host,
//! which derived the child, evaluates its columns at the points the file
//! carries and compares ([`super::wlfm::check_digested`]). Every such table is
//! absorbed, in table order, with the child's identity first: the coverage
//! the stacks' rule gives the stacked child. Only the levels' leg program
//! emits such a leg ([`levels_leg_program`]); every public entry refuses a
//! digested child.
//!
//! # ⛔ Today's chains only
//!
//! The in-guest chain verifier has no final-polynomial round and folds at the
//! pinned widths, so a child proved with a final polynomial, another later
//! fold or another first fold is refused at emit time.
//!
//! # Under the BLAKE3 family
//!
//! A BLAKE3 child (`whir_hash`) is walked by a
//! [`WrapHash::Blake3`] builder with the lean tables' compressions
//! ([`LfmBuilder::with_b3_lean`]), which is the only BLAKE3 the W-LFM prover
//! proves: the statement under the family's tag, each public word as its four
//! felts' 32 big-endian bytes, the roots two words of `u32` lanes each (the
//! carried ones hinted, the derived and the prepared ones constants), and the
//! chains at the family's arity and digest width ([`wlfm_chain_shape`]).
//! The family is the child's artifacts', a verifier constant; a builder of
//! another hash is refused rather than walked.

use multilinear::stacking::StackedLayout;
use multilinear::whir_chain::{ChainConfig, FinalPoly};

use crate::multilinear_prove::stacks;
use crate::tables::types::{FEE, GoldilocksExtension, GoldilocksField};

use super::builder::{Cell, Ext, LfmBuilder};
use super::compiler::LfmProgram;
use super::edsl::WrapHash;
use super::instr::ArenaId;
use super::per_table_aggregator::{HintedPublicWord, LegCells, emit_public_balance};
use super::whir_block::{
    Shapes, batched_cap, emit_commit_ood_point, emit_share, finish_program, push_chains, run_trees,
};
use super::whir_chain::{ChainShape, LeafQuery};
use super::whir_epoch::{
    GroupChainWires, PreprocessedPlan, PreprocessedRoute, emit_absorb_roots,
    emit_group_walk_chains, hint_group_chains_shaped,
};
use super::whir_stacked::{OodWires, StackedChainWires};
use super::whir_transcript::WhirTranscript;
use super::wlfm::{
    WlfmArtifacts, WlfmPrep, WlfmProof, check_bound, check_closing_coverage, check_coverage,
    closing_head, digested_columns_head, digested_table_head, statement_head_for,
};
use super::word::{LfmWord, ext_word};

/// A W-LFM child as its parent's emitter reads it: its program's artifacts —
/// every shape, root and the id are program constants of the parent — and how
/// many words it publishes.
#[derive(Clone, Debug)]
pub struct WlfmChild {
    pub artifacts: WlfmArtifacts,
    pub num_public_words: usize,
    /// The cap check the leg's BLAKE3 openings take, when the deriver named
    /// it; `None` takes the packed check (`merkle_cap::CapMux::Packed`).
    pub cap_mux: Option<super::merkle_cap::CapMux>,
}

/// A BLAKE3 child's binary tree and two-word digests, checked query by query
/// under the lean query check.
pub fn wlfm_chain_shape(config: &ChainConfig, n_stack: usize) -> ChainShape {
    ChainShape {
        query: LeafQuery::Lean,
        ..ChainShape::for_hash(config, n_stack, WrapHash::Blake3)
    }
}

/// The wrap hash used to verify a BLAKE3 child.
pub const fn wlfm_wrap_hash() -> WrapHash {
    WrapHash::Blake3
}

/// The bus ids a W-leg interns before its front ([`emit_wlfm_leg_digesting`]): every id below.
const LEG_BUS_IDS: u64 = 64;
// Every bus id is below the prologue's bound (the largest today; `leg_bus_ids_cover_every_bus`
// checks the whole enum).
const _: () = assert!((crate::tables::types::BusId::B2lSpread as u64) < LEG_BUS_IDS);

/// A W-leg's builder with BLAKE3 and the lean tables' compressions.
pub fn wlfm_leg_builder() -> LfmBuilder {
    LfmBuilder::new()
        .with_wrap_hash(wlfm_wrap_hash())
        .with_b3_lean(true)
}

/// [`wlfm_leg_builder`] for `child`, with the cap check its deriver named.
fn child_leg_builder(child: &WlfmChild) -> LfmBuilder {
    let b = wlfm_leg_builder();
    let b = match child.cap_mux {
        Some(mode) => b.with_cap_mux(mode),
        None => b,
    };
    // PoC (review B2): a leg of today's chain (a statement-bound child) reserves the sink, as
    // its level takes witness multiplicities ([`super::levels::levers_bound`]). Last option:
    // it allocates address 0.
    if child.artifacts.bound.is_some() && super::levels::level1_witness_mult_on() {
        b.with_witness_mult()
    } else {
        b
    }
}

/// A stack's round-0 trees under the child's config, each a range of its
/// polynomials: one a polynomial, or one a joint run.
fn trees(layout: &StackedLayout, config: &ChainConfig) -> Vec<std::ops::Range<usize>> {
    multilinear::stacked_eval::round0_trees(layout.num_polys(), config)
}

/// What a W-leg derives from its child before it hints anything: the groups'
/// stacked layouts and domains. Refused where the child is not one an in-guest
/// verifier can check: its stacks do not settle every preprocessed prefix
/// exactly, it binds its columns by evaluation, or its chains stop at a final
/// polynomial or fold otherwise than the pinned chain.
fn child_frame(
    a: &WlfmArtifacts,
    airs: &super::wlfm::WlfmAirs,
) -> Result<
    (
        Vec<StackedLayout>,
        Vec<multilinear::whir::Domain<GoldilocksField>>,
    ),
    String,
> {
    // Review R-ROUTE2-F4 LOW-2: the child's counts are its AIRs' (the native
    // frame's check), since they now cut the groups' stacks too.
    let refs = airs.air_refs();
    if refs.len() != a.counts.len() {
        return Err(format!(
            "the child's AIR set has {} tables and its artifacts {} counts",
            refs.len(),
            a.counts.len()
        ));
    }
    for (air, &count) in refs.iter().zip(&a.counts) {
        if air.num_precomputed_columns() != count {
            return Err(format!(
                "{}: the child's artifacts count {count} preprocessed columns and the AIR {}",
                air.name(),
                air.num_precomputed_columns()
            ));
        }
    }
    match a.prep {
        WlfmPrep::Stacked => {}
        WlfmPrep::Closing => {
            let plan: Vec<(usize, &[(usize, usize)])> = a
                .stacks
                .iter()
                .map(|s| (s.group, s.tables.as_slice()))
                .collect();
            check_closing_coverage(&a.counts, &a.sizes, &plan)?;
        }
        WlfmPrep::Digested => {
            check_bound(a)?;
        }
        WlfmPrep::Evaluated | WlfmPrep::EvaluatedBound => {
            return Err(
                "a W-leg verifies a child whose columns are stacked or digested, not evaluated"
                    .into(),
            );
        }
        WlfmPrep::ClosingHost => {
            return Err("a W-leg never verifies a host-verified closing level".into());
        }
    }
    use super::wlfm::WlfmRate;
    if a.argue_bin.is_some() || a.shrink.is_some() || matches!(a.rate, WlfmRate::Eight) {
        return Err("a W-leg refuses a child with an explicit shrink or blowup 8".into());
    }
    if a.final_poly != FinalPoly::Off || a.fold.is_some() || a.first_fold.is_some() {
        return Err(format!(
            "a W-leg verifies today's chains, not final {:?} fold {:?} first fold {:?}",
            a.final_poly, a.fold, a.first_fold
        ));
    }
    if a.prep == WlfmPrep::Stacked {
        let plan: Vec<(usize, &[(usize, usize)])> = a
            .stacks
            .iter()
            .map(|s| (s.group, s.tables.as_slice()))
            .collect();
        check_coverage(&a.counts, &a.sizes, &plan)?;
    }
    // The groups' layouts over what each group stacks, derived here from the
    // child's own artifacts ([`super::wlfm::stacked_shapes`]), so no caller can
    // hand in the full shapes of a closing child.
    let stacked = a.stacked_shapes(airs)?;
    let (layouts, domains) = stacks(&stacked, &a.sizes, &a.config).map_err(|e| format!("{e:?}"))?;
    // No chain emitted under a round form the host refuses.
    super::wlfm::check_wlfm_round_form(a, &layouts)?;
    // Nor a run whose index domain the field lacks: the host verifier refuses
    // it before reading, and the emitter has no chain for it.
    let two_adicity = <GoldilocksField as math::field::traits::IsFFTField>::TWO_ADICITY as usize;
    for layout in &layouts {
        for run in
            multilinear::stacked_eval::index_chains(layout.num_polys(), a.config.format.group)
        {
            if run.len() >= 2 {
                multilinear::whir_chain::check_index_domain(
                    layout.n_stack(),
                    multilinear::whir_chain::index_vars(run.len()),
                    a.config.log_blowup,
                    two_adicity,
                )
                .map_err(|e| format!("a W-leg's child: {e:?}"))?;
            }
        }
    }
    Ok((layouts, domains))
}

/// ★ Emits ONE W-LFM child's complete verification over `arena`, which it
/// fills in [`wlfm_leg_arena`]'s order and sizes: the child's public words, its
/// roots, its commit-time answers, then each group's batched argue, opening and
/// prepared opening.
///
/// ⚠ ONE TRANSCRIPT PER CHILD, as the STARK leg: each child was proved against
/// a transcript seeded by its own statement.
pub fn emit_wlfm_leg(
    b: &mut LfmBuilder,
    child: &WlfmChild,
    arena: ArenaId,
) -> Result<LegCells, String> {
    emit_wlfm_leg_marked(b, child, arena, None)
}

/// [`emit_wlfm_leg`], pushing onto `marks` the arena's position where its
/// front ends and then where each group's words end.
///
/// ⛔ Refuses a digested child ([`WlfmPrep::Digested`]): its leg's columns
/// digest is what binds the child's columns, and only the levels' program,
/// whose words the levels' verifier compares, may verify such a child
/// ([`levels_leg_program`]).
pub fn emit_wlfm_leg_marked(
    b: &mut LfmBuilder,
    child: &WlfmChild,
    arena: ArenaId,
    marks: Option<&mut Vec<u32>>,
) -> Result<LegCells, String> {
    refuse_digested(child)?;
    emit_wlfm_leg_digesting(b, child, arena, marks, None).map(|(leg, _, _)| leg)
}

/// ⛔ A digested child ([`WlfmPrep::Digested`]) is verified by the levels'
/// leg program alone ([`levels_leg_program`]): its two last words are the
/// child's columns digest, which binds the child's instruction columns only
/// once a verifier compares them with the columns it derived.
fn refuse_digested(child: &WlfmChild) -> Result<(), String> {
    if child.artifacts.prep == WlfmPrep::Digested {
        return Err(
            "a digested child's leg publishes its columns digest, which only the levels' \
             verifier compares: emit it with levels_leg_program"
                .into(),
        );
    }
    Ok(())
}

/// What a leg's emission hands its caller: its cells, a digested child's columns digest (`None`
/// for a stacked one) and, under design B change U, a digested child's identity cells
/// ([`super::designb_tier::id_as_cells`]): the caller publishes the digest after the child's
/// words, then the identity ([`publish_leg`]).
type LegEmitted = (
    LegCells,
    Option<super::edsl::WrapDigest>,
    Option<super::edsl::WrapDigest>,
);

/// [`emit_wlfm_leg_marked`] for a child of either binding, with the columns
/// digest of a digested child (`None` for a stacked one), which the caller
/// must publish after the child's words.
fn emit_wlfm_leg_digesting(
    b: &mut LfmBuilder,
    child: &WlfmChild,
    arena: ArenaId,
    marks: Option<&mut Vec<u32>>,
    catalog: Option<&LegCatalog>,
) -> Result<LegEmitted, String> {
    emit_wlfm_leg_entry(b, child, arena, marks, catalog).map(|(emitted, _)| emitted)
}

/// A catalog leg's entry cells its caller reads: the id (the very cells the child's statement
/// absorbs) and the walked catalog root when the catalog's root is not a constant.
type LegEntryCells = (super::edsl::WrapDigest, Option<super::edsl::WrapDigest>);

/// [`emit_wlfm_leg_digesting`], with a catalog leg's entry cells ([`LegEntryCells`]; `None`
/// without a catalog).
fn emit_wlfm_leg_entry(
    b: &mut LfmBuilder,
    child: &WlfmChild,
    arena: ArenaId,
    mut marks: Option<&mut Vec<u32>>,
    catalog: Option<&LegCatalog>,
) -> Result<(LegEmitted, Option<LegEntryCells>), String> {
    let a = &child.artifacts;
    // PoC B census (tests only): the leg's front, each group and the tail as scopes.
    let census_front = super::builder::census_hook::Scope::new("emit_leaf_front");
    // ⛔ The in-guest walk replays the child's family's hash and no other: a
    // builder under another hash is refused, never walked under the wrong one.
    if b.wrap_hash() != wlfm_wrap_hash() {
        return Err(format!(
            "a W-leg replays a BLAKE3 transcript; the builder hashes under {:?}",
            b.wrap_hash()
        ));
    }
    if !b.b3_lean() {
        return Err(
            "a BLAKE3 W-leg emits the lean tables' compressions, the only BLAKE3 W-LFM proves"
                .into(),
        );
    }
    // A root is the family's digest width in words: one, or two under BLAKE3.
    let dw = super::edsl::digest_words(b) as usize;
    // Design B: every bus id interned up front, so no table term's body holds a fresh constant
    // row that depends on which table first reads that bus (leg format change).
    {
        let _s = super::builder::census_hook::Scope::new("leg_bus_ids");
        for id in 0..LEG_BUS_IDS {
            let _ = b.ext_const(&crate::tables::types::FEE::from(id));
        }
    }
    let airs = a.airs();
    let refs = airs.air_refs();
    let shapes = a.shapes(&airs);
    let (layouts, domains) = child_frame(a, &airs)?;
    let cap = child_planning(&a.config)?;
    let mut at = 0u32;
    // Route 2, C2b: the child's entry (its id and closing roots) as cells of an
    // arena of its own, proved a member of the catalog R1; the same cells feed
    // the statement head, the roots block and every prepared opening below.
    let entry = match catalog {
        Some(c) => Some(emit_leg_entry(b, a, c, dw)?),
        None => None,
    };

    // ---- 1. the front: the public words, the roots (one a round-0 tree), the
    // answers (one a stacked polynomial).
    let publics: Vec<HintedPublicWord> = (0..child.num_public_words)
        .map(|index| {
            let cell = b.hint_word(arena, at);
            at += 1;
            let lanes = b.unpack(cell);
            HintedPublicWord {
                index: index as u32,
                halves: Vec::new(),
                lanes: lanes.to_vec(),
            }
        })
        .collect();
    // Design B change U: a digested child's identity as hinted cells, after its words: absorbed
    // where the constants were (the statement head and the columns-digest head) and published
    // after the columns digest ([`super::designb_tier`]).
    let id_cells: Option<super::edsl::WrapDigest> =
        (super::designb_tier::id_as_cells(a) && entry.is_none()).then(|| {
            let cells: Vec<Cell> = (0..dw)
                .map(|_| {
                    let cell = b.hint_word(arena, at);
                    at += 1;
                    cell
                })
                .collect();
            super::edsl::WrapDigest::from_cells(&cells)
        });
    let num_roots: usize = layouts.iter().map(|l| trees(l, &a.config).len()).sum();
    let num_answers: usize = layouts.iter().map(StackedLayout::num_polys).sum();
    let carried: Vec<Cell> = (0..num_roots * dw)
        .map(|_| {
            let cell = b.hint_word(arena, at);
            at += 1;
            cell
        })
        .collect();
    let answers: Vec<Ext> = (0..num_answers)
        .map(|_| {
            let cell = b.hint_word(arena, at);
            at += 1;
            cell.as_ext()
        })
        .collect();
    if let Some(m) = marks.as_deref_mut() {
        m.push(at);
    }

    // ---- 2. the statement (the id a constant, the words their lanes), the
    // roots block, the answers, then (z, α, β).
    let mut transcript = WhirTranscript::for_builder(b);
    let head = statement_head_for(&a.program_id, child.num_public_words);
    match (&entry, id_cells) {
        (None, None) => {
            for call in &head {
                transcript.absorb_const_bytes(call);
            }
        }
        // Design B change U: the id call is the hinted id cells (the same 32 bytes).
        (None, Some(id)) => {
            transcript.absorb_const_bytes(&head[0]);
            transcript.absorb_root(b, id);
            transcript.absorb_const_bytes(&head[2]);
        }
        // The id call is the entry's id cells (one 32-byte call, as native).
        (Some(e), _) => {
            transcript.absorb_const_bytes(&head[0]);
            transcript.absorb_root(b, e.id);
            transcript.absorb_const_bytes(&head[2]);
        }
    }
    // Each word one 32-byte call of its four lanes' canonical big-endian bytes
    // (`wlfm::word_bytes`).
    for word in &publics {
        let lanes: [_; 4] = [word.lanes[0], word.lanes[1], word.lanes[2], word.lanes[3]];
        transcript.absorb_be_felts(b, &lanes);
    }
    let wrap = wlfm_wrap_hash();
    let derived: Vec<LfmWord> = a
        .derived_roots()
        .iter()
        .flat_map(|root| super::proof_arena::commitment_words_for(&root[..], wrap))
        .collect();
    match &entry {
        None => emit_absorb_roots(b, &mut transcript, &carried, &derived),
        // The derived roots are the entry's (every stack's roots in order; none
        // for a closing child, whose roots open on the closing fork).
        Some(e) => {
            emit_absorb_roots(b, &mut transcript, &carried, &[]);
            if a.prep != WlfmPrep::Closing {
                for root in e.roots.chunks(dw) {
                    transcript.absorb_root(b, super::edsl::WrapDigest::from_cells(root));
                }
            }
        }
    }
    #[cfg(test)]
    let late = faults::get() == faults::Fault::AnswersAfterDraws;
    #[cfg(not(test))]
    let late = false;
    if !late {
        for answer in &answers {
            // Design B census (tests only): one scope per absorbed answer (their count is the
            // child's polynomial count).
            let _s = super::builder::census_hook::Scope::new("absorb_answer");
            transcript.absorb_ext(b, *answer);
        }
    }
    let z = transcript.sample_ext(b);
    let alpha = transcript.sample_ext(b);
    let beta = transcript.sample_ext(b);
    if late {
        for answer in &answers {
            transcript.absorb_ext(b, *answer);
        }
    }
    // A digested child's columns digest, on a transcript of its own
    // (`wlfm::digested_columns_digest`): its head (the tag, the child's
    // identity, the number of tables with instruction columns), then each
    // table as its group reaches it.
    let digested = a.digested_tables();
    // A closing child's per-table prefix counts, in no group's stack (the
    // native verifier's `outside`, from the same rule); empty elsewhere.
    let outside = a.outside();
    let mut digest = (a.prep == WlfmPrep::Digested).then(|| {
        let mut d = WhirTranscript::for_builder(b);
        let head = digested_columns_head(&a.program_id, digested.len());
        match id_cells {
            None => d.absorb_const_bytes(&head),
            // Design B change U: the identity's 32 bytes from the hinted cells (the tag is a
            // multiple of four bytes, so the cells' halves land as they stand).
            Some(id) => {
                let tag = head.len() - a.program_id.len() - 8;
                d.absorb_const_bytes(&head[..tag]);
                d.absorb_root(b, id);
                d.absorb_const_bytes(&head[tag + a.program_id.len()..]);
            }
        }
        d
    });
    #[cfg(test)]
    let digest_fault = faults::get_digest();
    // A test's fault: the digest's values read from an arena of their own,
    // one word a value, not from the cells the walk checks.
    #[cfg(test)]
    let fresh_arena =
        (digest_fault == faults::DigestFault::FreshValues).then(|| b.declare_arena(0));
    #[cfg(test)]
    let mut fresh_at = 0u32;
    let mut digested_at = 0usize;

    super::verify_stamps::mark_part_end(b.emitted());
    #[cfg(test)]
    super::verify_stamps::poc_mark(|| "front".into(), b.emitted());

    // ---- 3. every group, on its fork.
    let mut outputs: Vec<(Ext, Ext)> = Vec::new();
    // A closing child: each table's point and prefix values, kept for the
    // closing fork after the last group (`WlfmPrep::Closing`).
    let mut closing_entries: Vec<(usize, u8, Vec<Ext>, Vec<Ext>)> = Vec::new();
    let (mut root_at, mut answer_at) = (0usize, 0usize);
    drop(census_front);
    for (g, tables) in a.groups().iter().enumerate() {
        let _census_group = super::builder::census_hook::Scope::new("emit_leaf_group");
        let start = a.group_start(g);
        let owned = Shapes::build(&refs, &shapes, tables)?;
        let table_shapes = owned.table_shapes();
        // ⛔ Each table's prefix: settled by its group's stack, exactly its
        // AIR's count (refused above otherwise), and checked nowhere else.
        // A digested child's prefixes: settled by no stack, checked nowhere
        // here, and every one absorbed into its columns digest below.
        let plans: Vec<PreprocessedPlan<'_>> = tables
            .iter()
            .map(|&t| {
                let settled = a
                    .stacks
                    .iter()
                    .filter(|s| s.group == g)
                    .flat_map(|s| s.tables.iter())
                    .find(|&&(table, _)| table == t)
                    .map_or(0, |&(_, n)| n);
                if matches!(a.prep, WlfmPrep::Digested | WlfmPrep::Closing) {
                    return Ok(PreprocessedPlan {
                        settled: 0,
                        route: PreprocessedRoute::None,
                    });
                }
                if settled != a.counts[t] {
                    return Err(format!(
                        "table {t} has {} preprocessed columns and its stack settles {settled}",
                        a.counts[t]
                    ));
                }
                Ok(PreprocessedPlan {
                    settled,
                    route: PreprocessedRoute::None,
                })
            })
            .collect::<Result<_, String>>()?;
        let slots: Vec<&[usize]> = owned.layouts.iter().map(|l| l.slot_of()).collect();
        let ladder_len = table_shapes
            .iter()
            .map(|shape| super::whir_bus::alpha_powers_read(shape.bus))
            .max()
            .unwrap_or(1);
        let ladder = super::whir_poly::emit_challenge_powers(b, alpha, ladder_len);
        let mut fork = transcript.clone();
        fork.absorb_const_bytes(&(g as u64).to_le_bytes());
        let argue_plan = owned.argue_plan(cap);
        let store = super::whir_batch::hint_batched_shaped(
            b,
            arena,
            &mut at,
            &table_shapes,
            &argue_plan,
            cap.ladder(),
        );
        let walk = super::whir_batch::emit_batched_walk(
            b,
            &mut fork,
            &store,
            &table_shapes,
            &argue_plan,
            cap.ladder(),
            &plans,
            &slots,
            z,
            &ladder,
            beta,
            None,
            None,
            None,
        );
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| format!("g{g}.argue"), b.emitted());

        // The group's opening, against its own root cells, its answers carried
        // at its own commit-time point — the front's cells, never a second copy.
        let layout = &layouts[g];
        let polys = layout.num_polys();
        let group_trees = trees(layout, &a.config);
        let group_roots = &carried[dw * root_at..dw * (root_at + group_trees.len())];
        let point = emit_commit_ood_point(
            b,
            &stark::multilinear_block::commit_ood_prefix(g, layout, &a.config),
            group_roots,
            layout.n_stack(),
            layout.n_stack() + a.config.log_blowup,
        );
        let group_answers: &[Ext] = &answers[answer_at..answer_at + polys];
        let chain = wlfm_chain_shape(&a.config, layout.n_stack());
        let held = hint_group_chains_shaped(b, arena, &mut at, polys, &chain);
        let openings: Vec<_> = held
            .storage
            .iter()
            .map(super::whir_chain::RoundStorage::openings)
            .collect();
        let rounds: Vec<Vec<super::whir_chain::ChainRoundWires<'_>>> = held
            .storage
            .iter()
            .zip(&openings)
            .map(|(chain, (current, next))| chain.wires(current, next))
            .collect();
        // Each chain against its run's slice of the group's root cells: tree
        // `p` of a run is checked against the root at the run's first tree plus
        // `p` — one root for a joint run.
        let chains: Vec<StackedChainWires<'_>> = held
            .runs
            .iter()
            .enumerate()
            .map(|(i, run)| {
                let at = run_trees(&group_trees, run);
                StackedChainWires {
                    rounds: &rounds[i],
                    roots: &group_roots[dw * at.start..dw * at.end],
                    final_value: held.finals[i],
                }
            })
            .collect();
        let group_wires = GroupChainWires {
            layout,
            chains: &chains,
            shape: &chain,
            domain: &domains[g],
            ood: Some(OodWires {
                point: &point,
                answers: group_answers,
            }),
        };
        if outside.is_empty() {
            emit_group_walk_chains(b, &mut fork, &[group_wires], &[tables.len()], &walk);
        } else {
            // A closing child: the group's stack holds each table's columns
            // `count..width` ([`super::wlfm::stacked_shapes`]); its prefix
            // claims are the closing opening's, below.
            let kept: Vec<usize> = tables.iter().map(|&t| outside[t]).collect();
            super::whir_epoch::emit_group_walk_chains_kept(
                b,
                &mut fork,
                &group_wires,
                &walk,
                &kept,
            )?;
        }
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| format!("g{g}.open"), b.emitted());

        // A digested child: each of the group's tables with instruction
        // columns into the columns digest, in table order: its index, height
        // and count as constants, then its point and its prefix's values at
        // it, each column read where the host's evaluated check reads it.
        if let Some(d) = digest.as_mut() {
            while digested_at < digested.len() && tables.contains(&digested[digested_at].0) {
                // Design B census (tests only): one scope per digested table.
                let _s = super::builder::census_hook::Scope::new("digest_table");
                let (t, num_vars, count) = digested[digested_at];
                let slot = t - start;
                let targets = super::wlfm::prefix_targets(&owned.layouts[slot], count)?;
                // Under witness multiplicities the send counts stay out of the
                // digest (`wlfm::digested_columns`, the host's rule too).
                let keep = super::wlfm::digested_columns(
                    a.witness_mult,
                    owned.layouts[slot].interactions(),
                    count,
                )?;
                let targets: Vec<usize> = keep.iter().map(|&c| targets[c]).collect();
                let count = targets.len();
                let column_at = walk.column_at(slot);
                let point: Vec<Ext> = walk.points[slot].clone();
                let values: Vec<Ext> = targets
                    .iter()
                    .map(|&target| walk.values[column_at + target])
                    .collect();
                // A test's fault in this table's entry (`faults::DigestFault`).
                #[cfg(test)]
                let (point, values, omitted) = {
                    use faults::DigestFault as D;
                    let (point, mut values) = (point, values);
                    let k = digested_at;
                    match digest_fault {
                        D::OmitColumn(j) if j == k => {
                            values.pop();
                        }
                        D::FreshValues => {
                            let arena = fresh_arena.ok_or("the fresh values' arena")?;
                            for value in &mut values {
                                *value = b.hint_word(arena, fresh_at).as_ext();
                                fresh_at += 1;
                            }
                        }
                        _ => {}
                    }
                    (point, values, digest_fault == D::OmitTable(k))
                };
                #[cfg(not(test))]
                let omitted = false;
                if !omitted {
                    d.absorb_const_bytes(&digested_table_head(t, num_vars, count));
                    // Every runtime value of the digest on a 4-byte boundary
                    // (the heads are multiples of four, each value 24 bytes):
                    // none is spliced byte by byte.
                    if !d.on_word_boundary() {
                        return Err(format!(
                            "the columns digest reaches table {t}'s point off a 4-byte boundary"
                        ));
                    }
                    for coordinate in point {
                        d.absorb_ext(b, coordinate);
                    }
                    for value in values {
                        d.absorb_ext(b, value);
                    }
                }
                digested_at += 1;
            }
        }

        if a.prep == WlfmPrep::Closing {
            for &t in tables {
                let count = a.counts[t];
                if count == 0 {
                    continue;
                }
                let slot = t - start;
                // Review R-G2 L1: the closing claim takes the table's first `count` committed
                // columns as its prefix; that holds only while each preprocessed column is read
                // at its own index (the native check's rule, `check_closing_prefix`).
                super::wlfm::check_closing_prefix(t, &owned.layouts[slot], count)?;
                let column_at = walk.column_at(slot);
                closing_entries.push((
                    t,
                    a.table_num_vars[t],
                    walk.points[slot].clone(),
                    walk.values[column_at..column_at + count].to_vec(),
                ));
            }
        }

        // Its prepared stack, against the derived roots held as constants:
        // each table's prefix at that table's point. Prepared roots carry no
        // answers: the verifier derives them, so each is a codeword.
        for (k, stack) in a.stacks.iter().enumerate().filter(|(_, s)| s.group == g) {
            let shape = wlfm_chain_shape(&a.config, stack.layout.n_stack());
            let held =
                hint_group_chains_shaped(b, arena, &mut at, stack.layout.num_polys(), &shape);
            let roots: Vec<Cell> = match &entry {
                Some(e) => e.stack_roots(a, k, dw),
                None => stack
                    .roots
                    .iter()
                    .flat_map(|root| super::proof_arena::commitment_words_for(&root[..], wrap))
                    .map(|word| b.digest_const(word).as_cell())
                    .collect(),
            };
            let openings: Vec<_> = held
                .storage
                .iter()
                .map(super::whir_chain::RoundStorage::openings)
                .collect();
            let rounds: Vec<Vec<super::whir_chain::ChainRoundWires<'_>>> = held
                .storage
                .iter()
                .zip(&openings)
                .map(|(chain, (current, next))| chain.wires(current, next))
                .collect();
            let stack_trees = trees(&stack.layout, &a.config);
            let chains: Vec<StackedChainWires<'_>> = held
                .runs
                .iter()
                .enumerate()
                .map(|(i, run)| {
                    let at = run_trees(&stack_trees, run);
                    StackedChainWires {
                        rounds: &rounds[i],
                        roots: &roots[dw * at.start..dw * at.end],
                        final_value: held.finals[i],
                    }
                })
                .collect();
            let mut points: Vec<&[Ext]> = Vec::new();
            let mut values: Vec<Ext> = Vec::new();
            for &(table, n) in &stack.tables {
                let slot = table - start;
                let column_at = walk.column_at(slot);
                points.extend(std::iter::repeat_n(walk.points[slot].as_slice(), n));
                values.extend_from_slice(&walk.values[column_at..column_at + n]);
            }
            super::whir_stacked::emit_stacked_verify_chains(
                b,
                &mut fork,
                &stack.layout,
                &chains,
                &points,
                &values,
                None,
                &shape,
                &stack.domain,
            );
        }
        outputs.extend(walk.outputs.iter().copied());
        root_at += group_trees.len();
        answer_at += polys;
        if let Some(m) = marks.as_deref_mut() {
            m.push(at);
        }
        super::verify_stamps::mark_part_end(b.emitted());
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| format!("g{g}.end"), b.emitted());
    }

    let _census_tail = super::builder::census_hook::Scope::new("emit_leaf_tail");
    // ---- 3b. a closing child's one prepared stack (`WlfmPrep::Closing`), on
    // the closing fork (index = the group count): every table's head, point
    // and prefix values absorbed, then one stacked opening against the
    // derived roots held as constants.
    if a.prep == WlfmPrep::Closing {
        let [stack] = a.stacks.as_slice() else {
            return Err("a closing child has one prepared stack".into());
        };
        let want: Vec<(usize, usize)> = closing_entries
            .iter()
            .map(|(t, _, _, values)| (*t, values.len()))
            .collect();
        if want != stack.tables {
            return Err(format!(
                "the closing absorb lists {want:?}; the closing stack settles {:?}",
                stack.tables
            ));
        }
        #[cfg(test)]
        super::whir_chain::onechain_steps::mark(
            b,
            super::whir_chain::onechain_steps::Step::Closing,
        );
        let mut fork = transcript.clone();
        fork.absorb_const_bytes(&(a.sizes.len() as u64).to_le_bytes());
        fork.absorb_const_bytes(&closing_head(closing_entries.len()));
        for (t, num_vars, point, values) in &closing_entries {
            fork.absorb_const_bytes(&digested_table_head(*t, *num_vars, values.len()));
            if !fork.on_word_boundary() {
                return Err(format!(
                    "the closing fork reaches table {t}'s point off a 4-byte boundary"
                ));
            }
            for coordinate in point {
                fork.absorb_ext(b, *coordinate);
            }
            for value in values {
                fork.absorb_ext(b, *value);
            }
        }
        let shape = wlfm_chain_shape(&a.config, stack.layout.n_stack());
        let held = hint_group_chains_shaped(b, arena, &mut at, stack.layout.num_polys(), &shape);
        let roots: Vec<Cell> = match &entry {
            Some(e) => e.stack_roots(a, 0, dw),
            None => stack
                .roots
                .iter()
                .flat_map(|root| super::proof_arena::commitment_words_for(root, wrap))
                .map(|word| b.digest_const(word).as_cell())
                .collect(),
        };
        let openings: Vec<_> = held
            .storage
            .iter()
            .map(super::whir_chain::RoundStorage::openings)
            .collect();
        let rounds: Vec<Vec<super::whir_chain::ChainRoundWires<'_>>> = held
            .storage
            .iter()
            .zip(&openings)
            .map(|(chain, (current, next))| chain.wires(current, next))
            .collect();
        let stack_trees = trees(&stack.layout, &a.config);
        let chains: Vec<StackedChainWires<'_>> = held
            .runs
            .iter()
            .enumerate()
            .map(|(i, run)| {
                let at = run_trees(&stack_trees, run);
                StackedChainWires {
                    rounds: &rounds[i],
                    roots: &roots[dw * at.start..dw * at.end],
                    final_value: held.finals[i],
                }
            })
            .collect();
        let mut points: Vec<&[Ext]> = Vec::new();
        let mut values: Vec<Ext> = Vec::new();
        for (_, _, point, vals) in &closing_entries {
            points.extend(std::iter::repeat_n(point.as_slice(), vals.len()));
            values.extend_from_slice(vals);
        }
        #[cfg(test)]
        let checked = faults::get() != faults::Fault::SkipClosingOpening;
        #[cfg(not(test))]
        let checked = true;
        if checked {
            super::whir_stacked::emit_stacked_verify_chains(
                b,
                &mut fork,
                &stack.layout,
                &chains,
                &points,
                &values,
                None,
                &shape,
                &stack.domain,
            );
        }
        if let Some(m) = marks {
            m.push(at);
        }
        super::verify_stamps::mark_part_end(b.emitted());
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| "closing".into(), b.emitted());
    }

    // ---- 4. the closure, against the PUBLIC balance of the hinted words.
    let mut sum = b.ext_const(&FEE::zero());
    for (p, q) in &outputs {
        // Design B census (tests only): one scope per group's share.
        let _s = super::builder::census_hook::Scope::new("tail_share");
        let share = emit_share(b, *p, *q);
        sum = b.eadd(sum, share);
    }
    let target = {
        // Design B census (tests only): the balance of the hinted words, a body of its own.
        let _s = super::builder::census_hook::Scope::new("public_balance");
        emit_public_balance(b, &publics, z, alpha)
    };
    #[cfg(test)]
    let closed = faults::get() != faults::Fault::SkipClosure;
    #[cfg(not(test))]
    let closed = true;
    if closed {
        b.assert_eq_ext(sum, target);
    }
    if digested_at != digested.len() && digest.is_some() {
        return Err(format!(
            "the columns digest took {digested_at} of the child's {} tables with instruction columns",
            digested.len()
        ));
    }
    let digest = digest.as_mut().map(|d| {
        // Design B census (tests only): the columns digest's squeeze, a body of its own.
        let _s = super::builder::census_hook::Scope::new("digest_final");
        d.state_digest_wide(b)
    });
    #[cfg(test)]
    super::verify_stamps::poc_mark(|| "closure".into(), b.emitted());
    b.set_arena_len(arena, at);
    #[cfg(test)]
    if let Some(fresh) = fresh_arena {
        b.set_arena_len(fresh, fresh_at);
    }
    Ok((
        (
            LegCells {
                publics,
                z_alpha: (z, alpha),
            },
            digest,
            id_cells,
        ),
        entry.map(|e| (e.id, e.root)),
    ))
}

/// ★ A W-leg's arena from the child's proof — the witness — in
/// [`emit_wlfm_leg`]'s order. Refuses a proof whose parts do not have the
/// shapes the child's artifacts derive (a count the leg would misread).
pub fn wlfm_leg_arena(child: &WlfmChild, proof: &WlfmProof) -> Result<Vec<LfmWord>, String> {
    let a = &child.artifacts;
    let airs = a.airs();
    let refs = airs.air_refs();
    let shapes = a.shapes(&airs);
    let (layouts, _) = child_frame(a, &airs)?;
    let cap = child_planning(&a.config)?;
    if proof.public_words.len() != child.num_public_words {
        return Err(format!(
            "the proof publishes {} words and the child {}",
            proof.public_words.len(),
            child.num_public_words
        ));
    }
    let num_roots: usize = layouts.iter().map(|l| trees(l, &a.config).len()).sum();
    let num_answers: usize = layouts.iter().map(StackedLayout::num_polys).sum();
    if proof.proof.roots.len() != num_roots || proof.commit_ood.len() != num_answers {
        return Err(format!(
            "the proof carries {} roots and {} answers for {num_roots} trees and {num_answers} \
             polynomials",
            proof.proof.roots.len(),
            proof.commit_ood.len()
        ));
    }
    if proof.argues.len() != a.sizes.len()
        || proof.proof.columns.len() != a.sizes.len()
        || proof.prepared.len() != a.stacks.len()
    {
        return Err("the proof's groups or prepared openings are not the child's".into());
    }
    let mut words: Vec<LfmWord> = proof.public_words.iter().map(|(_, w)| *w).collect();
    if super::designb_tier::id_as_cells(a) {
        words.extend(super::designb_tier::id_words(&a.program_id));
    }
    let wrap = wlfm_wrap_hash();
    words.extend(
        proof
            .proof
            .roots
            .iter()
            .flat_map(|root| super::proof_arena::commitment_words_for(&root[..], wrap)),
    );
    words.extend(proof.commit_ood.iter().map(ext_word));
    for (g, tables) in a.groups().iter().enumerate() {
        let owned = Shapes::build(&refs, &shapes, tables)?;
        let table_shapes = owned.table_shapes();
        let before = words.len();
        super::whir_batch::push_batched_words(&mut words, &proof.argues[g]);
        let expected =
            super::whir_batch::batched_words(&table_shapes, &owned.argue_plan(cap), cap.ladder());
        if words.len() - before != expected {
            return Err(format!(
                "group {g}'s batched argue carries {} words, its shapes {expected}",
                words.len() - before
            ));
        }
        let layout = &layouts[g];
        let chain = wlfm_chain_shape(&a.config, layout.n_stack());
        push_chains(
            &mut words,
            &proof.proof.columns[g],
            layout.num_polys(),
            &chain,
        )?;
        for (k, stack) in a.stacks.iter().enumerate().filter(|(_, s)| s.group == g) {
            let shape = wlfm_chain_shape(&a.config, stack.layout.n_stack());
            push_chains(
                &mut words,
                &proof.prepared[k],
                stack.layout.num_polys(),
                &shape,
            )?;
        }
    }
    if a.prep == WlfmPrep::Closing {
        words.extend(wlfm_leg_closing(child, &proof.prepared[0])?);
    }
    Ok(words)
}

/// A closing child's last arena part ([`WlfmPrep::Closing`]): its one
/// closing opening's chains, after every group's words.
pub fn wlfm_leg_closing(
    child: &WlfmChild,
    opening: &multilinear::stacked_eval::StackedProof<GoldilocksField, GoldilocksExtension>,
) -> Result<Vec<LfmWord>, String> {
    let a = &child.artifacts;
    let [stack] = a.stacks.as_slice() else {
        return Err("a closing child has one prepared stack".into());
    };
    if a.prep != WlfmPrep::Closing || stack.group != a.sizes.len() {
        return Err("not a closing child".into());
    }
    let shape = wlfm_chain_shape(&a.config, stack.layout.n_stack());
    let mut words = Vec::new();
    push_chains(&mut words, opening, stack.layout.num_polys(), &shape)?;
    Ok(words)
}

/// The front of [`wlfm_leg_arena`]: the child's public words, every root
/// (each as its commitment's words), every answer, from the parts the child's
/// prove has after its phase A. Refuses parts whose counts are not the child's.
pub fn wlfm_leg_front(
    child: &WlfmChild,
    public_words: &[(u32, LfmWord)],
    roots: &[multilinear::whir_commit::Commitment],
    answers: &[FEE],
) -> Result<Vec<LfmWord>, String> {
    let a = &child.artifacts;
    let airs = a.airs();
    let (layouts, _) = child_frame(a, &airs)?;
    if public_words.len() != child.num_public_words {
        return Err(format!(
            "the proof publishes {} words and the child {}",
            public_words.len(),
            child.num_public_words
        ));
    }
    let num_roots: usize = layouts.iter().map(|l| trees(l, &a.config).len()).sum();
    let num_answers: usize = layouts.iter().map(StackedLayout::num_polys).sum();
    if roots.len() != num_roots || answers.len() != num_answers {
        return Err(format!(
            "the proof carries {} roots and {} answers for {num_roots} trees and {num_answers} \
             polynomials",
            roots.len(),
            answers.len()
        ));
    }
    let mut words: Vec<LfmWord> = public_words.iter().map(|(_, w)| *w).collect();
    if super::designb_tier::id_as_cells(a) {
        words.extend(super::designb_tier::id_words(&a.program_id));
    }
    let wrap = wlfm_wrap_hash();
    words.extend(
        roots
            .iter()
            .flat_map(|root| super::proof_arena::commitment_words_for(&root[..], wrap)),
    );
    words.extend(answers.iter().map(ext_word));
    Ok(words)
}

/// Group `g`'s words of [`wlfm_leg_arena`]: its batched argue, its opening's
/// chains, then its prepared stack's opening's, from the parts the child's
/// prove has once it has opened the group. Refuses parts whose shapes are not
/// the child's.
pub fn wlfm_leg_group(
    child: &WlfmChild,
    g: usize,
    argue: &stark::multilinear_table::BatchedArgue<GoldilocksExtension>,
    opening: &multilinear::stacked_eval::StackedProof<GoldilocksField, GoldilocksExtension>,
    prepared: Option<
        &multilinear::stacked_eval::StackedProof<GoldilocksField, GoldilocksExtension>,
    >,
) -> Result<Vec<LfmWord>, String> {
    let a = &child.artifacts;
    let airs = a.airs();
    let refs = airs.air_refs();
    let shapes = a.shapes(&airs);
    let (layouts, _) = child_frame(a, &airs)?;
    let cap = child_planning(&a.config)?;
    let tables = a
        .groups()
        .get(g)
        .cloned()
        .ok_or_else(|| format!("the child has no group {g}"))?;
    let owned = Shapes::build(&refs, &shapes, &tables)?;
    let table_shapes = owned.table_shapes();
    let mut words = Vec::new();
    super::whir_batch::push_batched_words(&mut words, argue);
    let expected =
        super::whir_batch::batched_words(&table_shapes, &owned.argue_plan(cap), cap.ladder());
    if words.len() != expected {
        return Err(format!(
            "group {g}'s batched argue carries {} words, its shapes {expected}",
            words.len()
        ));
    }
    let layout = &layouts[g];
    let chain = wlfm_chain_shape(&a.config, layout.n_stack());
    push_chains(&mut words, opening, layout.num_polys(), &chain)?;
    let mut planned = a.stacks.iter().filter(|s| s.group == g);
    match (planned.next(), prepared) {
        (Some(stack), Some(opening)) => {
            let shape = wlfm_chain_shape(&a.config, stack.layout.n_stack());
            push_chains(&mut words, opening, stack.layout.num_polys(), &shape)?;
        }
        (Some(_), None) => return Err(format!("group {g}'s prepared opening is missing")),
        (None, Some(_)) => return Err(format!("a prepared opening for group {g}, which has none")),
        (None, None) => {}
    }
    if planned.next().is_some() {
        return Err(format!("group {g} has more than one prepared stack"));
    }
    Ok(words)
}

/// [`wlfm_leg_program`] with where its arena's parts end: the front, then each
/// group's words in group order ([`wlfm_leg_front`], [`wlfm_leg_group`]), so a
/// caller can land them as the child's prove opens its groups. The last mark is
/// the arena's length. ⛔ Refuses a digested child ([`levels_leg_program_marked`]
/// is the levels' entry).
pub fn wlfm_leg_program_marked(child: &WlfmChild) -> Result<(LfmProgram, Vec<u32>), String> {
    refuse_digested(child)?;
    leg_program_marked(child)
}

/// ★ The levels' leg program over `child`, with its arena's marks
/// ([`wlfm_leg_program_marked`]), for a child of either binding: the one entry
/// that emits a digested child's leg ([`levels_leg_program`]).
pub(crate) fn levels_leg_program_marked(
    child: &WlfmChild,
) -> Result<(LfmProgram, Vec<u32>), String> {
    leg_program_marked(child)
}

/// A catalog leg (route 2's C2b; design W's join takes it over the W list): a leg whose child is
/// a catalog entry. The
/// child's program id and closing roots (every stack's roots, in stack order)
/// are not program constants: they are cells of an arena of their own
/// ([`leg_catalog_arena`]), hashed into the entry's leaf and walked up a hinted
/// Merkle path to `r1`, the program's one constant
/// ([`super::route2_catalog::emit_membership`]). The very same cells feed the
/// child's statement head, its roots block and its prepared openings, so the
/// entry proved a member is the one verified. A leg of this mode is one
/// program for every child of the same shapes.
#[derive(Clone, Debug)]
pub(crate) struct LegCatalog {
    /// The level-1 class tag of the catalog's leaves.
    pub class_tag: u64,
    /// The catalog root as the program's constant, or `None`: the walked root is handed to the
    /// caller, who binds it (design W's join publishes it and the verifier supplies the root of
    /// the pinned list as that word, so the program does not depend on the list).
    pub r1: Option<[u8; 32]>,
    /// The catalog's depth (path length).
    pub depth: usize,
}

/// The entry's cells a catalog leg reads ([`emit_leg_entry`]).
struct LegEntry {
    id: super::edsl::WrapDigest,
    /// The walked catalog root when the catalog's root is not a constant ([`LegCatalog::r1`]).
    root: Option<super::edsl::WrapDigest>,
    /// Every stack's roots in stack order, `dw` cells a root.
    roots: Vec<Cell>,
}

impl LegEntry {
    /// Stack `k`'s root cells.
    fn stack_roots(&self, a: &WlfmArtifacts, k: usize, dw: usize) -> Vec<Cell> {
        let from: usize = a.stacks[..k].iter().map(|s| s.roots.len()).sum();
        self.roots[from * dw..(from + a.stacks[k].roots.len()) * dw].to_vec()
    }
}

/// The child's entry as cells of a new arena (the id, every stack's roots,
/// the index bits low first, the siblings leaf level first), its leaf proved a
/// member of `c.r1`. Refuses a digested child (its columns digest names the
/// id as a constant).
fn emit_leg_entry(
    b: &mut LfmBuilder,
    a: &WlfmArtifacts,
    c: &LegCatalog,
    dw: usize,
) -> Result<LegEntry, String> {
    if a.prep == WlfmPrep::Digested {
        return Err("a catalog leg takes a stacked or closing child, not a digested one".into());
    }
    if dw != 2 {
        return Err("a catalog leg reads two-word BLAKE3 digests".into());
    }
    let n_roots: usize = a.stacks.iter().map(|s| s.roots.len()).sum();
    let arena = b.declare_arena(leg_catalog_words(a, c.depth) as u32);
    let mut at = 0u32;
    let mut word = |b: &mut LfmBuilder| {
        at += 1;
        b.hint_word(arena, at - 1)
    };
    let digest = |b: &mut LfmBuilder, word: &mut dyn FnMut(&mut LfmBuilder) -> Cell| {
        let cells = [word(b), word(b)];
        super::edsl::WrapDigest::from_cells(&cells)
    };
    let id = digest(b, &mut word);
    let roots: Vec<super::edsl::WrapDigest> = (0..n_roots).map(|_| digest(b, &mut word)).collect();
    let bits: Vec<super::builder::Bit> = (0..c.depth)
        .map(|_| {
            let x = super::builder::Felt(word(b).0);
            let sq = b.mul(x, x);
            b.assert_eq(sq, x);
            super::builder::Bit(x.addr())
        })
        .collect();
    let siblings: Vec<super::edsl::WrapDigest> =
        (0..c.depth).map(|_| digest(b, &mut word)).collect();
    let root = match &c.r1 {
        Some(r1) => {
            super::route2_catalog::emit_membership(
                b,
                c.class_tag,
                id,
                &roots,
                &bits,
                &siblings,
                r1,
            );
            None
        }
        None => Some(super::route2_catalog::emit_membership_root(
            b,
            c.class_tag,
            id,
            &roots,
            &bits,
            &siblings,
        )),
    };
    Ok(LegEntry {
        id,
        root,
        roots: roots.iter().flat_map(|r| r.cells().to_vec()).collect(),
    })
}

/// A catalog leg's entry arena's length.
pub(crate) fn leg_catalog_words(a: &WlfmArtifacts, depth: usize) -> usize {
    let n_roots: usize = a.stacks.iter().map(|s| s.roots.len()).sum();
    2 + 2 * n_roots + depth + 2 * depth
}

/// The entry arena of a catalog leg over `a` ([`LegCatalog`]): the entry's id
/// and roots, the index's bits low first, the path's siblings leaf level first.
#[allow(dead_code, reason = "kept for the route-2 pieces that call it next")]
pub(crate) fn leg_catalog_arena(
    entry: &super::route2_catalog::Entry,
    index: usize,
    path: &[[u8; 32]],
) -> Vec<LfmWord> {
    let wrap = wlfm_wrap_hash();
    let mut words: Vec<LfmWord> = Vec::new();
    for d in std::iter::once(&entry.id).chain(&entry.roots) {
        words.extend(super::proof_arena::commitment_words_for(d, wrap));
    }
    for l in 0..path.len() {
        words.push(super::word::base_word(crate::tables::types::FE::from(
            ((index >> l) & 1) as u64,
        )));
    }
    for d in path {
        words.extend(super::proof_arena::commitment_words_for(d, wrap));
    }
    words
}

/// The child's catalog entry: its program id and every stack's roots in order. The catalog is
/// BLAKE3's 32-byte prototype; it is not built under `blake2b-320`.
#[allow(dead_code, reason = "kept for the route-2 pieces that call it next")]
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn leg_entry_of(a: &WlfmArtifacts) -> super::route2_catalog::Entry {
    super::route2_catalog::Entry {
        id: a.program_id,
        roots: a
            .stacks
            .iter()
            .flat_map(|s| s.roots.iter().copied())
            .collect(),
    }
}

/// Design W: a catalog leg over the closing child `child` emitted into the caller's builder over
/// `arena`, its entry arena declared right after it ([`leg_catalog_arena`]'s words); returns the
/// leg's cells and the entry's cells ([`LegEntryCells`]): the child's identity, the very cells its
/// statement head absorbed and its entry's leaf hashed, for the caller to publish, and the walked
/// catalog root when `catalog` states none, for the caller to bind.
pub(crate) fn emit_wlfm_leg_catalog(
    b: &mut LfmBuilder,
    child: &WlfmChild,
    arena: ArenaId,
    catalog: &LegCatalog,
) -> Result<(LegCells, LegEntryCells), String> {
    refuse_digested(child)?;
    let ((leg, _, _), entry) = emit_wlfm_leg_entry(b, child, arena, None, Some(catalog))?;
    Ok((leg, entry.ok_or("a catalog leg without its entry")?))
}

/// The catalog leg's program over `child` ([`LegCatalog`]): [`wlfm_leg_program`]
/// with the entry as data. Its arenas: the leg's ([`wlfm_leg_arena`]), then the
/// entry's ([`leg_catalog_arena`]).
#[allow(dead_code, reason = "kept for the route-2 pieces that call it next")]
pub(crate) fn wlfm_leg_program_catalog(
    child: &WlfmChild,
    catalog: &LegCatalog,
) -> Result<LfmProgram, String> {
    if catalog.r1.is_none() {
        return Err("a catalog leg's own program binds a constant catalog root".into());
    }
    let mut b = child_leg_builder(child);
    let arena = b.declare_arena(0);
    let (leg, digest, id) = emit_wlfm_leg_digesting(&mut b, child, arena, None, Some(catalog))?;
    publish_leg(&mut b, &leg, digest, id);
    finish_program(b)
}

/// The arena's parts a leg over `child` lands: its front, each group, and a
/// closing child's closing opening.
pub(crate) fn arena_parts(child: &WlfmChild) -> usize {
    child.artifacts.sizes.len() + 1 + usize::from(child.artifacts.prep == WlfmPrep::Closing)
}

fn leg_program_marked(child: &WlfmChild) -> Result<(LfmProgram, Vec<u32>), String> {
    let mut b = child_leg_builder(child);
    let arena = b.declare_arena(0);
    let mut marks = Vec::new();
    let (leg, digest, id) = emit_wlfm_leg_digesting(&mut b, child, arena, Some(&mut marks), None)?;
    publish_leg(&mut b, &leg, digest, id);
    let program = finish_program(b)?;
    if marks.len() != arena_parts(child)
        || marks.last().copied() != program.arena_schema.lens.first().copied()
    {
        return Err(format!(
            "the leg's arena marks {marks:?} are not its front, its groups and its length {:?}",
            program.arena_schema.lens
        ));
    }
    Ok((program, marks))
}

/// Where a leg's arena parts end for `child`: its front, then each group's
/// words, the last mark the arena's length ([`wlfm_leg_front`],
/// [`wlfm_leg_group`]). The positions of a leg emitted into a scratch builder
/// that is dropped: no program is compiled, nothing is proved. For a child of
/// either binding; what a caller lands a child's arena in pieces by.
pub(crate) fn leg_arena_marks(child: &WlfmChild) -> Result<Vec<u32>, String> {
    let mut b = child_leg_builder(child);
    let arena = b.declare_arena(0);
    let mut marks = Vec::new();
    emit_wlfm_leg_digesting(&mut b, child, arena, Some(&mut marks), None)?;
    if marks.len() != arena_parts(child) {
        return Err(format!(
            "the leg's arena marks {marks:?} are not its front and its {} groups",
            child.artifacts.sizes.len()
        ));
    }
    Ok(marks)
}

/// ★ The range join's leg over one digested leaf ([`WlfmPrep::Digested`]):
/// the second entry that emits a digested child's leg, beside
/// [`levels_leg_program`]. It refuses a child of any other binding and
/// returns the leaf's columns digest, which the join publishes after the
/// block's words, one digest a leaf in leaf order; nothing in the join checks
/// the leaf's instruction columns, so the range file check compares each
/// digest with the columns it derived for that leaf. Called by the range join
/// alone (a source pin holds its callers).
pub(crate) fn cluster_join_leg(
    b: &mut LfmBuilder,
    child: &WlfmChild,
    arena: ArenaId,
) -> Result<
    (
        LegCells,
        super::edsl::WrapDigest,
        Option<super::edsl::WrapDigest>,
    ),
    String,
> {
    if child.artifacts.prep != WlfmPrep::Digested {
        return Err(format!(
            "the range join's digesting leg takes a digested leaf, not one under {:?}",
            child.artifacts.prep
        ));
    }
    let (leg, digest, id) = emit_wlfm_leg_digesting(b, child, arena, None, None)?;
    Ok((
        leg,
        digest.ok_or("a digested leaf's leg yields its columns digest")?,
        id,
    ))
}

/// A program that runs one W-leg and republishes the child's words in order,
/// each as a whole word. Used to check a child's arena in tests.
/// ⛔ Refuses a digested child ([`levels_leg_program`] is the levels' entry).
pub fn wlfm_leg_program(child: &WlfmChild) -> Result<LfmProgram, String> {
    refuse_digested(child)?;
    leg_program(child)
}

/// ★ The levels' leg program over `child`, for a child of either binding: the
/// one entry that emits a digested child's ([`WlfmPrep::Digested`]). That
/// program publishes the child's words, then two more, the child's columns
/// digest; nothing in it checks the child's instruction columns, so the
/// binding of those columns is its reader's: the levels' verifier compares the
/// two words with the columns it derived (`levels::verify_levels_digested`,
/// [`super::wlfm::check_digested`]) and the levels' prover checks them before
/// it writes a file. Called by the levels' driver and verifier alone (a source
/// pin holds its callers); a stacked child's program is [`wlfm_leg_program`]'s.
pub(crate) fn levels_leg_program(child: &WlfmChild) -> Result<LfmProgram, String> {
    leg_program(child)
}

fn leg_program(child: &WlfmChild) -> Result<LfmProgram, String> {
    finish_program(leg_builder(child)?)
}

/// [`levels_leg_program`] compiled and not admitted: for the
/// verifier, which admits it beside its columns
/// ([`super::whir_block::finish_program_unadmitted`]).
pub(crate) fn levels_leg_program_unadmitted(child: &WlfmChild) -> Result<LfmProgram, String> {
    Ok(super::whir_block::finish_program_unadmitted(leg_builder(
        child,
    )?))
}

fn leg_builder(child: &WlfmChild) -> Result<LfmBuilder, String> {
    let mut b = child_leg_builder(child);
    let arena = b.declare_arena(0);
    let (leg, digest, id) = emit_wlfm_leg_digesting(&mut b, child, arena, None, None)?;
    publish_leg(&mut b, &leg, digest, id);
    Ok(b)
}

/// A leg's program's publics: the child's words in order, each as a whole
/// word, then, for a digested child, its columns digest's words, then, under design B change U,
/// the child's identity cells ([`super::designb_tier`]).
fn publish_leg(
    b: &mut LfmBuilder,
    leg: &LegCells,
    digest: Option<super::edsl::WrapDigest>,
    id: Option<super::edsl::WrapDigest>,
) {
    for word in &leg.publics {
        let packed = b.pack_word([word.lanes[0], word.lanes[1], word.lanes[2], word.lanes[3]]);
        b.public(packed);
    }
    for extra in [digest, id].into_iter().flatten() {
        for &cell in extra.cells() {
            b.public(cell);
        }
    }
}

/// The words a leg's program publishes over `child`: the child's, and two
/// more (its columns digest) for a digested child.
pub fn wlfm_leg_words(child: &WlfmChild) -> usize {
    child.num_public_words
        + match child.artifacts.prep {
            WlfmPrep::Digested => DIGEST_PUBLIC_WORDS,
            _ => 0,
        }
        + if super::designb_tier::id_as_cells(&child.artifacts) {
            super::designb_tier::ID_WORDS
        } else {
            0
        }
}

/// The words a digested child's columns digest is published as: the
/// transcript's node-width state in words of four `u32` lanes, two (256 bits)
/// at 32-byte nodes and three (the whole 320-bit BLAKE2b-320 state) under
/// `blake2b-320`. Not fewer: the prover influences both inputs the host
/// compares, so the digest must resist collisions at the security target
/// (`wlfm::digested_columns_digest`).
pub const DIGEST_PUBLIC_WORDS: usize = super::edsl::NODE_WORDS;

/// A W-LFM child's batched planning: its argue batched, its GKR ladder one
/// tree layer a step. The W-LFM levels prove under the pinned block format's
/// argue ([`super::wlfm::wlfm_config`]); a child under another ladder is
/// refused by name rather than verified as a format no level proves.
pub(crate) fn child_planning(
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<super::whir_block::BatchedPlanning, String> {
    let planning = batched_cap(config)?;
    if planning.ladder() != multilinear::whir_chain::GkrLadder::Single {
        return Err(format!(
            "a W-LFM child argues its GKR ladders one tree layer a step, not {:?}",
            planning.ladder()
        ));
    }
    Ok(planning)
}

/// Test only: the leg's mutations of its commit-time answers, one at a time,
/// each of which a test must catch. Thread-local, so a test that sets one moves
/// no other test's program.
#[cfg(test)]
pub(crate) mod faults {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Fault {
        #[default]
        None,
        /// The front absorbs the answers after `(z, α, β)`.
        AnswersAfterDraws,
        /// The closure's assert (the tables' shares against the words'
        /// `LfmPublic` balance) left out.
        SkipClosure,
        /// A closing child's closing opening (piece 3b) left unchecked: its
        /// words still read, its chains not verified (F4's mutant, review
        /// R-ROUTE2-F4 MED-2: the closing piece is the leg's only check of
        /// the instruction prefix).
        SkipClosingOpening,
    }

    std::thread_local! {
        static FAULT: std::cell::Cell<Fault> = const { std::cell::Cell::new(Fault::None) };
    }

    pub(crate) fn get() -> Fault {
        FAULT.with(std::cell::Cell::get)
    }

    /// Sets this thread's fault until the guard drops (closing chain piece 3's mutant).
    pub(crate) fn set(fault: Fault) -> FaultGuard {
        FAULT.with(|f| f.set(fault));
        FaultGuard
    }

    pub(crate) struct FaultGuard;

    impl Drop for FaultGuard {
        fn drop(&mut self) {
            FAULT.with(|f| f.set(Fault::None));
        }
    }

    /// A digested child's columns digest, mutated: each fault a test must
    /// see the host's check refuse. `k` counts the tables the digest takes,
    /// in table order (`WlfmArtifacts::digested_tables`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum DigestFault {
        #[default]
        None,
        /// Table `k`'s last instruction column left out of the digest.
        OmitColumn(usize),
        /// Table `k` left out of the digest whole (and counted as taken).
        OmitTable(usize),
        /// Every value read from an arena of its own (the leg's second
        /// arena, one word a value in the digest's order), not from the cells
        /// the walk checks: the leg digesting other cells than it checks.
        FreshValues,
    }

    // Thread-local, as the faults above: the levels' prover carries its
    // caller's onto the threads that emit its levels
    // (`levels::test_hooks::Carried`).
    std::thread_local! {
        static DIGEST_FAULT: std::cell::Cell<DigestFault> =
            const { std::cell::Cell::new(DigestFault::None) };
    }

    /// This thread's digest fault.
    pub(crate) fn get_digest() -> DigestFault {
        DIGEST_FAULT.with(std::cell::Cell::get)
    }

    /// Sets this thread's digest fault until the guard drops.
    pub(crate) fn set_digest(fault: DigestFault) -> DigestGuard {
        DigestGuard(DIGEST_FAULT.with(|c| c.replace(fault)))
    }

    /// Restores the thread's earlier digest fault when dropped.
    pub(crate) struct DigestGuard(DigestFault);

    impl Drop for DigestGuard {
        fn drop(&mut self) {
            DIGEST_FAULT.with(|c| c.set(self.0));
        }
    }
}

#[cfg(test)]
mod ladder_tests {
    use super::super::wlfm::{WlfmRate, wlfm_config};
    use multilinear::whir_chain::{ArgueFormat, GkrLadder};

    /// Every W-LFM level's config argues one tree layer a ladder step, and
    /// the W-leg plans it; the same config on the two-layer ladder is
    /// refused by name.
    #[test]
    fn a_wlfm_child_argues_one_layer_a_step() {
        for rate in [
            WlfmRate::Two,
            WlfmRate::Four,
            WlfmRate::Sixteen,
            WlfmRate::SixtyFour,
        ] {
            let config = wlfm_config(rate, &[(3, 20), (2, 16)]);
            assert_eq!(
                config.format.argue,
                ArgueFormat::BATCHED,
                "{rate:?}: the pinned argue"
            );
            assert_eq!(
                super::child_planning(&config).map(|p| p.ladder()),
                Ok(GkrLadder::Single),
                "{rate:?}"
            );
            let mut double = config;
            double.format.argue = config.format.argue.with_ladder(GkrLadder::Double);
            let refused = super::child_planning(&double).expect_err("refused");
            assert!(refused.contains("one tree layer"), "{rate:?}: {refused}");
        }
    }
}

#[cfg(test)]
mod bus_id_tests {
    /// Every bus id the enum knows is below the leg's prologue bound, so no table term's bus id
    /// is interned outside the prologue.
    #[test]
    fn leg_bus_ids_cover_every_bus() {
        use crate::tables::types::BusId;
        let ids: Vec<u64> = (0..4096u64)
            .filter(|&v| BusId::try_from(v).is_ok())
            .collect();
        assert!(!ids.is_empty());
        for v in ids {
            assert!(
                v < super::LEG_BUS_IDS,
                "bus id {v} is past the leg prologue"
            );
        }
    }
}
