//! Closing chain piece 6 (design D-ROUTE2-FIXED-ADMISSION 1.5 and section 6 row 10): the fixed-key
//! builder's admission of S0.
//!
//! The builder admits its statement S0 through BOTH front ends of the admission core and requires
//! equal results: front end F (each table's template from its own AIR) and front end K (the
//! templates from the kind records the entry will carry). What can still differ between the two
//! front ends is small and named (the templates and the kind order, design 1.5); this check pins
//! them on S0, and the oracle test on generated statements pins them beyond it.
//!
//! Audit pin N4-8 (`r2_leg_checks_route` for every preprocessed kind, since `r2_kind_air_check`
//! compares only the preprocessed COUNT): S0's own emission checks the kinds S0 holds, which must
//! include [`ALWAYS_PRESENT_KINDS`]; [`leg_route_grid`] checks [`GRID_KINDS`] on their canonical
//! AIRs. Since key version 3 the key holds every kind the format can produce, so a statement's kinds
//! are within the format's, not within S0's: the two lists must cover every preprocessed kind.
#![allow(
    dead_code,
    reason = "route-2 PoC: items kept for the staged pieces and their tests"
)]

use crate::block_whir::BlockFrame;
use crate::block_whir::slot_plan;
use crate::lfm::route2_admit::{self, AdmitOut, Desc, Enforce, KindKey};
use crate::lfm::route2_key::KindRecord;

/// The kind records of S0's frame: one per record kind, sorted by name, each its template (front
/// end F's, refused if two tables of one kind disagree), whether it receives on a local bus and its
/// preprocessed count (from its AIR, as the frame checks and the prepared shapes read them).
pub(crate) fn kind_records(frame: &BlockFrame) -> Result<Vec<KindRecord>, String> {
    let mut key = KindKey::default();
    let bad = key.absorb(frame)?;
    if !bad.is_empty() {
        return Err(format!("S0's kinds disagree with themselves: {bad:?}"));
    }
    let refs = frame.airs.air_refs();
    let buses = &crate::tables::local_bytes::LOCAL_BUSES;
    let mut out: Vec<KindRecord> = Vec::with_capacity(key.kinds.len());
    for (kind, tmpl) in &key.kinds {
        let mut facts: Option<(bool, u32)> = None;
        for &air in frame.order.iter() {
            if slot_plan::kind_of(refs[air].name()) != *kind {
                continue;
            }
            let receives = refs[air]
                .bus_interactions()
                .iter()
                .any(|b| !b.is_sender && buses.contains(&b.bus_id));
            let (w, v) = frame.shapes[air];
            let prep = crate::multilinear_prove::layout_of(refs[air], w, v)
                .map_err(|e| format!("table {}: layout {e:?}", refs[air].name()))?
                .preprocessed_count();
            let prep = u32::try_from(prep).map_err(|_| "a preprocessed count past u32")?;
            match facts {
                None => facts = Some((receives, prep)),
                Some(f) if f != (receives, prep) => {
                    return Err(format!(
                        "kind {kind}: two tables, two local or preprocessed facts"
                    ));
                }
                Some(_) => {}
            }
        }
        let (receives_local, prep) = facts.ok_or_else(|| format!("kind {kind}: no table"))?;
        out.push(KindRecord {
            kind: kind.clone(),
            tmpl: *tmpl,
            receives_local,
            prep,
        });
    }
    out.sort_by(|a, b| a.kind.cmp(&b.kind));
    Ok(out)
}

/// Every kind a governed statement of `format` can hold: the union of the slot classes' kind lists
/// (`slot_plan::class_list` of K, C, E, W, F and P); LOCAL_BYTES only under local lookups. Sorted,
/// unique. The keyed frame refuses a statement kind outside it (not in the key).
pub(crate) fn format_kinds(format: &crate::block_whir::BlockFormat) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = ['K', 'C', 'E', 'W', 'F', 'P']
        .into_iter()
        .flat_map(|c| slot_plan::class_list(c).into_iter().map(|(k, _)| k))
        .filter(|k| *k != "LOCAL_BYTES" || format.local_lookups())
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// One kind's record from its AIR at `num_vars` variables, read as [`kind_records`] reads a table
/// of S0: the template as front end F reads it (`route2_admit::frame_templates`: the local buses
/// only under local lookups), whether it receives on a local bus, its preprocessed count.
fn record_of_air(
    kind: &str,
    air: &dyn stark::traits::AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = crate::tables::types::GoldilocksExtension,
        PublicInputs = (),
    >,
    num_vars: usize,
    local: bool,
) -> Result<KindRecord, String> {
    let buses = &crate::tables::local_bytes::LOCAL_BUSES;
    let w = air.trace_layout().0;
    let layout = crate::multilinear_prove::layout_of(air, w, num_vars)
        .map_err(|e| format!("the key build: kind {kind}'s canonical layout {e:?}"))?;
    let st = layout.statement();
    let (on_local, rest) = stark::multilinear_table::batched::split_by_class(
        st.interactions,
        if local { buses } else { &[] },
    );
    let shape = stark::multilinear_table::ArgueShape::of(&st);
    let receives_local = air
        .bus_interactions()
        .iter()
        .any(|b| !b.is_sender && buses.contains(&b.bus_id));
    let prep =
        u32::try_from(layout.preprocessed_count()).map_err(|_| "a preprocessed count past u32")?;
    Ok(KindRecord {
        kind: kind.to_string(),
        tmpl: crate::lfm::route2_admit::KindTemplate {
            width: w,
            local_m: on_local.len(),
            global_m: rest.len(),
            degree: shape.degree,
            shifted: shape.shifted,
        },
        receives_local,
        prep,
    })
}

/// ★ The lead's ruling on lane 34's S0 census (option (a), KEY_VERSION 3): the entry's kind
/// records are EVERY kind the format can produce ([`format_kinds`]), each from our own canonical
/// AIR (`whir_block::canonical_kind_airs`; the instance kinds CPU, REGISTER and PAGE_* from
/// `whir_block::d10_bodies`), at the kind's capacity height (DECODE at the ELF's own height): a
/// function of (ELF, format, code), never of S0's present kinds. Sorted by kind.
pub(crate) fn canonical_kind_records(
    elf: &[u8],
    decoded: &std::sync::Arc<crate::tables::decode::Decoded>,
    format: &crate::block_whir::BlockFormat,
) -> Result<Vec<KindRecord>, String> {
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let catalog = crate::lfm::whir_block::canonical_kind_airs(elf.into(), decoded, &opts, format)?;
    let d10 = crate::lfm::whir_block::d10_bodies(&opts)?;
    let local = format.local_lookups();
    let mut out = Vec::new();
    for kind in format_kinds(format) {
        let num_vars = if kind == "DECODE" {
            decoded.num_vars()
        } else {
            crate::lfm::route2_phase_c::kind_capacity(kind)
                .ok_or_else(|| format!("the key build: kind {kind} has no capacity"))?
        };
        let record = match d10.record_air(kind) {
            Some(air) => record_of_air(kind, air, num_vars, local)?,
            None => record_of_air(kind, catalog.get(kind)?, num_vars, local)?,
        };
        out.push(record);
    }
    out.sort_by(|a, b| a.kind.cmp(&b.kind));
    Ok(out)
}

/// KEY_VERSION 4 (review R-ROUTE2-PROFILE-L2 M2): no walk kind sends on a local bus. W groups run
/// no local stream (`r2_local_capable`), and admission refuses a W group with a local sender by
/// name; this pins the premise on the canonical records the key is built from.
pub(crate) fn check_walk_kinds_not_local(kinds: &[KindRecord]) -> Result<(), String> {
    for k in kinds {
        if slot_plan::WALK_KINDS.contains(&k.kind.as_str()) && k.tmpl.local_m > 0 {
            return Err(format!(
                "the key build: walk kind {} has {} local interactions (W runs no local argue)",
                k.kind, k.tmpl.local_m
            ));
        }
    }
    Ok(())
}

/// The ruling's condition (1): every kind S0 holds has the canonical record (S0's own tables, read
/// by [`kind_records`], keep today's evidence), and S0 holds no kind the format cannot produce.
pub(crate) fn check_s0_records(canonical: &[KindRecord], s0: &[KindRecord]) -> Result<(), String> {
    for r in s0 {
        match canonical.iter().find(|c| c.kind == r.kind) {
            None => {
                return Err(format!(
                    "the key build: S0 holds kind {}, which the format cannot produce",
                    r.kind
                ));
            }
            Some(c) if c != r => {
                return Err(format!(
                    "the key build: kind {}'s canonical record {c:?} is not S0's table's {r:?}",
                    r.kind
                ));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// The preprocessed kinds checked by S0's own level-1 emission. Other preprocessed
/// kinds are checked on canonical AIRs by [`leg_route_grid`].
pub(crate) const ALWAYS_PRESENT_KINDS: [&str; 6] =
    ["CPU", "DECODE", "PAGE_P", "PAGE_W", "PAGE_Z", "REGISTER"];

/// N4-8 (iii): refuses S0 unless every mandatory kind is among its kind records.
pub(crate) fn check_always_present(kinds: &[KindRecord]) -> Result<(), String> {
    for k in ALWAYS_PRESENT_KINDS {
        if !kinds.iter().any(|r| r.kind == k) {
            return Err(format!(
                "the key build: S0 holds no {k} table (its leg check needs one)"
            ));
        }
    }
    Ok(())
}

/// Front end K's key over kind records.
pub(crate) fn kind_key(kinds: &[KindRecord]) -> KindKey {
    KindKey {
        kinds: kinds.iter().map(|k| (k.kind.clone(), k.tmpl)).collect(),
    }
}

/// A test-only deviation of [`admit_both`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum BothMutation {
    Honest,
    /// Front end K's answer is not compared with front end F's (the builder trusts the key).
    SkipCompare,
}

/// The two results agree: the same verdict (rule number on a refusal), and on admission the same
/// schedule, classes, bins, caps and routes.
fn same(
    f: &Result<AdmitOut, route2_admit::Refusal>,
    k: &Result<AdmitOut, route2_admit::Refusal>,
) -> bool {
    match (f, k) {
        (Ok(a), Ok(b)) => {
            a.schedule == b.schedule
                && a.classes == b.classes
                && format!("{:?}", a.bins) == format!("{:?}", b.bins)
                && a.caps == b.caps
                && a.routes == b.routes
                && a.profile == b.profile
        }
        (Err(a), Err(b)) => a.0 == b.0,
        _ => false,
    }
}

/// The two front ends' compare on S0: the kinds and templates front end K reads from `kinds` must
/// be front end F's (each table's own AIR), and rules 3-5 must give the same verdict and, on
/// admission, the same results. Returns front end K's verdict (what the fixed-key verifier will
/// compute); a refusal (`Err`) when the two disagree.
pub(crate) fn compare_front_ends(
    frame: &BlockFrame,
    kinds: &[KindRecord],
    mutation: BothMutation,
) -> Result<Result<AdmitOut, route2_admit::Refusal>, String> {
    compare_front_ends_for(frame, kinds, mutation, false)
}

/// [`compare_front_ends`] for a statement that is (`pair`) or is not a pair statement
/// ([`crate::lfm::route2_routing::statement_pair`]): both front ends select its profile.
pub(crate) fn compare_front_ends_for(
    frame: &BlockFrame,
    kinds: &[KindRecord],
    mutation: BothMutation,
    pair: bool,
) -> Result<Result<AdmitOut, route2_admit::Refusal>, String> {
    let df = Desc::of_frame(frame)?.with_pair(pair);
    let dk = Desc::of_frame_keyed(frame, &kind_key(kinds))?.with_pair(pair);
    let f = route2_admit::admit(&df, Enforce::ALL, None);
    let k = route2_admit::admit(&dk, Enforce::ALL, None);
    if mutation == BothMutation::Honest
        && (df.kinds != dk.kinds || df.tmpls != dk.tmpls || !same(&f, &k))
    {
        return Err(
            "the key build: S0's admission through the key's templates (front end K) is not its \
             admission through its own AIRs (front end F)"
                .into(),
        );
    }
    Ok(k)
}

/// ★ The builder's admission of S0 (design row 10): [`compare_front_ends`], then S0 must be
/// admitted.
pub(crate) fn admit_both(
    frame: &BlockFrame,
    kinds: &[KindRecord],
    mutation: BothMutation,
) -> Result<AdmitOut, String> {
    admit_both_for(frame, kinds, mutation, false)
}

/// [`admit_both`] for a statement that is (`pair`) or is not a pair statement.
pub(crate) fn admit_both_for(
    frame: &BlockFrame,
    kinds: &[KindRecord],
    mutation: BothMutation,
    pair: bool,
) -> Result<AdmitOut, String> {
    compare_front_ends_for(frame, kinds, mutation, pair)?
        .map_err(|(rule, e)| format!("the key build: S0 refused by rule {rule}: {e}"))
}

/// A frame's page records (base, private flag, nonzero count and a digest of the page's config:
/// its base, flag and initial bytes), the frame's runtime and private pages among them. NOT the
/// entry's page list: that is [`elf_frame_pages`].
pub(crate) fn frame_pages(frame: &BlockFrame) -> Vec<crate::lfm::route2_key::FramePage> {
    frame.page_configs.iter().map(page_record).collect()
}

/// ★ The entry's ELF frame pages (design 1.1 (a)): the ELF's OWN pages only
/// (`Traces::page_configs_from_elf`), never S0's runtime or private pages (a runtime zero page
/// would look like an all-zero ELF page; lane 33's finding, entry version 2). One function for the
/// key build and the fixed path.
pub(crate) fn elf_frame_pages(
    elf: &[u8],
) -> Result<Vec<crate::lfm::route2_key::FramePage>, String> {
    let parsed = executor::elf::Elf::load(elf).map_err(|e| format!("the key build: ELF: {e}"))?;
    Ok(
        crate::tables::trace_builder::Traces::page_configs_from_elf(&parsed)
            .iter()
            .map(page_record)
            .collect(),
    )
}

/// One page's record ([`frame_pages`]).
fn page_record(c: &crate::tables::page::PageConfig) -> crate::lfm::route2_key::FramePage {
    {
        {
            let init = c.init_values.as_deref().unwrap_or(&[]);
            let mut h = blake3::Hasher::new();
            h.update(b"lambda-vm/route2-fixed-key/page/v1\0");
            h.update(&c.page_base.to_le_bytes());
            h.update(&[u8::from(c.is_private_input)]);
            h.update(&(init.len() as u64).to_le_bytes());
            h.update(init);
            crate::lfm::route2_key::FramePage {
                base: c.page_base,
                private: c.is_private_input,
                nonzero: init.iter().filter(|&&b| b != 0).count() as u32,
                config: *h.finalize().as_bytes(),
            }
        }
    }
}

/// The lead's condition (1) on piece 7 v2: every page of S0's prepared stack is the ELF's own page,
/// its record equal to the record of the page the ELF's bytes give at that base
/// (`Traces::page_configs_from_elf`), never a prover artifact's.
fn check_stack_pages_from_elf(
    elf: &[u8],
    frame_pages: &[crate::lfm::route2_key::FramePage],
    stack_pages: &[(u64, bool)],
) -> Result<(), String> {
    let parsed = executor::elf::Elf::load(elf).map_err(|e| format!("the key build: ELF: {e}"))?;
    let from_elf = crate::tables::trace_builder::Traces::page_configs_from_elf(&parsed);
    for &(base, private) in stack_pages {
        let mine = frame_pages
            .iter()
            .find(|p| p.base == base)
            .ok_or_else(|| format!("the key build: stack page {base:#x} is not in S0's frame"))?;
        let elf_page = from_elf
            .iter()
            .find(|c| c.page_base == base)
            .ok_or_else(|| format!("the key build: stack page {base:#x} is not an ELF page"))?;
        if private || mine.private || page_record(elf_page) != *mine {
            return Err(format!(
                "the key build: stack page {base:#x}'s record is not the ELF's own page"
            ));
        }
    }
    Ok(())
}

/// The verifier's proof options as the entry records them.
pub(crate) fn options_text(format: &crate::block_whir::BlockFormat) -> Vec<u8> {
    format!(
        "{:?}",
        crate::lfm::proof::block_base_options_under(&format.zf)
    )
    .into_bytes()
}

/// Everything the entry derives from (ELF, S0): the frame's records and the fixed chain.
struct Derived {
    kinds: Vec<KindRecord>,
    tuple: [u8; 6],
    profile: crate::lfm::route2_routing::R2Profile,
    frame: crate::lfm::route2_key::ElfFrame,
    elf_digest: multilinear::whir_commit::Commitment,
    inputs: [u8; 32],
    stack_v2: [u8; 32],
    roots: Vec<multilinear::whir_commit::Commitment>,
    carried: Vec<u32>,
    chain: crate::lfm::levels::FixedChain,
}

fn derive(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    s0: &crate::block_whir::OwnedBlockStatement,
    expected: Option<crate::lfm::last_level::ProofCompression>,
    ceiling: bool,
    derive_chain: impl FnOnce() -> Result<crate::lfm::levels::FixedChain, String>,
) -> Result<Derived, String> {
    if ceiling && (!super::route2_fixed::INTEGRATED_FIXED_SUITE || s0.split.is_some()) {
        return Err("a ceiling entry requires a solo shape in a supported fixed-key suite".into());
    }
    crate::lfm::levels_file::fixed_statement_capped(s0)?;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let frame = crate::block_whir::block_frame(s0.view(), elf, &opts, format)
        .map_err(|e| format!("the key build: S0's frame: {e:?}"))?;
    let s0_kinds = kind_records(&frame)?;
    check_always_present(&s0_kinds)?;
    let kinds = canonical_kind_records(elf, &frame.decoded, format)?;
    check_walk_kinds_not_local(&kinds)?;
    check_s0_records(&kinds, &s0_kinds)?;
    leg_route_grid(elf, &frame, format, GridMutation::Honest)?;
    let pair = crate::lfm::route2_routing::statement_pair(&s0.view());
    let profile = admit_both_for(&frame, &kinds, BothMutation::Honest, pair)?.profile;
    let classes = slot_plan::slot_schedule(&frame)?.classes;
    let tuple = crate::lfm::route2_descriptor::tuple_of(&classes)?;
    let digests = crate::lfm::route2_key::statement_inputs_digests(&frame, &s0.groups, format)?;
    let [(_, inputs)] = digests[..] else {
        return Err(format!(
            "the key build: {} prepared stacks, route 2 takes one",
            digests.len()
        ));
    };
    let v2 = crate::lfm::route2_key::statement_stacks_v2(&frame, &s0.groups, format)?;
    let [(_, stack_v2, ref stack_pages)] = v2[..] else {
        return Err("the key build: the v2 stacks are not one".into());
    };
    let pages = elf_frame_pages(elf)?;
    check_stack_pages_from_elf(elf, &frame_pages(&frame), stack_pages)?;
    let chain = if ceiling {
        crate::lfm::whir_block::with_ceiling(derive_chain)
    } else {
        derive_chain()
    }?;
    if let Some(compression) = expected
        && chain.compression != compression
    {
        return Err(format!(
            "the key build: S0's fixed chain ends in compression {}, not {} (the c5w3 selector)",
            chain.compression, compression
        ));
    }
    // Review R-160-OVERFLOW L2: the entry's profile (the admission's) is its program's (the
    // leaf's own selection): two computations of one rule, compared so a disagreement is a named
    // refusal here, not an entry under which every proof fails its digest compare.
    if chain.plan.r2_profile() != profile {
        return Err(format!(
            "the key build: S0's admitted profile {profile:?} is not its fixed program's {:?}",
            chain.plan.r2_profile()
        ));
    }
    let prepared = chain.plan.prepared();
    let [stack] = prepared else {
        return Err("the key build: the plan's prepared stacks are not one".into());
    };
    let mut carried = vec![0u32; frame.sizes.len()];
    carried[stack.group] = stack.roots.len() as u32;
    let decode = kinds
        .iter()
        .find(|k| k.kind == "DECODE")
        .ok_or("the key build: no DECODE kind")?;
    Ok(Derived {
        frame: crate::lfm::route2_key::ElfFrame {
            decode_log: frame.decoded.num_vars() as u8,
            decode_prep: decode.prep,
            pages,
        },
        elf_digest: *frame.decoded.elf_digest(),
        kinds,
        tuple,
        profile,
        inputs,
        stack_v2,
        roots: stack.roots.clone(),
        carried,
        chain,
    })
}

/// ★ Piece 6 (b): the fixed-key entry of S0's tuple, built by the verifier's own derivation from
/// (ELF, S0): S0 admitted through both front ends, the fixed chain to the wrap, every record of the
/// entry from them. The last-level section is S0's statement (the lead's ruling: the loader
/// re-derives the chain, no column is stored). `block` and `builder` are provenance only.
#[cfg(test)]
pub(crate) fn build_entry(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    s0: &crate::block_whir::OwnedBlockStatement,
    compression: crate::lfm::last_level::ProofCompression,
    block: u64,
    builder: &[u8],
) -> Result<
    (
        crate::lfm::route2_key::FixedKeyEntry,
        crate::lfm::levels::FixedChain,
    ),
    String,
> {
    build_entry_for(
        elf,
        format,
        s0,
        compression,
        Some(compression),
        false,
        false,
        block,
        builder,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_entry_for(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    s0: &crate::block_whir::OwnedBlockStatement,
    requested: crate::lfm::last_level::ProofCompression,
    expected: Option<crate::lfm::last_level::ProofCompression>,
    committed: bool,
    ceiling: bool,
    block: u64,
    builder: &[u8],
) -> Result<
    (
        crate::lfm::route2_key::FixedKeyEntry,
        crate::lfm::levels::FixedChain,
    ),
    String,
> {
    build_entry_with_chain(
        elf,
        format,
        s0,
        expected,
        committed,
        ceiling,
        &[],
        block,
        builder,
        || {
            crate::lfm::levels::fixed_chain_with_final(
                elf,
                format,
                s0.view(),
                requested.requested(),
                committed,
            )
        },
    )
}

pub(super) fn build_giant_entry(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    s0: &crate::block_whir::OwnedBlockStatement,
    compression: crate::lfm::last_level::ProofCompression,
    leaf_cuts: &[usize],
    block: u64,
) -> Result<crate::lfm::route2_key::FixedKeyEntry, String> {
    super::whir_block::validate_fixed_leaf_cuts(leaf_cuts, s0.groups.len())?;
    let (entry, _) = build_entry_with_chain(
        elf,
        format,
        s0,
        Some(compression),
        true,
        false,
        leaf_cuts,
        block,
        b"cli fixed-key --leaf-cuts",
        || derive_giant_entry_chain(elf, format, s0.view(), leaf_cuts, compression),
    )?;
    Ok(entry)
}

/// Design A7 (PoC): the two-leaf entry of S0's tuple (version 21): the place cuts and the chain
/// from [`crate::lfm::levels::twoleaf::derive`], the evaluated final.
pub(super) fn build_twoleaf_entry(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    s0: &crate::block_whir::OwnedBlockStatement,
    compression: crate::lfm::last_level::ProofCompression,
    block: u64,
) -> Result<crate::lfm::route2_key::FixedKeyEntry, String> {
    let cuts = std::cell::RefCell::new(Vec::new());
    let (mut entry, _) = build_entry_with_chain(
        elf,
        format,
        s0,
        Some(compression),
        false,
        false,
        &[],
        block,
        b"cli fixed-key two-leaf",
        || {
            let (chain, made) = crate::lfm::levels::twoleaf::derive(
                elf,
                format,
                s0.view(),
                compression.requested(),
            )?;
            *cuts.borrow_mut() = made;
            Ok(chain)
        },
    )?;
    entry.leaf_cuts = cuts.into_inner();
    super::whir_block::validate_fixed_leaf_cuts(&entry.leaf_cuts, s0.groups.len())?;
    Ok(entry)
}

fn derive_giant_entry_chain(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    leaf_cuts: &[usize],
    compression: crate::lfm::last_level::ProofCompression,
) -> Result<crate::lfm::levels::FixedChain, String> {
    use crate::lfm::{last_level::ProofCompression, levels::giant_leaf};
    giant_leaf::derive(
        elf,
        format,
        statement,
        leaf_cuts,
        compression.requested(),
        compression == ProofCompression::Five,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_entry_with_chain(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    s0: &crate::block_whir::OwnedBlockStatement,
    expected: Option<crate::lfm::last_level::ProofCompression>,
    committed: bool,
    ceiling: bool,
    leaf_cuts: &[usize],
    block: u64,
    builder: &[u8],
    derive_chain: impl FnOnce() -> Result<crate::lfm::levels::FixedChain, String>,
) -> Result<
    (
        crate::lfm::route2_key::FixedKeyEntry,
        crate::lfm::levels::FixedChain,
    ),
    String,
> {
    use crate::lfm::route2_key::{FixedKeyEntry, LevelRecord, Provenance, format_words};
    let d = derive(elf, format, s0, expected, ceiling, derive_chain)?;
    let (format_tag, format_full) = format_words(format);
    let levels: Vec<LevelRecord> = d
        .chain
        .levels
        .iter()
        .map(|(id, roots)| LevelRecord {
            id: *id,
            roots: roots.clone(),
        })
        .collect();
    let entry = FixedKeyEntry {
        format_tag,
        format_full,
        options: options_text(format),
        elf_digest: d.elf_digest,
        compression: d.chain.compression,
        tuple: d.tuple,
        profile: d.profile,
        ceiling,
        leaf_cuts: leaf_cuts.to_vec(),
        frame: d.frame,
        kinds: d.kinds,
        level_count: u8::try_from(levels.len()).map_err(|_| "too many levels")?,
        inputs_digest: d.inputs,
        stack_v2: d.stack_v2,
        prepared_roots: d.roots,
        carried_roots: d.carried,
        provenance: Provenance {
            s0_id: *d.chain.plan.id(),
            block,
            builder: builder.to_vec(),
            level1_program: levels[0].id,
            levels,
        },
        last_id: d.chain.last.program_id,
        last_level: crate::lfm::levels_file::statement_bytes(s0)?,
        // Lane 125: the level below the last, so a verifier builds the last level from it alone.
        prev_shape: if !committed {
            d.chain.prev.as_ref().map(|p| {
                crate::lfm::route2_key::PrevShape::of(
                    p,
                    d.chain.plan.top_layout().total(),
                    d.chain.plan.cap_mux(),
                )
            })
        } else {
            None
        },
        last_shape: committed.then(|| crate::lfm::route2_key::LastShape::of(&d.chain.last)),
        chain_code: crate::lfm::route2_key::chain_code(),
    };
    Ok((entry, d.chain))
}

/// ★ Piece 6 (b): load an entry file. The file's checks ([`FixedKeyEntry::load`]: format, full
/// format, options, ELF, compression, kinds digest), then the RE-DERIVATION from (ELF, S0): every
/// derived record must equal the stored one, and the re-derived last level's identity the recorded
/// `last_id` ([`FixedKeyEntry::check_last_identity`]). Returns the entry and the re-derived last
/// level's artifacts (the verifier holds them).
pub(crate) fn load_entry(
    bytes: &[u8],
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    compression: crate::lfm::last_level::ProofCompression,
) -> Result<
    (
        crate::lfm::route2_key::FixedKeyEntry,
        crate::lfm::wlfm::WlfmArtifacts,
    ),
    String,
> {
    use crate::lfm::route2_key::FixedKeyEntry;
    // The cheap refusals first (final reviews L4 / L2): the parse, the format, the options, the
    // ELF digest (Keccak of the ELF's bytes, the digest the frame derives) and the compression,
    // before the 20-31 s derivation.
    let elf_digest = crate::statement::elf_digest(elf);
    let e = FixedKeyEntry::load(
        bytes,
        format,
        &options_text(format),
        &elf_digest,
        compression,
    )?;
    let s0 = crate::lfm::levels_file::statement_from_bytes(&e.last_level)?;
    // Request c5 when auditing c5w3 so the selector makes the same decision as enrollment.
    let d = derive(elf, format, &s0, Some(compression), e.ceiling, || {
        use crate::lfm::levels;
        if e.leaf_cuts.is_empty() {
            levels::fixed_chain_with_final(
                elf,
                format,
                s0.view(),
                compression.requested(),
                e.committed_final(),
            )
        } else if !e.committed_final() {
            // Design A7: the two-leaf chain; its place cuts are the rule's, never the entry's.
            let (chain, cuts) =
                levels::twoleaf::derive(elf, format, s0.view(), compression.requested())?;
            if cuts != e.leaf_cuts {
                return Err(format!(
                    "the entry's leaf cuts {:?} are not the place rule's {cuts:?} (KEY MISMATCH)",
                    e.leaf_cuts
                ));
            }
            Ok(chain)
        } else {
            derive_giant_entry_chain(elf, format, s0.view(), &e.leaf_cuts, compression)
        }
    })?;
    let named =
        |what: &str| format!("the entry's {what} is not its re-derivation's (KEY MISMATCH)");
    if d.elf_digest != elf_digest {
        return Err(named("ELF digest"));
    }
    if e.kinds != d.kinds {
        return Err(named("kinds"));
    }
    if e.tuple != d.tuple || e.frame != d.frame {
        return Err(named("tuple or ELF frame"));
    }
    if e.profile != d.profile {
        return Err(named("profile"));
    }
    if e.inputs_digest != d.inputs
        || e.stack_v2 != d.stack_v2
        || e.prepared_roots != d.roots
        || e.carried_roots != d.carried
    {
        return Err(named("prepared stack"));
    }
    let levels: Vec<_> = e
        .provenance
        .levels
        .iter()
        .map(|l| (l.id, l.roots.clone()))
        .collect();
    if levels != d.chain.levels || e.provenance.s0_id != *d.chain.plan.id() {
        return Err(named("provenance levels"));
    }
    if d.chain.levels.first().map(|l| l.0) != Some(e.provenance.level1_program) {
        return Err(named("level-1 identity"));
    }
    e.check_last_identity(&d.chain.last.program_id)?;
    // Lane 125: the audit of the stated level below the last: the last level the keyed load builds
    // from it must be the re-derived one, columns included.
    // Review F4: the stated level itself, field by field, is the derivation's (not only its outcome).
    if !e.committed_final() {
        let want = d.chain.prev.as_ref().map(|p| {
            crate::lfm::route2_key::PrevShape::of(
                p,
                d.chain.plan.top_layout().total(),
                d.chain.plan.cap_mux(),
            )
        });
        if e.prev_shape != want {
            return Err(named("stated level below the last"));
        }
    }
    if let Some(keyed) = keyed_last(&e, compression)? {
        same_last(&keyed, &d.chain.last).map_err(|w| named(&format!("last-level {w}")))?;
    }
    Ok((e, d.chain.last))
}

/// Lane 125 (review R-160-FV-FINAL, Fable L2): the entry's ELF-derived records are the ELF's:
/// the frame's pages ([`elf_frame_pages`]), DECODE's height and preprocessed count, and every kind
/// record ([`canonical_kind_records`] over the ELF's decoded program). No statement is read.
pub(crate) fn elf_facts_match(
    e: &crate::lfm::route2_key::FixedKeyEntry,
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
) -> Result<(), String> {
    let named = |what: &str| format!("the entry's {what} is not the ELF's (KEY MISMATCH)");
    if e.frame.pages != elf_frame_pages(elf)? {
        return Err(named("page list"));
    }
    let program = executor::elf::Elf::load(elf).map_err(|e| format!("the ELF: {e:?}"))?;
    let decoded = crate::tables::decode::decoded_for_verifier(
        elf,
        &program,
        &crate::block_whir::block_format_tag(format),
    )
    .map_err(|e| format!("the ELF does not decode: {e:?}"))?;
    let kinds = canonical_kind_records(elf, &decoded, format)?;
    if e.kinds != kinds {
        return Err(named("kind records"));
    }
    let decode_prep = kinds
        .iter()
        .find(|k| k.kind == "DECODE")
        .map(|k| k.prep)
        .ok_or("no DECODE kind")?;
    if (e.frame.decode_log, e.frame.decode_prep) != (decoded.num_vars() as u8, decode_prep) {
        return Err(named("DECODE frame"));
    }
    Ok(())
}

/// Lane 125: the last level's artifacts built from the entry's stated level below the last
/// ([`PrevShape::last_artifacts`]); `None` for an entry with none. Their identity must be `last_id`.
pub(crate) fn keyed_last(
    e: &crate::lfm::route2_key::FixedKeyEntry,
    compression: crate::lfm::last_level::ProofCompression,
) -> Result<Option<crate::lfm::wlfm::WlfmArtifacts>, String> {
    if e.prev_shape.is_none() && !e.committed_final() {
        return Ok(None);
    }
    let n = e.provenance.levels.len();
    if n < 2 || usize::from(e.level_count) != n {
        return Err("the entry records no level below its last".into());
    }
    // Review R-160-FV-FINAL (Astra F4): no more levels than the derivation builds.
    if n > crate::lfm::levels::MAX_LEVELS {
        return Err(format!(
            "the entry records {n} levels; the fixed chain has at most {}",
            crate::lfm::levels::MAX_LEVELS
        ));
    }
    if let Some(shape) = &e.last_shape {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::levels::{FIXED_DEPTH3_LEVEL, FIXED_WIDE_LEVEL, LevelStop};
        let last = &e.provenance.levels[n - 1];
        if last.id != e.last_id {
            return Err("the entry's last level record is not its last identity".into());
        }
        let a = shape.artifacts(compression, n, last.roots.clone())?;
        e.check_last_identity(&a.program_id)?;
        let LevelStop::Wrap { polys } = compression.stop() else {
            return Err("a committed final requires wrap compression".into());
        };
        if n < FIXED_DEPTH3_LEVEL
            || !crate::lfm::levels::fits_wrap(&a, compression.last().rate, polys)?
            || (n == FIXED_DEPTH3_LEVEL && !crate::lfm::levels::fixed_depth3_fits(&a)?)
        {
            return Err("the stated committed final does not fit its fixed wrap".into());
        }
        let wide = crate::lfm::levels::fixed_wide_final(
            ProofCompression::Five.stop(),
            ProofCompression::Five.last(),
            crate::lfm::levels::ChainKind::FixedClosingHost,
            n,
            &a,
        )?;
        if (compression == ProofCompression::FiveWide && n != FIXED_WIDE_LEVEL)
            || (compression.requested() == ProofCompression::Five
                && wide.unwrap_or(ProofCompression::Five) != compression)
        {
            return Err("the stated committed final disagrees with the c5w3 selector".into());
        }
        return Ok(Some(a));
    }
    let Some(shape) = &e.prev_shape else {
        return Ok(None);
    };
    let prev = &e.provenance.levels[n - 2];
    // Review R-160-C5W3 F2: the last level is built from the profile the entry's final is selected
    // from (c5w3's: 5), so the c5w3 selector decides here too; its choice must be the entry's.
    let requested = compression.requested();
    let a = shape.last_artifacts(requested, n, &prev.id, prev.roots.clone())?;
    let selected = crate::lfm::levels::chain_compression(requested, &a);
    if selected != compression {
        return Err(format!(
            "the entry's compression {compression} is not the final its stated level selects \
             ({selected})"
        ));
    }
    // Review F7: the keyed load's binding is an evaluated last level, whose identity folds every
    // column value.
    if a.prep != crate::lfm::wlfm::WlfmPrep::Evaluated {
        return Err("the keyed load builds an evaluated last level only".into());
    }
    e.check_last_identity(&a.program_id)?;
    if e.provenance.levels[n - 1].id != e.last_id {
        return Err("the entry's last level record is not its last identity".into());
    }
    Ok(Some(a))
}

/// Lane 125's audit: two last-level artifacts agree on everything a verifier reads, the evaluated
/// columns included.
fn same_last(
    a: &crate::lfm::wlfm::WlfmArtifacts,
    b: &crate::lfm::wlfm::WlfmArtifacts,
) -> Result<(), &'static str> {
    if a.program_id != b.program_id {
        return Err("identity");
    }
    let rounds = |a: &crate::lfm::wlfm::WlfmArtifacts| {
        if a.prep == crate::lfm::wlfm::WlfmPrep::ClosingHost {
            a.shrink.or(a.rounds)
        } else {
            a.rounds
        }
    };
    if (a.rate, a.levers(), rounds(a)) != (b.rate, b.levers(), rounds(b)) || a.config != b.config {
        return Err("format");
    }
    if (
        &a.table_num_vars,
        &a.counts,
        &a.sizes,
        &a.lfm_chunks,
        &a.b3l,
    ) != (
        &b.table_num_vars,
        &b.counts,
        &b.sizes,
        &b.lfm_chunks,
        &b.b3l,
    ) {
        return Err("shape");
    }
    if a.stacks.len() != b.stacks.len()
        || a.stacks.iter().zip(&b.stacks).any(|(x, y)| {
            x.group != y.group
                || x.tables != y.tables
                || x.roots != y.roots
                || format!("{:?}", x.layout) != format!("{:?}", y.layout)
                || x.domain.log_size() != y.domain.log_size()
        })
    {
        return Err("closing stack");
    }
    if a.evaluated.len() != b.evaluated.len()
        || a.evaluated.iter().zip(&b.evaluated).any(|(x, y)| {
            x.len() != y.len() || x.iter().zip(y).any(|(p, q)| p.evals() != q.evals())
        })
    {
        return Err("evaluated columns");
    }
    Ok(())
}

/// ★ Lane 125: load an entry WITHOUT the chain's derivation: the file's checks
/// ([`FixedKeyEntry::load`]: format, full format, options, ELF digest, compression, kinds digest),
/// then the last level built from the entry's stated level below it and that level's recorded roots
/// ([`keyed_last`]), whose identity must be the recorded one. Every other field (the kinds, the
/// frame, the tuple, the prepared roots, the level records) is a key constant, trusted like the
/// verifier binary; `--check-key` ([`load_entry`]) re-derives them all and compares. An entry with
/// no stated level is refused here: it needs the derivation.
pub(crate) fn load_entry_keyed(
    bytes: &[u8],
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    compression: crate::lfm::last_level::ProofCompression,
) -> Result<
    (
        crate::lfm::route2_key::FixedKeyEntry,
        crate::lfm::wlfm::WlfmArtifacts,
    ),
    String,
> {
    use crate::lfm::route2_key::FixedKeyEntry;
    let elf_digest = crate::statement::elf_digest(elf);
    let e = FixedKeyEntry::load(
        bytes,
        format,
        &options_text(format),
        &elf_digest,
        compression,
    )?;
    // Review R-160-FV-FINAL (Fable L2): what the ELF alone gives is compared, not read: its pages,
    // DECODE's height and preprocessed count, and the format's kind records.
    elf_facts_match(&e, elf, format)?;
    let a = keyed_last(&e, compression)?
        .ok_or("the entry states no level below its last: its load needs the derivation")?;
    Ok((e, a))
}

/// The preprocessed kinds that may be absent from S0 and whose route and leg read the AIR alone
/// (audit pin N4-8 (ii)): the key build checks their leg against their route on the canonical AIR.
/// With [`ALWAYS_PRESENT_KINDS`] they cover every preprocessed kind of the format (a statement may
/// hold a kind S0 lacks since key version 3; the test `lane34_every_preprocessed_kind_is_checked`).
pub(crate) const GRID_KINDS: [&str; 5] = [
    "BITWISE",
    "JUMPDEST_STEP",
    "KECCAK_RC",
    "SHA256_K",
    "LOCAL_BYTES",
];

/// A test-only deviation of [`leg_route_grid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum GridMutation {
    Honest,
    /// Each kind's route taken from the NEXT grid kind's AIR.
    RotateRoutes,
}

/// ★ N4-8 (ii), the key build's leg-route check for the preprocessed kinds S0 may lack (a
/// statement may hold them under S0's key since key version 3): for each of
/// [`GRID_KINDS`], its canonical AIR (`whir_block::canonical_kind_airs`), the data-form leg the
/// fixed program emits for it (`whir_block::kind_fixed_leg`) and the route today's leaf would take
/// for a table with that AIR (`whir_block::route_for_air`) must agree
/// (`whir_block::r2_leg_checks_route`); the leg's fixed height must be the kind's capacity (the
/// only height its slot admits) and the route's columns that tall. The heights collapse: every grid
/// kind is fixed at its capacity. Returns one line per kind.
pub(crate) fn leg_route_grid(
    elf: &[u8],
    frame: &BlockFrame,
    format: &crate::block_whir::BlockFormat,
    mutation: GridMutation,
) -> Result<Vec<String>, String> {
    use crate::lfm::route2_phase_c::SlotLeg;
    use crate::lfm::whir_block::{
        Route, kind_fixed_leg, kind_leg, r2_leg_checks_route, route_for_air,
    };
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let kinds =
        crate::lfm::whir_block::canonical_kind_airs(elf.into(), &frame.decoded, &opts, format)?;
    let mut out = Vec::new();
    let grid: Vec<_> = GRID_KINDS
        .into_iter()
        .filter(|&kind| kind != "LOCAL_BYTES" || format.local_lookups())
        .collect();
    for (i, kind) in grid.iter().enumerate() {
        let canon = kinds.get(kind)?;
        let route_kind = match mutation {
            GridMutation::Honest => kind,
            GridMutation::RotateRoutes => &grid[(i + 1) % grid.len()],
        };
        let route_air = kinds.get(route_kind)?;
        let npre = canon.num_precomputed_columns();
        let leg = kind_fixed_leg(kind_leg(kind, npre)?, kind, || Ok(kinds.clone()))?;
        let route = route_for_air(route_air, 0)?;
        if !r2_leg_checks_route(&leg, &route, npre, 0) {
            return Err(format!("N4-8: {kind}'s leg does not check its route"));
        }
        let SlotLeg::Fixed { vars, .. } = &leg else {
            return Err(format!("N4-8: {kind}'s leg is not a fixed one"));
        };
        let cap = crate::lfm::route2_phase_c::kind_capacity(kind)
            .ok_or_else(|| format!("N4-8: {kind} has no capacity"))?;
        if *vars != cap {
            return Err(format!(
                "N4-8: {kind}'s leg is fixed at 2^{vars}, its capacity 2^{cap}"
            ));
        }
        if let Route::ConstMle(cols) = &route
            && cols.iter().any(|c| c.len() != 1 << vars)
        {
            return Err(format!(
                "N4-8: {kind}'s route columns are not 2^{vars} rows"
            ));
        }
        out.push(format!(
            "{kind}: {npre} preprocessed, fixed at 2^{vars}, leg == route"
        ));
    }
    Ok(out)
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;

    /// KEY_VERSION 4, review M2: the key build refuses a walk kind with a local interaction by name
    /// (W runs no local argue) and accepts the same records with none.
    #[test]
    fn the_key_build_refuses_a_walk_kind_with_a_local_sender() {
        let rec = |kind: &str, local_m: usize| KindRecord {
            kind: kind.to_string(),
            tmpl: crate::lfm::route2_admit::KindTemplate {
                width: 10,
                local_m,
                global_m: 2,
                degree: 2,
                shifted: false,
            },
            receives_local: false,
            prep: 0,
        };
        let honest = vec![rec("KECCAK_RND", 3), rec("MEMW_W", 0), rec("SHIFT", 0)];
        check_walk_kinds_not_local(&honest).expect("no walk kind is local");
        let mut bad = honest;
        bad[2] = rec("SHIFT", 1);
        let e = check_walk_kinds_not_local(&bad).expect_err("a local walk kind");
        assert!(
            e.contains("walk kind SHIFT has 1 local interactions"),
            "{e}"
        );
    }

    /// KEY_VERSION 4, review M2: on the canonical records of the format (the ones every key is
    /// built from), no walk kind has a local interaction. Needs `CENSUS_ELF` and `CENSUS_FILES`
    /// (any one statement, for the decoded program).
    #[test]
    #[ignore = "needs CENSUS_ELF + CENSUS_FILES"]
    fn no_walk_kind_sends_on_a_local_bus() {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let files = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
        let path = files.split(':').next().expect("a file");
        let bytes = std::fs::read(path).expect("proof");
        let st = crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
            .or_else(|_| {
                crate::lfm::levels_file::BlockLevelsFile::from_range_published(&bytes, None)
            })
            .expect("decode")
            .1
            .statement;
        let decoded = crate::block_whir::block_frame(st.view(), &elf, &opts, &format)
            .expect("frame")
            .decoded;
        let kinds = canonical_kind_records(&elf, &decoded, &format).expect("records");
        let walk: Vec<_> = kinds
            .iter()
            .filter(|k| slot_plan::WALK_KINDS.contains(&k.kind.as_str()))
            .map(|k| (k.kind.clone(), k.tmpl.local_m))
            .collect();
        println!("R2WLOCAL walk kinds {walk:?}");
        assert_eq!(walk.len(), slot_plan::WALK_KINDS.len());
        check_walk_kinds_not_local(&kinds).expect("no walk kind is local");
    }

    fn fixture() -> BlockFrame {
        let (elf, st) = crate::lfm::whir_block::words_tests::default_level_1_fixture_statement();
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame")
    }

    /// Piece 6, the two front ends on the laptop fixture (its hand-built groups are no slot
    /// classes, so both front ends refuse it at rule 3; a governed S0 is the box census test
    /// below): the kind records are sorted and unique and give front end K front end F's kinds,
    /// templates and verdict; [`admit_both`] refuses the fixture by rule 3. A key with one kind's
    /// width changed is refused (K's width check); one with one kind's degree changed is refused by
    /// the compare. The mutant: skip the compare and the changed degree passes it, so the compare is
    /// what refuses it.
    #[test]
    fn the_key_build_compares_both_front_ends_and_refuses_a_wrong_template() {
        let frame = fixture();
        let kinds = kind_records(&frame).expect("kind records");
        assert!(kinds.windows(2).all(|w| w[0].kind < w[1].kind));
        println!("R2KEY fixture kinds {}", kinds.len());
        let verdict = compare_front_ends(&frame, &kinds, BothMutation::Honest).expect("F == K");
        assert_eq!(verdict.as_ref().err().map(|e| e.0), Some(3), "{verdict:?}");
        let e = admit_both(&frame, &kinds, BothMutation::Honest).unwrap_err();
        assert!(e.contains("rule 3"), "{e}");

        let refs = frame.airs.air_refs();
        let name = slot_plan::kind_of(refs[frame.order[0]].name());
        let i = kinds.iter().position(|k| k.kind == name).unwrap();
        let mut wide = kinds.clone();
        wide[i].tmpl.width += 1;
        assert!(
            compare_front_ends(&frame, &wide, BothMutation::Honest).is_err(),
            "width"
        );
        let mut steep = kinds.clone();
        steep[i].tmpl.degree += 1;
        let e = compare_front_ends(&frame, &steep, BothMutation::Honest).unwrap_err();
        assert!(e.contains("front end K"), "{e}");
        let r = compare_front_ends(&frame, &steep, BothMutation::SkipCompare);
        assert!(
            r.is_ok(),
            "only the compare refuses the wrong degree: {:?}",
            r.err()
        );
    }

    /// N4-8 (iii): the fixture's kinds hold the always-present list; a list without REGISTER is
    /// refused by name.
    #[test]
    fn the_key_build_requires_the_always_present_kinds() {
        let frame = fixture();
        let mut short = kind_records(&frame).expect("kind records");
        short.retain(|k| k.kind != "LOCAL_BYTES");
        check_always_present(&short).expect("S0 can omit LOCAL_BYTES");
        short.retain(|k| k.kind != "REGISTER");
        let e = check_always_present(&short).unwrap_err();
        assert!(e.contains("REGISTER"), "{e}");
    }

    /// The entry's page list is the ELF's own pages: every base of it is an ELF page, and a frame
    /// page that is not the ELF's (a runtime zero page of the statement) is not in it. Non-vacuous:
    /// the fixture's frame holds such a page.
    #[test]
    fn the_entry_page_list_holds_the_elf_pages_only() {
        let (elf, _) = crate::lfm::whir_block::words_tests::default_level_1_fixture_statement();
        let frame = fixture();
        let elf_pages = elf_frame_pages(elf).expect("ELF pages");
        let all = frame_pages(&frame);
        let runtime: Vec<_> = all
            .iter()
            .filter(|p| !elf_pages.iter().any(|e| e.base == p.base))
            .collect();
        println!(
            "R2KEY pages: ELF {}, frame {}, frame-only {}",
            elf_pages.len(),
            all.len(),
            runtime.len()
        );
        assert!(
            !runtime.is_empty(),
            "the fixture's frame holds a non-ELF page"
        );
        for p in &runtime {
            assert!(!elf_pages.iter().any(|e| e.base == p.base));
        }
        // Every ELF page the frame holds has the same record in both lists.
        for e in &elf_pages {
            if let Some(f) = all.iter().find(|p| p.base == e.base) {
                assert_eq!(f, e, "page {:#x}", e.base);
            }
        }
    }

    /// N4-8 (ii): the grid kinds' legs check their routes on the fixture ELF's canonical AIRs; the
    /// mutant (each route from another kind's AIR) is refused.
    #[test]
    fn the_grid_kinds_legs_check_their_routes() {
        let (elf, _) = crate::lfm::whir_block::words_tests::default_level_1_fixture_statement();
        let frame = fixture();
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let lines = leg_route_grid(elf, &frame, &format, GridMutation::Honest).expect("grid");
        for l in &lines {
            println!("R2KEY grid {l}");
        }
        assert_eq!(lines.len(), GRID_KINDS.len());
        assert!(lines.iter().any(|line| line.starts_with("LOCAL_BYTES:")));
        let e = leg_route_grid(elf, &frame, &format, GridMutation::RotateRoutes).unwrap_err();
        assert!(e.contains("N4-8"), "{e}");
    }

    /// Piece 6 (a): the key build's deriver is in the route-2 leaf mode by its argument alone (the
    /// verifier's stays in Ladders), and the fixed chain of a statement route 2 does not govern (the
    /// level-1 fixture: its groups are no slot classes) is refused by name.
    #[test]
    fn the_fixed_chain_derivation_takes_its_mode_by_argument_and_refuses_an_ungoverned_statement() {
        use crate::lfm::verifier_key::KeyMode;
        use crate::lfm::whir_block::{PreparedRootsFrom, R2GovMode};
        assert_eq!(
            R2GovMode::of_deriver(&PreparedRootsFrom::KeyBuild),
            R2GovMode::Route2Leaf
        );
        assert_eq!(
            R2GovMode::of_deriver(&PreparedRootsFrom::Verifier(KeyMode::Host)),
            R2GovMode::Ladders
        );
        let (elf, st) = crate::lfm::whir_block::words_tests::default_level_1_fixture_statement();
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let r = crate::lfm::levels::fixed_chain(
            elf,
            &format,
            st.view(),
            crate::lfm::last_level::ProofCompression::Four,
        );
        let e = r.err().expect("an ungoverned statement has no fixed chain");
        assert!(e.contains("does not govern"), "{e}");
    }

    /// Piece 6 (b) on the named blocks (box CPU): per block, the entry built twice is
    /// byte-identical; two loads (read + re-derivation) give one `last_id`, the entry's; the level
    /// count is printed; refusals: the entry with its compression byte moved to another profile
    /// (one lever: the re-derived last level differs) and the entry with one provenance level id
    /// changed. Prints the build and load seconds and the entry's bytes.
    #[test]
    #[ignore = "needs CENSUS_ELF and NAMED_FILES (real statements); box CPU"]
    fn the_fixed_key_entry_builds_twice_identically_and_loads_by_rederivation() {
        use crate::lfm::last_level::ProofCompression;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let files = std::env::var("NAMED_FILES").expect("NAMED_FILES");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let c = ProofCompression::Four;
        for path in files.split(':') {
            let bytes = std::fs::read(path).expect("proof");
            let (_, file) = crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
                .expect("a block proof");
            let s0 = file.statement;
            let t = std::time::Instant::now();
            let (entry, _) = build_entry(&elf, &format, &s0, c, 0, b"lane32").expect("build");
            let build = t.elapsed().as_secs_f64();
            let written = entry.to_bytes();
            let (again, _) = build_entry(&elf, &format, &s0, c, 0, b"lane32").expect("build 2");
            assert_eq!(
                again.to_bytes(),
                written,
                "{path}: two builds byte-identical"
            );
            let mut ids = Vec::new();
            let mut loads = Vec::new();
            for _ in 0..2 {
                let t = std::time::Instant::now();
                let (e, last) = load_entry(&written, &elf, &format, c).expect("load");
                loads.push(t.elapsed().as_secs_f64());
                assert_eq!(last.program_id, e.last_id);
                ids.push(last.program_id);
            }
            assert_eq!(ids[0], ids[1], "{path}: two loads, one last_id");
            // One lever: the compression byte moved to profile 3 (the header and the verifier
            // agree on 3; the re-derived last level is another).
            let mut moved = entry.clone();
            moved.compression = ProofCompression::Three;
            let e = load_entry(&moved.to_bytes(), &elf, &format, ProofCompression::Three)
                .expect_err("another profile's chain is not the entry's");
            assert!(e.contains("KEY MISMATCH"), "{path}: {e}");
            // Condition (1): a key with one page's config record changed is refused at load.
            let mut page = entry.clone();
            page.frame.pages[0].config[0] ^= 1;
            let e = load_entry(&page.to_bytes(), &elf, &format, c).expect_err("forged page");
            assert!(e.contains("KEY MISMATCH"), "{path}: {e}");
            let mut forged = entry.clone();
            forged.provenance.levels[1].id[0] ^= 1;
            let e = load_entry(&forged.to_bytes(), &elf, &format, c).expect_err("forged level");
            assert!(e.contains("KEY MISMATCH"), "{path}: {e}");
            println!(
                "R2KEYB {path} levels {} entry {} B | build {build:.2} s | load {:.2} s, {:.2} s | last_id equal",
                entry.level_count,
                written.len(),
                loads[0],
                loads[1]
            );
        }
    }

    /// The end-to-end inputs (box CPU): for each fixed-chain file of `FIXED_FILES` (version 6), the
    /// entry of its own statement at compression `ENTRY_C` (3 or 4; 4 when unset), written to
    /// `ENTRY_OUT_DIR/<block>.entry` (`<block>` the file name before `.fixed.bin`). Prints the bytes
    /// and the build seconds.
    #[test]
    #[ignore = "needs CENSUS_ELF, FIXED_FILES and ENTRY_OUT_DIR (ENTRY_C optional); box CPU"]
    fn write_the_fixed_key_entries_of_fixed_files() {
        use crate::lfm::last_level::ProofCompression;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let files = std::env::var("FIXED_FILES").expect("FIXED_FILES");
        let out = std::path::PathBuf::from(std::env::var("ENTRY_OUT_DIR").expect("ENTRY_OUT_DIR"));
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let code = std::env::var("ENTRY_C").map_or(4, |v| v.parse::<u8>().expect("ENTRY_C"));
        let c = ProofCompression::from_compression_code(code).expect("ENTRY_C is 3 or 4");
        for path in files.split(':') {
            let bytes = std::fs::read(path).expect("fixed file");
            let (_, file) =
                crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(c))
                    .expect("a version-6 file");
            let name = std::path::Path::new(path)
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".fixed.bin"))
                .expect("<block>.fixed.bin");
            let block: u64 = name.parse().unwrap_or(0);
            let t = std::time::Instant::now();
            let (entry, _) =
                build_entry(&elf, &format, &file.statement, c, block, b"lane32").expect("build");
            let secs = t.elapsed().as_secs_f64();
            let written = entry.to_bytes();
            std::fs::write(out.join(format!("{name}.entry")), &written).expect("write entry");
            println!(
                "R2KEYW {name} entry {} B levels {} build {secs:.2} s last_id {}",
                written.len(),
                entry.level_count,
                blake3::Hash::from_bytes(entry.last_id).to_hex()
            );
        }
    }

    /// Piece 6 on real statements (box CPU): every census statement admitted through both front
    /// ends with equal results, its kind records consistent across the census.
    #[test]
    #[ignore = "needs CENSUS_ELF and CENSUS_DIR (real statements)"]
    fn the_key_build_admits_census_statements_through_both_front_ends() {
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let dir = std::env::var("CENSUS_DIR").expect("CENSUS_DIR");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .expect("dir")
            .map(|e| e.expect("entry").path())
            .collect();
        files.sort();
        let (mut admitted, mut refused) = (0usize, Vec::new());
        let mut worst_inputs = 0f64;
        let mut worst_v2 = 0f64;
        let mut present: Vec<(String, Vec<String>, bool)> = Vec::new();
        let elf_pages = elf_frame_pages(&elf).expect("ELF pages");
        let mut selections = Vec::new();
        let mut all: Option<Vec<KindRecord>> = None;
        for path in &files {
            let bytes = std::fs::read(path).expect("proof");
            let Ok((_, file)) =
                crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
            else {
                println!("R2KEY skip {}", path.display());
                continue;
            };
            let frame = crate::block_whir::block_frame(
                file.statement.view(),
                elf.as_slice(),
                &opts,
                &format,
            )
            .expect("frame");
            let kinds = kind_records(&frame).expect("kind records");
            if let Some(a) = &all {
                for k in &kinds {
                    if let Some(o) = a.iter().find(|o| o.kind == k.kind) {
                        assert_eq!(
                            o,
                            k,
                            "{}: kind {} differs across statements",
                            path.display(),
                            k.kind
                        );
                    }
                }
            }
            all = Some(kinds.clone());
            present.push((
                path.display().to_string(),
                kinds
                    .iter()
                    .filter(|k| k.prep > 0)
                    .map(|k| k.kind.clone())
                    .collect::<Vec<_>>(),
                check_always_present(&kinds).is_ok(),
            ));
            let t = std::time::Instant::now();
            match admit_both(&frame, &kinds, BothMutation::Honest) {
                Ok(_) => admitted += 1,
                Err(e) => refused.push(format!("{}: {e}", path.display())),
            }
            let both = t.elapsed().as_secs_f64() * 1e3;
            // Piece 7's per-statement cost: the prepared stack's inputs digest (median of 21).
            let groups = file.statement.view().groups.to_vec();
            let mut laps = Vec::with_capacity(21);
            let mut stacks = 0;
            for _ in 0..21 {
                let t = std::time::Instant::now();
                let d = crate::lfm::route2_key::statement_inputs_digests(&frame, &groups, &format)
                    .expect("inputs digests");
                laps.push(t.elapsed().as_secs_f64() * 1e3);
                stacks = d.len();
            }
            laps.sort_by(f64::total_cmp);
            let inputs = laps[10];
            worst_inputs = worst_inputs.max(inputs);
            // Piece 7 v2 (the per-proof compare) timed the same way, and its selection against
            // v1's (the oracle): an entry of this statement selects by both, an entry with
            // another statement's stack by neither.
            let mut laps2 = Vec::with_capacity(21);
            let mut v2 = Vec::new();
            for _ in 0..21 {
                let t = std::time::Instant::now();
                v2 = crate::lfm::route2_key::statement_stacks_v2(&frame, &groups, &format)
                    .expect("v2 stacks");
                laps2.push(t.elapsed().as_secs_f64() * 1e3);
            }
            laps2.sort_by(f64::total_cmp);
            worst_v2 = worst_v2.max(laps2[10]);
            let v1 = crate::lfm::route2_key::statement_inputs_digests(&frame, &groups, &format)
                .expect("v1");
            selections.push((v1, v2, elf_pages.clone()));
            println!("R2KEY v2 {:.3} ms", laps2[10]);
            println!(
                "R2KEY {} kinds {} both front ends {both:.2} ms | inputs digest ({stacks} stacks) {inputs:.3} ms",
                path.display(),
                kinds.len(),
            );
        }
        // N4-8 (iv): the preprocessed kinds absent per statement, against their union.
        let mut union: Vec<String> = present.iter().flat_map(|p| p.1.clone()).collect();
        union.sort();
        union.dedup();
        println!("R2KEY prep kinds (union {}): {union:?}", union.len());
        let mut always_ok = 0usize;
        for (name, kinds, ok) in &present {
            let absent: Vec<&String> = union.iter().filter(|k| !kinds.contains(k)).collect();
            println!("R2KEY prep absent {name}: {absent:?} | always-present kinds held {ok}");
            always_ok += usize::from(*ok);
        }
        let mut never_absent: Vec<&String> = union
            .iter()
            .filter(|k| present.iter().all(|p| p.1.contains(k)))
            .collect();
        never_absent.sort();
        println!(
            "R2KEY prep never absent: {never_absent:?} | always-present list held by {always_ok} / {}",
            present.len()
        );
        // v1 against v2 on every (entry of statement i, statement j) pair: the same selection.
        let (mut agree, mut pairs, mut selected) = (0usize, 0usize, 0usize);
        for (v1i, v2i, pages) in &selections {
            let mut e = crate::lfm::route2_key::tests_entry_for(v1i, v2i, pages);
            for (v1j, v2j, _) in &selections {
                pairs += 1;
                let a = e
                    .prepared_roots_for_v1(v1j, crate::lfm::route2_key::InputsMutation::Honest)
                    .is_ok();
                let b = e
                    .prepared_roots_for(v2j, crate::lfm::route2_key::InputsMutation::Honest)
                    .is_ok();
                agree += usize::from(a == b);
                selected += usize::from(a);
            }
            e.prepared_roots.clear();
        }
        println!(
            "R2KEY census admitted {admitted} refused {} inputs digest worst median {worst_inputs:.3} ms v2 worst median {worst_v2:.3} ms v1v2 agree {agree} / {pairs} (v1 selects {selected})",
            refused.len()
        );
        assert_eq!(agree, pairs, "v1 and v2 select differently");
        assert!(refused.is_empty(), "{refused:#?}");
        assert!(admitted > 0);
    }

    /// H1 (D-ROUTE2-BLAKE2B 6.5, box CPU): the BLAKE2F merge (#1094) moved no fixed program. An
    /// entry built BEFORE the merge (`ENTRY_FILE`) loads under the merged code (the load re-derives
    /// every record from `CENSUS_ELF` and its S0), and an entry rebuilt now from the same ELF and
    /// S0 (`FIXED_FILE`) has the old entry's level-1 program id and kinds digest. `CENSUS_ELF` is
    /// the ELF the old entry was built for.
    #[test]
    #[ignore = "needs CENSUS_ELF, FIXED_FILE and ENTRY_FILE (built before the merge); box CPU"]
    fn h1_an_entry_rebuilt_after_the_blake2f_merge_keeps_its_programs() {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::route2_key::kinds_digest;
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
        let bytes = std::fs::read(env("FIXED_FILE")).expect("file");
        let old = std::fs::read(env("ENTRY_FILE")).expect("entry");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let c = ProofCompression::Four;
        let (_, file) =
            crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(c))
                .expect("a version-6 file");
        let (old, _) = load_entry(&old, &elf, &format, c).expect("the old entry loads");
        let (new, _) = build_entry(&elf, &format, &file.statement, c, 0, b"h1").expect("build");
        let hex = |b: &[u8; 32]| blake3::Hash::from_bytes(*b).to_hex();
        println!(
            "R2H1 level1 old {} new {} kinds old {} new {}",
            hex(&old.provenance.level1_program),
            hex(&new.provenance.level1_program),
            hex(&kinds_digest(&old.kinds)),
            hex(&kinds_digest(&new.kinds))
        );
        assert_eq!(new.provenance.level1_program, old.provenance.level1_program);
        assert_eq!(kinds_digest(&new.kinds), kinds_digest(&old.kinds));
        assert_eq!(new.tuple, old.tuple);
    }

    /// Lane 34, M1 (Fable), the box half: with level 1 forged inadmissible inside `fixed_chain`
    /// (`levels::FIXED_L1_INADMISSIBLE_FOR_TEST`), the entry's build and an honest entry's load are
    /// both refused by the validator's name (`CENSUS_ELF`, `FIXED_FILE` a version-6 file,
    /// `ENTRY_FILE` its honest entry; box CPU).
    #[test]
    #[ignore = "needs CENSUS_ELF, FIXED_FILE and ENTRY_FILE; box CPU"]
    fn lane34_an_inadmissible_level1_is_refused_at_build_and_load() {
        use crate::lfm::last_level::ProofCompression;
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
        let bytes = std::fs::read(env("FIXED_FILE")).expect("file");
        let entry = std::fs::read(env("ENTRY_FILE")).expect("entry");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let c = ProofCompression::Four;
        let (_, file) =
            crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(c))
                .expect("a version-6 file");
        crate::lfm::levels::FIXED_L1_INADMISSIBLE_FOR_TEST.with(|f| f.set(true));
        let built = build_entry(&elf, &format, &file.statement, c, 0, b"lane34").map(|_| ());
        let loaded = load_entry(&entry, &elf, &format, c).map(|_| ());
        crate::lfm::levels::FIXED_L1_INADMISSIBLE_FOR_TEST.with(|f| f.set(false));
        println!("R2FORGE build {built:?}");
        println!("R2FORGE load {loaded:?}");
        for r in [&built, &loaded] {
            assert!(
                r.as_ref()
                    .is_err_and(|e| e.contains("level 1's program is not admissible")),
                "{r:?}"
            );
        }
    }

    /// F4's depth-3 guard census (box CPU; `CENSUS_ELF`, `CENSUS_DIR` of base proofs): one key
    /// build per tuple (the first statement of each, every tuple), printing the tuple, its level
    /// count and the build time; the guard prints its bound beside it (`R2 DEPTH3 GUARD`). Asserts
    /// every build succeeds; the depths and bounds are read from the log against the pre-F4 run.
    /// Each wrapped last level prints its group and polynomial count (`WRAP SHAPE`); the wrap's
    /// post-condition refuses a last level over the bound, so a violation is a build failure.
    /// The census holds 33 tuples where the design names 34: the census proof of 26427147 carries
    /// its old statement, whose classes are not in canonical order, and is skipped by name. That
    /// block's depth is checked by the d3guard box test (`D3_UNDER`, in `route2_fixed`:
    /// `d3guard_depth_follows_the_guard_and_the_other_depth_is_refused`) and by the warm gate.
    #[test]
    #[ignore = "needs CENSUS_ELF and CENSUS_DIR; box CPU"]
    fn f4_depth3_guard_census_one_build_per_tuple() {
        use crate::lfm::last_level::ProofCompression;
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let c = ProofCompression::Four;
        let mut files: Vec<_> = std::fs::read_dir(env("CENSUS_DIR"))
            .expect("dir")
            .map(|e| e.expect("entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "proof"))
            .collect();
        files.sort();
        let mut by_tuple: std::collections::BTreeMap<[u8; 6], Vec<(String, _)>> =
            Default::default();
        for path in &files {
            let bytes = std::fs::read(path).expect("proof");
            let Ok((_, file)) =
                crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
            else {
                println!("F4CENSUS skip {}", path.display());
                continue;
            };
            let st = file.statement;
            let Ok(frame) =
                crate::block_whir::block_frame(st.view(), elf.as_slice(), &opts, &format)
            else {
                println!("F4CENSUS skip {}: frame", path.display());
                continue;
            };
            // As the lane-34 census: a statement with no tuple (its classes not in canonical
            // order) is not a fixed-chain statement, and is skipped by name.
            let tuple = match slot_plan::slot_schedule(&frame)
                .and_then(|s| crate::lfm::route2_descriptor::tuple_of(&s.classes))
            {
                Ok(tuple) => tuple,
                Err(e) => {
                    println!("F4CENSUS skip {}: no tuple ({e})", path.display());
                    continue;
                }
            };
            by_tuple
                .entry(tuple)
                .or_default()
                .push((path.display().to_string(), st));
        }
        let mut fails = Vec::new();
        for (tuple, sts) in &by_tuple {
            let (path, st) = &sts[0];
            let t = std::time::Instant::now();
            match build_entry(&elf, &format, st, c, 0, b"f4census") {
                Ok((e, _)) => println!(
                    "F4CENSUS tuple {tuple:?} statements {} first {path} levels {} build {:.1} s",
                    sts.len(),
                    e.level_count,
                    t.elapsed().as_secs_f64()
                ),
                Err(err) => {
                    println!("F4CENSUS tuple {tuple:?} first {path} BUILD-ERR {err}");
                    fails.push(format!("{tuple:?}: {err}"));
                }
            }
        }
        println!(
            "F4CENSUS tuples {} failures {}",
            by_tuple.len(),
            fails.len()
        );
        assert!(fails.is_empty(), "{fails:?}");
    }

    /// Lane 34, D-f's census (Opus M3): the entry built from EACH statement of one tuple must be
    /// the same key. The entry holds its S0 (the last-level section) and S0's id, so two
    /// statements' entries can never be byte-identical; every other field (the kinds, the tuple,
    /// the ELF frame, the stack digests, the prepared and carried roots, every level's id and
    /// roots, level 1's identity, the last identity) must be byte-identical, compared as the
    /// entry's bytes with those fields blanked. `CENSUS_ELF`; `KEY_FILES` colon list of files
    /// (version 6 or today's version 7: only the statement is read); groups of two or more
    /// statements per tuple are built, at most `KEY_MAX_PER_TUPLE` (default 3) each, the largest
    /// `KEY_MAX_TUPLES` (default 4) groups.
    #[test]
    #[ignore = "needs CENSUS_ELF and KEY_FILES; box CPU"]
    fn lane34_same_tuple_statements_build_one_key() {
        use crate::lfm::last_level::ProofCompression;
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
        let max: usize = std::env::var("KEY_MAX_PER_TUPLE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let c = ProofCompression::Four;
        let mut by_tuple: std::collections::BTreeMap<[u8; 6], Vec<(String, _)>> =
            Default::default();
        for path in env("KEY_FILES").split(':').filter(|p| !p.is_empty()) {
            let bytes = std::fs::read(path).expect("file");
            let st = match crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(
                &bytes,
                Some(c),
            ) {
                Ok((_, f)) => f.statement,
                Err(_) => {
                    match crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None) {
                        Ok((_, f)) => f.statement,
                        Err(e) => {
                            println!("R2CENSUS skip {path}: {e}");
                            continue;
                        }
                    }
                }
            };
            let Ok(frame) =
                crate::block_whir::block_frame(st.view(), elf.as_slice(), &opts, &format)
            else {
                println!("R2CENSUS skip {path}: frame");
                continue;
            };
            let Ok(tuple) = slot_plan::slot_schedule(&frame)
                .and_then(|s| crate::lfm::route2_descriptor::tuple_of(&s.classes))
            else {
                println!("R2CENSUS skip {path}: no tuple");
                continue;
            };
            by_tuple
                .entry(tuple)
                .or_default()
                .push((path.to_string(), st));
        }
        let max_tuples: usize = std::env::var("KEY_MAX_TUPLES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let mut order: Vec<_> = by_tuple.iter().collect();
        order.sort_by_key(|(_, sts)| std::cmp::Reverse(sts.len()));
        let mut differ = Vec::new();
        let mut groups = 0;
        for (tuple, sts) in order {
            println!("R2CENSUS tuple {tuple:?}: {} statements", sts.len());
            if sts.len() < 2 || groups == max_tuples {
                continue;
            }
            groups += 1;
            let mut keys: Vec<(String, Vec<u8>, [u8; 32])> = Vec::new();
            for (path, st) in sts.iter().take(max) {
                let t = std::time::Instant::now();
                let (mut e, _) = build_entry(&elf, &format, st, c, 0, b"lane34").expect("build");
                let last_id = e.last_id;
                e.provenance.s0_id = [0; 32];
                e.last_level = Vec::new();
                let blanked = e.to_bytes();
                println!(
                    "R2CENSUS {tuple:?} {path} build {:.1} s key {} last_id {}",
                    t.elapsed().as_secs_f64(),
                    blake3::hash(&blanked).to_hex(),
                    blake3::Hash::from_bytes(last_id).to_hex()
                );
                keys.push((path.clone(), blanked, last_id));
            }
            for (path, key, _) in &keys[1..] {
                if key != &keys[0].1 {
                    differ.push(format!("{tuple:?}: {path} differs from {}", keys[0].0));
                }
            }
        }
        println!("R2CENSUS groups {groups} differ {}", differ.len());
        assert!(groups > 0, "no tuple with two statements");
        assert!(differ.is_empty(), "{differ:#?}");
    }

    /// Review R-ROUTE2-KINDS-V3 L1: every preprocessed kind the format can produce (a kind whose
    /// leg is not `KindLeg::None`) is always present in S0 (its leg checked by S0's own emission)
    /// or a grid kind (its leg checked on its canonical AIR at the key build).
    #[test]
    fn lane34_every_preprocessed_kind_is_checked() {
        use crate::lfm::whir_block::{KindLeg, kind_leg};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let mut preprocessed = Vec::new();
        for kind in format_kinds(&format) {
            // `kind_leg` names a leg for every preprocessed kind; at a count of zero it refuses
            // or names it, never `None`.
            if kind_leg(kind, 0) != Ok(KindLeg::None) {
                preprocessed.push(kind);
                assert!(
                    ALWAYS_PRESENT_KINDS.contains(&kind) || GRID_KINDS.contains(&kind),
                    "{kind}: a preprocessed kind neither always present nor in the grid"
                );
            }
        }
        println!("R2KEY preprocessed kinds: {preprocessed:?}");
        assert_eq!(preprocessed.len(), 11, "{preprocessed:?}");
    }
}

/// Lane 125 (review R-160-KEYLOAD F5): the keyed load on real statements (box CPU).
#[cfg(test)]
mod keyed_tests {
    use super::*;

    /// Per named file: the keyed load builds the derivation's last level (`same_last`, every
    /// evaluated column), and the verifier takes it keyed; one mutant per stated field (each chunk
    /// list, the round form, the word count, the cap check, the level-below roots and id, the last
    /// identity) is refused by the keyed load; a non-power-of-two lean chunk and a table count past
    /// the limit are refused; the derived load refuses a stated shape off the derivation's even
    /// where the outcome would agree (F4); an entry with another chain-code stamp is loaded by the
    /// derivation, not keyed (F1).
    #[test]
    #[ignore = "needs CENSUS_ELF and NAMED_FILES (fixed-chain files); box CPU"]
    fn lane125_the_keyed_load_is_the_derivation_and_refuses_each_stated_field() {
        use crate::lfm::route2_fixed::LoadedFixedKey;
        use crate::lfm::route2_key::{FixedKeyEntry, MAX_STATED_TABLES};
        use sha2::Digest;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let files = std::env::var("NAMED_FILES").expect("NAMED_FILES");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        for path in files.split(':') {
            let bytes = std::fs::read(path).expect("proof");
            let (c, file) =
                crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&bytes, None)
                    .expect("a fixed-chain file");
            let s0 = file.statement;
            let (entry, chain) = build_entry(&elf, &format, &s0, c, 0, b"lane125").expect("build");
            assert!(entry.prev_shape.is_some(), "{path}: a stated level");
            let written = entry.to_bytes();
            let t = std::time::Instant::now();
            let (_, keyed) = load_entry_keyed(&written, &elf, &format, c).expect("keyed load");
            let keyed_s = t.elapsed().as_secs_f64();
            same_last(&keyed, &chain.last).expect("the keyed build is the derivation's");
            let audit = LoadedFixedKey::load_as(&written, &elf, c, cfg!(feature = "blake2b-320"))
                .expect("the audited entry");
            assert!(
                !audit.keyed(),
                "{path}: unauthenticated 128-bit entries take the audit"
            );
            let wrong = format!("{}  other.entry", "00".repeat(32));
            let err =
                LoadedFixedKey::load_with_manifest(&written, &elf, Some(c), false, Some(&wrong))
                    .err()
                    .expect("the manifest refuses an entry it does not list");
            assert!(err.contains("not listed"), "{path}: {err}");
            let manifest = format!("{:x}  fixed.entry", sha2::Sha256::digest(&written));
            let v =
                LoadedFixedKey::load_with_manifest(&written, &elf, Some(c), false, Some(&manifest))
                    .expect("load with a trusted manifest");
            assert!(v.keyed(), "{path}: this build's enrolled entry loads keyed");
            // F1: another stamp takes the derivation.
            let mut other = entry.clone();
            other.chain_code[0] ^= 1;
            let v = crate::lfm::route2_fixed::FixedVerifier::load_as(
                &other.to_bytes(),
                &elf,
                &format,
                c,
                false,
            )
            .expect("an honest entry of another stamp loads by the derivation");
            assert!(!v.keyed, "{path}: another stamp is not loaded keyed");
            // One mutant per stated field: the keyed load refuses each.
            let shape = entry.prev_shape.clone().unwrap();
            let n = entry.provenance.levels.len();
            let mut mutants: Vec<(&str, FixedKeyEntry)> = Vec::new();
            let mut m = entry.clone();
            let s = m.prev_shape.as_mut().unwrap();
            let (chip, _) = s
                .lfm_chunks
                .iter()
                .enumerate()
                .find(|(_, l)| l[0] > 1)
                .expect("a chip chunk over one row");
            s.lfm_chunks[chip][0] /= 2;
            mutants.push(("chip chunk", m));
            let list = shape
                .b3l
                .iter()
                .position(|l| !l.is_empty())
                .expect("a lean list");
            let mut m = entry.clone();
            m.prev_shape.as_mut().unwrap().b3l[list][0] *= 2;
            mutants.push(("lean chunk", m));
            let mut m = entry.clone();
            m.prev_shape.as_mut().unwrap().b3l[list].push(1 << 10);
            mutants.push(("lean chunk added", m));
            let mut m = entry.clone();
            let r = &mut m.prev_shape.as_mut().unwrap().rounds;
            *r = if r.is_some() { None } else { Some(2) };
            mutants.push(("round form", m));
            let mut m = entry.clone();
            m.prev_shape.as_mut().unwrap().num_public_words += 1;
            mutants.push(("word count", m));
            // The cap check has no effect at 160: a 40-byte node always takes the plain check
            // (`merkle_cap::mode`), so another stated value builds the SAME last level (accepted,
            // one identity) and only the derived load's exact compare refuses it (F4).
            let mut m = entry.clone();
            let x = &mut m.prev_shape.as_mut().unwrap().cap_mux;
            *x = if *x == 1 { 2 } else { 1 };
            if cfg!(feature = "blake2b-320") {
                let (_, same) = load_entry_keyed(&m.to_bytes(), &elf, &format, c)
                    .expect("a cap check without effect builds the same last level");
                assert_eq!(same.program_id, keyed.program_id);
                let e =
                    load_entry(&m.to_bytes(), &elf, &format, c).expect_err("off the derivation");
                assert!(e.contains("stated level below the last"), "{path}: {e}");
            } else {
                mutants.push(("cap check", m));
            }
            let mut m = entry.clone();
            m.provenance.levels[n - 2].roots[0][0] ^= 1;
            mutants.push(("level-below root", m));
            let mut m = entry.clone();
            m.provenance.levels[n - 2].id[0] ^= 1;
            mutants.push(("level-below id", m));
            let mut m = entry.clone();
            m.last_id[0] ^= 1;
            m.provenance.levels[n - 1].id[0] ^= 1;
            mutants.push(("last identity", m));
            let mut m = entry.clone();
            m.prev_shape.as_mut().unwrap().b3l[list][0] = 3 << 10;
            mutants.push(("non-power-of-two lean chunk", m));
            for (what, m) in &mutants {
                let e = load_entry_keyed(&m.to_bytes(), &elf, &format, c)
                    .err()
                    .unwrap_or_else(|| panic!("{path}: the {what} mutant loaded keyed"));
                println!("R125K {path} {what}: refused: {e}");
            }
            let mut wide = entry.clone();
            wide.prev_shape.as_mut().unwrap().lfm_chunks[chip] =
                vec![1 << 10; MAX_STATED_TABLES + 1];
            assert!(load_entry_keyed(&wide.to_bytes(), &elf, &format, c).is_err());
            // F4: the derived load compares the stated shape itself.
            let mut m = entry.clone();
            m.prev_shape.as_mut().unwrap().num_public_words += 1;
            let e = load_entry(&m.to_bytes(), &elf, &format, c).expect_err("a stated shape off");
            assert!(e.contains("stated level below the last"), "{path}: {e}");
            println!(
                "R125K {path}: levels {n} | keyed load {keyed_s:.3} s | {} mutants refused",
                mutants.len() + 1
            );
            if cfg!(feature = "blake2b-320") {
                println!(
                    "R125K {path}: cap-check mutant: same last identity, derived load refuses"
                );
            }
        }
    }
}

#[cfg(all(
    test,
    any(
        feature = "route2-160",
        not(any(
            feature = "blake2b-256",
            feature = "blake2b-320",
            feature = "ext4",
            feature = "security-160"
        ))
    )
))]
mod committed_tests {
    use super::*;
    use crate::lfm::last_level::ProofCompression;
    use crate::lfm::route2_key::{FixedKeyEntry, LastShape, Node};

    const COMPRESSION: ProofCompression = if cfg!(feature = "route2-160") {
        ProofCompression::Five
    } else {
        ProofCompression::Four
    };

    /// A joint committed final with one 2^10 chunk per chip and one closing root.
    fn committed_entry() -> FixedKeyEntry {
        let chips = crate::lfm::wlfm::whir_lfm_airs(&crate::lfm::wlfm::air_options())
            .air_refs()
            .len();
        let shape = LastShape {
            lfm_chunks: vec![vec![1 << 10]; chips],
            b3l: Default::default(),
            rounds: COMPRESSION.last().shrink,
        };
        let mut e = crate::lfm::route2_key::tests::entry();
        let n = e.provenance.levels.len();
        let root: Node = core::array::from_fn(|b| (b as u8) ^ 0x5A);
        let roots = vec![root];
        let a = shape
            .artifacts(COMPRESSION, n, roots.clone())
            .expect("a joint terminal with one closing root");
        e.provenance.levels[n - 1].roots = roots;
        e.provenance.levels[n - 1].id = a.program_id;
        e.last_id = a.program_id;
        e.last_shape = Some(shape);
        e.compression = COMPRESSION;
        FixedKeyEntry::from_bytes(&e.to_bytes()).expect("a joint committed key")
    }

    #[test]
    fn route2_zero_local_key_still_requires_a_receiver_for_each_sender() -> Result<(), String> {
        use crate::block_whir::BlockFormat;
        use crate::lfm::{route2_routing::R2Profile, route2_shape_key::representative};

        let elf = include_bytes!("testdata/basic-program.elf");
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let zero = representative(elf, &format, [0, 0, 0, 0, 1, 1], R2Profile::Tight, 128, &[])?;
        let frame = crate::block_whir::block_frame(zero.view(), elf, &opts, &format)
            .map_err(|e| format!("{e:?}"))?;
        let kinds = kind_records(&frame)?;
        assert!(kinds.iter().all(|kind| kind.kind != "LOCAL_BYTES"));
        check_always_present(&kinds)?;
        let grid = leg_route_grid(elf, &frame, &format, GridMutation::Honest)?;
        assert!(grid.iter().any(|line| line.starts_with("LOCAL_BYTES:")));

        let mut statement =
            representative(elf, &format, [1, 0, 0, 0, 1, 1], R2Profile::Tight, 128, &[])?;
        let receiver = statement.groups[0]
            .pop()
            .expect("the closer in the K group");
        assert_eq!(receiver as usize + 1, statement.table_num_vars.len());
        assert_eq!(statement.table_num_vars.pop(), Some(16));
        let err = crate::block_whir::block_frame(statement.view(), elf, &opts, &format)
            .err()
            .expect("a sender with no receiver must be refused");
        assert!(
            format!("{err:?}").contains("exactly one LOCAL_BYTES table"),
            "{err:?}"
        );
        Ok(())
    }

    // This exercises actual Closing commitments and the join in the audit. A synthetic
    // stored identity would leave the release derivation untested.
    #[test]
    fn route2_giant_entry_rederives_and_refuses_an_altered_cut() -> Result<(), String> {
        use crate::block_whir::BlockFormat;
        use crate::lfm::{
            route2_key_catalog::{FixedCatalog, authenticate_entry},
            route2_routing::R2Profile,
            route2_shape_key::representative,
        };

        let elf = include_bytes!("testdata/basic-program.elf");
        let format = BlockFormat::DEFAULT;
        // Eight full private-page tables put the small ELF's P opening in the envelope.
        let statement =
            representative(elf, &format, [1, 0, 0, 0, 1, 1], R2Profile::Tight, 128, &[])?;
        let mut entry = build_giant_entry(elf, &format, &statement, COMPRESSION, &[0, 1, 3], 0)?;
        let bytes = [entry.to_bytes()];
        let (audited, _) = load_entry(&bytes[0], elf, &format, COMPRESSION)?;
        assert_eq!(audited.leaf_cuts, [0, 1, 3]);
        assert_eq!(audited.last_id, entry.last_id);
        let catalog = FixedCatalog::build(&bytes)?;
        authenticate_entry(&catalog.root, &bytes[0], &catalog.paths[0])?;

        entry.leaf_cuts[1] = 2;
        let altered = entry.to_bytes();
        assert!(authenticate_entry(&catalog.root, &altered, &catalog.paths[0]).is_err());
        let err =
            load_entry(&altered, elf, &format, COMPRESSION).expect_err("an altered cut is refused");
        assert!(err.contains(MISMATCH), "{err}");
        Ok(())
    }

    const MISMATCH: &str = "KEY MISMATCH";

    /// Review R-160-FKINTEG M3(c): the committed branch of `keyed_last` checks the root count,
    /// closing root and final shape against the recorded identity.
    #[test]
    fn keyed_last_refuses_a_changed_closing_root_count_or_final_shape() {
        let honest = committed_entry();
        assert!(honest.committed_final());
        let n = honest.provenance.levels.len();
        let a = keyed_last(&honest, COMPRESSION)
            .expect("the honest committed entry")
            .expect("a committed final");
        assert_eq!(a.program_id, honest.last_id);
        let refused = |e: &FixedKeyEntry| keyed_last(e, COMPRESSION).expect_err("refused");
        // A closing root changed in its last byte.
        let mut bad = honest.clone();
        let last = bad.provenance.levels[n - 1].roots[0].len() - 1;
        bad.provenance.levels[n - 1].roots[0][last] ^= 1;
        let err = refused(&bad);
        assert!(err.contains(MISMATCH), "a changed closing root: {err}");
        // One closing root more, one fewer.
        let mut more = honest.clone();
        let extra = more.provenance.levels[n - 1].roots[0];
        more.provenance.levels[n - 1].roots.push(extra);
        let mut fewer = honest.clone();
        fewer.provenance.levels[n - 1].roots.pop();
        for (name, e) in [("more", more), ("fewer", fewer)] {
            let err = refused(&e);
            assert!(err.contains("closing roots"), "{name} closing roots: {err}");
        }
        // A changed final shape: one chip's chunk doubled.
        let mut taller = honest.clone();
        taller.last_shape.as_mut().unwrap().lfm_chunks[0][0] <<= 1;
        let err = refused(&taller);
        assert!(err.contains(MISMATCH), "a taller chunk: {err}");
        // The last level record disagreeing with the last identity.
        let mut record = honest.clone();
        record.provenance.levels[n - 1].id[0] ^= 1;
        let err = refused(&record);
        assert!(err.contains("not its last identity"), "{err}");
    }

    #[test]
    fn keyed_last_requires_the_explicit_shrink_as_the_round_form() {
        let mut entry = committed_entry();
        let keyed = keyed_last(&entry, COMPRESSION).unwrap().unwrap();
        assert_eq!(keyed.rounds, Some(2));

        // The prover inherits WHIR3 from the previous level and applies shrink 2 at the final.
        let mut derived = keyed.clone();
        derived.rounds = Some(3);
        assert_eq!(Some(LastShape::of(&derived)), entry.last_shape);
        same_last(&keyed, &derived).expect("the same effective round form");

        for rounds in [Some(3), None] {
            entry.last_shape.as_mut().unwrap().rounds = rounds;
            let changed = FixedKeyEntry::from_bytes(&entry.to_bytes()).unwrap();
            let err = keyed_last(&changed, COMPRESSION).expect_err("refused");
            assert!(err.contains("round form must match its shrink 2"), "{err}");
        }
    }
}
