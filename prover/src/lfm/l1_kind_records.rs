//! The kind records of a format: each record kind's template (front end F's, from its own AIR),
//! whether it receives on a local bus and its preprocessed count. Route 2's fixed-key builder
//! read them; the release's lean plan reads them now ([`canonical_kind_records`],
//! [`format_kinds`]).

#![cfg_attr(not(test), allow(unused_imports))]
use crate::block_whir::BlockFrame;
use crate::block_whir::slot_plan;
#[cfg(test)]
use crate::lfm::l1_admit::KindKey;
use crate::lfm::l1_key::KindRecord;

/// The kind records of S0's frame: one per record kind, sorted by name, each its template (front
/// end F's, refused if two tables of one kind disagree), whether it receives on a local bus and its
/// preprocessed count (from its AIR, as the frame checks and the prepared shapes read them).
#[cfg(test)]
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
/// of S0: the template as front end F reads it (`l1_admit::frame_templates`: the local buses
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
        tmpl: crate::lfm::l1_admit::KindTemplate {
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
            kind_capacity(kind)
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

/// The tallest log height a slot may state: a table's rows are at most `2^`[`HEIGHT_CAP`] (the
/// product format's stack, `2^27` cells a polynomial). A verifier constant; the per-slot profile
/// bound (piece C1) is at most this.
#[cfg(test)]
pub(crate) const HEIGHT_CAP: usize = 27;

/// A record kind's capacity: the tallest log height its typed phase-C body is compiled at (the
/// slot's `shape.num_vars`). It covers the production chunk limits and the reachable heights
/// of unchunked tables under their class's stack envelope.
pub(crate) fn kind_capacity(kind: &str) -> Option<usize> {
    use crate::block_whir::slot_plan::{CAP, GROUP_CELLS};
    use crate::call_tables::{ARITHMETIC_ROWS_PER_TABLE, BN254_CALL_MAX_VARS, FIELD_CALL_MAX_VARS};
    use crate::tables::{decode, ecrec_w, sha256};

    // Use the block producer's cuts. DECODE and ECREC_W are unchunked,
    // so bound their typed bodies by the cells their class can open.
    Some(match kind {
        "HALT" => 0,
        "KECCAK_RC" => 5,
        "REGISTER" | "SHA256_K" => 6,
        "ARITH256" | "ARITH256_DIV" | "ARITH256_WIDE" => ARITHMETIC_ROWS_PER_TABLE.ilog2() as usize,
        "BLAKE2B" => crate::tables::blake2b::CALL_CUT_LOG2,
        "BLAKE2B_ROUND" => crate::tables::blake2b::ROUND_CUT_LOG2,
        "BN254" => BN254_CALL_MAX_VARS,
        "DECODE" => ((1usize << CAP) / decode::cols::NUM_COLUMNS).ilog2() as usize,
        "ECREC_W" => (GROUP_CELLS / ecrec_w::cols::NUM_COLUMNS as u128).ilog2() as usize,
        "FP254" => FIELD_CALL_MAX_VARS,
        "SHA256" => sha256::CUT_LOG2,
        "JUMPDEST_STEP" => 14,
        "KECCAK_RND" | "LOCAL_BYTES" => 16,
        "ECDAS" | "ECDAS_BN254" | "JUMPDEST" | "KECCAK_W" | "SHA256_ROUND" | "SHA256_SCHEDULE" => {
            17
        }
        "FP2_254" | "FP2_381" | "FP381" => 18,
        "BSWAP64" | "PAGE_P" | "PAGE_Z" => 19,
        "BITWISE" | "COPY_W" => 20,
        "BRANCH" | "BYTEWISE" | "CPU32" | "DVRM" | "LT" | "MEM_STORE2W" | "MEM_STOREW" => {
            crate::block_whir::BLOCK_MAX_ROWS.ilog2() as usize
        }
        "CPU" | "EQ" | "MEMW_R" | "MEMW_W" | "MEM_LOAD2W" | "MEM_LOAD8" | "MEM_LOADW"
        | "MEM_STORE8" | "MUL" | "SHIFT" => 21,
        "PAGE_W" => 15,
        _ => return None,
    })
}
