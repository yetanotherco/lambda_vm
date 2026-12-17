//! Deterministic structural specimens for the ordinary route 2 key builder.

use std::collections::{BTreeMap, VecDeque};

use crate::block_whir::{self, BlockFormat, OwnedBlockStatement, slot_plan};
use crate::tables::{decode, trace_builder::Traces};
use crate::{FamilyCounts, RuntimePageRange, TableCounts};

use super::route2_key_build;
use super::route2_routing::R2Profile;

type Table = (&'static str, usize);

fn groups_for(tuple: [u8; 6], extra_finish: &[Table]) -> Vec<Vec<Table>> {
    use slot_plan::{SLOT_CPU_GROUP, SLOT_CPU_VARS, SLOT_ECDAS_GROUP, SLOT_ECDAS_VARS};

    let [k, c, w, e, f, _] = tuple.map(usize::from);
    let mut groups = Vec::new();
    for _ in 0..k {
        let mut group = vec![("KECCAK_RND", 16); 5];
        group.push(("LOCAL_BYTES", 16));
        groups.push(group);
    }
    for _ in 0..c {
        groups.push(vec![("CPU", SLOT_CPU_VARS); SLOT_CPU_GROUP]);
    }
    for pos in 0..w {
        let mut group = vec![("MEMW_W", 19)];
        if pos == 0 {
            group.push(("MEMW_R", 17));
        }
        groups.push(group);
    }
    for _ in 0..e {
        groups.push(vec![("ECDAS", SLOT_ECDAS_VARS); SLOT_ECDAS_GROUP]);
    }
    for pos in 0..f {
        let mut group = vec![("CPU", 17)];
        if pos == 0 {
            if w == 0 {
                group.push(("MEMW_R", 17));
            }
            if k == 0 {
                group.extend([("KECCAK_RND", 15), ("LOCAL_BYTES", 16)]);
            }
            group.extend_from_slice(extra_finish);
        }
        groups.push(group);
    }
    groups
}

pub(super) fn representative(
    elf: &[u8],
    format: &BlockFormat,
    tuple: [u8; 6],
    profile: R2Profile,
    num_private_input_pages: usize,
    extra_finish: &[Table],
) -> Result<OwnedBlockStatement, String> {
    let parsed = executor::elf::Elf::load(elf).map_err(|e| format!("shape key ELF: {e}"))?;
    let tag = block_whir::block_format_tag(format);
    let decoded = decode::decoded_for_verifier(elf, &parsed, &tag)
        .map_err(|e| format!("shape key decode: {e}"))?;

    // Include private input and a zero page. Prepared columns still come from the ELF.
    let genesis = Traces::page_configs_from_elf(&parsed);
    let max_pages = block_whir::max_block_pages(slot_plan::page_slots_total(), format);
    let mut runtime_page_ranges = Vec::new();
    let mut pages = Traces::page_configs_with_runtime(
        genesis.clone(),
        &runtime_page_ranges,
        num_private_input_pages,
        max_pages,
    )
    .map_err(|e| format!("shape key pages: {e:?}"))?;
    let mut page_tables = block_whir::block_page_tables(&pages, format)
        .map_err(|e| format!("shape key pages: {e:?}"))?;
    if !page_tables
        .iter()
        .any(|table| slot_plan::kind_of(&table.name()) == "PAGE_Z")
    {
        let page_size = crate::tables::page::DEFAULT_PAGE_SIZE as u64;
        let base = (0..=pages.len() as u64)
            .map(|i| u64::MAX - (page_size - 1) - i * page_size)
            .find(|base| pages.iter().all(|page| page.page_base != *base))
            .ok_or("shape key: no address for a representative zero page")?;
        runtime_page_ranges.push(RuntimePageRange { base, count: 1 });
        pages = Traces::page_configs_with_runtime(
            genesis,
            &runtime_page_ranges,
            num_private_input_pages,
            max_pages,
        )
        .map_err(|e| format!("shape key pages: {e:?}"))?;
        page_tables = block_whir::block_page_tables(&pages, format)
            .map_err(|e| format!("shape key pages: {e:?}"))?;
    }

    let recipes = groups_for(tuple, extra_finish);
    let count = |kind| recipes.iter().flatten().filter(|(k, _)| *k == kind).count();
    let table_counts = TableCounts {
        cpu: count("CPU"),
        lt: count("LT"),
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: count("MUL"),
        dvrm: 0,
        shift: count("SHIFT"),
        branch: count("BRANCH"),
        memw_register: count("MEMW_R"),
        eq: count("EQ"),
        bytewise: count("BYTEWISE"),
        store: 0,
        cpu32: 0,
        keccak: count("KECCAK_W"),
        keccak_rnd: count("KECCAK_RND"),
        ecsm: 0,
        ecdas: count("ECDAS"),
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    };
    let words = block_whir::WORD_TABLES.map(count);
    let families = FamilyCounts {
        table_counts: &table_counts,
        include_halt: true,
        words,
        calls: &[],
        page_tables: &page_tables,
        local: count("LOCAL_BYTES"),
    };
    let names = crate::table_names(&families);
    let mut by_kind: BTreeMap<String, VecDeque<usize>> = BTreeMap::new();
    let mut table_num_vars = vec![0; names.len()];
    let first_page = crate::family_start(crate::AirFamily::Page, |family| families.count(family));
    let mut page_group = Vec::new();
    for (index, name) in names.iter().enumerate() {
        let kind = slot_plan::kind_of(name);
        if let Some(page) = index
            .checked_sub(first_page)
            .and_then(|i| page_tables.get(i))
        {
            table_num_vars[index] = page.num_vars() as u8;
            page_group.push(index as u32);
        } else if slot_plan::is_page_or_fixed(&kind) {
            let height = if kind == "DECODE" {
                decoded.num_vars()
            } else {
                super::route2_phase_c::kind_capacity(&kind)
                    .ok_or_else(|| format!("shape key: no height for {kind}"))?
            };
            table_num_vars[index] = height as u8;
            page_group.push(index as u32);
        } else {
            by_kind.entry(kind).or_default().push_back(index);
        }
    }
    let mut groups = Vec::with_capacity(recipes.len() + 1);
    for mut recipe in recipes {
        recipe.sort_by_key(|&(kind, height)| (kind == "LOCAL_BYTES", std::cmp::Reverse(height)));
        let mut group = Vec::with_capacity(recipe.len());
        for (kind, height) in recipe {
            let index = by_kind
                .get_mut(kind)
                .and_then(VecDeque::pop_front)
                .ok_or_else(|| format!("shape key: no table for {kind}"))?;
            table_num_vars[index] = height as u8;
            group.push(index as u32);
        }
        groups.push(group);
    }

    slot_plan::page_group_order(&mut page_group, |&index| {
        table_num_vars[index as usize] as usize
    });
    groups.push(page_group);

    // Use one terminal F group. The remaining non-page groups belong to the prefix.
    let split = profile.is_pair().then_some([0, 0, 0, 0, 1]);
    Ok(OwnedBlockStatement {
        groups,
        table_num_vars,
        runtime_page_ranges,
        table_counts,
        public_output: vec![0; 192],
        num_private_input_pages,
        fused_memory: [0; 2],
        word_memory: words.map(|n| n as u64),
        call_tables: Vec::new(),
        split,
    })
}

pub(super) fn statement_for_shape(
    elf: &[u8],
    format: &BlockFormat,
    tuple: [u8; 6],
    profile: R2Profile,
) -> Result<OwnedBlockStatement, String> {
    if tuple[5] != 1 || tuple[4] == 0 {
        return Err("a shape key needs one P group and at least one F group".into());
    }
    if profile == R2Profile::PairSix
        && usize::from(tuple[4]) != super::route2_open::PAIR_SIX_F_CAPS.len()
    {
        return Err("a PairSix key requires exactly six F groups".into());
    }
    if tuple.iter().map(|&n| usize::from(n)).sum::<usize>() > format.max_groups {
        return Err("shape key: too many groups".into());
    }
    let opts = super::proof::block_base_options_under(&format.zf);
    let admit = |extra_finish: &[Table]| {
        let statement = representative(elf, format, tuple, profile, 1, extra_finish)?;
        super::levels_file::fixed_statement_capped(&statement)?;
        let frame = block_whir::block_frame(statement.view(), elf, &opts, format)
            .map_err(|e| format!("shape key frame: {e:?}"))?;
        let kinds = route2_key_build::kind_records(&frame)?;
        let admitted = route2_key_build::admit_both_for(
            &frame,
            &kinds,
            route2_key_build::BothMutation::Honest,
            statement.split.is_some(),
        )?;
        let actual = super::route2_descriptor::tuple_of(&admitted.schedule.classes)?;
        if actual != tuple || admitted.profile != profile {
            return Err(format!(
                "shape key requested {tuple:?} {profile:?}, representative selected {actual:?} {:?}",
                admitted.profile,
            ));
        }
        Ok(statement)
    };
    if cfg!(feature = "route2-160") && profile == R2Profile::Pair && tuple[4] == 6 {
        // A broad Pair specimen needs a rank that exceeds the PairSix carried cap.
        let mut extra = vec![("CPU", 17), ("ECDAS", 14), ("ECDAS", 14), ("MUL", 14)];
        extra.extend(std::iter::repeat_n(
            ("KECCAK_RND", 14),
            1 + usize::from(tuple[0] > 0),
        ));
        if tuple[0] > 0 {
            extra.push(("LOCAL_BYTES", 16));
        }
        return admit(&extra);
    }
    if profile != R2Profile::Overflow {
        return admit(&[]);
    }

    // An Overflow specimen must exceed Tight's routed-tree budget while staying within
    // Overflow's. Try increasing the first F group's demand at fixed, legal heights.
    let mut result = admit(&[]);
    let mut heavy = Vec::new();
    for (kind, height, count) in [
        ("MUL", 18, 1),
        ("BRANCH", 18, 4),
        ("EQ", 18, 4),
        ("BYTEWISE", 18, 8),
        ("SHIFT", 18, 4),
    ] {
        for _ in 0..count {
            heavy.push((kind, height));
            result = admit(&heavy);
            if result.is_ok() {
                return result;
            }
        }
    }
    result
}
