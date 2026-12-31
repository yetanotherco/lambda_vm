//! Release-defined ceiling runs and a Closing join with catalog-bound child identities.

use super::*;
use crate::block_whir::{BlockFormat, OwnedBlockStatement, slot_plan};
use crate::lfm::{
    block_node::bind_family_leaf_join,
    route2_catalog::{Catalog, leaf_of},
    whir_block::{finish_program, with_ceiling},
    wlfm_leg::{LegCatalog, emit_catalog_leg, leg_catalog_arena, leg_entry_of, wlfm_leg_builder},
};

/// The shared front's ceiling. The supported runs below are a subset of the E1b solo
/// family. Each entry lists positions in this envelope, independently of the input block.
const CEILING: [u8; 6] = [12, 8, 2, 0, 22, 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RunSpec {
    kind: char,
    first: usize,
    capacity: usize,
    /// Whether a K run ends on the ceiling's last K position.
    ends_class: bool,
}

impl RunSpec {
    const fn new(kind: char, first: usize, capacity: usize) -> Self {
        Self {
            kind,
            first,
            capacity,
            ends_class: true,
        }
    }

    /// A run that stops before its class's last position.
    const fn body(kind: char, first: usize, capacity: usize) -> Self {
        Self {
            ends_class: false,
            ..Self::new(kind, first, capacity)
        }
    }

    fn slots(self) -> Vec<usize> {
        let class = slot_plan::CLASS_ORDER
            .iter()
            .position(|&c| c == self.kind)
            .expect("known family kind");
        let offset: usize = CEILING[..class].iter().map(|&n| usize::from(n)).sum();
        let start = offset + self.first;
        let mut slots: Vec<_> = (start..start + self.capacity).collect();
        if self.kind == 'K' && self.ends_class {
            *slots.last_mut().expect("a nonempty run") = offset + usize::from(CEILING[class]) - 1;
        }
        slots
    }
}

// Tags distinguish the fixed verifier geometry of each member. A join cannot verify a
// catalog member under another member's stack, table or round layout.
const FAMILY: [RunSpec; 10] = [
    RunSpec::new('K', 0, 12),
    RunSpec::new('K', 0, 8),
    RunSpec::new('C', 0, 8),
    RunSpec::new('C', 0, 6),
    RunSpec::new('W', 0, 2),
    RunSpec::new('W', 0, 1),
    RunSpec::new('F', 0, 6),
    RunSpec::new('F', 0, 8),
    RunSpec::new('F', 8, 8),
    RunSpec::new('F', 16, 6),
];
const PAGE: RunSpec = RunSpec::new('P', 0, 1);
const JOIN5: &[usize] = &[0, 2, 4, 6, 10];
const JOIN7: &[usize] = &[1, 3, 5, 7, 8, 9, 10];

fn run_spec(id: usize) -> RunSpec {
    FAMILY.get(id).copied().unwrap_or_else(|| {
        assert_eq!(id, FAMILY.len());
        PAGE
    })
}

fn classes() -> String {
    super::super::route2_ceiling::classes_of_tuple(&CEILING)
}

fn pack(native: &str) -> Result<&'static [usize], String> {
    let active = super::super::route2_ceiling::placement(native, &classes())?;
    for ids in [JOIN5, JOIN7] {
        let counts: Vec<_> = ids
            .iter()
            .map(|&id| {
                run_spec(id)
                    .slots()
                    .into_iter()
                    .filter_map(|slot| active.group_at[slot])
                    .collect::<Vec<_>>()
            })
            .collect();
        if counts.iter().all(|run| !run.is_empty())
            && counts.iter().flatten().copied().eq(0..native.len())
        {
            return Ok(ids);
        }
    }
    Err("the statement does not fit this solo ceiling family".into())
}

/// Build a shape-only statement for the global front using the canonical AIR builders.
/// This record exists only to emit the ceiling programs. It is never a proof statement.
fn template(elf: &[u8], format: &BlockFormat) -> Result<OwnedBlockStatement, String> {
    use crate::tables::{
        decode::decoded_for_verifier,
        page::{DEFAULT_PAGE_SIZE, STACK_TOP},
        trace_builder::Traces,
    };
    use crate::{FamilyCounts, TableCounts};

    let k = usize::from(CEILING[0]);
    let c = usize::from(CEILING[1]);
    let w = usize::from(CEILING[2]);
    let f = usize::from(CEILING[4]);
    let table_counts = TableCounts {
        cpu: c * slot_plan::SLOT_CPU_GROUP,
        lt: w,
        mul: f,
        keccak_rnd: 5 * k,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 1,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    };
    let parsed = executor::elf::Elf::load(elf).map_err(|err| format!("family ELF: {err:?}"))?;
    let decoded = decoded_for_verifier(elf, &parsed, &crate::block_whir::block_format_tag(format))
        .map_err(|err| format!("family decode: {err:?}"))?;
    let runtime_page_ranges = vec![crate::RuntimePageRange {
        base: STACK_TOP & !(DEFAULT_PAGE_SIZE as u64 - 1),
        count: 1,
    }];
    let num_private_input_pages = 1;
    let pages = Traces::page_configs_from_elf_and_runtime(
        &parsed,
        &runtime_page_ranges,
        num_private_input_pages,
        crate::block_whir::max_block_pages(slot_plan::page_slots_total(), format),
    )
    .map_err(|err| format!("family page layout: {err:?}"))?;
    let page_tables = crate::block_whir::block_page_tables(&pages, format)
        .map_err(|err| format!("family pages: {err:?}"))?;
    let names = crate::table_names(&FamilyCounts {
        table_counts: &table_counts,
        include_halt: true,
        words: [0; 7],
        calls: &[],
        page_tables: &page_tables,
        local: k,
    });
    let slots = |kind: &str| -> Vec<u32> {
        names
            .iter()
            .enumerate()
            .filter(|(_, name)| slot_plan::kind_of(name) == kind)
            .map(|(index, _)| index as u32)
            .collect()
    };
    let mut groups: Vec<Vec<u32>> = slots("KECCAK_RND")
        .chunks_exact(5)
        .zip(slots("LOCAL_BYTES"))
        .map(|(rounds, local)| rounds.iter().copied().chain([local]).collect())
        .collect();
    groups.extend(
        slots("CPU")
            .chunks_exact(slot_plan::SLOT_CPU_GROUP)
            .map(<[u32]>::to_vec),
    );
    let mut walk = slots("LT")
        .into_iter()
        .map(|table| vec![table])
        .collect::<Vec<_>>();
    walk[0].extend(slots("MEMW_R"));
    groups.extend(walk);
    groups.extend(slots("MUL").into_iter().map(|table| vec![table]));
    let page = names.iter().enumerate().filter_map(|(index, name)| {
        slot_plan::is_page_or_fixed(&slot_plan::kind_of(name)).then_some(index as u32)
    });
    let mut page: Vec<_> = page.collect();
    let heights: Vec<_> = names
        .iter()
        .map(|name| {
            let kind = slot_plan::kind_of(name);
            let height = match kind.as_str() {
                "DECODE" => decoded.num_vars(),
                "LT" | "MUL" | "MEMW_R" => 19,
                "PAGE_W" | "PAGE_Z" | "PAGE_P" => page_tables
                    .iter()
                    .find(|page| page.name() == *name)
                    .ok_or("missing family page")?
                    .num_vars(),
                _ => super::super::route2_phase_c::kind_capacity(&kind)
                    .ok_or_else(|| format!("missing family height for {kind}"))?,
            };
            u8::try_from(height).map_err(|_| "family height over u8".into())
        })
        .collect::<Result<_, String>>()?;
    slot_plan::page_group_order(&mut page, |&table| usize::from(heights[table as usize]));
    groups.push(page);
    Ok(OwnedBlockStatement {
        table_num_vars: heights,
        runtime_page_ranges,
        table_counts,
        public_output: vec![0; 192],
        num_private_input_pages,
        groups,
        fused_memory: [0; 2],
        word_memory: [0; 7],
        call_tables: Vec::new(),
        split: None,
    })
}

fn ceiling_plan(elf: &[u8], format: &BlockFormat) -> Result<WhirBlockPlan, String> {
    let statement = template(elf, format)?;
    let options = crate::lfm::proof::block_base_options_under(&format.zf);
    let plan = with_ceiling(|| {
        level_plan_with(
            elf.into(),
            &options,
            format,
            statement.view(),
            PreparedRootsFrom::KeyBuild,
            None,
            false,
        )
    })?;
    if plan.r2_classes() != Some(classes().as_str()) {
        return Err("the family template did not derive the specified ceiling".into());
    }
    Ok(plan)
}

struct ChildCatalog {
    tree: Catalog,
    /// Each entry's geometry tag: a join slot takes any entry of its own tag.
    tags: Vec<u64>,
    children: Vec<WlfmChild>,
}

impl ChildCatalog {
    fn new(children: Vec<WlfmChild>) -> Self {
        let tags = (0..children.len() as u64).collect();
        Self::tagged(children, tags)
    }

    fn tagged(children: Vec<WlfmChild>, tags: Vec<u64>) -> Self {
        assert_eq!(children.len(), tags.len(), "one geometry tag a child");
        let leaves: Vec<_> = children
            .iter()
            .zip(&tags)
            .map(|(child, &tag)| leaf_of(tag, &leg_entry_of(&child.artifacts)))
            .collect();
        Self {
            tree: Catalog::build(&leaves),
            tags,
            children,
        }
    }

    fn join_program(
        &self,
        layout: super::super::block_node::BlockLayout,
        ids: &[usize],
    ) -> Result<LfmProgram, String> {
        let mut b = wlfm_leg_builder();
        let mut legs = Vec::with_capacity(ids.len());
        for &id in ids {
            let child = self.children.get(id).ok_or("unknown family geometry")?;
            let catalog = LegCatalog {
                class_tag: self.tags[id],
                r1: self.tree.root(),
                depth: self.tree.depth(),
            };
            let arena = b.declare_arena(0);
            legs.push(emit_catalog_leg(&mut b, child, arena, &catalog)?);
        }
        bind_family_leaf_join(&mut b, &mut legs, &layout)?;
        finish_program(b).map(|program| program.with_lean_tail(level_lean_tail(1)))
    }

    fn join_arenas(
        &self,
        ids: &[usize],
        children: &[(WlfmChild, WlfmProof)],
    ) -> Result<Vec<Vec<LfmWord>>, String> {
        if ids.len() != children.len() {
            return Err("a join needs one proof per enrolled geometry".into());
        }
        let mut arenas = Vec::with_capacity(2 * ids.len());
        for (&id, (child, proof)) in ids.iter().zip(children) {
            arenas.push(wlfm_leg_arena(child, proof)?);
            let entry = leg_entry_of(&child.artifacts);
            arenas.push(leg_catalog_arena(&entry, id, &self.tree.path(id)));
        }
        Ok(arenas)
    }
}

#[cfg(test)]
#[path = "shape_free_tests.rs"]
mod tests;

#[path = "shape_free_poc.rs"]
mod poc;
