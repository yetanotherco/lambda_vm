use super::*;
use crate::lfm::{
    builder::LfmBuilder,
    compiler::compile,
    executor::execute as run,
    per_table_aggregator::{HintedPublicWord, LegCells},
    word::base_word,
};
use crate::tables::types::{FE, FEE};

const NORMAL: &str = "KKKKKKKKKKKKCCCCCCCCWWFFFFFP";
const GIANT: &str = "KKKKKKCCCCCWFFFFFFFFFFFFFFFFFFFFFP";

#[test]
fn shape_free_family_packs_both_controls() {
    assert_eq!(pack(NORMAL).unwrap(), JOIN5);
    assert_eq!(pack(GIANT).unwrap(), JOIN7);
    assert!(pack("PP").is_err());
}

#[test]
#[ignore = "requires the E2 guest ELF"]
fn shape_free_family_template() -> Result<(), String> {
    let elf = std::fs::read(std::env::var_os("SHAPE_FREE_ELF").ok_or("missing SHAPE_FREE_ELF")?)
        .map_err(|err| err.to_string())?;
    let (format, _, _) = default_block_base()?;
    let plan = ceiling_plan(&elf, &format)?;
    eprintln!(
        "E2 FAMILY TEMPLATE {}",
        plan.r2_plan_line().ok_or("no plan line")?
    );
    Ok(())
}

fn coverage_program() -> (LfmProgram, super::super::super::block_node::BlockLayout) {
    use super::super::super::{block_node::BlockLayout, whir_block::R2_DESC_PUBLIC_WORDS};
    let layout = BlockLayout::child(3, 2).with_desc(R2_DESC_PUBLIC_WORDS);
    let mut b = LfmBuilder::new();
    let mut legs: Vec<_> = (0..3)
        .map(|_| {
            let arena = b.declare_arena((layout.total() + 1) as u32);
            let publics = (0..=layout.total())
                .map(|index| {
                    let cell = b.hint_word(arena, index as u32);
                    HintedPublicWord {
                        index: index as u32,
                        halves: Vec::new(),
                        lanes: b.unpack(cell).to_vec(),
                    }
                })
                .collect();
            let zero = b.ext_const(&FEE::zero());
            LegCells {
                publics,
                z_alpha: (zero, zero),
            }
        })
        .collect();
    bind_family_leaf_join(&mut b, &mut legs, &layout).unwrap();
    (compile(b.finish()), layout)
}

fn coverage_arenas(layout: super::super::super::block_node::BlockLayout) -> Vec<Vec<LfmWord>> {
    let public = |kind, begin, end| {
        let mut arena = vec![base_word(FE::zero()); layout.total()];
        arena[layout.id(0)] = base_word(FE::from(73u64));
        arena.push([kind, begin, end, 6u64].map(FE::from));
        arena
    };
    vec![
        public(b'K'.into(), 0, 2),
        public(b'F'.into(), 2, 4),
        public(b'P'.into(), 4, 6),
    ]
}

fn rejects(change: impl FnOnce(&mut Vec<Vec<LfmWord>>)) {
    let (program, layout) = coverage_program();
    let mut arenas = coverage_arenas(layout);
    assert!(run(&program, &arenas).is_ok());
    change(&mut arenas);
    assert!(run(&program, &arenas).is_err());
}

#[test]
fn shape_free_refuses_missing_leaf() {
    rejects(|arenas| {
        arenas.remove(1);
    });
}

#[test]
fn shape_free_refuses_duplicate_leaf() {
    rejects(|arenas| arenas[1] = arenas[0].clone());
}

#[test]
fn shape_free_refuses_swapped_runs() {
    rejects(|arenas| arenas.swap(0, 1));
}

#[test]
fn shape_free_refuses_a_gap() {
    rejects(|arenas| arenas[1].last_mut().unwrap()[1] = FE::from(3u64));
}

#[test]
fn shape_free_refuses_an_overlap() {
    rejects(|arenas| arenas[1].last_mut().unwrap()[1] = FE::from(1u64));
}

#[test]
fn shape_free_refuses_leaf_from_another_block() {
    rejects(|arenas| arenas[1][0][0] = FE::from(74u64));
}

#[test]
fn shape_free_refuses_identity_outside_the_root() {
    use crate::lfm::{
        edsl,
        route2_catalog::{Entry, emit_membership},
    };
    const WIDTH: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;
    let entry = Entry {
        id: [17; WIDTH],
        roots: vec![[23; WIDTH]],
    };
    let second = Entry {
        id: [31; WIDTH],
        roots: vec![[43; WIDTH]],
    };
    let tree = Catalog::build(&[leaf_of(1, &entry), leaf_of(1, &second)]);
    let mut b = wlfm_leg_builder();
    let words = edsl::NODE_WORDS;
    let arena = b.declare_arena((3 * words + 1) as u32);
    let id = edsl::hint_digest(&mut b, arena, 0);
    let root = edsl::hint_digest(&mut b, arena, words as u32);
    let bit = b.hint_felt(arena, (2 * words) as u32);
    let square = b.mul(bit, bit);
    b.assert_eq(square, bit);
    let sibling = edsl::hint_digest(&mut b, arena, (2 * words + 1) as u32);
    emit_membership(
        &mut b,
        1,
        id,
        &[root],
        &[super::super::super::builder::Bit(bit.addr())],
        &[sibling],
        &tree.root(),
    );
    let program = compile(b.finish());
    assert!(run(&program, &[leg_catalog_arena(&entry, 0, &tree.path(0))]).is_ok());
    assert!(run(&program, &[leg_catalog_arena(&second, 1, &tree.path(1))]).is_ok());
    let mut foreign = entry;
    foreign.id[WIDTH - 1] ^= 1;
    assert!(run(&program, &[leg_catalog_arena(&foreign, 0, &tree.path(0))]).is_err());
}
