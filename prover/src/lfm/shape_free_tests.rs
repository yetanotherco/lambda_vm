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
    let entry = Entry {
        id: [17; 40],
        roots: vec![[23; 40]],
    };
    let second = Entry {
        id: [31; 40],
        roots: vec![[43; 40]],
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
    foreign.id[39] ^= 1;
    assert!(run(&program, &[leg_catalog_arena(&foreign, 0, &tree.path(0))]).is_err());
}

// ---- Review R-SHAPEFREE (Opus) F1, F2, F5: the leaf side of coverage, the selector and the
// catalog slot. The leaves below run the real `publish_ceiling_run` over a presence vector from
// the real placement, and their run words feed the real family join.

/// The ceiling presence of a native class sequence, from the verifier's own placement.
fn presence_of(native: &str) -> Vec<bool> {
    super::super::super::route2_ceiling::placement(native, &classes())
        .expect("placement")
        .presence
}

/// Execute family member `id`'s `publish_ceiling_run` over hinted `presence` cells: its run
/// word, or the execution's refusal.
fn leaf_run(id: usize, presence: &[bool]) -> Result<LfmWord, String> {
    let spec = run_spec(id);
    let mut b = LfmBuilder::new();
    let arena = b.declare_arena(presence.len() as u32);
    let cells: Vec<_> = (0..presence.len())
        .map(|g| b.hint_felt(arena, g as u32))
        .collect();
    super::super::super::block_node::publish_ceiling_run(&mut b, &spec.slots(), spec.kind, &cells);
    let program = compile(b.finish());
    let words = presence
        .iter()
        .map(|&p| base_word(FE::from(u64::from(p))))
        .collect();
    let exec = run(&program, &[words]).map_err(|err| format!("{err:?}"))?;
    assert_eq!(exec.public_words.len(), 1, "one run word");
    Ok(exec.public_words[0].1)
}

fn run_word(kind: char, begin: u64, end: u64, total: u64) -> LfmWord {
    [u64::from(u32::from(kind)), begin, end, total].map(FE::from)
}

/// The family join over `n` hinted children (the join's own refusal logic, unchanged).
fn family_join(n: usize) -> (LfmProgram, super::super::super::block_node::BlockLayout) {
    use super::super::super::{block_node::BlockLayout, whir_block::R2_DESC_PUBLIC_WORDS};
    let layout = BlockLayout::child(3, 2).with_desc(R2_DESC_PUBLIC_WORDS);
    let mut b = LfmBuilder::new();
    let mut legs: Vec<_> = (0..n)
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

/// One join child's public arena: block 73, descriptor words `desc`, then the leaf's run word.
fn child_arena(
    layout: super::super::super::block_node::BlockLayout,
    run: LfmWord,
    desc: u64,
) -> Vec<LfmWord> {
    let mut arena = vec![base_word(FE::zero()); layout.total()];
    arena[layout.id(0)] = base_word(FE::from(73u64));
    for w in 0..layout.desc_words {
        arena[layout.desc(w)] = base_word(FE::from(desc + w as u64));
    }
    arena.push(run);
    arena
}

/// The join's verdict over the given family members' real leaf runs under `presence`.
fn join_over(ids: &[usize], presence: &[bool]) -> Result<(), String> {
    let (program, layout) = family_join(ids.len());
    let arenas = ids
        .iter()
        .map(|&id| Ok(child_arena(layout, leaf_run(id, presence)?, 9)))
        .collect::<Result<Vec<_>, String>>()?;
    run(&program, &arenas)
        .map(|_| ())
        .map_err(|err| format!("{err:?}"))
}

/// Test 1a: an honest K/8 leaf (K ranks 0-4 in slots 0-4, the true-last K in slot 11) publishes
/// exactly the ranks it checked, and JOIN7's seven real leaf runs tile the giant statement.
#[test]
fn shape_free_leaf_run_honest() {
    let presence = presence_of(GIANT);
    let total = GIANT.len() as u64;
    assert!(
        presence[..5].iter().all(|&p| p) && presence[11],
        "K ranks 0-4 and the last K"
    );
    assert!(presence[5..11].iter().all(|&p| !p), "K slots 5-10 absent");
    assert_eq!(leaf_run(1, &presence), Ok(run_word('K', 0, 6, total)));
    assert_eq!(
        leaf_run(10, &presence),
        Ok(run_word('P', total - 1, total, total))
    );
    assert_eq!(join_over(JOIN7, &presence), Ok(()));
    let normal = presence_of(NORMAL);
    assert_eq!(join_over(JOIN5, &normal), Ok(()));
}

/// Test 1b: a K/8 leaf under twelve present K ranks checks slots 0-6 and 11 but skips the
/// present slots 7-10. The gap assert refuses it, so it cannot claim ranks 7-10.
#[test]
fn shape_free_leaf_run_refuses_a_skipped_present_group() {
    let presence = presence_of(NORMAL);
    assert!(presence[..12].iter().all(|&p| p), "twelve K present");
    assert!(
        leaf_run(0, &presence).is_ok(),
        "the K/12 member checks them all"
    );
    assert!(leaf_run(1, &presence).is_err(), "the K/8 member skips 7-10");
}

/// Test 2: a leaf whose checked positions are all absent (F ranks 8-15 of a 5-F statement)
/// is refused by the nonzero length.
#[test]
fn shape_free_leaf_run_refuses_all_groups_absent() {
    let presence = presence_of(NORMAL);
    assert!(leaf_run(6, &presence).is_ok(), "F/6 holds the five F");
    assert!(leaf_run(8, &presence).is_err(), "F 8-15: nothing present");
}

/// Test 3 (leaf and join side): one presence bit flipped moves the leaf's run, and the join
/// over otherwise honest leaves refuses the run that disagrees with its neighbours. (The flip
/// against the descriptor digest and the non-maskable pins are the descriptor's test,
/// `a_ceiling_run_follows_the_digest_bound_presence`.)
#[test]
fn shape_free_join_refuses_a_flipped_presence_bit() {
    let honest = presence_of(GIANT);
    let (program, layout) = family_join(JOIN7.len());
    let arenas = |flip: Option<usize>| -> Vec<Vec<LfmWord>> {
        JOIN7
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let mut presence = honest.clone();
                if Some(i) == flip {
                    presence[5] = true; // K slot 5 claimed present by the K/8 leaf alone
                }
                child_arena(layout, leaf_run(id, &presence).unwrap(), 9)
            })
            .collect()
    };
    assert!(run(&program, &arenas(None)).is_ok());
    assert!(run(&program, &arenas(Some(0))).is_err());
}

/// Test 5: a join missing the P leaf leaves the page rank uncovered.
#[test]
fn shape_free_join_refuses_a_missing_page_leaf() {
    let presence = presence_of(GIANT);
    assert_eq!(join_over(&JOIN7[..6], &presence).map_err(|_| ()), Err(()));
    let presence = presence_of(NORMAL);
    assert_eq!(join_over(&JOIN5[..4], &presence).map_err(|_| ()), Err(()));
}

/// Test 6: two leaves with equal id and state but different descriptor words.
#[test]
fn shape_free_join_refuses_a_descriptor_mismatch() {
    let presence = presence_of(GIANT);
    let (program, layout) = family_join(JOIN7.len());
    let mut arenas: Vec<_> = JOIN7
        .iter()
        .map(|&id| child_arena(layout, leaf_run(id, &presence).unwrap(), 9))
        .collect();
    assert!(run(&program, &arenas).is_ok());
    arenas[3] = child_arena(layout, leaf_run(JOIN7[3], &presence).unwrap(), 10);
    assert!(run(&program, &arenas).is_err());
}

/// Test 4: the selector publishes the verified arm's words only. Each arm stands for a join
/// verifier: a gated check that its first public word is 5, then its public words.
fn selector_case(second: u64, arms: [[u64; 2]; 2]) -> Result<Vec<LfmWord>, String> {
    use super::poc::{publish_selected, selector_bit};
    let mut b = LfmBuilder::new();
    let (first, bit) = selector_bit(&mut b);
    let five = b.felt_const(FE::from(5u64));
    let legs: Vec<_> = [first, bit]
        .into_iter()
        .map(|active| {
            let arena = b.declare_arena(2);
            b.set_gate(Some(active));
            let publics: Vec<_> = (0..2)
                .map(|index| {
                    let cell = b.hint_word(arena, index);
                    HintedPublicWord {
                        index,
                        halves: Vec::new(),
                        lanes: b.unpack(cell).to_vec(),
                    }
                })
                .collect();
            b.assert_eq(publics[0].lanes[0], five);
            b.set_gate(None);
            let zero = b.ext_const(&FEE::zero());
            LegCells {
                publics,
                z_alpha: (zero, zero),
            }
        })
        .collect();
    publish_selected(&mut b, bit, &legs)?;
    let program = compile(b.finish());
    let mut arenas = vec![vec![base_word(FE::from(second))]];
    arenas.extend(arms.map(|arm| {
        arm.iter()
            .map(|&w| base_word(FE::from(w)))
            .collect::<Vec<_>>()
    }));
    let exec = run(&program, &arenas).map_err(|err| format!("{err:?}"))?;
    Ok(exec.public_words.iter().map(|(_, w)| *w).collect())
}

#[test]
fn shape_free_selector_publishes_only_the_verified_arm() {
    let words = |a: u64, c: u64| Ok(vec![base_word(FE::from(a)), base_word(FE::from(c))]);
    // second = 0: the first arm verifies, the second's tampered words never appear.
    assert_eq!(selector_case(0, [[5, 6], [7, 8]]), words(5, 6));
    // second = 1: the first arm is zero-filled and gated off; the second's words appear.
    assert_eq!(selector_case(1, [[0, 0], [5, 8]]), words(5, 8));
    // The active arm's check is live.
    assert!(
        selector_case(0, [[4, 6], [5, 8]]).is_err(),
        "first arm unverified"
    );
    assert!(
        selector_case(1, [[5, 6], [4, 8]]).is_err(),
        "second arm unverified"
    );
    // A non-boolean bit is refused.
    assert!(selector_case(2, [[5, 6], [5, 8]]).is_err(), "bit 2");
}

/// Test 7: a join-program-level catalog fixture with two slots, each pinned to its own class
/// tag as `ChildCatalog::join_program` pins them. A real member presented in the other slot
/// (with its own valid path) is refused.
#[test]
fn shape_free_refuses_a_member_in_another_slot() {
    use crate::lfm::{
        edsl,
        route2_catalog::{Entry, emit_membership},
    };
    let entries = [
        Entry {
            id: [17; 40],
            roots: vec![[23; 40]],
        },
        Entry {
            id: [31; 40],
            roots: vec![[43; 40]],
        },
    ];
    let tree = Catalog::build(&[leaf_of(0, &entries[0]), leaf_of(1, &entries[1])]);
    let mut b = wlfm_leg_builder();
    let words = edsl::NODE_WORDS;
    for tag in [0u64, 1] {
        let arena = b.declare_arena((3 * words + 1) as u32);
        let id = edsl::hint_digest(&mut b, arena, 0);
        let root = edsl::hint_digest(&mut b, arena, words as u32);
        let bit = b.hint_felt(arena, (2 * words) as u32);
        let square = b.mul(bit, bit);
        b.assert_eq(square, bit);
        let sibling = edsl::hint_digest(&mut b, arena, (2 * words + 1) as u32);
        emit_membership(
            &mut b,
            tag,
            id,
            &[root],
            &[super::super::super::builder::Bit(bit.addr())],
            &[sibling],
            &tree.root(),
        );
    }
    let program = compile(b.finish());
    let slot = |member: usize| leg_catalog_arena(&entries[member], member, &tree.path(member));
    assert!(run(&program, &[slot(0), slot(1)]).is_ok());
    assert!(
        run(&program, &[slot(1), slot(1)]).is_err(),
        "member 1 in slot 0"
    );
    assert!(
        run(&program, &[slot(0), slot(0)]).is_err(),
        "member 0 in slot 1"
    );
    assert!(run(&program, &[slot(1), slot(0)]).is_err(), "swapped");
}
