use super::*;
use crate::block_whir::{BlockWhirProof, LABEL_FAULT, LabelFault, prove_range_reference};
use crate::lfm::{
    LfmWord,
    b3l_tables::B3lShape,
    block_node::{BlockBindings, bind_and_publish_with},
    executor::execute,
    last_level::{CLUSTER_POINTS_FILE_VERSION, LAST_FILE_HEADER, LAST_FILE_VERSION},
    whir_block::{LeafChecks, leaf_program_as_carrier, leaf_program_with, range_labels},
    wlfm::LeafArtifacts,
};
use crate::tables::types::FE;
use digest::Digest;
use stark::multilinear_table::batched::VerifierChecks;
use std::sync::OnceLock;

const LAST: LastLevel = LastLevel::pinned();

/// The published profile these tests' range files take.
const PROFILE: ProofCompression = ProofCompression::DEFAULT;

/// The public range verifier at [`PROFILE`].
fn verify_file(elf: &[u8], statement: BlockStatement<'_>, file: &[u8]) -> Result<(), String> {
    verify_range_compression(elf, statement, file, PROFILE)
}

/// Each join result owns its leaf points thread: two results' sets never
/// mix (each takes its own over its own placeholders, the levels' sets after
/// them kept), and a result dropped before its file (its attempt failed)
/// joins its thread there.
///
/// Mutation: the drop leaves the thread running (the dropped result's thread
/// has not finished when the drop returns).
/// The pair coordinator's compression-1 join (tcp.rs: `build_early_join`
/// under `JoinFormat::compression(coordinator.compression)`) proves its phase
/// B serially, as the one-machine join (`build_join_program`) does: only the
/// compression-1 format marks a build serial, and every join build site
/// marks its build with the format it was given (read from the source).
#[test]
fn the_pairs_compression_one_join_build_has_serial_phase_b() {
    for compression in [
        ProofCompression::One,
        ProofCompression::Two,
        ProofCompression::Three,
        ProofCompression::Four,
        ProofCompression::Five,
    ] {
        assert_eq!(
            JoinFormat::compression(compression).final_join,
            compression == ProofCompression::One,
            "{compression:?}"
        );
    }
    assert!(!JoinFormat::leaf().final_join, "a leaf keeps the overlap");
    let source = include_str!("cluster_levels.rs");
    let body = |name: &str| -> &str {
        let at = source
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("{name}"));
        &source[at..at + source[at..].find("\n}\n").expect("its end")]
    };
    for site in ["build_early_join", "build_join_program"] {
        let body = body(site);
        let commit = body
            .find("let mut build = pre.commit(StackPlace::Card)?;")
            .or_else(|| body.find("let mut level ="))
            .unwrap_or_else(|| panic!("{site} builds its level"));
        assert!(
            body[commit..].contains("format.mark_build(&mut "),
            "{site} marks its build with the join format's phase-B rule"
        );
    }
    let tcp = include_str!("../block_whir/cluster/tcp.rs");
    assert!(
        tcp.contains("cluster_levels::JoinFormat::compression(coordinator.compression)")
            && tcp.contains("cluster_levels::build_early_join("),
        "the pair's join is the early join under the published compression"
    );
}

#[test]
fn a_join_result_owns_its_leaf_points_thread() {
    use crate::tables::types::FEE;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    let beside = |value: FEE, done: std::sync::Arc<AtomicBool>| JoinPoints {
        sets: vec![Vec::new(); 2],
        beside: Some(std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            done.store(true, SeqCst);
            Ok(vec![vec![vec![value]]; 2])
        })),
    };
    let (one, zero) = (FEE::one(), FEE::zero());
    let dropped = std::sync::Arc::new(AtomicBool::new(false));
    drop(beside(one, dropped.clone()));
    assert!(dropped.load(SeqCst), "a dropped result joins its thread");
    let a = beside(one, Default::default());
    let mut b = beside(zero, Default::default());
    b.sets.push(vec![vec![one]]);
    assert_eq!(
        b.joined().unwrap(),
        vec![vec![vec![zero]], vec![vec![zero]], vec![vec![one]]]
    );
    assert_eq!(a.joined().unwrap(), vec![vec![vec![one]]; 2]);
}

#[test]
fn sixty_five_leaf_pieces_use_the_whole_arena_and_keep_proof_bytes() {
    const PIECES: usize = 65;
    if deterministic_pin_process(
        "lfm::cluster_levels::tests::sixty_five_leaf_pieces_use_the_whole_arena_and_keep_proof_bytes",
    ) {
        return;
    }

    let mut builder = wlfm_leg_builder();
    let arena = builder.declare_arena(PIECES as u32);
    let words: Vec<_> = (0..PIECES)
        .map(|i| {
            let word = builder.hint_word(arena, i as u32);
            builder.public(word);
            super::super::word::base_word(FE::from(i as u64))
        })
        .collect();
    let level = build_leaf_program(finish_program(builder).unwrap(), None, true, None).unwrap();
    let marks: Vec<_> = (1..=PIECES as u32).collect();
    let control = prove_level(&level, std::slice::from_ref(&words)).unwrap();
    let pieces = words
        .into_iter()
        .enumerate()
        .map(|(i, word)| Ok((i, vec![word])));
    let pieces = LeafInput::Pieces(pieces);
    let fallback = fill_range_leaf(&level.program, &marks, Clock::reference(), pieces).unwrap();
    let LeafArena::Whole(arena) = fallback else {
        panic!("the whole arena");
    };
    let proof = prove_level(&level, &arena).unwrap();
    assert_eq!(
        super::super::wire::encode(&control),
        super::super::wire::encode(&proof)
    );
}

#[test]
fn range_leaf_uses_the_local_levels_stack_placement() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use crate::lfm::builder::{B3Block, B3Cv};
    use multilinear::gpu;

    let mut builder = wlfm_leg_builder();
    let zero = builder.digest_const([FE::zero(); 4]).as_cell();
    for word in builder.b3_compress(
        B3Cv::Iv,
        B3Block::Lanes([zero; 4]),
        0,
        crypto::hash::blake3::chain::FLAGS_ONE_BLOCK as u8,
    ) {
        builder.public(word);
    }
    let program = finish_program(builder).unwrap();
    let local = levels::prepare_level(&program, None).unwrap();
    assert!(local.prepared_cells() > 0);
    let base_budget = gpu::reserve_budget();
    LeafPrebuild::new(program, None, LAST, None, Clock::default())
        .unwrap()
        .prove(0, Clock::default(), |leaf| {
            let local = levels::commit_level(local, 1)?;
            assert_eq!(leaf.build.place(), local.place());
            assert_eq!(
                leaf.build.artifacts.derived_roots(),
                local.artifacts.derived_roots()
            );
            Ok(())
        })
        .unwrap();
    assert_eq!(gpu::reserve_budget(), base_budget);
}

fn options() -> BlockOptions {
    let mut options = crate::lfm::whir_block_tests::small_block_options();
    options.window_log2 = Some(2);
    options.max_rows.cpu = 8;
    options.drop_streamed_ops = true;
    options
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "card: prove and verify every tight range profile"]
fn tight_range_profiles_bind_the_map_and_the_leaf_points() {
    use crate::lfm::levels_file::BlockLevelsFile;
    let elf = crate::test_utils::asm_elf_bytes("test_commit_4");
    for compression in ProofCompression::ALL {
        let shipment =
            prove_range_compression_reference_unchecked(&elf, &[], &options(), &[2], compression)
                .expect("two-leaf reference proof");
        let bytes = shipment.to_archive_bytes().unwrap();
        let (level, mut file) =
            BlockLevelsFile::from_range_published(&bytes, Some(compression)).expect("range header");
        assert_eq!(level, compression);
        let verified = check_shipment(shipment, None).expect("check the range under its own map");
        assert_eq!(verified.into_archive_bytes().unwrap(), bytes);
        let mut retired = bytes.clone();
        retired[8] = super::CLUSTER_COMPRESSION_FILE_VERSION - 1;
        let error = BlockLevelsFile::from_range_published(&retired[..10], None).unwrap_err();
        assert!(error.contains(&format!("{:#04x}", retired[8])), "{error}");
        let mut unknown = bytes.clone();
        unknown[9] = 6;
        let error = BlockLevelsFile::from_range_published(&unknown[..10], None).unwrap_err();
        assert!(
            error.contains("unknown proof compression level 6"),
            "{error}"
        );
        let rest =
            compression_file_parts(&file.last_level, level, CLUSTER_COMPRESSION_FILE_VERSION)
                .unwrap();
        let mut reader = Reader::new(rest);
        let map_size = reader.length(file.statement.groups.len()).unwrap();
        assert!(map_size > 0, "the fixture must take two leaves");
        let map =
            LeafMap::decode(reader.take(map_size).unwrap(), file.statement.groups.len()).unwrap();
        assert_eq!(map.num_leaves(), 2);
        let (mut points, wire) =
            take_group_point_sets(reader.rest(), 2, levels::MAX_LEVELS).unwrap();
        eprintln!(
            "RANGE COMPRESSION {level} bytes={} digest_sets={}",
            bytes.len(),
            points.len()
        );
        if compression == ProofCompression::Three {
            points[0][0][0] += crate::tables::types::FEE::one();
            let mut wrong_point = range_compression_header(level, &map);
            put_group_point_sets(&mut wrong_point, &points).unwrap();
            wrong_point.extend_from_slice(wire);
            let error = verify_range_compression(&elf, file.statement.view(), &wrong_point, level)
                .expect_err("a changed leaf point is refused");
            assert!(!error.is_empty());
            file.last_level.push(0);
            assert!(file.verify_range_compression(&elf, level).is_err());
        }
    }
}

/// ★ The shipped 0xba range fixture (two leaves at test security, its join
/// the final proof; [`generate_range_test_fixture`]) verifies, and one
/// coordinate changed in either leaf's point set is refused by the final
/// proof: each leaf's digest is derived on the host at the file's points
/// and bound into the final proof's public words. A join digested before a
/// further level carries its own point set; no small program's join is
/// (two to five leaves, profiles 3 and 4: the join always fits the wrap),
/// so that case is `production_pin::a_range_file_refuses_a_changed_join_point`,
/// over a real block's file at the production posture.
#[test]
#[cfg_attr(
    feature = "canon-tiers",
    ignore = "the fixture is a version 0xba file, the build without features'"
)]
fn the_range_fixture_refuses_a_changed_point_in_either_leaf() {
    let elf = include_bytes!("testdata/range-levels-vba.elf");
    let bytes = include_bytes!("testdata/range-levels-vba.wproof");
    let (leaves, sets, refusals) =
        range_file_with_a_changed_point(elf, bytes, RANGE_FIXTURE_PROFILE, &[0, 1]);
    assert_eq!(
        (leaves, sets),
        (2, 2),
        "two leaves, the join the final proof"
    );
    for (leaf, error) in refusals.iter().enumerate() {
        assert!(
            error.contains("the range wrap does not verify"),
            "leaf {leaf}: {error}"
        );
    }
}

/// ★ Each range leaf the verifier derives in pieces
/// (`levels::level_in_pieces`, as `check_range_compression` does) is its
/// whole build (`build_leaf`): the same shape field by field, the same
/// identity, and at the shipped 0xba fixture's points the same columns
/// digest; and a leaf's point set given to the other leaf is refused or
/// digests differently.
#[test]
#[cfg_attr(
    feature = "canon-tiers",
    ignore = "the fixture is a version 0xba file, the build without features'"
)]
fn the_range_leaves_in_pieces_are_their_whole_builds() {
    let elf = include_bytes!("testdata/range-levels-vba.elf");
    let bytes = include_bytes!("testdata/range-levels-vba.wproof");
    let (plan, bounds, points) = super::range_file_leaves(elf, bytes, RANGE_FIXTURE_PROFILE);
    assert_eq!(points.len(), 2, "two leaves");
    let in_pieces = |leaf: usize, at: &[Vec<crate::tables::types::FEE>]| {
        let name = format!("range leaf {leaf}");
        super::super::levels::level_in_pieces(
            &plan,
            super::super::levels::PiecesLevel {
                of: super::super::whir_block::PartsOf::Leaf(leaf),
                name: &name,
                at: (LevelStop::DEFAULT, 1),
                last: LastLevel::pinned(),
                bound: bounds.leaves[leaf],
            },
            at,
            true,
            &mut super::super::verify_stamps::Lap::start(),
        )
        .map(|((build, tables, values), expanded)| {
            let digest =
                super::super::wlfm::digest_of_values(&build.artifacts, &tables, &expanded, &values)
                    .expect("the leaf's digest");
            (build, digest)
        })
    };
    for (leaf, at) in points.iter().enumerate() {
        let whole = build_leaf(&plan, leaf, true).expect("the whole leaf");
        let expanded = expand_group_points(&whole.build.artifacts, at).expect("the leaf's points");
        let want = derive_digest_words(&whole.build.artifacts, &expanded).expect("whole digest");
        let (build, digest) = in_pieces(leaf, at).expect("the leaf in pieces");
        assert_eq!(
            format!("{:?}", whole.build.artifacts.without_columns()),
            format!("{:?}", build.artifacts),
            "leaf {leaf}: the shape"
        );
        assert_eq!(
            whole.build.artifacts.program_id, build.artifacts.program_id,
            "leaf {leaf}: the identity"
        );
        assert_eq!(digest, want, "leaf {leaf}: the columns digest");
        let other = in_pieces(leaf, &points[1 - leaf]);
        assert!(
            other.as_ref().map_or(true, |(_, d)| *d != want),
            "leaf {leaf}: the other leaf's points digest differently or are refused"
        );
    }
}

/// ★ The shipped 0xba range fixture's point sets are read as their leaves'
/// own, in order: each leaf's digest is derived at its own set. The fixture
/// states one group point a leaf (16 and 17 coordinates), so: the two sets
/// swapped is refused by leaf 0's point shape, and the two points' common
/// 16-coordinate prefixes exchanged (each leaf given the other's point, the
/// shapes kept) by the final proof. (No small block's level 1 has two W-LFM
/// groups, so the default file's group order has no row at the test
/// posture.) RED target: any reading that takes a leaf's set by content or
/// out of order before `expand_group_points` / `derive_digest_words` in
/// `verify_range_compression`.
#[test]
#[cfg_attr(
    feature = "canon-tiers",
    ignore = "the fixture is a version 0xba file, the build without features'"
)]
fn the_range_fixture_refuses_its_leaves_points_exchanged() {
    let elf = include_bytes!("testdata/range-levels-vba.elf");
    let bytes = include_bytes!("testdata/range-levels-vba.wproof");
    let edits: Vec<PointsEdit> = vec![
        Box::new(|points: &mut LeafPoints| points.swap(0, 1)),
        Box::new(|points: &mut LeafPoints| {
            let n = points[0][0].len().min(points[1][0].len());
            let (a, b) = points.split_at_mut(1);
            a[0][0][..n].swap_with_slice(&mut b[0][0][..n]);
        }),
    ];
    let (leaves, points, verdicts) =
        range_file_with_edited_points(elf, bytes, RANGE_FIXTURE_PROFILE, &edits);
    let lengths: Vec<Vec<usize>> = points[..leaves]
        .iter()
        .map(|set| set.iter().map(Vec::len).collect())
        .collect();
    assert_eq!(
        lengths,
        [vec![16], vec![17]],
        "the fixture's point sets: one group point a leaf"
    );
    assert_ne!(
        points[0][0][..16],
        points[1][0][..16],
        "the prefixes differ"
    );
    let rows = [
        (
            "the leaves' point sets swapped",
            "range leaf 0: group point 0 has 17 coordinates, expected 16",
        ),
        (
            "the leaves' points' common prefixes exchanged",
            "the range wrap does not verify",
        ),
    ];
    for ((row, owner), verdict) in rows.into_iter().zip(verdicts) {
        let error = verdict.expect_err(row);
        println!("{row}: refused ({error})");
        assert!(error.contains(owner), "{row}: {error}");
    }
}

/// Generates the shipped range fixture (`testdata/range-levels-vba.wproof`
/// and its ELF, into `LAMBDA_VM_TEST_RANGE_FIXTURE_DIR`) at test security.
/// With `LAMBDA_VM_TEST_RANGE_ELF`, `LAMBDA_VM_TEST_RANGE_INPUT` and
/// `LAMBDA_VM_TEST_RANGE_CUTS` set it proves that block's range file instead
/// (into `LAMBDA_VM_TEST_RANGE_FILE`, at `LAMBDA_VM_TEST_RANGE_PROFILE`), for
/// `production_pin::a_range_file_refuses_a_changed_join_point` (whose join
/// is digested at the production posture only). Each run prints its leaf
/// and point-set counts. On a card, from the repository root:
/// `LAMBDA_VM_FIXED_TRACE_HASH=1 LAMBDA_VM_DETERMINISTIC_GRIND=1
/// LAMBDA_VM_TEST_RANGE_FIXTURE_DIR=<dir> cargo test --release -p lambda-vm-prover --lib
/// --features cuda,test-security -- --ignored --exact
/// lfm::cluster_levels::tests::generate_range_test_fixture` (the asm ELFs built first), then
/// copy both files into `prover/src/lfm/testdata/`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "card: generates the range fixture"]
fn generate_range_test_fixture() {
    let prove = |elf: &[u8], input: &[u8], cuts: &[usize], compression, options: &BlockOptions| {
        let shipment =
            prove_range_compression_reference_unchecked(elf, input, options, cuts, compression)
                .expect("the range reference proof");
        let bytes = shipment.to_archive_bytes().unwrap();
        check_shipment(shipment, None).expect("the range proof checks");
        let (leaves, sets, _) = range_file_with_a_changed_point(elf, &bytes, compression, &[]);
        println!(
            "RANGE FIXTURE cuts={cuts:?} profile={compression} leaves={leaves} point_sets={sets} \
             bytes={}",
            bytes.len()
        );
        bytes
    };
    if let Ok(elf) = std::env::var("LAMBDA_VM_TEST_RANGE_ELF") {
        let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}"));
        let elf = std::fs::read(elf).unwrap();
        let input = std::fs::read(var("LAMBDA_VM_TEST_RANGE_INPUT")).unwrap();
        let cuts: Vec<usize> = var("LAMBDA_VM_TEST_RANGE_CUTS")
            .split(',')
            .map(|cut| cut.parse().unwrap())
            .collect();
        let compression: ProofCompression = var("LAMBDA_VM_TEST_RANGE_PROFILE").parse().unwrap();
        let bytes = prove(
            &elf,
            &input,
            &cuts,
            compression,
            &BlockOptions::production(),
        );
        std::fs::write(var("LAMBDA_VM_TEST_RANGE_FILE"), bytes).unwrap();
        return;
    }
    let dir = std::env::var_os("LAMBDA_VM_TEST_RANGE_FIXTURE_DIR").expect("fixture directory");
    let dir = std::path::Path::new(&dir);
    let elf = crate::test_utils::asm_elf_bytes(RANGE_FIXTURE_PROGRAM);
    let bytes = prove(
        &elf,
        &[],
        &RANGE_FIXTURE_CUTS,
        RANGE_FIXTURE_PROFILE,
        &options(),
    );
    std::fs::write(dir.join("range-levels-vba.elf"), elf).unwrap();
    std::fs::write(dir.join("range-levels-vba.wproof"), bytes).unwrap();
}

/// The shipped range fixture's program, cuts and profile.
#[cfg(feature = "cuda")]
const RANGE_FIXTURE_PROGRAM: &str = "test_commit_4";
#[cfg(feature = "cuda")]
const RANGE_FIXTURE_CUTS: [usize; 1] = [2];
const RANGE_FIXTURE_PROFILE: ProofCompression = ProofCompression::Three;

/// A range block: the ELF, its base as the one-process range reference
/// proves it (each group committed under its label by owner) and the map the
/// owners number (none for one leaf). A base verifies only under its own map.
type RangeBlock = (Vec<u8>, BlockWhirProof, Option<LeafMap>);

/// Program `name` cut at window 2: two ranges, two leaves.
fn fixture_block(name: &str, input: &[u8]) -> RangeBlock {
    fixture_block_cut(name, input, &[2])
}

fn fixture_block_cut(name: &str, input: &[u8], cuts: &[usize]) -> RangeBlock {
    let elf = crate::test_utils::asm_elf_bytes(name);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    assert!(format.local_lookups());
    assert!(matches!(
        format.argue,
        multilinear::whir_chain::ArgueFormat::Batched {
            ladder: crate::block_whir::B3_BASE_GKR_DEFAULT,
            ..
        }
    ));
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let (proof, _, (map, _)) = prove_range_reference(
        &elf,
        input,
        &opts,
        &format,
        &options(),
        cuts,
        Clock::default(),
    )
    .unwrap();
    (elf, proof, map)
}

/// `map` with one group moved to another leaf, still a canonical map of as
/// many leaves: the last group that can move, to the first leaf it can join.
fn moved_map(map: &LeafMap) -> LeafMap {
    let bytes = map.as_bytes();
    for g in (0..bytes.len()).rev() {
        for leaf in 0..map.num_leaves() as u8 {
            let mut moved = bytes.to_vec();
            moved[g] = leaf;
            if leaf != bytes[g]
                && let Ok(moved) = LeafMap::decode(&moved, moved.len())
                && moved.num_leaves() == map.num_leaves()
            {
                return moved;
            }
        }
    }
    panic!("no group of {bytes:?} can move");
}

fn plan_for(elf: &[u8], base: &BlockWhirProof, map: Option<&LeafMap>) -> WhirBlockPlan {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    cluster_plan(elf, &opts, &format, base.statement(), None, map).unwrap()
}

struct Fixture {
    elf: Vec<u8>,
    base: BlockWhirProof,
    map: LeafMap,
    plan: WhirBlockPlan,
    words: [Vec<LfmWord>; 2],
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let (elf, base, map) = fixture_block("test_commit_split", &[0x11]);
        assert!(
            base.groups.len() >= 3,
            "fixture needs a group that can move"
        );
        let map = map.expect("two ranges with groups");
        assert_eq!(map.num_leaves(), 2);
        let plan = plan_for(&elf, &base, Some(&map));
        let (argue, _) = plan.group_stack(0);
        assert!(argue > 0);
        let words = std::array::from_fn(|i| {
            leaf_words(
                &plan.leaf_program(i).unwrap(),
                &block_leaf_arena(&plan, &base, i).unwrap(),
            )
        });
        Fixture {
            elf,
            base,
            map,
            plan,
            words,
        }
    })
}

fn leaf_words(program: &LfmProgram, arena: &[Vec<LfmWord>]) -> Vec<LfmWord> {
    execute(program, arena)
        .unwrap()
        .public_words
        .into_iter()
        .map(|(_, word)| word)
        .collect()
}

fn bindings(
    layout: &BlockLayout,
    words: &[Vec<LfmWord>],
    checks: BlockBindings,
) -> Result<Vec<LfmWord>, String> {
    use crate::lfm::per_table_aggregator::{HintedPublicWord, LegCells};
    let mut b = wlfm_leg_builder();
    let zero = b.ext_const(&crate::tables::types::FEE::zero());
    let legs: Vec<_> = words
        .iter()
        .map(|words| {
            let arena = b.declare_arena(words.len() as u32);
            let publics = (0..words.len())
                .map(|index| {
                    let word = b.hint_word(arena, index as u32);
                    HintedPublicWord {
                        index: index as u32,
                        halves: Vec::new(),
                        lanes: b.unpack(word).to_vec(),
                    }
                })
                .collect();
            LegCells {
                publics,
                z_alpha: (zero, zero),
            }
        })
        .collect();
    bind_and_publish_with(&mut b, &legs, layout, true, checks);
    let program = finish_program(b)?;
    execute(&program, words)
        .map(|e| e.public_words.into_iter().map(|(_, word)| word).collect())
        .map_err(|e| format!("{e:?}"))
}

fn refused_binding(layout: &BlockLayout, words: &[Vec<LfmWord>], check: &str) {
    assert!(
        bindings(layout, words, BlockBindings::ALL).is_err(),
        "{check} binding"
    );
    assert!(
        bindings(layout, words, BlockBindings::without(check)).is_ok(),
        "without {check}"
    );
}

/// ★ Two children of statements that differ in the public output alone are refused by the join's id
/// check, and by no other: the output is in no word of a child, only in the statement its id is the
/// digest of, with its length (a zero byte added is another output).
#[test]
fn the_join_refuses_two_outputs_through_their_ids() {
    let (elf, honest) = crate::lfm::whir_block::words_tests::route2_small_statement(1, false);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    // A child's words as its leaf publishes them: its plan's id, one state, its share of a closed bus.
    let words = |output: &[u8], share: i64| {
        let mut statement = honest.clone();
        statement.public_output = output.to_vec();
        let plan = WhirBlockPlan::derive(elf, &opts, &format, statement.view(), None).unwrap();
        let layout = plan.child_layout();
        let mut words = crate::lfm::whir_block::id_words(plan.id()).to_vec();
        words.extend(
            (0..layout.state_words).map(|w| super::super::word::base_word(FE::from(w as u64))),
        );
        let share = if share < 0 {
            -FE::from(5u64)
        } else {
            FE::from(5u64)
        };
        words.push(super::super::word::base_word(share));
        assert_eq!(words.len(), layout.total());
        (layout, words)
    };
    let output = &honest.public_output[..];
    let (layout, first) = words(output, 1);
    let second = words(output, -1).1;
    bindings(&layout, &[first.clone(), second], BlockBindings::ALL).expect("one statement");
    let mut byte = output.to_vec();
    match byte.last_mut() {
        Some(b) => *b ^= 1,
        None => byte.push(1),
    }
    for other in [byte, [output, &[0]].concat(), [output, b"more"].concat()] {
        let children = [first.clone(), words(&other, -1).1];
        refused_binding(&layout, &children, "id");
    }
}

/// A range file's header at [`PROFILE`] and `map`'s bytes as given (no
/// check), then `rest` (its point sets and its final body).
fn headers(map: &[u8], rest: &[u8]) -> Vec<u8> {
    use crate::lfm::wire::{Out, Wire};
    let mut out = Out::new(false);
    out.extend_from_slice(&LAST_FILE_MAGIC);
    out.extend_from_slice(&[
        CLUSTER_COMPRESSION_FILE_VERSION,
        PROFILE.code(),
        BLOCK_WIRE_CODE,
    ]);
    (map.len() as u64).put(&mut out);
    out.extend_from_slice(map);
    let mut file = out.into_bytes();
    file.extend_from_slice(rest);
    file
}

/// A range file's leaf map, its point sets and its final body.
fn range_parts(file: &[u8], groups: usize) -> (LeafMap, LeafPoints, Vec<u8>) {
    let body = compression_file_parts(file, PROFILE, CLUSTER_COMPRESSION_FILE_VERSION).unwrap();
    let mut reader = Reader::new(body);
    let size = reader.length(groups).unwrap();
    let map = LeafMap::decode(reader.take(size).unwrap(), groups).unwrap();
    let (points, wire) =
        take_group_point_sets(reader.rest(), map.num_leaves(), levels::MAX_LEVELS).unwrap();
    (map, points, wire.to_vec())
}

/// The range file of `map`'s bytes, `points` and the final body `body`.
fn range_file(map: &[u8], points: &LeafPoints, body: &[u8]) -> Result<Vec<u8>, String> {
    let mut file = headers(map, &[]);
    put_group_point_sets(&mut file, points)?;
    file.extend_from_slice(body);
    Ok(file)
}

/// `file` under another map's bytes, its points and body unchanged.
fn with_map(file: &[u8], groups: usize, map: &[u8]) -> Vec<u8> {
    let (_, points, body) = range_parts(file, groups);
    range_file(map, &points, &body).unwrap()
}

#[test]
fn a_leaf_map_of_another_length_is_refused() {
    assert!(LeafMap::decode(&[0, 1], 3).unwrap_err().contains("length"));
    assert!(LeafMap::decode(&[0, 1], 1).unwrap_err().contains("length"));
    assert!(
        LeafMap::decode(&[0, 1], 2).is_ok(),
        "mutant uses the file's length"
    );
}

#[test]
fn a_leaf_map_past_the_cap_is_refused() {
    for byte in [8, 255] {
        let map: Vec<_> = (0..=byte).collect();
        assert!(
            LeafMap::decode(&map, map.len())
                .unwrap_err()
                .contains("cap")
        );
        assert!(
            LeafMap::decode(&[0, 1, byte], 3)
                .unwrap_err()
                .contains("cap")
        );
        let uncapped = map.iter().enumerate().map(|(g, _)| vec![g]).collect();
        assert!(BlockPartition::new(uncapped, map.len()).is_ok());
    }
}

#[test]
fn a_leaf_map_that_skips_a_leaf_is_refused() {
    assert!(LeafMap::decode(&[0, 2], 2).unwrap_err().contains("skips"));
    assert!(
        LeafMap::decode(&[1, 0], 2)
            .unwrap_err()
            .contains("first-group")
    );
    assert!(
        LeafMap::decode(&[0, 1], 2).is_ok(),
        "compacting skipped ids would admit it"
    );
}

/// ★ Each leaf's groups are one run: a map that returns to an earlier leaf
/// ([0, 1, 0]: leaf 0's groups 0 and 2) is no range prover's, so the one
/// decoder every reader and the prover's own map go through refuses it, and
/// the file entry refuses it before deriving any program. Control: [0, 0, 1].
#[test]
fn a_leaf_map_that_returns_to_an_earlier_leaf_is_refused() {
    assert!(LeafMap::decode(&[0, 0, 1], 3).is_ok());
    for map in [&[0u8, 1, 0][..], &[0, 1, 2, 1], &[0, 1, 1, 0, 2]] {
        let error = LeafMap::decode(map, map.len()).unwrap_err();
        assert!(error.contains("one run"), "{map:?}: {error}");
    }
    assert!(LeafMap::from_owners(&[0, 1, 0], 2).is_err());
    assert!(LeafMap::from_owners(&[0, 0, 1], 2).is_ok());
}

/// The range reader refuses, before any program is derived, a map that
/// returns to an earlier leaf, a map of another length than the statement's
/// groups, and an empty map (a block of one range ships a one-card file);
/// and the coordinator's own check refuses a file under any other map than
/// its own, before deriving.
fn the_range_reader_refuses_a_bad_map_before_any_derivation() {
    let f = fixture();
    let groups = f.base.groups.len();
    let derived = || DERIVATIONS.with(std::cell::Cell::get);
    let mut interleaved = vec![0; groups];
    interleaved[1] = 1;
    let mut short = f.map.as_bytes().to_vec();
    short.pop();
    let file = join_file();
    let before = derived();
    for (map, why) in [
        (&interleaved[..], "one run"),
        (&short[..], "length"),
        (&[][..], "nonempty leaf map"),
    ] {
        let error =
            verify_file(&f.elf, f.base.statement(), &with_map(&file, groups, map)).unwrap_err();
        assert!(error.contains(why), "{map:?}: {error}");
    }
    assert!(
        BlockPartition::new(vec![(0..groups).collect()], groups).is_ok(),
        "coverage alone accepts one leaf"
    );
    let moved = with_map(&file, groups, moved_map(&f.map).as_bytes());
    assert!(
        check_range_shipment(
            f.elf.as_slice().into(),
            f.base.statement(),
            &f.map,
            &moved,
            PROFILE,
            None
        )
        .unwrap_err()
        .contains("disagrees with the coordinator's map")
    );
    assert_eq!(derived(), before, "nothing derived");
}

#[test]
fn the_join_stop_reads_both_leaves() {
    // The join's own stop reads both leaves' group counts.
    assert!(is_last_level(LevelStop::Groups(4), 1, 2 + 2));
    assert!(check_leaf_stop(LevelStop::Groups(4), 2 + 2).is_err());
    assert!(
        check_leaf_stop(LevelStop::Groups(3), 2 + 2).is_ok(),
        "the stop reads both leaves"
    );
}

/// Nextest starts a process for each test. Keep the base, leaves and join
/// caches alive across the checks for this shape.
#[test]
fn two_leaf_fixture_checks_bindings_and_files() {
    the_range_reader_refuses_a_bad_map_before_any_derivation();
    junk_points_are_refused_before_any_derivation_and_a_junk_body_after();
    a_cut_file_is_an_error_not_a_panic();
    the_join_refuses_a_tamper_in_every_lane_of_the_state();
    the_join_refuses_a_leaf_of_another_proof_of_the_same_block();
    the_join_refuses_a_leaf_of_another_block();
    the_join_refuses_a_root_changed_in_another_leafs_group();
    the_join_refuses_an_altered_share();
    the_join_refuses_no_carrier_and_two_carriers();
    the_join_refuses_leaf_proofs_in_another_order();
    the_join_refuses_todays_closed_level_1_as_a_leaf();
    a_group_proved_in_no_leaf_is_refused_at_the_public_entry();
    a_group_proved_in_two_leaves_is_refused_at_the_public_entry();
    a_file_is_refused_under_any_other_map();
    the_coordinators_check_refuses_what_the_public_verifier_refuses();
    a_weakened_leaf_program_from_a_worker_is_refused_before_publication();
    a_forged_leaf_is_refused_by_its_columns_digest_alone();
    each_leafs_points_are_its_own();
    every_leaf_and_the_join_are_bound_to_their_own_statement();
    a_range_plan_labels_each_group_by_its_leaf_and_place_in_it();
    each_leaf_refuses_groups_committed_under_another_label();
    a_file_whose_groups_carry_other_labels_is_refused_by_the_host_check();
    the_join_refuses_leaves_over_bases_of_other_labels();
    a_base_labelled_by_class_and_one_labelled_by_owner_are_not_read_as_each_other();
    a_malformed_leaf_proof_is_an_error_not_a_panic();
    a_join_with_either_format_pin_changed_is_refused();
    a_join_derived_with_the_greedy_lean_tail_is_refused();
    a_malformed_file_is_an_error_at_the_cluster_entry();
}

/// Junk where the point sets are is refused before any program is derived
/// (the public reader and the coordinator's check, with the same reason); a
/// junk final body, or the honest one cut short, is refused after the
/// derivation (the reader derives the chain before it decodes the final
/// proof); the honest file derives its chain once.
fn junk_points_are_refused_before_any_derivation_and_a_junk_body_after() {
    let f = fixture();
    let groups = f.base.groups.len();
    let derived = || DERIVATIONS.with(std::cell::Cell::get);
    let honest = join_file();
    let (_, points, body) = range_parts(&honest, groups);
    for junk in [&[][..], &[0xab; 64]] {
        let before = derived();
        let file = headers(f.map.as_bytes(), junk);
        let error = verify_file(&f.elf, f.base.statement(), &file).unwrap_err();
        assert_eq!(
            check_range_shipment(
                f.elf.as_slice().into(),
                f.base.statement(),
                &f.map,
                &file,
                PROFILE,
                None
            )
            .unwrap_err(),
            error
        );
        assert_eq!(derived(), before, "a program was derived for: {error}");
    }
    for junk in [&[][..], &[0xab; 64], &body[..body.len() - 1]] {
        let file = range_file(f.map.as_bytes(), &points, junk).unwrap();
        assert!(verify_file(&f.elf, f.base.statement(), &file).is_err());
    }
    let before = derived();
    verify_file(&f.elf, f.base.statement(), &honest).unwrap();
    assert_eq!(
        derived(),
        before + 1,
        "the honest file derives its chain once"
    );
}

/// The honest file cut in its header, its map, its points or its final
/// body: an error, never a panic.
fn a_cut_file_is_an_error_not_a_panic() {
    let f = fixture();
    let file = join_file();
    let map_at = LAST_FILE_HEADER + 1;
    for end in [
        LAST_FILE_HEADER - 1,
        map_at,
        map_at + f.map.as_bytes().len() / 2,
        map_at + f.map.as_bytes().len() + 2,
        file.len() - 1,
    ] {
        assert!(
            verify_file(&f.elf, f.base.statement(), &file[..end]).is_err(),
            "{end}"
        );
    }
}

fn the_join_refuses_a_tamper_in_every_lane_of_the_state() {
    let f = fixture();
    let layout = f.plan.child_layout();
    let honest = bindings(&layout, &f.words, BlockBindings::ALL).unwrap();
    assert_eq!(honest, f.words[0][..layout.total() - 1]);
    assert_eq!(layout.state_words, 2);
    for word in 0..2 {
        for lane in 0..4 {
            let mut tampered = f.words.clone();
            tampered[1][layout.state(word)][lane] += FE::from(1u64);
            refused_binding(&layout, &tampered, "state");
        }
    }
}

fn other_proof() -> &'static RangeBlock {
    static OTHER: OnceLock<RangeBlock> = OnceLock::new();
    OTHER.get_or_init(|| {
        let other = fixture_block("test_commit_split", &[0x22]);
        assert_eq!(other.2.as_ref(), Some(&fixture().map), "the same owners");
        other
    })
}

fn the_join_refuses_a_leaf_of_another_proof_of_the_same_block() {
    let f = fixture();
    let (elf, base, _) = other_proof();
    let other = plan_for(elf, base, Some(&f.map));
    assert_eq!(other.id(), f.plan.id());
    assert_ne!(f.base.proof.roots, base.proof.roots);
    let layout = f.plan.child_layout();
    let arena = block_leaf_arena(&other, base, 1).unwrap();
    let foreign_leaf = prove_leaf(&other, 1, &arena).unwrap();
    let [a, b] = leaves();
    assert_eq!(
        foreign_leaf.0.artifacts.program_id,
        b.0.artifacts.program_id
    );
    let children = [a.0.clone(), b.0.clone()];
    let join = join_program(&children, &layout).unwrap();
    assert!(run_join(&children, &[&a.1, &foreign_leaf.1], &join).is_err());
    let mut foreign = leaf_words(
        &other.leaf_program(1).unwrap(),
        &block_leaf_arena(&other, base, 1).unwrap(),
    );
    // Isolate the state check even when the other challenge set also moved
    // the numeric bus share.
    foreign[layout.sum()] = f.words[1][layout.sum()];
    refused_binding(&layout, &[f.words[0].clone(), foreign], "state");
}

fn the_join_refuses_a_leaf_of_another_block() {
    let f = fixture();
    let (elf, base, map) = fixture_block("test_commit_4", &[0x11]);
    let map = map.expect("two ranges with groups");
    assert_eq!(map.num_leaves(), 2);
    let other = plan_for(&elf, &base, Some(&map));
    assert_ne!(other.id(), f.plan.id());
    let layout = f.plan.child_layout();
    let arena = block_leaf_arena(&other, &base, 1).unwrap();
    let foreign_leaf = prove_leaf(&other, 1, &arena).unwrap();
    let a = &leaves()[0];
    let children = [a.0.clone(), foreign_leaf.0];
    let join = join_program(&children, &layout).unwrap();
    assert!(run_join(&children, &[&a.1, &foreign_leaf.1], &join).is_err());
    let foreign = leaf_words(
        &other.leaf_program(1).unwrap(),
        &block_leaf_arena(&other, &base, 1).unwrap(),
    );
    assert_eq!(foreign.len(), layout.total());
    assert!(
        bindings(
            &layout,
            &[f.words[0].clone(), foreign.clone()],
            BlockBindings::ALL
        )
        .is_err()
    );
    let mut isolated = f.words.clone();
    for half in 0..crate::lfm::block_node::ID_WORDS {
        isolated[1][layout.id(half)] = foreign[layout.id(half)];
    }
    refused_binding(&layout, &isolated, "id");
}

fn the_join_refuses_a_root_changed_in_another_leafs_group() {
    let f = fixture();
    let (_, other, _) = other_proof();
    let root = f
        .base
        .proof
        .roots
        .iter()
        .zip(&other.proof.roots)
        .position(|(a, b)| a != b)
        .expect("private input changes a root");
    let group = (0..f.base.groups.len())
        .find(|&g| (f.plan.root_start(g)..f.plan.root_start(g + 1)).contains(&root))
        .unwrap();
    let owner = f.map.as_bytes()[group] as usize;
    let leaf = 1 - owner;
    let mut arena = block_leaf_arena(&f.plan, &f.base, leaf).unwrap();
    let replacement =
        crate::lfm::proof_arena::commitment_words_for(&other.proof.roots[root], f.plan.wrap_hash());
    arena[0][2 * root..2 * root + 2].copy_from_slice(&replacement);
    let program = f.plan.leaf_program(leaf).unwrap();
    assert!(execute(&program, &arena).is_err());

    let other_plan = plan_for(&f.elf, other, Some(&f.map));
    let mut mixed = f.words.clone();
    mixed[leaf] = leaf_words(
        &other_plan.leaf_program(leaf).unwrap(),
        &block_leaf_arena(&other_plan, other, leaf).unwrap(),
    );
    mixed[leaf][f.plan.child_layout().sum()] = f.words[leaf][f.plan.child_layout().sum()];
    refused_binding(&f.plan.child_layout(), &mixed, "state");
}

fn the_join_refuses_an_altered_share() {
    let f = fixture();
    let layout = f.plan.child_layout();
    let mut changed = f.words.clone();
    changed[1][layout.sum()][0] += FE::from(1u64);
    refused_binding(&layout, &changed, "bus");
}

fn the_join_refuses_no_carrier_and_two_carriers() {
    let f = fixture();
    let layout = f.plan.child_layout();
    for (leaf, carrier) in [(0, false), (1, true)] {
        let program = leaf_program_as_carrier(&f.plan, leaf, carrier).unwrap();
        let mut words = f.words.clone();
        words[leaf] = leaf_words(&program, &block_leaf_arena(&f.plan, &f.base, leaf).unwrap());
        refused_binding(&layout, &words, "bus");
    }
}

type ProvedLeaf = (WlfmChild, WlfmProof);

fn leaves() -> &'static [ProvedLeaf; 2] {
    static LEAVES: OnceLock<[ProvedLeaf; 2]> = OnceLock::new();
    LEAVES.get_or_init(|| {
        let f = fixture();
        std::array::from_fn(|leaf| {
            prove_leaf(
                &f.plan,
                leaf,
                &block_leaf_arena(&f.plan, &f.base, leaf).unwrap(),
            )
            .unwrap()
        })
    })
}

fn run_join(
    children: &[WlfmChild],
    proofs: &[&WlfmProof],
    program: &LfmProgram,
) -> Result<(), String> {
    let arenas = children
        .iter()
        .zip(proofs)
        .map(|(child, proof)| wlfm_leg_arena(child, proof))
        .collect::<Result<Vec<_>, _>>()?;
    execute(program, &arenas)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

fn the_join_refuses_leaf_proofs_in_another_order() {
    let f = fixture();
    let [a, b] = leaves();
    let children = [a.0.clone(), b.0.clone()];
    let join = join_program(&children, &f.plan.child_layout()).unwrap();
    assert!(run_join(&children, &[&b.1, &a.1], &join).is_err());
    let reversed = [b.0.clone(), a.0.clone()];
    let mutant = join_program(&reversed, &f.plan.child_layout()).unwrap();
    assert!(
        run_join(&reversed, &[&b.1, &a.1], &mutant).is_ok(),
        "prover-controlled leg order"
    );
}

fn the_join_refuses_todays_closed_level_1_as_a_leaf() {
    let f = fixture();
    // Today's closed program, over a range base: its groups under the map's
    // labels, as the base committed them.
    let plan = plan_for(&f.elf, &f.base, None)
        .with_commit_labels(range_labels(Some(&f.map), f.map.as_bytes().len()).unwrap());
    let program = plan.closed_block_program().unwrap();
    let level = build_leaf_program(program, level_rounds(&plan), false, None).unwrap();
    let proof = prove_level(&level, &block_leaf_arena(&plan, &f.base, 0).unwrap()).unwrap();
    let closed = levels::child_of(&plan, &level);
    let other = leaves()[1].0.clone();
    assert!(
        join_program(&[closed.clone(), other.clone()], &f.plan.child_layout())
            .err()
            .unwrap()
            .contains("word count")
    );
    assert!(
        wlfm_leg_arena(&closed, &proof).is_ok(),
        "the same proof is an admissible ordinary leg"
    );
    let lied = WlfmChild {
        num_public_words: f.plan.child_layout().total(),
        ..closed
    };
    assert!(
        wlfm_leg_arena(&lied, &proof).is_err(),
        "padding the declared child layout does not pad its proof"
    );
}

fn mutant_join_file(plan: &WhirBlockPlan, leaves: [ProvedLeaf; 2], check: &str) -> Vec<u8> {
    let f = fixture();
    mutant_join_file_under(plan, &f.plan, &f.map, leaves, check)
}

/// A range file under `map` of `leaves` joined by a join of `plan`'s leaves
/// without the cross-child check `check` (its own verifier accepts it), its
/// top claims `honest`'s.
fn mutant_join_file_under(
    plan: &WhirBlockPlan,
    honest: &WhirBlockPlan,
    map: &LeafMap,
    leaves: [ProvedLeaf; 2],
    check: &str,
) -> Vec<u8> {
    let children = leaves.each_ref().map(|leaf| leaf.0.clone());
    let program = emit_join(&children, &plan.child_layout(), |b, legs, layout| {
        bind_and_publish_with(b, legs, layout, true, BlockBindings::without(check))
    })
    .unwrap();
    let (file, artifacts, proof) =
        range_file_of_program(plan, map, program, leaves.to_vec(), PROFILE).unwrap();
    verify_wlfm(&artifacts, &proof, &proof.public_words).expect("mutant verifier accepts");
    let top = proof.public_words.len() - 2 * super::super::wlfm_leg::DIGEST_PUBLIC_WORDS;
    assert!(top_claims(honest, &proof.public_words[..top]));
    file
}

fn refuse_coverage(duplicate: bool) {
    let f = fixture();
    let mut leaves = f.plan.partition().leaves().to_vec();
    if duplicate {
        let g = leaves[0][0];
        leaves[1].push(g);
    } else {
        let leaf = leaves
            .iter()
            .position(|groups| groups.len() >= 2)
            .expect("a leaf of two groups");
        leaves[leaf].pop();
    }
    assert!(BlockPartition::new(leaves.clone(), f.map.as_bytes().len()).is_err());
    let mutation = BlockPartition::unvalidated(leaves, f.map.as_bytes().len());
    let plan = plan_for(&f.elf, &f.base, Some(&f.map)).with_partition(mutation);
    let proofs = std::array::from_fn(|leaf| {
        prove_leaf(
            &plan,
            leaf,
            &block_leaf_arena(&plan, &f.base, leaf).unwrap(),
        )
        .unwrap()
    });
    let file = mutant_join_file(&plan, proofs, "bus");
    // The leaves of a partition that drops or repeats a group are other
    // programs, and so is their join: refused at their points' shapes, at the
    // final body's shape, or by the final proof over the honest leaves'
    // derived digests.
    let error = verify_file(&f.elf, f.base.statement(), &file)
        .expect_err("a partition that drops or repeats a group");
    println!("COVERAGE duplicate={duplicate}: refused: {error}");
}

fn a_group_proved_in_no_leaf_is_refused_at_the_public_entry() {
    refuse_coverage(false);
}

fn a_group_proved_in_two_leaves_is_refused_at_the_public_entry() {
    refuse_coverage(true);
}

/// The two-leaf fixture's range file at [`PROFILE`] and its join's proof.
fn join_proved() -> &'static (Vec<u8>, WlfmProof) {
    static JOIN: OnceLock<(Vec<u8>, WlfmProof)> = OnceLock::new();
    JOIN.get_or_init(|| {
        let f = fixture();
        let children: Vec<_> = leaves().iter().map(|(child, _)| child.clone()).collect();
        let program = join_program(&children, &f.plan.child_layout()).unwrap();
        let (file, _, proof) =
            range_file_of_program(&f.plan, &f.map, program, leaves().to_vec(), PROFILE).unwrap();
        (file, proof)
    })
}

fn join_file() -> Vec<u8> {
    join_proved().0.clone()
}

fn join_proof() -> &'static WlfmProof {
    &join_proved().1
}

fn a_file_is_refused_under_any_other_map() {
    let f = fixture();
    let groups = f.base.groups.len();
    let file = join_file();
    verify_file(&f.elf, f.base.statement(), &file).unwrap();
    check_range_shipment(
        f.elf.as_slice().into(),
        f.base.statement(),
        &f.map,
        &file,
        PROFILE,
        None,
    )
    .unwrap();
    assert!(
        levels::verify_blake3_block_compression(&f.elf, f.base.statement(), &file, PROFILE)
            .unwrap_err()
            .contains("version")
    );
    let moved = moved_map(&f.map);
    let altered = with_map(&file, groups, moved.as_bytes());
    // Under another map each leaf is another program bound to another
    // statement: refused at a leaf's points' shapes, at the final body's
    // shape, or by the final proof over the moved leaves' derived digests.
    let error =
        verify_file(&f.elf, f.base.statement(), &altered).expect_err("the file under another map");
    println!("MOVED MAP: refused: {error}");
    let before = DERIVATIONS.with(std::cell::Cell::get);
    assert!(
        check_range_shipment(
            f.elf.as_slice().into(),
            f.base.statement(),
            &f.map,
            &altered,
            PROFILE,
            None
        )
        .unwrap_err()
        .contains("disagrees with the coordinator's map")
    );
    assert_eq!(DERIVATIONS.with(std::cell::Cell::get), before);
}

/// The two-leaf fixture's file with one byte of its final body flipped,
/// halfway through the body's bytes.
fn join_file_with_a_flipped_proof_byte() -> Vec<u8> {
    let f = fixture();
    let (_, points, mut body) = range_parts(&join_file(), f.base.groups.len());
    let at = body.len() / 2;
    body[at] ^= 1;
    range_file(f.map.as_bytes(), &points, &body).unwrap()
}

/// The coordinator's check is the public verifier's derivation on the host
/// (no check reaches the card): the honest file is checked, and a file the
/// public verifier refuses (one byte of the join's proof flipped) is refused
/// with the public verifier's own reason.
fn the_coordinators_check_refuses_what_the_public_verifier_refuses() {
    let f = fixture();
    let flipped = join_file_with_a_flipped_proof_byte();
    let refused = verify_file(&f.elf, f.base.statement(), &flipped)
        .expect_err("the public verifier refuses the flipped file");
    let check = |file: &[u8]| {
        check_range_shipment(
            f.elf.as_slice().into(),
            f.base.statement(),
            &f.map,
            file,
            PROFILE,
            None,
        )
    };
    check(&join_file()).expect("the honest file is checked");
    assert_eq!(
        check(&flipped).expect_err("no file the public verifier refuses is checked"),
        refused
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU tier: independently derives the two-leaf fixture twice"]
fn two_leaf_card_artifacts_match_host() {
    let f = fixture();
    assert_card_artifacts_match_host(&f.elf, f.base.statement(), &f.map);
}

/// The worker's leaf (leaf 0: the first range's groups, none with a
/// prepared stack) proved as a program with its openings unchecked.
fn a_weakened_leaf_program_from_a_worker_is_refused_before_publication() {
    let f = fixture();
    let arena = block_leaf_arena(&f.plan, &f.base, 0).unwrap();
    let weak = prebuild_weakened_leaf(&f.plan, 0, Clock::default()).unwrap();
    let weak = prove_prebuilt_leaf(&f.plan, 0, weak, &arena, Clock::default()).unwrap();
    assert_ne!(
        weak.0.artifacts.program_id,
        leaves()[0].0.artifacts.program_id
    );
    let from_worker = crate::lfm::wlfm::LeafArtifacts::from_build(&weak.0.artifacts);
    let worker = WlfmChild {
        artifacts: from_worker
            .into_artifacts(level_rounds(&f.plan), weak.0.artifacts.bound)
            .unwrap(),
        ..weak.0
    };
    let file = range_file_of(
        &f.plan,
        &f.map,
        vec![(worker, weak.1), leaves()[1].clone()],
        PROFILE,
    )
    .expect("prover's join accepts the worker's own artifacts");
    // Its shape is another, and so is the join's over it: refused at leaf
    // 0's points against the derived leaf's tables, at the final body's
    // shape, or by the final proof over the derived leaf's digest.
    let err = check_range_shipment(
        f.elf.as_slice().into(),
        f.base.statement(),
        &f.map,
        &file,
        PROFILE,
        None,
    )
    .expect_err("no publishable file");
    println!("WEAKENED WORKER LEAF: refused: {err}");
}

/// Nextest starts a process for each test. Keep the base, leaves and join
/// caches alive across the checks for this shape.
#[test]
fn three_leaf_fixture_checks_digests_and_points() {
    each_of_three_leaves_proved_for_another_program_of_its_shape_is_refused_by_its_digest();
    three_leaves_refuse_a_tamper_in_the_last();
}

/// Leaf `leaf` of `base` proved as its program with one assertion weakened
/// ([`levels::forged_for_test`]), as the prover proves an honest leaf: executed in emission order,
/// its trace filled from its paged copy. Its shape is the honest leaf's.
#[cfg(not(feature = "blake2b-320"))]
fn prove_forged_leaf(plan: &WhirBlockPlan, base: &BlockWhirProof, leaf: usize) -> ProvedLeaf {
    use crate::lfm::designb_host::{PagedBy, v3_range_cuts};
    let (program, _, census) = range_leaf_program_deferred(plan, leaf, Clock::default()).unwrap();
    let forged = levels::forged_for_test(program);
    let cuts = v3_range_cuts(plan, leaf, PagedBy::Prover).unwrap();
    let paged = page_range_leaf(&forged, leaf, &census, cuts).unwrap();
    let bound = cluster_bounds(plan).unwrap().leaves[leaf];
    let level = build_leaf_program(paged, level_rounds(plan), true, Some(bound)).unwrap();
    let filled = levels::execute_level_filled_by(
        &forged,
        || Ok(&level.program),
        &block_leaf_arena(plan, base, leaf).unwrap(),
        level.build.artifacts.hasher,
    )
    .unwrap();
    let proof = prove_filled_level(&level, filled, Clock::default(), "leaf").unwrap();
    (leaf_child(plan, &level.build), proof)
}

/// [`prove_forged_leaf`] where no leaf is paged.
#[cfg(feature = "blake2b-320")]
fn prove_forged_leaf(plan: &WhirBlockPlan, base: &BlockWhirProof, leaf: usize) -> ProvedLeaf {
    let program = levels::forged_for_test(plan.leaf_program(leaf).unwrap());
    let bound = cluster_bounds(plan).unwrap().leaves[leaf];
    let level = build_leaf_program(program, level_rounds(plan), true, Some(bound)).unwrap();
    let proof = prove_level(&level, &block_leaf_arena(plan, base, leaf).unwrap()).unwrap();
    (leaf_child(plan, &level.build), proof)
}

/// ★ Each leaf of three in turn proved as its program with one assertion
/// weakened ([`levels::forged_for_test`]: the shape unchanged, so the same
/// identity under the same bound statement), beside the two honest leaves:
/// the join over them proves, and the file is refused by the final proof,
/// whose public words carry each leaf's columns digest as the host derives it
/// from the honest leaf at the file's points. The host's derivation is the
/// single binding of each leaf's program, at every leaf index; the join binds
/// none. (The label faults, another program of the same shape too, are the
/// two-leaf `a_file_whose_groups_carry_other_labels_is_refused_by_the_host_check`.)
fn each_of_three_leaves_proved_for_another_program_of_its_shape_is_refused_by_its_digest() {
    let (elf, base, map) = three_leaf_block(0x11);
    let map = map.clone().unwrap();
    let plan = plan_for(elf, base, Some(&map));
    let honest = proved_leaves(&plan, base);
    for leaf in 0..3 {
        let forged = prove_forged_leaf(&plan, base, leaf);
        assert_eq!(
            forged.0.artifacts.program_id, honest[leaf].0.artifacts.program_id,
            "leaf {leaf}: the same shape and statement, the same identity"
        );
        let mut proved = honest.clone();
        proved[leaf] = forged;
        let file = range_file_of(&plan, &map, proved, PROFILE)
            .unwrap_or_else(|e| panic!("leaf {leaf}: the join proves over a forged leaf: {e}"));
        let error = verify_file(elf, base.statement(), &file).unwrap_err();
        assert!(
            error.contains("the range wrap does not verify"),
            "leaf {leaf}: {error}"
        );
    }
    let file = range_file_of(&plan, &map, honest, PROFILE).unwrap();
    verify_file(elf, base.statement(), &file).expect("control: the honest leaves");
}

/// ★ Nothing public accepts a range file without the host's per-leaf
/// derivation, read from this module's source: its public functions and
/// methods are the ones listed (a new one is read and added here); each that
/// reports a file accepted reaches `check_range_compression`, which derives
/// every leaf on the host and its columns digest at the file's points before
/// the join is derived, and verifies the final proof, there or in design W's
/// `check_w_range`, against those derived digests (its public words are built
/// from them, never read from the file);
/// a [`VerifiedClusterFile`] is built by `check_shipment` alone, and the
/// unchecked entries return an [`UncheckedClusterFile`].
#[test]
fn every_public_acceptance_of_a_range_file_compares_each_leafs_digest() {
    let src = include_str!("cluster_levels.rs");
    let body = |name: &str| -> &str {
        let start = src
            .find(&format!("\nfn {name}("))
            .or_else(|| src.find(&format!("\npub fn {name}(")))
            .or_else(|| src.find(&format!("\npub(crate) fn {name}(")))
            .or_else(|| src.find(&format!("\npub(crate) fn {name}<")))
            .unwrap_or_else(|| panic!("fn {name}"));
        let end = start + src[start..].find("\n}\n").unwrap();
        &src[start..end]
    };
    let named = |prefix: &str| -> Vec<&str> {
        src.lines()
            .filter_map(|line| line.strip_prefix(prefix))
            .map(|rest| rest.split(['(', '<']).next().unwrap())
            .collect()
    };
    // No public entry: the range format is `BlockFormat::DEFAULT`, and the
    // range file's public verifiers are `BlockLevelsFile`'s.
    assert_eq!(named("pub fn "), Vec::<&str>::new());
    // Every other prove and verify entry is crate-private.
    let private = named("pub(crate) fn ");
    for entry in [
        "verify_range_compression",
        "check_shipment",
        "check_range_shipment",
        "prove_cluster_block_compression",
        "prove_cluster_block_compression_unchecked",
        "prove_cluster_attempt",
        "prove_range_compression_reference",
        "prove_range_compression_reference_unchecked",
    ] {
        assert!(private.contains(&entry), "{entry} is crate-private");
    }
    assert_eq!(
        named("    pub fn "),
        [
            "decode",
            "as_bytes",
            "num_leaves",
            "stage_clock",
            "into_parts",
            "into_archive_bytes",
            "stage_clock",
            "release_join_level",
            "contents",
            "to_archive_bytes",
        ]
    );
    for (function, call) in [
        ("verify_range_compression", "check_range_compression("),
        ("check_shipment", "check_range_shipment("),
        ("check_range_shipment", "check_range_compression("),
        ("prove_cluster_block_compression", "check_before_return("),
        (
            "prove_cluster_block_compression_unchecked",
            "prove_cluster_attempt(",
        ),
        ("prove_range_compression_reference", "check_before_return("),
        ("check_before_return", "check_shipment("),
        ("check_range_compression", "levels::shape_in_pieces("),
        // (No call's text, its parenthesis left out: `kc_replay_is_verifier_only` counts those.)
        ("check_range_compression", "= levels::keyed_shape"),
        ("check_range_compression", "range_leaf_from_keyed("),
        ("check_range_compression", "levels::fold_in_pieces("),
        ("check_range_compression", "check_w_range("),
    ] {
        assert!(
            body(function).contains(call),
            "{function} must contain `{call}`"
        );
    }
    let at = |text: &str, call: &str| text.find(call).unwrap_or_else(|| panic!("{call}"));
    let tight = body("check_range_compression");
    assert!(at(tight, "levels::shape_in_pieces(") < at(tight, "join_level("));
    // Data flow in the tight readers, comments and whitespace aside: every
    // derived digest (each leaf's, then each digested level's) goes into
    // `digests`, the final proof's public words are built from them and
    // decoded into it, and the final proof's verdict and its claim are both
    // acted on.
    let flat_of = |text: &str| -> String {
        text.lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .flat_map(str::split_whitespace)
            .collect::<Vec<_>>()
            .join(" ")
    };
    let flat = flat_of(tight);
    let leaves = "for d in derived { let (words, child) = d?; digests.extend(words); \
                  children.push(child); }";
    let to_w = "if w_on() { return check_w_range( &mut plan, &children, digests, &points, wire, \
                compression, tier_build.as_mut().map(|(out, chain)| (&mut **out, *chain)), &mut lap, ); }";
    // A second pass takes nothing of the first: each starts with no digest and no child.
    // (The call's name apart from its parenthesis: `kc_replay_is_verifier_only` counts those.)
    let pass = concat!(
        "levels::with_second_pass",
        "(kc, &statement, |kc| { let mut digests = Vec::new(); \
         let mut children = Vec::with_capacity(map.num_leaves());"
    );
    for anchor in [
        "words.extend( range_leaf_from_keyed(&plan, key, leaf, &keyed) .map_err(|error| \
         format!(\"range leaf {leaf}: {error}\"))?, );",
        "words.extend(paged_leaf_digest( &plan, leaf, bounds.leaves[leaf], &expanded, )?);",
        leaves,
        to_w,
        pass,
    ] {
        assert_eq!(
            flat.matches(anchor).count(),
            1,
            "check_range_compression: `{anchor}`"
        );
    }
    // Each leaf's digest is derived once on each path: the key's, or the fold's paged leaf (a
    // BLAKE2b-320 build: the fold's values).
    for derivation in [
        "range_leaf_from_keyed(",
        "paged_leaf_digest(",
        "digest_of_values(",
    ] {
        assert_eq!(flat.matches(derivation).count(), 1, "{derivation}");
    }
    // ★ Every final verification of this file, each held by the function it
    // sits in (a fourth, or one moved elsewhere, is read and added here): the
    // range join's chain, under design B change U and without it, and design
    // W's. Each one comes after the leaves' digests are in `digests`, builds
    // its own public words from `digests`, verifies against them and checks
    // the claim.
    let all = flat_of(src);
    let w = flat_of(body("check_w_range"));
    let mut held = 0;
    for (function, text, plan, artifacts) in [
        (
            "check_range_compression",
            &flat,
            "&plan",
            &["&final_artifacts", "&artifacts"][..],
        ),
        ("check_w_range", &w, "plan", &["&final_artifacts"][..]),
    ] {
        let calls: Vec<usize> = text.match_indices("verify_wlfm(").map(|(i, _)| i).collect();
        assert_eq!(
            calls.len(),
            artifacts.len(),
            "{function}: its verifications"
        );
        let mut from = match function {
            // Never before the loop that takes every leaf's derived digest.
            "check_range_compression" => at(text, leaves) + leaves.len(),
            _ => 0,
        };
        for (&call, artifacts) in calls.iter().zip(artifacts) {
            let words = format!(
                "let (words, state) = tight_public_words({plan}, &digests); let proof = \
                 decode_tight(wire, &TightShape::of({artifacts})?, words, state)?; \
                 lap.stamp(\"range decode final proof\"); "
            );
            assert!(
                from < call && text[from..call].ends_with(&words),
                "{function}: `verify_wlfm({artifacts}, ..)` reads no words of the derived digests"
            );
            // The shorter of the calls is on one line.
            let line = if function == "check_w_range" { "" } else { " " };
            let verdict = format!(
                "verify_wlfm({artifacts}, &proof, &proof.public_words){line}\
                 .map_err(range_wrap_refused)?; \
                 lap.stamp(\"range check final proof\"); if !top_claims({plan}, \
                 &proof.public_words[..plan.top_layout().total()]) {{ return Err("
            );
            assert!(
                text[call..].starts_with(&verdict),
                "{function}: the verdict and the claim of `verify_wlfm({artifacts}, ..)`"
            );
            from = call + verdict.len();
            held += 1;
        }
        // The derived digests are only ever added to: never replaced, cut or
        // taken between the leaves' derivation and the verification.
        for (i, _) in text.match_indices("digests") {
            let (before, after) = (&text[..i], &text[i..]);
            assert!(
                after.starts_with("digests.extend(")
                    || after.starts_with("digests.len()")
                    || before.ends_with(&format!("tight_public_words({plan}, &"))
                    || (before.ends_with("let mut ") && after.starts_with("digests = Vec::new();"))
                    || (before.ends_with("mut ")
                        && after.starts_with("digests: Vec<super::LfmWord>,"))
                    || before.ends_with("return check_w_range( &mut plan, &children, "),
                "{function}: `{}`",
                &text[i.saturating_sub(40)..(i + 40).min(text.len())]
            );
        }
    }
    assert_eq!(
        all.matches("verify_wlfm(").count(),
        held,
        "a final proof verified outside the functions read above"
    );
    // Design W's reader is reached from the one call above, so never without
    // the leaves' digests, and it adds each leaf's identity, then its wrap's.
    assert_eq!(all.matches("check_w_range(").count(), 2, "its fn and call");
    assert!(at(&flat, leaves) < at(&flat, to_w));
    assert_eq!(
        flat.matches("digests.extend(derive_digest_words(").count(),
        2
    );
    // A release's tier build verifies nothing: only `range_tier_built`, which
    // returns a tier and no acceptance, asks for it.
    let builds: Vec<usize> = all
        .match_indices("FileCheck::TierBuild { out: &mut")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(builds.len(), 1, "one tier build entry");
    assert!(
        flat_of(body("range_tier_built"))
            .contains("FileCheck::TierBuild { out: &mut out, chain, }")
    );
    // The release switch turns design W's reader on, never a check off: it is
    // crate-private (above) and only read where the reader is chosen and where
    // a release that has no W list yet covers no leaf (the reader then refuses
    // without the list).
    assert_eq!(all.matches("W_RELEASE").count(), 4, "its readers");
    for function in ["w_on", "w_list_file", "set_w_release"] {
        assert_eq!(
            body(function).matches("W_RELEASE.").count(),
            1,
            "{function}"
        );
    }
    assert!(w.contains("let list = w_list()?;"));
    assert_eq!(src.matches("Ok(VerifiedClusterFile {").count(), 1);
    assert!(body("check_shipment").contains("Ok(VerifiedClusterFile {"));
    for function in [
        "prove_cluster_block_compression_unchecked",
        "prove_cluster_attempt",
        "prove_range_compression_reference_unchecked",
    ] {
        assert!(
            body(function).contains("Result<UncheckedClusterFile<'elf>, String>"),
            "{function} returns an unchecked file"
        );
    }
}

#[test]
fn resident_retries_only_a_disconnected_transport_and_only_once() {
    let mut calls = 0;
    let refused = retry_disconnected(true, || {
        calls += 1;
        Err::<(), _>(crate::Error::Prover("input digest disagrees".into()))
    });
    assert!(refused.is_err());
    assert_eq!(calls, 1);

    let mut calls = 0;
    let disconnected = retry_disconnected(true, || {
        calls += 1;
        Err::<(), _>(crate::Error::ClusterTransport("peer closed".into()))
    });
    assert!(disconnected.is_err());
    assert_eq!(calls, 2);
}

/// Every word a verifying process might carry: each `LAMBDA_VM_CLUSTER*`
/// name written in the cluster's sources (prover, runner, the in-process
/// transport), every setting the coordinator forwards to its workers
/// ([`BUILD_SETTINGS`](crate::block_whir::cluster_tcp::BUILD_SETTINGS)), both
/// determinism words.
fn verifying_process_words() -> Vec<String> {
    const SOURCES: [&str; 9] = [
        include_str!("cluster_levels.rs"),
        include_str!("cluster_levels_tests.rs"),
        include_str!("../block_whir/cluster.rs"),
        include_str!("../block_whir/cluster/tcp.rs"),
        include_str!("../block_whir/cluster/range.rs"),
        include_str!("../block_whir/cluster/cut.rs"),
        include_str!("../block_whir/cluster/wire.rs"),
        include_str!("../cluster_runner.rs"),
        include_str!("../../../crypto/stark/src/multilinear_block/inproc.rs"),
    ];
    let mut words = std::collections::BTreeSet::new();
    for source in SOURCES {
        for (at, _) in source.match_indices("\"LAMBDA_VM_CLUSTER") {
            let name: String = source[at + 1..]
                .chars()
                .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                .collect();
            words.insert(name);
        }
    }
    words.extend(
        crate::block_whir::cluster_tcp::BUILD_SETTINGS
            .iter()
            .map(|word| word.to_string()),
    );
    words.extend(
        [
            "LAMBDA_VM_DETERMINISTIC_GRIND",
            "LAMBDA_VM_FIXED_TRACE_HASH",
        ]
        .map(String::from),
    );
    words.into_iter().collect()
}

/// What the public range verifier says of `file` in this process, and the
/// identities it derives for it: the plan's, each leaf program's and the
/// join's.
fn verifier_view(elf: &[u8], statement: BlockStatement<'_>, file: &[u8]) -> String {
    let verdict = match verify_file(elf, statement, file) {
        Ok(()) => "accepted".to_string(),
        Err(error) => format!("refused: {error}"),
    };
    let identities = (|| -> Result<String, String> {
        let body = compression_file_parts(file, PROFILE, CLUSTER_COMPRESSION_FILE_VERSION)?;
        let mut reader = Reader::new(body);
        let size = reader.length(statement.groups.len())?;
        let map = LeafMap::decode(reader.take(size)?, statement.groups.len())?;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let (plan, children, join) = derive_join(elf, &format, statement, &map, PROFILE, true)?;
        let leaves: Vec<_> = children
            .iter()
            .map(|child| format!("{:?}", child.artifacts.program_id))
            .collect();
        Ok(format!(
            "plan {:?} leaves {leaves:?} join {:?}",
            plan.id(),
            join.program_id
        ))
    })()
    .unwrap_or_else(|error| format!("no identities: {error}"));
    format!("VERIFIER VIEW {verdict} · {identities}")
}

/// ★ The verifying process's words move neither the public range verifier's
/// acceptance nor what it derives. The two-leaf fixture's file, verified in
/// three processes of this test binary: one with every word the verifier
/// might read removed ([`verifying_process_words`]), one with each set to
/// `1`, one with each set to `0`. Each says whether it accepts and the plan,
/// leaf and join identities it derives; the clean process accepts, and each
/// other says exactly what it says, or refuses naming one of the words.
#[test]
fn the_public_verifier_does_not_move_with_the_verifying_processs_words() {
    const TEST: &str = "lfm::cluster_levels::tests::the_public_verifier_does_not_move_with_the_verifying_processs_words";
    const CHILD: &str = "LV_VERIFY_WORDS_DIR";
    if let Some(dir) = std::env::var_os(CHILD) {
        let dir = std::path::PathBuf::from(dir);
        let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
        let mut statement = rkyv::util::AlignedVec::<16>::new();
        statement.extend_from_slice(&read("statement"));
        let statement =
            rkyv::from_bytes::<OwnedBlockStatement, rkyv::rancor::Error>(&statement).unwrap();
        println!(
            "{}",
            verifier_view(&read("elf"), statement.view(), &read("file"))
        );
        return;
    }
    let f = fixture();
    let dir = std::env::temp_dir().join(format!("lv-verify-words-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("elf"), &f.elf).unwrap();
    std::fs::write(
        dir.join("statement"),
        rkyv::to_bytes::<rkyv::rancor::Error>(&f.base.statement().to_owned()).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("file"), join_file()).unwrap();
    let words = verifying_process_words();
    for word in [
        "LAMBDA_VM_INROW_SIDES_PINNED",
        "LAMBDA_VM_DETERMINISTIC_GRIND",
    ] {
        assert!(words.iter().any(|w| w == word), "{word} in {words:?}");
    }
    let view = |value: Option<&str>| -> String {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env(CHILD, &dir);
        for word in &words {
            match value {
                Some(value) => command.env(word, value),
                None => command.env_remove(word),
            };
        }
        let output = command.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{value:?}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        // The view follows the child's own `test … ... ` prefix on its line.
        stdout
            .lines()
            .find_map(|line| line.find("VERIFIER VIEW ").map(|at| line[at..].to_string()))
            .unwrap_or_else(|| panic!("{value:?}: no view: {stdout}"))
    };
    let clean = view(None);
    println!("{clean}");
    assert!(
        clean.starts_with("VERIFIER VIEW accepted · plan "),
        "{clean}"
    );
    for value in ["1", "0"] {
        let seen = view(Some(value));
        println!("every word {value}: {seen}");
        if seen != clean {
            assert!(
                seen.starts_with("VERIFIER VIEW refused: ")
                    && words.iter().any(|word| seen.contains(word.as_str())),
                "every word {value}: moved without a refusal by name:\n{seen}\nclean:\n{clean}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// ★ Leaf 1 proved as its program with one assertion weakened
/// ([`levels::forged_for_test`]: the shape unchanged, so the same identity
/// under the same bound statement): the join over it proves and verifies on
/// its own, and only the digest the host derives for leaf 1 refuses the file
/// (the final proof's public words carry it). The same file's join, its
/// public words taken from its own proof in place of the host's derivation,
/// verifies: the derivation is load-bearing.
fn a_forged_leaf_is_refused_by_its_columns_digest_alone() {
    let f = fixture();
    let forged = prove_forged_leaf(&f.plan, &f.base, 1);
    assert_eq!(
        forged.0.artifacts.program_id,
        leaves()[1].0.artifacts.program_id,
        "the same shape and statement: the same identity"
    );
    let children = [leaves()[0].0.clone(), forged.0.clone()];
    let program = join_program(&children, &f.plan.child_layout()).unwrap();
    let (file, artifacts, join) = range_file_of_program(
        &f.plan,
        &f.map,
        program,
        vec![leaves()[0].clone(), forged],
        PROFILE,
    )
    .unwrap();
    verify_wlfm(&artifacts, &join, &join.public_words)
        .expect("the join verifies under its own published digests");
    let error = verify_file(&f.elf, f.base.statement(), &file).unwrap_err();
    assert!(error.contains("the range wrap does not verify"), "{error}");
}

/// Each leaf's points are read as that leaf's: swapped between leaves, one
/// short, one coordinate moved, or a leaf's set missing, the file is refused.
fn each_leafs_points_are_its_own() {
    use crate::tables::types::FEE;
    let f = fixture();
    let (_, points, body) = range_parts(&join_file(), f.base.groups.len());
    let verify = |points: &LeafPoints| {
        let file = range_file(f.map.as_bytes(), points, &body)?;
        verify_file(&f.elf, f.base.statement(), &file)
    };
    verify(&points).expect("the honest points");
    let mut swapped = points.clone();
    swapped.swap(0, 1);
    assert!(
        verify(&swapped).is_err(),
        "leaf 0's points filed as leaf 1's"
    );
    let mut short = points.clone();
    short[0].pop();
    let error = verify(&short).unwrap_err();
    assert!(error.contains("range leaf 0"), "{error}");
    let mut moved = points.clone();
    moved[1][0][0] += FEE::one();
    let error = verify(&moved).unwrap_err();
    assert!(error.contains("the range wrap does not verify"), "{error}");
    let mut missing = points.clone();
    missing.pop();
    assert!(verify(&missing).is_err(), "a point set a leaf");
}

/// The two bound statements: one a leaf, one for the join, each another
/// under another map or index; the derived leaves carry their own and the
/// join its own.
fn every_leaf_and_the_join_are_bound_to_their_own_statement() {
    let f = fixture();
    let bounds = cluster_bounds(&f.plan).unwrap();
    assert_eq!(bounds.leaves.len(), 2);
    assert_ne!(bounds.leaves[0], bounds.leaves[1]);
    assert!(!bounds.leaves.contains(&bounds.join));
    assert!(!bounds.leaves.contains(f.plan.id()) && bounds.join != *f.plan.id());
    for (leaf, (child, _)) in leaves().iter().enumerate() {
        assert_eq!(child.artifacts.prep, WlfmPrep::Digested);
        assert_eq!(child.artifacts.bound, Some(bounds.leaves[leaf]));
        assert!(child.artifacts.stacks.is_empty());
    }
    let moved = moved_map(&f.map);
    let other = cluster_bounds(&plan_for(&f.elf, &f.base, Some(&moved))).unwrap();
    assert!(other.leaves.iter().all(|b| !bounds.leaves.contains(b)));
    assert_ne!(other.join, bounds.join);
}

/// ★ Each group's commit-time label under a range map comes from the map alone:
/// its leaf and its index among that leaf's groups. No two groups of a map
/// share a label. A plan with no range map labels every group by its slot
/// class and its rank in it, whatever partition cuts its leaves; a group no
/// class admits (a range's groups are cut by owner, not by the slot plan) by
/// its rank among such groups. Those labels are distinct too.
fn a_range_plan_labels_each_group_by_its_leaf_and_place_in_it() {
    use stark::multilinear_block::group_label;
    let label = |leaf, local| group_label(leaf, local).unwrap();
    let decoded = |bytes: &[u8]| LeafMap::decode(bytes, bytes.len());
    assert_eq!(
        range_labels(Some(&decoded(&[0, 0, 0, 1, 1, 2]).unwrap()), 6).unwrap(),
        [
            label(0, 0),
            label(0, 1),
            label(0, 2),
            label(1, 0),
            label(1, 1),
            label(2, 0)
        ]
    );
    // One leaf has no map: each label is the group's index.
    assert_eq!(range_labels(None, 5).unwrap(), [0, 1, 2, 3, 4]);
    let map = decoded(&[0u8, 0, 1, 1, 2, 3, 3, 3, 4, 5, 6, 7]).unwrap();
    let labels = range_labels(Some(&map), 12).unwrap();
    let distinct: std::collections::BTreeSet<_> = labels.iter().collect();
    assert_eq!(distinct.len(), labels.len(), "{map:?}");
    // Labels are derived from a decoded map only: an interleaved map (a leaf
    // returning after another) is refused before any label, and a map of
    // another length than the statement's groups yields none.
    assert!(decoded(&[0, 1, 0, 2, 1, 0, 3, 2]).is_err());
    assert!(range_labels(Some(&map), 11).is_err());
    let f = fixture();
    let labels = range_labels(Some(&f.map), f.map.as_bytes().len()).unwrap();
    let groups = f.base.groups.len();
    assert!((0..groups).all(|g| f.plan.commit_label(g) == labels[g]));
    assert!(
        (0..groups).any(|g| f.plan.commit_label(g) != g),
        "leaf 1's groups are labelled off their places"
    );
    use crate::block_whir::slot_plan::{class_label, frame_classes};
    let one = plan_for(&f.elf, &f.base, None);
    let opts = crate::lfm::proof::block_base_options_under(&BlockFormat::DEFAULT.zf);
    let frame =
        crate::block_whir::block_frame(f.base.statement(), &f.elf, &opts, &BlockFormat::DEFAULT)
            .expect("the fixture's frame");
    let classes = frame_classes(&frame);
    assert_eq!(classes.len(), groups);
    for (g, class) in classes.iter().enumerate() {
        let rank = classes[..g].iter().filter(|c| *c == class).count();
        let label = class.map_or(Some(rank), |class| class_label(class, rank));
        assert_eq!(Some(one.commit_label(g)), label, "group {g}, {class:?}");
    }
    let distinct: std::collections::BTreeSet<_> =
        (0..groups).map(|g| one.commit_label(g)).collect();
    assert_eq!(distinct.len(), groups, "{classes:?}");
}

/// The label faults the refusal tests run, each with the leaves that hold a
/// mislabelled group (so refuse the base).
const LABEL_FAULTS: [(LabelFault, [bool; 2]); 3] = [
    (LabelFault::MovedSlot, [false, true]),
    (LabelFault::SwappedLeaves, [true, true]),
    (LabelFault::Swapped, [true, true]),
];

/// The fixture's block with its groups committed under `fault`'s labels by
/// the one-process range reference: it proves and seals, and its statement
/// is the fixture's; only the labels its commit-time points were drawn
/// under are not the map's (`ByPlace`: the default block verifier's labels,
/// each group's slot class and rank).
fn mislabelled(fault: LabelFault) -> &'static BlockWhirProof {
    static BASES: [OnceLock<BlockWhirProof>; 4] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let slot = match fault {
        LabelFault::MovedSlot => 0,
        LabelFault::SwappedLeaves => 1,
        LabelFault::Swapped => 2,
        LabelFault::ByPlace => 3,
    };
    BASES[slot].get_or_init(|| {
        let previous = LABEL_FAULT.with(|f| f.replace(Some(fault)));
        let (elf, base, map) = fixture_block("test_commit_split", &[0x11]);
        LABEL_FAULT.with(|f| f.set(previous));
        let f = fixture();
        assert_eq!(map.as_ref(), Some(&f.map), "the same owners");
        assert_eq!(plan_for(&elf, &base, Some(&f.map)).id(), f.plan.id());
        base
    })
}

/// The fixture's plan with the labels `fault` committed its groups under:
/// the programs of a prover that labelled them so.
fn mislabelled_plan(fault: LabelFault) -> WhirBlockPlan {
    let f = fixture();
    let owners: Vec<usize> = f.map.as_bytes().iter().map(|&b| usize::from(b)).collect();
    let labels = fault.apply(
        &range_labels(Some(&f.map), f.map.as_bytes().len()).unwrap(),
        &owners,
    );
    plan_for(&f.elf, mislabelled(fault), Some(&f.map)).with_commit_labels(labels)
}

fn run_leaf(
    plan: &WhirBlockPlan,
    base: &BlockWhirProof,
    leaf: usize,
) -> Result<(), crate::lfm::executor::LfmExecError> {
    execute(
        &plan.leaf_program(leaf).unwrap(),
        &block_leaf_arena(plan, base, leaf).unwrap(),
    )
    .map(drop)
}

/// ★ Labels, the leaf program: each leaf replays its groups' commit-time
/// transcripts under the labels it derives from the map, as program
/// constants. A group of the second owner moved to the first owner's next
/// local slot is refused by leaf 1, whose group it is, and leaf 0 runs; the
/// two owners' leaf indices swapped, or one group of each under the other's
/// label, are refused by both leaves. Controls: the honest base runs in both,
/// and each mislabelled base runs in every leaf of the programs of its own
/// labels, so the labels alone refuse it.
fn each_leaf_refuses_groups_committed_under_another_label() {
    let f = fixture();
    for leaf in 0..2 {
        run_leaf(&f.plan, &f.base, leaf).expect("the honest base");
    }
    for (fault, refused) in LABEL_FAULTS {
        let base = mislabelled(fault);
        let own = mislabelled_plan(fault);
        for (leaf, refused) in refused.into_iter().enumerate() {
            assert_eq!(
                run_leaf(&f.plan, base, leaf).is_err(),
                refused,
                "{fault:?}: leaf {leaf}"
            );
            run_leaf(&own, base, leaf)
                .unwrap_or_else(|e| panic!("{fault:?}: leaf {leaf} under its own labels: {e:?}"));
        }
    }
}

/// ★ Labels, the host check: a leaf proved as the program of the labels its
/// groups were committed under has the honest leaf's identity (its shape and
/// bound statement), so the join over it proves, and verifies under the
/// digests its own proof publishes; the file is refused by the final proof
/// over the digests the host derives from the map's labels: that derivation
/// refuses a prover's own labels. Every fault, and the coordinator's shipment
/// check refuses each the same way.
fn a_file_whose_groups_carry_other_labels_is_refused_by_the_host_check() {
    let f = fixture();
    for (fault, _) in LABEL_FAULTS {
        let base = mislabelled(fault);
        let own = mislabelled_plan(fault);
        let proved = proved_leaves(&own, base);
        for (leaf, (child, _)) in proved.iter().enumerate() {
            assert_eq!(
                child.artifacts.program_id,
                leaves()[leaf].0.artifacts.program_id,
                "{fault:?}: the same shape and statement, the same identity"
            );
        }
        let children: Vec<_> = proved.iter().map(|(child, _)| child.clone()).collect();
        let program = join_program(&children, &f.plan.child_layout()).unwrap();
        let (file, artifacts, join) =
            range_file_of_program(&f.plan, &f.map, program, proved, PROFILE)
                .expect("the join proves over leaves of one base");
        verify_wlfm(&artifacts, &join, &join.public_words)
            .unwrap_or_else(|e| panic!("{fault:?}: the join under its own digests: {e}"));
        let error = verify_file(&f.elf, base.statement(), &file).unwrap_err();
        assert!(
            error.contains("the range wrap does not verify"),
            "{fault:?}: {error}"
        );
        let shipped = check_range_shipment(
            f.elf.as_slice().into(),
            base.statement(),
            &f.map,
            &file,
            PROFILE,
            None,
        )
        .expect_err("no publishable file");
        assert_eq!(shipped, error, "{fault:?}");
    }
}

/// Labels, the join: it reads no label, but it binds its leaves to one base
/// (each leaf publishes the state after the block's front, every root and
/// answer, and the answers were drawn under the labels). For every fault, a
/// leaf over the mislabelled base beside a leaf over the honest base is
/// refused by that binding alone; two leaves over the same mislabelled base
/// pass every binding (the host check refuses their file, above).
fn the_join_refuses_leaves_over_bases_of_other_labels() {
    let f = fixture();
    let layout = f.plan.child_layout();
    for (fault, _) in LABEL_FAULTS {
        let base = mislabelled(fault);
        let own = mislabelled_plan(fault);
        let words: Vec<_> = (0..2)
            .map(|leaf| {
                leaf_words(
                    &own.leaf_program(leaf).unwrap(),
                    &block_leaf_arena(&own, base, leaf).unwrap(),
                )
            })
            .collect();
        bindings(&layout, &words, BlockBindings::ALL)
            .unwrap_or_else(|e| panic!("{fault:?}: leaves of one base: {e}"));
        let mut mixed = vec![f.words[0].clone(), words[1].clone()];
        // Isolate the state check: the other challenge set also moves the
        // numeric bus share.
        mixed[1][layout.sum()] = f.words[1][layout.sum()];
        refused_binding(&layout, &mixed, "state");
    }
}

/// ★ The same witness in the same group order, committed under the block
/// verifier's labels (a range proof of the base alone: the default format, each
/// group by its slot class and rank) and by owner (range levels): the same
/// statement and the same roots, other answers. Each is accepted by its own
/// verifier and refused by the other's: the default block verifier accepts the
/// class-labelled base and refuses the owner-labelled one; the range leaves run
/// the owner-labelled base (and its range file verifies) and refuse the
/// class-labelled one at both leaves: a class label is at least 2^24 and below
/// 2^32, a leaf's is below the 1,024 groups of a block (leaf 0) or at least
/// 2^32. Their files are told apart by version
/// (`range_and_default_readers_refuse_other_versions_before_derivation`).
fn a_base_labelled_by_class_and_one_labelled_by_owner_are_not_read_as_each_other() {
    let f = fixture();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let verdict = |base: &BlockWhirProof| {
        crate::block_whir::verify_block_whir_traced(
            base,
            &f.elf,
            &opts,
            &format,
            VerifierChecks::ALL,
        )
        .map_err(|e| format!("error: {e}"))?
        .map_err(|refusal| format!("refused: {refusal:?}"))
    };
    let by_class = mislabelled(LabelFault::ByPlace);
    assert_eq!(by_class.groups, f.base.groups, "the same group order");
    assert_eq!(by_class.proof.roots, f.base.proof.roots, "the same witness");
    assert_ne!(by_class.commit_ood, f.base.commit_ood, "other points");
    // By class: its own verifier accepts, the range leaves refuse.
    verdict(by_class).expect("the default verifier reads a base labelled by class");
    for leaf in 0..2 {
        assert!(
            run_leaf(&f.plan, by_class, leaf).is_err(),
            "leaf {leaf} refuses groups labelled by class"
        );
    }
    // By owner: the range leaves and file accept, the default verifier refuses.
    for leaf in 0..2 {
        run_leaf(&f.plan, &f.base, leaf).expect("the range leaves read labels by owner");
    }
    verify_file(&f.elf, f.base.statement(), &join_file()).expect("its range file verifies");
    assert!(
        verdict(&f.base).is_err(),
        "the default verifier refuses a base labelled by owner"
    );
}

fn a_malformed_leaf_proof_is_an_error_not_a_panic() {
    let f = fixture();
    let [_, (child, proof)] = leaves();
    for part in ["roots", "answers", "chains", "rounds"] {
        let mut malformed = proof.clone();
        match part {
            "roots" => {
                malformed.proof.roots.pop().unwrap();
            }
            "answers" => {
                malformed.commit_ood.pop().unwrap();
            }
            "chains" => {
                malformed.proof.columns[0].polys.clear();
            }
            "rounds" => {
                malformed.proof.columns[0].polys[0].rounds.clear();
            }
            _ => unreachable!(),
        }
        assert!(wlfm_leg_arena(child, &malformed).is_err(), "{part}");
    }
    let program = leaf_program_with(&f.plan, 1, LeafChecks::ALL).unwrap();
    let arena = block_leaf_arena(&f.plan, &f.base, 1).unwrap();
    assert_eq!(leaf_words(&program, &arena), f.words[1]);
}

/// test_ecrec's three ECREC calls in windows of 32 cycles: the first call
/// before cycle 160, the second and third after it.
const ECREC_CUTS: [usize; 1] = [5];

fn ecrec_options() -> BlockOptions {
    let mut options = options();
    options.window_log2 = Some(5);
    options.max_rows.cpu = 64;
    options
}

/// test_ecrec's base cut at [`ECREC_CUTS`] by the one-process range
/// reference under the default format, its ECREC tables tampered so (`None`: honest),
/// and its block verifier's verdict with `checks` (a refusal's reason, or an
/// error before the checks). The caller holds the ECREC forgery lock.
fn ecrec_base_verdict(
    tamper: Option<crate::block_whir::EcrecTamper>,
    checks: &[VerifierChecks],
) -> Vec<Result<(), String>> {
    let elf = crate::test_utils::asm_elf_bytes(ECREC_PROGRAM);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let previous = crate::block_whir::ECREC_TAMPER.with(|t| t.replace(tamper));
    // The default block verifier reads each group under its place: the base
    // is committed so, not by owner as a range file's.
    let labels = LABEL_FAULT.with(|f| f.replace(Some(LabelFault::ByPlace)));
    let proved = prove_range_reference(
        &elf,
        &[],
        &opts,
        &format,
        &ecrec_options(),
        &ECREC_CUTS,
        Clock::default(),
    );
    LABEL_FAULT.with(|f| f.set(labels));
    crate::block_whir::ECREC_TAMPER.with(|t| t.set(previous));
    let (base, _, (map, _)) = proved.expect("the range reference proves what it built");
    assert_eq!(base.table_counts.ecrec, 2, "an ECREC table in each range");
    assert_eq!(
        map.expect("two ranges, two leaves").partition.num_leaves(),
        2
    );
    base_verdicts(&elf, &base, &format, checks)
}

/// A base under the default block verifier's labels, checked by the
/// default block verifier with each of `checks`: a refusal's reason, or an
/// error before the checks.
fn base_verdicts(
    elf: &[u8],
    base: &BlockWhirProof,
    format: &BlockFormat,
    checks: &[VerifierChecks],
) -> Vec<Result<(), String>> {
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    checks
        .iter()
        .map(|&checks| {
            crate::block_whir::verify_block_whir_traced(base, elf, &opts, format, checks)
                .map_err(|e| format!("error: {e}"))?
                .map_err(|refusal| format!("refused: {refusal:?}"))
        })
        .collect()
}

/// test_ecrec cut at [`ECREC_CUTS`] by the one-process range reference, each
/// group labelled by its owner as a range file's, its ECREC tables tampered
/// so (`None`: honest): the ELF, the base and its plan under the two-leaf
/// map. The caller holds the ECREC forgery lock.
fn ecrec_range_block(
    tamper: Option<crate::block_whir::EcrecTamper>,
) -> (Vec<u8>, BlockWhirProof, WhirBlockPlan) {
    let elf = crate::test_utils::asm_elf_bytes(ECREC_PROGRAM);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let previous = crate::block_whir::ECREC_TAMPER.with(|t| t.replace(tamper));
    let proved = prove_range_reference(
        &elf,
        &[],
        &opts,
        &format,
        &ecrec_options(),
        &ECREC_CUTS,
        Clock::default(),
    );
    crate::block_whir::ECREC_TAMPER.with(|t| t.set(previous));
    let (base, _, (map, _)) = proved.expect("the range reference proves what it built");
    let map = map.expect("two ranges, two leaves");
    assert_eq!(map.num_leaves(), 2);
    let plan = plan_for(&elf, &base, Some(&map));
    (elf, base, plan)
}

const ECREC_PROGRAM: &str = "test_ecrec";

/// ★ A run cut into two ranges that each hold an ECREC call states two ECREC
/// tables, and its base verifies. The control of the three tampers below.
///
/// Mutation: ECREC left at one table in a block and the range assembly
/// refuses the count.
#[test]
#[ignore = "GPU tier: a two-range base of test_ecrec"]
fn two_ecrec_tables_from_two_ranges_verify() {
    let _free = crate::tables::trace_builder::ecrec_forge_free();
    assert_eq!(ecrec_base_verdict(None, &[VerifierChecks::ALL]), [Ok(())]);
}

/// ★ A bn254 run cut into two ranges, each holding calls
/// (`bn_chain_crosses_shard_and_cluster`, its cluster half): test_bn254_mul
/// in windows of 4 cycles cut after 5 windows (its first two calls, one with
/// steps, in the first range; the other five in the second) states a call
/// table and a step table a range, each range's chains in its own tables,
/// and its base verifies: the chain's, the tickets', the calls' and the
/// words' buses balance over the whole block, across the cut.
#[test]
fn bn254_calls_in_two_ranges_verify() {
    use crate::call_tables::CallTable;
    let elf = crate::test_utils::asm_elf_bytes("test_bn254_mul");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let labels = LABEL_FAULT.with(|f| f.replace(Some(LabelFault::ByPlace)));
    let proved = prove_range_reference(
        &elf,
        &[],
        &opts,
        &format,
        &options(),
        &[5],
        Clock::default(),
    );
    LABEL_FAULT.with(|f| f.set(labels));
    let (base, _, (map, _)) = proved.expect("the range reference proves what it built");
    assert_eq!(
        map.expect("two ranges, two leaves").partition.num_leaves(),
        2
    );
    assert_eq!(
        base.statement().call_tables,
        &[[CallTable::Bn254Steps.id(), 2], [CallTable::Bn254.id(), 2]][..],
        "a step table and a call table a range"
    );
    assert_eq!(
        base_verdicts(&elf, &base, &format, &[VerifierChecks::ALL]),
        [Ok(())]
    );
}

/// T4 (D-ROUTE2-BLAKE2B 4.2): BLAKE2B calls in two ranges. test_blake2b
/// (five calls of 70 rounds, one every five cycles) in windows of 4 cycles
/// cut after 5 windows states a call table and a round table a range, and its
/// base verifies under the default format: the rounds' chain bus (51), the
/// calls' and the words' buses balance over the whole block, across the cut,
/// with the cluster path's labels. Ignored in CI: the range reference takes
/// no deviations, so BLAKE2B_ROUND's host admission reads the host's memory
/// target, which a small CI runner's (5.6 GiB) refuses; it runs on a host of
/// 32 GiB or more.
#[test]
#[ignore = "host tier: BLAKE2B_ROUND's admission needs a host over the base's 32 GiB"]
fn blake2b_calls_in_two_ranges_verify() {
    use crate::call_tables::CallTable;
    let elf = crate::test_utils::asm_elf_bytes("test_blake2b");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let labels = LABEL_FAULT.with(|f| f.replace(Some(LabelFault::ByPlace)));
    let proved = prove_range_reference(
        &elf,
        &[],
        &opts,
        &format,
        &options(),
        &[5],
        Clock::default(),
    );
    LABEL_FAULT.with(|f| f.set(labels));
    let (base, _, (map, _)) = proved.expect("the range reference proves what it built");
    assert_eq!(
        map.expect("two ranges, two leaves").partition.num_leaves(),
        2
    );
    assert_eq!(
        base.statement().call_tables,
        &[
            [CallTable::Blake2b.id(), 2],
            [CallTable::Blake2bRound.id(), 2]
        ][..],
        "a call table and a round table a range"
    );
    assert_eq!(
        base_verdicts(&elf, &base, &format, &[VerifierChecks::ALL]),
        [Ok(())]
    );
}

/// ★ JUMPDEST calls in two ranges: test_jumpdest in windows of 4 cycles cut
/// after 4 windows (its first two calls in the first range, the other two
/// in the second) states a JUMPDEST table and a step table a range (each
/// range's lanes look up its own step table), and its base verifies: the
/// calls', the chains', the lookups' and the words' buses balance over the
/// whole block, across the cut.
#[test]
fn jumpdest_calls_in_two_ranges_verify() {
    use crate::call_tables::CallTable;
    let elf = crate::test_utils::asm_elf_bytes("test_jumpdest");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let labels = LABEL_FAULT.with(|f| f.replace(Some(LabelFault::ByPlace)));
    let proved = prove_range_reference(
        &elf,
        &[],
        &opts,
        &format,
        &options(),
        &[4],
        Clock::default(),
    );
    LABEL_FAULT.with(|f| f.set(labels));
    let (base, _, (map, _)) = proved.expect("the range reference proves what it built");
    assert_eq!(
        map.expect("two ranges, two leaves").partition.num_leaves(),
        2
    );
    assert_eq!(
        base.statement().call_tables,
        &[
            [CallTable::Jumpdest.id(), 2],
            [CallTable::JumpdestStep.id(), 2]
        ][..],
        "a JUMPDEST table and a step table a range"
    );
    assert_eq!(
        base_verdicts(&elf, &base, &format, &[VerifierChecks::ALL]),
        [Ok(())]
    );
}

/// A tamper of the two-range ECREC layout, proved over:
/// refused by the full verifier, and accepted with the bus balance switched
/// off, so that check is what refuses it (each group's local balance holds
/// either way).
fn refused_ecrec_tamper(tamper: crate::block_whir::EcrecTamper) {
    let unbalanced = VerifierChecks {
        balance: false,
        ..VerifierChecks::ALL
    };
    let verdicts = ecrec_base_verdict(Some(tamper), &[VerifierChecks::ALL, unbalanced]);
    println!("ECREC TAMPER {tamper:?}: {verdicts:?}");
    assert_eq!(
        verdicts[0],
        Err("refused: Proof(BusImbalance)".to_string()),
        "{tamper:?}"
    );
    assert_eq!(
        verdicts[1],
        Ok(()),
        "{tamper:?}: only the bus balance refuses it"
    );
}

/// ★ A call the CPU made in the second range with no ECREC row there (its
/// row made padding) is refused.
#[test]
#[ignore = "GPU tier: a two-range base of test_ecrec"]
fn an_ecrec_call_with_its_row_dropped_is_refused() {
    let _free = crate::tables::trace_builder::ecrec_forge_free();
    refused_ecrec_tamper(crate::block_whir::EcrecTamper::DropRow);
}

/// ★ A wrong key in the second ECREC table (a call's row keyed one CPU step
/// later) is refused.
#[test]
#[ignore = "GPU tier: a two-range base of test_ecrec"]
fn a_wrong_key_in_the_second_ecrec_table_is_refused() {
    let _free = crate::tables::trace_builder::ecrec_forge_free();
    refused_ecrec_tamper(crate::block_whir::EcrecTamper::WrongKey);
}

/// ★ The control of the forged-ECREC refusals on the range levels: test_ecrec
/// cut at [`ECREC_CUTS`] (an ECREC call in each range) proves through the
/// range levels, untampered: both leaves execute over its base, the file is
/// two leaves' (a range file of a two-leaf map), and the public verifier
/// accepts it.
#[test]
#[ignore = "GPU tier: the range levels of test_ecrec"]
fn test_ecrec_range_levels_at_the_ecrec_cuts_verify() {
    let _free = crate::tables::trace_builder::ecrec_forge_free();
    let (elf, base, plan) = ecrec_range_block(None);
    assert_eq!(base.table_counts.ecrec, 2, "an ECREC table in each range");
    for leaf in 0..2 {
        run_leaf(&plan, &base, leaf).unwrap_or_else(|e| panic!("leaf {leaf}: {e:?}"));
    }
    let (statement, file) =
        prove_range_compression_reference(&elf, &[], &ecrec_options(), &ECREC_CUTS, PROFILE)
            .expect("the range levels prove test_ecrec")
            .into_parts();
    let (map, _, _) = range_parts(&file, statement.groups.len());
    assert_eq!(map.num_leaves(), 2, "two leaves");
    assert_eq!(
        rkyv::to_bytes::<rkyv::rancor::Error>(&statement)
            .unwrap()
            .as_slice(),
        rkyv::to_bytes::<rkyv::rancor::Error>(&base.statement().to_owned())
            .unwrap()
            .as_slice(),
        "the file's statement is the base's"
    );
    verify_file(&elf, statement.view(), &file)
        .expect("the public verifier accepts the untampered file");
}

/// ★ A forged second ECREC table: its first call row states another
/// recovered key.
/// - The default block verifier refuses the base at its constraint check (`BatchMismatch`); with that check off, the bus
///   balance refuses it (the key is written to memory and received on
///   ECDAS); with both off it is accepted. So those two checks refuse it.
/// - The range levels: leaf 0 executes over the forged base, and leaf 1, the
///   second range's, refuses its groups (a failed equality assert in a
///   W-LFM program executes as a division by zero); the range reference
///   makes no file, stopped by that assert. The control, the same guest
///   through the same path untampered:
///   [`test_ecrec_range_levels_at_the_ecrec_cuts_verify`].
#[test]
#[ignore = "GPU tier: a two-range base of test_ecrec"]
fn a_wrong_recovered_key_in_the_second_ecrec_table_is_refused() {
    let _free = crate::tables::trace_builder::ecrec_forge_free();
    let tamper = crate::block_whir::EcrecTamper::WrongRecoveredKey;
    let unconstrained = VerifierChecks {
        constraint: false,
        ..VerifierChecks::ALL
    };
    let unchecked = VerifierChecks {
        balance: false,
        ..unconstrained
    };
    {
        let verdicts = ecrec_base_verdict(
            Some(tamper),
            &[VerifierChecks::ALL, unconstrained, unchecked],
        );
        println!("ECREC TAMPER {tamper:?}: {verdicts:?}");
        assert_eq!(
            verdicts,
            [
                Err("refused: Proof(BatchMismatch)".to_string()),
                Err("refused: Proof(BusImbalance)".to_string()),
                Ok(()),
            ]
        );
    }
    let (elf, base, plan) = ecrec_range_block(Some(tamper));
    run_leaf(&plan, &base, 0).expect("leaf 0 holds no forged row");
    let refused = run_leaf(&plan, &base, 1).expect_err("leaf 1 holds the forged table");
    println!("ECREC TAMPER leaf 1: {refused:?}");
    assert!(
        matches!(
            refused,
            crate::lfm::executor::LfmExecError::DivByZero { .. }
        ),
        "{refused:?}"
    );
    let previous = crate::block_whir::ECREC_TAMPER.with(|t| t.replace(Some(tamper)));
    let file = prove_range_compression_reference(&elf, &[], &ecrec_options(), &ECREC_CUTS, PROFILE);
    crate::block_whir::ECREC_TAMPER.with(|t| t.set(previous));
    let error = file.err().expect("no range file of a forged ECREC table");
    println!("ECREC TAMPER range levels: {error}");
    // Leaf 1's own failed assert, at the same address.
    assert_eq!(
        error,
        format!("the program does not execute: {refused:?}"),
        "the range levels stop at leaf 1"
    );
}

/// ★ Under the word memory format (the tables are ECREC_W's): a call with a
/// row in both ECREC_W tables (the first range's row, its `BAIL` with it,
/// copied into the second's padding) is refused by the bus balance, and only
/// by it.
#[test]
#[ignore = "GPU tier: a two-range base of test_ecrec"]
fn an_ecrec_w_row_in_both_tables_is_refused() {
    let _free = crate::tables::trace_builder::ecrec_forge_free();
    refused_ecrec_tamper(crate::block_whir::EcrecTamper::RowInBoth);
}

const CALLS_PROGRAM: &str = "calls_in_two_ranges";

/// calls_in_two_ranges cut at window `cut` by the one-process range
/// reference, the first range's SHA-256 count one over when `over`
/// ([`crate::block_whir::SHA256_COUNT_OVER`]), each group labelled by its
/// place when `by_place` (a base the default block verifier reads) and by its
/// owner otherwise (a range file's).
fn calls_range_block(cut: usize, over: bool, by_place: bool) -> RangeBlock {
    let elf = crate::test_utils::asm_elf_bytes(CALLS_PROGRAM);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let previous = crate::block_whir::SHA256_COUNT_OVER.with(|o| o.replace(over));
    let labels = LABEL_FAULT.with(|f| f.replace(by_place.then_some(LabelFault::ByPlace)));
    let proved = prove_range_reference(
        &elf,
        &[],
        &opts,
        &format,
        &options(),
        &[cut],
        Clock::default(),
    );
    LABEL_FAULT.with(|f| f.set(labels));
    crate::block_whir::SHA256_COUNT_OVER.with(|o| o.set(previous));
    let (base, _, (map, _)) = proved.expect("the range reference proves what it built");
    (elf, base, map)
}

/// ★ A SHA-256 count the coordinator's agreement check passes and the
/// verifiers refuse. The first range of calls_in_two_ranges states its
/// SHA-256 call tables and sends its count one over
/// ([`crate::block_whir::SHA256_COUNT_OVER`]), at cut 9 (a call on each side)
/// and at cut 18 (every call in the first range: the terminal range takes the
/// block's one SHA256_K from that count). The block's SHA256_K then holds one
/// compression more than the rounds look up, on every row.
/// - The base: the default block verifier's bus balance refuses it
///   (`BusImbalance`), and with the balance off accepts it. Control: the
///   honest base verifies.
/// - The range levels: each leaf executes over the base (SHA256_K's bus is
///   global, no leaf's own check); the join's zero assert on the leaves' bus
///   sum refuses their words, and only it; the range reference makes no file
///   (the join's failed assert executes as a division by zero).
/// - The public verifier of a range file (cut 9): the file whose join leaves
///   that assert out, the only join that proves over these leaves, is refused
///   at the join's proof.
#[test]
#[ignore = "GPU tier: two-range bases and range levels of calls_in_two_ranges"]
fn a_sha256_count_the_coordinator_passes_is_refused_by_the_verifiers() {
    let unbalanced = VerifierChecks {
        balance: false,
        ..VerifierChecks::ALL
    };
    let format = crate::block_whir::BlockFormat::DEFAULT;
    for cut in [9, 18] {
        let verdicts = |over: bool, checks: &[VerifierChecks]| {
            let (elf, base, map) = calls_range_block(cut, over, true);
            assert_eq!(map.map(|map| map.num_leaves()), Some(2), "cut {cut}");
            base_verdicts(&elf, &base, &format, checks)
        };
        assert_eq!(
            verdicts(false, &[VerifierChecks::ALL]),
            [Ok(())],
            "cut {cut}"
        );
        let over = verdicts(true, &[VerifierChecks::ALL, unbalanced]);
        println!("SHA256 COUNT OVER cut {cut}: {over:?}");
        assert_eq!(
            over,
            [Err("refused: Proof(BusImbalance)".to_string()), Ok(())],
            "cut {cut}"
        );

        let (elf, base, map) = calls_range_block(cut, true, false);
        let map = map.expect("two ranges, two leaves");
        let plan = plan_for(&elf, &base, Some(&map));
        let words: Vec<_> = (0..2)
            .map(|leaf| {
                leaf_words(
                    &plan.leaf_program(leaf).unwrap(),
                    &block_leaf_arena(&plan, &base, leaf).unwrap(),
                )
            })
            .collect();
        refused_binding(&plan.child_layout(), &words, "bus");
        let previous = crate::block_whir::SHA256_COUNT_OVER.with(|o| o.replace(true));
        let file = prove_range_compression_reference(&elf, &[], &options(), &[cut], PROFILE);
        crate::block_whir::SHA256_COUNT_OVER.with(|o| o.set(previous));
        let error = file
            .err()
            .expect("no range file of a SHA-256 count one over");
        println!("SHA256 COUNT OVER cut {cut} range levels: {error}");
        assert!(
            error.starts_with("the program does not execute: DivByZero"),
            "cut {cut}: {error}"
        );
        if cut == 9 {
            let leaves = std::array::from_fn(|leaf| {
                prove_leaf(&plan, leaf, &block_leaf_arena(&plan, &base, leaf).unwrap()).unwrap()
            });
            let file = mutant_join_file_under(&plan, &plan, &map, leaves, "bus");
            let error = verify_file(&elf, base.statement(), &file).unwrap_err();
            println!("SHA256 COUNT OVER cut {cut} public verifier: {error}");
            assert!(error.contains("the range wrap does not verify"), "{error}");
        }
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", sha2::Sha256::digest(bytes))
}

// The archive pin runs under deterministic settings even when the ordinary
// test-security suite was started without them.
fn deterministic_pin_process(test: &str) -> bool {
    if super::pin_process::deterministic() {
        return false;
    }
    super::pin_process::run_alone(test);
    true
}

#[test]
fn the_pin_process_fails_when_its_child_runs_no_test() {
    use super::pin_process::one_test_passed;
    let ran = "running 1 test\ntest a::b ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; \
               0 measured; 3707 filtered out; finished in 1.00s\n";
    assert!(one_test_passed(ran));
    let none = "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; \
                3708 filtered out; finished in 0.00s\n";
    assert!(!one_test_passed(none));
    let two = ran.replace("1 passed", "2 passed");
    assert!(!one_test_passed(&two));
    let missing = std::panic::catch_unwind(|| {
        super::pin_process::run_alone("lfm::cluster_levels::tests::no_test_has_this_name")
    });
    assert!(missing.is_err(), "a child that ran no test passed the pin");
}

#[test]
fn two_leaf_program_ids_are_pinned() {
    if deterministic_pin_process("lfm::cluster_levels::tests::two_leaf_program_ids_are_pinned") {
        return;
    }
    let f = fixture();
    super::pin_process::check_pinned_elf(&f.elf);
    let builds: Vec<_> = (0..2)
        .map(|leaf| build_leaf(&f.plan, leaf, true).unwrap().build)
        .collect();
    let children = builds
        .iter()
        .map(|build| leaf_child(&f.plan, build))
        .collect::<Vec<_>>();
    // Each leaf's instruction columns, where its groups' labels are (program
    // constants): the ids hold none, so a label change moves these pins
    // alone. Control: leaf 1 with one group moved to leaf 0's next slot.
    let columns: Vec<_> = builds
        .iter()
        .map(|build| columns_digest(&build.artifacts))
        .collect();
    let owners: Vec<usize> = f.map.as_bytes().iter().map(|&b| usize::from(b)).collect();
    let moved =
        plan_for(&f.elf, &f.base, Some(&f.map)).with_commit_labels(LabelFault::MovedSlot.apply(
            &range_labels(Some(&f.map), f.map.as_bytes().len()).unwrap(),
            &owners,
        ));
    assert_ne!(
        columns_digest(&build_leaf(&moved, 1, true).unwrap().build.artifacts),
        columns[1],
        "a moved label moves leaf 1's columns"
    );
    assert_eq!(
        columns,
        [
            "ef5d84f62b03efe8f34f3d29f5b695eaff2587e358a00aa413dd0d179a6aca69",
            "cf4c8248916d191446ac3c5551d0e10993d9a9f6b7c3bfa1e585cc8a4ad95001",
        ]
    );
    // The shipped join: the default profile's stop and last level, as the
    // range file's verifier derives it.
    let join = join_level(
        &children,
        &f.plan.child_layout(),
        ProofCompression::DEFAULT.stop(),
        ProofCompression::DEFAULT.last(),
        level_rounds(&f.plan),
        true,
        Some(cluster_bounds(&f.plan).unwrap().join),
    )
    .unwrap();
    let ids = children
        .iter()
        .map(|c| c.artifacts.program_id)
        .chain([join.build.artifacts.program_id])
        .map(|id| {
            id.iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        ids,
        [
            "59bf9b9ec639ed29e738906b3594397a33f66defe415caa8820cd9b42ecb7c1a",
            "3879389052951b4c8a029553e2f93678e84a4329ceb2276757c16922d5222833",
            "8cd105a18c6aef0242316191382ccd3b1f776c73ff72b00af2d623cc20e81497",
        ]
    );
    // No leaf and no join carries `LFM_HASH`: no W-LFM program has a hash row.
    for artifacts in children
        .iter()
        .map(|c| &c.artifacts)
        .chain([&join.build.artifacts])
    {
        let airs = artifacts.airs();
        let names: Vec<String> = airs
            .air_refs()
            .iter()
            .map(|air| air.name().to_string())
            .collect();
        assert!(!names.iter().any(|n| n == "LFM_HASH"), "{names:?}");
    }
}

/// ★ A block with calls, pinned: calls_in_two_ranges cut at window 9 (a
/// SHA-256, a 256-bit and a field call on each side: two tables of each kind,
/// the worker's SHA-256 count added into the coordinator's SHA256_K) and at
/// window 18 (every call in the first range: the terminal range takes the
/// block's one SHA256_K in its last global group). For each cut, in order:
/// the archived statement (its call-table list included), and the two
/// leaves' and the join's program ids (the join at the pinned last level),
/// once the two-leaf range file of the cut verifies.
#[test]
fn calls_blocks_statements_programs_and_files_are_pinned() {
    if deterministic_pin_process(
        "lfm::cluster_levels::tests::calls_blocks_statements_programs_and_files_are_pinned",
    ) {
        return;
    }
    let elf = crate::test_utils::asm_elf_bytes(CALLS_PROGRAM);
    super::pin_process::check_pinned_calls_elf(&elf);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let mut observed = Vec::new();
    for cut in [9, 18] {
        let (statement, file) =
            prove_range_compression_reference(&elf, &[], &options(), &[cut], PROFILE)
                .unwrap()
                .into_parts();
        verify_file(&elf, statement.view(), &file)
            .unwrap_or_else(|e| panic!("cut {cut}: the public verifier refuses the file: {e}"));
        let (map, _, _) = range_parts(&file, statement.groups.len());
        assert_eq!(map.num_leaves(), 2, "cut {cut}");
        let plan = cluster_plan(&elf, &opts, &format, statement.view(), None, Some(&map)).unwrap();
        let children: Vec<_> = (0..2)
            .map(|leaf| leaf_child(&plan, &build_leaf(&plan, leaf, true).unwrap().build))
            .collect();
        let join = join_level(
            &children,
            &plan.child_layout(),
            LevelStop::DEFAULT,
            LAST,
            level_rounds(&plan),
            true,
            Some(cluster_bounds(&plan).unwrap().join),
        )
        .unwrap();
        observed.push(digest(
            &rkyv::to_bytes::<rkyv::rancor::Error>(&statement).unwrap(),
        ));
        observed.extend(
            children
                .iter()
                .map(|c| c.artifacts.program_id)
                .chain([join.build.artifacts.program_id])
                .map(|id| {
                    id.iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>()
                }),
        );
    }
    assert_eq!(
        observed,
        [
            // cut 9: the archived statement
            "d8421a4742f0372365d0c82c3ccd5779226ad5e7888798cdb4807450ff2b9405",
            // cut 9: leaf 0, leaf 1, the join
            "d8386dc9b703ad6b1bb5eb264582f6d801db3116b99def561ba2d63aa4a3a516",
            "642df25d1da88044a0c767eb0461e47c133271e0a170053bbc19ca6381b6c765",
            "31c9e377591dee0dda9b51dd98c355ad50de9cf0d9decb16c8d721cbf95823d6",
            // cut 18: the archived statement
            "106984457e613cdfd8bec3f7f76066315bfe542af67566ee748f9ffb765dd4ee",
            // cut 18: leaf 0, leaf 1, the join
            "2dd613d7eaac66dc66b353ed64718b33358209024a64d518713f69fc67251a51",
            "ca4012e8d24b5d31e39bf62a2d52d782bcf24a98bc4568b74ffa891157e8a065",
            "9e788de518a40124e52ae2af8330f6d23b51728730dff25e38c9f2c42da29aaf",
        ]
    );
}

/// A digest of a derived level's instruction columns: per table its column
/// count, per column its length and every value.
fn columns_digest(artifacts: &crate::lfm::wlfm::WlfmArtifacts) -> String {
    let mut words = Vec::new();
    for table in &artifacts.evaluated {
        words.push(table.len() as u64);
        for column in table {
            words.push(column.evals().len() as u64);
            words.extend(column.evals().iter().map(|value| value.canonical()));
        }
    }
    digest(
        &words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn proved_leaves(plan: &WhirBlockPlan, base: &BlockWhirProof) -> Vec<ProvedLeaf> {
    (0..plan.partition().num_leaves())
        .map(|leaf| prove_leaf(plan, leaf, &block_leaf_arena(plan, base, leaf).unwrap()).unwrap())
        .collect()
}

/// The range reader refuses a file of any other version (the retired range
/// files 0x81 and 0x82 among them), profile, wire code or magic before any
/// program is derived, and the default reader refuses the range file and the
/// retired range files by their version. RED target: the version check of
/// `last_level::compression_file_parts`.
#[test]
fn range_and_default_readers_refuse_other_versions_before_derivation() {
    use crate::lfm::last_level::{
        CLUSTER_LAST_FILE_VERSION, LAST_FILE_VERSION_COMPRESSION, LAST_FILE_VERSION_POINTS,
    };

    let f = fixture();
    let file = join_file();
    verify_file(&f.elf, f.base.statement(), &file).unwrap();
    let with = |at: usize, byte: u8| {
        let mut other = file.clone();
        other[at] = byte;
        other
    };
    let cases: [(Vec<u8>, String); 9] = [
        (
            with(4, LAST_FILE_VERSION),
            format!("LVLF version 1, expected version {CLUSTER_COMPRESSION_FILE_VERSION}"),
        ),
        (
            with(4, LAST_FILE_VERSION_POINTS),
            format!("LVLF version 4, expected version {CLUSTER_COMPRESSION_FILE_VERSION}"),
        ),
        (
            with(4, LAST_FILE_VERSION_COMPRESSION),
            format!(
                "LVLF version {LAST_FILE_VERSION_COMPRESSION}, expected version {CLUSTER_COMPRESSION_FILE_VERSION}"
            ),
        ),
        (
            with(4, CLUSTER_LAST_FILE_VERSION),
            format!("LVLF version 129, expected version {CLUSTER_COMPRESSION_FILE_VERSION}"),
        ),
        (
            with(4, CLUSTER_POINTS_FILE_VERSION),
            format!("LVLF version 130, expected version {CLUSTER_COMPRESSION_FILE_VERSION}"),
        ),
        (
            with(5, ProofCompression::Two.code()),
            "LVLF compression level 2, expected 1".into(),
        ),
        (with(5, 9), "unknown proof compression level 9".into()),
        (with(6, 2), "LVLF wire code 2, expected tight (3)".into()),
        (with(0, b'X'), "missing LVLF compression header".into()),
    ];
    for (other, why) in cases {
        let before = DERIVATIONS.with(std::cell::Cell::get);
        let error = verify_file(&f.elf, f.base.statement(), &other).unwrap_err();
        assert!(error.contains(&why), "{why}: {error}");
        assert_eq!(DERIVATIONS.with(std::cell::Cell::get), before);
    }
    let range_version = if cfg!(feature = "designb-v3") {
        0xb8
    } else if cfg!(feature = "canon-tiers") {
        0xbb
    } else {
        0xba
    };
    assert_eq!(CLUSTER_COMPRESSION_FILE_VERSION, range_version);
    assert_eq!(CLUSTER_LAST_FILE_VERSION, 0x81);
    let error = levels::verify_blake3_block_compression(&f.elf, f.base.statement(), &file, PROFILE)
        .unwrap_err();
    assert!(
        error.contains(&format!("LVLF version {CLUSTER_COMPRESSION_FILE_VERSION}, expected version {LAST_FILE_VERSION_COMPRESSION}")),
        "{error}"
    );
    for version in [CLUSTER_LAST_FILE_VERSION, CLUSTER_POINTS_FILE_VERSION] {
        let error = levels::verify_blake3_block_compression(
            &f.elf,
            f.base.statement(),
            &with(4, version),
            PROFILE,
        )
        .unwrap_err();
        assert!(
            error.contains(&format!(
                "LVLF version {version}, expected version {LAST_FILE_VERSION_COMPRESSION}"
            )),
            "{error}"
        );
    }
}

fn a_join_with_either_format_pin_changed_is_refused() {
    use crate::block_whir::{B3Rounds, block_format_tag};

    let f = fixture();
    let default = BlockFormat::DEFAULT;
    let proof = join_proof();
    let verdict = |format: &BlockFormat| {
        derive_join(&f.elf, format, f.base.statement(), &f.map, PROFILE, true).and_then(
            |(_, _, join)| {
                verify_wlfm(&join, proof, &proof.public_words).map_err(|err| err.to_string())
            },
        )
    };
    verdict(&default).expect("the join verifies under the range format");
    let default_tag = block_format_tag(&default);
    for format in [
        BlockFormat {
            b3_rounds: B3Rounds::Whir {
                shrink: 2,
                caps_by_q: true,
            },
            ..default
        },
        BlockFormat {
            group_polys: 3,
            ..default
        },
    ] {
        assert_ne!(
            block_format_tag(&format),
            default_tag,
            "mutation kept the default format tag"
        );
        assert!(verdict(&format).is_err(), "accepted under {format:?}");
    }
}

/// The range path cuts its lean tables with the folded tail, in the leaves
/// and in the join. Programs derived with the greedy cut in either place
/// have other shapes, and the join's proof does not verify against them.
fn a_join_derived_with_the_greedy_lean_tail_is_refused() {
    let f = fixture();
    let proof = join_proof();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let plan_with = |greedy: bool| {
        let mut plan = cluster_plan(
            &f.elf,
            &opts,
            &format,
            f.base.statement(),
            None,
            Some(&f.map),
        )
        .unwrap();
        plan.greedy_lean_tail = greedy;
        plan
    };
    let (folded, greedy) = (plan_with(false), plan_with(true));
    let leaves = folded.partition().num_leaves();
    let shapes = |plan: &WhirBlockPlan| {
        (0..leaves)
            .map(|leaf| B3lShape::of_program(&plan.leaf_program(leaf).unwrap()))
            .collect::<Vec<_>>()
    };
    assert_ne!(
        shapes(&folded),
        shapes(&greedy),
        "the fixture's leaves meet the tail rule"
    );
    let children = |plan: &WhirBlockPlan| {
        (0..leaves)
            .map(|leaf| leaf_child(plan, &build_leaf(plan, leaf, true).unwrap().build))
            .collect::<Vec<_>>()
    };
    let join_with = |children: &[WlfmChild], greedy: bool| {
        let program = join_program(children, &folded.child_layout())
            .unwrap()
            .with_greedy_lean_tail(greedy);
        let shape = B3lShape::of_program(&program);
        let level = levels::build_level_bound(
            program,
            level_rounds(&folded),
            true,
            (PROFILE.stop(), 2),
            PROFILE.last(),
            Some(cluster_bounds(&folded).unwrap().join),
        )
        .unwrap();
        let verdict = verify_wlfm(&level.build.artifacts, proof, &proof.public_words);
        (shape, verdict.is_ok())
    };
    let honest = children(&folded);
    let (folded_join, accepted) = join_with(&honest, false);
    assert!(accepted, "the join verifies against its own derivation");
    let (greedy_join, accepted) = join_with(&honest, true);
    assert_ne!(folded_join, greedy_join, "the join meets the tail rule");
    assert!(!accepted, "accepted under a greedy join");
    let (_, accepted) = join_with(&children(&greedy), false);
    assert!(!accepted, "accepted over greedy leaves");
}

/// test_commit_split cut at windows 2 and 4 (three ranges, three leaves)
/// with private input `input`.
fn three_leaf_block(input: u8) -> &'static RangeBlock {
    static BLOCKS: [OnceLock<RangeBlock>; 2] = [OnceLock::new(), OnceLock::new()];
    BLOCKS[usize::from(input != 0x11)].get_or_init(|| {
        let block = fixture_block_cut("test_commit_split", &[input], &[2, 4]);
        assert_eq!(block.2.as_ref().map(LeafMap::num_leaves), Some(3));
        block
    })
}

fn three_leaves_refuse_a_tamper_in_the_last() {
    let (elf, base, map) = three_leaf_block(0x11);
    let map = map.clone().unwrap();
    let plan = plan_for(elf, base, Some(&map));
    assert_eq!(plan.partition().num_leaves(), 3);
    let layout = plan.child_layout();
    let words: Vec<_> = (0..3)
        .map(|leaf| {
            leaf_words(
                &plan.leaf_program(leaf).unwrap(),
                &block_leaf_arena(&plan, base, leaf).unwrap(),
            )
        })
        .collect();
    let honest = bindings(&layout, &words, BlockBindings::ALL).unwrap();
    assert_eq!(honest, words[0][..layout.total() - 1]);
    let mut tampers = Vec::new();
    for word in 0..2 {
        for lane in 0..4 {
            tampers.push((layout.state(word), lane, "state"));
        }
    }
    for half in 0..crate::lfm::block_node::ID_WORDS {
        tampers.push((layout.id(half), 0, "id"));
    }
    tampers.push((layout.sum(), 0, "bus"));
    for (index, lane, check) in tampers {
        let mut tampered = words.clone();
        tampered[2][index][lane] += FE::from(1u64);
        refused_binding(&layout, &tampered, check);
    }
    // Whole proofs: the last leaf proved for another proof of the block.
    let (other_elf, other_base, other_map) = three_leaf_block(0x22);
    assert_eq!(other_map.as_ref(), Some(&map), "the same owners");
    let other = plan_for(other_elf, other_base, Some(&map));
    assert_eq!(other.id(), plan.id());
    let proved = proved_leaves(&plan, base);
    let foreign = prove_leaf(&other, 2, &block_leaf_arena(&other, other_base, 2).unwrap()).unwrap();
    let children: Vec<_> = proved.iter().map(|leaf| leaf.0.clone()).collect();
    let join = join_program(&children, &layout).unwrap();
    run_join(
        &children,
        &[&proved[0].1, &proved[1].1, &proved[2].1],
        &join,
    )
    .expect("three honest leaves");
    assert!(run_join(&children, &[&proved[0].1, &proved[1].1, &foreign.1], &join).is_err());
}

fn many_groups() -> &'static RangeBlock {
    static MANY: OnceLock<RangeBlock> = OnceLock::new();
    MANY.get_or_init(|| fixture_block_cut("all_instructions_64", &[], &[1, 2, 3, 4, 5, 6, 7]))
}

#[test]
fn eight_leaves_are_accepted() {
    let (elf, base, map) = many_groups();
    let groups = base.groups.len();
    assert!(groups >= MAX_CLUSTER_LEAVES, "{groups} groups");
    let map = map.clone().expect("eight ranges with groups");
    let plan = plan_for(elf, base, Some(&map));
    assert_eq!(plan.partition().num_leaves(), MAX_CLUSTER_LEAVES);
    let file = range_file_of(&plan, &map, proved_leaves(&plan, base), PROFILE).unwrap();
    verify_file(elf, base.statement(), &file).unwrap();
    let altered = with_map(&file, groups, moved_map(&map).as_bytes());
    assert!(verify_file(elf, base.statement(), &altered).is_err());
}

/// Trailing bytes after the final body, and the body under every other wire
/// code: an error at the range entry.
fn a_malformed_file_is_an_error_at_the_cluster_entry() {
    let f = fixture();
    let verify = |file: &[u8]| verify_file(&f.elf, f.base.statement(), file);
    let file = join_file();
    verify(&file).unwrap();
    for extra in [&[0u8][..], &[0xff; 64]] {
        let mut long = file.clone();
        long.extend_from_slice(extra);
        assert!(verify(&long).is_err(), "{} trailing bytes", extra.len());
    }
    for wire in [0u8, 1, 2, 255] {
        let mut other = file.clone();
        other[6] = wire;
        assert!(
            verify(&other).is_err(),
            "a tight body read as encoding {wire}"
        );
    }
}

/// Range mode has no one-leaf file: the first range always owns its cycles'
/// groups and the last range the finishing tables', so even a first range
/// that runs every cycle ships two leaves. One active owner would ship a
/// one-card file.
#[test]
fn a_range_that_runs_every_cycle_still_ships_two_leaves() {
    let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
    let checks = FILE_CHECKS.with(std::cell::Cell::get);
    let shipped = prove_range_compression_reference(&elf, &[], &options(), &[64], PROFILE).unwrap();
    assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 1);
    assert_eq!(shipped.file[4], CLUSTER_COMPRESSION_FILE_VERSION);
    let (map, _, _) = range_parts(&shipped.file, shipped.statement.groups.len());
    assert_eq!(map.partition.num_leaves(), 2);
    verify_file(&elf, shipped.statement.view(), &shipped.file).expect("the cluster entry accepts");
    assert!(
        levels::verify_blake3_block_compression(
            &elf,
            shipped.statement.view(),
            &shipped.file,
            PROFILE
        )
        .unwrap_err()
        .contains("version")
    );
    let (map, order) = LeafMap::from_owners(&[1, 1, 1], 3).unwrap();
    assert!(map.is_none());
    assert_eq!(order, [1]);
}

/// Every lean and LFM chunk height of a worker's stated shapes.
fn rows_mut<'a>(
    chunks: &'a mut [Vec<usize>],
    lean: &'a mut B3lShape,
) -> impl Iterator<Item = &'a mut usize> {
    chunks.iter_mut().flatten().chain(
        lean.rounds
            .iter_mut()
            .chain(&mut lean.heads)
            .chain(&mut lean.muxes)
            .chain(&mut lean.caps)
            .chain(&mut lean.cap_reads),
    )
}

type Reshape = fn(&mut usize, &mut [bool; 3], &mut Vec<Vec<usize>>, &mut B3lShape);

/// Shapes a hostile worker may state for its leaf; the first is the honest
/// leaf's shapes with placeholder prepared roots.
fn hostile_reshapes() -> [(&'static str, Reshape); 5] {
    [
        ("placeholder prepared roots", |_, _, _, _| {}),
        ("one row a table", |_, _, chunks, lean| {
            rows_mut(chunks, lean).for_each(|n| *n = 1)
        }),
        ("the tallest table", |_, _, chunks, lean| {
            rows_mut(chunks, lean)
                .for_each(|n| *n = 1 << crate::multilinear_prove::MAX_STATED_TABLE_VARS)
        }),
        ("the most chunks", |_, _, chunks, lean| {
            let rows = rows_mut(chunks, lean).count();
            chunks[0] = vec![2; 4096 - rows + chunks[0].len()];
        }),
        ("every chip", |_, chips, _, _| *chips = [true; 3]),
    ]
}

/// Shapes no W-LFM leaf has, each refused by the shapes alone (an error, not
/// a panic), with the refusal's text where one check owns it: two `LFM_HASH`
/// instances (the count describes no table and is in the id, so one AIR set
/// would have two ids), a stated `LFM_HASH` table (one LFM table more than
/// the set has), and each retired optional chip's bit set alone (RED target:
/// the frame's chip-bit check in `LeafArtifacts::shaped`).
fn refused_reshapes() -> [(&'static str, Reshape, Option<&'static str>); 5] {
    const CHIPS: &str = "states the optional chips";
    [
        (
            "two LFM_HASH instances",
            |hash, _, _, _| *hash = 2,
            Some("LFM_HASH instances; a W-LFM program has no LFM_HASH table"),
        ),
        (
            "an LFM_HASH table stated",
            |_, _, chunks, _| chunks.insert(5, vec![4]),
            None,
        ),
        (
            "the keccak family's chip bit",
            |_, chips, _, _| chips[0] = true,
            Some(CHIPS),
        ),
        (
            "LFM_BLAKE3's chip bit",
            |_, chips, _, _| chips[1] = true,
            Some(CHIPS),
        ),
        (
            "BITWISE's chip bit",
            |_, chips, _, _| chips[2] = true,
            Some(CHIPS),
        ),
    ]
}

#[test]
fn hostile_self_consistent_worker_shapes_are_an_error_not_a_panic() {
    let f = fixture();
    let layout = f.plan.child_layout();
    let rounds = level_rounds(&f.plan);
    let [a, b] = leaves();
    // Control: the honest worker's artifacts ship.
    let bounds = cluster_bounds(&f.plan).unwrap();
    let honest = LeafArtifacts::from_build(&b.0.artifacts)
        .into_artifacts(rounds, Some(bounds.leaves[1]))
        .unwrap();
    let honest = WlfmChild {
        artifacts: honest,
        ..b.0.clone()
    };
    // The coordinator's join over the leaves, then its check of the file.
    let ship = |leaves: Vec<ProvedLeaf>| {
        range_file_of(&f.plan, &f.map, leaves, PROFILE).and_then(|file| {
            check_range_shipment(
                f.elf.as_slice().into(),
                f.base.statement(),
                &f.map,
                &file,
                PROFILE,
                None,
            )
        })
    };
    ship(vec![a.clone(), (honest, b.1.clone())]).unwrap();
    for (name, reshape, text) in refused_reshapes() {
        let refused = LeafArtifacts::from_build(&b.0.artifacts)
            .self_consistent(rounds, Some(bounds.leaves[1]), reshape)
            .map(|_| ())
            .expect_err(name);
        eprintln!("{name}: refused ({refused})");
        if let Some(text) = text {
            assert!(refused.contains(text), "{name}: {refused}");
        }
    }
    let mut admitted = 0;
    for (name, reshape) in hostile_reshapes() {
        let forged = match LeafArtifacts::from_build(&b.0.artifacts).self_consistent(
            rounds,
            Some(bounds.leaves[1]),
            reshape,
        ) {
            Ok(forged) => forged,
            Err(error) => {
                eprintln!("{name}: not admitted ({error})");
                continue;
            }
        };
        let artifacts = forged
            .into_artifacts(rounds, Some(bounds.leaves[1]))
            .unwrap_or_else(|e| panic!("{name}: self-consistent shapes refused: {e}"));
        admitted += 1;
        let child = WlfmChild {
            artifacts,
            num_public_words: layout.total(),
            cap_mux: Some(CapMux::Packed),
        };
        // The join compiler returns a program or an error.
        let compiled = join_program(&[a.0.clone(), child.clone()], &layout).map(|_| ());
        eprintln!("{name}: the join compiler returned {compiled:?}");
        let shipped = ship(vec![a.clone(), (child, b.1.clone())]);
        if name == "placeholder prepared roots" && b.0.artifacts.stacks.is_empty() {
            // A leaf bound by evaluation has no prepared roots: these are the
            // honest leaf's own shapes.
            shipped.unwrap_or_else(|e| panic!("{name}: the honest shapes: {e}"));
            continue;
        }
        assert!(shipped.is_err(), "{name}: a file shipped");
    }
    assert!(admitted >= 4, "only {admitted} shapes were admitted");
}

/// This process's resident set and its peak since the last reset, in KiB
/// (Linux only).
fn resident_kib() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))?
            .trim()
            .strip_suffix(" kB")?
            .trim()
            .parse()
            .ok()
    };
    Some((field("VmRSS:")?, field("VmHWM:")?))
}

/// Every stated table at `2^VARS` rows.
#[allow(clippy::ptr_arg)] // a `Reshape`
fn tallest_at<const VARS: u32>(
    _: &mut usize,
    _: &mut [bool; 3],
    chunks: &mut Vec<Vec<usize>>,
    lean: &mut B3lShape,
) {
    rows_mut(chunks, lean).for_each(|n| *n = 1 << VARS);
}

/// `TABLES` stated tables, each at `2^VARS` rows.
fn stated_at<const TABLES: usize, const VARS: u32>(
    hash: &mut usize,
    chips: &mut [bool; 3],
    chunks: &mut Vec<Vec<usize>>,
    lean: &mut B3lShape,
) {
    tallest_at::<VARS>(hash, chips, chunks, lean);
    let others = rows_mut(chunks, lean).count() - chunks[0].len();
    chunks[0] = vec![1 << VARS; TABLES.saturating_sub(others).max(1)];
}

/// Every stated table at the format's cut for its kind (chips, mux and cap
/// chunks at 2^22 rows, lean round and head chunks at 2^19), then tables
/// added to chip `CHIP` (`CHIP` past the chips: to lean list `CHIP - 100`, in
/// `B3lShape` order) at that kind's cut, up to `TABLES` stated tables.
#[allow(clippy::ptr_arg)] // a `Reshape`
fn at_format_cuts_on<const CHIP: usize, const TABLES: usize>(
    _: &mut usize,
    _: &mut [bool; 3],
    chunks: &mut Vec<Vec<usize>>,
    lean: &mut B3lShape,
) {
    const CHIP_ROWS: usize = 1 << crate::lfm::wlfm::WLFM_CHUNK_LOG;
    const LEAN_ROWS: usize = 1 << crate::lfm::b3l_tables::CHUNK_LOG;
    const MUX_ROWS: usize = 1 << crate::lfm::b3l_tables::MUX_CHUNK_LOG;
    chunks.iter_mut().flatten().for_each(|n| *n = CHIP_ROWS);
    lean.rounds
        .iter_mut()
        .chain(&mut lean.heads)
        .for_each(|n| *n = LEAN_ROWS);
    lean.muxes
        .iter_mut()
        .chain(&mut lean.caps)
        .chain(&mut lean.cap_reads)
        .for_each(|n| *n = MUX_ROWS);
    let more = TABLES.saturating_sub(rows_mut(chunks, lean).count());
    let (list, rows) = match CHIP {
        chip if chip < chunks.len() => (&mut chunks[chip], CHIP_ROWS),
        100 => (&mut lean.rounds, LEAN_ROWS),
        101 => (&mut lean.heads, LEAN_ROWS),
        102 => (&mut lean.muxes, MUX_ROWS),
        103 => (&mut lean.caps, MUX_ROWS),
        104 => (&mut lean.cap_reads, MUX_ROWS),
        _ => return,
    };
    list.extend(std::iter::repeat_n(rows, more));
}

/// 4096 stated tables, each at `2^VARS` rows.
fn most_chunks_at<const VARS: u32>(
    hash: &mut usize,
    chips: &mut [bool; 3],
    chunks: &mut Vec<Vec<usize>>,
    lean: &mut B3lShape,
) {
    stated_at::<4096, VARS>(hash, chips, chunks, lean);
}

/// The early join builds the join program from the shapes a worker states,
/// before any proof and beside the coordinator's own leaf. This prints the
/// cost of `build_join` (compile and build) on each shape `into_artifacts`
/// admits, the largest at once included: seconds and the peak resident set
/// above the start (Linux, after `/proc/self/clear_refs` resets the peak).
#[test]
#[ignore = "measurement: the join build on every admitted worker shape"]
fn the_join_build_cost_of_every_admitted_worker_shape() {
    let f = fixture();
    let layout = f.plan.child_layout();
    let rounds = level_rounds(&f.plan);
    let [a, b] = leaves();
    let sized: [(&str, Reshape); 30] = [
        ("139 at the cuts, chip 0", at_format_cuts_on::<0, 139>),
        ("139 at the cuts, chip 1", at_format_cuts_on::<1, 139>),
        ("139 at the cuts, chip 2", at_format_cuts_on::<2, 139>),
        ("139 at the cuts, chip 3", at_format_cuts_on::<3, 139>),
        ("139 at the cuts, chip 4", at_format_cuts_on::<4, 139>),
        ("139 at the cuts, chip 5", at_format_cuts_on::<5, 139>),
        ("139 at the cuts, chip 6", at_format_cuts_on::<6, 139>),
        ("139 at the cuts, chip 7", at_format_cuts_on::<7, 139>),
        ("139 at the cuts, chip 8", at_format_cuts_on::<8, 139>),
        ("139 at the cuts, chip 9", at_format_cuts_on::<9, 139>),
        ("139 at the cuts, rounds", at_format_cuts_on::<100, 139>),
        ("139 at the cuts, heads", at_format_cuts_on::<101, 139>),
        ("139 at the cuts, muxes", at_format_cuts_on::<102, 139>),
        ("139 at the cuts, caps", at_format_cuts_on::<103, 139>),
        ("59 stated tables at 2^22 rows", stated_at::<59, 22>),
        ("118 stated tables at 2^22 rows", stated_at::<118, 22>),
        ("110 stated tables at 2^24 rows", stated_at::<110, 24>),
        ("118 stated tables at 2^24 rows", stated_at::<118, 24>),
        ("every table at 2^2 rows", tallest_at::<2>),
        ("every table at 2^8 rows", tallest_at::<8>),
        ("every table at 2^16 rows", tallest_at::<16>),
        ("every table at 2^20 rows", tallest_at::<20>),
        ("every table at 2^24 rows", tallest_at::<24>),
        ("every table at 2^29 rows", tallest_at::<29>),
        ("every table at 2^30 rows", tallest_at::<30>),
        ("the most chunks at 2^2 rows", most_chunks_at::<2>),
        ("the most chunks at 2^8 rows", most_chunks_at::<8>),
        ("the most chunks at 2^16 rows", most_chunks_at::<16>),
        ("the most chunks at 2^20 rows", most_chunks_at::<20>),
        ("the most chunks at 2^29 rows", most_chunks_at::<29>),
    ];
    let cases = [("the honest leaf's own artifacts", None)]
        .into_iter()
        .chain(
            hostile_reshapes()
                .into_iter()
                .chain(sized)
                .map(|(name, reshape)| (name, Some(reshape))),
        );
    // One process a case past a memory cap: `LV_JOIN_COST_ONLY` names it.
    let only = std::env::var("LV_JOIN_COST_ONLY").ok();
    for (name, reshape) in cases {
        if only.as_deref().is_some_and(|only| only != name) {
            continue;
        }
        let artifacts = match reshape {
            None => Ok(LeafArtifacts::from_build(&b.0.artifacts)),
            Some(reshape) => LeafArtifacts::from_build(&b.0.artifacts).self_consistent(
                rounds,
                b.0.artifacts.bound,
                reshape,
            ),
        }
        .and_then(|artifacts| artifacts.into_artifacts(rounds, b.0.artifacts.bound));
        let artifacts = match artifacts {
            Ok(artifacts) => artifacts,
            Err(error) => {
                println!("JOIN BUILD COST {name}: not admitted ({error})");
                continue;
            }
        };
        let child = WlfmChild {
            artifacts,
            num_public_words: layout.total(),
            cap_mux: Some(CapMux::Packed),
        };
        let children = [a.0.clone(), child];
        let reset = std::fs::write("/proc/self/clear_refs", "5").is_ok();
        let before = resident_kib();
        let start = std::time::Instant::now();
        let built = build_join(
            &children,
            &layout,
            rounds,
            JoinFormat::compression(PROFILE),
            Some(cluster_bounds(&f.plan).unwrap().join),
            Clock::default(),
        );
        let seconds = start.elapsed().as_secs_f64();
        let after = resident_kib();
        let peak = match (reset, before, after) {
            (true, Some((rss, _)), Some((_, hwm))) => {
                format!("{:.1} MiB", hwm.saturating_sub(rss) as f64 / 1024.0)
            }
            _ => "unknown".into(),
        };
        let outcome = built.as_ref().map(|_| "built").map_err(String::as_str);
        println!(
            "JOIN BUILD COST {name}: {outcome:?} in {seconds:.3} s, peak +{peak}, \
             {} tables, tallest 2^{}",
            children[1].artifacts.table_num_vars.len(),
            children[1]
                .artifacts
                .table_num_vars
                .iter()
                .max()
                .copied()
                .unwrap_or(0)
        );
        drop(built);
    }
}

/// A shipped file's leaf map: a range file's, none for a one-card file (a
/// block that ended as one range).
fn shipped_map(file: &[u8], groups: usize) -> Option<LeafMap> {
    (file.get(4) == Some(&CLUSTER_COMPRESSION_FILE_VERSION)).then(|| range_parts(file, groups).0)
}

/// The public verifier of a shipped file at [`PROFILE`]: a range file's, or
/// a one-card file's.
fn verify_shipped(elf: &[u8], statement: BlockStatement<'_>, file: &[u8]) -> Result<(), String> {
    match shipped_map(file, statement.groups.len()) {
        Some(_) => verify_file(elf, statement, file),
        None => levels::verify_blake3_block_compression(elf, statement, file, PROFILE),
    }
}

mod tcp {
    use super::*;
    use crate::block_whir::cluster_tcp::{Topology, serve};
    use std::{
        fs::{self, File},
        net::TcpListener,
        path::PathBuf,
        process::{Child, Command, Stdio},
    };

    struct Workers {
        dir: PathBuf,
        children: Vec<Child>,
    }

    const TWO_EMPTY_MIDDLE_CUTS: &[usize] = &[2, 4, 40, 50, 60];
    #[cfg(feature = "cuda")]
    const SIX_PROCESS_POOL_GIB: usize = 8;

    impl Drop for Workers {
        fn drop(&mut self) {
            for child in &mut self.children {
                let _ = child.kill();
                let _ = child.wait();
            }
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn proof(cuts: &[usize], fault: Option<&str>) -> Result<VerifiedClusterFile, String> {
        proof_with(cuts, fault, false)
    }

    /// With `fallback`, the topology names the local fallback and a faulted
    /// worker may exit with its error.
    fn proof_with(
        cuts: &[usize],
        fault: Option<&str>,
        fallback: bool,
    ) -> Result<VerifiedClusterFile, String> {
        proof_of("test_commit_split", &options(), cuts, fault, fallback)
    }

    /// [`proof_with`] of program `name` under `options`.
    fn proof_of(
        name: &str,
        options: &BlockOptions,
        cuts: &[usize],
        fault: Option<&str>,
        fallback: bool,
    ) -> Result<VerifiedClusterFile, String> {
        let listeners = (0..=cuts.len())
            .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
            .collect::<Vec<_>>();
        let addr = |i: usize| listeners[i].local_addr().unwrap();
        let mut text = format!("coordinator {}\n", addr(0));
        for id in 0..cuts.len() {
            text.push_str(&format!("worker {} 0 {:064x}\n", addr(id + 1), id + 1));
        }
        // [`AUTO`] / [`STAGED`]'s word once a worker: that rule on as many.
        let every = |word: usize| cuts.iter().all(|&cut| cut == word);
        let windows = if every(AUTO[0]) {
            "auto".to_string()
        } else if every(STAGED[0])
            && let Some(weights) = STAGED_WEIGHTS.with(|w| w.borrow().clone())
        {
            let file = std::env::temp_dir().join(format!(
                "lv-cut-weights-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::write(&file, weights.to_text()).unwrap();
            format!("staged\ncut-weights {}", file.display())
        } else if every(STAGED[0]) {
            "staged".to_string()
        } else {
            cuts.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        text.push_str(&format!(
            "windows {windows}\ndeadlines-ms 12000 60000 90000\n"
        ));
        if fallback {
            text.push_str("fallback local\n");
        }
        let dir = std::env::temp_dir().join(format!(
            "lv-s5b-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let mut workers = Workers {
            dir,
            children: Vec::new(),
        };
        let path = workers.dir.join("topology");
        fs::write(&path, &text).unwrap();
        let topology = Topology::parse(&text).unwrap();
        drop(listeners);
        for id in 0..cuts.len() {
            let log = File::create(workers.dir.join(format!("worker-{id}.log"))).unwrap();
            let mut command = Command::new(std::env::current_exe().unwrap());
            command.args([
                "--ignored",
                "--exact",
                "lfm::cluster_levels::tests::tcp::range_levels_worker",
                "--test-threads=1",
                "--nocapture",
            ]);
            command
                .env("LV_S5B_TOPOLOGY", &path)
                .env("LV_S5B_WORKER", id.to_string())
                .env("LAMBDA_VM_CARDS", "0")
                .env("RAYON_NUM_THREADS", "2")
                .env_remove("LAMBDA_VM_CLUSTER_TEST_FAULT")
                .stdout(Stdio::from(log.try_clone().unwrap()))
                .stderr(Stdio::from(log));
            #[cfg(feature = "cuda")]
            if cuts == TWO_EMPTY_MIDDLE_CUTS {
                command.env(
                    "LAMBDA_VM_PINNED_POOL_GIB",
                    SIX_PROCESS_POOL_GIB.to_string(),
                );
            }
            if let Some(fault) = fault
                && id == usize::from(fault.starts_with("boundary-"))
            {
                command.env("LAMBDA_VM_CLUSTER_TEST_FAULT", fault);
            }
            // Words the workers must not see in their own environment, so a
            // run shows what the coordinator's forwarded settings carry.
            if let Ok(names) = std::env::var("LV_WORKER_ENV_REMOVE") {
                for name in names.split(',').filter(|name| !name.is_empty()) {
                    command.env_remove(name);
                }
            }
            workers.children.push(command.spawn().unwrap());
        }
        let elf = crate::test_utils::asm_elf_bytes(name);
        let result = prove_cluster_block_compression(&elf, &[], options, &topology, PROFILE);
        for (id, child) in workers.children.iter_mut().enumerate() {
            let status = child.wait().unwrap();
            if id == 0 && fault == Some("invalid-leaf-program") {
                let log = fs::read_to_string(workers.dir.join("worker-0.log")).unwrap();
                assert!(log.contains("not admissible"), "{log}");
                assert!(!log.contains(" leaf-artifacts-sent "), "{log}");
                assert!(!log.contains(" leaf-sent "), "{log}");
            }
            // A failed run, or a run asked for its stage clocks, prints each
            // worker's log.
            if !status.success()
                || result.is_err()
                || std::env::var_os("LAMBDA_VM_CLUSTER_TEST_LOGS").is_some()
            {
                let log = fs::read_to_string(workers.dir.join(format!("worker-{id}.log"))).unwrap();
                eprintln!("STAGE 5B worker {id}: {status}\n{log}");
            }
            assert!(
                status.success() || fallback && fault.is_some(),
                "worker {id}: {status}, coordinator {:?}",
                result.as_ref().err()
            );
        }
        WORKER_LOGS.with(|logs| {
            *logs.borrow_mut() = (0..workers.children.len())
                .map(|id| {
                    fs::read_to_string(workers.dir.join(format!("worker-{id}.log")))
                        .unwrap_or_default()
                })
                .collect();
        });
        result
    }

    thread_local! {
        /// Each worker's log from the last [`proof_of`] on this thread.
        static WORKER_LOGS: std::cell::RefCell<Vec<String>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// A machine of a range-levels run over TCP, as its log tells it: its
    /// id, its streamed group count (`None`: the coordinator's, not logged)
    /// and each of its groups' labels as committed.
    type Machine = (usize, Option<usize>, Vec<usize>);

    /// ★ The labels and the mechanism of the last range-levels run over TCP
    /// on this thread, whose `file` states `groups` groups: each machine with
    /// groups committed each one under the label every verifier derives from
    /// the file's map (`range_labels`: the machine's labels as it logged them
    /// at its commits, against the map's), the n-th machine with groups as
    /// leaf n; no machine waited for another's group count (no
    /// `wait-index-base` mark). That a
    /// worker sends its receipts with no Assign is
    /// `every_worker_sends_its_receipts_with_assign_held_back`'s.
    fn check_owner_labels(file: &[u8], groups: usize) -> Vec<Machine> {
        use crate::block_whir::cluster_tcp::OWNER_LABELS;
        let logs = WORKER_LOGS.with(|logs| logs.borrow().clone());
        let mut machines: Vec<Machine> = Vec::new();
        for (id, log) in logs.iter().enumerate() {
            let stage = |name: &str| -> Option<f64> {
                log.lines().find_map(|line| {
                    let words: Vec<_> = line.split_whitespace().collect();
                    (words.starts_with(&["CLUSTER", "STAGE"]) && words.get(4) == Some(&name))
                        .then(|| words[5].strip_prefix("t=").unwrap().parse().unwrap())
                })
            };
            assert!(
                stage("wait-index-base").is_none(),
                "worker {id} waited for an index base"
            );
            assert!(
                stage("receipts-sent").is_some(),
                "worker {id} sent no receipts: {log}"
            );
            let prefix = format!("CLUSTER TEST LABELS W{id} streamed=");
            let line = log
                .lines()
                .find_map(|line| line.strip_prefix(prefix.as_str()))
                .unwrap_or_else(|| panic!("worker {id} logged no labels: {log}"));
            let (streamed, labels) = line.split_once(' ').unwrap();
            let labels = labels
                .trim_matches(|c| c == '[' || c == ']')
                .split(", ")
                .filter(|word| !word.is_empty())
                .map(|word| word.parse().unwrap())
                .collect();
            machines.push((id, Some(streamed.parse().unwrap()), labels));
        }
        let (id, labels) = OWNER_LABELS
            .with(|owned| owned.borrow_mut().pop())
            .expect("the coordinator's labels");
        assert_eq!(id, logs.len(), "the coordinator owns the last range");
        machines.push((id, None, labels));
        let map = shipped_map(file, groups);
        // One range: the coordinator proved the block alone after the attempt
        // (`prove_cluster_block_compression_unchecked`), so the shipped file is
        // not the attempt's and its labels are no map's. One machine had groups.
        if map.is_none() {
            let active = machines.iter().filter(|(_, _, labels)| !labels.is_empty());
            assert_eq!(active.count(), 1, "one leaf: {machines:?}");
            return machines;
        }
        let derived = range_labels(map.as_ref(), groups).unwrap();
        let bytes = map.map_or_else(|| vec![0; groups], |map| map.as_bytes().to_vec());
        let active: Vec<_> = machines
            .iter()
            .filter(|(_, _, labels)| !labels.is_empty())
            .collect();
        assert_eq!(
            active.len(),
            usize::from(*bytes.iter().max().unwrap()) + 1,
            "one leaf a machine with groups: {machines:?}"
        );
        for (leaf, (id, _, labels)) in active.into_iter().enumerate() {
            let expected: Vec<usize> = bytes
                .iter()
                .zip(&derived)
                .filter(|&(&byte, _)| usize::from(byte) == leaf)
                .map(|(_, &label)| label)
                .collect();
            assert_eq!(*labels, expected, "machine {id}, leaf {leaf}");
        }
        machines
    }

    #[test]
    #[ignore = "cluster subprocess entry"]
    fn range_levels_worker() {
        let path = std::env::var_os("LV_S5B_TOPOLOGY").unwrap();
        let topology = Topology::read(std::path::Path::new(&path)).unwrap();
        let id = std::env::var("LV_S5B_WORKER").unwrap().parse().unwrap();
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        serve(&topology, id, &opts, &format).unwrap();
    }

    #[test]
    #[ignore = "two TCP workers and the one-process range fallback"]
    fn altered_word_history_at_a_range_boundary_is_refused() {
        let before = FALLBACK_ERRORS.with(|errors| errors.borrow().len());
        proof_of(
            "test_commit_4",
            &options(),
            &[1, 2],
            Some("boundary-memory"),
            true,
        )
        .expect("the unmodified one-process fallback verifies");
        FALLBACK_ERRORS.with(|errors| {
            let errors = errors.borrow();
            assert_eq!(errors.len(), before + 1);
            // Both leaves prove; the join's memory-bus sum over the two
            // leaves' shares does not close, and a failed `assert_eq` in a
            // W-LFM program executes as a division by zero.
            assert!(
                errors[before].contains("the program does not execute: DivByZero"),
                "{errors:?}"
            );
        });
    }

    fn identity(cuts: &[usize], leaves: usize) {
        identity_with(cuts, leaves, None);
    }

    /// The TCP file equals the one-process reference's, with worker 0 under
    /// `fault`, and its labels and mechanism hold ([`check_owner_labels`]).
    fn identity_with(cuts: &[usize], leaves: usize, fault: Option<&str>) -> Vec<Machine> {
        identity_of(&options(), cuts, leaves, fault)
    }

    /// [`identity_with`] under block `options`.
    fn identity_of(
        options: &BlockOptions,
        cuts: &[usize],
        leaves: usize,
        fault: Option<&str>,
    ) -> Vec<Machine> {
        identity_of_program(
            "test_commit_split",
            Some(&[0xaa, 0xbb, 0xcc, 0xdd]),
            options,
            cuts,
            leaves,
            fault,
        )
        .0
    }

    /// [`identity_of`] of program `name`, its public output `output` when
    /// given; the statement's call tables beside the machines.
    fn identity_of_program(
        name: &str,
        output: Option<&[u8]>,
        options: &BlockOptions,
        cuts: &[usize],
        leaves: usize,
        fault: Option<&str>,
    ) -> (Vec<Machine>, Vec<[u64; 2]>) {
        assert_eq!(
            std::env::var("LAMBDA_VM_DETERMINISTIC_GRIND").as_deref(),
            Ok("1")
        );
        assert_eq!(
            std::env::var("LAMBDA_VM_FIXED_TRACE_HASH").as_deref(),
            Ok("1")
        );
        let checks = FILE_CHECKS.with(std::cell::Cell::get);
        crate::block_whir::cluster_tcp::OWNER_LABELS.with(|owned| owned.borrow_mut().clear());
        let actual = proof_of(name, options, cuts, fault, false).unwrap();
        assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 1);
        let machines = check_owner_labels(&actual.file, actual.statement.groups.len());
        let elf = crate::test_utils::asm_elf_bytes(name);
        let expected =
            prove_range_compression_reference(&elf, &[], options, cuts, PROFILE).unwrap();
        assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 2);
        if let Some(output) = output {
            assert_eq!(actual.statement.public_output, output);
        }
        assert_eq!(
            rkyv::to_bytes::<rkyv::rancor::Error>(&actual.statement)
                .unwrap()
                .as_slice(),
            rkyv::to_bytes::<rkyv::rancor::Error>(&expected.statement)
                .unwrap()
                .as_slice()
        );
        assert_eq!(digest(&actual.file), digest(&expected.file));
        assert_eq!(actual.file, expected.file);
        let map = shipped_map(&actual.file, actual.statement.groups.len());
        assert_eq!(map.map_or(1, |map| map.partition.num_leaves()), leaves);
        verify_shipped(&elf, actual.statement.view(), &actual.file).expect("the file verifies");
        (machines, actual.statement.call_tables.clone())
    }

    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn two_leaf_tcp_matches_one_process_reference() {
        identity(&[2], 2);
    }

    /// calls_in_two_ranges cut at windows `cuts`, a machine a range: the TCP
    /// file is the reference's byte for byte and verifies, and the statement
    /// states the call tables `per_kind` a kind (SHA-256's three counted
    /// kinds, ARITH256 and FP254) and one SHA256_K.
    fn calls_identity(cuts: &[usize], per_kind: u64) {
        use crate::call_tables::CallTable;
        let (_, calls) = identity_of_program(
            "calls_in_two_ranges",
            None,
            &options(),
            cuts,
            cuts.len() + 1,
            None,
        );
        let n = |kind: CallTable, n: u64| [kind.id(), n];
        assert_eq!(
            calls,
            vec![
                n(CallTable::Sha256, per_kind),
                n(CallTable::Sha256Round, per_kind),
                n(CallTable::Sha256Schedule, per_kind),
                n(CallTable::Sha256K, 1),
                n(CallTable::Arith256, per_kind),
                n(CallTable::Fp254, per_kind),
            ]
        );
    }

    /// ★ A SHA-256, a 256-bit and a field call in each range: each range
    /// builds its own call tables (two of each kind in the block), the
    /// worker's SHA-256 count adds into the coordinator's SHA256_K.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn calls_on_both_sides_of_the_cut_match_the_reference() {
        calls_identity(&[9], 2);
    }

    /// ★ Every call in the worker's range: the coordinator's range makes
    /// none and takes the block's one SHA256_K in its last global group from
    /// the worker's count.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn calls_in_the_workers_range_alone_match_the_reference() {
        calls_identity(&[18], 1);
    }

    /// The worker's SHA-256 count against its description, at `cut` with
    /// worker 0 under `fault`: the coordinator refuses the attempt by name
    /// and the one-process fallback verifies.
    fn sha256_count_refused(cut: usize, fault: &str, why: &str) {
        let before = FALLBACK_ERRORS.with(|errors| errors.borrow().len());
        proof_of("calls_in_two_ranges", &options(), &[cut], Some(fault), true)
            .expect("the one-process fallback verifies");
        FALLBACK_ERRORS.with(|errors| {
            let errors = errors.borrow();
            assert_eq!(errors.len(), before + 1, "{errors:?}");
            assert!(errors[before].contains(why), "{errors:?}");
        });
    }

    /// ★ A worker whose range states SHA-256 call tables and sends no
    /// SHA-256 count, and one that sends a count with no such table, are
    /// refused by name.
    #[test]
    #[ignore = "two prover processes and the one-process fallback"]
    fn a_sha256_count_without_its_call_tables_or_the_reverse_is_refused() {
        sha256_count_refused(
            9,
            "sha256-count-dropped",
            "range 0 states SHA-256 call tables and sends no SHA-256 count",
        );
        sha256_count_refused(
            2,
            "sha256-count-unstated",
            "range 0 sends a SHA-256 count of 1 and states no SHA-256 call table",
        );
    }

    /// ★ A worker whose range states SHA-256 call tables and sends its count
    /// one over (the fault that adds one, at cut 9, where the worker's range
    /// makes a call): the coordinator's agreement check passes it, as it
    /// refuses only a count without its tables or the reverse. The block's
    /// SHA256_K then takes one compression more than the rounds look up; the
    /// join's zero assert on the bus sum refuses the attempt (a failed assert
    /// executes as a division by zero), and the one-process fallback
    /// verifies.
    #[test]
    #[ignore = "two prover processes and the one-process fallback"]
    fn a_sha256_count_one_over_with_its_call_tables_fails_at_the_join() {
        sha256_count_refused(9, "sha256-count-unstated", "DivByZero");
    }

    /// ★ Three machines, SHA-256 calls in both workers' ranges and none in
    /// the coordinator's (cuts 9 and 18): the coordinator takes the block's
    /// one SHA256_K in its last global group from both workers' counts, and
    /// the file is the reference's (whose SHA256_K holds their sum) and
    /// verifies. Then calls in the second worker's range alone (cuts 2 and
    /// 18): each worker's count is read against its own range's description
    /// (read out of range order, the first worker's zero count against the
    /// second's stated tables is refused and the attempt falls back, which
    /// the identity refuses).
    #[test]
    #[ignore = "three prover processes and the serial range reference"]
    fn calls_in_both_workers_ranges_and_none_in_the_coordinators_match_the_reference() {
        calls_identity(&[9, 18], 2);
        calls_identity(&[2, 18], 1);
    }

    /// ★ Every call in the coordinator's range: the worker's range makes
    /// none and sends a SHA-256 count of 0.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn calls_in_the_coordinators_range_alone_match_the_reference() {
        calls_identity(&[2], 1);
    }

    /// One worker under `windows auto` ([`proof_of`]).
    const AUTO: &[usize] = &[usize::MAX];
    /// `windows staged`: the built-in weights, or [`STAGED_WEIGHTS`] when set,
    /// in a file both processes' topologies name.
    const STAGED: &[usize] = &[usize::MAX - 1];

    thread_local! {
        static STAGED_WEIGHTS: std::cell::RefCell<Option<crate::block_whir::cluster::cut::Staged>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Both machines place the staged cut from the same weights file.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn staged_cut_tcp_matches_one_process_reference() {
        use crate::block_whir::cluster::cut::{CutRule, Staged, Stop, rule_cuts};
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let program = executor::elf::Elf::load(&elf).unwrap();
        let window = 1 << options().window_log2.unwrap();
        let mut weights = Staged::fitted();
        weights.id = "test-weights".into();
        let rule = CutRule::Staged(std::sync::Arc::new(weights.clone()));
        let cuts = rule_cuts(&program, &[], window, 1, &rule, &Stop::UNBOUNDED).unwrap();
        STAGED_WEIGHTS.with(|w| *w.borrow_mut() = Some(weights));
        let actual = proof(STAGED, None);
        STAGED_WEIGHTS.with(|w| *w.borrow_mut() = None);
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &cuts, PROFILE).unwrap();
        assert_eq!(actual.unwrap().file, expected.file);
    }

    /// The cut the count pass places on the test program, one worker.
    fn rule_cut() -> Vec<usize> {
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let program = executor::elf::Elf::load(&elf).unwrap();
        let window = 1 << options().window_log2.unwrap();
        crate::block_whir::cluster::cut::rule_cuts(
            &program,
            &[],
            window,
            1,
            &crate::block_whir::cluster::cut::CutRule::Sum,
            &crate::block_whir::cluster::cut::Stop::UNBOUNDED,
        )
        .unwrap()
    }

    /// ★ `windows auto`: both processes place the same cut by their count
    /// pass, and the file is the one-process reference's at that cut, byte
    /// for byte.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn auto_cut_tcp_matches_one_process_reference_at_the_rules_cut() {
        assert_eq!(
            std::env::var("LAMBDA_VM_FIXED_TRACE_HASH").as_deref(),
            Ok("1")
        );
        let cuts = rule_cut();
        assert_eq!(cuts, rule_cut(), "the rule is a function of the block");
        eprintln!("AUTO CUT on the test program: {cuts:?}");
        let actual = proof(AUTO, None).unwrap();
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &cuts, PROFILE).unwrap();
        assert_eq!(actual.file, expected.file);
        // The worker's pass started with its input, ahead of its range, and
        // placed the cut once.
        let log = WORKER_LOGS.with(|logs| logs.borrow()[0].clone());
        let stages: Vec<&str> = log
            .lines()
            .filter_map(|line| {
                let words: Vec<_> = line.split_whitespace().collect();
                words
                    .starts_with(&["CLUSTER", "STAGE"])
                    .then(|| words.get(4).copied())
                    .flatten()
            })
            .collect();
        let at = |stage: &str| {
            let found: Vec<_> = (0..stages.len()).filter(|&i| stages[i] == stage).collect();
            assert_eq!(found.len(), 1, "{stage} once: {stages:?}");
            found[0]
        };
        assert!(at("input-received") < at("count-pass-start"), "{stages:?}");
        assert!(at("count-pass-start") < at("cut-placed"), "{stages:?}");
        // Window 0 is the first range's before the pass has any bound: the
        // worker never waits for the cut there.
        let waits: Vec<_> = log
            .lines()
            .filter(|line| line.starts_with("CLUSTER STAGE") && line.contains(" late-cut-wait "))
            .collect();
        assert!(
            waits.iter().all(|line| !line.ends_with(" window=0")),
            "{waits:?}"
        );
    }

    /// ★ A block of one window (windows of 256 cycles), fewer windows than
    /// machines, under `windows auto` and `windows staged` on two and three
    /// machines: both rules place one cut a worker from 1, strictly
    /// increasing, all past the block's end (none of the n − 1 = 0 workers
    /// below n = 1 takes a window); every worker's range stops at the halt and
    /// owns nothing, the coordinator's starts at the halting window before
    /// its own cut and labels its groups as leaf 0 from the placed cuts. The
    /// attempt ends without an error (no fallback in the topology) and the
    /// block is proved as one range: the file of the one-process reference at
    /// those cuts and of the driver the one-card command calls, byte for byte,
    /// and the public verifier accepts it.
    #[test]
    #[ignore = "three prover processes and the serial range reference"]
    fn a_one_window_block_proves_under_a_placed_cut_on_two_and_three_machines() {
        use crate::block_whir::cluster::cut::{CutRule, Stop, rule_cuts};
        for word in [
            "LAMBDA_VM_DETERMINISTIC_GRIND",
            "LAMBDA_VM_FIXED_TRACE_HASH",
        ] {
            assert_eq!(std::env::var(word).as_deref(), Ok("1"), "run with {word}=1");
        }
        let mut wide = options();
        wide.window_log2 = Some(8);
        wide.max_rows.cpu = 512;
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let program = executor::elf::Elf::load(&elf).unwrap();
        // As `prove_blake3_block_compression`, under this test's windows.
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let one_card = levels::prove_block_levels_routed(
            elf.as_slice().into(),
            &[],
            &crate::lfm::proof::block_base_options_under(&format.zf),
            &format,
            &wide,
            PROFILE.stop(),
            true,
            true,
            false,
            PROFILE.last(),
            true,
        )
        .unwrap();
        #[cfg(not(feature = "blake2b-320"))]
        crate::lfm::designb_host::join_v3_checks().unwrap();
        let one_card = compression_file(&one_card, PROFILE).unwrap();
        for workers in [1, 2] {
            for staged in [false, true] {
                let case = format!("{workers} workers, staged {staged}");
                let rule = if staged {
                    CutRule::Staged(std::sync::Arc::new(
                        crate::block_whir::cluster::cut::Staged::fitted(),
                    ))
                } else {
                    CutRule::Sum
                };
                let cuts =
                    rule_cuts(&program, &[], 1 << 8, workers, &rule, &Stop::UNBOUNDED).unwrap();
                assert_eq!(cuts, (1..=workers).collect::<Vec<_>>(), "{case}");
                let words = vec![if staged { STAGED[0] } else { AUTO[0] }; workers];
                let actual = proof_of("test_commit_split", &wide, &words, None, false)
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                let groups = actual.statement.groups.len();
                let map = shipped_map(&actual.file, groups);
                assert!(map.is_none(), "{case}: one leaf, no map");
                assert_eq!(actual.file, one_card, "{case}: the one-card file");
                let expected =
                    prove_range_compression_reference(&elf, &[], &wide, &cuts, PROFILE).unwrap();
                assert_eq!(actual.file, expected.file, "{case}");
                verify_shipped(&elf, actual.statement.view(), &actual.file)
                    .unwrap_or_else(|error| panic!("{case}: {error:?}"));
            }
        }
    }

    /// The worker reads Assign while its final commits are still running.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn chain_at_assign_reads_assign_beside_the_final_commits() {
        let actual = proof(&[2], Some("slow-final-commits")).unwrap();
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &[2], PROFILE).unwrap();
        assert_eq!(actual.file, expected.file);
        let log = WORKER_LOGS.with(|logs| logs.borrow()[0].clone());
        let at = |stage: &str| -> f64 {
            log.lines()
                .find_map(|line| {
                    let words: Vec<_> = line.split_whitespace().collect();
                    (words.starts_with(&["CLUSTER", "STAGE"]) && words.get(4) == Some(&stage))
                        .then(|| words[5].strip_prefix("t=").unwrap().parse().unwrap())
                })
                .unwrap_or_else(|| panic!("no {stage}: {log}"))
        };
        assert!(
            at("assign-received") < at("final-commits-done"),
            "Assign read after the final commits: {log}"
        );
    }

    /// `windows auto`, the worker's count pass held back (`slow-pass`): the
    /// worker runs window 0 before the pass has any bound (every first cut
    /// is at least 1) and waits for the cut only from window 1; the file is
    /// the reference's at the rule's cut.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn auto_cut_worker_owns_window_0_before_the_pass_has_a_bound() {
        let cuts = rule_cut();
        let actual = proof(AUTO, Some("slow-pass")).unwrap();
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &cuts, PROFILE).unwrap();
        assert_eq!(actual.file, expected.file);
        let log = WORKER_LOGS.with(|logs| logs.borrow()[0].clone());
        let waits: Vec<_> = log
            .lines()
            .filter(|line| line.starts_with("CLUSTER STAGE") && line.contains(" late-cut-wait "))
            .collect();
        assert!(
            waits
                .first()
                .is_some_and(|line| line.ends_with(" window=1"))
                && waits.iter().all(|line| !line.ends_with(" window=0")),
            "{waits:?}"
        );
    }

    /// `windows auto` where the count pass refuses on every machine
    /// (`LV_CUT_PASS_REFUSES=1`, as off Linux x86-64): each falls back to the
    /// even cut and the attempt goes on; the file is the one-process
    /// reference's at that cut, byte for byte.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn auto_cut_falls_back_to_the_even_cut_when_the_pass_refuses() {
        use crate::block_whir::cluster::cut::even_fallbacks;
        assert!(
            knob("LV_CUT_PASS_REFUSES"),
            "run with LV_CUT_PASS_REFUSES=1"
        );
        let before = even_fallbacks();
        let cuts = rule_cut();
        assert_eq!(even_fallbacks(), before + 1, "the rule fell back");
        let actual = proof(AUTO, None).unwrap();
        assert!(even_fallbacks() >= before + 2, "the coordinator fell back");
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &cuts, PROFILE).unwrap();
        assert_eq!(actual.file, expected.file);
    }

    /// `windows auto`, a worker whose range ends one window short of the
    /// cut: the coordinator's assembly refuses its receipt, and the fallback
    /// proves the reference at the rule's cut.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn auto_cut_a_worker_that_states_another_cut_falls_back() {
        use crate::block_whir::cluster_tcp::local_fallbacks;
        let cuts = rule_cut();
        assert!(cuts[0] > 1, "the fault needs a cut past window 1: {cuts:?}");
        let fallbacks = local_fallbacks();
        let seen = FALLBACK_ERRORS.with(|errors| errors.borrow().len());
        let file = proof_with(AUTO, Some("auto-cut-short"), true).unwrap();
        assert_eq!(local_fallbacks(), fallbacks + 1, "no fallback");
        let errors = FALLBACK_ERRORS.with(|errors| errors.borrow()[seen..].to_vec());
        assert!(
            errors.len() == 1 && errors[0].contains("does not cover its assigned cycles"),
            "{errors:?}"
        );
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &cuts, PROFILE).unwrap();
        assert_eq!(file.file, expected.file);
    }

    /// The worker sends its counts from its build at its finish,
    /// once, and not again after its range; the file is the reference's. A
    /// count that moves after they went out (`late-count`) fails the worker's
    /// attempt by name, and the coordinator falls back to its local proof,
    /// the reference's file.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn counts_at_finish_tcp_matches_one_process_reference_and_refuses_a_late_count() {
        use crate::block_whir::cluster_tcp::local_fallbacks;
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &[2], PROFILE).unwrap();
        let actual = proof(&[2], None).unwrap();
        assert_eq!(actual.file, expected.file);
        let log = WORKER_LOGS.with(|logs| logs.borrow()[0].clone());
        let marks = |stage: &str| {
            log.lines()
                .filter(|line| {
                    let words: Vec<_> = line.split_whitespace().collect();
                    words.starts_with(&["CLUSTER", "STAGE"]) && words.get(4) == Some(&stage)
                })
                .count()
        };
        assert_eq!(marks("range-counts-early-sent"), 1, "{log}");
        assert_eq!(marks("range-counts-sent"), 0, "{log}");
        assert!(log.contains("at its finish"), "{log}");

        let fallbacks = local_fallbacks();
        let file = proof_with(&[2], Some("late-count"), true).unwrap();
        assert_eq!(local_fallbacks(), fallbacks + 1, "no fallback");
        let log = WORKER_LOGS.with(|logs| logs.borrow()[0].clone());
        assert!(
            log.contains("range counts changed after they were sent at the finish"),
            "{log}"
        );
        assert_eq!(file.file, expected.file);
    }

    /// ★ A sealed plan whose derived prepared roots disagree with its groups'
    /// (each digest and challenge over that plan) is refused by the worker's
    /// own check of the plan ("invalid sealed plan"), and the attempt falls
    /// back. An internal-consistency check: the file check derives the roots
    /// on its own whatever Bind says.
    #[test]
    #[ignore = "two prover processes and the one-process fallback"]
    fn a_sealed_plan_whose_derived_roots_disagree_with_its_groups_is_refused() {
        use crate::block_whir::cluster_tcp::{WRONG_DERIVED_ROOT, local_fallbacks};
        use std::sync::atomic::Ordering;
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let expected =
            prove_range_compression_reference(&elf, &[], &options(), &[2], PROFILE).unwrap();
        let fallbacks = local_fallbacks();
        WRONG_DERIVED_ROOT.store(true, Ordering::Relaxed);
        // A fault word no worker reads: the worker's refusal is expected.
        let file = proof_with(&[2], Some("coordinator-derived-root"), true);
        WRONG_DERIVED_ROOT.store(false, Ordering::Relaxed);
        let file = file.unwrap();
        assert_eq!(local_fallbacks(), fallbacks + 1, "no fallback");
        let log = WORKER_LOGS.with(|logs| logs.borrow()[0].clone());
        assert!(log.contains("invalid sealed plan"), "{log}");
        assert_eq!(file.file, expected.file);
    }

    #[test]
    #[ignore = "four prover processes and the serial range reference"]
    fn four_leaf_tcp_matches_one_process_reference() {
        identity(&[2, 4, 6], 4);
    }

    /// ★ Four ranges, the block ending before the third range's cut: the
    /// third range owns no window and no group, so it takes no leaf, and the
    /// coordinator's range (the halting window) is leaf 2, not its range
    /// index 3. It labels its groups so from its own run, before Assign; the
    /// file is the reference's byte for byte, with three leaves.
    #[test]
    #[ignore = "four prover processes and the serial range reference"]
    fn a_range_with_no_window_takes_no_leaf_and_the_last_range_labels_its_groups_by_its_leaf() {
        identity(&[2, 40, 50], 3);
    }

    /// ★ A halt in the first window: under windows of 256 cycles the block's
    /// one window is the coordinator's (the last range owns the halting
    /// window), the worker's range owns none, and the block ends as one range:
    /// the coordinator proves it alone and ships a one-card file (no map). With the
    /// empty-middle-range tests it covers the two facts the owner labels'
    /// first-use check (`range::Job::owner_leaf`) leaves to the executor: a
    /// worker never records the halting window (its range stops before it),
    /// and no range after an empty one owns a window.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn a_halt_in_the_first_window_leaves_the_coordinator_the_only_leaf() {
        let mut wide = options();
        wide.window_log2 = Some(8);
        wide.max_rows.cpu = 512;
        let machines = identity_of(&wide, &[1], 1, None);
        assert!(machines[0].2.is_empty(), "{machines:?}");
        assert!(!machines[1].2.is_empty(), "{machines:?}");
    }

    /// ★ Four leaves from five ranges, the block ending before the fourth
    /// range's cut: range 3 owns no window, the coordinator (range 4) is
    /// leaf 3. Every machine's labels, logged as it committed, are the map's.
    #[test]
    #[ignore = "five prover processes and the serial range reference"]
    fn four_leaves_with_one_empty_middle_range_label_by_their_leaves() {
        identity(&[2, 4, 40, 50], 4);
    }

    /// ★ Four leaves from six ranges, two of them past the block's end: the
    /// coordinator (range 5) is leaf 3.
    #[test]
    #[ignore = "six prover processes and the serial range reference"]
    fn four_leaves_with_two_empty_middle_ranges_label_by_their_leaves() {
        // This test runs in a fresh process. The coordinator and its five
        // workers can lock at most 48 GiB of pinned host memory together.
        #[cfg(feature = "cuda")]
        assert!(
            math_cuda::pinned::set_pool_gib_for_tests(SIX_PROCESS_POOL_GIB) <= SIX_PROCESS_POOL_GIB
        );
        identity(TWO_EMPTY_MIDDLE_CUTS, 4);
    }

    /// ★ A worker commits every group and sends every receipt, and its end
    /// of receipts, with no Assign: the coordinator holds Assign back until
    /// its commit phase has read all of them from every worker (a worker
    /// waiting for Assign first would stall the phase to its deadline), then
    /// sends it. Four leaves; the file is the reference's.
    #[test]
    #[ignore = "four prover processes and the serial range reference"]
    fn every_worker_sends_its_receipts_with_assign_held_back() {
        use crate::block_whir::cluster_tcp::{HELD_ASSIGN_SENT, HOLD_ASSIGN};
        HELD_ASSIGN_SENT.with(|sent| sent.set(0));
        HOLD_ASSIGN.with(|hold| hold.set(true));
        let machines = std::panic::catch_unwind(|| identity_with(&[2, 4, 6], 4, None));
        HOLD_ASSIGN.with(|hold| hold.set(false));
        let machines = machines.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        assert_eq!(machines.len(), 4);
        assert_eq!(
            HELD_ASSIGN_SENT.with(std::cell::Cell::get),
            3,
            "Assign went to every worker after the commit phase"
        );
    }

    /// ★ A worker whose groups all wait for the finish (no streamed group):
    /// each is committed under its leaf and its index in the range, as its
    /// leaf derives them, and the file is the reference's. Under the index
    /// order this worker's leaf would have followed the ranges with streamed
    /// groups; by owner it keeps its range's place.
    ///
    /// No non-empty range of today's tables has zero streamed groups (every
    /// range streams its CPU table), so the `no-streamed` fault sets all
    /// three of the worker's counts: none committed in the stream
    /// (`range::Job::commits_streamed`), zero announced (`StreamClosed`,
    /// `Worker::stream_closed`) and zero described (`RangeReady`,
    /// `serve_range`). It covers how the coordinator and the labels take such
    /// a range, not how the packer or `describe` would count one.
    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn a_worker_with_finish_groups_and_no_streamed_group_labels_them_by_its_leaf() {
        let machines = identity_with(&[2], 2, Some("no-streamed"));
        let (_, streamed, labels) = &machines[0];
        assert_eq!(*streamed, Some(0), "{machines:?}");
        assert!(!labels.is_empty(), "{machines:?}");
    }

    /// ★ Receipts arrive as each owner commits, before Assign, under each
    /// group's index in its range; the coordinator places each by the plan
    /// and the seal reads the slots in the plan's order. Two runs, the
    /// coordinator admitting every worker's receipts by peer, first to last
    /// and then last to first (both orders asserted to have happened): the
    /// same sealed plan digest and the same file, the reference's.
    #[test]
    #[ignore = "four prover processes and the serial range reference"]
    fn four_leaf_tcp_file_is_the_same_whatever_order_receipts_arrive_in() {
        use crate::block_whir::cluster_tcp::{ADMIT_ORDER, RECEIPT_ORDER, SEAL_DIGEST};
        let mut runs = Vec::new();
        for reversed in [false, true] {
            RECEIPT_ORDER.with(|order| order.borrow_mut().clear());
            ADMIT_ORDER.with(|order| order.set(Some(reversed)));
            identity_with(&[2, 4, 6], 4, None);
            ADMIT_ORDER.with(|order| order.set(None));
            let order = RECEIPT_ORDER.with(|order| order.borrow().clone());
            let sealed = SEAL_DIGEST
                .with(std::cell::Cell::get)
                .expect("a sealed plan");
            println!("RECEIPT ORDER {order:?} SEAL {}", digest(&sealed));
            runs.push((order, sealed));
        }
        assert_eq!(runs[0].0, [0, 1, 2]);
        assert_eq!(runs[1].0, [2, 1, 0]);
        assert_eq!(runs[0].1, runs[1].1, "the same sealed plan");
    }

    #[test]
    #[ignore = "two prover processes and the serial range reference"]
    fn ecrec_in_two_ranges_tcp_matches_one_process_reference() {
        let _free = crate::tables::trace_builder::ecrec_forge_free();
        for var in [
            "LAMBDA_VM_DETERMINISTIC_GRIND",
            "LAMBDA_VM_FIXED_TRACE_HASH",
        ] {
            assert_eq!(std::env::var(var).as_deref(), Ok("1"), "{var}");
        }
        let checks = FILE_CHECKS.with(std::cell::Cell::get);
        crate::block_whir::cluster_tcp::OWNER_LABELS.with(|owned| owned.borrow_mut().clear());
        let actual = proof_of(ECREC_PROGRAM, &ecrec_options(), &ECREC_CUTS, None, false).unwrap();
        assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 1);
        check_owner_labels(&actual.file, actual.statement.groups.len());
        let elf = crate::test_utils::asm_elf_bytes(ECREC_PROGRAM);
        let expected =
            prove_range_compression_reference(&elf, &[], &ecrec_options(), &ECREC_CUTS, PROFILE)
                .unwrap();
        assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 2);
        assert_eq!(actual.statement.table_counts.ecrec, 2);
        assert_eq!(actual.statement.public_output.len(), 3 * 72);
        assert_eq!(
            rkyv::to_bytes::<rkyv::rancor::Error>(&actual.statement)
                .unwrap()
                .as_slice(),
            rkyv::to_bytes::<rkyv::rancor::Error>(&expected.statement)
                .unwrap()
                .as_slice()
        );
        assert_eq!(digest(&actual.file), digest(&expected.file));
        assert_eq!(actual.file, expected.file);
        assert_eq!(&actual.file[..LAST_FILE_MAGIC.len()], LAST_FILE_MAGIC);
        assert_eq!(
            actual.file[LAST_FILE_MAGIC.len()],
            CLUSTER_COMPRESSION_FILE_VERSION
        );
        let map = shipped_map(&actual.file, actual.statement.groups.len());
        assert_eq!(map.map_or(1, |map| map.partition.num_leaves()), 2);
        verify_shipped(&elf, actual.statement.view(), &actual.file).expect("the file verifies");
        println!(
            "ECREC TWO RANGES: file {} B, {}",
            actual.file.len(),
            digest(&actual.file)
        );
    }

    #[test]
    #[ignore = "GPU tier: a two-leaf one-process reference (134 s on the host)"]
    fn the_range_reference_checks_its_file_before_returning_it() {
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let checks = FILE_CHECKS.with(std::cell::Cell::get);
        let reference =
            prove_range_compression_reference(&elf, &[], &options(), &[2], PROFILE).unwrap();
        assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 1);
        let map = shipped_map(&reference.file, reference.statement.groups.len());
        assert_eq!(map.map_or(1, |map| map.partition.num_leaves()), 2);
        verify_shipped(&elf, reference.statement.view(), &reference.file)
            .expect("the reference file verifies");
    }

    #[test]
    #[ignore = "GPU tier: a failed worker and the one-process fallback"]
    fn a_failed_range_worker_falls_back_to_a_checked_reference() {
        let checks = FILE_CHECKS.with(std::cell::Cell::get);
        let fallback = proof_with(&[2], Some("missing-range"), true)
            .expect("the local fallback returns a file");
        // The failed attempt returned no file. The fallback reference comes
        // back unchecked, and the checked entry checks it once.
        assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 1);
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        verify_shipped(&elf, fallback.statement.view(), &fallback.file)
            .expect("the fallback file verifies");
        let map = shipped_map(&fallback.file, fallback.statement.groups.len());
        assert_eq!(map.map_or(1, |map| map.partition.num_leaves()), 2);
    }

    /// A worker that commits its finish groups under labels other than its
    /// own (each one past it) still seals, but its own leaf, derived from
    /// the map, refuses its groups: no leaf, no file from the attempt, and
    /// the fallback's checked file is the reference's.
    #[test]
    #[ignore = "GPU tier: a faulted worker and the one-process fallback"]
    fn a_worker_committing_under_another_label_falls_back_to_a_checked_reference() {
        falls_back(Some("wrong-label"), "worker 0 leaf");
    }

    #[test]
    #[ignore = "GPU tier: a real worker proves a weakened program"]
    fn tcp_weakened_worker_returns_no_file() {
        let error = proof(&[2], Some("weakened-leaf"))
            .err()
            .expect("nothing to publish");
        // The weakened leaf is another shape, and so is the join over it:
        // refused by the coordinator's check before publication (at the leaf's
        // points, the final body's shape or the final proof).
        assert!(error.contains("before publication"), "{error}");
        println!("WEAKENED WORKER: refused: {error}");
    }

    fn knob(name: &str) -> bool {
        std::env::var(name).as_deref() == Ok("1")
    }

    fn assert_deterministic_cluster() {
        for var in [
            "LAMBDA_VM_DETERMINISTIC_GRIND",
            "LAMBDA_VM_FIXED_TRACE_HASH",
        ] {
            assert!(knob(var), "{var}");
        }
    }

    /// The one-process reference of the two-leaf cut, proved once a process.
    fn reference_file() -> &'static [u8] {
        static FILE: OnceLock<Vec<u8>> = OnceLock::new();
        FILE.get_or_init(|| {
            let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
            prove_range_compression_reference(&elf, &[], &options(), &[2], PROFILE)
                .unwrap()
                .file
        })
    }

    /// The attempt with worker 0's `fault` fails with `reason`, and the
    /// fallback's checked file is the one-process reference, byte for byte.
    fn falls_back(fault: Option<&str>, reason: &str) {
        use crate::block_whir::cluster_tcp::local_fallbacks;
        let fallbacks = local_fallbacks();
        let seen = FALLBACK_ERRORS.with(|errors| errors.borrow().len());
        let checks = FILE_CHECKS.with(std::cell::Cell::get);
        let file = proof_with(&[2], fault, true)
            .unwrap_or_else(|e| panic!("{fault:?}: the fallback returned no file: {e}"));
        assert_eq!(FILE_CHECKS.with(std::cell::Cell::get), checks + 1);
        assert_eq!(local_fallbacks(), fallbacks + 1, "{fault:?}: no fallback");
        let errors = FALLBACK_ERRORS.with(|errors| errors.borrow()[seen..].to_vec());
        assert!(
            errors.len() == 1 && errors[0].contains(reason),
            "{fault:?}: expected {reason:?}, fell back on {errors:?}"
        );
        assert_eq!(file.file, reference_file(), "{fault:?}");
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        verify_shipped(&elf, file.statement.view(), &file.file)
            .expect("the fallback file verifies");
    }

    /// Sets the coordinator's early join build fault for one test.
    struct JoinBuildFault;

    impl JoinBuildFault {
        fn set(fault: u8) -> Self {
            use crate::block_whir::cluster_tcp::JOIN_BUILD_FAULT;
            JOIN_BUILD_FAULT.store(fault, std::sync::atomic::Ordering::SeqCst);
            Self
        }
    }

    impl Drop for JoinBuildFault {
        fn drop(&mut self) {
            use crate::block_whir::cluster_tcp::JOIN_BUILD_FAULT;
            JOIN_BUILD_FAULT.store(0, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Worker 0 states one table above the shape cap, then more tables than
    /// the cap (both self-consistent): each attempt is refused for the cap,
    /// no join is built from the worker's shapes, and the block is proved on
    /// one card, not as its two ranges again.
    ///
    /// Mutation: without the cap the join is built from those shapes.
    fn refused_above_the_shape_cap() {
        use crate::block_whir::cluster_tcp::{WORKER_JOIN_BUILDS, local_fallbacks};
        use std::sync::atomic::Ordering::SeqCst;
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        for fault in ["oversized-leaf", "too-many-tables-leaf"] {
            let builds = WORKER_JOIN_BUILDS.load(SeqCst);
            let fallbacks = local_fallbacks();
            let file = proof_with(&[2], Some(fault), true)
                .unwrap_or_else(|e| panic!("{fault}: no proof on one card: {e}"));
            assert_eq!(local_fallbacks(), fallbacks, "{fault}: the ranges again");
            let statement = file.statement.view();
            assert!(shipped_map(&file.file, statement.groups.len()).is_none());
            verify_shipped(&elf, statement, &file.file).expect("the one-card file verifies");
            assert_eq!(
                WORKER_JOIN_BUILDS.load(SeqCst),
                builds,
                "{fault}: a join was built from the worker's shapes"
            );
        }
    }

    #[test]
    #[ignore = "GPU tier: early artifacts above the shape cap"]
    fn early_artifacts_above_the_shape_cap_never_reach_the_join() {
        assert_deterministic_cluster();
        refused_above_the_shape_cap();
    }

    #[test]
    #[ignore = "GPU tier: admission refusal before early artifacts"]
    fn an_invalid_leaf_program_sends_no_artifacts() {
        assert_deterministic_cluster();
        falls_back(Some("invalid-leaf-program"), "not admissible");
    }

    #[test]
    #[ignore = "GPU tier: early artifacts sent twice"]
    fn early_join_refuses_duplicate_artifacts() {
        assert_deterministic_cluster();
        falls_back(
            Some("early-duplicate"),
            "unexpected, duplicate or stale worker leaf",
        );
    }

    #[test]
    #[ignore = "GPU tier: the leaf proof before its artifacts"]
    fn early_join_refuses_a_proof_before_its_artifacts() {
        assert_deterministic_cluster();
        falls_back(
            Some("early-proof-first"),
            "leaf proof arrived before its artifacts",
        );
    }

    #[test]
    #[ignore = "GPU tier: early artifacts bound to another plan"]
    fn early_join_refuses_artifacts_for_another_plan() {
        assert_deterministic_cluster();
        falls_back(
            Some("early-other-plan"),
            "unexpected, duplicate or stale worker leaf",
        );
    }

    /// In pieces, a worker's leg piece altered after its leaf's prove made
    /// it: the join refuses it (its execution, or the piece's check against
    /// the leaf's proof), and the attempt falls back.
    #[test]
    #[ignore = "GPU tier: a leaf piece that is not its proof's"]
    fn a_leaf_piece_that_disagrees_with_its_proof_falls_back() {
        assert_deterministic_cluster();
        falls_back(Some("leaf-piece-altered"), "");
    }

    /// In pieces, the worker's honest pieces, then a proof with one answer
    /// moved: the join ran over the pieces, so the proof's leg arena is
    /// checked against them before its points are read, and the attempt
    /// falls back on that check.
    #[test]
    #[ignore = "GPU tier: a leaf proof that is not its pieces'"]
    fn a_leaf_proof_that_disagrees_with_its_pieces_falls_back() {
        assert_deterministic_cluster();
        falls_back(Some("leaf-proof-altered"), "disagrees with its proof");
    }

    /// Holds the join's lander to reading each leaf's proof after the fill
    /// when every piece of that leaf landed on its own, for one test.
    /// A worker's leaf proof read after the join's execution is filled (the
    /// lander defers it, as if it landed after the leaf's last piece), with
    /// `fault`: the attempt fails on the leaf check's own error, the join's
    /// finished proof is dropped, no range file is checked or returned (only
    /// the checked local proof's, the reference's).
    fn a_late_bad_leaf_falls_back(fault: &str) {
        use crate::lfm::cluster_levels::{DEFERRED_JOIN_PROOFS, DROPPED_JOIN_PROOFS};
        use std::sync::atomic::Ordering::SeqCst;
        assert_deterministic_cluster();
        let deferred = DEFERRED_JOIN_PROOFS.load(SeqCst);
        let dropped = DROPPED_JOIN_PROOFS.load(SeqCst);
        falls_back(Some(fault), "disagrees with its proof");
        assert!(
            DEFERRED_JOIN_PROOFS.load(SeqCst) > deferred,
            "a leaf's proof was read after the join's fill"
        );
        assert_eq!(
            DROPPED_JOIN_PROOFS.load(SeqCst),
            dropped + 1,
            "the join's finished proof was dropped"
        );
    }

    /// ★ [`a_late_bad_leaf_falls_back`], the worker's proof with one answer
    /// moved; and its control, the honest proof read late: the file is the
    /// reference's, byte for byte.
    #[test]
    #[ignore = "GPU tier: a leaf proof read after the join's fill"]
    fn a_leaf_proof_read_after_the_join_fill_is_checked_before_any_point() {
        use crate::lfm::cluster_levels::DEFERRED_JOIN_PROOFS;
        a_late_bad_leaf_falls_back("leaf-proof-altered");
        let deferred = DEFERRED_JOIN_PROOFS.load(std::sync::atomic::Ordering::SeqCst);
        identity_with(&[2], 2, None);
        assert!(
            DEFERRED_JOIN_PROOFS.load(std::sync::atomic::Ordering::SeqCst) > deferred,
            "the honest leaf's proof was read after the join's fill"
        );
    }

    /// ★ A worker's piece altered after its leaf's prove made it, its proof
    /// read late (as [`a_late_bad_leaf_falls_back`]): the join's own
    /// execution of the piece refuses it during the fill, before any prove,
    /// so no join proof exists to drop and the check after the fill is never
    /// reached. The checked local proof replaces the attempt.
    #[test]
    #[ignore = "GPU tier: a leaf piece refused by the join's fill"]
    fn a_leaf_piece_altered_with_its_proof_read_late_is_refused_by_the_fill() {
        use crate::lfm::cluster_levels::DROPPED_JOIN_PROOFS;
        use std::sync::atomic::Ordering::SeqCst;
        assert_deterministic_cluster();
        let dropped = DROPPED_JOIN_PROOFS.load(SeqCst);
        falls_back(Some("leaf-piece-altered"), "piece 1: ");
        assert_eq!(
            DROPPED_JOIN_PROOFS.load(SeqCst),
            dropped,
            "no join proof was made"
        );
    }

    #[test]
    #[ignore = "GPU tier: early artifacts and no proof"]
    fn a_worker_that_sends_artifacts_and_no_proof_falls_back_to_a_checked_reference() {
        assert_deterministic_cluster();
        falls_back(Some("early-artifacts-only"), "missing worker 0 leaf");
    }

    #[test]
    #[ignore = "GPU tier: early artifacts, then the worker exits"]
    fn a_worker_that_exits_after_its_artifacts_falls_back_to_a_checked_reference() {
        assert_deterministic_cluster();
        falls_back(Some("early-artifacts-exit"), "worker 0 leaf");
    }

    /// Self-consistent artifacts of another program (placeholder prepared
    /// roots, the id they hash to), then the honest proof: the join of those
    /// artifacts does not run over that proof, and the attempt falls back.
    #[test]
    #[ignore = "GPU tier: early artifacts of another program"]
    fn early_artifacts_of_another_program_never_ship() {
        assert_deterministic_cluster();
        falls_back(Some("early-other-program"), "");
    }

    #[test]
    #[ignore = "GPU tier: the early join build panics"]
    fn a_panicking_early_join_build_falls_back_to_a_checked_reference() {
        use crate::block_whir::cluster_tcp::JOIN_BUILD_PANICS;
        assert_deterministic_cluster();
        let _fault = JoinBuildFault::set(JOIN_BUILD_PANICS);
        falls_back(None, "join build thread panicked");
    }

    #[test]
    #[ignore = "GPU tier: the early join build fails"]
    fn a_failing_early_join_build_falls_back_to_a_checked_reference() {
        use crate::block_whir::cluster_tcp::JOIN_BUILD_FAILS;
        assert_deterministic_cluster();
        let _fault = JoinBuildFault::set(JOIN_BUILD_FAILS);
        falls_back(None, "the early join build fails");
    }

    /// ★ The join build panics while the leaf phase has already failed (the
    /// worker exited after its artifacts). Before the fix the leaf phase's
    /// error returned past the join thread and the scope re-raised its panic:
    /// the process died with no fallback.
    ///
    /// Mutation: drop both the catch in the join thread and the hand join on
    /// the error path, and this test's process panics.
    #[test]
    #[ignore = "GPU tier: a join build panic beside a dead worker"]
    fn a_panicking_join_build_beside_a_dead_worker_is_an_error_not_a_crash() {
        use crate::block_whir::cluster_tcp::JOIN_BUILD_PANICS;
        assert_deterministic_cluster();
        let _fault = JoinBuildFault::set(JOIN_BUILD_PANICS);
        falls_back(Some("early-artifacts-exit"), "worker 0 leaf");
    }
}

/// The wrap's claims run on one four-thread pool for the process, the same
/// pool across calls and after a call that panics.
#[cfg(feature = "parallel")]
#[test]
fn the_claims_lane_is_one_pool_for_the_process() {
    let lane = || {
        super::beside_the_prove(|| {
            let threads: std::collections::HashSet<_> =
                rayon::broadcast(|_| std::thread::current().id())
                    .into_iter()
                    .collect();
            Ok((
                rayon::current_num_threads(),
                std::thread::current().name().map(str::to_owned),
                threads,
            ))
        })
        .expect("the lane runs the work")
    };
    let first = lane();
    assert_eq!(first.0, super::CLAIMS_LANE_THREADS);
    assert_eq!(first.1.as_deref(), Some("range-claims-lane"));
    assert_eq!(first.2.len(), super::CLAIMS_LANE_THREADS);
    let panicked = std::panic::catch_unwind(|| {
        super::beside_the_prove(|| -> Result<(), String> { panic!("the claims panic") })
    });
    assert!(panicked.is_err());
    assert_eq!(lane(), first, "the same threads");
}

/// A leaf of more pieces than a streamed execution lands is filled from its whole arena: the
/// pieces' words in order, and a piece that failed ends the leaf. At the limit it still streams.
/// (No block of the two-card corpus comes near the limit: its largest leaf has 20 pieces.)
#[test]
fn a_leaf_over_the_stream_limit_takes_its_whole_arena() {
    let word = |i: u64| -> LfmWord { std::array::from_fn(|lane| FE::from(4 * i + lane as u64)) };
    let over = levels::MAX_STREAM_PIECES + 1;
    let pieces = |n: usize| {
        (0..n).map(move |p| {
            Ok::<_, String>((p, (0..=p as u64).map(|i| word(i + p as u64)).collect()))
        })
    };
    let marks = vec![0u32; over];
    let want: Vec<LfmWord> = pieces(over)
        .flat_map(|p: Result<(usize, Vec<LfmWord>), String>| p.unwrap().1)
        .collect();
    match LeafInput::Pieces(pieces(over)).whole_over(&marks, Clock::default()) {
        Ok(LeafInput::Whole(words)) => assert!(words == want, "the pieces' words in order"),
        _ => panic!("a leaf over the limit takes its whole arena"),
    }
    let at_limit = LeafInput::Pieces(pieces(over - 1)).whole_over(&marks[1..], Clock::default());
    assert!(matches!(at_limit, Ok(LeafInput::Pieces(_))));
    let broken = pieces(over - 1).chain(std::iter::once(Err("a lost piece".to_string())));
    let refused = LeafInput::Pieces(broken).whole_over(&marks, Clock::default());
    assert_eq!(refused.err().as_deref(), Some("a lost piece"));
}
