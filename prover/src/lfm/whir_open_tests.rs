//! Gates for the WHIR query opening.
//!
//! The commitment under test is a real one — `CodewordCommitment` over a real
//! codeword, opened at a real index — so the leaf the machine recomputes is the
//! leaf a committer actually hashed, and the path is a path the tree actually
//! produced. `from_codeword_on_host` rather than `from_codeword`, so no test
//! here asks for a card. Under the BLAKE3 base: `Blake3Whir` commitments, a
//! `WrapHash::Blake3` builder, every digest two words.

use multilinear::whir_commit::{CodewordCommitment, CosetOpening, verify_opening};
use multilinear::whir_hash::Blake3Whir;

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::builder::{Ext, Felt, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::edsl::{WrapDigest, WrapHash};
use super::executor::execute;
use super::validator::validate;
use super::whir_chain::byte_digest_words;
use super::whir_open::{BlockValues, CapCells, RootLanes, TreeAuth, emit_verify_opening_at};
use super::word::{LfmWord, ext_word};

type F = GoldilocksField;
type E = GoldilocksExtension;

/// The executor's socket; a BLAKE3 leg has no socket row.
const SOCKET: super::hash::HasherKind = crate::hash_pin::LEVELS_HASH_SOCKET;

fn builder() -> LfmBuilder {
    LfmBuilder::new().with_wrap_hash(WrapHash::Blake3)
}

/// Two hinted words as one digest.
fn hint_digest(b: &mut LfmBuilder, arena: super::instr::ArenaId, at: u32) -> WrapDigest {
    WrapDigest::from_pair(b.hint_word(arena, at), b.hint_word(arena, at + 1))
}

fn base(v: u64) -> FE {
    FE::from(v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 3)
}

fn ext(v: u64) -> FEE {
    FEE::new([base(v), base(v ^ 0x5151), base(v.wrapping_add(7))])
}

/// A base word `(v, 0, 0, 0)` — what a hinted base opening value must be, and
/// what [`the_leaf_pins_a_hinted_base_value_to_its_low_lane`] shows the bus
/// forces it to be.
fn base_word(v: FE) -> LfmWord {
    [v, FE::zero(), FE::zero(), FE::zero()]
}

/// One shape: the codeword's log size, the fold, and which field the block is
/// held in. `(log_domain, log_folding)` gives a tree of `log_domain −
/// log_folding` levels and a block of `2^log_folding` values.
struct Shape {
    log_domain: usize,
    log_folding: usize,
}

/// The shapes a chain actually reaches, small enough to commit on a laptop: a
/// block of two (the `S mod k` tail round's width), of four, and the production
/// sixteen; and a one-level tree, where the walk's loop runs once.
const SHAPES: &[Shape] = &[
    Shape {
        log_domain: 6,
        log_folding: 1,
    },
    Shape {
        log_domain: 6,
        log_folding: 2,
    },
    Shape {
        log_domain: 8,
        log_folding: 4,
    },
    Shape {
        log_domain: 5,
        log_folding: 4,
    },
];

/// The arena, in the order [`opening_program`] hints it: the block's values,
/// then two words per sibling, then the root's two, then the index.
fn opening_arena(
    values: &[LfmWord],
    siblings: &[LfmWord],
    root: &[u8; 32],
    index: usize,
) -> Vec<LfmWord> {
    let mut words = values.to_vec();
    words.extend_from_slice(siblings);
    words.extend(byte_digest_words(root));
    words.push([FE::from(index as u64), FE::zero(), FE::zero(), FE::zero()]);
    words
}

/// Hints in that order, decomposes the index in ONE `BitDec` — which is what
/// `WhirTranscript::sample_u64_pow2` emits, so the assembled verifier hands
/// these bits over rather than rebuilding them — and publishes the root so the
/// program has an output.
fn opening_program(block: usize, is_ext: bool, depth: usize) -> LfmProgram {
    let mut b = builder();
    let arena = b.declare_arena((block + 2 * depth + 3) as u32);

    // ⚠ Only the field this round holds is hinted. Building both vectors and
    // choosing between them afterwards hints the block TWICE, which F1 caught
    // as `Hint 11` where the shape says nine.
    let mut base_values: Vec<Felt> = Vec::new();
    let mut ext_values: Vec<Ext> = Vec::new();
    if is_ext {
        ext_values = (0..block)
            .map(|i| b.hint_word(arena, i as u32).as_ext())
            .collect();
    } else {
        base_values = (0..block).map(|i| b.hint_felt(arena, i as u32)).collect();
    }

    let siblings: Vec<WrapDigest> = (0..depth)
        .map(|i| hint_digest(&mut b, arena, (block + 2 * i) as u32))
        .collect();
    let root = hint_digest(&mut b, arena, (block + 2 * depth) as u32);
    let root_lanes = RootLanes::unpack(&mut b, root);
    let index = b.hint_felt(arena, (block + 2 * depth + 2) as u32);
    let bits = b.bit_dec(index, depth);

    let values = if is_ext {
        BlockValues::Ext(&ext_values)
    } else {
        BlockValues::Base(&base_values)
    };
    emit_verify_opening_at(&mut b, values, &bits, &siblings, &root_lanes);
    b.public(root[0]);

    let program = compile(b.finish());
    validate(&program).expect("the opening leg must be admissible");
    program
}

/// Commits a base-field codeword and opens one block.
fn base_commitment(shape: &Shape, seed: u64) -> (CodewordCommitment<F, Blake3Whir>, Vec<FE>) {
    let codeword: Vec<FE> = (0..1usize << shape.log_domain)
        .map(|i| base(seed + i as u64))
        .collect();
    let commitment = CodewordCommitment::<F, Blake3Whir>::from_codeword_on_host(
        codeword.clone(),
        shape.log_folding,
    )
    .expect("the codeword commits");
    (commitment, codeword)
}

/// The same over the cubic extension — every block but round 0's current one.
fn ext_commitment(shape: &Shape, seed: u64) -> CodewordCommitment<E, Blake3Whir> {
    let codeword: Vec<FEE> = (0..1usize << shape.log_domain)
        .map(|i| ext(seed + i as u64))
        .collect();
    CodewordCommitment::<E, Blake3Whir>::from_codeword_on_host(codeword, shape.log_folding)
        .expect("the codeword commits")
}

fn siblings_of<V: math::field::traits::IsField>(opening: &CosetOpening<V>) -> Vec<LfmWord> {
    opening
        .proof
        .merkle_path
        .iter()
        .flat_map(byte_digest_words)
        .collect()
}

/// ★ The tamper arm, in the three halves this lane's legs use: the untouched
/// opening EXECUTES (or the refusals below are refusals of nothing), the HOST
/// rejects each forgery, and the machine refuses it.
///
/// Four sites, each a different part of the argument: a value (the leaf moves),
/// a sibling (the path moves), the root (what the walk is compared against),
/// and the INDEX (the same leaf against the same root at the wrong position —
/// the one a walk that ignored its bits would still accept).
#[test]
fn a_tampered_opening_cannot_execute() {
    let shape = &SHAPES[2];
    let block = 1usize << shape.log_folding;
    let depth = shape.log_domain - shape.log_folding;
    let num_leaves = 1usize << depth;
    let index = 3usize;

    let commitment = ext_commitment(shape, 0xB1);
    let root = commitment.root();
    let opening = commitment.open(index).expect("the block opens");
    let program = opening_program(block, true, depth);

    let honest_values: Vec<LfmWord> = opening.values.iter().map(ext_word).collect();
    let honest_siblings = siblings_of(&opening);
    let honest_root = &root;

    assert!(
        verify_opening::<E, Blake3Whir>(&root, depth, index, &opening),
        "the control opening must authenticate"
    );
    assert!(
        execute(
            &program,
            &[opening_arena(
                &honest_values,
                &honest_siblings,
                honest_root,
                index
            )],
            &SOCKET
        )
        .is_ok(),
        "the untouched opening must execute, or the arm below proves nothing"
    );

    // A value: the leaf hashes to something else.
    let mut forged = opening.clone();
    forged.values[block / 2] += FEE::one();
    assert!(
        !verify_opening::<E, Blake3Whir>(&root, depth, index, &forged),
        "the host must reject a corrupted value"
    );
    let values: Vec<LfmWord> = forged.values.iter().map(ext_word).collect();
    assert!(
        execute(
            &program,
            &[opening_arena(&values, &honest_siblings, honest_root, index)],
            &SOCKET
        )
        .is_err(),
        "the machine must refuse a corrupted value"
    );

    // A sibling: the path walks somewhere else.
    let mut forged = opening.clone();
    forged.proof.merkle_path[0][0] ^= 1;
    assert!(
        !verify_opening::<E, Blake3Whir>(&root, depth, index, &forged),
        "the host must reject a corrupted sibling"
    );
    assert!(
        execute(
            &program,
            &[opening_arena(
                &honest_values,
                &siblings_of(&forged),
                honest_root,
                index
            )],
            &SOCKET
        )
        .is_err(),
        "the machine must refuse a corrupted sibling"
    );

    // The root: the walk arrives, at the wrong place.
    let mut wrong_root = root;
    wrong_root[0] ^= 1;
    assert!(
        !verify_opening::<E, Blake3Whir>(&wrong_root, depth, index, &opening),
        "the host must reject a wrong root"
    );
    assert!(
        execute(
            &program,
            &[opening_arena(
                &honest_values,
                &honest_siblings,
                &wrong_root,
                index
            )],
            &SOCKET
        )
        .is_err(),
        "the machine must refuse a wrong root"
    );

    // The INDEX: the right leaf and the right path, at the wrong position. A
    // walk that took the same order at every level would pass everything above
    // and fail only here.
    let elsewhere = (index + 1) % num_leaves;
    assert!(
        !verify_opening::<E, Blake3Whir>(&root, depth, elsewhere, &opening),
        "the host must reject an opening claimed at the wrong index"
    );
    assert!(
        execute(
            &program,
            &[opening_arena(
                &honest_values,
                &honest_siblings,
                honest_root,
                elsewhere
            )],
            &SOCKET
        )
        .is_err(),
        "the machine must refuse an opening claimed at the wrong index"
    );
}

/// ★ The bus pins a hinted base value's upper lanes, which is what makes it
/// safe for the fold to lift one.
///
/// A hint constrains nothing — `hint_felt` is `hint_word` retyped — so lanes
/// 1–3 of a round-0 opening value are free as far as the arena is concerned,
/// and `Felt::as_ext` would carry them into the fold as coordinates. The leaf's
/// `Pack` is what forbids it: `Pack` receives each lane as a `base_token`
/// `(addr, v, 0, 0, 0)`, and the memory bus is a multiset, so the arena's
/// word-token send can only balance when those lanes are zero.
///
/// This is a property of the MACHINE, not of the emitter, so it is checked the
/// only way it can be: the same program, the same valid opening, one arena word
/// with a nonzero upper lane. The control is the same word with a zero one.
///
/// ⚠ What this actually watches is the EXECUTOR's half — `Pack` reads its lanes
/// through `read_base` and refuses a word with a nonzero upper lane
/// (`executor.rs:871`), which is why the variant is named here rather than
/// settling for `is_err`: a refusal for some other reason would be a refusal
/// this test could not tell apart from the one it exists for. The half that
/// carries the SOUNDNESS is the AIR's, and no test reaches it — it is the
/// `base_token` on `Pack`'s receive, read at `chips.rs:1934-1937`.
#[test]
fn the_leaf_pins_a_hinted_base_value_to_its_low_lane() {
    let shape = &SHAPES[1];
    let block = 1usize << shape.log_folding;
    let depth = shape.log_domain - shape.log_folding;
    let index = 2usize;

    let (commitment, _) = base_commitment(shape, 0xC3);
    let opening = commitment.open(index).expect("the block opens");
    let program = opening_program(block, false, depth);
    let siblings = siblings_of(&opening);
    let root = commitment.root();

    let honest: Vec<LfmWord> = opening.values.iter().copied().map(base_word).collect();
    assert!(
        execute(
            &program,
            &[opening_arena(&honest, &siblings, &root, index)],
            &SOCKET
        )
        .is_ok(),
        "the control must execute, or the refusal below is a refusal of nothing"
    );

    let mut smuggled = honest.clone();
    smuggled[0][1] = FE::one();
    let refusal = execute(
        &program,
        &[opening_arena(&smuggled, &siblings, &root, index)],
        &SOCKET,
    )
    .expect_err(
        "a base opening value with a nonzero lane 1 must have no execution: the leaf's \
         Pack is what pins it, and the fold lifts these values through Felt::as_ext",
    );
    println!("smuggled lane 1 refused with: {refusal:?}");
    assert!(
        matches!(refusal, super::executor::LfmExecError::NotBaseWord(_)),
        "the refusal must be the base-word check at the leaf's Pack, not some other \
         failure that happens to also stop the program: got {refusal:?}"
    );
}

// =============================================================================
// W1: openings against a Merkle cap
// =============================================================================

/// A tree of 64 leaves (depth 6) over ext blocks of two, capped at `c`.
fn capped_commitment() -> CodewordCommitment<E, Blake3Whir> {
    ext_commitment(
        &Shape {
            log_domain: 7,
            log_folding: 1,
        },
        0xCA9,
    )
}

/// Arena: the cap (`2^c` nodes, two words each), the root's two words, then
/// per opening its block, its `depth − c` siblings (two words each) and its
/// index.
fn capped_arena(
    commitment: &CodewordCommitment<E, Blake3Whir>,
    c: usize,
    openings: &[(usize, CosetOpening<E>)],
    cap: &[[u8; 32]],
) -> Vec<LfmWord> {
    let mut words: Vec<LfmWord> = cap.iter().flat_map(byte_digest_words).collect();
    words.extend(byte_digest_words(&commitment.root()));
    let depth = commitment.depth();
    for (index, opening) in openings {
        words.extend(opening.values.iter().map(ext_word));
        words.extend(
            opening.proof.merkle_path[..depth - c]
                .iter()
                .flat_map(byte_digest_words),
        );
        words.push([FE::from(*index as u64), FE::zero(), FE::zero(), FE::zero()]);
    }
    words
}

/// The program [`capped_arena`] feeds: one cap check, then `n` openings through
/// [`TreeAuth::verify_opening`].
fn capped_program(depth: usize, c: usize, n: usize) -> LfmProgram {
    let block = 2usize;
    let mut b = builder();
    let per = block + 2 * (depth - c) + 1;
    let head = 2 * (1usize << c) + 2;
    let arena = b.declare_arena((head + n * per) as u32);
    let cap: Vec<WrapDigest> = (0..1u32 << c)
        .map(|i| hint_digest(&mut b, arena, 2 * i))
        .collect();
    let root = hint_digest(&mut b, arena, 2 << c);
    let root_lanes = [b.unpack(root[0]), b.unpack(root[1])];
    let tree = TreeAuth::Cap(CapCells::authenticate(&mut b, &cap, &root_lanes));
    for q in 0..n {
        let at = (head + q * per) as u32;
        let values: Vec<Ext> = (0..block)
            .map(|i| b.hint_word(arena, at + i as u32).as_ext())
            .collect();
        let siblings: Vec<WrapDigest> = (0..depth - c)
            .map(|i| hint_digest(&mut b, arena, at + (block + 2 * i) as u32))
            .collect();
        let index = b.hint_felt(arena, at + (block + 2 * (depth - c)) as u32);
        let bits = b.bit_dec(index, depth);
        tree.verify_opening(
            &mut b,
            BlockValues::Ext(&values),
            &bits,
            super::whir_open::Siblings::Child(&siblings),
        );
    }
    b.public(root[0]);
    let program = compile(b.finish());
    validate(&program).expect("the capped opening leg must be admissible");
    program
}

/// The host's owner encoding: every path cut to `depth − c`, the first one
/// carrying the cap. Returns the openings and the cap.
#[allow(clippy::type_complexity)]
fn open_capped(
    commitment: &CodewordCommitment<E, Blake3Whir>,
    c: usize,
    indices: &[usize],
) -> (Vec<(usize, CosetOpening<E>)>, Vec<[u8; 32]>) {
    let depth = commitment.depth();
    let openings = commitment
        .open_many_capped(indices, c, true)
        .expect("the blocks open");
    let cap = openings[0].proof.merkle_path[depth - c..].to_vec();
    (indices.iter().copied().zip(openings).collect(), cap)
}

/// ★ The cap mux selects the right node for EVERY index: all 64 leaves of a
/// depth-6 tree opened against a height-3 cap, so all eight top-bit patterns
/// are exercised. A mux level fed a constant (or the wrong bit) picks the
/// wrong node for half the indices and this refuses to execute. And an
/// opening claimed under another top-bit pattern — right leaf, right path,
/// wrong subtree — is refused, host and machine.
#[test]
fn the_cap_mux_selects_every_index() {
    let commitment = capped_commitment();
    let depth = commitment.depth();
    assert_eq!(depth, 6);
    for c in 1..=3usize {
        let all: Vec<usize> = (0..64).collect();
        let (openings, cap) = open_capped(&commitment, c, &all);
        let program = capped_program(depth, c, all.len());
        execute(
            &program,
            &[capped_arena(&commitment, c, &openings, &cap)],
            &SOCKET,
        )
        .unwrap_or_else(|e| panic!("c={c}: the machine refused honest capped openings: {e:?}"));

        // Right leaf and path, claimed in another subtree.
        let (index, opening) = &openings[5];
        let elsewhere = index ^ (1 << (depth - 1));
        let root = commitment.root();
        let (check, _) = crypto::merkle_tree::cap::CappedRoot::from_owner::<
            <Blake3Whir as multilinear::whir_hash::WhirHash>::Backend<E>,
        >(&root, &openings[0].1.proof.merkle_path, depth, c)
        .expect("the owner's cap authenticates");
        let siblings = &opening.proof.merkle_path[..depth - c];
        assert!(multilinear::whir_commit::verify_opening_capped::<
            E,
            Blake3Whir,
        >(&check, *index, opening, siblings));
        assert!(
            !multilinear::whir_commit::verify_opening_capped::<E, Blake3Whir>(
                &check, elsewhere, opening, siblings
            ),
            "c={c}: the host must refuse the wrong subtree"
        );
        let program = capped_program(depth, c, 1);
        let forged = vec![(elsewhere, opening.clone())];
        assert!(
            execute(
                &program,
                &[capped_arena(&commitment, c, &forged, &cap)],
                &SOCKET
            )
            .is_err(),
            "c={c}: the machine must refuse the wrong subtree"
        );
    }
}

/// ★ In-guest: a cap word NO opening reaches, tampered. The
/// walk and the mux of every opening are unaffected, so only the cap-to-root
/// check can refuse it — and it does. A cap word an opening does reach is
/// refused too.
#[test]
fn a_tampered_cap_word_cannot_execute() {
    let commitment = capped_commitment();
    let depth = commitment.depth();
    let c = 3;
    // Two openings, both under cap node 0 (indices < 8).
    let (openings, cap) = open_capped(&commitment, c, &[1, 6]);
    let program = capped_program(depth, c, 2);
    let honest = capped_arena(&commitment, c, &openings, &cap);
    assert!(
        execute(&program, std::slice::from_ref(&honest), &SOCKET).is_ok(),
        "the untouched arena must execute, or the arm proves nothing"
    );
    for node in [5usize, 0] {
        let mut forged = honest.clone();
        forged[2 * node + 1][1] += FE::one();
        assert!(
            execute(&program, &[forged], &SOCKET).is_err(),
            "cap word {node} tampered: the machine must refuse"
        );
    }
}
