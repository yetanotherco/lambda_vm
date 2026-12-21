//! Route 2, the front as data (D-ROUTE2-FRONT-S, ruling "construction B"): the WHIR transcript's
//! state after the block statement `S` is a record of the descriptor, and the fixed level-1
//! program starts its main sponge from those cells. No byte of `S` enters the circuit.
//!
//! The transcript hash is [`Blake3Std`]: one BLAKE3 chunk that never ends (counter 0 at every
//! block, also past 1,024 bytes), so its state after any prefix is one chaining value plus the
//! pending block ([`ChainMidstate`]). [`front_seed`] reads that state off the native hasher after
//! `S`; [`resume`] is the native transcript continued from it.
//!
//! `S` is padded natively to a multiple of eight bytes and is longer than one block, so the seed
//! always has a block compressed (`started`) and its pending block holds `8..=64` live bytes:
//! the cursor is one of `2, 4, ..., 16` halves ([`FRONT_CURSORS`]). A full last block stays
//! pending, as the streaming hasher keeps it until it knows more data follows: `q = (L_S − 1) / 64`
//! blocks are compressed.
#![allow(
    clippy::cloned_ref_to_slice_refs,
    reason = "tests: one-element slices kept as written"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]
#![allow(
    dead_code,
    reason = "route-2 PoC: items kept for the staged pieces and their tests"
)]

// Wired into the fixed leaf by piece 4; until then only the tests read it.

#[cfg(not(feature = "blake2b-320"))]
use crypto::hash::blake3::Blake3Std;
use crypto::hash::blake3::chain::BLOCK_LEN;
#[cfg(not(feature = "blake2b-320"))]
use crypto::hash::blake3::chain::ChainMidstate;

use super::keccak_host::BYTES_PER_HALF;

/// The seed's cells: the chaining value (8), the pending block (16), the cursor (1).
#[cfg(not(feature = "blake2b-320"))]
pub(crate) const FRONT_SEED_WORDS: usize = 25;
/// Under `blake2b-320` ([`b2::FrontSeed`]): the chaining value (16 `u32` lanes), the bytes
/// compressed (1), the pending block (32 halves), the cursor (1).
#[cfg(feature = "blake2b-320")]
pub(crate) const FRONT_SEED_WORDS: usize = 50;
#[cfg(feature = "blake2b-320")]
pub(crate) use b2::{FrontSeed, front_seed};

/// The 160-bit suite's FRONT: the BLAKE2b-320 transcript's state after the statement.
#[cfg(feature = "blake2b-320")]
pub(crate) mod b2 {
    use super::{BYTES_PER_HALF, FRONT_SEED_WORDS, STATEMENT_ALIGN};
    use crypto::hash::blake2b::{B2_BLOCK, Blake2b320ChainSponge};

    /// The transcript's state after the statement ([`crypto::hash::blake2b::B2Midstate`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct FrontSeed {
        /// The chaining value after the compressed blocks, sixteen little-endian `u32` lanes.
        pub cv: [u32; 16],
        /// The bytes compressed (a multiple of 128).
        pub counter: u32,
        /// The pending block as thirty-two little-endian halves, zero at and past the cursor.
        pub pending: [u32; 32],
        /// The pending halves, one of [`super::super::route2_sponge::B2_FRONT_CURSORS`].
        pub cursor: u32,
    }

    impl FrontSeed {
        /// The record's words in descriptor order: `cv[0..16]`, `counter`, `pending[0..32]`,
        /// `cursor`.
        pub(crate) fn words(&self) -> [u32; FRONT_SEED_WORDS] {
            let mut out = [0u32; FRONT_SEED_WORDS];
            out[..16].copy_from_slice(&self.cv);
            out[16] = self.counter;
            out[17..49].copy_from_slice(&self.pending);
            out[49] = self.cursor;
            out
        }
    }

    /// The BLAKE2b-320 sponge's state after absorbing the statement bytes `s` (a fresh WHIR
    /// sponge, then the statement's calls, which concatenate to `s`). Refuses a statement of at
    /// most one block or not a multiple of eight bytes, and a state not of that shape.
    pub(crate) fn front_seed(s: &[u8]) -> Result<FrontSeed, String> {
        if s.len() <= B2_BLOCK || !s.len().is_multiple_of(STATEMENT_ALIGN) {
            return Err(format!(
                "a front seed needs a statement longer than {B2_BLOCK} bytes and a multiple of \
                 {STATEMENT_ALIGN}, not {} bytes",
                s.len()
            ));
        }
        let mut h = Blake2b320ChainSponge::default();
        h.absorb(s);
        let m = h.midstate();
        let q = (s.len() - 1) / B2_BLOCK;
        let live = s.len() - B2_BLOCK * q;
        if m.counter != (B2_BLOCK * q) as u64
            || m.block_len != live
            || !m.block_len.is_multiple_of(2 * BYTES_PER_HALF)
            || m.counter >= 1 << 32
        {
            return Err(format!(
                "the transcript's state after {} bytes is not one compressed prefix and {live} \
                 pending bytes",
                s.len()
            ));
        }
        let lanes: Vec<u32> =
            m.h.iter()
                .flat_map(|w| [*w as u32, (*w >> 32) as u32])
                .collect();
        Ok(FrontSeed {
            cv: core::array::from_fn(|i| lanes[i]),
            counter: m.counter as u32,
            pending: core::array::from_fn(|i| {
                u32::from_le_bytes(m.block[4 * i..4 * i + 4].try_into().expect("four bytes"))
            }),
            cursor: (m.block_len / BYTES_PER_HALF) as u32,
        })
    }
}

/// `u32` halves in a 64-byte block.
pub(crate) const FRONT_PENDING_HALVES: usize = BLOCK_LEN / BYTES_PER_HALF;

/// The cursors (pending halves) a seed can hold: the statement is a multiple of eight bytes, so
/// its pending block holds a multiple of two halves, at least two and at most a full block.
pub(crate) const FRONT_CURSORS: [usize; 8] = [2, 4, 6, 8, 10, 12, 14, 16];

/// The statement's byte alignment ([`crate::statement::statement_padding`]).
const STATEMENT_ALIGN: usize = crate::statement::FELT_BYTES;

/// The transcript's state after the statement: what the descriptor's FRONT record carries.
#[cfg(not(feature = "blake2b-320"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrontSeed {
    /// The chaining value after `q = (L_S − 1) / 64` blocks.
    pub cv: [u32; 8],
    /// The pending block as sixteen little-endian halves, zero at and past the cursor.
    pub pending: [u32; FRONT_PENDING_HALVES],
    /// The pending halves, one of [`FRONT_CURSORS`].
    pub cursor: u32,
}

#[cfg(not(feature = "blake2b-320"))]
impl FrontSeed {
    /// The record's words in descriptor order: `cv[0..8]`, `pending[0..16]`, `cursor`.
    pub(crate) fn words(&self) -> [u32; FRONT_SEED_WORDS] {
        let mut out = [0u32; FRONT_SEED_WORDS];
        out[..8].copy_from_slice(&self.cv);
        out[8..24].copy_from_slice(&self.pending);
        out[24] = self.cursor;
        out
    }

    /// The hasher's state this seed stands for.
    fn midstate(&self) -> ChainMidstate {
        ChainMidstate {
            cv: self.cv,
            block: self.pending,
            block_len: BYTES_PER_HALF * self.cursor as usize,
            started: true,
        }
    }
}

/// The transcript's state after absorbing the statement bytes `s` into a fresh WHIR sponge
/// (`whir_sponge()` then `absorb_block`, whose calls concatenate to `s`). Refuses a statement of at
/// most one block or of a length that is not a multiple of eight: no admitted statement has one,
/// and the seed's shape (a block compressed, an even cursor) rests on both.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn front_seed(s: &[u8]) -> Result<FrontSeed, String> {
    if s.len() <= BLOCK_LEN || !s.len().is_multiple_of(STATEMENT_ALIGN) {
        return Err(format!(
            "a front seed needs a statement longer than {BLOCK_LEN} bytes and a multiple of \
             {STATEMENT_ALIGN}, not {} bytes",
            s.len()
        ));
    }
    let mut h = Blake3Std::new();
    digest::Update::update(&mut h, s);
    let m = h.midstate();
    let q = (s.len() - 1) / BLOCK_LEN;
    let live = s.len() - BLOCK_LEN * q;
    // The hasher's own state, checked against the shape the circuit assumes (fail closed).
    if !m.started || m.block_len != live || !m.block_len.is_multiple_of(2 * BYTES_PER_HALF) {
        return Err(format!(
            "the transcript's state after {} bytes is not one compressed prefix and {live} \
             pending bytes",
            s.len()
        ));
    }
    let cursor = m.block_len / BYTES_PER_HALF;
    debug_assert!(FRONT_CURSORS.contains(&cursor));
    Ok(FrontSeed {
        cv: m.cv,
        pending: m.block,
        cursor: cursor as u32,
    })
}

// ======================= piece 3: descriptor v5 =======================

/// The descriptor encoding with the front, output and id records (ruling B): the identity as eight
/// `u32` limbs, v4's records unchanged and in v4's order, then FRONT, OUTPUT and ID. A verifier
/// constant (prefix bytes `32..40`). 6 with KEY_VERSION 4: a short walk group is class W, so every
/// W group carries an opening `(h, t)` record (5 is the version before; the encoding hashed in the
/// fixed program is this one). 7: a LABEL record, one word a group (its commit-time label, the
/// pair's owner bit included), between v4's records and FRONT; level 1 absorbs these very cells in
/// every group's commit-time prefix (the pair's format, review R-ROUTE2-PAIR-FMT F1 / F2).
pub(crate) const DESCRIPTOR_V5: u64 = 7;

/// Lane 134 (whole-group masks): a CEILING descriptor, v5 plus a PRESENCE record (one word a
/// group of the ceiling's class sequence, after LABEL and before FRONT). Its own version, so a
/// ceiling digest never equals an exact one. A verifier constant.
pub(crate) const DESCRIPTOR_V5_CEILING: u64 = 8;

/// Lane 134: the positions of a ceiling class sequence that may be absent: every group but the
/// page group and the true-last K (both present in every governed statement).
pub(crate) fn maskable_groups(classes: &str) -> Vec<bool> {
    let cs: Vec<Option<char>> = classes.chars().map(Some).collect();
    let last_k = crate::block_whir::slot_plan::last_k_of(&cs);
    classes
        .chars()
        .enumerate()
        .map(|(g, c)| c != 'P' && Some(g) != last_k)
        .collect()
}

/// The public output's length, pinned per catalog entry by governance (192 bytes, the ethrex
/// guest's): the OUTPUT record is this many byte words and carries no length cell. A statement
/// whose output is another length is not governed by route 2 (piece 6 pins it in
/// `whir_block::route2_output_governed`, one rule of `whir_block::r2_leaf_governs`).
pub(crate) const FRONT_OUTPUT_LEN: usize = 192;

/// `u32` limbs of a node-width digest (8; 10 under `blake2b-320`).
pub(crate) use super::route2_descriptor::DIGEST_LIMBS;

/// `u32` limbs of the statement's flat id (the ID record): a node, 8 limbs under BLAKE3, 10 under
/// `blake2b-320`.
pub(crate) const ID_LIMBS: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES / 4;

/// The words v5 adds after v4's records: FRONT, OUTPUT, ID.
pub(crate) const FRONT_RECORD_WORDS: usize = FRONT_SEED_WORDS + FRONT_OUTPUT_LEN + ID_LIMBS;

/// A node (the statement's flat id) as its little-endian `u32` limbs, one word each.
pub(crate) fn node_limbs(d: &multilinear::whir_commit::Commitment) -> [u64; ID_LIMBS] {
    core::array::from_fn(|i| {
        u64::from(u32::from_le_bytes([
            d[4 * i],
            d[4 * i + 1],
            d[4 * i + 2],
            d[4 * i + 3],
        ]))
    })
}

/// A node-width digest as little-endian `u32` limbs, one word each.
pub(crate) use super::route2_descriptor::digest_limbs;

/// The descriptor v5 prefix: v2's (B1's with the profile byte), version 5 (in the build's
/// version space).
pub(crate) fn descriptor_v5_prefix(classes: &str, profile: u8) -> Result<[u8; 64], String> {
    super::route2_routing::versioned_prefix(classes, profile, DESCRIPTOR_V5)
}

/// The FRONT, OUTPUT and ID records: the seed's words, the output's 192 bytes one word each,
/// the flat id's limbs (`crate::statement::elf_digest(S)`: `Keccak256(S)`, BLAKE2b-320 under
/// `blake2b-320`). Refuses an output that is not [`FRONT_OUTPUT_LEN`] bytes.
pub(crate) fn front_records(
    seed: &FrontSeed,
    output: &[u8],
    legacy_id: &super::route2_descriptor::DescDigest,
) -> Result<Vec<u64>, String> {
    if output.len() != FRONT_OUTPUT_LEN {
        return Err(format!(
            "route 2: a public output of {} bytes, not the entry's {FRONT_OUTPUT_LEN}",
            output.len()
        ));
    }
    let mut out = Vec::with_capacity(FRONT_RECORD_WORDS);
    out.extend(seed.words().map(u64::from));
    out.extend(output.iter().map(|&b| u64::from(b)));
    out.extend(node_limbs(legacy_id));
    Ok(out)
}

/// Descriptor v5 of an admitted statement: the words, their digest under the v5 prefix
/// ([`super::route2_descriptor::desc_hash`]: `Blake3Std`; BLAKE2b-320 under `blake2b-320`), and
/// the arena level 1 reads ([`emit_descriptor_v5_cells`]). `statement_id` is
/// `statement_identity(calls)`; `seed` is `front_seed(S)`, `output` the statement's public output,
/// `legacy_id` the flat id `crate::statement::elf_digest(S)`, all from the one admitted `S`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn descriptor_v5_with(
    statement_id: &super::route2_descriptor::DescDigest,
    profile: u8,
    schedule: &crate::block_whir::slot_plan::SlotSchedule,
    routes: &[super::route2_routing::StreamRoute],
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    openings: &[(usize, usize)],
    members: &[u64],
    seed: &FrontSeed,
    output: &[u8],
    legacy_id: &super::route2_descriptor::DescDigest,
    labels: &[usize],
) -> Result<(Vec<u64>, super::route2_descriptor::DescDigest, Vec<u64>), String> {
    descriptor_v5_with_presence(
        statement_id,
        profile,
        schedule,
        routes,
        caps_of,
        openings,
        members,
        seed,
        output,
        legacy_id,
        labels,
        None,
    )
}

/// [`descriptor_v5_with`]; lane 134: with `presence` (a ceiling descriptor, one bit a group of
/// `schedule`'s class sequence, derived by the host from the admitted statement's placement) the
/// PRESENCE record follows LABEL and the prefix is [`DESCRIPTOR_V5_CEILING`]'s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn descriptor_v5_with_presence(
    statement_id: &super::route2_descriptor::DescDigest,
    profile: u8,
    schedule: &crate::block_whir::slot_plan::SlotSchedule,
    routes: &[super::route2_routing::StreamRoute],
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    openings: &[(usize, usize)],
    members: &[u64],
    seed: &FrontSeed,
    output: &[u8],
    legacy_id: &super::route2_descriptor::DescDigest,
    labels: &[usize],
    presence: Option<&[bool]>,
) -> Result<(Vec<u64>, super::route2_descriptor::DescDigest, Vec<u64>), String> {
    if let Some(p) = presence
        && p.len() != schedule.classes.len()
    {
        return Err(format!(
            "route 2: {} presence bits for {} groups",
            p.len(),
            schedule.classes.len()
        ));
    }
    let presence: Vec<u64> = presence
        .map(|p| p.iter().map(|&x| u64::from(x)).collect())
        .unwrap_or_default();
    use super::route2_descriptor::{IDENTITY_WORDS, identity_words};
    if labels.len() != schedule.classes.len() {
        return Err(format!(
            "route 2: {} labels for {} groups",
            labels.len(),
            schedule.classes.len()
        ));
    }
    let labels: Vec<u64> = labels.iter().map(|&l| l as u64).collect();
    let (v4_words, _, v4_arena) = super::route2_routing::descriptor_v4_with(
        statement_id,
        profile,
        schedule,
        routes,
        caps_of,
        openings,
        members,
    )?;
    // v4 opens with the identity's words (four big-endian `u64`s; its limbs in a 40-byte build):
    // v5 replaces exactly those with the limbs.
    let v4_identity = identity_words(statement_id);
    if v4_words[..IDENTITY_WORDS] != v4_identity[..]
        || v4_arena[..IDENTITY_WORDS] != v4_identity[..]
    {
        return Err("route 2: descriptor v4 does not open with the identity's words".into());
    }
    let limbs = digest_limbs(statement_id);
    let records = front_records(seed, output, legacy_id)?;
    let mut words: Vec<u64> = limbs.to_vec();
    words.extend_from_slice(&v4_words[IDENTITY_WORDS..]);
    words.extend_from_slice(&labels);
    words.extend_from_slice(&presence);
    words.extend_from_slice(&records);
    let mut arena: Vec<u64> = limbs.to_vec();
    arena.extend_from_slice(&v4_arena[IDENTITY_WORDS..]);
    arena.extend_from_slice(&labels);
    arena.extend_from_slice(&presence);
    arena.extend_from_slice(&records);
    let prefix = if presence.is_empty() {
        descriptor_v5_prefix(&schedule.classes, profile)?
    } else {
        super::route2_routing::versioned_prefix(&schedule.classes, profile, DESCRIPTOR_V5_CEILING)?
    };
    let digest = super::route2_descriptor::desc_hash(&prefix, &words);
    Ok((words, digest, arena))
}

/// A test-only deviation of [`emit_descriptor_v5_cells`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum V5Mutation {
    Honest,
    /// The FRONT words hashed are a second hinted copy (after the descriptor), not the cells
    /// handed to the sponge.
    FrontRecordNotHashed,
}

/// Descriptor v5's level-1 cells: v4's records, the identity limbs, the front seed (the cells the
/// sponge starts from), the output bytes and the legacy id limbs, all under the v5 digest.
pub(crate) struct DescriptorV5Cells {
    pub v4: super::route2_routing::DescriptorV4Cells,
    pub identity: [super::builder::Felt; DIGEST_LIMBS],
    pub front: super::route2_sponge::FrontSeedCells,
    /// The LABEL record: each group's commit-time label cell, in statement order (hashed).
    pub labels: Vec<super::builder::Felt>,
    /// Lane 134: a ceiling descriptor's PRESENCE cells, one a group (hashed).
    pub presence: Option<Vec<super::builder::Felt>>,
    pub output: Vec<super::builder::Felt>,
    pub legacy_id: [super::builder::Felt; ID_LIMBS],
    /// The arena word after the descriptor's.
    pub end: u32,
}

/// Level 1's descriptor v5 ([`descriptor_v5_with`]'s arena from `base`): every cell hinted once
/// and hashed under the v5 prefix (a program constant); the digest is not published here (the
/// fixed mode publishes it at the one bind site). The FRONT cells returned ARE the hashed cells:
/// [`super::route2_sponge::CursorSponge::seeded`] must start from them, not from a second hint.
pub(crate) fn emit_descriptor_v5_cells(
    b: &mut super::builder::LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
) -> Result<DescriptorV5Cells, String> {
    emit_descriptor_v5_cells_with(
        b,
        arena,
        base,
        classes,
        profile,
        caps_of,
        V5Mutation::Honest,
    )
}

pub(crate) fn emit_descriptor_v5_cells_with(
    b: &mut super::builder::LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    mutation: V5Mutation,
) -> Result<DescriptorV5Cells, String> {
    emit_descriptor_v5_cells_ceiling(b, arena, base, classes, profile, caps_of, mutation, false)
}

/// [`emit_descriptor_v5_cells_with`]; lane 134: with `ceiling` the PRESENCE record (one cell a
/// group, after LABEL) is hinted and hashed under [`DESCRIPTOR_V5_CEILING`]'s prefix. Each cell
/// is held boolean; a position [`maskable_groups`] does not name is held at one; every slot of a
/// group is present only if its group is (`p_slot · (1 − p_group) = 0`: an active member implies
/// an active parent).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_descriptor_v5_cells_ceiling(
    b: &mut super::builder::LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    mutation: V5Mutation,
    ceiling: bool,
) -> Result<DescriptorV5Cells, String> {
    use super::builder::Felt;
    let prefix = if ceiling {
        super::route2_routing::versioned_prefix(classes, profile, DESCRIPTOR_V5_CEILING)?
    } else {
        descriptor_v5_prefix(classes, profile)?
    };
    let (mut hashed, records) = super::route2_routing::emit_v4_records(
        b,
        arena,
        base,
        classes,
        caps_of,
        DIGEST_LIMBS as u32,
    )?;
    let identity: [Felt; DIGEST_LIMBS] = core::array::from_fn(|i| hashed[i]);
    let mut at = records.end();
    let mut hint = |b: &mut super::builder::LfmBuilder| {
        at += 1;
        b.hint_felt(arena, at - 1)
    };
    // The LABEL record first (the arena's order: after v4's records, before the FRONT record).
    let labels: Vec<Felt> = classes.chars().map(|_| hint(b)).collect();
    // Lane 134: the PRESENCE record (a ceiling descriptor only).
    let presence: Vec<Felt> = if ceiling {
        classes.chars().map(|_| hint(b)).collect()
    } else {
        Vec::new()
    };
    #[cfg(not(feature = "blake2b-320"))]
    let (front, mut front_words) = {
        let cv: [Felt; 8] = core::array::from_fn(|_| hint(b));
        let pending: [Felt; FRONT_PENDING_HALVES] = core::array::from_fn(|_| hint(b));
        let cursor = hint(b);
        let mut front_words: Vec<Felt> = Vec::with_capacity(FRONT_SEED_WORDS);
        front_words.extend_from_slice(&cv);
        front_words.extend_from_slice(&pending);
        front_words.push(cursor);
        (
            super::route2_sponge::SeedCells {
                cv,
                pending,
                cursor,
            },
            front_words,
        )
    };
    // The 160-bit suite's FRONT record ([`b2::FrontSeed::words`]' order).
    #[cfg(feature = "blake2b-320")]
    let (front, mut front_words) = {
        let cv: [Felt; 16] = core::array::from_fn(|_| hint(b));
        let counter = hint(b);
        let pending: [Felt; 32] = core::array::from_fn(|_| hint(b));
        let cursor = hint(b);
        let mut front_words: Vec<Felt> = Vec::with_capacity(FRONT_SEED_WORDS);
        front_words.extend_from_slice(&cv);
        front_words.push(counter);
        front_words.extend_from_slice(&pending);
        front_words.push(cursor);
        (
            super::route2_sponge::B2SeedCells {
                cv,
                counter,
                pending,
                cursor,
            },
            front_words,
        )
    };
    let output: Vec<Felt> = (0..FRONT_OUTPUT_LEN).map(|_| hint(b)).collect();
    let legacy_id: [Felt; ID_LIMBS] = core::array::from_fn(|_| hint(b));
    if mutation == V5Mutation::FrontRecordNotHashed {
        front_words = (0..FRONT_SEED_WORDS).map(|_| hint(b)).collect();
    }
    hashed.extend_from_slice(&labels);
    hashed.extend_from_slice(&presence);
    hashed.extend(front_words);
    hashed.extend_from_slice(&output);
    hashed.extend_from_slice(&legacy_id);
    let digest = super::route2_descriptor::emit_desc_hash(b, &prefix, &hashed);
    let v4 = records.with_digest(digest);
    if ceiling {
        emit_presence_checks(b, classes, &presence, &v4.v3.v2.slots)?;
    }
    Ok(DescriptorV5Cells {
        v4,
        identity,
        front,
        labels,
        presence: ceiling.then_some(presence),
        output,
        legacy_id,
        end: at,
    })
}

/// Lane 134: the PRESENCE record's checks (see [`emit_descriptor_v5_cells_ceiling`]).
fn emit_presence_checks(
    b: &mut super::builder::LfmBuilder,
    classes: &str,
    presence: &[super::builder::Felt],
    slots: &[super::route2_descriptor::SlotCells],
) -> Result<(), String> {
    use crate::tables::types::FE;
    let maskable = maskable_groups(classes);
    let one = b.felt_const(FE::one());
    let zero = b.felt_const(FE::zero());
    let mut s = 0usize;
    for (g, c) in classes.chars().enumerate() {
        let p = presence[g];
        let sq = b.mul(p, p);
        b.assert_eq(sq, p);
        if !maskable[g] {
            b.assert_eq(p, one);
        }
        let absent = b.sub(one, p);
        let n: usize = crate::block_whir::slot_plan::class_list(c)
            .iter()
            .map(|(_, n)| n)
            .sum();
        for slot in slots
            .get(s..s + n)
            .ok_or("route 2 ceiling: the slots end before the groups")?
        {
            let bad = b.mul(slot.presence, absent);
            b.assert_eq(bad, zero);
        }
        s += n;
    }
    if s != slots.len() {
        return Err("route 2 ceiling: slots past the groups".into());
    }
    Ok(())
}
