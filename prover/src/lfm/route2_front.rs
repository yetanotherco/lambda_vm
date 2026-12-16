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

/// The native WHIR sponge resumed from `seed`: the transcript `whir_sponge()` is after absorbing
/// the statement `seed` came from. Refuses a malformed seed (a cursor outside [`FRONT_CURSORS`], a
/// nonzero pending half at or past it) but cannot tell a reachable chaining value from another, so
/// it is test-only: the verifier needs `front_seed(S)` and the descriptor comparison, never a
/// transcript resumed from data.
#[cfg(all(test, not(feature = "blake2b-320")))]
pub(crate) fn resume(seed: &FrontSeed) -> Result<multilinear::whir_hash::WhirSponge, String> {
    if !FRONT_CURSORS.contains(&(seed.cursor as usize)) {
        return Err(format!("a front cursor of {} halves", seed.cursor));
    }
    let h = Blake3Std::from_midstate(&seed.midstate())
        .ok_or("a pending half at or past the front cursor is not zero")?;
    Ok(multilinear::whir_hash::WhirSponge::from_hasher(h))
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

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::hash::blake3::{BLAKE3_IV, blake3_compress_rounds};
    use multilinear::whir_commit::Commitment;
    use multilinear::whir_hash::{WhirSponge, whir_sponge};

    use super::*;

    /// Review R-ROUTE2-WCLASS L1: the five descriptor encodings share one domain and prefix
    /// layout, so their versions must be pairwise distinct (or two prefixes coincide).
    #[test]
    fn every_descriptor_version_is_distinct() {
        use super::super::route2_descriptor::{DESCRIPTOR_VERSION, suite_version};
        use super::super::route2_routing::{DESCRIPTOR_V2, DESCRIPTOR_V3, DESCRIPTOR_V4};
        let base = [
            DESCRIPTOR_VERSION,
            DESCRIPTOR_V2,
            DESCRIPTOR_V3,
            DESCRIPTOR_V4,
            DESCRIPTOR_V5,
        ];
        // Both suites' version spaces: the 128-bit numbers and the 160-bit `0xA0_0000 | v`; the
        // build's prefixes carry its own space's.
        let mut v = base.to_vec();
        v.extend(base.iter().map(|&x| 0x00A0_0000 | x));
        for &x in &base {
            let want = if cfg!(feature = "blake2b-320") {
                0x00A0_0000 | x
            } else {
                x
            };
            assert_eq!(suite_version(x), want, "the build's version space");
        }
        for i in 0..v.len() {
            for j in i + 1..v.len() {
                assert_ne!(v[i], v[j], "descriptor versions {i} and {j}");
            }
        }
    }
    use crate::tables::types::{FE, FEE};

    /// Statement-like bytes of length `len`, nonzero almost everywhere.
    pub(crate) fn statement(len: usize, salt: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(29).wrapping_add(salt) | 1)
            .collect()
    }

    pub(crate) fn roots(n: usize, salt: u8) -> Vec<Commitment> {
        (0..n)
            .map(|r| core::array::from_fn(|i| (i as u8) ^ (r as u8).wrapping_mul(71) ^ salt))
            .collect()
    }

    pub(crate) fn answers(n: usize, salt: u64) -> Vec<FEE> {
        (0..n)
            .map(|i| {
                let x = salt.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64);
                FEE::new([
                    FE::from(x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 1),
                    FE::from(x ^ 0x0123_4567_89AB_CDEF),
                    FE::from(x.wrapping_add(77)),
                ])
            })
            .collect()
    }

    /// The lengths every piece-1 vector covers: all eight residues of `L_S / 8 mod 8` near the
    /// smallest statement (355 bytes padded), a multiple of 64, and past one chunk (1,024 bytes).
    pub(crate) fn lengths() -> Vec<usize> {
        let mut out: Vec<usize> = (0..8).map(|r| 360 + 8 * r).collect();
        out.extend([384, 448, 1024, 1032, 1088, 1096, 2048, 6_000]);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The same seed spelled out block by block from the IV, with `q` blocks compressed: an
    /// independent derivation of the chaining value and pending block the hasher keeps.
    fn seed_by_blocks(s: &[u8], q: usize) -> (ChainMidstate, usize) {
        let mut cv = BLAKE3_IV;
        for k in 0..q {
            let block: [u32; 16] = core::array::from_fn(|i| {
                let at = BLOCK_LEN * k + 4 * i;
                u32::from_le_bytes([s[at], s[at + 1], s[at + 2], s[at + 3]])
            });
            let flags = crypto::hash::blake3::chain::block_flags(k, q + 2);
            let out = blake3_compress_rounds(&cv, &block, 0, BLOCK_LEN as u32, flags, 7);
            cv.copy_from_slice(&out[..8]);
        }
        let rest = &s[BLOCK_LEN * q..];
        let block: [u32; 16] = core::array::from_fn(|i| {
            let mut w = [0u8; 4];
            for (j, b) in w.iter_mut().enumerate() {
                *b = rest.get(4 * i + j).copied().unwrap_or(0);
            }
            u32::from_le_bytes(w)
        });
        (
            ChainMidstate {
                cv,
                block,
                block_len: rest.len(),
                started: q > 0,
            },
            rest.len() / BYTES_PER_HALF,
        )
    }

    /// The native transcript after `s`, roots and answers, and its `(z, α, β)` and state.
    fn native(s: &[u8], carried: &[Commitment], derived: &[Commitment], ans: &[FEE]) -> Seen {
        let mut t = whir_sponge();
        t.append_bytes(s);
        seen(t, carried, derived, ans)
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Seen {
        before: [u8; 32],
        z: FEE,
        alpha: FEE,
        beta: FEE,
        after: [u8; 32],
    }

    fn seen(
        mut t: WhirSponge,
        carried: &[Commitment],
        derived: &[Commitment],
        ans: &[FEE],
    ) -> Seen {
        stark::multilinear_block::absorb_roots_and_answers(&mut t, carried, derived, ans);
        let before = t.state();
        let (z, alpha, beta) = (
            t.sample_field_element(),
            t.sample_field_element(),
            t.sample_field_element(),
        );
        Seen {
            before,
            z,
            alpha,
            beta,
            after: t.state(),
        }
    }

    /// ★ Piece 1: from the seed of `S` the resumed native sponge draws the native `z, α, β` after
    /// the roots and answers, and holds the native state before and after them, at all eight
    /// residues of `L_S / 8 mod 8`, at multiples of 64 and past 1,024 bytes; the seed is the
    /// block-by-block derivation with `q = (L_S − 1) / 64`; with nothing appended the resumed state
    /// is the native state after `S`.
    #[test]
    fn the_front_seed_resumes_the_native_transcript() {
        let mut residues = [false; 8];
        for len in lengths() {
            let s = statement(len, len as u8);
            let seed = front_seed(&s).expect("an admissible length");
            residues[(len / 8) % 8] = true;
            assert!(FRONT_CURSORS.contains(&(seed.cursor as usize)), "{len}");
            let q = (len - 1) / BLOCK_LEN;
            let (by_blocks, cursor) = seed_by_blocks(&s, q);
            assert_eq!(seed.midstate(), by_blocks, "the seed is q blocks, {len}");
            assert_eq!(seed.cursor as usize, cursor, "{len}");
            for h in cursor..FRONT_PENDING_HALVES {
                assert_eq!(seed.pending[h], 0, "zero past the cursor, {len}");
            }
            // Nothing appended: the native state after S.
            let mut t = whir_sponge();
            t.append_bytes(&s);
            assert_eq!(
                resume(&seed).expect("resumes").state(),
                t.state(),
                "state after S, {len}"
            );
            for (nc, nd, na) in [(1, 0, 0), (3, 2, 5), (2, 4, 1), (5, 1, 7)] {
                let (c, d, a) = (roots(nc, 1), roots(nd, 2), answers(na, len as u64));
                let want = native(&s, &c, &d, &a);
                let got = seen(resume(&seed).expect("resumes"), &c, &d, &a);
                assert_eq!(
                    got, want,
                    "L_S {len}, {nc} carried, {nd} derived, {na} answers"
                );
            }
        }
        assert_eq!(residues, [true; 8], "every residue of L_S / 8 mod 8");
    }

    /// ★ Piece 1 refusals: a statement of at most one block or of a length not a multiple of
    /// eight has no seed; a seed with a cursor outside the reachable set or a nonzero pending half
    /// at the cursor does not resume.
    #[test]
    fn the_front_seed_refuses_what_no_statement_reaches() {
        for len in [0, 8, 56, 64, 361, 364, 1028] {
            assert!(front_seed(&statement(len, 3)).is_err(), "{len}");
        }
        let seed = front_seed(&statement(368, 3)).expect("admissible");
        assert!(resume(&seed).is_ok());
        for cursor in [0, 1, 3, 17, 18] {
            let bad = FrontSeed { cursor, ..seed };
            assert!(resume(&bad).is_err(), "cursor {cursor}");
        }
        let mut junk = seed;
        junk.pending[seed.cursor as usize] = 1;
        assert!(resume(&junk).is_err(), "a live half past the cursor");
    }

    /// ★ Piece 1 mutant `SeedCompressesFullPending` (`q = L_S / 64`): the derivation with one more
    /// block compressed differs from the seed exactly where `L_S` is a multiple of 64 (a full
    /// pending block) and agrees everywhere else, so the vectors at multiples of 64 are what make
    /// the `q` rule load-bearing.
    #[test]
    fn a_seed_that_compresses_a_full_pending_block_diverges_only_at_multiples_of_64() {
        let mut diverged = Vec::new();
        for len in lengths() {
            let s = statement(len, len as u8);
            let seed = front_seed(&s).expect("admissible");
            let (mutant, _) = seed_by_blocks(&s, len / BLOCK_LEN);
            if mutant != seed.midstate() {
                diverged.push(len);
            }
        }
        let multiples: Vec<usize> = lengths().into_iter().filter(|l| l % 64 == 0).collect();
        assert!(!multiples.is_empty());
        assert_eq!(diverged, multiples);
    }

    // ---------------- piece 2: the seeded cursor sponge in the program ----------------

    use crate::lfm::builder::{Felt, LfmBuilder};
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::edsl::WrapHash;
    use crate::lfm::executor::execute;
    use crate::lfm::route2_sponge::{CursorMutation, SeedCells};
    use crate::lfm::transcript_replay::SeedRule;
    use crate::lfm::whir_transcript::WhirTranscript;
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_ext};

    /// The front's shape in a piece-2 program: carried roots (one fixed run), always-live answers,
    /// conditional answers (each under its own presence cell).
    #[derive(Clone, Copy)]
    struct Shape {
        roots: usize,
        fixed: usize,
        cond: usize,
    }

    /// The deviations a program is emitted with.
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Deviation {
        sponge: CursorMutation,
        rule: SeedRule,
    }

    const HONEST: Deviation = Deviation {
        sponge: CursorMutation::Honest,
        rule: SeedRule::Honest,
    };

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true)
    }

    /// Arena: `[seed (25), presence (cond), roots (8 halves each), answers (fixed + cond)]`. The
    /// program publishes the state after the front, `z, α, β`, and the state after them.
    fn front_program(shape: Shape, dev: Deviation) -> LfmProgram {
        let mut b = builder();
        let len = FRONT_SEED_WORDS + shape.cond + 8 * shape.roots + shape.fixed + shape.cond;
        let a = b.declare_arena(len as u32);
        let cell = |b: &mut LfmBuilder, i: usize| b.hint_felt(a, i as u32);
        let cv: [Felt; 8] = core::array::from_fn(|i| cell(&mut b, i));
        let pending: [Felt; FRONT_PENDING_HALVES] = core::array::from_fn(|i| cell(&mut b, 8 + i));
        let cursor = cell(&mut b, 24);
        let seed = SeedCells {
            cv,
            pending,
            cursor,
        };
        let mut at = FRONT_SEED_WORDS;
        let presence: Vec<Felt> = (0..shape.cond).map(|i| cell(&mut b, at + i)).collect();
        at += shape.cond;
        let mut t = WhirTranscript::seeded_with(seed, dev.sponge, dev.rule);
        for _ in 0..shape.roots {
            let halves: Vec<Felt> = (0..8).map(|i| cell(&mut b, at + i)).collect();
            t.absorb_runtime_halves(&halves);
            at += 8;
        }
        for _ in 0..shape.fixed {
            let v = b.hint_word(a, at as u32).as_ext();
            t.absorb_ext(&mut b, v);
            at += 1;
        }
        for p in presence {
            let v = b.hint_word(a, at as u32).as_ext();
            t.absorb_exts_if(&mut b, p, &[v]);
            at += 1;
        }
        let s0 = t.state_digest(&mut b);
        for &c in s0.cells() {
            b.public(c);
        }
        for _ in 0..3 {
            let e = t.sample_ext(&mut b);
            b.public(e.as_cell());
        }
        let s1 = t.state_digest(&mut b);
        for &c in s1.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    /// One front's data: the statement's seed, the roots, the answers and which conditional
    /// answers are present.
    struct Front {
        seed: FrontSeed,
        roots: Vec<Commitment>,
        fixed: Vec<FEE>,
        cond: Vec<FEE>,
        present: Vec<bool>,
    }

    impl Front {
        fn new(len: usize, shape: Shape, mask: u64) -> Self {
            Front {
                seed: front_seed(&statement(len, len as u8)).expect("admissible"),
                roots: roots(shape.roots, 5),
                fixed: answers(shape.fixed, 11),
                cond: answers(shape.cond, 23),
                present: (0..shape.cond).map(|i| mask >> i & 1 == 1).collect(),
            }
        }

        /// The arena with these seed words (honest: the seed's own).
        fn arena_with(&self, seed: &[u64; FRONT_SEED_WORDS]) -> Vec<LfmWord> {
            let mut w: Vec<LfmWord> = seed.iter().map(|&x| base_word(FE::from(x))).collect();
            w.extend(
                self.present
                    .iter()
                    .map(|&p| base_word(FE::from(u64::from(p)))),
            );
            for r in &self.roots {
                for h in 0..8 {
                    let v =
                        u32::from_le_bytes([r[4 * h], r[4 * h + 1], r[4 * h + 2], r[4 * h + 3]]);
                    w.push(base_word(FE::from(u64::from(v))));
                }
            }
            w.extend(self.fixed.iter().map(ext_word));
            w.extend(self.cond.iter().map(ext_word));
            w
        }

        fn seed_words(&self) -> [u64; FRONT_SEED_WORDS] {
            self.seed.words().map(u64::from)
        }

        fn arena(&self) -> Vec<LfmWord> {
            self.arena_with(&self.seed_words())
        }

        /// The native transcript: `S`, the roots, the present answers, then `z, α, β`.
        fn native(&self, len: usize) -> Seen {
            let ans: Vec<FEE> = self
                .fixed
                .iter()
                .chain(
                    self.cond
                        .iter()
                        .zip(&self.present)
                        .filter(|(_, p)| **p)
                        .map(|(v, _)| v),
                )
                .cloned()
                .collect();
            native(&statement(len, len as u8), &self.roots, &[], &ans)
        }
    }

    fn digest_bytes(words: &[LfmWord]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (w, word) in words.iter().enumerate() {
            for (h, lane) in word.iter().enumerate() {
                let v = u32::try_from(lane.canonical()).expect("a digest lane is a u32");
                out[4 * (4 * w + h)..4 * (4 * w + h) + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    fn run(program: &LfmProgram, arena: Vec<LfmWord>) -> Result<Seen, String> {
        let p: Vec<LfmWord> = execute(program, &[arena])
            .map_err(|e| format!("{e:?}"))?
            .public_words
            .iter()
            .map(|(_, w)| *w)
            .collect();
        assert_eq!(p.len(), 7);
        let ext = |w: &LfmWord| word_as_ext(w).expect("an ext");
        Ok(Seen {
            before: digest_bytes(&p[0..2]),
            z: ext(&p[2]),
            alpha: ext(&p[3]),
            beta: ext(&p[4]),
            after: digest_bytes(&p[5..7]),
        })
    }

    /// Statement lengths whose seeds hold each of the eight cursors (2, 4, ..., 16 halves).
    fn cursor_lengths() -> Vec<usize> {
        let out: Vec<usize> = (0..8).map(|r| 392 + 8 * r).collect();
        let mut cursors: Vec<u32> = out
            .iter()
            .map(|&l| {
                front_seed(&statement(l, l as u8))
                    .expect("admissible")
                    .cursor
            })
            .collect();
        cursors.sort_unstable();
        assert_eq!(cursors, [2, 4, 6, 8, 10, 12, 14, 16]);
        out
    }

    const SHAPE: Shape = Shape {
        roots: 3,
        fixed: 2,
        cond: 3,
    };

    /// ★ Piece 2: one program, every cursor, every presence pattern of three conditional answers:
    /// the seeded front's state, `z, α, β` and the state after equal the native transcript's
    /// after `S`, the roots and the present answers.
    #[test]
    fn the_seeded_front_replays_the_native_transcript_at_every_cursor() {
        let program = front_program(SHAPE, HONEST);
        for len in cursor_lengths() {
            for mask in 0..8u64 {
                let f = Front::new(len, SHAPE, mask);
                let got = run(&program, f.arena()).expect("honest");
                assert_eq!(got, f.native(len), "L_S {len}, mask {mask:03b}");
            }
        }
    }

    /// ★ Piece 2, site (a): a seeded segment of fixed appends only (the C, E, W tuples have no
    /// conditional answer) squeezes the native value; the mutant that takes the cursor path only
    /// for a conditional piece hashes it from the IV and draws another value at every cursor.
    #[test]
    fn a_seeded_front_without_a_conditional_piece_still_continues_the_seed() {
        let shape = Shape {
            roots: 2,
            fixed: 3,
            cond: 0,
        };
        let honest = front_program(shape, HONEST);
        let mutant = front_program(
            shape,
            Deviation {
                sponge: CursorMutation::Honest,
                rule: SeedRule::GateOnConditionalOnly,
            },
        );
        for len in cursor_lengths() {
            let f = Front::new(len, shape, 0);
            let want = f.native(len);
            assert_eq!(run(&honest, f.arena()).expect("honest"), want, "{len}");
            let moved = run(&mutant, f.arena()).expect("the mutant executes");
            assert_ne!(moved.z, want.z, "{len}");
        }
    }

    /// ★ Piece 2 refusals: a cursor outside `2, 4, ..., 16` (0, 3, 18) has no execution; a nonzero
    /// pending half at or past the cursor has no execution; a seed lane at `2^32` (in the chaining
    /// value or a live pending half) has no execution (the lean head's range checks).
    #[test]
    fn the_seeded_front_refuses_a_bad_cursor_a_live_dead_half_and_a_wide_lane() {
        let program = front_program(SHAPE, HONEST);
        for len in cursor_lengths() {
            let f = Front::new(len, SHAPE, 0b101);
            let honest = f.seed_words();
            let cursor = f.seed.cursor as usize;
            for c in [0u64, 3, 18] {
                let mut w = honest;
                w[24] = c;
                assert!(
                    run(&program, f.arena_with(&w)).is_err(),
                    "{len}: cursor {c}"
                );
            }
            if cursor < FRONT_PENDING_HALVES {
                let mut w = honest;
                w[8 + cursor] = 1;
                assert!(
                    run(&program, f.arena_with(&w)).is_err(),
                    "{len}: half at the cursor"
                );
                let mut w = honest;
                w[8 + FRONT_PENDING_HALVES - 1] = 7;
                assert!(run(&program, f.arena_with(&w)).is_err(), "{len}: last half");
            }
            let mut w = honest;
            w[0] += 1 << 32;
            assert!(
                run(&program, f.arena_with(&w)).is_err(),
                "{len}: cv lane above 32 bits"
            );
            let mut w = honest;
            w[8] += 1 << 32;
            assert!(
                run(&program, f.arena_with(&w)).is_err(),
                "{len}: pending lane above 32 bits"
            );
        }
    }

    /// ★ Piece 2 mutants, non-vacuous: `SeedWithStartFlag` (the first compression from the IV
    /// with `CHUNK_START`) executes on the honest arena and draws another `z` at every cursor;
    /// `NoPendingZero` executes on an arena with a live half past the cursor (which the honest
    /// program refuses) and draws another `z`.
    #[test]
    fn the_seed_mutants_execute_to_other_draws() {
        let start = front_program(
            SHAPE,
            Deviation {
                sponge: CursorMutation::SeedWithStartFlag,
                rule: SeedRule::Honest,
            },
        );
        let no_zero = front_program(
            SHAPE,
            Deviation {
                sponge: CursorMutation::NoPendingZero,
                rule: SeedRule::Honest,
            },
        );
        let honest = front_program(SHAPE, HONEST);
        let mut junk_cases = 0;
        for len in cursor_lengths() {
            let f = Front::new(len, SHAPE, 0b011);
            let want = f.native(len);
            let moved = run(&start, f.arena()).expect("SeedWithStartFlag executes");
            assert_ne!(moved.z, want.z, "{len}");
            assert_eq!(
                run(&no_zero, f.arena()).expect("honest arena"),
                want,
                "{len}"
            );
            let cursor = f.seed.cursor as usize;
            if cursor < FRONT_PENDING_HALVES {
                let mut w = f.seed_words();
                w[8 + cursor] = 0x55;
                assert!(run(&honest, f.arena_with(&w)).is_err(), "{len}");
                let moved = run(&no_zero, f.arena_with(&w)).expect("NoPendingZero executes");
                assert_ne!(moved.z, want.z, "{len}");
                junk_cases += 1;
            }
        }
        assert_eq!(junk_cases, 7, "every cursor but a full block");
    }

    /// ★ Piece 2, site (b): a bounded tail after a front seed is refused at emission, by name.
    #[test]
    #[should_panic(expected = "a bounded tail after a front seed is not built")]
    fn a_bounded_tail_after_a_seed_is_refused() {
        let mut b = builder();
        let a = b.declare_arena(FRONT_SEED_WORDS as u32 + 9);
        let cells = SeedCells {
            cv: core::array::from_fn(|i| b.hint_felt(a, i as u32)),
            pending: core::array::from_fn(|i| b.hint_felt(a, 8 + i as u32)),
            cursor: b.hint_felt(a, 24),
        };
        let mut t = WhirTranscript::seeded(cells);
        let halves: Vec<Felt> = (0..8).map(|i| b.hint_felt(a, 25 + i)).collect();
        let len = b.hint_felt(a, 33);
        t.absorb_halves_bounded(&halves, len, &[16, 32]);
    }

    /// Site (b)'s mutant: with the refusal dropped the bounded tail hashes the segment from the
    /// IV, so its draw is not the native one (the refusal is what keeps the seed in the hash).
    #[test]
    fn a_bounded_tail_after_a_seed_would_hash_without_it() {
        let shape = Shape {
            roots: 1,
            fixed: 0,
            cond: 0,
        };
        let mut b = builder();
        let a = b.declare_arena(FRONT_SEED_WORDS as u32 + 9);
        let cells = SeedCells {
            cv: core::array::from_fn(|i| b.hint_felt(a, i as u32)),
            pending: core::array::from_fn(|i| b.hint_felt(a, 8 + i as u32)),
            cursor: b.hint_felt(a, 24),
        };
        let mut t =
            WhirTranscript::seeded_with(cells, CursorMutation::Honest, SeedRule::AllowBoundedTail);
        let halves: Vec<Felt> = (0..8).map(|i| b.hint_felt(a, 25 + i)).collect();
        let len = b.hint_felt(a, 33);
        t.absorb_halves_bounded(&halves, len, &[32]);
        let s = t.state_digest(&mut b);
        for &c in s.cells() {
            b.public(c);
        }
        let program = compile(b.finish());
        for len in cursor_lengths() {
            let f = Front::new(len, shape, 0);
            let mut arena = f.arena();
            arena.push(base_word(FE::from(32u64)));
            let p: Vec<LfmWord> = execute(&program, &[arena])
                .expect("the mutant executes")
                .public_words
                .iter()
                .map(|(_, w)| *w)
                .collect();
            assert_ne!(digest_bytes(&p), f.native(len).before, "{len}");
        }
    }

    /// ★ Piece 2, site (c): a seeded segment of one squeeze's length (the seed plus one root) is
    /// not a post-squeeze state; the mutant reads it as one.
    #[test]
    fn a_seeded_segment_is_never_a_post_squeeze_state() {
        for (rule, expect_some) in [
            (SeedRule::Honest, false),
            (SeedRule::SqueezedHalvesWhileSeeded, true),
        ] {
            let mut b = builder();
            let a = b.declare_arena(FRONT_SEED_WORDS as u32 + 8);
            let cells = SeedCells {
                cv: core::array::from_fn(|i| b.hint_felt(a, i as u32)),
                pending: core::array::from_fn(|i| b.hint_felt(a, 8 + i as u32)),
                cursor: b.hint_felt(a, 24),
            };
            let mut t = WhirTranscript::seeded_with(cells, CursorMutation::Honest, rule);
            let halves: Vec<Felt> = (0..8).map(|i| b.hint_felt(a, 25 + i)).collect();
            t.absorb_runtime_halves(&halves);
            assert_eq!(t.squeezed_halves().is_some(), expect_some, "{rule:?}");
            assert_eq!(t.squeezed_state().is_some(), expect_some, "{rule:?}");
            // After a squeeze the segment is one: the seed is gone.
            let _ = t.sample_ext(&mut b);
            if rule == SeedRule::Honest {
                assert!(
                    t.squeezed_halves().is_some(),
                    "post-squeeze after the first draw"
                );
            }
        }
    }

    /// ★ Piece 2, site (d): the seed is cleared at the first squeeze. The honest program draws the
    /// native `z, α, β` (each `z` takes two squeezes, so a second squeeze from the seed would show
    /// in `z`'s last coordinates); the mutant that keeps the seed draws another `z`.
    #[test]
    fn the_seed_is_cleared_at_the_first_squeeze() {
        let mutant = front_program(
            SHAPE,
            Deviation {
                sponge: CursorMutation::Honest,
                rule: SeedRule::KeepSeedAfterSqueeze,
            },
        );
        for len in cursor_lengths() {
            let f = Front::new(len, SHAPE, 0b110);
            let want = f.native(len);
            let moved = run(&mutant, f.arena()).expect("the mutant executes");
            assert_eq!(
                moved.before, want.before,
                "the first segment is the same, {len}"
            );
            assert_ne!(moved.z, want.z, "{len}");
        }
    }

    /// The seeded front's price against the same front at a fixed cursor (`B3L` compressions,
    /// base ALU, selects, bit decompositions): printed for the cost record.
    #[test]
    fn the_seeded_front_costs() {
        let census = |p: &LfmProgram| {
            let mut out = (0usize, 0usize, 0usize, 0usize);
            for i in &p.instrs {
                match i {
                    crate::lfm::instr::Instr::B3l(_) => out.0 += 1,
                    crate::lfm::instr::Instr::BaseAlu { .. } => out.1 += 1,
                    crate::lfm::instr::Instr::Select { .. }
                    | crate::lfm::instr::Instr::Mux { .. } => out.2 += 1,
                    crate::lfm::instr::Instr::BitDec { .. } => out.3 += 1,
                    _ => {}
                }
            }
            out
        };
        let shape = Shape {
            roots: 20,
            fixed: 4,
            cond: 8,
        };
        let seeded = census(&front_program(shape, HONEST));
        eprintln!(
            "seeded front ({} roots, {} fixed, {} conditional answers, z alpha beta, two state \
             reads): (b3l, balu, select, bitdec) {seeded:?}",
            shape.roots, shape.fixed, shape.cond
        );
        assert!(seeded.0 > 0);
    }

    /// ★ Piece 2, the seed at a block boundary (cursor 16, `L_S ≡ 0 mod 64`) and the empty
    /// suffixes, at every cursor: a state read straight after the seed (the pending block
    /// finalized with `CHUNK_END | ROOT`), an all-absent conditional suffix with no fixed run, and a
    /// live suffix past 1,024 bytes of runtime root halves: each equals the native transcript.
    #[test]
    fn the_seeded_front_at_a_block_boundary_and_with_empty_or_long_suffixes() {
        let mut boundary = false;
        for (shape, mask) in [
            (
                Shape {
                    roots: 0,
                    fixed: 0,
                    cond: 0,
                },
                0,
            ),
            (
                Shape {
                    roots: 0,
                    fixed: 0,
                    cond: 3,
                },
                0,
            ),
            (
                Shape {
                    roots: 0,
                    fixed: 0,
                    cond: 3,
                },
                0b010,
            ),
            (
                Shape {
                    roots: 40,
                    fixed: 1,
                    cond: 2,
                },
                0b10,
            ),
        ] {
            let program = front_program(shape, HONEST);
            for len in cursor_lengths() {
                let f = Front::new(len, shape, mask);
                boundary |= f.seed.cursor == 16;
                let got = run(&program, f.arena()).expect("honest");
                assert_eq!(
                    got,
                    f.native(len),
                    "L_S {len}, {} roots, mask {mask:b}",
                    shape.roots
                );
            }
        }
        assert!(boundary, "a seed at a block boundary");
    }

    /// ★ Piece 2: a fork (clone) taken before the first draw draws the native `z` too, while the
    /// original draws `z, α, β` (the second and third from the reversed digest, the seed cleared).
    #[test]
    fn a_fork_of_the_seeded_front_draws_the_native_z() {
        let shape = SHAPE;
        let mut b = builder();
        let len = FRONT_SEED_WORDS + shape.cond + 8 * shape.roots + shape.fixed + shape.cond;
        let a = b.declare_arena(len as u32);
        let cells = SeedCells {
            cv: core::array::from_fn(|i| b.hint_felt(a, i as u32)),
            pending: core::array::from_fn(|i| b.hint_felt(a, 8 + i as u32)),
            cursor: b.hint_felt(a, 24),
        };
        let mut at = FRONT_SEED_WORDS;
        let presence: Vec<Felt> = (0..shape.cond)
            .map(|i| b.hint_felt(a, (at + i) as u32))
            .collect();
        at += shape.cond;
        let mut t = WhirTranscript::seeded(cells);
        for _ in 0..shape.roots {
            let halves: Vec<Felt> = (0..8).map(|i| b.hint_felt(a, (at + i) as u32)).collect();
            t.absorb_runtime_halves(&halves);
            at += 8;
        }
        for _ in 0..shape.fixed {
            let v = b.hint_word(a, at as u32).as_ext();
            t.absorb_ext(&mut b, v);
            at += 1;
        }
        for p in presence {
            let v = b.hint_word(a, at as u32).as_ext();
            t.absorb_exts_if(&mut b, p, &[v]);
            at += 1;
        }
        let mut fork = t.clone();
        for _ in 0..3 {
            let e = t.sample_ext(&mut b);
            b.public(e.as_cell());
        }
        let e = fork.sample_ext(&mut b);
        b.public(e.as_cell());
        let program = compile(b.finish());
        for len in cursor_lengths() {
            let f = Front::new(len, shape, 0b101);
            let want = f.native(len);
            let p: Vec<FEE> = execute(&program, &[f.arena()])
                .expect("honest")
                .public_words
                .iter()
                .map(|(_, w)| word_as_ext(w).expect("an ext"))
                .collect();
            assert_eq!(p, vec![want.z, want.alpha, want.beta, want.z], "{len}");
        }
    }

    /// ★ Piece 2, hostile seeds bound only by the descriptor digest: a changed cv lane, and a
    /// cursor moved to another reachable position over a zero-extended pending block, each execute
    /// and move `z` (the gadget cannot know the native seed; piece 3's digest binds it). The host
    /// mistake `q = L_S / 64` (cursor 0, an empty pending block) has no execution.
    #[test]
    fn a_hostile_reachable_seed_executes_to_other_draws_and_a_cursor_0_seed_does_not() {
        let program = front_program(SHAPE, HONEST);
        let mut moved_cursor = 0;
        for len in cursor_lengths() {
            let f = Front::new(len, SHAPE, 0b110);
            let want = f.native(len);
            let mut w = f.seed_words();
            w[3] ^= 0x8000_0001;
            let moved = run(&program, f.arena_with(&w)).expect("a changed cv executes");
            assert_ne!(moved.z, want.z, "{len}");
            let cursor = f.seed.cursor as usize;
            if cursor < FRONT_PENDING_HALVES {
                let mut w = f.seed_words();
                w[24] += 2;
                let moved = run(&program, f.arena_with(&w)).expect("a reachable cursor executes");
                assert_ne!(moved.z, want.z, "{len}");
                moved_cursor += 1;
            }
            if len % BLOCK_LEN == 0 {
                let s = statement(len, len as u8);
                let (m, c) = seed_by_blocks(&s, len / BLOCK_LEN);
                assert_eq!(c, 0);
                let mut w = [0u64; FRONT_SEED_WORDS];
                for i in 0..8 {
                    w[i] = u64::from(m.cv[i]);
                }
                for i in 0..16 {
                    w[8 + i] = u64::from(m.block[i]);
                }
                assert!(run(&program, f.arena_with(&w)).is_err(), "cursor 0, {len}");
            }
        }
        assert_eq!(moved_cursor, 7);
    }

    /// ★ Piece 2 mutant `NoCursorSum`: without the sum a cursor of 3 executes (every indicator
    /// zero, the pieces drop out of the digest) where the honest program has no execution.
    #[test]
    fn without_the_cursor_sum_an_unreachable_cursor_executes() {
        let mutant = front_program(
            SHAPE,
            Deviation {
                sponge: CursorMutation::NoCursorSum,
                rule: SeedRule::Honest,
            },
        );
        let honest = front_program(SHAPE, HONEST);
        for len in cursor_lengths() {
            let f = Front::new(len, SHAPE, 0b111);
            let want = f.native(len);
            assert_eq!(
                run(&mutant, f.arena()).expect("honest arena"),
                want,
                "{len}"
            );
            let mut w = f.seed_words();
            w[24] = 3;
            for h in 3..FRONT_PENDING_HALVES {
                w[8 + h] = 0;
            }
            assert!(run(&honest, f.arena_with(&w)).is_err(), "{len}");
            let moved = run(&mutant, f.arena_with(&w)).expect("NoCursorSum executes cursor 3");
            assert_ne!(moved.z, want.z, "{len}");
        }
    }

    /// ★ Piece 2, site (b) for the two-case tail (lever B): refused after a front seed, by name.
    #[test]
    #[should_panic(expected = "a bounded tail after a front seed is not built")]
    fn a_two_case_tail_after_a_seed_is_refused() {
        let mut b = builder();
        let a = b.declare_arena(FRONT_SEED_WORDS as u32 + 4);
        let cells = SeedCells {
            cv: core::array::from_fn(|i| b.hint_felt(a, i as u32)),
            pending: core::array::from_fn(|i| b.hint_felt(a, 8 + i as u32)),
            cursor: b.hint_felt(a, 24),
        };
        let mut t = WhirTranscript::seeded(cells);
        let values: Vec<crate::lfm::builder::Ext> =
            (0..3).map(|i| b.hint_word(a, 25 + i).as_ext()).collect();
        let long = b.hint_felt(a, 28);
        t.absorb_exts_two_case(
            &mut b,
            &values,
            long,
            1,
            3,
            crate::lfm::route2_sponge::TwoCaseMutation::Honest,
        );
    }

    // ---------------- piece 3: descriptor v5 ----------------

    use crate::block_whir::slot_plan::{self, SlotSchedule};
    use crate::lfm::route2_routing::{RouteCaps, descriptor_v4_with, statement_identity};

    /// A tuple with a last K group and the page group (two variable openings), no routed stream.
    const V5_CLASSES: &str = "KKP";

    fn no_routes(_: char) -> Option<RouteCaps> {
        None
    }

    /// Every slot absent (kind and class as the tuple fixes them).
    fn absent_schedule(classes: &str) -> SlotSchedule {
        let slots = crate::lfm::route2_descriptor::slots_of(classes).expect("slots");
        let mut records = Vec::new();
        for (class, kind) in slots {
            records.extend([kind, 0, 0, class as u8]);
            records.extend([0u8; 8]);
        }
        SlotSchedule {
            classes: classes.to_string(),
            records,
            digest: [0; 32],
            member_slots: Vec::new(),
        }
    }

    /// Each group's opening at its envelope's least `(h, t)`.
    fn openings_of(classes: &str) -> Vec<(usize, usize)> {
        let last_k = slot_plan::last_k(classes);
        classes
            .chars()
            .enumerate()
            .map(|(g, c)| {
                let (hs, ts) = crate::lfm::route2_open::opening_envelope(c, Some(g) == last_k)
                    .expect("an envelope");
                (*hs.start(), *ts.start())
            })
            .collect()
    }

    fn members_of(classes: &str) -> Vec<u64> {
        let slots = crate::lfm::route2_descriptor::slots_of(classes)
            .expect("slots")
            .len();
        vec![0; slots * crate::lfm::route2_open::MEMBER_RECORD_WORDS]
    }

    /// One statement's v5 inputs and descriptor.
    struct V5 {
        s: Vec<u8>,
        identity: [u8; 32],
        seed: FrontSeed,
        output: Vec<u8>,
        legacy: [u8; 32],
        words: Vec<u64>,
        digest: [u8; 32],
        arena: Vec<u64>,
    }

    /// The test statement's labels: one a group of [`V5_CLASSES`].
    fn v5_labels() -> Vec<usize> {
        (0..V5_CLASSES.len()).map(|g| 0x0100_0000 + g).collect()
    }

    impl V5 {
        fn build(
            s: Vec<u8>,
            identity: [u8; 32],
            seed: FrontSeed,
            output: Vec<u8>,
            legacy: [u8; 32],
        ) -> Self {
            let (words, digest, arena) = descriptor_v5_with(
                &identity,
                0,
                &absent_schedule(V5_CLASSES),
                &[],
                no_routes,
                &openings_of(V5_CLASSES),
                &members_of(V5_CLASSES),
                &seed,
                &output,
                &legacy,
                &v5_labels(),
            )
            .expect("v5");
            V5 {
                s,
                identity,
                seed,
                output,
                legacy,
                words,
                digest,
                arena,
            }
        }

        /// A statement of `len` bytes: its identity, seed, output (ending in a zero byte) and id.
        fn of(len: usize, salt: u8) -> Self {
            let s = statement(len, salt);
            let identity = statement_identity(&[s.clone()]);
            let seed = front_seed(&s).expect("admissible");
            let mut output: Vec<u8> = (0..FRONT_OUTPUT_LEN)
                .map(|i| (i as u8).wrapping_mul(13) ^ salt)
                .collect();
            output[FRONT_OUTPUT_LEN - 1] = 0;
            let legacy = crate::statement::elf_digest(&s);
            V5::build(s, identity, seed, output, legacy)
        }

        fn words_arena(&self) -> Vec<LfmWord> {
            self.arena.iter().map(|&w| base_word(FE::from(w))).collect()
        }
    }

    /// The v5 program: the descriptor's cells, optionally bound to `bind`; the digest published;
    /// then a front: the sponge seeded from the descriptor's FRONT cells (or, `shadow`, from a
    /// second hint in arena 1), one constant 32-byte run, `z` published. `extra` arena words after
    /// the descriptor (the not-hashed mutant's second copy).
    fn v5_program(
        words: usize,
        mutation: V5Mutation,
        bind: Option<[u8; 32]>,
        shadow: bool,
    ) -> LfmProgram {
        let mut b = builder();
        let extra = if mutation == V5Mutation::FrontRecordNotHashed {
            FRONT_SEED_WORDS
        } else {
            0
        };
        let a = b.declare_arena((words + extra) as u32);
        let sh = b.declare_arena(FRONT_SEED_WORDS as u32);
        let cells = emit_descriptor_v5_cells_with(&mut b, a, 0, V5_CLASSES, 0, no_routes, mutation)
            .expect("v5 cells");
        assert_eq!(cells.end as usize, words + extra, "the arena's end");
        let digest = cells.v4.v3.v2.digest;
        if let Some(host) = bind {
            let lanes: Vec<[Felt; 4]> = crate::lfm::route2_catalog::digest_lanes(&host)
                .iter()
                .map(|w| w.map(|l| b.felt_const(FE::from(u64::from(l)))))
                .collect();
            crate::lfm::edsl::assert_digest_eq_lanes(&mut b, digest, &lanes);
        }
        for &c in digest.cells() {
            b.public(c);
        }
        let seed = if shadow {
            SeedCells {
                cv: core::array::from_fn(|i| b.hint_felt(sh, i as u32)),
                pending: core::array::from_fn(|i| b.hint_felt(sh, 8 + i as u32)),
                cursor: b.hint_felt(sh, 24),
            }
        } else {
            cells.front
        };
        let mut t = WhirTranscript::seeded(seed);
        t.absorb_const_bytes(&V5_RUN);
        let z = t.sample_ext(&mut b);
        b.public(z.as_cell());
        compile(b.finish())
    }

    const V5_RUN: [u8; 32] = [0xA5; 32];

    fn v5_run(
        program: &LfmProgram,
        arena: Vec<LfmWord>,
        shadow: &FrontSeed,
    ) -> Result<([u8; 32], FEE), String> {
        let shadow: Vec<LfmWord> = shadow
            .words()
            .iter()
            .map(|&w| base_word(FE::from(u64::from(w))))
            .collect();
        let p: Vec<LfmWord> = execute(program, &[arena, shadow])
            .map_err(|e| format!("{e:?}"))?
            .public_words
            .iter()
            .map(|(_, w)| *w)
            .collect();
        assert_eq!(p.len(), 3);
        Ok((digest_bytes(&p[0..2]), word_as_ext(&p[2]).expect("an ext")))
    }

    /// The native `z` after `S` and the constant run.
    fn v5_native_z(s: &[u8]) -> FEE {
        let mut t = whir_sponge();
        t.append_bytes(s);
        t.append_bytes(&V5_RUN);
        t.sample_field_element()
    }

    /// ★ Piece 3: host and circuit agree. Two statements of one tuple (different `L_S` residues,
    /// seeds, outputs, ids) run on ONE program and each publishes its own host digest; a front
    /// seeded from the descriptor's FRONT cells draws the native `z`. A statement with every limb
    /// and lane at `0xffffffff` (identity, id, output bytes `0xff`, cv) agrees too. The words are
    /// v4's after the identity, unchanged and in order, then FRONT, OUTPUT, ID; the version word is
    /// 5 and v5's prefix is v4's but for it.
    #[test]
    fn descriptor_v5_host_and_circuit_agree() {
        let x = V5::of(392, 7);
        let y = V5::of(464, 9);
        assert_ne!(x.seed.cursor, y.seed.cursor);
        assert_eq!(x.arena.len(), y.arena.len(), "one tuple, one arena shape");
        let program = v5_program(x.arena.len(), V5Mutation::Honest, None, false);
        for v in [&x, &y] {
            let (digest, z) = v5_run(&program, v.words_arena(), &v.seed).expect("honest");
            assert_eq!(digest, v.digest, "the published digest is the host's");
            assert_eq!(
                z,
                v5_native_z(&v.s),
                "the front from the descriptor's cells"
            );
        }
        assert_ne!(x.digest, y.digest);
        // The layout: limbs, v4's records after its identity, FRONT, OUTPUT, ID.
        let (v4, v4_digest, _) = descriptor_v4_with(
            &x.identity,
            0,
            &absent_schedule(V5_CLASSES),
            &[],
            no_routes,
            &openings_of(V5_CLASSES),
            &members_of(V5_CLASSES),
        )
        .expect("v4");
        let n = x.words.len();
        assert_eq!(&x.words[..8], &digest_limbs(&x.identity));
        let labels = n - FRONT_RECORD_WORDS - V5_CLASSES.len();
        assert_eq!(&x.words[8..labels], &v4[4..]);
        let want: Vec<u64> = v5_labels().into_iter().map(|l| l as u64).collect();
        assert_eq!(&x.words[labels..n - FRONT_RECORD_WORDS], &want[..]);
        assert_eq!(
            &x.words[n - FRONT_RECORD_WORDS..],
            &front_records(&x.seed, &x.output, &x.legacy).expect("records")[..]
        );
        assert_ne!(x.digest, v4_digest);
        // v4 itself, through the shared record emitter: host and circuit still agree.
        let (_, _, v4_arena) = descriptor_v4_with(
            &x.identity,
            0,
            &absent_schedule(V5_CLASSES),
            &[],
            no_routes,
            &openings_of(V5_CLASSES),
            &members_of(V5_CLASSES),
        )
        .expect("v4");
        let v4_program = {
            let mut b = builder();
            let a = b.declare_arena(v4_arena.len() as u32);
            let cells = super::super::route2_routing::emit_descriptor_v4_cells(
                &mut b, a, 0, V5_CLASSES, 0, no_routes,
            )
            .expect("v4 cells");
            for &c in cells.v3.v2.digest.cells() {
                b.public(c);
            }
            compile(b.finish())
        };
        let p: Vec<LfmWord> = execute(
            &v4_program,
            &[v4_arena.iter().map(|&w| base_word(FE::from(w))).collect()],
        )
        .expect("v4 executes")
        .public_words
        .iter()
        .map(|(_, w)| *w)
        .collect();
        assert_eq!(digest_bytes(&p), v4_digest, "v4 host and circuit");
        let p5 = descriptor_v5_prefix(V5_CLASSES, 0).expect("prefix");
        let p4 = super::super::route2_routing::descriptor_v2_prefix(V5_CLASSES, 0).expect("prefix");
        assert_eq!(
            u64::from_be_bytes(p5[32..40].try_into().expect("8")),
            DESCRIPTOR_V5
        );
        assert_eq!(p5[..32], p4[..32]);
        assert_eq!(p5[40..], p4[40..]);
        // Limbs and lanes at 0xffffffff.
        let ff = V5::build(
            x.s.clone(),
            [0xff; 32],
            FrontSeed {
                cv: [u32::MAX; 8],
                ..x.seed
            },
            vec![0xff; FRONT_OUTPUT_LEN],
            [0xff; 32],
        );
        let (digest, _) = v5_run(&program, ff.words_arena(), &ff.seed).expect("0xffffffff limbs");
        assert_eq!(digest, ff.digest);
    }

    /// ★ Piece 3 refusals: under statement `x`'s digest (the bind), the arena of `y` (same routing,
    /// another `S`) has no execution, nor does `x`'s arena with one seed, output, id or identity
    /// cell changed. An output of another length has no record.
    #[test]
    fn descriptor_v5_refuses_another_statement_and_a_changed_cell() {
        let x = V5::of(392, 7);
        let y = V5::of(464, 9);
        let program = v5_program(x.arena.len(), V5Mutation::Honest, Some(x.digest), false);
        assert!(v5_run(&program, x.words_arena(), &x.seed).is_ok(), "honest");
        assert!(
            v5_run(&program, y.words_arena(), &y.seed).is_err(),
            "another S on the key"
        );
        let n = x.arena.len();
        let front = n - FRONT_RECORD_WORDS;
        for (at, name) in [
            (0, "identity limb"),
            (front - 1, "label word"),
            (front - V5_CLASSES.len(), "first label word"),
            (front, "cv lane"),
            (front + 8, "pending half"),
            (front + 24, "cursor"),
            (front + FRONT_SEED_WORDS + 5, "output byte"),
            (n - 1, "id limb"),
        ] {
            let mut w = x.words_arena();
            w[at][0] += FE::from(2u64);
            assert!(v5_run(&program, w, &x.seed).is_err(), "{name}");
        }
        assert!(
            front_records(&x.seed, &[0u8; 160], &x.legacy).is_err(),
            "a 160-byte output"
        );
    }

    /// ★ Piece 3 mutants: `FrontRecordNotHashed` (the record hashed is a second copy, not the
    /// cells the sponge reads) executes under the honest digest with a changed seed and moves `z`;
    /// `ShadowSeed` (the sponge reads a second hinted seed, the descriptor honest) executes under
    /// the honest digest and moves `z`, while the honest program refuses the same seed change in
    /// the descriptor. The same cells are the binding.
    #[test]
    fn descriptor_v5_shadow_seeds_execute_only_in_the_mutants() {
        let x = V5::of(392, 7);
        let native = v5_native_z(&x.s);
        let mut moved = x.seed;
        moved.cv[2] ^= 0x0100_0001;
        let front = x.arena.len() - FRONT_RECORD_WORDS;
        // FrontRecordNotHashed: the consumer cells moved, the hashed copy honest.
        let mutant = v5_program(
            x.arena.len(),
            V5Mutation::FrontRecordNotHashed,
            Some(x.digest),
            false,
        );
        let mut w = x.words_arena();
        w.extend(x.seed.words().map(|v| base_word(FE::from(u64::from(v)))));
        let (_, z) = v5_run(&mutant, w.clone(), &x.seed).expect("honest copy executes");
        assert_eq!(z, native);
        w[front + 2] = base_word(FE::from(u64::from(moved.cv[2])));
        let (digest, z) = v5_run(&mutant, w, &x.seed).expect("FrontRecordNotHashed executes");
        assert_eq!(digest, x.digest, "under the honest digest");
        assert_ne!(z, native);
        // ShadowSeed: the sponge reads arena 1.
        let shadow = v5_program(x.arena.len(), V5Mutation::Honest, Some(x.digest), true);
        let (_, z) = v5_run(&shadow, x.words_arena(), &x.seed).expect("an honest shadow");
        assert_eq!(z, native);
        let (digest, z) = v5_run(&shadow, x.words_arena(), &moved).expect("ShadowSeed executes");
        assert_eq!(digest, x.digest);
        assert_ne!(z, native);
        // Honest: the same change in the descriptor's own cells has no execution.
        let honest = v5_program(x.arena.len(), V5Mutation::Honest, Some(x.digest), false);
        let mut w = x.words_arena();
        w[front + 2] = base_word(FE::from(u64::from(moved.cv[2])));
        assert!(v5_run(&honest, w, &x.seed).is_err());
    }

    /// ★ Piece 1 census (box CPU; the laptop has no proven statement): for each statement, its
    /// `O, K, R, N, G, L_S` printed; `L_S` a multiple of 8 and at least 355 bytes asserted; the
    /// bytes equal the concatenated absorb calls; the seed resumes the native state after `S`.
    #[test]
    #[ignore = "route-2 front census: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_front_seed_of_census_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let digest = crate::statement::elf_digest(&elf);
        let tag = crate::block_whir::block_format_tag(&format);
        let mut lens = Vec::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let v = st.view();
            let s = crate::block_whir::block_statement_bytes(v, &tag, &digest, &frame.config);
            let calls = crate::block_whir::block_statement_calls_with_digest(
                v,
                &tag,
                &digest,
                &frame.config,
            )
            .expect("byte calls");
            assert_eq!(s, calls.concat(), "{path}: the bytes are the calls");
            let l = s.len();
            println!(
                "R2FRONT {path}: O {} K {} R {} N {} G {} L_S {l} cursor {}",
                v.public_output.len(),
                v.call_tables.len(),
                v.runtime_page_ranges.len(),
                v.table_num_vars.len(),
                v.groups.len(),
                front_seed(&s).map_or(0, |f| f.cursor),
            );
            assert_eq!(l % 8, 0, "{path}: L_S {l}");
            assert!(l >= 355, "{path}: L_S {l}");
            let seed = front_seed(&s).expect("a seed");
            let mut t = whir_sponge();
            t.append_bytes(&s);
            assert_eq!(resume(&seed).expect("resumes").state(), t.state(), "{path}");
            lens.push(l);
        }
        lens.sort_unstable();
        println!(
            "R2FRONT {} statements, L_S min {:?} max {:?}",
            lens.len(),
            lens.first(),
            lens.last()
        );
    }
}
