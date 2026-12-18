//! Route 2's fixed-key verifier, per proof, without an AIR (design D-ROUTE2-FIXED-ADMISSION 1.2,
//! piece 9's wiring).
//!
//! [`keyed_stacks_v2`] is piece 7's per-proof stack compare on the AIR-free frame: every prepared
//! group's v2 digest (`route2_key::statement_stacks_v2`'s, which stays as its oracle) from the
//! keyed frame, the ELF's pages as the key records them (each page's nonzero count computed at key
//! build from the ELF's bytes, never by scanning a page per proof) and DECODE's height and
//! preprocessed count. FOR THE FINAL SOUNDNESS REVIEW (part of piece 7's check).

use crate::block_whir::{BlockFormat, KeyedFrame};
use crate::genesis::GenesisPage;
use crate::lfm::route2_key::StackV2;
use crate::tables::page::PageConfig;

/// The key's ELF pages ([`crate::lfm::route2_key::ElfFrame::pages`], from
/// `route2_key_build::elf_frame_pages`: the ELF's own pages, each its nonzero count computed at key
/// build) as the genesis routing reads them, sorted by base.
pub(crate) fn genesis_pages(pages: &[crate::lfm::route2_key::FramePage]) -> Vec<GenesisPage> {
    let mut out: Vec<GenesisPage> = pages
        .iter()
        .map(|p| GenesisPage {
            page_base: p.base,
            is_private_input: p.private,
            nonzero: if p.private { 0 } else { p.nonzero as usize },
        })
        .collect();
    out.sort_by_key(|p| p.page_base);
    out
}

/// The keyed frame's ELF page list ([`crate::block_whir::keyed_frame`]'s `genesis`): each page's
/// base, private flag and kind (one nonzero byte marks a page with data), no bytes.
pub(crate) fn genesis_configs(pages: &[GenesisPage]) -> Vec<PageConfig> {
    pages
        .iter()
        .map(|p| PageConfig {
            page_base: p.page_base,
            init_values: (p.nonzero > 0 && !p.is_private_input).then(|| vec![1u8]),
            is_private_input: p.is_private_input,
        })
        .collect()
}

/// One prepared table of the keyed frame: DECODE or a page (base, private flag).
enum Prepared {
    Decode,
    Page { base: u64, private: bool },
}

/// ★ Piece 7 v2 on the AIR-free frame: each prepared group's (group, v2 digest, pages), equal to
/// `route2_key::statement_stacks_v2` of the AIR frame (the census differential and its negative
/// statements). `table_counts` and `groups`: the statement's. `elf_pages`: the key's ELF pages ([`elf_pages`], sorted by base); `decode_log` and
/// `decode_prep`: DECODE's log height and preprocessed column count from the key's ELF frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn keyed_stacks_v2(
    kf: &KeyedFrame,
    table_counts: &crate::TableCounts,
    groups: &[Vec<u32>],
    format: &BlockFormat,
    tag: &[u8],
    elf_digest: &multilinear::whir_commit::Commitment,
    elf_pages: &[GenesisPage],
    decode_log: u8,
    decode_prep: u32,
) -> Result<Vec<StackV2>, String> {
    const DOMAIN: &[u8] = b"lambda-vm/route2-fixed-key/stack/v2\0";
    if !format.prepared {
        return Ok(Vec::new());
    }
    let configs = &kf.counts.page_configs;
    let page_tables = &kf.counts.page_tables;
    let families = kf.counts.families(table_counts);
    let first_page = crate::family_start(crate::AirFamily::Page, |f| families.count(f));
    let decode = crate::family_start(crate::AirFamily::Decode, |f| families.count(f));
    if kf.names.get(decode).map(String::as_str) != Some("DECODE") {
        return Err("prepared tables: DECODE is not at its family's place".into());
    }
    // The routing's pages: the statement's page list, each page's nonzero count the key's.
    let pages: Vec<GenesisPage> = configs
        .iter()
        .map(|c| {
            let nonzero = if c.is_private_input {
                0
            } else {
                elf_pages
                    .binary_search_by_key(&c.page_base, |p| p.page_base)
                    .ok()
                    .map_or(0, |i| elf_pages[i].nonzero)
            };
            GenesisPage {
                page_base: c.page_base,
                is_private_input: c.is_private_input,
                nonzero,
            }
        })
        .collect();
    let genesis_pages = pages.iter().filter(|p| !p.is_private_input).count();
    let plan = crate::genesis::genesis_stack_plan_of_pages(
        &pages,
        crate::tables::page_w::NUM_VARS,
        genesis_pages,
    );
    #[cfg(test)]
    let forced = crate::block_whir::DENSE_PAGES_FORCED.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let forced = false;
    let mut tables: Vec<(usize, Prepared)> = vec![(decode, Prepared::Decode)];
    for route in plan
        .routes
        .iter()
        .filter(|route| route.dense || (forced && route.has_init && route.nonzero > 0))
    {
        let page = route.table;
        let table = page_tables
            .iter()
            .position(|t| t.first == page && t.kind == crate::tables::page_w::PageTableKind::Page)
            .ok_or_else(|| {
                format!(
                    "prepared tables: the dense page {:#x} is not a page table of its own",
                    route.page_base
                )
            })?;
        tables.push((
            first_page + table,
            Prepared::Page {
                base: configs[page].page_base,
                private: configs[page].is_private_input,
            },
        ));
    }
    tables.sort_by_key(|&(table, _)| table);
    let stacks = crate::block_whir::group_prepared(tables, groups)
        .map_err(|e| format!("prepared stacks: {e:?}"))?;
    let decode_vars = usize::from(decode_log);
    let config = format!("{:?}", kf.stacks.config);
    Ok(stacks
        .iter()
        .map(|stack| {
            let mut h = blake3::Hasher::new();
            h.update(DOMAIN);
            h.update(elf_digest);
            h.update(&(tag.len() as u64).to_le_bytes());
            h.update(tag);
            h.update(&(config.len() as u64).to_le_bytes());
            h.update(config.as_bytes());
            h.update(&(stack.tables.len() as u64).to_le_bytes());
            let mut pages = Vec::new();
            for (_, _, t) in &stack.tables {
                let (n, v) = match t {
                    Prepared::Decode => (decode_prep as usize, decode_vars),
                    Prepared::Page { .. } => (
                        crate::tables::page_w::NUM_PREPROCESSED_COLS,
                        crate::tables::page_w::NUM_VARS,
                    ),
                };
                h.update(&(n as u64).to_le_bytes());
                h.update(&(v as u64).to_le_bytes());
                match t {
                    Prepared::Decode => {
                        h.update(&[0]);
                    }
                    Prepared::Page { base, private } => {
                        h.update(&[1]);
                        h.update(&base.to_le_bytes());
                        h.update(&[u8::from(*private)]);
                        pages.push((*base, *private));
                    }
                }
            }
            (stack.group, *h.finalize().as_bytes(), pages)
        })
        .collect())
}

/// Route 2's fixed-key verifier in one process (piece 9): the entry, loaded once (its file's checks
/// and the re-derivation, `route2_key_build::load_entry`), the last level's artifacts and wire
/// shape, and the per-proof inputs taken from the entry: the ELF's pages, the kind facts and
/// templates, the format's tag.
pub(crate) struct FixedVerifier {
    /// Lane 125: whether the entry was loaded keyed (no derivation).
    pub(crate) keyed: bool,
    pub(crate) entry: crate::lfm::route2_key::FixedKeyEntry,
    pub(crate) artifacts: crate::lfm::wlfm::WlfmArtifacts,
    pub(crate) shape: crate::lfm::wire::TightShape,
    pub(crate) format: BlockFormat,
    pub(crate) tag: Vec<u8>,
    pub(crate) pages: Vec<GenesisPage>,
    pub(crate) genesis: Vec<PageConfig>,
    pub(crate) facts: std::collections::HashMap<String, crate::block_whir::KindFacts>,
    pub(crate) words: crate::lfm::whir_block::FixedWordsShape,
}

/// What the fixed route reads: the entry and the per-ELF constants the load derived from it.
pub(crate) struct FixedRouteKey<'a> {
    pub(crate) entry: &'a crate::lfm::route2_key::FixedKeyEntry,
    pub(crate) format: &'a BlockFormat,
    pub(crate) tag: &'a [u8],
    pub(crate) pages: &'a [GenesisPage],
    pub(crate) genesis: &'a [PageConfig],
    pub(crate) facts: &'a std::collections::HashMap<String, crate::block_whir::KindFacts>,
}

impl FixedRouteKey<'_> {
    fn admit_statement(
        &self,
        st: crate::block_whir::BlockStatement<'_>,
    ) -> Result<
        (
            KeyedFrame,
            crate::lfm::route2_admit::Desc,
            crate::lfm::route2_admit::AdmitOut,
        ),
        String,
    > {
        use crate::lfm::route2_admit::{Desc, Enforce, admit};
        crate::lfm::whir_block::r2_rules_0_to_2(self.format, st.public_output, true, true)?;
        crate::lfm::levels_file::fixed_statement_capped(&st.to_owned())?;
        check_decode_height(st.table_num_vars, self.entry.frame.decode_log)?;
        check_call_kinds_keyed(st.call_tables, &self.entry.kinds)?;
        let (frame, desc) =
            Desc::of_statement_keyed(st, self.genesis, self.format, &self.entry.kinds, self.facts)?;
        if frame.kinds.get(DECODE_TABLE).map(String::as_str) != Some("DECODE") {
            return Err("route 2: DECODE is not at its family's place".into());
        }
        let out = admit(&desc, Enforce::ALL, None).map_err(|(r, e)| format!("rule {r}: {e}"))?;
        Ok((frame, desc, out))
    }

    pub(crate) fn fixed_route(
        &self,
        st: crate::block_whir::BlockStatement<'_>,
    ) -> Result<FixedAdmitted, String> {
        use crate::lfm::route2_admit::{EnforceLate, admit_late};
        let (frame, desc, out) = self.admit_statement(st)?;
        let members =
            admit_late(&desc, &out, EnforceLate::ALL).map_err(|(r, e)| format!("rule {r}: {e}"))?;
        let tuple = crate::lfm::route2_descriptor::tuple_of(&out.schedule.classes)?;
        // Lane 134: a ceiling entry admits a tuple at or below its own (the placement's checks).
        if self.entry.ceiling {
            crate::lfm::route2_ceiling::placement(
                &out.schedule.classes,
                &crate::lfm::route2_ceiling::classes_of_tuple(&self.entry.tuple),
            )?;
        } else if tuple != self.entry.tuple {
            return Err(format!(
                "route 2: the statement's tuple {tuple:?} is not the entry's {:?}",
                self.entry.tuple
            ));
        }
        // Piece 2: the statement's profile (the core's selection: tight unless the tight caps
        // refuse it) is the entry's.
        if out.profile != self.entry.profile {
            return Err(format!(
                "route 2: the statement's profile {:?} is not the entry's {:?}",
                out.profile, self.entry.profile
            ));
        }
        let stacks = keyed_stacks_v2(
            &frame,
            st.table_counts,
            st.groups,
            self.format,
            self.tag,
            &self.entry.elf_digest,
            self.pages,
            self.entry.frame.decode_log,
            self.entry.frame.decode_prep,
        )?;
        self.entry
            .prepared_roots_for(&stacks, crate::lfm::route2_key::InputsMutation::Honest)?;
        Ok(FixedAdmitted {
            frame,
            out,
            members,
        })
    }
}

/// Every call kind the statement names must have a record in the fixed key: a kind no slot class
/// lists is refused by name before the keyed frame is built.
/// Such a block proves on today's chain. The rule reads the key's records, so it covers any later
/// call kind too.
pub(crate) fn check_call_kinds_keyed(
    call_tables: &[[u64; 2]],
    kinds: &[crate::lfm::route2_key::KindRecord],
) -> Result<(), String> {
    for &[id, _] in call_tables {
        let name = crate::call_tables::CallTable::from_id(id).map(|kind| kind.name());
        if !name.is_some_and(|name| {
            let name = crate::block_whir::slot_plan::kind_of(name);
            kinds.iter().any(|record| record.kind == name)
        }) {
            return Err(format!(
                "route 2: call kind {id} ({}) has no slot in the fixed key; the block proves on \
                 today's chain",
                name.unwrap_or("unknown")
            ));
        }
    }
    Ok(())
}

/// What [`FixedVerifier::fixed_route`] admitted: the keyed frame, the core's outputs and the member
/// record (the words' inputs).
pub(crate) struct FixedAdmitted {
    pub(crate) frame: KeyedFrame,
    pub(crate) out: crate::lfm::route2_admit::AdmitOut,
    pub(crate) members: Vec<u64>,
}

/// DECODE's place in every statement's table order: its family follows BITWISE's alone in
/// `AIR_FAMILY_ORDER`, and BITWISE is one table in every statement (`FamilyCounts::count`), as is
/// DECODE. The fixed route re-checks the name at this place on the keyed frame.
pub(crate) const DECODE_TABLE: usize = 1;

/// The statement's DECODE height must be the key's, the height the ELF decodes at (lane 34's
/// sweep of the final reviews' open question). DECODE's preprocessed columns live in the prepared
/// stack, committed at the key's height, and DECODE's slot leg in the fixed program is
/// `SlotLeg::Prepared`: no height pin in the circuit (`route2_phase_c::emit_slot_leg`), while the
/// phase-C term reads the slot's STATED height. The stack's v2 digest hashes the key's height, not
/// the statement's. Today's verifier gets this binding from the stacked opening's point lengths
/// (`stacked_eval::verify`); the fixed path gets it here, first, on the statement's own heights
/// (DECODE is table [`DECODE_TABLE`]; the keyed frame then checks that table's name).
pub(crate) fn check_decode_height(table_num_vars: &[u8], decode_log: u8) -> Result<(), String> {
    match table_num_vars.get(DECODE_TABLE) {
        Some(&vars) if vars == decode_log => Ok(()),
        Some(&vars) => Err(format!(
            "route 2: the statement states DECODE at 2^{vars} rows, the key's ELF decodes at \
             2^{decode_log} (DECODE HEIGHT)"
        )),
        None => Err("route 2: the statement has no DECODE table (DECODE HEIGHT)".into()),
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only: on this thread, the fixed verifier's guarded body ([`guarded`]) panics at its
    /// start, as a helper would on a hostile statement or an emitter on a hostile entry.
    pub(crate) static FIXED_PANICS_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Tests only: a change to the words the verifier builds, after they are built (the box probes:
/// the last proof must bind every id limb and the descriptor words).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WordsMutation {
    Honest,
    /// The first id limb's first element plus one.
    IdLimb,
    /// The descriptor digest's words zeroed.
    ZeroDescriptor,
}

#[cfg(test)]
thread_local! {
    /// Tests only: on this thread, [`FixedVerifier::verify_file`]'s words changed by this.
    pub(crate) static WORDS_MUTATION_FOR_TEST: std::cell::Cell<WordsMutation> =
        const { std::cell::Cell::new(WordsMutation::Honest) };
}

#[cfg(test)]
fn mutate_words_for_test(mut words: Vec<crate::lfm::LfmWord>) -> Vec<crate::lfm::LfmWord> {
    use crate::tables::types::FE;
    match WORDS_MUTATION_FOR_TEST.with(std::cell::Cell::get) {
        WordsMutation::Honest => {}
        WordsMutation::IdLimb => words[0][0] += FE::one(),
        WordsMutation::ZeroDescriptor => {
            let n = words.len();
            for w in &mut words[n - crate::lfm::whir_block::R2_DESC_PUBLIC_WORDS..] {
                *w = [FE::zero(); 4];
            }
        }
    }
    words
}

/// Final reviews M2 (Fable) / M1 (Opus): the fixed verifier's load and per-proof path run under
/// `levels::refuse_a_panic`, as today's verifier's derivation does. The admission helpers (stream
/// routes, carried caps, the member record, the route arenas), the decoder and the emitters at
/// load are not audited for totality (governance guards the same helpers); a panic in any of them
/// is a refusal by name (`what`), never a crashed process or a lost warm entry.
fn guarded<T>(what: &str, body: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    crate::lfm::levels::refuse_a_panic(|| {
        #[cfg(test)]
        if FIXED_PANICS_FOR_TEST.with(std::cell::Cell::get) {
            panic!("a test's panic inside the fixed verifier");
        }
        body()
    })
    .map_err(|e| format!("{what}: {e}"))
}

/// Final reviews M4 (Fable): the `r2-fault` cargo feature compiles test faults into the word
/// builder and the leaf emission (`ZF_R2_FAULT`); a build with it never loads a fixed key.
pub(crate) fn refuse_a_fault_build() -> Result<(), String> {
    if cfg!(feature = "r2-fault") {
        return Err(
            "route 2's fixed verifier refuses to load in a build with the `r2-fault` \
                    feature (its test faults reach the word builder and the leaf emission)"
                .into(),
        );
    }
    Ok(())
}

/// The fixed-key entry of a fixed-chain file's statement (S0), built by the verifier's own
/// derivation from the trusted `elf` at the file's compression (`expected` when given): the entry's
/// bytes and one line with its size, level count and build seconds. `block` is a provenance label.
pub fn build_fixed_key_entry(
    elf: &[u8],
    fixed_file: &[u8],
    expected: Option<crate::lfm::last_level::ProofCompression>,
    block: u64,
) -> Result<(Vec<u8>, String), String> {
    let (c, file) =
        crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(fixed_file, expected)?;
    let format = BlockFormat::DEFAULT;
    check_key_build_environment()?;
    let t = std::time::Instant::now();
    // Design A7 (PoC): the two-leaf entry under its word (an evaluated file only), for a Pair
    // statement only: the prover splits level 1 in two leaves on the Pair route alone (a block
    // proved on one machine keeps one leaf), and a statement is a Pair statement by its own split
    // (`statement_pair`, the rule that already selects the Pair profile), never by the proof.
    if crate::lfm::levels::twoleaf::on()
        && !file.committed_final()
        && crate::lfm::route2_routing::statement_pair(&file.statement.view())
    {
        let entry = crate::lfm::route2_key_build::build_twoleaf_entry(
            elf,
            &format,
            &file.statement,
            c,
            block,
        )?;
        crate::lfm::last_level::fixed_file_body(&file.last_level, entry.compression)?;
        return Ok(finished_key(entry, t));
    }
    // The entry's compression is the c5w3 selector's, recomputed from S0's chain asked for the
    // requested profile (`build_entry`: a disagreement with the file's claim `c` is refused); the
    // file's inner final must name the same.
    let (entry, _) = crate::lfm::route2_key_build::build_entry_for(
        elf,
        &format,
        &file.statement,
        c,
        Some(c),
        file.committed_final(),
        false,
        block,
        b"cli fixed-key",
    )?;
    crate::lfm::last_level::fixed_file_body(&file.last_level, entry.compression)?;
    Ok(finished_key(entry, t))
}

/// Enroll the partition of a joined fixed proof using the trusted guest and its statement.
pub fn build_fixed_giant_key_entry(
    elf: &[u8],
    fixed_file: &[u8],
    expected: Option<crate::lfm::last_level::ProofCompression>,
    leaf_cuts: &[usize],
    block: u64,
) -> Result<(Vec<u8>, String), String> {
    if !INTEGRATED_FIXED_SUITE {
        return Err("giant keys require a supported fixed-key suite".into());
    }
    refuse_a_fault_build()?;
    check_key_build_environment()?;
    let (compression, file) =
        crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(fixed_file, expected)?;
    if !file.committed_final() {
        return Err("giant keys require a committed fixed proof".into());
    }
    let start = std::time::Instant::now();
    let entry = super::route2_key_build::build_giant_entry(
        elf,
        &BlockFormat::DEFAULT,
        &file.statement,
        compression,
        leaf_cuts,
        block,
    )?;
    Ok(finished_key(entry, start))
}

/// The production suites that support catalogs, ceilings and joint committed finals.
pub(crate) const INTEGRATED_FIXED_SUITE: bool = cfg!(feature = "route2-160")
    || !cfg!(any(
        feature = "blake2b-256",
        feature = "blake2b-320",
        feature = "ext4",
        feature = "security-160"
    ));

/// Build a fixed-key entry from an ELF and the route 2 shape, without a proof file.
pub fn build_fixed_shape_key_entry(
    elf: &[u8],
    tuple: [u8; 6],
    profile: &str,
    expected: Option<crate::lfm::last_level::ProofCompression>,
    block: u64,
    committed: bool,
    ceiling: bool,
) -> Result<(Vec<u8>, String), String> {
    use crate::lfm::{last_level::ProofCompression, route2_routing::R2Profile};

    if !INTEGRATED_FIXED_SUITE {
        return Err("shape keys require a supported fixed-key suite".into());
    }
    refuse_a_fault_build()?;
    check_key_build_environment()?;
    let profile = match profile.to_ascii_lowercase().as_str() {
        "tight" => R2Profile::Tight,
        "overflow" => R2Profile::Overflow,
        "pair" => R2Profile::Pair,
        "pair-six" => R2Profile::PairSix,
        _ => return Err("shape key profile must be Tight, Overflow, Pair, or Pair-Six".into()),
    };
    let start = std::time::Instant::now();
    let format = BlockFormat::DEFAULT;
    let statement = super::route2_shape_key::statement_for_shape(elf, &format, tuple, profile)?;
    let (entry, _) = super::route2_key_build::build_entry_for(
        elf,
        &format,
        &statement,
        expected.unwrap_or(if cfg!(feature = "route2-160") {
            ProofCompression::Five
        } else {
            ProofCompression::Four
        }),
        expected,
        committed,
        ceiling,
        block,
        b"cli fixed-key --tuple",
    )?;
    if entry.tuple != tuple || entry.profile != profile {
        return Err("the built key does not match the requested shape".into());
    }
    Ok(finished_key(entry, start))
}

fn check_key_build_environment() -> Result<(), String> {
    // Lane 125 (review R-160-FV-FINAL, Fable L1): build with no chain environment word.
    let env = crate::lfm::route2_key::chain_env_words();
    if !env.is_empty() {
        return Err(format!(
            "a fixed key is built with no chain environment word set ({})",
            env.join(", ")
        ));
    }
    Ok(())
}

fn finished_key(
    entry: crate::lfm::route2_key::FixedKeyEntry,
    start: std::time::Instant,
) -> (Vec<u8>, String) {
    let secs = start.elapsed().as_secs_f64();
    let bytes = entry.to_bytes();
    let mode = if entry.ceiling { "CEILING" } else { "FIXED" };
    let line = format!(
        "{mode} KEY BUILT: {} B | levels {} | compression {} | build {secs:.2} s",
        bytes.len(),
        entry.level_count,
        entry.compression.word()
    );
    (bytes, line)
}

/// Build a ceiling entry from a fixed file's statement.
pub fn build_ceiling_key_entry(
    elf: &[u8],
    fixed_file: &[u8],
    expected: Option<crate::lfm::last_level::ProofCompression>,
    block: u64,
) -> Result<(Vec<u8>, String), String> {
    let (compression, file) =
        crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(fixed_file, expected)?;
    check_key_build_environment()?;
    let start = std::time::Instant::now();
    let (entry, _) = super::route2_key_build::build_entry_for(
        elf,
        &BlockFormat::DEFAULT,
        &file.statement,
        compression,
        Some(compression),
        file.committed_final(),
        true,
        block,
        b"cli fixed-key --proof",
    )?;
    Ok(finished_key(entry, start))
}

/// ★ Lane 125 (review R-160-FV-FINAL, Astra F5): a fixed-key entry file read whole only when it is
/// at most [`crate::lfm::route2_key::MAX_KEY_FILE_BYTES`].
pub fn read_fixed_key_file(path: &std::path::Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let cap = crate::lfm::route2_key::MAX_KEY_FILE_BYTES;
    let f =
        std::fs::File::open(path).map_err(|e| format!("the fixed key {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    f.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("the fixed key {}: {e}", path.display()))?;
    if bytes.len() as u64 > cap {
        return Err(format!(
            "the fixed key {} is over {cap} bytes: not an entry",
            path.display()
        ));
    }
    Ok(bytes)
}

/// ★ Lane 125 (review R-160-C5W3 K5): a key manifest file read whole only when it is at most
/// [`crate::lfm::route2_key::MAX_KEY_MANIFEST_BYTES`], and only as UTF-8.
pub fn read_key_manifest_file(path: &std::path::Path) -> Result<String, String> {
    use std::io::Read;
    let cap = crate::lfm::route2_key::MAX_KEY_MANIFEST_BYTES;
    let f = std::fs::File::open(path)
        .map_err(|e| format!("the key manifest {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    f.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("the key manifest {}: {e}", path.display()))?;
    if bytes.len() as u64 > cap {
        return Err(format!(
            "the key manifest {} is over {cap} bytes",
            path.display()
        ));
    }
    String::from_utf8(bytes)
        .map_err(|_| format!("the key manifest {} is not UTF-8", path.display()))
}

/// ★ Lane 125 (reviews R-160-FV-FINAL Fable M1, R-160-C5W3 K1): the entry file's sha256 is one the
/// manifest lists ([`crate::lfm::route2_key::check_key_manifest`]); checked before any load.
pub fn check_fixed_key_manifest(entry: &[u8], manifest: &str) -> Result<(), String> {
    crate::lfm::route2_key::check_key_manifest(entry, manifest)
}

/// The compression a fixed-key entry was built for (its header byte, read with the entry's parse
/// checks): `cli verify --fixed-key`'s profile when `--compression` is not given. Never the
/// environment (final reviews M3 / M2, Opus L4).
pub fn fixed_entry_compression(
    entry: &[u8],
) -> Result<crate::lfm::last_level::ProofCompression, String> {
    Ok(crate::lfm::route2_key::FixedKeyEntry::from_bytes(entry)?.compression)
}

impl FixedVerifier {
    /// Load `entry` (bytes) for `elf` under the verifier's `format` and `compression`. Refused in
    /// an `r2-fault` build ([`refuse_a_fault_build`]); a panic is a refusal ([`guarded`]). The
    /// tests' form; the consumer loads through [`Self::load_as`].
    #[cfg(test)]
    pub(crate) fn load(
        entry: &[u8],
        elf: &[u8],
        format: &BlockFormat,
        compression: crate::lfm::last_level::ProofCompression,
    ) -> Result<Self, String> {
        Self::load_as(entry, elf, format, compression, true)
    }

    /// [`Self::load`]; `check` false (lane 125): an entry that states the level below its last is
    /// loaded with no derivation of the chain ([`crate::lfm::route2_key_build::load_entry_keyed`]);
    /// an entry with none is re-derived as before.
    pub(crate) fn load_as(
        entry: &[u8],
        elf: &[u8],
        format: &BlockFormat,
        compression: crate::lfm::last_level::ProofCompression,
        check: bool,
    ) -> Result<Self, String> {
        refuse_a_fault_build()?;
        // The keyed load only for an entry that states the level below its last AND was written by
        // a build of this verifier's own chain code (review F1): any other entry is re-derived.
        let (stated, stamp) = match crate::lfm::route2_key::FixedKeyEntry::from_bytes(entry) {
            Ok(e) => (
                e.prev_shape.is_some() || e.committed_final(),
                e.chain_code == crate::lfm::route2_key::chain_code(),
            ),
            Err(_) => (false, false),
        };
        let env = crate::lfm::route2_key::chain_env_words();
        let keyed = !check && stated && stamp && env.is_empty();
        if !check && stated && !stamp {
            eprintln!(
                "FIXED KEY: the entry's chain-code stamp is not this verifier's: the derived load"
            );
        }
        if !check && stated && !env.is_empty() {
            eprintln!(
                "FIXED KEY: chain environment words set ({}): the derived load",
                env.join(", ")
            );
        }
        guarded("the fixed key's load", || {
            let (entry, artifacts) = if !keyed {
                crate::lfm::route2_key_build::load_entry(entry, elf, format, compression)?
            } else {
                crate::lfm::route2_key_build::load_entry_keyed(entry, elf, format, compression)?
            };
            let shape = crate::lfm::wire::TightShape::of(&artifacts)?;
            let pages = genesis_pages(&entry.frame.pages);
            let genesis = genesis_configs(&pages);
            let facts = crate::lfm::route2_admit::kind_facts(&entry.kinds);
            Ok(Self {
                keyed,
                artifacts,
                shape,
                format: *format,
                tag: crate::block_whir::block_format_tag(format),
                pages,
                genesis,
                facts,
                words: crate::lfm::whir_block::FixedWordsShape::of_fixed_leaf()
                    .with_profile(entry.profile),
                entry,
            })
        })
    }

    /// ★ `fixed_route(S, ELF, key)` (design 1.2 steps 1-10): the statement is admitted by the
    /// AIR-free frame (steps 1-5, refusals of the statement), governed (rules 0-2, the core's
    /// rules 3-5 and the late rules 6, 7, 9, 10; rule 8 and D10 by construction, design 1.3), its
    /// tuple is the entry's, and its prepared stack is the entry's (piece 7 v2). `Err` names why
    /// the statement is not fixed. Audit pin N4-4: a single-machine statement only (the caller reads
    /// a block file, never a range archive) and the CPU tables start at timestamp 0 (`cpu_start`
    /// is the code constant 0 of `BlockAirInputs::new`, which the keyed frame never overrides).
    pub(crate) fn fixed_route(
        &self,
        st: crate::block_whir::BlockStatement<'_>,
    ) -> Result<FixedAdmitted, String> {
        self.route_key().fixed_route(st)
    }

    /// What [`FixedRouteKey::fixed_route`] reads of this verifier.
    pub(crate) fn route_key(&self) -> FixedRouteKey<'_> {
        FixedRouteKey {
            entry: &self.entry,
            format: &self.format,
            tag: &self.tag,
            pages: &self.pages,
            genesis: &self.genesis,
            facts: &self.facts,
        }
    }

    /// ★ Piece 9, the verifier entry: a fixed-chain FILE in, a verdict out. The file's version
    /// byte names the fixed chain; its statement must take [`Self::fixed_route`] (a disagreement is
    /// a refusal); then the words from the statement and the direct outputs (N5), the tight decode
    /// and the last proof against the entry's artifacts. No fallback after a failed proof. A panic
    /// anywhere on the way is a refusal ([`guarded`]). The tests' entry; a consumer goes through
    /// [`LoadedFixedKey::verify`], which also checks the chain configuration.
    #[cfg(test)]
    pub(crate) fn verify_file(&self, bytes: &[u8]) -> Result<(), String> {
        guarded("the fixed verify", || self.verify_file_unguarded(bytes))
    }

    #[cfg(test)]
    fn verify_file_unguarded(&self, bytes: &[u8]) -> Result<(), String> {
        let (compression, file) = self.decode(bytes)?;
        self.verify_decoded(compression, &file)
    }

    /// The file decoded under the entry's compression (the version byte names the fixed chain).
    fn decode(
        &self,
        bytes: &[u8],
    ) -> Result<
        (
            crate::lfm::last_level::ProofCompression,
            crate::lfm::levels_file::BlockLevelsFile,
        ),
        String,
    > {
        let decoded = crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(
            bytes,
            Some(self.entry.compression),
        )?;
        if decoded.1.committed_final() != self.entry.committed_final() {
            return Err("the fixed proof and entry use different final formats".into());
        }
        Ok(decoded)
    }

    /// [`Self::verify_file`] after the decode: a caller that already decoded the file (to read
    /// its public output) verifies it without a second decode.
    fn verify_decoded(
        &self,
        compression: crate::lfm::last_level::ProofCompression,
        file: &crate::lfm::levels_file::BlockLevelsFile,
    ) -> Result<(), String> {
        // c5w3 (review R-160-C5W3-LEDGER condition 2): the outer header's compression and the
        // inner final's are each checked against the ENTRY's, never against the file's own claim.
        if compression != self.entry.compression {
            return Err(format!(
                "block proof compression level {compression}, expected {}",
                self.entry.compression
            ));
        }
        let body =
            crate::lfm::last_level::fixed_file_body(&file.last_level, self.entry.compression)?;
        let st = file.statement.view();
        let a = self
            .fixed_route(st)
            .map_err(|e| format!("a fixed-chain file whose statement is not fixed: {e}"))?;
        let (words, state) = if self.entry.ceiling {
            crate::lfm::whir_block::fixed_public_words_ceiling(
                st,
                &self.tag,
                &self.entry.elf_digest,
                &a.frame.stacks.config,
                &a.out,
                a.members,
                self.words,
                &crate::lfm::route2_ceiling::classes_of_tuple(&self.entry.tuple),
            )?
        } else {
            crate::lfm::whir_block::fixed_public_words_direct(
                st,
                &self.tag,
                &self.entry.elf_digest,
                &a.frame.stacks.config,
                &a.out,
                a.members,
                self.words,
            )?
        };
        #[cfg(test)]
        let words = mutate_words_for_test(words);
        let proof = crate::lfm::wire::decode_tight(body, &self.shape, words, state)?;
        crate::lfm::wlfm::verify_wlfm(&self.artifacts, &proof, &proof.public_words)
            .map_err(|e| format!("the last proof does not verify against the fixed key: {e}"))
    }
}

/// Piece 9's timings in one process (`cli verify --fixed-key --time`): the entry's load (its file
/// read and checked, then the keyed build of the last level or the re-derivation, see
/// [`LoadedFixedKey`]), the first verify, and the warm median over `repeat` more.
#[derive(Clone, Copy, Debug, Default)]
pub struct FixedVerifyTimes {
    pub load_s: f64,
    pub first_s: f64,
    pub warm_median_s: f64,
    pub warm_runs: usize,
}

/// What a fixed verify accepted (final reviews L6, as today's verify prints them): the statement's
/// public output and its chain configuration hash.
#[derive(Clone, Debug)]
pub struct FixedAccepted {
    pub chain_config_hash: executor::ethrex_output::ChainConfigHash,
    pub output: Vec<u8>,
}

/// Candidate index within a catalog whose entries share one ELF, release and final format.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FixedDispatch {
    tuple: [u8; 6],
    profile: u8,
    compression: u8,
    ceiling: bool,
}

/// A fixed-key entry loaded once for a long-running consumer: the load is paid once, and every
/// file after it costs only its own verify. Each file's public output is decoded and its chain
/// configuration checked before the proof, file by file.
///
/// A keyed load rebuilds the evaluated last level from the stamped predecessor shape. The
/// remaining entry fields are trusted like a verifying key. The 128-bit suite requires a
/// trusted manifest to select this path. A requested audit, a missing predecessor, a stale
/// stamp or a chain environment override uses the full derivation.
pub struct LoadedFixedKey {
    verifier: FixedVerifier,
}

impl LoadedFixedKey {
    /// Load `entry` (bytes) for `elf` under the default block format and the verifier's
    /// `compression` (a verifier-side constant; [`fixed_entry_compression`] reads the entry's).
    pub fn load(
        entry: &[u8],
        elf: &[u8],
        compression: crate::lfm::last_level::ProofCompression,
    ) -> Result<Self, String> {
        Self::load_as(entry, elf, compression, false)
    }

    /// [`Self::load`]; `check` (`--check-key`, lane 125): re-derive the whole entry from the ELF
    /// and its statement and compare (the audit), instead of the keyed load.
    pub fn load_as(
        entry: &[u8],
        elf: &[u8],
        compression: crate::lfm::last_level::ProofCompression,
        check: bool,
    ) -> Result<Self, String> {
        Self::load_with_manifest(entry, elf, Some(compression), check, None)
    }

    /// Verify membership in a trusted manifest before loading an entry. Without a manifest,
    /// the 128-bit suite audits the full entry. An explicit audit takes precedence.
    pub fn load_with_manifest(
        entry: &[u8],
        elf: &[u8],
        compression: Option<crate::lfm::last_level::ProofCompression>,
        check: bool,
        manifest: Option<&str>,
    ) -> Result<Self, String> {
        if let Some(manifest) = manifest {
            check_fixed_key_manifest(entry, manifest)?;
        }
        let check = check || (!cfg!(feature = "blake2b-320") && manifest.is_none());
        Self::load_entry(entry, elf, compression, check)
    }

    /// Load authenticated catalog bytes. Explicit audits still take precedence.
    pub fn load_with_catalog(
        entry: super::route2_key_catalog::AuthenticatedEntry<'_>,
        elf: &[u8],
        compression: Option<crate::lfm::last_level::ProofCompression>,
        check: bool,
    ) -> Result<Self, String> {
        Self::load_entry(entry.bytes(), elf, compression, check)
    }

    fn load_entry(
        entry: &[u8],
        elf: &[u8],
        compression: Option<crate::lfm::last_level::ProofCompression>,
        check: bool,
    ) -> Result<Self, String> {
        let compression = match compression {
            Some(level) => level,
            None => fixed_entry_compression(entry)?,
        };
        Ok(Self {
            verifier: FixedVerifier::load_as(
                entry,
                elf,
                &BlockFormat::DEFAULT,
                compression,
                check,
            )?,
        })
    }

    /// Prepare an authenticated committed entry for residency. Refuse anything that would
    /// require a derived load, including a mismatched release stamp.
    pub fn load_resident_committed(
        authenticated: super::route2_key_catalog::AuthenticatedEntry<'_>,
        elf: &[u8],
    ) -> Result<Self, String> {
        let bytes = authenticated.bytes();
        use super::route2_key::{FixedKeyEntry, chain_code, chain_env_words};
        let entry = FixedKeyEntry::from_bytes(bytes)?;
        if !entry.committed_final()
            || entry.chain_code != chain_code()
            || !chain_env_words().is_empty()
        {
            return Err("a resident committed entry requires the current release and its default configuration".into());
        }
        let key = Self::load_with_catalog(authenticated, elf, Some(entry.compression), false)?;
        if !key.keyed() || !key.committed_final() {
            return Err("the entry did not prepare a compact resident key".into());
        }
        Ok(key)
    }

    #[cfg(test)]
    pub(super) fn load_test_resident_committed(entry: Vec<u8>, elf: &[u8]) -> Result<Self, String> {
        use super::route2_key_catalog::{FixedCatalog, authenticate_entry};
        let entries = [entry];
        let catalog = FixedCatalog::build(&entries)?;
        let authenticated = authenticate_entry(&catalog.root, &entries[0], &catalog.paths[0])?;
        Self::load_resident_committed(authenticated, elf)
    }

    /// Whether the entry was loaded keyed, with no derivation (lane 125).
    pub fn keyed(&self) -> bool {
        self.verifier.keyed
    }

    /// The authenticated entry's dispatch index.
    pub fn dispatch_index(&self) -> FixedDispatch {
        let entry = &self.verifier.entry;
        FixedDispatch {
            tuple: entry.tuple,
            profile: entry.profile.byte(),
            compression: entry.compression.code(),
            ceiling: entry.ceiling,
        }
    }

    /// Discover the exact candidate from the proof statement using the catalog's shared ELF facts.
    /// Masked proofs use a ceiling selected by the caller. The selected key verifies the full proof.
    pub fn proof_dispatch(&self, proof: &[u8]) -> Result<FixedDispatch, String> {
        guarded("the fixed dispatch", || {
            let (compression, file) =
                crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(proof, None)?;
            if file.committed_final() != self.verifier.entry.committed_final() {
                return Err("the fixed proof and catalog use different final formats".into());
            }
            let (_, _, out) = self
                .verifier
                .route_key()
                .admit_statement(file.statement.view())?;
            Ok(FixedDispatch {
                tuple: super::route2_descriptor::tuple_of(&out.schedule.classes)?,
                profile: out.profile.byte(),
                compression: compression.code(),
                ceiling: false,
            })
        })
    }

    /// Whether the key holds a committed prefix and no dense final columns.
    pub fn committed_final(&self) -> bool {
        self.verifier.entry.committed_final()
            && self.verifier.artifacts.evaluated.is_empty()
            && self.verifier.artifacts.stacks.len() == 1
    }

    /// Number of cells in the final's full table geometry, including its prefix.
    pub fn final_cells(&self) -> usize {
        let artifacts = &self.verifier.artifacts;
        artifacts
            .shapes(&artifacts.airs())
            .iter()
            .map(|&(columns, vars)| columns << vars)
            .sum()
    }

    /// The entry's tuple as `K-C-W-E-F-P` (lane 125).
    pub fn tuple_name(&self) -> String {
        crate::lfm::route2_key::tuple_name(&self.verifier.entry.tuple)
    }

    /// The compression profile this key verifies.
    pub fn compression(&self) -> crate::lfm::last_level::ProofCompression {
        self.verifier.entry.compression
    }

    /// Verify one route-2 fixed-chain file: decoded once, its ethrex output decoded and its chain
    /// configuration checked, then the proof. A panic anywhere is a refusal.
    pub fn verify(
        &self,
        proof: &[u8],
        chain_config_hash: Option<executor::ethrex_output::ChainConfigHash>,
    ) -> Result<FixedAccepted, String> {
        let v = &self.verifier;
        let (compression, file) = guarded("the fixed verify", || v.decode(proof))?;
        let output = guarded("the fixed verify", || {
            executor::ethrex_output::EthrexOutput::decode(&file.statement.public_output)
        })?;
        output.check_chain_config(chain_config_hash)?;
        guarded("the fixed verify", || v.verify_decoded(compression, &file))?;
        Ok(FixedAccepted {
            chain_config_hash: output.chain_config_hash,
            output: file.statement.public_output.clone(),
        })
    }
}

/// ★ Piece 9's public entry (`cli verify --fixed-key`): verify a route-2 fixed-chain file against
/// a fixed-key entry for `elf`, under the default block format and the verifier's `compression`.
/// The ethrex guest's public output is decoded and its chain configuration checked before the
/// proof (as the levels verifier does). With `repeat > 0` the file is verified `repeat` more times
/// in the same process (the entry stays loaded): the warm number. A consumer verifying many
/// files loads a [`LoadedFixedKey`] once instead.
pub fn verify_fixed_ethrex(
    proof: &[u8],
    elf: &[u8],
    entry: &[u8],
    compression: crate::lfm::last_level::ProofCompression,
    chain_config_hash: Option<executor::ethrex_output::ChainConfigHash>,
    repeat: usize,
) -> Result<(FixedVerifyTimes, FixedAccepted), String> {
    let t = std::time::Instant::now();
    let key = LoadedFixedKey::load(entry, elf, compression)?;
    let load_s = t.elapsed().as_secs_f64();
    let (first_s, warm_median_s, accepted) =
        time_fixed_verify(&key, proof, chain_config_hash, repeat)?;
    Ok((
        FixedVerifyTimes {
            load_s,
            first_s,
            warm_median_s,
            warm_runs: repeat,
        },
        accepted,
    ))
}

/// One file through a loaded key: the first verify's seconds, the median of `repeat` more (the
/// first when `repeat` is 0), and what the first accepted.
pub fn time_fixed_verify(
    key: &LoadedFixedKey,
    proof: &[u8],
    chain_config_hash: Option<executor::ethrex_output::ChainConfigHash>,
    repeat: usize,
) -> Result<(f64, f64, FixedAccepted), String> {
    let (first_s, warm, accepted) =
        time_fixed_verify_samples(key, proof, chain_config_hash, repeat)?;
    Ok((
        first_s,
        warm.get(warm.len() / 2).copied().unwrap_or(first_s),
        accepted,
    ))
}

/// [`time_fixed_verify`] with every warm sample, sorted ascending (the last is the slowest).
pub fn time_fixed_verify_samples(
    key: &LoadedFixedKey,
    proof: &[u8],
    chain_config_hash: Option<executor::ethrex_output::ChainConfigHash>,
    repeat: usize,
) -> Result<(f64, Vec<f64>, FixedAccepted), String> {
    let t = std::time::Instant::now();
    let accepted = key.verify(proof, chain_config_hash)?;
    let first_s = t.elapsed().as_secs_f64();
    let mut warm = Vec::with_capacity(repeat);
    for _ in 0..repeat {
        let t = std::time::Instant::now();
        key.verify(proof, chain_config_hash)?;
        warm.push(t.elapsed().as_secs_f64());
    }
    warm.sort_by(f64::total_cmp);
    Ok((first_s, warm, accepted))
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;
    use crate::block_whir::{BlockFrame, OwnedBlockStatement};
    use crate::lfm::route2_key::{InputsMutation, StackV2};

    /// What a negative case changes: in both versions' inputs alike where a statement can say it,
    /// else in the keyed version's key input only (DECODE's height: from the ELF, the AIR frame
    /// cannot be given another one).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Negative {
        Honest,
        /// A prepared page's base one page up.
        PageMoved,
        /// A prepared page made private.
        PagePrivate,
        /// DECODE's log height one more (the keyed version's key input).
        DecodeHeight,
    }

    /// The keyed version's inputs from the AIR frame (the key build's job): the ELF's pages with
    /// their nonzero counts, DECODE's height and preprocessed count.
    pub(crate) fn key_inputs(elf: &[u8], frame: &BlockFrame) -> (Vec<GenesisPage>, u8, u32) {
        let pages = genesis_pages(
            &crate::lfm::route2_key_build::elf_frame_pages(elf).expect("the ELF's pages"),
        );
        let refs = frame.airs.air_refs();
        let decode = crate::block_whir::decode_table_index(&refs).expect("DECODE");
        let prep = refs[decode].num_precomputed_columns() as u32;
        (pages, frame.decoded.num_vars() as u8, prep)
    }

    /// The AIR frame's v2 (the oracle) and the keyed version's, under `neg`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn both(
        frame: &mut BlockFrame,
        st: &OwnedBlockStatement,
        format: &BlockFormat,
        key: &(Vec<GenesisPage>, u8, u32),
        neg: Negative,
    ) -> (Result<Vec<StackV2>, String>, Result<Vec<StackV2>, String>) {
        let tag = crate::block_whir::block_format_tag(format);
        let elf_digest = *frame.decoded.elf_digest();
        let facts = crate::lfm::route2_admit::kind_facts(
            &crate::lfm::route2_key_build::kind_records(frame).expect("kind records"),
        );
        let mut kf =
            crate::block_whir::keyed_frame(st.view(), &genesis_configs(&key.0), format, &|k| {
                facts.get(k).copied()
            })
            .expect("the keyed frame");
        // The page a negative changes: the first prepared (dense) page of the honest stacks.
        let honest = crate::lfm::route2_key::statement_stacks_v2(frame, &st.groups, format)
            .expect("the AIR frame's stacks");
        let target = honest
            .iter()
            .flat_map(|(_, _, pages)| pages.iter().map(|p| p.0))
            .next();
        let mut decode_log = key.1;
        let saved = frame.page_configs.clone();
        if let Some(base) = target {
            let at = frame
                .page_configs
                .iter()
                .position(|c| c.page_base == base)
                .expect("the page");
            match neg {
                Negative::PageMoved => {
                    let page = crate::tables::page::DEFAULT_PAGE_SIZE as u64;
                    frame.page_configs[at].page_base += page;
                    kf.counts.page_configs[at].page_base += page;
                }
                Negative::PagePrivate => {
                    frame.page_configs[at].is_private_input = true;
                    kf.counts.page_configs[at].is_private_input = true;
                }
                _ => {}
            }
        }
        if neg == Negative::DecodeHeight {
            decode_log += 1;
        }
        let air = crate::lfm::route2_key::statement_stacks_v2(frame, &st.groups, format);
        frame.page_configs = saved;
        let keyed = keyed_stacks_v2(
            &kf,
            &st.table_counts,
            &st.groups,
            format,
            &tag,
            &elf_digest,
            &key.0,
            decode_log,
            key.2,
        );
        (air, keyed)
    }

    /// The entry's selection for `stacks` ([`crate::lfm::route2_key::FixedKeyEntry::prepared_roots_for`])
    /// against an entry built from `s0`'s stacks and pages.
    pub(crate) fn select(
        entry: &crate::lfm::route2_key::FixedKeyEntry,
        stacks: &Result<Vec<StackV2>, String>,
    ) -> Result<(), String> {
        let stacks = stacks.as_ref().map_err(Clone::clone)?;
        entry
            .prepared_roots_for(stacks, InputsMutation::Honest)
            .map(|_| ())
    }

    /// ★ Piece 7 v2 on the AIR-free frame (FOR THE FINAL SOUNDNESS REVIEW), laptop: on the
    /// fixture with every data page forced dense, the keyed stacks equal the AIR frame's, and the
    /// entry built from them selects both; each negative (a prepared page moved, made private;
    /// DECODE's height, the keyed version's key input only) is refused by the entry, by the same
    /// name in both versions.
    #[test]
    fn keyed_stacks_v2_equal_the_air_frame_and_refuse_the_negatives() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = crate::lfm::whir_block::words_tests::route2_small_statement(2, false);
        crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(true));
        let mut frame =
            crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame");
        let key = key_inputs(elf, &frame);
        let (air, keyed) = both(&mut frame, &st, &format, &key, Negative::Honest);
        let air = air.expect("the oracle");
        assert!(
            air.iter().any(|(_, _, pages)| !pages.is_empty()),
            "the fixture has a prepared page (forced dense)"
        );
        assert_eq!(
            keyed.as_ref().ok(),
            Some(&air),
            "the keyed stacks equal the oracle's"
        );
        let pages = crate::lfm::route2_key_build::frame_pages(&frame);
        let entry = crate::lfm::route2_key::tests_entry_for(&[], &air, &pages);
        assert_eq!(select(&entry, &Ok(air.clone())), Ok(()));
        assert_eq!(select(&entry, &keyed), Ok(()));
        for neg in [
            Negative::PageMoved,
            Negative::PagePrivate,
            Negative::DecodeHeight,
        ] {
            let (a, k) = both(&mut frame, &st, &format, &key, neg);
            let (ra, rk) = (select(&entry, &a), select(&entry, &k));
            assert!(rk.is_err(), "{neg:?}: the keyed version refuses");
            assert!(
                ra.is_err() || neg == Negative::DecodeHeight,
                "{neg:?}: the oracle refuses"
            );
            // The stacks themselves may differ (a moved page keeps its bytes in the oracle's page
            // list; the key's pages are the ELF's), the refusal's name does not.
            if neg != Negative::DecodeHeight {
                assert_eq!(ra, rk, "{neg:?}: both refuse by the same name");
            }
            println!("R2V2 {neg:?}: oracle {ra:?}, keyed {rk:?}");
        }
        crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(false));
    }

    /// ★ Piece 7 v2 on the AIR-free frame, the census (box CPU; `CENSUS_ELF` + `CENSUS_DIR` or
    /// `CENSUS_FILES`; FOR THE FINAL SOUNDNESS REVIEW): on every statement the keyed stacks equal
    /// the AIR frame's `statement_stacks_v2`, and an entry built from the first statement selects
    /// both or refuses both by the same name; on every statement each negative (a prepared page
    /// moved, made private; DECODE's height) is refused by the keyed version, and by the oracle
    /// where the oracle can be given it (by the same name, but for a moved page that collides in
    /// the oracle's page list, which its page cut refuses first). Prints the warm one-thread median of
    /// [`keyed_stacks_v2`] (the keyed frame given). `R2V2` lines.
    #[test]
    #[ignore = "box CPU: needs CENSUS_ELF + CENSUS_DIR or CENSUS_FILES"]
    fn keyed_stacks_v2_equal_the_air_frame_on_census_statements() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let iters: usize = std::env::var("ADMIT_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let sts = crate::lfm::route2_admit::tests::census_statements();
        let tag = crate::block_whir::block_format_tag(&format);
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let mut entry: Option<crate::lfm::route2_key::FixedKeyEntry> = None;
        let (mut equal, mut total, mut negs, mut neg_ok) = (0usize, 0usize, 0usize, 0usize);
        let mut worst = 0f64;
        let mut diffs = Vec::new();
        for (name, st) in &sts {
            total += 1;
            let mut frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let key = key_inputs(&elf, &frame);
            let (air, keyed) = both(&mut frame, st, &format, &key, Negative::Honest);
            let entry = entry.get_or_insert_with(|| {
                let air = air.as_ref().expect("S0's stacks");
                crate::lfm::route2_key::tests_entry_for(
                    &[],
                    air,
                    &crate::lfm::route2_key_build::frame_pages(&frame),
                )
            });
            let (ra, rk) = (select(entry, &air), select(entry, &keyed));
            let ok = air.is_ok() && air == keyed && ra == rk;
            for neg in [
                Negative::PageMoved,
                Negative::PagePrivate,
                Negative::DecodeHeight,
            ] {
                let has_page = air
                    .as_ref()
                    .is_ok_and(|a| a.iter().any(|(_, _, p)| !p.is_empty()));
                if neg != Negative::DecodeHeight && !has_page {
                    continue;
                }
                negs += 1;
                let (a, k) = both(&mut frame, st, &format, &key, neg);
                let (na, nk) = (select(entry, &a), select(entry, &k));
                // A moved page can collide with its neighbour in the oracle's page list, which
                // the oracle then refuses at its page cut (another name); both must refuse.
                let refused = nk.is_err()
                    && match neg {
                        Negative::DecodeHeight => true,
                        Negative::PageMoved => na.is_err(),
                        _ => na.is_err() && na == nk,
                    };
                if refused {
                    neg_ok += 1;
                } else {
                    diffs.push(format!("{name}: {neg:?} oracle {na:?} keyed {nk:?}"));
                }
            }
            // The keyed frame once, then the timed stacks.
            let facts = crate::lfm::route2_admit::kind_facts(
                &crate::lfm::route2_key_build::kind_records(&frame).expect("kinds"),
            );
            let kf = crate::block_whir::keyed_frame(
                st.view(),
                &genesis_configs(&key.0),
                &format,
                &|k| facts.get(k).copied(),
            )
            .expect("keyed frame");
            let elf_digest = *frame.decoded.elf_digest();
            let mut lap = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = std::time::Instant::now();
                let _ = std::hint::black_box(keyed_stacks_v2(
                    &kf,
                    &st.table_counts,
                    &st.groups,
                    &format,
                    &tag,
                    &elf_digest,
                    &key.0,
                    key.1,
                    key.2,
                ));
                lap.push(t.elapsed().as_secs_f64());
            }
            let m = median(&mut lap);
            worst = worst.max(m);
            if ok {
                equal += 1;
            } else {
                diffs.push(format!("{name}: honest oracle {ra:?} keyed {rk:?}"));
            }
            println!(
                "R2V2 {name} equal {ok} selected {} | keyed stacks us (median of {iters}): {:.1}",
                rk.is_ok(),
                m * 1e6
            );
        }
        println!(
            "R2V2 summary: {equal} equal / {total} total; negatives refused {neg_ok} / {negs}; worst median {:.1} us; threads {}",
            worst * 1e6,
            rayon::current_num_threads()
        );
        assert!(diffs.is_empty(), "{diffs:#?}");
    }

    // ---- lane 34: the final reviews' fixes ----

    /// M2 / M1: a panic inside the fixed verifier's load or verify is a refusal by name.
    #[test]
    fn lane34_a_panic_in_the_fixed_verifier_is_a_named_refusal() {
        FIXED_PANICS_FOR_TEST.with(|c| c.set(true));
        let load = FixedVerifier::load(
            &[],
            &[],
            &BlockFormat::DEFAULT,
            crate::lfm::last_level::ProofCompression::Four,
        );
        FIXED_PANICS_FOR_TEST.with(|c| c.set(false));
        let err = load.err().expect("a panicking load is refused");
        assert!(
            err.starts_with("the fixed key's load: ")
                && err.contains("panicked")
                && err.contains("refused"),
            "{err}"
        );
        // Without the hook the same empty entry is refused by its parse, not by a panic.
        let err = FixedVerifier::load(
            &[],
            &[],
            &BlockFormat::DEFAULT,
            crate::lfm::last_level::ProofCompression::Four,
        )
        .err()
        .expect("an empty entry is refused");
        assert!(!err.contains("panicked"), "{err}");
        // The verify's guard: a helper's index panic is the same named refusal.
        let empty: Vec<u8> = Vec::new();
        let at = empty.len() + 3;
        let err = guarded("the fixed verify", || Ok::<u8, String>(empty[at]))
            .expect_err("an index panic is refused");
        assert!(
            err.starts_with("the fixed verify: ") && err.contains("panicked"),
            "{err}"
        );
    }

    /// M4: a build with the `r2-fault` feature never loads a fixed key (run with
    /// `--features r2-fault` to see the refusal; without it the check passes).
    #[test]
    fn lane34_a_fault_build_refuses_the_fixed_load() {
        let refused = refuse_a_fault_build();
        assert_eq!(refused.is_err(), cfg!(feature = "r2-fault"), "{refused:?}");
        if cfg!(feature = "r2-fault") {
            let err = FixedVerifier::load(
                &[],
                &[],
                &BlockFormat::DEFAULT,
                crate::lfm::last_level::ProofCompression::Four,
            )
            .err()
            .expect("refused");
            assert!(err.contains("r2-fault"), "{err}");
        }
    }

    /// The DECODE height: DECODE's place in the family order, and the check on it.
    #[test]
    fn lane34_the_statement_decode_height_is_the_keys() {
        use crate::{AIR_FAMILY_ORDER, AirFamily};
        assert_eq!(
            AIR_FAMILY_ORDER[..2],
            [AirFamily::Bitwise, AirFamily::Decode]
        );
        assert_eq!(check_decode_height(&[16, 17, 20], 17), Ok(()));
        for d in [16, 18, 1, 21] {
            let err = check_decode_height(&[16, d, 20], 17).expect_err("another height");
            assert!(err.contains("DECODE HEIGHT"), "{err}");
        }
        assert!(check_decode_height(&[16], 17).is_err());
    }

    /// Re-review L3: the fixed route itself refuses a statement whose stated DECODE height is not
    /// the key's, by that name, before the keyed frame (a laptop fixture: the test entry's key, a
    /// statement no further step would admit). With the key's height the same statement is refused
    /// later, by another name: the refusal is the DECODE check's.
    #[test]
    fn lane34_the_fixed_route_refuses_another_decode_height() {
        let entry = crate::lfm::route2_key::tests::entry();
        let format = BlockFormat::DEFAULT;
        let pages = genesis_pages(&entry.frame.pages);
        let genesis = genesis_configs(&pages);
        let facts = crate::lfm::route2_admit::kind_facts(&entry.kinds);
        let tag = crate::block_whir::block_format_tag(&format);
        let key = FixedRouteKey {
            entry: &entry,
            format: &format,
            tag: &tag,
            pages: &pages,
            genesis: &genesis,
            facts: &facts,
        };
        let statement = |decode: u8| OwnedBlockStatement {
            table_num_vars: vec![16, decode, 5, 6],
            runtime_page_ranges: Vec::new(),
            table_counts: crate::TableCounts {
                cpu: 1,
                lt: 0,
                memw: 0,
                memw_aligned: 0,
                load: 0,
                mul: 0,
                dvrm: 0,
                shift: 0,
                branch: 0,
                memw_register: 0,
                eq: 0,
                bytewise: 0,
                store: 0,
                cpu32: 0,
                keccak: 0,
                keccak_rnd: 0,
                ecsm: 0,
                ecdas: 0,
                hint: 0,
                copy: 0,
                blake3: 0,
                is_wh: 0,
                ecrec: 0,
            },
            public_output: vec![0; crate::lfm::route2_front::FRONT_OUTPUT_LEN],
            num_private_input_pages: 0,
            groups: vec![vec![0, 1, 2, 3]],
            fused_memory: [0; 2],
            word_memory: [0; 7],
            call_tables: Vec::new(),
            split: None,
        };
        let wrong = statement(entry.frame.decode_log + 1);
        let err = key
            .fixed_route(wrong.view())
            .err()
            .expect("another DECODE height");
        assert!(err.contains("DECODE HEIGHT"), "{err}");
        let right = statement(entry.frame.decode_log);
        let err = key.fixed_route(right.view()).err().expect("refused later");
        assert!(!err.contains("DECODE HEIGHT"), "{err}");
        // D-ROUTE2-DEPTH3-GUARD test (i) through the fixed route itself: the same statement
        // grown to the cap is not refused by the cap (it is refused later, by another name); one
        // byte more is refused by the cap's name, before anything else reads it.
        use crate::lfm::levels_file::{FIXED_STATEMENT_CAP, statement_bytes};
        let len = |s: &OwnedBlockStatement| statement_bytes(s).expect("bytes").len();
        let mut big = right.clone();
        while len(&big) < FIXED_STATEMENT_CAP - 1 {
            big.call_tables.push([1, 1]);
        }
        if len(&big) < FIXED_STATEMENT_CAP {
            big.call_tables[0] = [1, 200];
        }
        assert_eq!(len(&big), FIXED_STATEMENT_CAP);
        let err = key.fixed_route(big.view()).err().expect("refused later");
        assert!(!err.contains("statement cap"), "{err}");
        big.call_tables[1] = [1, 200];
        assert_eq!(len(&big), FIXED_STATEMENT_CAP + 1);
        let err = key.fixed_route(big.view()).err().expect("over the cap");
        assert!(err.contains("statement cap"), "{err}");
    }

    /// T3 (D-ROUTE2-BLAKE2B 5.1): the fixed route refuses a statement that names BLAKE2B (kind 11),
    /// with or without BLAKE2B_ROUND (kind 12), by the rule's name and before the keyed frame; the
    /// same statement without the kinds passes the rule (it is refused later, by another name, on
    /// this fixture). A kind the entry records passes the rule.
    #[test]
    fn t3_the_fixed_route_refuses_blake2b_kinds_by_name() {
        use crate::call_tables::CallTable;
        let entry = crate::lfm::route2_key::tests::entry();
        let format = BlockFormat::DEFAULT;
        let pages = genesis_pages(&entry.frame.pages);
        let genesis = genesis_configs(&pages);
        let facts = crate::lfm::route2_admit::kind_facts(&entry.kinds);
        let tag = crate::block_whir::block_format_tag(&format);
        let key = FixedRouteKey {
            entry: &entry,
            format: &format,
            tag: &tag,
            pages: &pages,
            genesis: &genesis,
            facts: &facts,
        };
        let (calls, rounds) = (CallTable::Blake2b.id(), CallTable::Blake2bRound.id());
        assert_eq!((calls, rounds), (11, 12));
        let statement = |call_tables: Vec<[u64; 2]>| OwnedBlockStatement {
            table_num_vars: vec![16, entry.frame.decode_log, 5, 6],
            runtime_page_ranges: Vec::new(),
            table_counts: crate::TableCounts {
                cpu: 1,
                lt: 0,
                memw: 0,
                memw_aligned: 0,
                load: 0,
                mul: 0,
                dvrm: 0,
                shift: 0,
                branch: 0,
                memw_register: 0,
                eq: 0,
                bytewise: 0,
                store: 0,
                cpu32: 0,
                keccak: 0,
                keccak_rnd: 0,
                ecsm: 0,
                ecdas: 0,
                hint: 0,
                copy: 0,
                blake3: 0,
                is_wh: 0,
                ecrec: 0,
            },
            public_output: vec![0; crate::lfm::route2_front::FRONT_OUTPUT_LEN],
            num_private_input_pages: 0,
            groups: vec![vec![0, 1, 2, 3]],
            fused_memory: [0; 2],
            word_memory: [0; 7],
            call_tables,
            split: None,
        };
        const RULE: &str = "has no slot in the fixed key; the block proves on today's chain";
        for stated in [vec![[calls, 1], [rounds, 1]], vec![[calls, 1]]] {
            let err = key
                .fixed_route(statement(stated.clone()).view())
                .err()
                .expect("a BLAKE2B statement is not fixed");
            assert_eq!(
                err,
                "route 2: call kind 11 (BLAKE2B) has no slot in the fixed key; the block proves \
                 on today's chain",
                "{stated:?}"
            );
        }
        let err = key
            .fixed_route(statement(Vec::new()).view())
            .err()
            .expect("refused later on this fixture");
        assert!(!err.contains(RULE), "{err}");
        // The rule reads the key's records: a recorded call kind passes it, an unrecorded one not.
        let mut recorded = entry.kinds.clone();
        recorded[0].kind = CallTable::Sha256.name().into();
        check_call_kinds_keyed(&[[CallTable::Sha256.id(), 2]], &recorded).expect("recorded");
        let err = check_call_kinds_keyed(&[[CallTable::Sha256.id(), 2], [rounds, 1]], &recorded)
            .expect_err("kind 12 alone");
        assert!(
            err.starts_with("route 2: call kind 12 (BLAKE2B_ROUND)"),
            "{err}"
        );
    }

    /// L3: the words' geometry follows the one leaf-mode constant.
    #[test]
    fn lane34_the_fixed_words_follow_the_leaf_mode() {
        use crate::lfm::whir_block::{FixedWordsShape, R2_FIXED_LEAF_MODE, leaf_geometry};
        assert_eq!(leaf_geometry("stair-replace-chain"), "stair");
        assert_eq!(leaf_geometry("rect-replace"), "rect");
        assert_eq!(leaf_geometry("stair"), "stair");
        let shape = FixedWordsShape::of_fixed_leaf();
        assert_eq!(shape.stair, leaf_geometry(R2_FIXED_LEAF_MODE) == "stair");
        assert!(shape.stair, "today's fixed leaf is the staircase");
        assert_eq!(
            shape.state_words,
            crate::lfm::proof_arena::words_per_root_for(crate::lfm::edsl::WrapHash::Blake3)
        );
    }

    /// M1 (Fable): the fixed chain's level-1 validator refuses an inadmissible program (the
    /// test forgery the box test injects into `fixed_chain`) and admits the honest one.
    #[test]
    fn lane34_the_level1_validator_refuses_an_inadmissible_program() {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::levels::{fixed_level1_admitted, inadmissible_for_test};
        use crate::tables::types::FE;
        let mut b = LfmBuilder::new();
        let x = b.felt_const(FE::from(4u64));
        let y = b.felt_const(FE::from(9u64));
        let s = b.add(x, y);
        let p = b.mul(s, x);
        b.public(p.as_cell());
        let honest = crate::lfm::compiler::compile(b.finish());
        assert_eq!(fixed_level1_admitted(&honest), Ok(()));
        let err = fixed_level1_admitted(&inadmissible_for_test(honest))
            .expect_err("the forged program is refused");
        assert!(err.contains("not admissible"), "{err}");
    }

    /// D-ROUTE2-DEPTH3-GUARD tests (g), (h), (j), (k) (box CPU; `CENSUS_ELF`; `D3_OVER` a fixed
    /// file of a tuple whose level-3 bound is over the line, e.g. 26605585; `D3_UNDER` a depth-3
    /// fixed file, e.g. 26427147). (g) the over tuple's entry has 4 levels; (h) the under tuple's
    /// has 3, and the guard's bound covers its file; (j) the under tuple's entry built with the
    /// guard flipped has 4 levels and an honest load refuses it (KEY MISMATCH); (k) the depth-3
    /// file verified against that depth-4 entry (loaded flipped, so it loads) is refused, and
    /// against its honest entry accepted.
    #[test]
    #[ignore = "needs CENSUS_ELF, D3_OVER and D3_UNDER; box CPU"]
    fn d3guard_depth_follows_the_guard_and_the_other_depth_is_refused() {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::levels::DEPTH3_GUARD_FLIPPED_FOR_TEST as FLIP;
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
        let format = BlockFormat::DEFAULT;
        let c = ProofCompression::Four;
        let read = |k: &str| {
            let bytes = std::fs::read(env(k)).expect("fixed file");
            let (_, file) =
                crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(c))
                    .expect("a version-6 file");
            (bytes, file)
        };
        let build = |file: &crate::lfm::levels_file::BlockLevelsFile, flip: bool| {
            FLIP.with(|f| f.set(flip));
            let r = crate::lfm::route2_key_build::build_entry(
                &elf,
                &format,
                &file.statement,
                c,
                0,
                b"d3guard",
            );
            FLIP.with(|f| f.set(false));
            r.expect("the entry builds")
        };
        let bound_of = |last: &crate::lfm::wlfm::WlfmArtifacts| {
            let shape = crate::lfm::wire::TightShape::of(last).expect("shape");
            let zeros = crate::lfm::wire::known_zero_factors(last).expect("zeros");
            let state = crate::lfm::whir_block::FixedWordsShape::of_fixed_leaf().state_words;
            crate::lfm::levels::FIXED_FILE_FRAME
                + crate::lfm::levels_file::FIXED_STATEMENT_CAP
                + crate::lfm::wire::tight_bytes_max(&shape, state, Some(&zeros))
                    .expect("bound")
                    .total()
        };
        // (g), re-pinned for F4 (KEY_VERSION 6): `D3_OVER` is 26605585, the tuple over the line
        // before F4. Its level 2 now batches fewer columns, so it wraps at level 3 (bound 295,564
        // B, file 291,141 B on Oklahoma) and the guard's bound covers its file. The over-the-line
        // behaviour stays covered by the boundary tests (the line, and one byte over). The
        // census's tightest tuple is now 25481021 (558 B under the line).
        let (over_bytes, over) = read("D3_OVER");
        let (e, over_chain) = build(&over, false);
        let over_bound = bound_of(&over_chain.last);
        println!(
            "D3T over level_count {} file {} B bound {over_bound} B",
            e.level_count,
            over_bytes.len()
        );
        assert_eq!(
            e.level_count, 3,
            "(g) after F4 the formerly-over tuple wraps at level 3"
        );
        assert!(
            over_bound >= over_bytes.len(),
            "(g) the bound covers its file"
        );
        // (h)
        let (bytes, under) = read("D3_UNDER");
        let (honest, chain) = build(&under, false);
        let bound = bound_of(&chain.last);
        println!(
            "D3T under level_count {} file {} B bound {bound} B",
            honest.level_count,
            bytes.len()
        );
        assert_eq!(
            honest.level_count, 3,
            "(h) a tuple under the line wraps at level 3"
        );
        assert!(bound >= bytes.len(), "(h) the bound covers the file");
        let honest_bytes = honest.to_bytes();
        let v = FixedVerifier::load(&honest_bytes, &elf, &format, c).expect("honest load");
        v.verify_file(&bytes)
            .expect("the depth-3 file against its entry");
        // (j)
        let (flipped, _) = build(&under, true);
        println!("D3T flipped level_count {}", flipped.level_count);
        assert_eq!(
            flipped.level_count, 4,
            "(j) the flipped guard wraps at level 4"
        );
        let flipped_bytes = flipped.to_bytes();
        let loaded = FixedVerifier::load(&flipped_bytes, &elf, &format, c).map(|_| ());
        println!("D3T flipped entry, honest load: {loaded:?}");
        assert!(
            loaded.as_ref().is_err_and(|e| e.contains("KEY MISMATCH")),
            "(j) {loaded:?}"
        );
        // (k)
        FLIP.with(|f| f.set(true));
        let v4 = FixedVerifier::load(&flipped_bytes, &elf, &format, c);
        FLIP.with(|f| f.set(false));
        let v4 = v4.expect("the flipped entry loads under the flipped guard");
        let r = v4.verify_file(&bytes);
        println!("D3T depth-3 file against the depth-4 entry: {r:?}");
        assert!(r.is_err(), "(k) a depth-3 file against a depth-4 entry");
    }

    /// Depth-3 guard probe, piece 2 (box CPU; `CENSUS_ELF`, `FIXED_FILES` colon list of
    /// `<block>.fixed.bin`): per file, the key build from its own statement, the body decoded
    /// against the derived last level's shape, then the tight body's bytes by part (exact,
    /// re-encoded) against `tight_bytes_max` (shape only). Asserts exact == body length and
    /// bound >= exact.
    #[test]
    #[ignore = "needs CENSUS_ELF + FIXED_FILES; box CPU"]
    fn d3guard_bound_census() {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::levels::FIXED_FILE_LINE;
        use crate::lfm::levels_file::FIXED_STATEMENT_CAP;
        use math::field::element::FieldElement;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = BlockFormat::DEFAULT;
        let c = ProofCompression::Four;
        let mut fails = Vec::new();
        for path in std::env::var("FIXED_FILES")
            .expect("FIXED_FILES")
            .split(':')
        {
            let name = std::path::Path::new(path)
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".fixed.bin"))
                .expect("<block>.fixed.bin")
                .to_string();
            let bytes = std::fs::read(path).expect("fixed file");
            let (compression, file) =
                crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(c))
                    .expect("a version-6 file");
            let t = std::time::Instant::now();
            let (entry, chain) = match crate::lfm::route2_key_build::build_entry(
                &elf,
                &format,
                &file.statement,
                c,
                0,
                b"d3guard",
            ) {
                Ok(x) => x,
                Err(e) => {
                    println!("D3G {name} BUILD-ERR {e}");
                    fails.push(format!("{name} build {e}"));
                    continue;
                }
            };
            let build_s = t.elapsed().as_secs_f64();
            let shape = crate::lfm::wire::TightShape::of(&chain.last).expect("shape");
            let pages = genesis_pages(&entry.frame.pages);
            let genesis = genesis_configs(&pages);
            let facts = crate::lfm::route2_admit::kind_facts(&entry.kinds);
            let v = FixedVerifier {
                keyed: false,
                artifacts: chain.last,
                shape,
                format,
                tag: crate::block_whir::block_format_tag(&format),
                pages,
                genesis,
                facts,
                words: crate::lfm::whir_block::FixedWordsShape::of_fixed_leaf()
                    .with_profile(entry.profile),
                entry,
            };
            let body = crate::lfm::last_level::fixed_file_body(&file.last_level, compression)
                .expect("body");
            let st = file.statement.view();
            let a = v.fixed_route(st).expect("fixed route");
            let (words, state) = crate::lfm::whir_block::fixed_public_words_direct(
                st,
                &v.tag,
                &v.entry.elf_digest,
                &a.frame.stacks.config,
                &a.out,
                a.members,
                v.words,
            )
            .expect("words");
            let proof =
                crate::lfm::wire::decode_tight(body, &v.shape, words.clone(), state.clone())
                    .expect("decode");
            let ok = crate::lfm::wlfm::verify_wlfm(&v.artifacts, &proof, &proof.public_words);
            let (again, exact) =
                crate::lfm::wire::encode_tight_parts(&proof, &v.shape, &words, state.clone())
                    .expect("re-encode");
            let bound =
                crate::lfm::wire::tight_bytes_max(&v.shape, state.len(), None).expect("bound");
            let zeros = crate::lfm::wire::known_zero_factors(&v.artifacts).expect("zeros");
            let tight = crate::lfm::wire::tight_bytes_max(&v.shape, state.len(), Some(&zeros))
                .expect("tight bound");
            let (pinned, pinned_trees) = zeros.count();
            if std::env::var("D3G_TREES").is_ok_and(|v| v.split(':').any(|b| b == name)) {
                for (a, descs) in zeros.tree_desc.iter().enumerate() {
                    for (tree, d) in descs.iter().enumerate() {
                        let p = proof.argues[a].bus_outputs[tree].0;
                        println!(
                            "D3T {name} argue {a} tree {tree} bus_p_zero {} | {d}",
                            p == FieldElement::<crate::tables::types::GoldilocksExtension>::zero()
                        );
                    }
                }
            }
            // (c) the preprocessed factor values the verifier recomputes: their wire bytes now
            // (exact) and the vectors' bytes without them, and the tightened bound without them.
            {
                let zero = FieldElement::<crate::tables::types::GoldilocksExtension>::zero();
                let (mut count, mut now, mut without, mut bound_now, mut bound_without) =
                    (0usize, 0usize, 0usize, 0usize, 0usize);
                for (a, argue) in proof.argues.iter().enumerate() {
                    for (j, values) in argue.factor_values.iter().enumerate() {
                        let held = &zeros.held[a][j];
                        let pinned = &zeros.factors[a][j];
                        let n = values.len();
                        let nz = values.iter().filter(|v| **v != zero).count();
                        let h = held.iter().filter(|&&b| b).count();
                        let rest_nz = values
                            .iter()
                            .zip(held)
                            .filter(|(v, b)| !**b && **v != zero)
                            .count();
                        count += h;
                        now += crate::lfm::wire::factor_vector_bytes(n, nz);
                        without += if n == h {
                            0
                        } else {
                            crate::lfm::wire::factor_vector_bytes(n - h, rest_nz)
                        };
                        let k = pinned.iter().filter(|&&b| b).count();
                        bound_now += crate::lfm::wire::factor_vector_bytes(n, n - k);
                        bound_without += if n == h {
                            0
                        } else {
                            crate::lfm::wire::factor_vector_bytes(n - h, n - h)
                        };
                    }
                }
                println!(
                    "D3P {name} held factor values {count} | factor bytes exact {now} -> {without} (saves {}) | tightened factor bound {bound_now} -> {bound_without} (saves {}) | file {} -> {}",
                    now - without,
                    bound_now - bound_without,
                    bytes.len(),
                    bytes.len() - (now - without),
                );
            }
            // Every pinned value is zero in the accepted proof, and one set to one is refused.
            let mut violated = 0;
            let mut first = None;
            for (a, argue) in proof.argues.iter().enumerate() {
                for (tree, &z) in zeros.trees[a].iter().enumerate() {
                    if z {
                        violated += usize::from(
                            argue.bus_outputs[tree].0
                                != FieldElement::<crate::tables::types::GoldilocksExtension>::zero(
                                ),
                        );
                    }
                }
            }
            for (a, (argue, z)) in proof.argues.iter().zip(&zeros.factors).enumerate() {
                for (j, (values, m)) in argue.factor_values.iter().zip(z).enumerate() {
                    for (i, (x, &b)) in values.iter().zip(m).enumerate() {
                        if b {
                            violated += usize::from(*x != FieldElement::<crate::tables::types::GoldilocksExtension>::zero());
                            first.get_or_insert((a, j, i));
                        }
                    }
                }
            }
            let tamper = first.map(|(a, j, i)| {
                let mut bad = proof.clone();
                bad.argues[a].factor_values[j][i] =
                    FieldElement::<crate::tables::types::GoldilocksExtension>::one();
                crate::lfm::wlfm::verify_wlfm(&v.artifacts, &bad, &bad.public_words).is_err()
            });
            println!(
                "D3G {name} PINNED {pinned} zero factor values, {pinned_trees} zero-numerator trees; nonzero in the proof {violated}; one set to 1 refused {tamper:?}"
            );
            if violated != 0 || tamper != Some(true) {
                fails.push(format!(
                    "{name}: pinned zeros {violated} violated, tamper {tamper:?}"
                ));
            }
            let frame = bytes.len()
                - body.len()
                - crate::lfm::levels_file::statement_bytes(&file.statement)
                    .expect("statement")
                    .len();
            println!(
                "D3G {name} TIGHT bound {} slack {} factors bound {} exact {} gkr bound {} exact {} bus bound {} exact {} | file {} vs line {FIXED_FILE_LINE}: {}",
                tight.total(),
                tight.total() as i64 - exact.total() as i64,
                tight.factors,
                exact.factors,
                tight.gkr_sparse,
                exact.gkr_sparse,
                tight.bus_sparse,
                exact.bus_sparse,
                frame + FIXED_STATEMENT_CAP + tight.total(),
                if frame + FIXED_STATEMENT_CAP + tight.total() <= FIXED_FILE_LINE {
                    "DEPTH3"
                } else {
                    "DEPTH4"
                },
            );
            if tight
                .named()
                .iter()
                .zip(exact.named())
                .any(|((_, b), (_, e))| *b < e)
            {
                fails.push(format!("{name}: the tightened factor bound is under exact"));
            }
            let stmt = crate::lfm::levels_file::statement_bytes(&file.statement)
                .expect("statement")
                .len();
            let frame = bytes.len() - body.len() - stmt;
            println!(
                "D3G {name} FILE {} B body {} B statement {stmt} B frame {frame} B levels {} build {build_s:.1} s verify {:?} roundtrip {}",
                bytes.len(),
                body.len(),
                v.entry.level_count,
                ok.as_ref().map(|_| ()),
                again == body,
            );
            print!(
                "{}",
                crate::lfm::wire::tight_parts_report(&name, &exact, &bound)
            );
            // Where the zeros sit: factor values per (argue, table, source column), GKR halves
            // per (argue, bin, layer, slot), bus outputs per slot.
            {
                let zero = FieldElement::<crate::tables::types::GoldilocksExtension>::zero();
                let airs = v.artifacts.airs();
                let refs = airs.air_refs();
                let shapes = v.artifacts.shapes(&airs);
                for (a, (argue, group)) in proof.argues.iter().zip(v.artifacts.groups()).enumerate()
                {
                    let bus: Vec<usize> = argue
                        .bus_outputs
                        .iter()
                        .flat_map(|&(p, q)| [p, q])
                        .enumerate()
                        .filter(|(_, x)| *x == zero)
                        .map(|(i, _)| i)
                        .collect();
                    if !bus.is_empty() {
                        println!(
                            "D3Z {name} argue {a} bus zero slots {bus:?} of {}",
                            2 * argue.bus_outputs.len()
                        );
                    }
                    for (j, (values, &t)) in argue.factor_values.iter().zip(&group).enumerate() {
                        let (columns, vars) = shapes[t];
                        let layout = crate::multilinear_prove::layout_of(refs[t], columns, vars)
                            .expect("layout");
                        let sources: Vec<_> =
                            layout.kinds().iter().filter_map(|k| k.source()).collect();
                        let zs: Vec<String> = values
                            .iter()
                            .enumerate()
                            .filter(|(_, x)| **x == zero)
                            .map(|(i, _)| format!("{i}:{:?}", sources.get(i)))
                            .collect();
                        if !zs.is_empty() {
                            println!(
                                "D3Z {name} argue {a} factor {j} table {t} air {} rows 2^{vars} width {} zeros {} at {}",
                                refs[t].name(),
                                values.len(),
                                zs.len(),
                                zs.join(" ")
                            );
                        }
                    }
                    for (b, bin) in argue.gkr.iter().enumerate() {
                        for (l, layer) in bin.layers.iter().enumerate() {
                            let zs: Vec<String> = layer
                                .halves
                                .iter()
                                .enumerate()
                                .flat_map(|(h, x)| {
                                    [
                                        ("plo", x.p_lo),
                                        ("phi", x.p_hi),
                                        ("qlo", x.q_lo),
                                        ("qhi", x.q_hi),
                                    ]
                                    .into_iter()
                                    .filter(|(_, y)| *y == zero)
                                    .map(move |(n, _)| format!("{h}.{n}"))
                                })
                                .collect();
                            if !zs.is_empty() {
                                println!(
                                    "D3Z {name} argue {a} bin {b} layer {l} halves {} zeros {} at {}",
                                    layer.halves.len(),
                                    zs.len(),
                                    zs.join(" ")
                                );
                            }
                        }
                    }
                }
            }
            println!(
                "D3G {name} BOUNDFILE frame {frame} + cap {FIXED_STATEMENT_CAP} + bound {} = {} vs line {FIXED_FILE_LINE}: {} | actual {} margin {}",
                bound.total(),
                frame + FIXED_STATEMENT_CAP + bound.total(),
                if frame + FIXED_STATEMENT_CAP + bound.total() <= FIXED_FILE_LINE {
                    "DEPTH3"
                } else {
                    "DEPTH4"
                },
                bytes.len(),
                FIXED_FILE_LINE as i64 - bytes.len() as i64,
            );
            if exact.total() != body.len() || again != body {
                fails.push(format!(
                    "{name}: exact {} != body {}",
                    exact.total(),
                    body.len()
                ));
            }
            if bound.total() < exact.total()
                || exact
                    .named()
                    .iter()
                    .zip(bound.named())
                    .any(|((_, e), (_, b))| b < *e)
            {
                fails.push(format!("{name}: a part's bound under its exact bytes"));
            }
        }
        assert!(fails.is_empty(), "{fails:#?}");
    }

    /// The box probes (CPU; `CENSUS_ELF`, `FIXED_DIR` with `<block>.fixed.bin` and
    /// `<block>.entry`, `PROBE_BLOCKS` colon list, `SWAP_FILES` colon list of other fixed files
    /// of the first block's tuple, verified against the FIRST block's entry: must accept), `PROBE_OUT` where the file
    /// probes are written for the cuda-less cli): per block, the honest file accepted; the words'
    /// first id limb changed, the descriptor words zeroed, one output byte changed, DECODE's
    /// stated height one less and one more: each refused by name, no panic.
    #[test]
    #[ignore = "needs CENSUS_ELF, FIXED_DIR, PROBE_BLOCKS, PROBE_OUT; box CPU"]
    fn lane34_fixed_verify_probes() {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::levels_file::BlockLevelsFile;
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
        let dir = std::path::PathBuf::from(env("FIXED_DIR"));
        let out = std::path::PathBuf::from(env("PROBE_OUT"));
        let format = BlockFormat::DEFAULT;
        let c = ProofCompression::Four;
        let mut fails = Vec::new();
        let mut first: Option<FixedVerifier> = None;
        for block in env("PROBE_BLOCKS").split(':') {
            let file = std::fs::read(dir.join(format!("{block}.fixed.bin"))).expect("file");
            let entry = std::fs::read(dir.join(format!("{block}.entry"))).expect("entry");
            let t = std::time::Instant::now();
            let v = FixedVerifier::load(&entry, &elf, &format, c).expect("load");
            println!("R2PROBE {block} load {:.2} s", t.elapsed().as_secs_f64());
            let honest = v.verify_file(&file);
            println!("R2PROBE {block} honest {honest:?}");
            if honest.is_err() {
                fails.push(format!("{block} honest {honest:?}"));
            }
            for m in [WordsMutation::IdLimb, WordsMutation::ZeroDescriptor] {
                WORDS_MUTATION_FOR_TEST.with(|w| w.set(m));
                let r = v.verify_file(&file);
                WORDS_MUTATION_FOR_TEST.with(|w| w.set(WordsMutation::Honest));
                println!("R2PROBE {block} {m:?} {r:?}");
                if r.is_ok() || r.as_ref().is_err_and(|e| e.contains("panicked")) {
                    fails.push(format!("{block} {m:?} {r:?}"));
                }
            }
            let (_, parsed) = BlockLevelsFile::from_fixed_published(&file, Some(c)).expect("parse");
            let kf = crate::block_whir::keyed_frame(
                parsed.statement.view(),
                &v.genesis,
                &format,
                &|k| v.facts.get(k).copied(),
            )
            .expect("the keyed frame");
            let decode = kf.kinds.iter().position(|k| k == "DECODE").expect("DECODE");
            let mut probes: Vec<(&str, BlockLevelsFile, &str)> = Vec::new();
            let mut output = BlockLevelsFile {
                statement: parsed.statement.clone(),
                last_level: parsed.last_level.clone(),
            };
            output.statement.public_output[0] ^= 1;
            probes.push(("output", output, "the last proof does not verify"));
            for (name, delta) in [("decode-minus", -1i16), ("decode-plus", 1)] {
                let mut p = BlockLevelsFile {
                    statement: parsed.statement.clone(),
                    last_level: parsed.last_level.clone(),
                };
                p.statement.table_num_vars[decode] =
                    (i16::from(p.statement.table_num_vars[decode]) + delta) as u8;
                probes.push((name, p, "DECODE HEIGHT"));
            }
            for (name, p, want) in probes {
                let bytes = p.to_fixed_published_bytes(c).expect("bytes");
                std::fs::write(out.join(format!("{block}.probe-{name}.bin")), &bytes)
                    .expect("write");
                let r = v.verify_file(&bytes);
                println!("R2PROBE {block} {name} {r:?}");
                if !r
                    .as_ref()
                    .is_err_and(|e| e.contains(want) && !e.contains("panicked"))
                {
                    fails.push(format!("{block} {name}: want {want}, got {r:?}"));
                }
            }
            first.get_or_insert(v);
        }
        // The same-tuple swap (the lead's ruling, option (a)): another statement of the first
        // block's tuple verifies under the first block's entry: one key per tuple. Must accept.
        if let (Some(v), Ok(swaps)) = (&first, std::env::var("SWAP_FILES")) {
            for path in swaps.split(':').filter(|p| !p.is_empty()) {
                let bytes = std::fs::read(path).expect("swap file");
                let r = v.verify_file(&bytes);
                println!("R2PROBE swap {path} against the first entry: {r:?}");
                if r.is_err() {
                    fails.push(format!("swap {path}: {r:?}"));
                }
            }
        }
        assert!(fails.is_empty(), "{fails:#?}");
    }
}

/// c5w3's acceptance test (built in the 160-bit suite, where the module above is not).
#[cfg(all(test, feature = "security-160"))]
mod c5w3_tests {
    use super::*;

    /// ★ c5w3 (review R-160-C5W3-LEDGER acceptance; box CPU): a c5w3 file verifies under its own
    /// entry only; a c5 file under its own; each is refused under the other's entry, and the c5w3
    /// file is refused with its outer header's compression changed and, separately, with its inner
    /// final's. Both entries are built here by the key builder (which recomputes the selection).
    /// Env: `C5W3_ELF`, `C5W3_FILE` (a c5w3 fixed file), `C5_FILE` (a c5 fixed file).
    #[test]
    #[ignore = "box CPU: needs C5W3_ELF, C5W3_FILE, C5_FILE"]
    fn a_c5w3_file_verifies_under_its_entry_only_and_with_both_its_headers() {
        use crate::lfm::last_level::ProofCompression;
        let read = |k: &str| std::fs::read(std::env::var(k).expect(k)).expect(k);
        let (elf, wfile, cfile) = (read("C5W3_ELF"), read("C5W3_FILE"), read("C5_FILE"));
        let (wkey, wl) = build_fixed_key_entry(&elf, &wfile, None, 0).expect("the c5w3 entry");
        let (ckey, cl) = build_fixed_key_entry(&elf, &cfile, None, 0).expect("the c5 entry");
        println!("C5W3ACC {wl}\nC5W3ACC {cl}");
        assert_eq!(
            fixed_entry_compression(&wkey),
            Ok(ProofCompression::FiveWide)
        );
        assert_eq!(fixed_entry_compression(&ckey), Ok(ProofCompression::Five));
        let wk = LoadedFixedKey::load(&wkey, &elf, ProofCompression::FiveWide).expect("load");
        let ck = LoadedFixedKey::load(&ckey, &elf, ProofCompression::Five).expect("load");
        wk.verify(&wfile, None)
            .expect("the c5w3 file under its entry");
        ck.verify(&cfile, None)
            .expect("the c5 file under its entry");
        let e = ck.verify(&wfile, None).expect_err("c5w3 file, c5 entry");
        assert!(e.contains("compression"), "{e}");
        let e = wk.verify(&cfile, None).expect_err("c5 file, c5w3 entry");
        assert!(e.contains("compression"), "{e}");
        // The outer header (LVBLOCK3 magic 8, version 1, then the compression byte).
        assert_eq!(wfile[9], ProofCompression::FiveWide.code());
        let mut outer = wfile.clone();
        outer[9] = ProofCompression::Five.code();
        let e = wk
            .verify(&outer, None)
            .expect_err("the outer header changed");
        assert!(e.contains("compression level 5"), "{e}");
        // The inner final (the LVLF header opening the file's rest: magic 4, version, compression).
        let (_, parsed) =
            crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&wfile, None)
                .expect("parse");
        let at = wfile.len() - parsed.last_level.len() + 5;
        assert_eq!(
            wfile[at],
            ProofCompression::FiveWide.code(),
            "the inner byte"
        );
        let mut inner = wfile.clone();
        inner[at] = ProofCompression::Five.code();
        let e = wk
            .verify(&inner, None)
            .expect_err("the inner final changed");
        assert!(e.contains("LVLF compression level 5"), "{e}");
        // Both changed (a consistent c5 claim): refused under the c5w3 entry, and the key builder
        // refuses to enroll it (its chain selects c5w3).
        let mut both = inner.clone();
        both[9] = ProofCompression::Five.code();
        assert!(wk.verify(&both, None).is_err(), "both headers changed");
        let e = build_fixed_key_entry(&elf, &both, None, 0).expect_err("enroll a c5 claim");
        assert!(e.contains("c5w3"), "{e}");
    }
}

#[cfg(test)]
mod resident_tests {
    use super::*;

    /// ★ fk-integ refusal lane: the resident catalog's load refuses an entry that is not a
    /// committed entry of this release, ELF and format BEFORE the keyed load: an evaluated entry,
    /// an entry stamped by another release, an entry of another ELF and one of other proof options
    /// are each refused by name; the same entry with every one of those right passes them and is
    /// refused only later, inside the keyed load (its ELF facts: the test ELF does not parse).
    /// Mutation (scratch, reverted): the release-stamp compare removed from
    /// `load_resident_committed` sends the other release's entry to the derived load, which
    /// refuses it by another name.
    #[test]
    fn resident_load_refuses_a_foreign_entry_before_the_keyed_load() {
        use crate::lfm::route2_key::{LastShape, chain_code, chain_env_words};
        use crate::lfm::route2_key_build::options_text;
        assert!(chain_env_words().is_empty(), "{:?}", chain_env_words());
        let format = BlockFormat::DEFAULT;
        let elf: &[u8] = b"bytes no derivation can decode";
        let mut e = crate::lfm::route2_key::tests::entry();
        e.options = options_text(&format);
        e.elf_digest = crate::statement::elf_digest(elf);
        e.chain_code = chain_code();
        let release = "requires the current release";
        let load = |e: &crate::lfm::route2_key::FixedKeyEntry, elf: &[u8]| {
            LoadedFixedKey::load_test_resident_committed(e.to_bytes(), elf)
                .err()
                .expect("refused")
        };
        let err = load(&e, elf);
        assert!(err.contains(release), "an evaluated entry: {err}");
        e.last_shape = Some(LastShape {
            lfm_chunks: vec![vec![1 << 20], vec![1 << 16]],
            b3l: Default::default(),
            rounds: Some(3),
        });
        let mut other = e.clone();
        other.chain_code[0] ^= 1;
        let err = load(&other, elf);
        assert!(err.contains(release), "another release: {err}");
        let err = load(&e, b"another ELF");
        assert!(
            err.contains("the entry's ELF is not the verifier's"),
            "{err}"
        );
        let mut other = e.clone();
        other.options = b"other options".to_vec();
        let err = load(&other, elf);
        assert!(err.contains("proof options"), "{err}");
        let err = load(&e, elf);
        assert!(
            !err.contains(release) && !err.contains("is not the verifier's"),
            "past the cheap refusals: {err}"
        );
    }
}
