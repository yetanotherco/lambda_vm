//! Settings shared by block proving entry points and the levels harnesses.

use multilinear::whir_chain::{ArgueFormat, GkrLadder, GkrPack, GroupFold, LeafOrder, Round0Trees};

use super::whir_block::leaf_query_from_env;
use crate::block_whir::{self, BlockFormat, BlockOptions};
use crate::tables::ecdas::EcdasForm;
use crate::tables::fused_memory::MemoryFormat;
use crate::tables::keccak_rnd::KeccakRndForm;
use crate::tables::memw_aligned::MemwAlignedOrder;
use crate::tables::register::RegisterFormat;
use crate::zf_format::WhirBlowup;

/// The production posture the block's measurements run under: the knobs the
/// suite env sets that change behaviour or performance, at its values (ULTRA's
/// and BIG's W3 env). The CLI sets each one the environment leaves unset, and
/// the harness never does: its arms rely on unset meaning the library default.
/// The base hash is not posture: it is the build's (`hash_pin::BLOCK_BASE`, the
/// only base `block_whir::checked_base` admits), and `LAMBDA_VM_WHIR_HASH` is
/// not read on the block path. The measurement-only `LAMBDA_VM_BASE_SPLIT` is not posture, and
/// the allocator's never-purge posture is compiled into the binary. Neither is
/// `LAMBDA_VM_MAX_ROWS_LOG2`: the block cuts every chunked table at 2^21 rows
/// ([`BlockOptions::production`]), a height its verifier bounds, and the word
/// is read only by the epoch pipeline and the monolithic prove.
/// `LFM_PRECOMPUTED_TREE_CACHE_CAP`'s posture follows the host target
/// ([`posture_tree_cache_cap`]): the table's 64 from a 64 GiB target up, 16
/// below it.
pub const POSTURE: &[(&str, &str)] = &[
    ("TABLE_PARALLELISM", "4"),
    ("LFM_WHIR_RETENTION", "1"),
    ("LFM_PRECOMPUTED_TREE_CACHE_CAP", "64"),
    ("LFM_EXEC_PARALLEL", "1"),
    ("LAMBDA_VM_GRIND_SCAN_FACTOR", "8"),
    ("LAMBDA_VM_GRIND_GRID", "1024"),
];

/// The precomputed-tree cache's knob, whose posture follows the host target.
pub const POSTURE_TREE_CACHE_KNOB: &str = "LFM_PRECOMPUTED_TREE_CACHE_CAP";

/// The host target (GiB, [`block_whir::memory_target_bytes`]) from which the
/// posture keeps [`POSTURE`]'s 64 precomputed-tree cache entries.
pub const POSTURE_TREE_CACHE_FULL_TARGET_GIB: u64 = 64;

/// `LFM_PRECOMPUTED_TREE_CACHE_CAP`'s posture for a host `target` in bytes:
/// 64 entries (≈ 100 MiB each, ≈ 6.2 GiB once full) from a
/// [`POSTURE_TREE_CACHE_FULL_TARGET_GIB`] target up, 16 below it, where the
/// ≈ 4.7 GiB they free count for more than the hits they lose. A miss only
/// rebuilds the tree: the cache's key is the root, so nothing a proof commits
/// to moves (#1013's rule, 49c4bb512).
pub fn posture_tree_cache_cap(target: u64) -> &'static str {
    if target >= POSTURE_TREE_CACHE_FULL_TARGET_GIB << 30 {
        "64"
    } else {
        "16"
    }
}

/// The `BLOCK BASE:` line: the base hash and 4-ary cap the format names, the
/// block path's only source for its hash (`LAMBDA_VM_WHIR_HASH` is not read
/// there, D-WHIR-P1 S7).
pub fn base_line(base: &stark::proof::options::BaseFormat) -> String {
    format!(
        "BLOCK BASE: {:?} · 4-ary cap {:?} · the format's ({} is not read on the block path)",
        base.hash,
        base.arity4_cap,
        crate::whir_hash_knob::ENV
    )
}

/// The block base format and prover options selected by the environment.
#[derive(Clone, Debug)]
pub struct BlockSettings {
    pub format: BlockFormat,
    pub options: BlockOptions,
}

/// A count knob: unset is `None`; anything but a count is an error.
fn count_knob(name: &str) -> Result<Option<usize>, String> {
    match std::env::var(name) {
        Err(_) => Ok(None),
        Ok(v) => v
            .trim()
            .parse()
            .map(Some)
            .map_err(|_| format!("{name} is a count, got `{v}`")),
    }
}

/// `LAMBDA_VM_WHIR_GROUP`'s reading: unset or `indexed` is one chain per run
/// of up to four stacked polynomials ([`GroupFold::Indexed`], production);
/// `per-poly` one chain per polynomial ([`GroupFold::PerPoly`]); anything else
/// an error. A format choice: the block's verifier must be given the same one.
pub fn group_setting(value: Option<&str>) -> Result<GroupFold, String> {
    match value.map(str::trim) {
        None | Some("indexed") => Ok(GroupFold::Indexed),
        Some("per-poly") => Ok(GroupFold::PerPoly),
        Some(other) => Err(format!("LAMBDA_VM_WHIR_GROUP={other}: per-poly or indexed")),
    }
}

/// The CLI's `--blowup` reading: unset or `2` is the production WHIR base code
/// ([`WhirBlowup::Two`]), `4` is the legacy blowup ([`WhirBlowup::Four`]);
/// anything else an error. A format choice: the block's verifier must be given
/// the same one, and the proof file does not carry it.
pub fn blowup_setting(value: Option<&str>) -> Result<WhirBlowup, String> {
    match value.map(str::trim) {
        None | Some("2") => Ok(WhirBlowup::Two),
        Some("4") => Ok(WhirBlowup::Four),
        Some(word) => Err(format!("--blowup {word}: 4 or 2")),
    }
}

/// The CLI's `--leaves` reading: unset or `coset` is the production round-0
/// leaf order ([`LeafOrder::Coset`]), `natural` the
/// codeword's own order ([`LeafOrder::Natural`]); anything else an error. A
/// format choice: the block's verifier must be given the same one, and the
/// proof file does not carry it.
pub fn leaves_setting(value: Option<&str>) -> Result<LeafOrder, String> {
    match value.map(str::trim) {
        None | Some("coset") => Ok(LeafOrder::Coset),
        Some("natural") => Ok(LeafOrder::Natural),
        Some(word) => Err(format!("--leaves {word}: natural or coset")),
    }
}

/// The CLI's `--trees` reading: how many round-0 trees a block group's chain
/// commits, `each` (one a stacked polynomial) or `one` (one a run); unset is
/// the format's default ([`crate::zf_format::ZfFormat::DEFAULT`]); anything
/// else an error. A format choice: the block's verifier must be given the same
/// one, and the proof file does not carry it.
pub fn trees_setting(value: Option<&str>) -> Result<Round0Trees, String> {
    match value.map(str::trim) {
        None => Ok(crate::zf_format::ZfFormat::DEFAULT.whir_trees),
        Some("each") => Ok(Round0Trees::Each),
        Some("one") => Ok(Round0Trees::One),
        Some(word) => Err(format!("--trees {word}: each or one")),
    }
}

/// `BLOCK_WHIR_ARGUE_PACK`'s reading: unset is the production packing
/// ([`GkrPack::PRODUCTION`]); `off` is one GKR tree a table ([`GkrPack::Off`]);
/// a count `τ` in `0..=40` cuts a table into equal chunks where that saves
/// input cells, each extra tree priced at `2^τ` ([`GkrPack::Chunks`]). A format
/// value: the prover and the verifier of one proof take the same one.
pub fn pack_setting(knob: Option<&str>) -> Result<GkrPack, String> {
    match knob.map(str::trim) {
        None => Ok(GkrPack::PRODUCTION),
        Some("off") => Ok(GkrPack::Off),
        Some(v) => v
            .parse::<u8>()
            .ok()
            .filter(|tau| *tau <= 40)
            .map(|tree_log_cells| GkrPack::Chunks { tree_log_cells })
            .ok_or_else(|| format!("BLOCK_WHIR_ARGUE_PACK={v}: off or a count in 0..=40")),
    }
}

/// `BLOCK_WHIR_KECCAK_RND`'s reading: unset is the pinned preset's form
/// ([`BlockFormat::pinned`], [`KeccakRndForm::Lean`]), used by the harness; `lean` names it and `full` names the variant
/// with every byte check ([`KeccakRndForm::Full`]). A format value: the prover
/// and the verifier of one proof take the same one.
pub fn keccak_rnd_setting(knob: Option<&str>) -> Result<KeccakRndForm, String> {
    match knob.map(str::trim) {
        None => Ok(BlockFormat::pinned().keccak_rnd),
        Some("full") => Ok(KeccakRndForm::Full),
        Some("lean") => Ok(KeccakRndForm::Lean),
        Some(v) => Err(format!("BLOCK_WHIR_KECCAK_RND={v}: full or lean")),
    }
}

/// `BLOCK_WHIR_MEMW_A`'s reading: unset is the pinned preset's form
/// ([`BlockFormat::pinned`]), used by the harness; `limbs` names the step's two 16-bit limbs in the row
/// ([`MemwAlignedOrder::Limbs`]) and `lt` one LT lookup a row
/// ([`MemwAlignedOrder::Lt`]). A format value: the prover and the verifier of
/// one proof take the same one.
pub fn memw_aligned_setting(knob: Option<&str>) -> Result<MemwAlignedOrder, String> {
    match knob.map(str::trim) {
        None => Ok(BlockFormat::pinned().memw_aligned),
        Some("limbs") => Ok(MemwAlignedOrder::Limbs),
        Some("lt") => Ok(MemwAlignedOrder::Lt),
        Some(v) => Err(format!("BLOCK_WHIR_MEMW_A={v}: limbs or lt")),
    }
}

/// `BLOCK_WHIR_ECDAS`'s reading: unset is the pinned preset's form
/// ([`BlockFormat::pinned`]), used by the harness; `halves` names the relations at 16-bit limb positions
/// ([`EcdasForm::Halves`]) and `bytes` today's byte positions
/// ([`EcdasForm::Bytes`]). A format value: the prover and the verifier of one
/// proof take the same one.
pub fn ecdas_setting(knob: Option<&str>) -> Result<EcdasForm, String> {
    match knob.map(str::trim) {
        None => Ok(BlockFormat::pinned().ecdas),
        Some("halves") => Ok(EcdasForm::Halves),
        Some("bytes") => Ok(EcdasForm::Bytes),
        Some(v) => Err(format!("BLOCK_WHIR_ECDAS={v}: halves or bytes")),
    }
}

/// `BLOCK_WHIR_REGISTERS`'s reading: unset is the pinned preset's format
/// ([`BlockFormat::pinned`], the registers checked in the CPU row);
/// `tokens32` names the format before it, word tokens through MEMW_R (the
/// rollback), and `in-row` the pinned one ([`RegisterFormat`]). A format
/// value: the prover and the verifier of one proof take the same one.
pub fn registers_setting(knob: Option<&str>) -> Result<RegisterFormat, String> {
    match knob.map(str::trim) {
        None => Ok(BlockFormat::pinned().registers),
        Some("tokens32") => Ok(RegisterFormat::Tokens32),
        Some("in-row") => Ok(RegisterFormat::InRow),
        Some(v) => Err(format!("BLOCK_WHIR_REGISTERS={v}: tokens32 or in-row")),
    }
}

/// `BLOCK_WHIR_MEMORY`'s reading. Unset, a base-only process (`base_only`:
/// `prove-block-base`) takes the production format's
/// ([`BlockFormat::production`]: an aligned CPU load or store checked in one
/// row with its memory tokens, [`MemoryFormat::Fused`]), and any other process
/// the pinned preset's ([`BlockFormat::pinned`], the loads and stores split).
/// `split`, `fused` and `words` (RAM checked by aligned
/// 8-byte words) name each, in either process. A format value: the prover and
/// the verifier of one proof take the same one.
pub fn memory_setting(knob: Option<&str>, base_only: bool) -> Result<MemoryFormat, String> {
    match knob.map(str::trim) {
        None if base_only => Ok(BlockFormat::production().memory),
        None => Ok(BlockFormat::pinned().memory),
        Some("split") => Ok(MemoryFormat::Split),
        Some("fused") => Ok(MemoryFormat::Fused),
        Some("words") => Ok(MemoryFormat::Words),
        Some(v) => Err(format!("BLOCK_WHIR_MEMORY={v}: split, fused or words")),
    }
}

/// `BLOCK_WHIR_ARGUE`'s reading against the `production` argue: unset, the
/// production argue; `batched` (at `cap`, `BLOCK_WHIR_ARGUE_CAP`, when given)
/// with the production argue's GKR ladder, so the BLAKE3 base's ladder knob
/// (`LAMBDA_VM_B3_BASE_GKR`) reaches it as it reaches the production argue;
/// `per-table`, refused when the production argue steps two layers (the
/// BLAKE3 base's default), which a per-table argue has no ladder to take.
fn argue_setting(
    word: Option<&str>,
    cap: Option<usize>,
    production: ArgueFormat,
) -> Result<ArgueFormat, String> {
    match word.map(str::trim) {
        None => Ok(production),
        Some("batched") => {
            let batched = match cap {
                Some(cap) => ArgueFormat::batched(
                    u8::try_from(cap)
                        .map_err(|_| format!("BLOCK_WHIR_ARGUE_CAP={cap}: a cap below 2^256"))?,
                ),
                None => ArgueFormat::BATCHED,
            };
            Ok(batched.with_ladder(production.ladder()))
        }
        Some("per-table") if production.ladder() != GkrLadder::Single => Err(
            "BLOCK_WHIR_ARGUE=per-table has no GKR ladder to step two layers at a time \
             (LAMBDA_VM_B3_BASE_GKR=single gives the BLAKE3 base one layer a step)"
                .to_string(),
        ),
        Some("per-table") => Ok(ArgueFormat::PerTable),
        Some(other) => Err(format!("BLOCK_WHIR_ARGUE={other}: per-table or batched")),
    }
}

/// `BLOCK_WHIR_PAGE_RUN`'s reading: unset is the pinned preset's
/// ([`BlockFormat::pinned`], 4: runs of 16 pages; `0` rolls back to one PAGE_W
/// table a page); a count `k` in
/// `0..=`[`MAX_PAGE_RUN_LOG2`](crate::tables::page_w::MAX_PAGE_RUN_LOG2) cuts
/// each run of zero or private-input pages into blocks of up to `2^k` pages
/// ([`BlockFormat::page_run_log2`]), under the word memory format alone. A
/// format value: the prover and the verifier of one proof take the same one.
pub fn page_run_setting(knob: Option<&str>) -> Result<u8, String> {
    use crate::tables::page_w::MAX_PAGE_RUN_LOG2;
    match knob.map(str::trim) {
        None => Ok(BlockFormat::pinned().page_run_log2),
        Some(v) => v
            .parse::<u8>()
            .ok()
            .filter(|k| *k <= MAX_PAGE_RUN_LOG2)
            .ok_or_else(|| format!("BLOCK_WHIR_PAGE_RUN={v}: a count in 0..={MAX_PAGE_RUN_LOG2}")),
    }
}

/// `argue` with its trees laid out per `pack`: only the batched argue has
/// trees to pack.
fn with_pack(argue: ArgueFormat, pack: GkrPack) -> Result<ArgueFormat, String> {
    match (argue, pack) {
        (ArgueFormat::PerTable, GkrPack::Off) => Ok(argue),
        (
            ArgueFormat::Batched {
                bin_log_cells,
                ladder,
                ..
            },
            pack,
        ) => Ok(ArgueFormat::Batched {
            bin_log_cells,
            pack,
            ladder,
        }),
        (ArgueFormat::PerTable, _) => {
            Err("BLOCK_WHIR_ARGUE_PACK packs the batched argue's trees: not per-table".to_string())
        }
    }
}

impl BlockSettings {
    /// Every knob from the environment, under the names and defaults the
    /// harness always read. A value a knob cannot take is an error (the
    /// `BLOCK_WHIR_*` readers of [`crate::block_whir`] keep their own refusals).
    pub fn from_env() -> Result<Self, String> {
        Self::from_env_with_defaults(BlockFormat::production(), false)
    }

    /// Read the standalone BLAKE3 base's format settings.
    pub fn from_env_for_base() -> Result<Self, String> {
        Self::from_env_with_defaults(BlockFormat::base_production(), false)
    }

    /// The levels harness reads the same knobs. Its BLAKE3 path defaults to
    /// word memory.
    pub fn from_env_for_levels() -> Result<Self, String> {
        Self::from_env_with_defaults(BlockFormat::base_production(), true)
    }

    fn from_env_with_defaults(
        mut production: BlockFormat,
        blake3_levels: bool,
    ) -> Result<Self, String> {
        let leaf_query = leaf_query_from_env()?;
        let argue_word = std::env::var("BLOCK_WHIR_ARGUE").ok();
        let cap = if argue_word.as_deref().map(str::trim) == Some("batched") {
            count_knob("BLOCK_WHIR_ARGUE_CAP")?
        } else {
            None
        };
        let argue = argue_setting(argue_word.as_deref(), cap, production.argue)?;
        // Unset, the argue keeps its own packing (the production one when
        // batched); set, the knob's packing replaces it.
        let argue = match std::env::var("BLOCK_WHIR_ARGUE_PACK") {
            Ok(word) => with_pack(argue, pack_setting(Some(&word))?)?,
            Err(_) => argue,
        };
        production.group = group_setting(std::env::var("LAMBDA_VM_WHIR_GROUP").ok().as_deref())?;
        // KECCAK_RND's form: the knob's, else the production format's — the
        // pinned preset's (lean), and on the BLAKE3 base its byte lookups
        // argued per group (`LAMBDA_VM_B3_BASE_LOCAL`, on unless `off`),
        // which takes no other form beside it.
        let keccak_rnd = match std::env::var("BLOCK_WHIR_KECCAK_RND").ok() {
            None => production.keccak_rnd,
            Some(word) if production.local_lookups() => {
                return Err(format!(
                    "BLOCK_WHIR_KECCAK_RND={word} beside local lookups (the BLAKE3 base's \
                     default): local lookups fix KECCAK_RND's form; set {}=off for another",
                    crate::block_whir::B3_BASE_LOCAL_ENV
                ));
            }
            Some(word) => keccak_rnd_setting(Some(&word))?,
        };
        let format = BlockFormat {
            argue,
            leaf_query,
            keccak_rnd,
            memw_aligned: memw_aligned_setting(std::env::var("BLOCK_WHIR_MEMW_A").ok().as_deref())?,
            ecdas: ecdas_setting(std::env::var("BLOCK_WHIR_ECDAS").ok().as_deref())?,
            registers: registers_setting(std::env::var("BLOCK_WHIR_REGISTERS").ok().as_deref())?,
            memory: memory_setting(
                std::env::var("BLOCK_WHIR_MEMORY")
                    .ok()
                    .as_deref()
                    .or(blake3_levels.then_some("words")),
                crate::base_only::declared(),
            )?,
            page_run_log2: page_run_setting(std::env::var("BLOCK_WHIR_PAGE_RUN").ok().as_deref())?,
            ..production
        };
        eprintln!(
            "★ BLOCK KECCAK_RND: {} (BLOCK_WHIR_KECCAK_RND; lean drops the 20 byte checks its D \
             lookups imply)",
            match format.keccak_rnd {
                KeccakRndForm::Full => "full",
                KeccakRndForm::Lean => "lean",
                KeccakRndForm::LeanLocal => "lean, local",
            }
        );
        eprintln!(
            "★ BLOCK MEMW_A: {} (BLOCK_WHIR_MEMW_A; limbs proves each timestamp step by two 16-bit \
             limbs in the row, lt by one LT lookup a row)",
            match format.memw_aligned {
                MemwAlignedOrder::Limbs => "limbs",
                MemwAlignedOrder::Lt => "lt",
            }
        );
        eprintln!(
            "★ BLOCK ECDAS: {} (BLOCK_WHIR_ECDAS; halves proves each step's relations at 16-bit \
             limb positions, bytes at byte positions)",
            match format.ecdas {
                EcdasForm::Halves => "halves",
                EcdasForm::Bytes => "bytes",
            }
        );
        eprintln!(
            "★ BLOCK REGISTERS: {} (BLOCK_WHIR_REGISTERS; in-row checks a CPU row's register \
             accesses in the row on one 64-bit token each, the residual register table taking the rest)",
            match format.registers {
                RegisterFormat::Tokens32 => "tokens32",
                RegisterFormat::InRow => "in-row",
            }
        );
        eprintln!(
            "★ BLOCK MEMORY: {} (BLOCK_WHIR_MEMORY; fused checks an aligned load or store in one \
             row with its memory tokens)",
            match format.memory {
                MemoryFormat::Split => "split",
                MemoryFormat::Fused => "fused",
                MemoryFormat::Words => "words",
            }
        );
        eprintln!(
            "★ BLOCK PAGE RUN: {} (BLOCK_WHIR_PAGE_RUN; k > 0 cuts each run of zero or \
             private-input pages into blocks of up to 2^k pages, a table each, under the word \
             memory format)",
            format.page_run_log2
        );
        let mut options = BlockOptions::production();
        // `BLOCK_WHIR_LAYOUT_WORKERS=n`: the streamed chunks laid out on n threads
        // (production 6; 0 is the inline layout).
        if let Some(n) = count_knob("BLOCK_WHIR_LAYOUT_WORKERS")? {
            options.layout_workers = n;
        }
        // `BLOCK_WHIR_LAYOUT_AHEAD=k` bounds the chunks unpacked at k + 1;
        // `none` lifts the bound (the reverted version); anything else
        // refuses the prove.
        match std::env::var("BLOCK_WHIR_LAYOUT_AHEAD")
            .as_deref()
            .map(str::trim)
        {
            Ok("none") => options.layout_ahead = None,
            Ok(k) => {
                options.layout_ahead = Some(k.parse().map_err(|_| {
                    format!("BLOCK_WHIR_LAYOUT_AHEAD is a count or `none`, got `{k}`")
                })?);
            }
            Err(_) => {}
        }
        // `BLOCK_WHIR_NARROW=wide|card|host` (production card): how phase A holds
        // each group's columns once committed.
        if let Some(narrow) = block_whir::narrow_from_env() {
            options.narrow = narrow;
        }
        // `BLOCK_WHIR_KECCAK_LOG2=k`, `BLOCK_WHIR_ECSM_LOG2=k`: force a KECCAK or
        // ECSM split (production 2^18 / 2^17).
        block_whir::chunk_cuts_from_env(&mut options);
        // `BLOCK_WHIR_REST_LAYOUT=all|<MiB>` (production 8192) and
        // `BLOCK_WHIR_REST_BUILD=<MiB>` (production 8192): the rest's gate (its
        // waves where it is laid out in waves) and the bytes it builds at once.
        block_whir::rest_layout_from_env(&mut options);
        Ok(Self { format, options })
    }
}

/// This thread at `nice` (Linux; elsewhere nothing). A refusal leaves it as
/// it was: the order of work changes, never its result.
pub(crate) fn lower_this_threads_priority(nice: i32) {
    #[cfg(target_os = "linux")]
    // SAFETY: setpriority on this thread's own id; no memory is touched.
    unsafe {
        let _ = libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, nice);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = nice;
}
