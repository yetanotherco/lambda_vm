//! Settings shared by block proving entry points and the levels harnesses.

#[cfg(test)]
use multilinear::whir_chain::GroupFold;

#[cfg(test)]
use crate::block_whir::{self, BlockFormat, BlockOptions};
#[cfg(test)]
use crate::tables::fused_memory::MemoryFormat;

/// The `BLOCK BASE:` line: the base hash the format names, the block path's
/// only source for its hash.
pub fn base_line(base: &stark::proof::options::BaseFormat) -> String {
    format!("BLOCK BASE: {:?}", base.hash)
}

/// Tests only: a fixture format and the prover options' knobs from the
/// environment (the product's format is [`BlockFormat::DEFAULT`]).
#[cfg(test)]
#[derive(Clone, Debug)]
pub struct BlockSettings {
    pub format: BlockFormat,
    pub options: BlockOptions,
}

/// A count knob: unset is `None`; anything but a count is an error.
#[cfg(test)]
fn count_knob(name: &str) -> Result<Option<usize>, String> {
    math::env_word::number_word(name, math::env_word::read(name).as_deref())
}

#[cfg(test)]
impl BlockSettings {
    /// The production format (its group, memory, registers and the rest
    /// fixed) and the prover options' knobs from the environment. A value a
    /// knob cannot take is an error.
    pub fn from_env() -> Result<Self, String> {
        Self::from_env_with_defaults(BlockFormat::production(), false)
    }

    /// The standalone BLAKE3 base's tunable format, for the base harnesses.
    pub(crate) fn from_env_for_base() -> Result<Self, String> {
        Self::from_env_with_defaults(BlockFormat::base_production(), false)
    }

    /// The levels harness's: the BLAKE3 base's format under word memory.
    pub fn from_env_for_levels() -> Result<Self, String> {
        Self::from_env_with_defaults(BlockFormat::base_production(), true)
    }

    fn from_env_with_defaults(
        production: BlockFormat,
        blake3_levels: bool,
    ) -> Result<Self, String> {
        // The base-only command's memory is the production format's (an
        // aligned CPU load or store checked in one row with its memory
        // tokens); any other process takes the pinned preset's; the BLAKE3
        // levels harness, RAM checked by aligned 8-byte words.
        let memory = if blake3_levels {
            MemoryFormat::Words
        } else if crate::base_only::declared() {
            BlockFormat::production().memory
        } else {
            BlockFormat::pinned().memory
        };
        let format = BlockFormat {
            leaf_query: crate::lfm::whir_chain::LeafQuery::Lean,
            group: GroupFold::Indexed,
            memw_aligned: BlockFormat::pinned().memw_aligned,
            ecdas: BlockFormat::pinned().ecdas,
            registers: BlockFormat::pinned().registers,
            page_run_log2: BlockFormat::pinned().page_run_log2,
            memory,
            ..production
        };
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
