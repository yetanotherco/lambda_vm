//! The table AIR constructors: one `create_*_air` per VM table, the shared
//! `build_air` behind them, and the process-wide prototype cache they serve from.
//!
//! `VmAirs` (`lib.rs`) assembles the block's AIR set from these; the prover and the
//! verifier both build their AIRs here.

use std::collections::HashMap;

use math::field::element::FieldElement;
use stark::constraints::builder::{ConstraintSet, EmptyConstraints};
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, NullBoundaryConstraintBuilder,
};
use stark::proof::options::{ProofFormat, ProofOptions};
use stark::traits::AIR;

use crate::constraints::cpu::CpuConstraints;
use crate::tables::bitwise::{bus_interactions as bitwise_bus_interactions, cols as bitwise_cols};
use crate::tables::blake3::{
    Blake3Constraints, bus_interactions as blake3_bus_interactions, cols as blake3_cols,
};
use crate::tables::branch::{
    BranchConstraints, bus_interactions as branch_bus_interactions, cols as branch_cols,
};
use crate::tables::bytewise::{
    bus_interactions as bytewise_bus_interactions, cols as bytewise_cols,
};
use crate::tables::cpu::{bus_interactions as cpu_bus_interactions, cols as cpu_cols};
use crate::tables::cpu32::{
    Cpu32Constraints, bus_interactions as cpu32_bus_interactions, cols as cpu32_cols,
};
use crate::tables::decode::{bus_interactions as decode_bus_interactions, cols as decode_cols};
use crate::tables::dvrm::{
    DvrmConstraints, bus_interactions as dvrm_bus_interactions, cols as dvrm_cols,
};
use crate::tables::ecdas::{
    EcdasConstraints, bus_interactions as ecdas_bus_interactions, cols as ecdas_cols,
};
use crate::tables::ecrec::{
    EcrecConstraints, bus_interactions as ecrec_bus_interactions, cols as ecrec_cols,
};
use crate::tables::ecsm::{
    EcsmConstraints, bus_interactions as ecsm_bus_interactions, cols as ecsm_cols,
};
use crate::tables::eq::{EqConstraints, bus_interactions as eq_bus_interactions, cols as eq_cols};
use crate::tables::halt::{bus_interactions as halt_bus_interactions, cols as halt_cols};
use crate::tables::hint::{
    HintConstraints, bus_interactions as hint_bus_interactions, cols as hint_cols,
};
use crate::tables::is_wh::{bus_interactions as is_wh_bus_interactions, cols as is_wh_cols};
use crate::tables::keccak::{
    KeccakConstraints, bus_interactions as keccak_bus_interactions, cols as keccak_cols,
};
use crate::tables::keccak_rc::{
    bus_interactions as keccak_rc_bus_interactions, cols as keccak_rc_cols,
};
use crate::tables::keccak_rnd::{KeccakRndConstraints, cols as keccak_rnd_cols};
use crate::tables::load::{
    LoadConstraints, bus_interactions as load_bus_interactions, cols as load_cols,
};
use crate::tables::lt::{LtConstraints, bus_interactions as lt_bus_interactions, cols as lt_cols};
use crate::tables::memw::{
    MemwConstraints, bus_interactions as memw_bus_interactions, cols as memw_cols,
};
use crate::tables::memw_aligned::{MemwAlignedConstraints, cols as memw_aligned_cols};
use crate::tables::memw_register::{
    MemwRegisterConstraints, bus_interactions as memw_register_bus_interactions,
    cols as memw_register_cols,
};
use crate::tables::mul::{
    MulConstraints, bus_interactions as mul_bus_interactions, cols as mul_cols,
};
use crate::tables::page::{bus_interactions as page_bus_interactions, cols as page_cols};
use crate::tables::register::{
    bus_interactions as register_bus_interactions, cols as register_cols,
};
use crate::tables::shift::{
    ShiftConstraints, bus_interactions as shift_bus_interactions, cols as shift_cols,
};
use crate::tables::store::{
    StoreConstraints, bus_interactions as store_bus_interactions, cols as store_cols,
};
use crate::tables::types::{GoldilocksExtension, GoldilocksField};

pub type F = GoldilocksField;
pub type E = GoldilocksExtension;
pub type FE = FieldElement<F>;

/// A boxed VM table AIR. Each table's `AirWithBuses<..., XxxConstraints>` is a
/// distinct concrete type now that the constraint set is a type parameter, so
/// the heterogeneous per-table AIRs are stored behind a trait object.
pub type VmAir = Box<dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>>;

/// The concrete `AirWithBuses` for a table with constraint set `CS`. The
/// `create_*_air` helpers return this so callers can still chain the inherent
/// `.with_name` / `.with_preprocessed` builder methods before boxing into a
/// [`VmAir`].
pub type ConcreteVmAir<CS> = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS>;

/// Build a boxed `AirWithBuses` for a table from its columns, bus interactions,
/// step size, and single-source [`ConstraintSet`]. The framework appends the
/// LogUp constraints from the interactions; `constraint_set` supplies the
/// base-field (table) constraints (or [`EmptyConstraints`] for pure-lookup
/// tables).
/// Process-wide cache of pre-built, pre-captured AIR prototypes, keyed by
/// `(table name, proof options)`. Constructing an [`AirWithBuses`] runs every
/// constraint body through a MetaBuilder, and its first `constraint_program()`
/// runs them again for the IR capture — for the big tables (ECDAS/ECSM/
/// KECCAK_RND, 16-25K IR nodes) that is by far the dominant cost of building
/// an AIR. Continuation epochs rebuild the full table set per epoch and shard
/// tables build one instance per shard, so without this cache the same walks
/// re-run dozens of times per prove. A prototype is built (and captured) once;
/// every later request clones it — the clone copies the derived metadata and
/// the already-captured IR, never re-running the bodies.
///
/// Key correctness: for a given name the constraint set and bus interactions
/// are a pure function of the table module (PAGE embeds its page base in the
/// name), and `ProofOptions` covers everything else `AirWithBuses::new` reads —
/// ALL of it, the proof `format` included: the AIR carries its options, and the
/// prover and verifier read the proof format from `air.options()`, so an AIR
/// served under another format's key is another format's prover and verifier.
/// [`air_proto_key`] destructures `ProofOptions` without `..`, so a field added
/// to it later does not compile until it is keyed here too.
/// The cached prototype is pristine — `with_name` / `with_preprocessed` apply
/// to the caller's clone only.
fn air_prototype_cache()
-> &'static std::sync::Mutex<HashMap<AirProtoKey, Box<dyn std::any::Any + Send + Sync>>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<AirProtoKey, Box<dyn std::any::Any + Send + Sync>>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

type AirProtoKey = (String, u8, usize, u64, u8, u8, ProofFormat);

fn air_proto_key(name: &str, o: &ProofOptions) -> AirProtoKey {
    // ⛔ No `..`: every field of `ProofOptions` is part of the key. The format
    // was once missing (it was added to `ProofOptions` after this key was
    // written), and the first AIR built in a process then fixed the format of
    // every later AIR of that name — a verifier asked for the default format
    // verified a capped proof with capped AIRs and accepted it.
    let ProofOptions {
        blowup_factor,
        fri_number_of_queries,
        coset_offset,
        grinding_factor,
        fri_final_poly_log_degree,
        format,
    } = o;
    (
        name.to_string(),
        *blowup_factor,
        *fri_number_of_queries,
        *coset_offset,
        *grinding_factor,
        *fri_final_poly_log_degree,
        *format,
    )
}

fn build_air<CS: ConstraintSet<F, E> + Clone + Send + Sync + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    proof_options: &ProofOptions,
    step_size: usize,
    constraint_set: CS,
    name: &str,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS> {
    build_air_maybe_cached(
        num_columns,
        interactions,
        proof_options,
        step_size,
        constraint_set,
        name,
        true,
    )
}

/// [`build_air`], bypassing [`air_prototype_cache`] when `cache` is false. For
/// AIRs whose name embeds a value derived from proof-declared heights, so a
/// verifier fed many proofs cannot grow the never-evicted cache with one entry
/// per distinct value.
fn build_air_maybe_cached<CS: ConstraintSet<F, E> + Clone + Send + Sync + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    proof_options: &ProofOptions,
    step_size: usize,
    constraint_set: CS,
    name: &str,
    cache: bool,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS> {
    type Proto<CS> = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS>;
    let key = air_proto_key(name, proof_options);
    // A hit is served only when its interactions are the ones handed in: the
    // key holds the name, not the list, and a name whose list varied (a
    // format value, say) would otherwise serve one list for the other. A
    // mismatch builds this list uncached and leaves the entry as it is.
    let mut cache = cache;
    if cache {
        let entries = air_prototype_cache().lock().unwrap();
        if let Some(proto) = entries
            .get(&key)
            .and_then(|p| p.downcast_ref::<Proto<CS>>())
        {
            if proto.bus_interactions() == interactions.as_slice() {
                return proto.clone();
            }
            cache = false;
        }
    }
    let air = Proto::<CS>::new(
        num_columns,
        AuxiliaryTraceBuildData { interactions },
        proof_options,
        step_size,
        constraint_set,
    )
    .with_name(name);
    // Pre-capture the constraint IR so every clone carries it (the prover's
    // CUDA composition arm forces it per instance otherwise). NOT on the guest:
    // the in-VM verifier reaches `build_air` through `VmAirs::new` and never
    // calls `constraint_program()`.
    #[cfg(not(target_arch = "riscv64"))]
    let _ = air.constraint_program();
    if cache {
        air_prototype_cache()
            .lock()
            .unwrap()
            .insert(key, Box::new(air.clone()));
    }
    air
}

/// Create CPU AIR with all constraints and bus interactions, for a CPU table
/// whose timestamps start at `ts_base` (see [`crate::tables::cpu::timestamp_bases`]).
/// Not preprocessed: callers add the `TIMESTAMP` commitment with `with_preprocessed`.
///
/// Only the bases an honest prover produces (multiples of a full table,
/// `4·max_rows::CPU`, at most 2^11 of them) are cached; any other base is built
/// fresh, so proof-declared heights cannot grow the prototype cache.
pub fn create_cpu_air(proof_options: &ProofOptions, ts_base: u64) -> ConcreteVmAir<CpuConstraints> {
    let full_table = crate::tables::cpu::TIMESTAMP_STRIDE * crate::tables::max_rows::CPU as u64;
    build_air_maybe_cached(
        cpu_cols::NUM_COLUMNS,
        cpu_bus_interactions(ts_base),
        proof_options,
        1,
        CpuConstraints,
        &format!("CPU@{ts_base}"),
        ts_base.is_multiple_of(full_table),
    )
}

/// The CPU AIR under the in-row register format
/// ([`crate::tables::register::RegisterFormat::InRow`]): 42 columns, the
/// in-row interactions, today's constraints.
pub fn create_cpu_air_inrow(
    proof_options: &ProofOptions,
    ts_base: u64,
) -> ConcreteVmAir<CpuConstraints> {
    let full_table = crate::tables::cpu::TIMESTAMP_STRIDE * crate::tables::max_rows::CPU as u64;
    build_air_maybe_cached(
        crate::tables::cpu::inrow_cols::NUM_COLUMNS_INROW,
        crate::tables::cpu::bus_interactions_inrow(ts_base),
        proof_options,
        1,
        CpuConstraints,
        &format!("CPU~inrow@{ts_base}"),
        ts_base.is_multiple_of(full_table),
    )
}

/// The residual register table's AIR (`tables::register_residual`), the in-row register format's table of the
/// register accesses a CPU row does not check and of keep-alives.
pub fn create_register_residual_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::register_residual::ResidualConstraints> {
    build_air(
        crate::tables::register_residual::cols::NUM_COLUMNS,
        crate::tables::register_residual::bus_interactions(),
        proof_options,
        1,
        crate::tables::register_residual::ResidualConstraints,
        "MEMW_R~residual",
    )
}

/// REGISTER under the in-row register format (`tables::register::inrow`).
pub fn create_register_air_inrow(
    proof_options: &ProofOptions,
    final_pc_ts: u64,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air_maybe_cached(
        crate::tables::register::inrow::cols::NUM_COLUMNS,
        crate::tables::register::inrow::bus_interactions(final_pc_ts),
        proof_options,
        1,
        EmptyConstraints,
        &format!("REGISTER~inrow@{final_pc_ts}"),
        false,
    )
}

/// HALT under the in-row register format (`tables::halt::bus_interactions_inrow`).
pub fn create_halt_air_inrow(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        halt_cols::NUM_COLUMNS,
        crate::tables::halt::bus_interactions_inrow(),
        proof_options,
        1,
        EmptyConstraints,
        "HALT~inrow",
    )
}

/// Create Bitwise AIR with bus interactions.
pub fn create_bitwise_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        bitwise_cols::NUM_COLUMNS,
        bitwise_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "BITWISE",
    )
}

/// Create LT AIR with constraints and bus interactions.
pub fn create_lt_air(proof_options: &ProofOptions) -> ConcreteVmAir<LtConstraints> {
    build_air(
        lt_cols::NUM_COLUMNS,
        lt_bus_interactions(),
        proof_options,
        1,
        LtConstraints,
        "LT",
    )
}

/// Create SHIFT AIR with constraints and bus interactions.
pub fn create_shift_air(proof_options: &ProofOptions) -> ConcreteVmAir<ShiftConstraints> {
    build_air(
        shift_cols::NUM_COLUMNS,
        shift_bus_interactions(),
        proof_options,
        1,
        ShiftConstraints,
        "SHIFT",
    )
}

/// Create the EQ AIR.
pub fn create_eq_air(proof_options: &ProofOptions) -> ConcreteVmAir<EqConstraints> {
    build_air(
        eq_cols::NUM_COLUMNS,
        eq_bus_interactions(),
        proof_options,
        1,
        EqConstraints,
        "EQ",
    )
}

/// Create the BYTEWISE AIR. No polynomial constraints.
pub fn create_bytewise_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        bytewise_cols::NUM_COLUMNS,
        bytewise_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "BYTEWISE",
    )
}

/// Create the STORE AIR.
pub fn create_store_air(proof_options: &ProofOptions) -> ConcreteVmAir<StoreConstraints> {
    build_air(
        store_cols::NUM_COLUMNS,
        store_bus_interactions(),
        proof_options,
        1,
        StoreConstraints,
        "STORE",
    )
}

/// Create the CPU32 AIR.
pub fn create_cpu32_air(proof_options: &ProofOptions) -> ConcreteVmAir<Cpu32Constraints> {
    build_air(
        cpu32_cols::NUM_COLUMNS,
        cpu32_bus_interactions(),
        proof_options,
        1,
        Cpu32Constraints,
        "CPU32",
    )
}

/// Create MEMW AIR with constraints and bus interactions.
pub fn create_memw_air(proof_options: &ProofOptions) -> ConcreteVmAir<MemwConstraints> {
    build_air(
        memw_cols::NUM_COLUMNS,
        memw_bus_interactions(),
        proof_options,
        1,
        MemwConstraints,
        "MEMW",
    )
}

/// Create MEMW_A (aligned) AIR with constraints and bus interactions: the
/// timestamp order by an LT lookup, the per-table STARK's form.
pub fn create_memw_aligned_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<MemwAlignedConstraints> {
    create_memw_aligned_air_for(
        proof_options,
        crate::tables::memw_aligned::MemwAlignedOrder::Lt,
    )
}

/// [`create_memw_aligned_air`] with the timestamp order in `order`'s form:
/// the same columns and constraints, its interactions
/// ([`crate::tables::memw_aligned::bus_interactions_for`]).
///
/// Each form is its own prototype in [`air_prototype_cache`], whose key is the
/// name: under one name the interactions must be a pure function of the
/// table, or the first form built in a process would be served for the other.
/// The limbs' prototype is cached as `MEMW_A~limbs` and its clone named
/// `MEMW_A`, as today's.
pub fn create_memw_aligned_air_for(
    proof_options: &ProofOptions,
    order: crate::tables::memw_aligned::MemwAlignedOrder,
) -> ConcreteVmAir<MemwAlignedConstraints> {
    use crate::tables::memw_aligned::MemwAlignedOrder;
    let cached = match order {
        MemwAlignedOrder::Lt => "MEMW_A",
        MemwAlignedOrder::Limbs => "MEMW_A~limbs",
    };
    build_air(
        memw_aligned_cols::NUM_COLUMNS,
        crate::tables::memw_aligned::bus_interactions_for(order),
        proof_options,
        1,
        MemwAlignedConstraints,
        cached,
    )
    .with_name("MEMW_A")
}

/// Create MEMW_R (register) AIR with constraints and bus interactions.
pub fn create_memw_register_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<MemwRegisterConstraints> {
    build_air(
        memw_register_cols::NUM_COLUMNS,
        memw_register_bus_interactions(),
        proof_options,
        1,
        MemwRegisterConstraints,
        "MEMW_R",
    )
}

/// Create LOAD AIR with constraints and bus interactions.
pub fn create_load_air(proof_options: &ProofOptions) -> ConcreteVmAir<LoadConstraints> {
    build_air(
        load_cols::NUM_COLUMNS,
        load_bus_interactions(),
        proof_options,
        1,
        LoadConstraints,
        "LOAD",
    )
}

/// The MEM_LOAD AIR (`tables::mem_load`): a CPU load checked in one row with
/// its memory tokens, under the fused memory format.
pub fn create_mem_load_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::mem_load::MemLoadConstraints> {
    build_air(
        crate::tables::mem_load::cols::NUM_COLUMNS,
        crate::tables::mem_load::bus_interactions(),
        proof_options,
        1,
        crate::tables::mem_load::MemLoadConstraints,
        "MEM_LOAD",
    )
}

/// The MEM_STORE AIR (`tables::mem_store`): a CPU store checked in one row
/// with its memory tokens, under the fused memory format.
pub fn create_mem_store_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::mem_store::MemStoreConstraints> {
    build_air(
        crate::tables::mem_store::cols::NUM_COLUMNS,
        crate::tables::mem_store::bus_interactions(),
        proof_options,
        1,
        crate::tables::mem_store::MemStoreConstraints,
        "MEM_STORE",
    )
}

/// The CPU word tables' AIRs (`tables::word_cpu`), under the word memory
/// format, each named by its table.
macro_rules! word_cpu_air {
    ($(#[$doc:meta])* $fn:ident, $module:ident, $constraints:ident, $name:literal) => {
        $(#[$doc])*
        pub fn $fn(
            proof_options: &ProofOptions,
        ) -> ConcreteVmAir<crate::tables::$module::$constraints> {
            build_air(
                crate::tables::$module::cols::NUM_COLUMNS,
                crate::tables::$module::bus_interactions(),
                proof_options,
                1,
                crate::tables::$module::$constraints,
                $name,
            )
        }
    };
}

word_cpu_air!(
    /// The MEM_LOAD8 AIR (`tables::mem_load8`): an LD of one whole word.
    create_mem_load8_air, mem_load8, MemLoad8Constraints, "MEM_LOAD8"
);
word_cpu_air!(
    /// The MEM_STORE8 AIR (`tables::mem_store8`): an SD of one whole word.
    create_mem_store8_air, mem_store8, MemStore8Constraints, "MEM_STORE8"
);
word_cpu_air!(
    /// The MEM_LOADW AIR (`tables::mem_loadw`): a narrower load inside one word.
    create_mem_loadw_air, mem_loadw, MemLoadWConstraints, "MEM_LOADW"
);
word_cpu_air!(
    /// The MEM_STOREW AIR (`tables::mem_storew`): a narrower store inside one word.
    create_mem_storew_air, mem_storew, MemStoreWConstraints, "MEM_STOREW"
);
word_cpu_air!(
    /// The MEM_LOAD2W AIR (`tables::mem_load2w`): a load across two words.
    create_mem_load2w_air, mem_load2w, MemLoad2WConstraints, "MEM_LOAD2W"
);
word_cpu_air!(
    /// The MEM_STORE2W AIR (`tables::mem_store2w`): a store across two words.
    create_mem_store2w_air, mem_store2w, MemStore2WConstraints, "MEM_STORE2W"
);

/// The MEMW_W AIR (`tables::memw_w`): a chip's access to one RAM word, under
/// the word memory format.
pub fn create_memw_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::memw_w::MemwWordConstraints> {
    build_air(
        crate::tables::memw_w::cols::NUM_COLUMNS,
        crate::tables::memw_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::memw_w::MemwWordConstraints,
        "MEMW_W",
    )
}

/// The PAGE_W AIR of `config`'s page (`tables::page_w`), its preprocessed
/// prefix by the page's kind, or the reason there is none (a base that is not
/// page-aligned).
pub fn create_page_w_air(
    proof_options: &ProofOptions,
    config: &crate::tables::page::PageConfig,
) -> Result<VmAir, String> {
    use crate::tables::page_w;
    let air = build_air(
        page_w::cols::NUM_COLUMNS,
        page_w::bus_interactions(config.page_base, config.is_private_input)?,
        proof_options,
        1,
        EmptyConstraints,
        &format!("{}0x{:x}", page_w::NAME_PREFIX, config.page_base),
    );
    let columns = config.clone();
    Ok(Box::new(air.with_lazy_preprocessed_columns(
        page_w::lazy_commitment(config, proof_options),
        page_w::num_preprocessed_cols(config),
        std::sync::Arc::new(move || page_w::preprocessed_columns_of(&columns)),
    )))
}

/// The AIR of `table`, one of the page tables cut from `configs`
/// (`tables::page_w::page_tables`): a page's [`create_page_w_air`], or a
/// block's, named for its class, base and pages, its `OFFSET` preprocessed at
/// the block's height; or the reason there is none (a table not aligned to its
/// span, past the cap, or whose pages are not its own).
pub fn create_page_table_air(
    proof_options: &ProofOptions,
    table: &crate::tables::page_w::PageTable,
    configs: &[crate::tables::page::PageConfig],
) -> Result<VmAir, String> {
    use crate::tables::page_w::{self, PageTableKind};
    page_w::check_page_table(table)?;
    let pages = table.configs(configs)?;
    if table.kind == PageTableKind::Page {
        return create_page_w_air(proof_options, &pages[0]);
    }
    let air = build_air(
        page_w::page_table_width(table),
        page_w::page_table_interactions(table, configs)?,
        proof_options,
        1,
        EmptyConstraints,
        &table.name(),
    );
    let rows = table.rows();
    Ok(Box::new(air.with_lazy_preprocessed_columns(
        page_w::page_table_lazy_commitment(table, configs, proof_options)?,
        page_w::page_table_num_preprocessed_cols(table, configs)?,
        std::sync::Arc::new(move || vec![page_w::offset_column_of(rows)]),
    )))
}

/// Create DECODE AIR with bus interactions.
///
/// The DECODE table has no transition constraints (it's a pure lookup table).
/// It receives lookups from the CPU table via the DECODE bus.
///
/// For production use with preprocessed verification, chain with `.with_preprocessed()`
/// on the concrete `AirWithBuses` before boxing.
pub fn create_decode_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        decode_cols::NUM_COLUMNS,
        decode_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "DECODE",
    )
}

/// Create MUL AIR with constraints and bus interactions.
pub fn create_mul_air(proof_options: &ProofOptions) -> ConcreteVmAir<MulConstraints> {
    build_air(
        mul_cols::NUM_COLUMNS,
        mul_bus_interactions(),
        proof_options,
        1,
        MulConstraints,
        "MUL",
    )
}

/// Create DVRM AIR with constraints and bus interactions.
pub fn create_dvrm_air(proof_options: &ProofOptions) -> ConcreteVmAir<DvrmConstraints> {
    build_air(
        dvrm_cols::NUM_COLUMNS,
        dvrm_bus_interactions(),
        proof_options,
        1,
        DvrmConstraints,
        "DVRM",
    )
}

/// Create BRANCH AIR with constraints and bus interactions.
///
/// The BRANCH table computes next_pc for branch/jump instructions:
/// - For branches (BEQ, BLT, JAL): next_pc = pc + sign_extend(offset)
/// - For JALR: next_pc = (register + sign_extend(offset)) & ~1
pub fn create_branch_air(proof_options: &ProofOptions) -> ConcreteVmAir<BranchConstraints> {
    build_air(
        branch_cols::NUM_COLUMNS,
        branch_bus_interactions(),
        proof_options,
        1,
        BranchConstraints,
        "BRANCH",
    )
}

/// Create HALT AIR with bus interactions (no transition constraints).
pub fn create_halt_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        halt_cols::NUM_COLUMNS,
        halt_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "HALT",
    )
}

/// Create HINT AIR: a receiver for the `hint` ecall (Ecall receive, the x10/x11/x12
/// register reads, the three ALU `LT` operand range-checks, four output MEMW writes,
/// output byte range-checks) with a single boolean constraint on the multiplicity
/// column `mu`.
pub fn create_hint_air(proof_options: &ProofOptions) -> ConcreteVmAir<HintConstraints> {
    build_air(
        hint_cols::NUM_COLUMNS,
        hint_bus_interactions(),
        proof_options,
        1,
        HintConstraints,
        "HINT",
    )
}

/// Create IS_WH AIR (range check of `DWordWHH` top 48 bits; bus interactions only).
pub fn create_is_wh_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        is_wh_cols::NUM_COLUMNS,
        is_wh_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "IS_WH",
    )
}

/// Create the unified COPY AIR: one streaming copy primitive for memcpy/memmove,
/// memset and the `write` syscall, selected by the decoded functionality columns.
pub fn create_copy_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::copy::CopyConstraints> {
    build_air(
        crate::tables::copy::cols::NUM_COLUMNS,
        crate::tables::copy::bus_interactions(),
        proof_options,
        1,
        crate::tables::copy::CopyConstraints,
        "COPY",
    )
}

pub fn create_arith256_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::arith256::Arith256Constraints> {
    use crate::tables::arith256;
    build_air(
        arith256::cols::NUM_COLUMNS,
        arith256::bus_interactions(),
        proof_options,
        1,
        arith256::Arith256Constraints,
        arith256::NAME,
    )
}

pub fn create_arith256_wide_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::arith256_wide::Arith256WideConstraints> {
    use crate::tables::arith256_wide;
    build_air(
        arith256_wide::cols::NUM_COLUMNS,
        arith256_wide::bus_interactions(),
        proof_options,
        1,
        arith256_wide::Arith256WideConstraints,
        arith256_wide::NAME,
    )
}

pub fn create_arith256_div_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::arith256_div::Arith256DivConstraints> {
    use crate::tables::arith256_div;
    build_air(
        arith256_div::cols::NUM_COLUMNS,
        arith256_div::bus_interactions(),
        proof_options,
        1,
        arith256_div::Arith256DivConstraints,
        arith256_div::NAME,
    )
}

/// The AIR of a field-call table.
pub fn create_fp381_air(
    proof_options: &ProofOptions,
    field: executor::fp381::Field,
) -> ConcreteVmAir<crate::tables::fp381::Fp381Constraints> {
    build_air(
        crate::tables::fp381::Layout::of(field).num_columns(),
        crate::tables::fp381::bus_interactions(field),
        proof_options,
        1,
        crate::tables::fp381::Fp381Constraints { field },
        crate::tables::fp381::name(field),
    )
}

/// The bn254 multiplication call's table, BN254 (`tables::bn254`).
pub fn create_bn254_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::bn254::Bn254Constraints> {
    build_air(
        crate::tables::bn254::cols::NUM_COLUMNS,
        crate::tables::bn254::bus_interactions(),
        proof_options,
        1,
        crate::tables::bn254::Bn254Constraints,
        crate::tables::bn254::NAME,
    )
}

/// Its step table, ECDAS_BN254 (`tables::bn254_steps`).
pub fn create_bn254_steps_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::bn254_steps::Bn254StepConstraints> {
    build_air(
        crate::tables::bn254_steps::cols::NUM_COLUMNS,
        crate::tables::bn254_steps::bus_interactions(),
        proof_options,
        1,
        crate::tables::bn254_steps::Bn254StepConstraints,
        crate::tables::bn254_steps::NAME,
    )
}

pub fn create_ecrec_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::ecrec_w::EcrecWordConstraints> {
    build_air(
        crate::tables::ecrec_w::cols::NUM_COLUMNS,
        crate::tables::ecrec_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::ecrec_w::EcrecWordConstraints,
        crate::tables::ecrec_w::NAME,
    )
}

pub fn create_keccak_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::keccak_w::KeccakWordConstraints> {
    build_air(
        crate::tables::keccak_w::cols::NUM_COLUMNS,
        crate::tables::keccak_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::keccak_w::KeccakWordConstraints,
        crate::tables::keccak_w::NAME,
    )
}

pub fn create_copy_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::copy_w::CopyWordConstraints> {
    build_air(
        crate::tables::copy_w::cols::NUM_COLUMNS,
        crate::tables::copy_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::copy_w::CopyWordConstraints,
        crate::tables::copy_w::NAME,
    )
}

/// Create PAGE AIR with bus interactions for a specific page.
///
/// Each PAGE table instance has its own AIR because the bus interactions
/// include the page_base as a constant. The `page_base` parameter specifies
/// the base address of this page.
///
/// The PAGE table has no transition constraints (it's a pure lookup table).
pub fn create_page_air(
    proof_options: &ProofOptions,
    page_base: u64,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        page_cols::NUM_COLUMNS,
        page_bus_interactions(page_base),
        proof_options,
        1,
        EmptyConstraints,
        &format!("PAGE:0x{:x}", page_base),
    )
}

/// Create REGISTER AIR with bus interactions; the final PC token is consumed at
/// `final_pc_ts` (see [`crate::tables::cpu::final_pc_timestamp`]).
///
/// The REGISTER table provides initial and final tokens for register accesses
/// on the Memory bus (is_register=1).
///
/// Never cached: `final_pc_ts` changes with every proof's CPU row count, and the
/// table is small enough to build per proof.
pub fn create_register_air(
    proof_options: &ProofOptions,
    final_pc_ts: u64,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air_maybe_cached(
        register_cols::NUM_COLUMNS,
        register_bus_interactions(final_pc_ts),
        proof_options,
        1,
        EmptyConstraints,
        &format!("REGISTER@{final_pc_ts}"),
        false,
    )
}

/// Create KECCAK core AIR with ADD constraints and bus interactions.
pub fn create_keccak_air(proof_options: &ProofOptions) -> ConcreteVmAir<KeccakConstraints> {
    build_air(
        keccak_cols::NUM_COLUMNS,
        keccak_bus_interactions(),
        proof_options,
        1,
        KeccakConstraints,
        "KECCAK",
    )
}

/// Create the BLAKE3 6-round compression AIR (syscall variant, one row per call).
pub fn create_blake3_air(proof_options: &ProofOptions) -> ConcreteVmAir<Blake3Constraints> {
    build_air(
        blake3_cols::NUM_COLUMNS,
        blake3_bus_interactions(),
        proof_options,
        1,
        Blake3Constraints,
        "BLAKE3",
    )
}

/// Create KECCAK_RND AIR with pi constraints and bus interactions.
pub fn create_keccak_rnd_air(proof_options: &ProofOptions) -> ConcreteVmAir<KeccakRndConstraints> {
    create_keccak_rnd_air_for(
        proof_options,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
    )
}

/// [`create_keccak_rnd_air`] with `form`'s byte checks: the same columns and
/// constraints.
///
/// Each form is its own prototype in [`air_prototype_cache`], whose key is the
/// name: under one name the interactions must be a pure function of the
/// table, or the first form built in a process would be served for the other
/// (a lean prover's AIR to a full verifier). The lean prototype is cached as
/// `KECCAK_RND~lean` and its clone named `KECCAK_RND`, as today's.
pub fn create_keccak_rnd_air_for(
    proof_options: &ProofOptions,
    form: crate::tables::keccak_rnd::KeccakRndForm,
) -> ConcreteVmAir<KeccakRndConstraints> {
    use crate::tables::keccak_rnd::KeccakRndForm;
    let cached = match form {
        KeccakRndForm::Full => "KECCAK_RND",
        KeccakRndForm::Lean => "KECCAK_RND~lean",
        KeccakRndForm::LeanLocal => "KECCAK_RND~local",
    };
    build_air(
        keccak_rnd_cols::NUM_COLUMNS,
        crate::tables::keccak_rnd::bus_interactions_for(form),
        proof_options,
        1,
        KeccakRndConstraints,
        cached,
    )
    .with_name("KECCAK_RND")
}

/// Create the LOCAL_BYTES AIR (`tables::local_bytes`): no constraint, its
/// three local receivers, and its four leading columns preprocessed — the
/// multilinear verifier checks them against
/// [`crate::tables::local_bytes::preprocessed_columns`]. A block format table
/// alone: no univariate proof commits it, so its univariate root is never
/// read (a deferred zero root stands in).
pub fn create_local_bytes_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    create_local_bytes_air_with(
        proof_options,
        crate::tables::local_bytes::bus_interactions(),
    )
}

/// A test's AIR of `num_columns` committed columns, no constraint, no
/// preprocessed column and `interactions`, named `name`.
pub fn create_plain_air(
    proof_options: &ProofOptions,
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    name: &str,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        num_columns,
        interactions,
        proof_options,
        1,
        EmptyConstraints,
        name,
    )
    .with_name(name)
}

/// LOCAL_BYTES' AIR with `interactions` in place of its three receivers: a
/// test's table of another definition (its columns and fixed columns
/// LOCAL_BYTES').
pub fn create_local_bytes_air_with(
    proof_options: &ProofOptions,
    interactions: Vec<BusInteraction>,
) -> ConcreteVmAir<EmptyConstraints> {
    use crate::tables::local_bytes;
    build_air(
        local_bytes::cols::NUM_COLUMNS,
        interactions,
        proof_options,
        1,
        EmptyConstraints,
        "LOCAL_BYTES",
    )
    .with_name("LOCAL_BYTES")
    .with_lazy_preprocessed_columns(
        stark::lookup::LazyCommitment::deferred(|| [0u8; 32]),
        local_bytes::NUM_PRECOMPUTED_COLS,
        std::sync::Arc::new(local_bytes::preprocessed_columns),
    )
}

/// Create KECCAK_RC AIR with bus interactions (preprocessed table).
pub fn create_keccak_rc_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        keccak_rc_cols::NUM_COLUMNS,
        keccak_rc_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "KECCAK_RC",
    )
}

/// Create ECSM core AIR (secp256k1 scalar-multiplication orchestrator).
pub fn create_ecsm_air(proof_options: &ProofOptions) -> ConcreteVmAir<EcsmConstraints> {
    build_air(
        ecsm_cols::NUM_COLUMNS,
        ecsm_bus_interactions(),
        proof_options,
        1,
        EcsmConstraints,
        "ECSM",
    )
}

/// Create ECDAS AIR (per-step double/add of the scalar-multiplication sequence).
pub fn create_ecdas_air(proof_options: &ProofOptions) -> ConcreteVmAir<EcdasConstraints> {
    build_air(
        ecdas_cols::NUM_COLUMNS,
        ecdas_bus_interactions(),
        proof_options,
        1,
        EcdasConstraints,
        "ECDAS",
    )
}

/// The ECDAS AIR under [`EcdasForm::Halves`](crate::tables::ecdas::EcdasForm):
/// the relations at 16-bit limb positions. Its own prototype in
/// [`air_prototype_cache`] (`ECDAS~halves`), its clone named `ECDAS`.
pub fn create_ecdas_halves_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::ecdas::EcdasHalvesConstraints> {
    use crate::tables::ecdas::{EcdasForm, EcdasHalvesConstraints, bus_interactions_for};
    build_air(
        EcdasForm::Halves.num_columns(),
        bus_interactions_for(EcdasForm::Halves),
        proof_options,
        1,
        EcdasHalvesConstraints,
        "ECDAS~halves",
    )
    .with_name("ECDAS")
}

/// The ECDAS AIR in `form`, named `name`.
pub fn create_ecdas_air_for(
    proof_options: &ProofOptions,
    form: crate::tables::ecdas::EcdasForm,
    name: &str,
) -> VmAir {
    use crate::tables::ecdas::EcdasForm;
    match form {
        EcdasForm::Bytes => Box::new(create_ecdas_air(proof_options).with_name(name)),
        EcdasForm::Halves => Box::new(create_ecdas_halves_air(proof_options).with_name(name)),
    }
}

/// Create ECREC AIR (one ECDSA public-key recovery a row).
pub fn create_ecrec_air(proof_options: &ProofOptions) -> ConcreteVmAir<EcrecConstraints> {
    build_air(
        ecrec_cols::NUM_COLUMNS,
        ecrec_bus_interactions(),
        proof_options,
        1,
        EcrecConstraints,
        "ECREC",
    )
}
