//! Test only: the kind rules of level 1's statement checks (`slot_plan::r2_statement_checks`), what
//! the shipped admission ([`super::l1_admit`]) is held to, and the two emitters that give one
//! canonical CPU program each instance's timestamp base.

use super::builder::{Ext, Felt, LfmBuilder};
use crate::block_whir::slot_plan::{RECORD_KINDS, class_list};
use crate::tables::types::FE;

pub(crate) use super::l1_kind_records::{HEIGHT_CAP, kind_capacity};

/// The batched-rule degree `D_T = max(d_C + 1, 2)` (`ArgueShape::degree`) of a record kind's table.
/// MEASURED one value a kind over the 51 v0.3.1 statements; a verifier constant,
/// and admission refuses a table whose degree differs ([`check_table_kind`]).
pub(crate) fn kind_degree(kind: &str) -> Option<usize> {
    Some(match kind {
        "ARITH256_WIDE" | "BLAKE2B" => 3,
        "BLAKE2B_ROUND" => 4,
        "BITWISE" | "BYTEWISE" | "DECODE" | "HALT" | "JUMPDEST_STEP" | "KECCAK_RC"
        | "LOCAL_BYTES" | "PAGE_P" | "PAGE_W" | "PAGE_Z" | "REGISTER" | "SHA256_K" => 2,
        "ARITH256_DIV" | "BN254" | "BSWAP64" | "DVRM" | "EQ" | "JUMPDEST" | "KECCAK_RND"
        | "MEMW_R" | "MEMW_W" | "MEM_LOAD8" | "MEM_STORE8" | "MUL" | "SHA256" => 3,
        "ARITH256" | "BRANCH" | "COPY_W" | "CPU" | "CPU32" | "ECDAS" | "ECDAS_BN254"
        | "ECREC_W" | "FP254" | "FP2_254" | "FP2_381" | "FP381" | "KECCAK_W" | "LT"
        | "MEM_LOAD2W" | "MEM_LOADW" | "MEM_STORE2W" | "MEM_STOREW" | "SHA256_ROUND"
        | "SHA256_SCHEDULE" | "SHIFT" => 4,
        _ => return None,
    })
}

/// A record kind's lowest admitted height in phase C (the one-hot's floor): 0 for HALT, the only
/// kind with a one-row table (the lead's ruling 12-12: its presence comes from B1's presence
/// cell, never the unary cells), 1 for every other kind (floor = presence).
pub(crate) fn kind_lo(kind: &str) -> usize {
    usize::from(kind != "HALT")
}

/// One table's kind rules under route 2: its degree is its kind's ([`kind_degree`]), and no
/// committed factor reads a shifted row. The second is Rd at data shape: a tuple program has no
/// claim reduction (natively only a shifted table keeps one), so every member's column claims
/// are its factor values at its row point (`emit_direct_columns` in its typed body). MEASURED: no
/// table of the 51 v0.3.1 statements is shifted; `ArgueShape::shifted`
/// is a property of the kind's constraints, not of its height. A shifted kind is a completeness
/// refusal, never a soundness one.
pub(crate) fn check_table_kind(
    name: &str,
    shape: &stark::multilinear_table::ArgueShape,
) -> Result<(), String> {
    let kind = crate::block_whir::slot_plan::kind_of(name);
    if kind_degree(&kind) != Some(shape.degree) {
        return Err(format!(
            "route 2: table {name} (kind {kind}) has degree {}, the kind's is {:?}",
            shape.degree,
            kind_degree(&kind)
        ));
    }
    no_shift(name, shape)
}

/// The no-shift rule alone (review R-ROUTE2-8C): a table none of whose committed factors reads a
/// shifted row, so its column claims are its factor values (the fixed entry's direct projection)
/// and the carried opening's entry is phase C's factor occurrence followed by the columns.
pub(crate) fn no_shift(
    name: &str,
    shape: &stark::multilinear_table::ArgueShape,
) -> Result<(), String> {
    if shape.shifted {
        let kind = crate::block_whir::slot_plan::kind_of(name);
        return Err(format!(
            "route 2: table {name} (kind {kind}) reads a shifted row: a tuple program has no \
             claim reduction"
        ));
    }
    Ok(())
}

/// [`no_shift`] over every table of an admitted frame, each AIR on its own: shiftedness is a
/// property of the AIR's constraint program, and one (name, width) can denote several programs
/// (CPU's AIR carries its timestamp base, REGISTER's its final PC timestamp; review
/// R-ROUTE2-8C-R2 (b)), so no table is skipped by key. One of route 2's statement rules
/// (`slot_plan::r2_statement_checks`), run by governance (`whir_block::r2_governs_in`, D14).
pub(crate) fn check_no_shift(frame: &crate::block_whir::BlockFrame) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    for &air in &frame.order {
        if reads_shifted_row(refs[air]) {
            let name = refs[air].name();
            let kind = crate::block_whir::slot_plan::kind_of(name);
            return Err(format!(
                "route 2: table {name} (kind {kind}) reads a shifted row: a tuple program has no \
                 claim reduction"
            ));
        }
    }
    Ok(())
}

/// Whether `air`'s multilinear statement reads a shifted row (`ArgueShape::shifted` of its
/// layout), without building the layout: a trace read at a nonzero frame offset among the nodes
/// its base roots reach. The layout's factor sources are exactly those live reads (and the
/// unshifted main columns), so this is the same predicate (checked equal on every release AIR
/// variant and on a shifted one), at about 0.5 ms a statement against 10.7 ms through the
/// layouts (MEASURED, laptop, 51 statements).
pub(crate) fn reads_shifted_row(
    air: &dyn stark::traits::AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = crate::tables::types::GoldilocksExtension,
        PublicInputs = (),
    >,
) -> bool {
    let program = air.constraint_program();
    let live = stark::multilinear_air::live_nodes(program, &program.roots[..program.num_base]);
    program.nodes.iter().zip(&live).any(|(op, &l)| {
        l && matches!(op, stark::constraint_ir::Op::Var { offset, .. } if *offset != 0)
    })
}

/// The slots of a class sequence in record order: (class, kind id) for each.
pub(crate) fn slots_of(classes: &str) -> Result<Vec<(char, u8)>, String> {
    let mut slots = Vec::new();
    for class in classes.chars() {
        let list = class_list(class);
        if list.is_empty() {
            return Err(format!("{class} has no slot list"));
        }
        for (kind, n) in list {
            let id = RECORD_KINDS
                .iter()
                .position(|k| *k == kind)
                .ok_or_else(|| format!("{kind} has no record kind"))?;
            slots.extend(std::iter::repeat_n((class, id as u8), n));
        }
    }
    Ok(slots)
}

/// One slot's cells, as level 1's consumers read them: the cells the digest hashed.
#[derive(Clone, Debug)]
pub(crate) struct SlotCells {
    pub presence: Felt,
    /// The height in unary: `u_k = [height >= k]`, `k = 1..=`[`HEIGHT_CAP`].
    pub unary: Vec<Felt>,
}

/// A test-only deviation of [`emit_cpu_ts_bases`] or [`emit_cpu_extras`] (review R-ROUTE2-D10's
/// mutants, section D); `Honest` outside tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum D10Mutant {
    Honest,
    /// `θ` summed over the CPU records in reversed record order.
    ReversedOrder,
    /// An absent slot's rows counted (`Π (1 + u_k)` without the presence factor: 1).
    PresenceIgnored,
    /// `θ` without the timestamp stride 4.
    NoStride,
    /// The last interaction carrying `ts_base` gets no extra.
    ExtraDropped,
    /// `δ` on the next element: `α^{p+2}` (`α^p` for the last element).
    DeltaShifted,
    /// `α^p` for `α^{p+1}`.
    AlphaP,
}

std::thread_local! {
    pub(crate) static D10_MUTANT: std::cell::Cell<D10Mutant> =
        const { std::cell::Cell::new(D10Mutant::Honest) };
}

fn d10_mutant() -> D10Mutant {
    D10_MUTANT.with(std::cell::Cell::get)
}

/// D10 (CPU): every CPU slot's `ts_base` cell from B1's cells, in record order (the native
/// timestamp order: the canonical (group, record) order, census 51/51, and an admission rule,
/// `slot_plan::check_cpu_record_order`): `θ_r = 4·Σ_{CPU r' < r} presence_{r'}·2^{h_{r'}}`,
/// `2^h = Π_k (1 + u_k)` over the slot's unary height cells. `None` for a slot of another kind.
pub(crate) fn emit_cpu_ts_bases(
    b: &mut LfmBuilder,
    classes: &str,
    slots: &[SlotCells],
) -> Result<Vec<Option<Felt>>, String> {
    let kinds = slots_of(classes)?;
    if kinds.len() != slots.len() {
        return Err(format!(
            "route 2 D10: {} slot kinds for {} slot cells",
            kinds.len(),
            slots.len()
        ));
    }
    let cpu = RECORD_KINDS
        .iter()
        .position(|k| *k == "CPU")
        .ok_or("route 2 D10: no CPU record kind")?;
    let mutant = d10_mutant();
    let one = b.felt_const(FE::one());
    let stride = b.felt_const(FE::from(crate::tables::cpu::TIMESTAMP_STRIDE));
    let mut rows_before = b.felt_const(FE::zero());
    let mut out = vec![None; slots.len()];
    let mut order: Vec<usize> = (0..slots.len()).collect();
    if mutant == D10Mutant::ReversedOrder {
        order.reverse();
    }
    for r in order {
        let (cell, kind) = (&slots[r], kinds[r].1);
        if usize::from(kind) != cpu {
            continue;
        }
        out[r] = Some(if mutant == D10Mutant::NoStride {
            rows_before
        } else {
            b.mul(rows_before, stride)
        });
        let mut rows = one;
        for &u in &cell.unary {
            let f = b.add(one, u);
            rows = b.mul(rows, f);
        }
        if mutant != D10Mutant::PresenceIgnored {
            rows = b.mul(rows, cell.presence);
        }
        rows_before = b.add(rows_before, rows);
    }
    // D10 (REGISTER, piece B): REGISTER's record takes `final_pc_ts` = 4·Σ rows of every CPU slot
    // + 1 (`cpu.rs` `final_pc_timestamp` at `cpu_start` 0), from the same B1 cells.
    let register = RECORD_KINDS
        .iter()
        .position(|k| *k == "REGISTER")
        .ok_or("route 2 D10: no REGISTER record kind")?;
    let total = b.mul(rows_before, stride);
    let fpts = b.add(total, one);
    for (r, k) in kinds.iter().enumerate() {
        if usize::from(k.1) == register {
            out[r] = Some(fpts);
        }
    }
    Ok(out)
}

/// D10 (CPU, the one global pair over the canonical shape): per interaction, the instance's
/// fingerprint constant the canonical bus leaves out, `θ·Σ_p δ_p·α^{p+1}` (`alpha_powers[p + 1]`
/// is element `p`'s power in `whir_bus::emit_interaction`). Always emitted, never folded:
/// `θ = 0` is a cell too.
pub(crate) fn emit_cpu_extras(
    b: &mut LfmBuilder,
    delta: &[Vec<bool>],
    theta: Felt,
    alpha_powers: &[Ext],
) -> Vec<Ext> {
    use crate::tables::types::FEE;
    let mutant = d10_mutant();
    let last_on = delta.iter().rposition(|d| d.contains(&true));
    delta
        .iter()
        .enumerate()
        .map(|(j, d)| {
            let mut acc = b.ext_const(&FEE::zero());
            if !(mutant == D10Mutant::ExtraDropped && Some(j) == last_on) {
                for (p, &on) in d.iter().enumerate() {
                    if on {
                        let q = match mutant {
                            D10Mutant::AlphaP => p,
                            D10Mutant::DeltaShifted if p + 2 < alpha_powers.len() => p + 2,
                            D10Mutant::DeltaShifted => p,
                            _ => p + 1,
                        };
                        acc = b.eadd(acc, alpha_powers[q]);
                    }
                }
            }
            b.emul_base(acc, theta)
        })
        .collect()
}

mod tests {
    use super::*;

    /// Every record kind has a degree.
    /// Rd at data shape: a shifted table is a named refusal, an unshifted one of its kind's
    /// degree is admitted, a wrong degree is refused.
    #[test]
    fn a_shifted_table_is_refused_by_name() {
        use stark::multilinear_table::ArgueShape;
        let shape = |degree: usize, shifted: bool| ArgueShape {
            num_vars: 10,
            input_vars: 13,
            degree,
            shifted,
            interactions: 5,
        };
        assert!(check_table_kind("ECREC_W", &shape(4, false)).is_ok());
        let e = check_table_kind("ECREC_W", &shape(4, true)).expect_err("shifted");
        assert!(e.contains("shifted row"), "{e}");
        let e = check_table_kind("ECREC_W", &shape(3, false)).expect_err("degree");
        assert!(e.contains("has degree 3"), "{e}");
        // The no-shift rule alone (route-2 admission at both verifier entries).
        assert!(no_shift("ECREC_W", &shape(4, false)).is_ok());
        let e = no_shift("ECREC_W", &shape(4, true)).expect_err("shifted");
        assert!(e.contains("shifted row"), "{e}");
    }

    /// The predicate on a CONCRETE shifted AIR (HALT with a next-row transition,
    /// `table_airs::create_shifted_halt_air`): its layout's statement is shifted and `no_shift`
    /// refuses it by name; the release HALT at the same shape passes.
    #[test]
    fn a_concrete_shifted_air_is_refused_by_name() {
        use stark::multilinear_table::ArgueShape;
        let opts = crate::lfm::proof::block_base_options_under(
            &crate::block_whir::BlockFormat::DEFAULT.zf,
        );
        let shifted: crate::table_airs::VmAir =
            Box::new(crate::table_airs::create_shifted_halt_air(&opts).with_name("HALT"));
        let release: crate::table_airs::VmAir =
            Box::new(crate::table_airs::create_halt_air(&opts).with_name("HALT"));
        let shape_of = |air: &crate::table_airs::VmAir| {
            let layout = crate::multilinear_prove::layout_of(
                air.as_ref(),
                crate::tables::halt::cols::NUM_COLUMNS,
                4,
            )
            .expect("layout");
            ArgueShape::of(&layout.statement())
        };
        assert!(shape_of(&shifted).shifted);
        assert!(!shape_of(&release).shifted);
        // The admission predicate, without the layout, agrees.
        assert!(reads_shifted_row(shifted.as_ref()));
        assert!(!reads_shifted_row(release.as_ref()));
        let e = no_shift("HALT", &shape_of(&shifted)).expect_err("shifted");
        assert!(e.contains("table HALT") && e.contains("shifted row"), "{e}");
        assert!(no_shift("HALT", &shape_of(&release)).is_ok());
    }

    #[test]
    fn every_record_kind_has_a_degree() {
        for k in RECORD_KINDS {
            assert!(kind_degree(k).is_some(), "{k}");
        }
    }
}
