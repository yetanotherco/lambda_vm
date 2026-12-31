//! The verifier evaluates a table's rules at one point directly; the prover compiles them to
//! programs. The two are one function, for every table kind of a block and of a level.

use math::field::element::FieldElement;
use multilinear::logup;
use stark::multilinear_air::beta_powers;
use stark::multilinear_logup::{alpha_powers, interactions, sides_at};
use stark::multilinear_table::weight_slots;

use super::airs::DynLfmAir;
use super::whir_block::{canonical_kind_airs, d10_bodies};
use crate::tables::types::{GoldilocksExtension as E, GoldilocksField as F};

type EE = FieldElement<E>;

/// Deterministic extension values.
fn random(state: &mut u64) -> EE {
    let mut limb = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        FieldElement::<F>::from(*state >> 1)
    };
    crate::tables::types::fee3([limb(), limb(), limb()])
}

/// The rules of `air`'s table at random and at edge factor values: the compiled programs against
/// the direct evaluation.
fn check(kind: &str, air: DynLfmAir<'_>, num_vars: usize) {
    let layout = crate::multilinear_prove::layout_of(air, air.trace_layout().0, num_vars)
        .unwrap_or_else(|e| panic!("{kind}: {e:?}"));
    let (shape, slots, buses) = (layout.shape(), layout.slot_of(), air.bus_interactions());
    let factors = layout.kinds().len();
    let (weight_r, weight_z) = weight_slots(factors);
    let mut state = 0x9E37_79B9_7F4A_7C15 ^ factors as u64;
    let edge = [EE::zero(), EE::one(), -EE::one()];
    for round in 0..5 {
        let mut values: Vec<EE> = match round {
            0 | 1 => (0..factors).map(|_| random(&mut state)).collect(),
            2 => vec![EE::zero(); factors],
            3 => vec![EE::one(); factors],
            _ => (0..factors).map(|i| edge[i * 7 % 3]).collect(),
        };
        let [beta, z, alpha, row_r, row_z] = std::array::from_fn(|_| random(&mut state));
        values.extend([row_r, row_z]);

        let betas = beta_powers(&beta, shape.num_roots());
        let zerocheck = shape.program(&betas, weight_r).expect("compiles");
        assert_eq!(
            row_r * shape.combine_at(&betas, &values).expect("evaluates"),
            zerocheck.eval(&values, &mut Vec::new()),
            "{kind}: the zerocheck, round {round}"
        );

        let lowered = interactions(buses, slots.len(), &z, &alpha, |column| {
            slots
                .get(column)
                .copied()
                .ok_or(multilinear::Error::EmptyPolynomial)
        })
        .expect("lowers");
        let point: Vec<EE> = (0..logup::input_layer_vars(buses.len(), num_vars))
            .map(|_| random(&mut state))
            .collect();
        let [p_rule, q_rule] =
            logup::claim_programs(&lowered, &point, num_vars, weight_z, false).expect("compiles");
        let columns: Vec<EE> = slots.iter().map(|&slot| values[slot]).collect();
        let sides = sides_at::<F, E>(buses, &columns, &z, &alpha_powers(buses, &alpha));
        let (p, q) = logup::claim_sides(&sides, &point, num_vars).expect("evaluates");
        assert_eq!(
            row_z * p,
            p_rule.eval(&values, &mut Vec::new()),
            "{kind}: the numerator, round {round}"
        );
        assert_eq!(
            row_z * q,
            q_rule.eval(&values, &mut Vec::new()),
            "{kind}: the denominator, round {round}"
        );
        assert!(logup::claim_sides(&sides, &point[1..], num_vars).is_err());
    }
    let short = vec![EE::one(); shape.num_roots() + 1];
    assert!(shape.combine_at(&short, &vec![EE::one(); factors]).is_err());
}

#[test]
fn a_levels_tables_evaluate_as_their_programs() {
    let options = super::wlfm::air_options();
    // With and without the witness-multiplicity gates: the default block's levels have them.
    let [plain, gated] = [false, true].map(super::wlfm::level_lfm_airs);
    let b3l =
        super::b3l_tables::B3lAirs::new(&super::b3l_tables::B3lShape::one_of_each(), &options);
    let airs: Vec<DynLfmAir<'_>> = [plain.air_refs(), gated.air_refs(), b3l.refs()].concat();
    let roots = |lfm: &super::airs::LfmAirs| -> Vec<usize> {
        let count = |air: &DynLfmAir<'_>| air.constraint_program().roots.len();
        lfm.air_refs().iter().map(count).collect()
    };
    assert_ne!(roots(&plain), roots(&gated), "the gates are constraints");
    assert!(airs.len() >= 24, "{} table kinds", airs.len());
    for air in airs {
        check(air.name(), air, 9);
    }
}

#[test]
fn a_blocks_tables_evaluate_as_their_programs() {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let elf: &[u8] = include_bytes!("testdata/basic-program.elf");
    let parsed = executor::elf::Elf::load(elf).expect("the ELF loads");
    let tag = crate::block_whir::block_format_tag(&format);
    let decoded =
        crate::tables::decode::decoded_for_verifier(elf, &parsed, &tag).expect("the ELF decodes");
    let options = super::proof::block_base_options_under(&format.zf);
    let catalog =
        canonical_kind_airs(elf.into(), &decoded, &options, &format).expect("the catalogue");
    let bodies = d10_bodies(&options).expect("the instance kinds");
    for kind in super::l1_kind_records::format_kinds(&format) {
        let air = match bodies.record_air(kind) {
            Some(air) => air,
            None => catalog.get(kind).expect("in the catalogue"),
        };
        let num_vars = if kind == "DECODE" {
            decoded.num_vars()
        } else {
            9
        };
        check(kind, air, num_vars);
    }
}
