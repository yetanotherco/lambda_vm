//! Device-lowering differential tests: every production table's captured
//! constraint program is lowered to its flat GPU form
//! ([`stark::constraint_ir::DeviceProgram`]) and the CPU walk over that flat
//! blob ([`eval_device_program`]) is compared bit-for-bit against the compiled
//! prover folder on random off-trace frames.
//!
//! This is the pre-GPU parity oracle: the CUDA kernel is a transliteration of
//! [`eval_device_program`], so a bit-for-bit match here pins the on-device
//! layout and control flow (op tags, `Var` packing, const side-tables, the
//! base/ext output split) against the production path — across every real
//! bus-interaction layout, `Multiplicity` variant, and LogUp suffix — *before*
//! any CUDA exists. It complements the synthetic all-ops coverage in
//! `stark::constraint_ir::device`'s own unit test.
//!
//! The folder (`compute_transition_prover`) is the oracle: it is the production
//! prove path, independently pinned by the prove→verify suites and
//! cross-version verification.

use math::field::element::FieldElement;
use stark::constraint_ir::{DeviceProgram, eval_device_program};
use stark::frame::Frame;
use stark::proof::options::GoldilocksCubicProofOptions;
use stark::table::TableView;
use stark::traits::{AIR, TransitionEvaluationContext};

use super::test_rng::SplitMix64;
use crate::tables::types::{GoldilocksExtension, GoldilocksField};
use crate::test_utils::*;

type Gl = GoldilocksField;
type Ext3 = GoldilocksExtension;
type Fp = FieldElement<Gl>;
type Fp3 = FieldElement<Ext3>;

const TRIALS: usize = 200;

fn fp3(rng: &mut SplitMix64) -> Fp3 {
    Fp3::new([
        Fp::from(rng.next_u64()),
        Fp::from(rng.next_u64()),
        Fp::from(rng.next_u64()),
    ])
}

/// Extension element → raw `[u64; 3]` limbs (the device representation).
fn enc(x: &Fp3) -> [u64; 3] {
    let limbs = x.value();
    [*limbs[0].value(), *limbs[1].value(), *limbs[2].value()]
}

/// Device differential for one production AIR: lower the captured program once,
/// then assert on random two-step prover frames that the flat-blob walk matches
/// the compiled folder, base and extension constraints alike.
fn check_air_device(
    air: &dyn AIR<Field = Gl, FieldExtension = Ext3, PublicInputs = ()>,
    label: &str,
) {
    let n = air.context().num_transition_constraints;
    let num_base = air.num_base_transition_constraints();
    let (n_main, n_aux) = air.trace_layout();

    let prog = air.constraint_program();
    let dev = DeviceProgram::lower(prog);
    assert_eq!(dev.roots.len(), n, "[{label}] one root per constraint");
    assert_eq!(
        dev.num_base as usize, num_base,
        "[{label}] num_base preserved"
    );

    let mut rng = SplitMix64(0xDECA_FBAD ^ label.len() as u64);
    for trial in 0..TRIALS {
        let mk_step = |rng: &mut SplitMix64| {
            let main: Vec<Fp> = (0..n_main).map(|_| Fp::from(rng.next_u64())).collect();
            let aux: Vec<Fp3> = (0..n_aux).map(|_| fp3(rng)).collect();
            TableView::new(vec![main], vec![aux])
        };
        let frame = Frame::<Gl, Ext3>::new(vec![mk_step(&mut rng), mk_step(&mut rng)]);
        let challenges = vec![fp3(&mut rng), fp3(&mut rng)]; // [z, alpha]
        let alphas: Vec<Fp3> = (0..air.max_bus_elements() + 2)
            .map(|_| fp3(&mut rng))
            .collect();
        let offset = fp3(&mut rng);

        // Raw-limb inputs for the device walk, extracted from the frame.
        let main_raw: Vec<Vec<u64>> = (0..2)
            .map(|off| {
                let step = frame.get_evaluation_step(off);
                (0..n_main)
                    .map(|c| *step.get_main_evaluation_element(0, c).value())
                    .collect()
            })
            .collect();
        let aux_raw: Vec<Vec<[u64; 3]>> = (0..2)
            .map(|off| {
                let step = frame.get_evaluation_step(off);
                (0..n_aux)
                    .map(|c| enc(step.get_aux_evaluation_element(0, c)))
                    .collect()
            })
            .collect();
        let rap_raw: Vec<[u64; 3]> = challenges.iter().map(enc).collect();
        let alpha_raw: Vec<[u64; 3]> = alphas.iter().map(enc).collect();
        let off_raw = enc(&offset);

        // Oracle: the compiled prover folder.
        let ctx = TransitionEvaluationContext::new_prover(
            frame.as_row_frame(),
            &challenges,
            &alphas,
            &offset,
        );
        let mut f_base = vec![Fp::zero(); num_base];
        let mut f_ext = vec![Fp3::zero(); n];
        air.compute_transition_prover(&ctx, &mut f_base, &mut f_ext);

        // Device walk over the flat blob.
        let mut d_base = vec![0u64; num_base];
        let mut d_ext = vec![[0u64; 3]; n];
        eval_device_program(
            &dev,
            &main_raw,
            &aux_raw,
            &rap_raw,
            &alpha_raw,
            off_raw,
            &mut d_base,
            &mut d_ext,
        );

        for c in 0..num_base {
            assert_eq!(
                d_base[c],
                *f_base[c].value(),
                "[{label}] folder vs device, base constraint {c}, trial {trial}"
            );
        }
        for c in num_base..n {
            assert_eq!(
                d_ext[c],
                enc(&f_ext[c]),
                "[{label}] folder vs device, ext constraint {c}, trial {trial}"
            );
        }
    }
}

#[test]
fn all_table_programs_lower_and_match_folders() {
    let opts = GoldilocksCubicProofOptions::with_blowup(2)
        .map(crate::security_posture::stark_options)
        .expect("blowup=2 valid");
    let airs = production_airs(&opts);
    assert_eq!(
        airs.len(),
        NUM_PRODUCTION_AIRS,
        "production AIR list changed size"
    );

    for (label, air) in &airs {
        check_air_device(&**air, label);
    }
    use crate::call_tables::{CallTable, call_table_air};
    for kind in [
        CallTable::Sha256,
        CallTable::Sha256Round,
        CallTable::Sha256Schedule,
        CallTable::Sha256K,
    ] {
        let air = call_table_air(kind, 0, &opts).expect("SHA-256 AIR");
        check_air_device(&*air, air.name());
    }
    for kind in [
        CallTable::Arith256,
        CallTable::Arith256Wide,
        CallTable::Arith256Div,
    ] {
        let air = call_table_air(kind, 0, &opts).expect("arithmetic AIR");
        check_air_device(&*air, air.name());
    }
}

/// The BLS12-381 and BN254 field tables are call tables, outside
/// the production list above: their programs lower and match their folders
/// too.
#[test]
fn the_field_call_programs_lower_and_match_folders() {
    let opts = GoldilocksCubicProofOptions::with_blowup(2)
        .map(crate::security_posture::stark_options)
        .expect("blowup=2 valid");
    for field in executor::fp381::Field::ALL {
        let air = create_fp381_air(&opts, field);
        check_air_device(&air, crate::tables::fp381::name(field));
    }
}

/// The bn254 multiplication's two call tables (its call row's degree-2 and
/// its step row's degree-3 constraints): their programs lower and match
/// their folders.
#[test]
fn the_bn254_call_programs_lower_and_match_folders() {
    use crate::call_tables::{CallTable, call_table_air};
    let opts = GoldilocksCubicProofOptions::with_blowup(2)
        .map(crate::security_posture::stark_options)
        .expect("blowup=2 valid");
    for kind in [CallTable::Bn254Steps, CallTable::Bn254] {
        let air = call_table_air(kind, 0, &opts).expect("bn254 AIR");
        check_air_device(&*air, air.name());
    }
}

/// The JUMPDEST call's table (its 139 degree-2 constraints and 84
/// interactions, the chain's two at `A − F` and `A − E`) and its fixed step
/// table: their programs lower and match their folders.
#[test]
fn the_jumpdest_programs_lower_and_match_folders() {
    use crate::call_tables::{CallTable, call_table_air};
    let opts = GoldilocksCubicProofOptions::with_blowup(2)
        .map(crate::security_posture::stark_options)
        .expect("blowup=2 valid");
    for kind in [CallTable::Jumpdest, CallTable::JumpdestStep] {
        let air = call_table_air(kind, 0, &opts).expect("JUMPDEST AIR");
        check_air_device(&*air, air.name());
    }
}
