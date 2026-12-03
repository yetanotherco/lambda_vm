use super::{AirRef, keccak_rnd_range, parse_rest_airs_beside, same_air};
use crate::tables::keccak_rnd::KeccakRndForm;
use crate::test_utils::create_keccak_rnd_air_for;
use stark::proof::options::ProofOptions;

/// The streamed KECCAK_RND knob: the default unset or empty (`None`);
/// asked for at `1`; off at `0` (the rollback); any other word refuses.
#[test]
fn the_stream_keccak_rnd_knob_is_on_by_default_and_refuses_other_words() {
    for unset in [None, Some(""), Some(" ")] {
        assert_eq!(
            super::parse_stream_keccak_rnd(unset).expect("the default"),
            None
        );
    }
    assert_eq!(
        super::parse_stream_keccak_rnd(Some("1")).expect("on"),
        Some(true)
    );
    assert_eq!(
        super::parse_stream_keccak_rnd(Some(" 0\n")).expect("off"),
        Some(false)
    );
    for bad in ["yes", "2", "on", "off"] {
        assert!(super::parse_stream_keccak_rnd(Some(bad)).is_err(), "{bad}");
    }
}

/// KECCAK_RND's own groups knob: on unset, empty or `1` (the default);
/// off at `0` (the rollback); any other word refuses.
#[test]
fn the_keccak_rnd_own_groups_knob_is_on_by_default_and_refuses_other_words() {
    for on in [None, Some(""), Some("1"), Some(" 1\n")] {
        assert!(super::parse_own_keccak_rnd_groups(on).expect("a word it takes"));
    }
    assert!(!super::parse_own_keccak_rnd_groups(Some("0")).expect("off"));
    for bad in ["yes", "2", "on"] {
        assert!(
            super::parse_own_keccak_rnd_groups(Some(bad)).is_err(),
            "{bad}"
        );
    }
}

/// The arrivals measurement's knob: off unset, empty or `0`; on at `1`;
/// any other word refuses.
#[test]
fn the_arrivals_knob_is_off_by_default_and_refuses_other_words() {
    for off in [None, Some(""), Some("0")] {
        assert!(!super::parse_keccak_rnd_arrivals(off).expect("a word it takes"));
    }
    assert!(super::parse_keccak_rnd_arrivals(Some("1")).expect("on"));
    assert!(super::parse_keccak_rnd_arrivals(Some("yes")).is_err());
}

/// The knob: on unset, empty or `1`; off at `0` (the rollback); any other
/// word refuses.
#[test]
fn the_rest_airs_knob_is_on_by_default_and_refuses_other_words() {
    for on in [None, Some(""), Some("1"), Some(" 1 ")] {
        assert!(
            parse_rest_airs_beside(on).expect("a word it takes"),
            "{on:?}"
        );
    }
    assert!(!parse_rest_airs_beside(Some("0")).expect("off"));
    assert!(!parse_rest_airs_beside(Some(" 0\n")).expect("off"));
    for bad in ["2", "on", "true", "yes"] {
        assert!(parse_rest_airs_beside(Some(bad)).is_err(), "{bad}");
    }
}

/// The page tables go next unless the knob says `0`.
#[test]
fn the_pages_first_knob_is_on_by_default_and_refuses_other_words() {
    for on in [None, Some(""), Some("1"), Some(" 1\n")] {
        assert!(super::parse_pages_first(on).expect("on"), "{on:?}");
    }
    assert!(!super::parse_pages_first(Some("0")).expect("off"));
    for bad in ["2", "on", "true", "yes"] {
        assert!(super::parse_pages_first(Some(bad)).is_err(), "{bad}");
    }
}

/// ★ The early KECCAK_RND AIRs, built as the streamed rest builds them,
/// are the run's set's at KECCAK_RND's places under either form, and
/// [`same_air`] refuses another name, another form, or another table's
/// AIR.
#[test]
fn the_early_keccak_rnd_airs_are_the_run_sets() {
    let opts = ProofOptions::default_test_options();
    let elf = crate::test_utils::asm_elf_bytes("test_keccak_multi");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &program,
        &[],
        0,
        1 << 20,
    )
    .expect("pages");
    let counts = crate::TableCounts {
        cpu: 1,
        lt: 1,
        memw: 1,
        memw_aligned: 1,
        load: 1,
        mul: 1,
        dvrm: 1,
        shift: 1,
        branch: 1,
        memw_register: 1,
        eq: 1,
        bytewise: 1,
        store: 1,
        cpu32: 1,
        keccak: 1,
        keccak_rnd: 3,
        ecsm: 1,
        ecdas: 1,
        hint: 1,
        copy: 2,
        blake3: 1,
        is_wh: 1,
        ecrec: 1,
    };
    let inputs =
        crate::BlockAirInputs::new(&opts, &program, vec![1 << 4], &[]).expect("the AIR inputs");
    let range = keccak_rnd_range(&counts).expect("KECCAK_RND's range");
    assert_eq!(range.len(), counts.keccak_rnd);
    for form in [KeccakRndForm::Lean, KeccakRndForm::Full] {
        let airs = crate::block_airs(
            &program,
            &opts,
            &pages,
            &counts,
            &inputs,
            form,
            crate::tables::memw_aligned::MemwAlignedOrder::Limbs,
            crate::tables::register::RegisterFormat::InRow,
            crate::tables::ecdas::EcdasForm::Bytes,
        );
        let refs = airs.air_refs();
        let early = |i: usize, form: KeccakRndForm| {
            Box::new(create_keccak_rnd_air_for(&opts, form).with_name(&format!("KECCAK_RND[{i}]")))
                as crate::VmAir
        };
        for (i, position) in range.clone().enumerate() {
            let own = early(i, form);
            same_air(own.as_ref(), refs[position])
                .unwrap_or_else(|e| panic!("{form:?} KECCAK_RND[{i}]: {e:?}"));
            // Named for another table, or of the other form: refused.
            let misnamed = early(i + 1, form);
            assert!(same_air(misnamed.as_ref(), refs[position]).is_err());
            let other = match form {
                KeccakRndForm::Lean | KeccakRndForm::LeanLocal => KeccakRndForm::Full,
                KeccakRndForm::Full => KeccakRndForm::Lean,
            };
            assert!(
                same_air(early(i, other).as_ref(), refs[position]).is_err(),
                "{form:?}: the other form's AIR at {position}"
            );
        }
        // Another table's AIR at a KECCAK_RND place.
        let first: AirRef<'_> = refs[0];
        assert!(same_air(first, refs[range.start]).is_err());
    }
}
