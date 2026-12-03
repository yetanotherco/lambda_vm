use super::{
    BLOCK_REST_BUILD_BYTES, BLOCK_REST_LAYOUT_BYTES, BlockOptions, parse_rest_build,
    rest_layout_label,
};

/// `BLOCK_WHIR_REST_BUILD`: unset is no cap beyond the gate (production);
/// a positive MiB count is the cap in bytes; anything else is an error.
#[test]
fn the_build_cap_word_takes_a_positive_mib_count() {
    assert_eq!(parse_rest_build(None), Ok(None));
    for (value, bytes) in [("2048", 2usize << 30), (" 1 ", 1 << 20)] {
        assert_eq!(parse_rest_build(Some(value)), Ok(Some(bytes)), "{value}");
    }
    for value in ["", "0", "-1", "2 GiB", "all"] {
        assert!(parse_rest_build(Some(value)).is_err(), "{value}");
    }
}

/// The layout line says waves only where the rest is laid out in waves:
/// the streamed finish that slides has a gate and no waves.
#[test]
fn the_layout_line_says_waves_only_where_the_rest_builds_in_waves() {
    let mut options = BlockOptions::production();
    options.finish_stream = true;
    options.finish_cuts = true;
    assert!(options.rest_streams());
    assert_eq!(
        rest_layout_label(&options, true),
        "a gate of 8192 MiB, sliding (no waves)"
    );
    assert_eq!(rest_layout_label(&options, false), "waves of 8192 MiB");
    options.rest_layout_bytes = None;
    assert_eq!(
        rest_layout_label(&options, true),
        "no gate, sliding (no waves)"
    );
    assert_eq!(rest_layout_label(&options, false), "waves of all at once");
    options.rest_layout_bytes = Some(2 << 30);
    options.finish_stream = false;
    assert!(!options.rest_streams());
    assert_eq!(rest_layout_label(&options, true), "waves of 2048 MiB");
    options.finish_stream = true;
    options.layout_workers = 0;
    assert_eq!(rest_layout_label(&options, true), "waves of 2048 MiB");
}

/// The rest holds up to 8 GiB, building up to the gate, by default;
/// `BLOCK_WHIR_REST_LAYOUT` and `BLOCK_WHIR_REST_BUILD` set either in MiB
/// (a cap equal to the gate's budget is the gate alone).
#[test]
fn the_rest_holds_8_gib_building_up_to_the_gate_by_default() {
    assert_eq!(BLOCK_REST_LAYOUT_BYTES, 8 << 30);
    assert_eq!(BLOCK_REST_BUILD_BYTES, 8 << 30);
    assert_eq!(BLOCK_REST_BUILD_BYTES, BLOCK_REST_LAYOUT_BYTES);
    assert_eq!(parse_rest_build(Some("4096")), Ok(Some(4 << 30)));
    let options = BlockOptions::production();
    assert_eq!(options.rest_layout_bytes, Some(BLOCK_REST_LAYOUT_BYTES));
    assert_eq!(options.rest_build_bytes, Some(BLOCK_REST_BUILD_BYTES));
    assert_eq!(parse_rest_build(Some("2048")), Ok(Some(2 << 30)));
    let earlier = crate::tables::trace_builder::gate::ByteGate::new(2 << 30);
    let rolled_back =
        crate::tables::trace_builder::gate::ByteGate::new(2 << 30).with_build(Some(2 << 30));
    assert_eq!(rolled_back.build(), earlier.build());
    assert_eq!(rolled_back.budget(), earlier.budget());
}
