use super::*;

#[test]
// The B2L fields exist only under a BLAKE2b hash.
#[cfg_attr(
    not(any(feature = "blake2b-256", feature = "blake2b-320")),
    allow(clippy::needless_update)
)]
fn stated_heights_stop_at_the_format_chunk_caps() {
    use crate::lfm::b3l_tables::{CHUNK_LOG, MUX_CHUNK_LOG};
    assert_eq!((WLFM_CHUNK_LOG, CHUNK_LOG, MUX_CHUNK_LOG), (22, 19, 22));
    let base = || {
        (
            vec![vec![8], vec![16, 4]],
            B3lShape {
                rounds: vec![8],
                heads: vec![8],
                muxes: vec![8],
                caps: vec![8],
                cap_reads: vec![8],
                ..B3lShape::default()
            },
        )
    };
    let (chunks, lean) = base();
    assert!(stated_heights_within_format(&chunks, &lean));
    // Each kind at its cap is admitted, one variable more is refused.
    type Edit = fn(&mut Vec<Vec<usize>>, &mut B3lShape, usize);
    let kinds: [(&str, u32, Edit); 6] = [
        ("chip", WLFM_CHUNK_LOG, |c, _, n| c[1][0] = n),
        ("round", CHUNK_LOG, |_, l, n| l.rounds[0] = n),
        ("head", CHUNK_LOG, |_, l, n| l.heads[0] = n),
        ("mux", MUX_CHUNK_LOG, |_, l, n| l.muxes[0] = n),
        ("cap", MUX_CHUNK_LOG, |_, l, n| l.caps[0] = n),
        ("cap read", MUX_CHUNK_LOG, |_, l, n| l.cap_reads[0] = n),
    ];
    for (name, log, edit) in kinds {
        for (rows, admitted) in [(1usize << log, true), (1 << (log + 1), false)] {
            let (mut chunks, mut lean) = base();
            edit(&mut chunks, &mut lean, rows);
            assert_eq!(
                stated_heights_within_format(&chunks, &lean),
                admitted,
                "{name} at {rows} rows"
            );
        }
    }
}

/// A worker frame whose only lean compressions are BLAKE2b ones passes the
/// frame's table-shape check, as one with BLAKE3 or both families does: the
/// check takes B2L rounds and heads as lean tables, as the ordinary shape
/// builder registers them. A frame with a family's heads and none of its
/// rounds is still refused.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn a_blake2b_only_worker_frame_passes_the_shape_check() {
    let n = whir_lfm_airs(&air_options()).air_refs().len();
    let frame = |b3l: B3lShape| LeafArtifacts {
        program_id: core::array::from_fn(|_| 0),
        hash_chunks: 1,
        chips: [false; 3],
        lfm_chunks: vec![vec![8]; n],
        b3l,
        prepared: Vec::new(),
    };
    let roots = |count: usize| -> Result<Vec<Commitment>, String> {
        Ok((0..count)
            .map(|i| core::array::from_fn(|_| i as u8))
            .collect())
    };
    let shape_refusal = |b3l: B3lShape| -> bool {
        matches!(
            frame(b3l).shaped(None, None, roots),
            Err(e) if e == "invalid worker leaf table shapes"
        )
    };
    for (b3, b2) in [(3usize, 0usize), (0, 3), (2, 3)] {
        let lean = B3lShape::of_rows_with_tail(b3, b2, 0, 0, 0, false);
        assert!(!shape_refusal(lean), "{b3} B3L and {b2} B2L compressions");
    }
    let mut no_rounds = B3lShape::of_rows_with_tail(0, 3, 0, 0, 0, false);
    no_rounds.b2l_rounds.clear();
    assert!(shape_refusal(no_rounds), "B2L heads without B2L rounds");
}
