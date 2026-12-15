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
        let lean = B3lShape::of_rows_with_tail(b3, b2, 0, 0, 0, false, None);
        assert!(!shape_refusal(lean), "{b3} B3L and {b2} B2L compressions");
    }
    let mut no_rounds = B3lShape::of_rows_with_tail(0, 3, 0, 0, 0, false, None);
    no_rounds.b2l_rounds.clear();
    assert!(shape_refusal(no_rounds), "B2L heads without B2L rounds");
}

/// Split remainders (route 2's level 1, [`chip_chunk_rows_split`]): off is today's cut; on, a
/// remainder splits as its top power of two plus the rest padded only when that saves at least
/// 2^[`SPLIT_MIN_SAVING_LOG`] padded rows. The kinds pricing's two cliffs: level 1's XALU on
/// 25475471 and its LANES on 25481021.
#[test]
fn split_remainders_cut_only_where_they_save() {
    let m = 1usize << 20;
    for (real, cut) in [
        (4_462_863usize, 20u32),
        (2_647_835, 20),
        (600_000, 20),
        (5 * m, 20),
    ] {
        let padded = crate::lfm::layout::padded_rows(real);
        assert_eq!(
            chip_chunk_rows_split(real, padded, cut, false),
            chip_chunk_rows(real, padded, cut),
            "off is today's cut"
        );
    }
    let cut =
        |real: usize| chip_chunk_rows_split(real, crate::lfm::layout::padded_rows(real), 20, true);
    assert_eq!(cut(4_462_863), vec![m, m, m, m, 1 << 18, 1 << 13]);
    assert_eq!(cut(2_647_835), vec![m, m, 1 << 19, 1 << 15]);
    // A remainder just over a power of two inside one table: split too (600,000 = 2^19 + 75,712).
    assert_eq!(cut(600_000), vec![1 << 19, 1 << 17]);
    // Exact chunks, a power-of-two remainder, a saving under 2^17: unchanged.
    assert_eq!(cut(5 * m), vec![m; 5]);
    assert_eq!(cut(4 * m + (1 << 18)), vec![m, m, m, m, 1 << 18]);
    assert_eq!(cut(4 * m + (1 << 19) - 1000), vec![m, m, m, m, 1 << 19]);
    // Every split keeps the rows: the tables cover the real rows.
    for real in [4_462_863usize, 2_647_835, 600_000, 3 * m + 1] {
        assert!(cut(real).iter().sum::<usize>() >= real);
    }
}
