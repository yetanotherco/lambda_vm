use super::*;

#[test]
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
