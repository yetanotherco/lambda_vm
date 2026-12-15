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
