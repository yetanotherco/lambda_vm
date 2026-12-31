//! Test-only items of layout v3's items.

use super::*;

/// The next full check begun fails, whatever its program (process wide).
pub(crate) static FAIL_NEXT_CHECK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A check that failed, left unjoined as a failed prove leaves it.
#[cfg(all(feature = "designb-v3", feature = "cuda", feature = "test-security"))]
pub(crate) fn leave_a_failed_check() {
    checks().push(std::thread::spawn(|| Err("failed by a test".into())));
}

/// The reduction of every template from its items (in this block).
pub(crate) fn reductions(items: &mut [It], tmpls: &[impl AsRef<Tmpl>]) -> Vec<Red> {
    reductions_but(items, tmpls, &[], false)
}

/// A template piece at its low point: the constant per column, one sum per (lane, column).
pub(crate) struct TSums {
    pub(crate) s0: Vec<FEE>,
    pub(crate) pairs: Vec<(u32, u32, FEE)>,
}

/// Template `t`'s piece (`start`, `d`) of chip `c` at `eqd` (the low `d` coordinates' eq table).
pub(crate) fn tmpl_sums(
    t: &Tmpl,
    rom: &RomMap,
    c: usize,
    start: usize,
    d: usize,
    eqd: &[FEE],
    w: usize,
) -> TSums {
    let mut s0 = vec![FEE::zero(); w];
    // (lane, column) as one dense number.
    let mut pairs: IdMap<u64, FEE> = IdMap::default();
    let end = start + (1usize << d);
    // The leaf holding `start`.
    let mut l = t.first.partition_point(|f| (f[c] as usize) <= start) - 1;
    let mut row = start;
    while row < end {
        let b = &rom[&t.bodies[l]];
        let f0 = t.first[l][c] as usize;
        let r = b.rows[c] as usize;
        let hi = (f0 + r).min(end);
        let wo = t.woff[l] as usize;
        while row < hi {
            let rr = row - f0;
            let e = &eqd[row - start];
            for col in 0..w {
                let k = rr * w + col;
                let v = &b.cst[c][k];
                let wd = b.word[c][k];
                if wd != NONE {
                    let li = wo + wd as usize;
                    *pairs
                        .entry(u64::from(t.lane[li]) * w as u64 + col as u64)
                        .or_insert_with(FEE::zero) += *e;
                    let off = t.cst_off[li];
                    if off != 0 {
                        s0[col] += &(v + &fe_i64(off)) * e;
                        continue;
                    }
                }
                if *v != FE::zero() {
                    s0[col] += v * e;
                }
            }
            row += 1;
        }
        l += 1;
    }
    let pairs = by_lane(pairs, w);
    TSums { s0, pairs }
}
