//! Test-only items of the closed K / C groups.

use super::*;

/// A record of `reps` repeats of [A(own o), B(own o + 1, carried 2, val 7)] (own moving by 5 a
/// repeat), then one leaf with a literal lane, then 3 more repeats at another start (tests).
pub(crate) fn test_rec(reps: u32) -> GroupRec {
    let run = |body: u128, count: u32, base: Vec<Rc>, stride: Vec<i64>| Run {
        body,
        count,
        base,
        stride,
    };
    let mut runs = Vec::new();
    for q in 0..u64::from(reps) {
        runs.push(run(0xa, 1, vec![Rc::Own(5 * q)], vec![0]));
        runs.push(run(
            0xb,
            1,
            vec![Rc::Own(5 * q + 1), Rc::Carried(2), Rc::Val(7)],
            vec![0, 0, 0],
        ));
    }
    runs.push(run(0xc, 1, vec![Rc::Slot(0), Rc::Own(9)], vec![0, 0]));
    for q in 0..3u64 {
        runs.push(run(0xa, 1, vec![Rc::Own(100 + 5 * q)], vec![0]));
        runs.push(run(
            0xb,
            1,
            vec![Rc::Own(100 + 5 * q + 1), Rc::Carried(2), Rc::Val(7)],
            vec![0, 0, 0],
        ));
    }
    GroupRec {
        runs,
        slots: vec![42],
        addrs: 200,
        b3: 0,
        b2: 0,
        outputs: Vec::new(),
        unread: Vec::new(),
        front_reads: Vec::new(),
        label: 0,
        label_fixed: false,
        stream: [0; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
    }
}
