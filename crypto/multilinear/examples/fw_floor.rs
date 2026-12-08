//! PoC C, piece 4 + 5: the opening floor of a pinned final WHIR level.
//!
//! RELATION PROVED: one WHIR evaluation claim `f(z) = y` on ONE committed
//! base-field multilinear of `2^n` dense pseudo-random values (no AIR, no
//! argument). This is the opening part of the proposed final level only.
//!
//! Usage: fw_floor <log_blowup> <num_vars> <reps> [seed]
//! Profile: first fold 4, fold 4, shrink 2, final polynomial <= 9 vars,
//! 144-bit query target over a 7-round union, 18 query-grind bits, no cap.

use std::time::Instant;

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as F,
};
use multilinear::{
    mle::Mle,
    whir::Domain,
    whir_chain::{
        ChainConfig, ChainProof, FinalPoly, FirstFold, GrindBits, RoundOpenings, WhirFolds,
        commit, prove, verify,
    },
    whir_round::poc_query_log,
};
use rayon::prelude::*;

type FE = FieldElement<F>;
type EE = FieldElement<Ext>;

fn sponge() -> multilinear::whir_hash::WhirSponge {
    let mut t = multilinear::whir_hash::whir_sponge();
    t.append_bytes(b"pocC-final-wrap-floor");
    t
}

fn config(lb: usize, n: usize) -> ChainConfig {
    let mut cfg = ChainConfig::with_security_folds(
        lb,
        4,
        WhirFolds::First(FirstFold::new(4).unwrap()),
        n,
        144,
        GrindBits::query_only(18),
    );
    cfg.format.final_poly = FinalPoly::vars(9).unwrap();
    cfg.with_whir_rounds(2, 144, n).unwrap()
}

/// Siblings a deduplicated frontier carries for `positions` in a tree of
/// `leaves` leaves: at every level, the siblings of the needed nodes that are
/// not themselves needed.
fn frontier(leaves: usize, positions: &[usize]) -> usize {
    let mut level: Vec<usize> = positions.to_vec();
    level.sort_unstable();
    level.dedup();
    let mut size = leaves;
    let mut count = 0;
    while size > 1 {
        for &i in &level {
            if level.binary_search(&(i ^ 1)).is_err() {
                count += 1;
            }
        }
        level = level.iter().map(|i| i >> 1).collect();
        level.dedup();
        size >>= 1;
    }
    count
}

/// Worst-case frontier for `q` distinct leaves in a depth-`h` tree.
fn frontier_max(h: usize, q: usize) -> usize {
    let c = (usize::BITS - (q.max(1) - 1).leading_zeros()) as usize;
    let c = c.min(h);
    q * (h - c) + (1usize << c) - q
}

fn ledger(proof: &ChainProof<F, Ext>, log: &[(usize, Vec<usize>)]) {
    let (mut sum_b, mut root_b, mut ood_b, mut nonce_b, mut val_b, mut next_b, mut path_b) =
        (0, 0, 0, 0, 0, 0, 0);
    for (r, round) in proof.rounds.iter().enumerate() {
        let s: usize = round.sumcheck.iter().map(|p| p.evaluations.len()).sum();
        sum_b += s * 24;
        root_b += round.next_root.map_or(0, |_| 32);
        ood_b += round.ood_value.as_ref().map_or(0, |_| 24);
        nonce_b += 8 * [round.nonces.folding, round.nonces.ood, round.nonces.query]
            .iter()
            .filter(|&&x| x != 0)
            .count();
        let (cur_vals, cur_elem, cur_paths, next_vals, nq) = match &round.openings {
            RoundOpenings::Base(p) => (
                p.current.iter().map(|c| c.values.len()).sum::<usize>(),
                8,
                p.current
                    .iter()
                    .map(|c| c.proof.merkle_path.len())
                    .sum::<usize>()
                    + p.next.iter().map(|c| c.proof.merkle_path.len()).sum::<usize>(),
                p.next.iter().map(|c| c.values.len()).sum::<usize>(),
                p.current.len(),
            ),
            RoundOpenings::Extension(p) => (
                p.current.iter().map(|c| c.values.len()).sum::<usize>(),
                24,
                p.current
                    .iter()
                    .map(|c| c.proof.merkle_path.len())
                    .sum::<usize>()
                    + p.next.iter().map(|c| c.proof.merkle_path.len()).sum::<usize>(),
                p.next.iter().map(|c| c.values.len()).sum::<usize>(),
                p.current.len(),
            ),
            RoundOpenings::BaseJoint(p) => (
                p.current.iter().map(|c| c.values.len()).sum::<usize>(),
                8,
                p.current
                    .iter()
                    .map(|c| c.proof.merkle_path.len())
                    .sum::<usize>()
                    + p.next.iter().map(|c| c.proof.merkle_path.len()).sum::<usize>(),
                p.next.iter().map(|c| c.values.len()).sum::<usize>(),
                p.current.len(),
            ),
            RoundOpenings::BaseGrouped(_) => panic!("grouped round 0 not used here"),
        };
        val_b += cur_vals * cur_elem;
        next_b += next_vals * 24;
        path_b += cur_paths * 32;
        println!(
            "round {r}: sumcheck evals {s}, root {}, ood {}, queries {nq}, opened values {cur_vals} x {cur_elem} B, next values {next_vals}, path nodes {cur_paths}",
            round.next_root.is_some(),
            round.ood_value.is_some()
        );
    }
    let mut fr_actual = 0;
    let mut fr_max = 0;
    for (t, (bound, pos)) in log.iter().enumerate() {
        let h = bound.trailing_zeros() as usize;
        let mut d = pos.clone();
        d.sort_unstable();
        d.dedup();
        let a = frontier(*bound, pos);
        let m = frontier_max(h, pos.len());
        println!(
            "tree {t}: depth {h}, queries {} ({} distinct), frontier {a} (max {m})",
            pos.len(),
            d.len()
        );
        fr_actual += a;
        fr_max += m;
    }
    let other = sum_b + root_b + ood_b + nonce_b + next_b + 24;
    println!(
        "BYTES sumcheck {sum_b} roots {root_b} ood {ood_b} nonces {nonce_b} final_poly+final {} values {val_b} paths_naive {path_b}",
        next_b + 24
    );
    println!(
        "BYTES naive_total {} | frontier_actual {} ({} nodes) -> dedup_total {} | frontier_max {} ({} nodes) -> fixed_total {}",
        other + val_b + path_b,
        fr_actual * 32,
        fr_actual,
        other + val_b + fr_actual * 32,
        fr_max * 32,
        fr_max,
        other + val_b + fr_max * 32
    );
}

fn stats(label: &str, mut v: Vec<f64>) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = v[v.len() / 2];
    let p95 = v[((v.len() as f64 * 0.95).ceil() as usize).min(v.len()) - 1];
    println!(
        "TIME {label}: n={} min {:.3} median {:.3} p95 {:.3} max {:.3} ms",
        v.len(),
        v[0],
        med,
        p95,
        v[v.len() - 1]
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lb: usize = args.get(1).map_or(3, |s| s.parse().unwrap());
    let n: usize = args.get(2).map_or(27, |s| s.parse().unwrap());
    let reps: usize = args.get(3).map_or(30, |s| s.parse().unwrap());
    let seed: u64 = args.get(4).map_or(25475471, |s| s.parse().unwrap());

    let cfg = config(lb, n);
    println!("RELATION: one WHIR evaluation claim on one dense base polynomial (opening floor only)");
    println!(
        "config: lb {lb} n {n} schedule {:?} queries {:?} domain logs {:?} final_round {:?} fold_word {:#x} num_queries {} grind {:?}",
        cfg.schedule(n),
        cfg.round_queries(n),
        cfg.round_domain_logs(n),
        cfg.final_round(n),
        cfg.fold_word(),
        cfg.num_queries,
        cfg.grind
    );

    let t = Instant::now();
    let evals: Vec<FE> = (0..1u64 << n)
        .into_par_iter()
        .map(|i| {
            let mut x = i ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            x ^= x >> 33;
            FE::from(x)
        })
        .collect();
    let f = Mle::new(evals).unwrap();
    let z: Vec<EE> = (0..n as u64)
        .map(|i| {
            EE::new([
                FE::from(seed ^ (101 + 7 * i)),
                FE::from(3 + 11 * i + seed),
                FE::from(17 + 5 * i),
            ])
        })
        .collect();
    let y = f.evaluate_in(&z).unwrap();
    println!("setup {:.2} s", t.elapsed().as_secs_f64());

    let t = Instant::now();
    let (commitment, domain) = commit::<F>(&f, &cfg, true).unwrap();
    println!("PROVE commit {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let proof = prove::<F, Ext, _>(&f, &z, &commitment, &domain, &cfg, &mut sponge()).unwrap();
    println!("PROVE open {:.2} s", t.elapsed().as_secs_f64());
    let root = commitment.root();
    drop(commitment);
    drop(f);

    poc_query_log::enable(true);
    verify::<F, Ext, _>(&proof, &root, &z, y, &domain, &cfg, &mut sponge()).expect("verifies");
    poc_query_log::enable(false);
    let log = poc_query_log::take();
    ledger(&proof, &log);

    // Negative check: a wrong claim is refused.
    let bad = y + EE::one();
    assert!(verify::<F, Ext, _>(&proof, &root, &z, bad, &domain, &cfg, &mut sponge()).is_err());
    println!("NEGATIVE wrong claim refused");

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut single = Vec::new();
    let mut pooled = Vec::new();
    for _ in 0..reps + 1 {
        let t = Instant::now();
        one.install(|| {
            let d = Domain::<F>::new(n + lb).unwrap();
            verify::<F, Ext, _>(&proof, &root, &z, y, &d, &cfg, &mut sponge()).unwrap();
        });
        single.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let d = Domain::<F>::new(n + lb).unwrap();
        verify::<F, Ext, _>(&proof, &root, &z, y, &d, &cfg, &mut sponge()).unwrap();
        pooled.push(t.elapsed().as_secs_f64() * 1e3);
    }
    stats("verify_1thread", single[1..].to_vec());
    stats("verify_pool", pooled[1..].to_vec());
}
