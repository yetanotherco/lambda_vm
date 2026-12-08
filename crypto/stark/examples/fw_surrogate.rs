//! PoC C, piece 8: a full-cost SURROGATE of the pinned final level.
//!
//! RELATION PROVED: six synthetic tables at the design's fixed shapes
//! (D-FINALWRAP-astra.md: step 2^20 x 44, two BLAKE3-round slices 2^17 and
//! 2^16 x 384, head 2^15 x 224, byte 2^16 x 32, ROM 2^12 x 16), each with
//! synthetic constraints of the priced count and degree and synthetic bus
//! interactions of the priced count, over an ALL-ZERO witness (every
//! constraint and the bus balance hold trivially). This prices the verifier's
//! argument and opening work for that shape; it proves nothing about a
//! child proof.
//!
//! Usage: fw_surrogate <log_blowup> <reps> [scale]
//! `scale` multiplies every constraint and interaction count (sensitivity).

use std::time::Instant;

use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::{
    whir::Domain,
    whir_chain::{ChainProof, RoundOpenings},
    whir_round::poc_query_log,
    whir_chain::{
        ArgueFormat, ChainConfig, FinalPoly, GrindBits, GroupFold, NonceLayout, Round0Trees,
        StackVars, WhirFolds,
    },
    whir_commit::{LeafOrder, TreeDrop},
};
use stark::{
    constraints::builder::{ConstraintBuilder, ConstraintSet},
    lookup::{
        AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, Multiplicity,
        NullBoundaryConstraintBuilder, Packing,
    },
    multilinear_air::Uniforms,
    multilinear_block::{self, ArgueDeviation, BlockCommitted, Narrowing},
    multilinear_table::{
        CommittedTable, TableLayout, TableStatement, batched::VerifierChecks, global_layouts,
    },
    proof::options::ProofOptions,
    traits::AIR,
};

type FE = FieldElement<Fp>;

/// Synthetic constraints: `count` constraints of `degree` (2 or 3), together
/// reading every one of `width` columns.
#[derive(Clone)]
struct Synth {
    width: usize,
    count: usize,
    degree: usize,
}

impl ConstraintSet<Fp, Ext> for Synth {
    fn eval<B: ConstraintBuilder<Fp, Ext>>(&self, b: &mut B) {
        let per = self.width.div_ceil(self.count).max(self.degree);
        for j in 0..self.count {
            let col = |k: usize| (j * per + k) % self.width;
            let mut e = b.main(0, col(0));
            for k in 1..self.degree {
                e = e * b.main(0, col(k));
            }
            for k in self.degree..per {
                e = e + b.main(0, col(k));
            }
            b.emit_base(j, e);
        }
    }

    fn max_degree(&self) -> usize {
        self.degree
    }
}

type Air = AirWithBuses<Fp, Ext, NullBoundaryConstraintBuilder, (), Synth>;

/// One table: name, rows (log), columns, constraints, degree, interactions.
struct Shape {
    name: &'static str,
    log_rows: usize,
    width: usize,
    constraints: usize,
    degree: usize,
    interactions: usize,
}

fn shapes(scale: usize) -> Vec<Shape> {
    // Counts calibrated on today's compression-4 L3 (POC_SHAPE on n21,
    // block 25475471): a round chunk 379 cols / 64 roots / 130 interactions,
    // degree 3; a head 221 / 48 / 86, degree 3. Step = the fused ALU/select/
    // lanes/hint/public chips at the design's 44 columns.
    let s = |name, log_rows, width, constraints, degree, interactions| Shape {
        name,
        log_rows,
        width,
        constraints: constraints * scale,
        degree,
        interactions: interactions * scale,
    };
    vec![
        s("step", 20, 44, 40, 3, 16),
        s("round_a", 17, 384, 64, 3, 130),
        s("round_b", 16, 384, 64, 3, 130),
        s("byte", 16, 32, 8, 2, 4),
        s("head", 15, 224, 48, 3, 86),
        s("rom", 12, 16, 4, 2, 2),
    ]
}

fn air(shape: &Shape, options: &ProofOptions) -> Air {
    let interactions = (0..shape.interactions)
        .map(|i| {
            let c = |k: usize| 1 + (3 * i + k) % (shape.width - 1);
            let cols = [c(0), c(1), c(2)];
            if i % 2 == 0 {
                BusInteraction::sender(
                    (i % 8) as u64 + 1,
                    Multiplicity::Column(0),
                    Packing::Direct.columns(&cols),
                )
            } else {
                BusInteraction::receiver(
                    (i % 8) as u64 + 1,
                    Multiplicity::Column(0),
                    Packing::Direct.columns(&cols),
                )
            }
        })
        .collect();
    AirWithBuses::new(
        shape.width,
        AuxiliaryTraceBuildData { interactions },
        options,
        1,
        Synth {
            width: shape.width,
            count: shape.constraints,
            degree: shape.degree,
        },
    )
}

fn config(lb: usize) -> ChainConfig {
    let mut cfg = ChainConfig::with_security_folds(
        lb,
        4,
        WhirFolds::Uniform,
        27,
        144,
        GrindBits::query_only(18),
    );
    cfg.format.stack = StackVars::new(if lb == 3 { 27 } else { 26 }).unwrap();
    cfg.format.nonces = NonceLayout::Spent;
    cfg.format.argue = ArgueFormat::batched(30);
    cfg.format.group = GroupFold::Indexed;
    cfg.format.leaves = LeafOrder::Coset;
    cfg.format.round0 = Round0Trees::One;
    cfg.format.final_poly = FinalPoly::vars(9).unwrap();
    cfg.with_whir_rounds(2, 144, 27).unwrap()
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

fn ledger(proof: &ChainProof<Fp, Ext>, log: &[(usize, Vec<usize>)]) -> usize {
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
    other + val_b + fr_max * 32
}

fn stats(label: &str, mut v: Vec<f64>) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p95 = v[((v.len() as f64 * 0.95).ceil() as usize).min(v.len()) - 1];
    println!(
        "TIME {label}: n={} min {:.3} median {:.3} p95 {:.3} max {:.3} ms",
        v.len(),
        v[0],
        v[v.len() / 2],
        p95,
        v[v.len() - 1]
    );
}

/// The block's sponge, seeded with `FW_SEED` (a block number) so each
/// block's surrogate proof is an independent draw.
fn sponge() -> multilinear::whir_hash::WhirSponge {
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    let mut t = multilinear::whir_hash::whir_sponge();
    let seed = std::env::var("FW_SEED").unwrap_or_default();
    t.append_bytes(format!("pocC-final-wrap/{seed}").as_bytes());
    t
}

fn rss() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .filter(|l| l.starts_with("VmRSS") || l.starts_with("VmHWM"))
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join(" · ")
}

type Decoded = (
    stark::multilinear_table::MultiProof<Fp, Ext>,
    Vec<stark::multilinear_table::BatchedArgue<Ext>>,
    Vec<multilinear::stacked_eval::StackedProof<Fp, Ext>>,
    Vec<FieldElement<Ext>>,
);

/// A process that only builds the key, then decodes and verifies `path`.
fn verify_only(lb: usize, scale: usize, reps: usize, path: &str) {
    println!("MEM start {}", rss());
    let bytes = std::fs::read(path).unwrap();
    let t = Instant::now();
    let cfg = config(lb);
    let shapes = shapes(scale);
    let options = ProofOptions::default_test_options();
    let airs: Vec<Air> = shapes.iter().map(|s| air(s, &options)).collect();
    let dims: Vec<(usize, usize)> = shapes.iter().map(|s| (s.width, s.log_rows)).collect();
    let sizes = [shapes.len()];
    let stacks = global_layouts(&dims, &sizes, cfg.format.stack).expect("the stacks");
    let layouts: Vec<TableLayout<'_, Fp, Ext>> = airs
        .iter()
        .zip(&shapes)
        .map(|(air, s)| {
            TableLayout::new(
                air.constraint_program(),
                air.constraints_meta(),
                air.bus_interactions(),
                s.width,
                s.log_rows,
                Uniforms::default(),
            )
            .expect("a layout")
        })
        .collect();
    let statements: Vec<TableStatement<'_, Fp, Ext>> =
        layouts.iter().map(|l| l.statement()).collect();
    let domains: Vec<Domain<Fp>> = stacks
        .iter()
        .map(|l| Domain::new(l.n_stack() + cfg.log_blowup).unwrap())
        .collect();
    println!("KEY built in {:.3} ms · {}", t.elapsed().as_secs_f64() * 1e3, rss());
    let mut times = Vec::new();
    for i in 0..reps + 1 {
        let t = Instant::now();
        let d: Decoded = bincode::deserialize(&bytes).unwrap();
        let mut transcript = sponge();
        multilinear_block::block_verify_with::<Fp, Ext, _>(
            &d.0,
            &d.3,
            &d.1,
            &d.2,
            &[],
            &statements,
            &stacks,
            &domains,
            &sizes,
            &FieldElement::<Ext>::zero(),
            &cfg,
            &mut transcript,
            VerifierChecks::ALL,
            None,
        )
        .expect("verifies");
        times.push(t.elapsed().as_secs_f64() * 1e3);
        if i == 0 {
            println!("VERIFY-ONLY first decode+verify {:.3} ms · {}", times[0], rss());
        }
    }
    if reps > 0 {
        stats("decode+verify", times[1..].to_vec());
    }
    println!("MEM end {}", rss());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lb: usize = args.get(1).map_or(3, |s| s.parse().unwrap());
    let reps: usize = args.get(2).map_or(30, |s| s.parse().unwrap());
    let scale: usize = args.get(3).map_or(1, |s| s.parse().unwrap());
    if let Ok(path) = std::env::var("FW_VERIFY_ONLY") {
        return verify_only(lb, scale, reps, &path);
    }
    let cfg = config(lb);
    let shapes = shapes(scale);
    println!(
        "RELATION: six synthetic tables at the fixed shapes, all-zero witness (surrogate, scale {scale})"
    );
    println!("config: {cfg:?}");
    let options = ProofOptions::default_test_options();
    let airs: Vec<Air> = shapes.iter().map(|s| air(s, &options)).collect();
    let dims: Vec<(usize, usize)> = shapes.iter().map(|s| (s.width, s.log_rows)).collect();
    let cells: usize = dims.iter().map(|&(w, v)| w << v).sum();
    println!("cells {cells} ({:.4} of 2^27)", cells as f64 / (1u64 << 27) as f64);
    let sizes = [shapes.len()];
    let stacks = global_layouts(&dims, &sizes, cfg.format.stack).expect("the stacks");
    for l in &stacks {
        println!("layout n_stack {} polys {}", l.n_stack(), l.num_polys());
    }

    let prove_reps: usize = std::env::var("FW_PROVE_REPS")
        .ok()
        .map_or(1, |v| v.parse().unwrap());
    let mut last = None;
    for rep in 0..prove_reps {
        let t_all = Instant::now();
        let t = Instant::now();
        let tables: Vec<CommittedTable<'_, Fp, Ext>> = airs
            .iter()
            .zip(&shapes)
            .map(|(air, s)| {
                let rows = 1usize << s.log_rows;
                CommittedTable::new(
                    air.constraint_program(),
                    air.constraints_meta(),
                    air.bus_interactions(),
                    s.width,
                    s.log_rows,
                    Uniforms::default(),
                    move |_| vec![FE::zero(); rows],
                )
                .expect("a table")
            })
            .collect();
        let committed = BlockCommitted::commit::<multilinear::whir_hash::WhirSponge>(
            tables,
            &sizes,
            &cfg,
            TreeDrop::uniform(1),
            Narrowing::Wide,
            false,
        )
        .expect("phase A");
        println!("PROVE commit {:.3} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let mut transcript = sponge();
        let proved = multilinear_block::block_prove_on_forks::<Fp, Ext, _>(
            committed,
            &cfg,
            &mut transcript,
            &[],
            &[],
            &|g| g,
            &ArgueDeviation::default(),
        )
        .expect("prove");
        println!("PROVE argue+open {:.3} s", t.elapsed().as_secs_f64());
        println!("PROVE rep {rep} total {:.3} s", t_all.elapsed().as_secs_f64());
        last = Some(proved);
    }
    let proved = last.unwrap();
    let bytes = bincode::serialize(&(&proved.0, &proved.1, &proved.2, &proved.4)).unwrap();
    if let Ok(path) = std::env::var("FW_SAVE") {
        std::fs::write(&path, &bytes).unwrap();
        println!("SAVED {path}");
    }
    let argue_bytes = bincode::serialize(&proved.1).unwrap().len();
    let open_bytes = bincode::serialize(&proved.0.columns).unwrap().len();
    println!(
        "BYTES bincode total {} (argue {argue_bytes}, opening {open_bytes}, roots {} )",
        bytes.len(),
        proved.0.roots.len() * 32
    );

    let layouts: Vec<TableLayout<'_, Fp, Ext>> = airs
        .iter()
        .zip(&shapes)
        .map(|(air, s)| {
            TableLayout::new(
                air.constraint_program(),
                air.constraints_meta(),
                air.bus_interactions(),
                s.width,
                s.log_rows,
                Uniforms::default(),
            )
            .expect("a layout")
        })
        .collect();
    let statements: Vec<TableStatement<'_, Fp, Ext>> =
        layouts.iter().map(|l| l.statement()).collect();
    let domains: Vec<Domain<Fp>> = stacks
        .iter()
        .map(|l| Domain::new(l.n_stack() + cfg.log_blowup).unwrap())
        .collect();
    let verify = || {
        let mut transcript = sponge();
        multilinear_block::block_verify_with::<Fp, Ext, _>(
            &proved.0,
            &proved.4,
            &proved.1,
            &proved.2,
            &[],
            &statements,
            &stacks,
            &domains,
            &sizes,
            &FieldElement::<Ext>::zero(),
            &cfg,
            &mut transcript,
            VerifierChecks::ALL,
            None,
        )
    };
    poc_query_log::enable(true);
    verify().expect("verifies");
    poc_query_log::enable(false);
    println!("VERIFY ok");
    let log = poc_query_log::take();
    let mut fixed = 0;
    for chain in &proved.0.columns[0].polys {
        fixed += ledger(chain, &log);
    }
    let roots = proved.0.roots.len() * 32;
    let ood = proved.4.len() * 24;
    println!(
        "BYTES FIXED opening {fixed} + argue(bincode) {argue_bytes} + roots {roots} + commit_ood {ood} = {}",
        fixed + argue_bytes + roots + ood
    );
    // Negative: a flipped commit-time answer is refused.
    {
        let mut ood = proved.4.clone();
        ood[0] += FieldElement::<Ext>::one();
        let mut transcript = sponge();
        let bad = multilinear_block::block_verify_with::<Fp, Ext, _>(
            &proved.0,
            &ood,
            &proved.1,
            &proved.2,
            &[],
            &statements,
            &stacks,
            &domains,
            &sizes,
            &FieldElement::<Ext>::zero(),
            &cfg,
            &mut transcript,
            VerifierChecks::ALL,
            None,
        );
        assert!(bad.is_err());
        println!("NEGATIVE tampered answer refused");
    }

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut single = Vec::new();
    let mut decode = Vec::new();
    for _ in 0..reps + 1 {
        let t = Instant::now();
        let back: (
            stark::multilinear_table::MultiProof<Fp, Ext>,
            Vec<stark::multilinear_table::BatchedArgue<Ext>>,
            Vec<multilinear::stacked_eval::StackedProof<Fp, Ext>>,
            Vec<FieldElement<Ext>>,
        ) = bincode::deserialize(&bytes).unwrap();
        decode.push(t.elapsed().as_secs_f64() * 1e3);
        drop(back);
        let t = Instant::now();
        one.install(|| verify().unwrap());
        single.push(t.elapsed().as_secs_f64() * 1e3);
    }
    stats("decode_bincode", decode[1..].to_vec());
    stats("verify_1thread", single[1..].to_vec());
}
