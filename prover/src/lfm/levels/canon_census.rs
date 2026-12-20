//! Design B canon census (tests only, ignored): the canonical (tiered) level-proof layout.
//!
//! Plan only. For each named block: level 1's program rows (emitted from the block statement),
//! then each level's shape from rows alone ([`build_level_shape`]) under two arms:
//! - natural: today's format functions (chip cut, table list, greedy groups);
//! - canon: a test-only override ([`test_format::CanonPlan`]) that rounds each rack kind's
//!   tables up to a tier: the instruction chips to one joint tier of a scale ladder over the
//!   first block's rows, the round tables to full chunks plus one remainder form, the lean tail to
//!   a joint tier of its own ladder; groups greedy over the canonical tables or cut at the rack
//!   kinds (`CANON_GROUPS=kinds`).
//!
//! Each parent (level 2, level 3) is emitted from the child's shape and segmented with the S0
//! census; one group body per child group. Prints `CANON` lines; asserts only that every step runs.

use super::poc_b_census::{marked, statement_of};
use super::*;
use crate::lfm::compiler::chip;
use crate::lfm::wlfm::ProgramRows;
use crate::lfm::wlfm::test_format::{self as tf, CanonPlan};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The LFM groups in [`crate::lfm::wlfm::table_rows`]' order (`None`: the fixed range group).
const LFM: [(&str, Option<usize>); 9] = [
    ("CONST", Some(chip::CONST)),
    ("BALU", Some(chip::BALU)),
    ("XALU", Some(chip::XALU)),
    ("SELECT", Some(chip::SELECT)),
    ("BITDEC", Some(chip::BITDEC)),
    ("LANES", Some(chip::LANES)),
    ("HINT", Some(chip::HINT)),
    ("PUBLIC", Some(chip::PUBLIC)),
    ("RANGE", None),
];

struct Spec {
    scales: Vec<f64>,
    tail_scales: Vec<f64>,
    round_rem_log: u32,
    /// `CANON_ROUND_Q`: the round remainder rounded up to a multiple of 2^q and cut into its
    /// binary pieces (at most two at q = 17); unset: one table of at least 2^round_rem_log.
    round_q: Option<u32>,
    /// `CANON_TAIL=mantissa`: each lean-tail family on its own grid of 2^k, 1.5 x 2^k
    /// (at most two tables); else one joint scale ladder.
    tail_mantissa: bool,
    /// `CANON_TRAIN`: the first blocks whose bodies form the learned set (default 1).
    train: usize,
    kinds: bool,
    /// `CANON3=1`: boundary-aware tiers. Per level, the first candidate of
    /// [`Spec::candidates`] whose shape keeps the natural arm's group count (and, under
    /// `CANON3_RULE=polys`, its polynomial count), never ends the chain later than the natural
    /// arm (the wrap line), and (level 1, `CANON3_LEGCHECK`) keeps level 2's program within
    /// `CANON3_L2_PCT` of the natural arm's.
    canon3: bool,
    /// `CANON3_RULE=polys`: the canonical level keeps the natural polynomial count too.
    strict_polys: bool,
    /// The finer ladder of the fallback candidates (`CANON3_FINE_STEPS` steps an octave).
    fine: Vec<f64>,
    legcheck: bool,
    l2_pct: f64,
    /// `CANON3_FILL=1`: each candidate's scales climbed while the boundary holds.
    fill: bool,
    /// `CANON3_EXT=1`: the extension candidates (natural round remainder, per-family tail tiers).
    ext: bool,
    /// `CANON3_TOTAL=1`: the total rule. Every ladder runs at its own density from 2^-3 up to
    /// 2^[`TOTAL_TOP_OCTAVE`] (no doubling past 8x), and when every candidate is refused the
    /// level takes the least of them by (goes on past the natural arm's last level, groups,
    /// polynomials, order), in place of the last candidate.
    total: bool,
}

/// The total rule's ladder top: 2^24 times the reference's rows.
const TOTAL_TOP_OCTAVE: i32 = 24;

/// `2^(k / steps)` from 0.125 up to 2^`top` (`top` 3: eight octaves around 1, 0.125 .. 8).
fn geometric_to(steps: i32, top: i32) -> Vec<f64> {
    (-3 * steps..=top * steps)
        .map(|k| 2f64.powf(k as f64 / steps as f64))
        .collect()
}

/// One tier choice per rack kind: a ladder for the instruction rack and the lean tail (`None`:
/// the format's own lists), and whether the round tables take their canonical form.
#[derive(Clone)]
struct Cand {
    tag: &'static str,
    instr: Option<Vec<f64>>,
    tail: Option<Vec<f64>>,
    /// `None`: the round tables on the format's own list; `Some(q)`: full chunks and the
    /// remainder rounded up to a multiple of 2^q in binary pieces (`Some(None)`: the spec's rule).
    rounds: Option<Option<u32>>,
    /// The least instruction / tail scale taken (`CANON3_FILL`: climbed while the boundary
    /// holds); 0: the least that fits.
    instr_floor: f64,
    tail_floor: f64,
    /// Each instruction chip on its own tier of the instruction ladder.
    chipwise: bool,
    /// Each lean-tail family (heads, muxes, caps, cap reads) on its own tier of the tail ladder.
    tail_chipwise: bool,
}

impl Spec {
    /// The primary candidate: the up-front set (the spec's ladders, canonical rounds).
    fn primary(&self) -> Cand {
        Cand {
            tag: "primary",
            instr: Some(self.scales.clone()),
            tail: Some(self.tail_scales.clone()),
            rounds: Some(None),
            instr_floor: 0.0,
            tail_floor: 0.0,
            chipwise: false,
            tail_chipwise: false,
        }
    }

    /// The candidates in preference order: the up-front ladders under finer round remainders
    /// (`up-*`), then the finer ladder, then racks on the format's own lists.
    fn candidates(&self) -> Vec<Cand> {
        let fine = || Some(self.fine.clone());
        let up = |tag, q| Cand {
            tag,
            instr: Some(self.scales.clone()),
            tail: Some(self.tail_scales.clone()),
            rounds: Some(Some(q)),
            instr_floor: 0.0,
            tail_floor: 0.0,
            chipwise: false,
            tail_chipwise: false,
        };
        let fine_r = |tag, rounds| Cand {
            tag,
            instr: fine(),
            tail: fine(),
            rounds,
            instr_floor: 0.0,
            tail_floor: 0.0,
            chipwise: false,
            tail_chipwise: false,
        };
        let chip = |tag, q| Cand {
            chipwise: true,
            ..up(tag, q)
        };
        // `CANON3_EXT=1` (round 3d piece 6): the up-front ladders with the round remainder on
        // the format's own split (`rnat`) and the lean-tail families each on its own tier
        // (`tailchip`), before any finer ladder.
        let ext: Vec<Cand> = if self.ext {
            vec![
                Cand {
                    rounds: None,
                    ..up("up-rnat", 17)
                },
                Cand {
                    rounds: None,
                    ..chip("chip-rnat", 17)
                },
                Cand {
                    tail_chipwise: true,
                    ..up("tailchip", 17)
                },
                Cand {
                    tail_chipwise: true,
                    ..up("tailchip-r15", 15)
                },
                Cand {
                    tail_chipwise: true,
                    rounds: None,
                    ..chip("chip-tailchip-rnat", 17)
                },
            ]
        } else {
            Vec::new()
        };
        let mut v = vec![
            self.primary(),
            up("up-r16", 16),
            up("up-r15", 15),
            up("up-r14", 14),
            up("up-r12", 12),
            up("up-r10", 10),
            chip("chip", 17),
            chip("chip-r15", 15),
            chip("chip-r12", 12),
        ];
        v.extend(ext);
        v.extend([
            fine_r("fine", Some(None)),
            fine_r("fine-r14", Some(Some(14))),
            fine_r("fine-rnat", None),
            Cand {
                tag: "tailnat",
                instr: fine(),
                tail: None,
                rounds: None,
                instr_floor: 0.0,
                tail_floor: 0.0,
                chipwise: false,
                tail_chipwise: false,
            },
            Cand {
                tag: "instrnat",
                instr: None,
                tail: fine(),
                rounds: None,
                instr_floor: 0.0,
                tail_floor: 0.0,
                chipwise: false,
                tail_chipwise: false,
            },
            Cand {
                tag: "natural",
                instr: None,
                tail: None,
                rounds: None,
                instr_floor: 0.0,
                tail_floor: 0.0,
                chipwise: false,
                tail_chipwise: false,
            },
        ]);
        // `CANON3_ONLY=t1,t2,..`: only these candidates, in this order (a tag may repeat). The
        // last one is taken even when refused: `...,primary` forces the up-front tier set and
        // the prover pays whatever groups or level-2 growth it costs.
        if let Ok(only) = std::env::var("CANON3_ONLY") {
            return only
                .split(',')
                .map(|t| {
                    v.iter()
                        .find(|c| c.tag == t.trim())
                        .unwrap_or_else(|| panic!("CANON3_ONLY: no candidate {t}"))
                        .clone()
                })
                .collect();
        }
        v
    }
}

fn spec() -> Spec {
    let list = |k: &str, d: &str| -> Vec<f64> {
        std::env::var(k)
            .unwrap_or_else(|_| d.into())
            .split(',')
            .map(|x| x.trim().parse().expect("a scale"))
            .collect()
    };
    let ladder = "1,1.25,1.5,1.75,2,2.5,3,3.5,4,5,6,8";
    // `CANON_STEPS=n`: both ladders geometric, n steps an octave over 0.125 .. 8.
    let steps: Option<i32> = std::env::var("CANON_STEPS")
        .ok()
        .map(|v| v.parse().expect("steps"));
    let env_bool = |k: &str, d: bool| std::env::var(k).map_or(d, |v| v != "0");
    let total = env_bool("CANON3_TOTAL", false);
    let top = if total { TOTAL_TOP_OCTAVE } else { 3 };
    let ladder_of = |k: &str| match steps {
        Some(n) => geometric_to(n, top),
        None => list(k, ladder),
    };
    Spec {
        scales: ladder_of("CANON_SCALES"),
        tail_scales: ladder_of("CANON_TAIL_SCALES"),
        canon3: env_bool("CANON3", false),
        strict_polys: std::env::var("CANON3_RULE").is_ok_and(|v| v == "polys"),
        fine: geometric_to(
            std::env::var("CANON3_FINE_STEPS")
                .ok()
                .map_or(32, |v| v.parse().expect("steps")),
            top,
        ),
        total,
        legcheck: env_bool("CANON3_LEGCHECK", true),
        fill: env_bool("CANON3_FILL", false),
        ext: env_bool("CANON3_EXT", false),
        l2_pct: std::env::var("CANON3_L2_PCT")
            .ok()
            .map_or(5.0, |v| v.parse().expect("a percent")),
        round_rem_log: std::env::var("CANON_ROUND_REM")
            .ok()
            .map_or(18, |v| v.parse().expect("a log")),
        round_q: std::env::var("CANON_ROUND_Q")
            .ok()
            .map(|v| v.parse().expect("a log")),
        tail_mantissa: std::env::var("CANON_TAIL").is_ok_and(|v| v == "mantissa"),
        train: std::env::var("CANON_TRAIN")
            .ok()
            .map_or(1, |v| v.parse().expect("a count")),
        kinds: std::env::var("CANON_GROUPS").is_ok_and(|v| v == "kinds"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Instr,
    Round,
    Tail,
}

/// A level proof's shape as the parent reads it.
struct Shape {
    /// (AIR name, num_vars, stacked columns) per table.
    tables: Vec<(String, u8, usize)>,
    kinds: Vec<Kind>,
    stacked: Vec<(usize, usize)>,
    sizes: Vec<usize>,
    polys: Vec<usize>,
    cap: multilinear::whir_chain::StackVars,
}

impl Shape {
    fn of(b: &WlfmBuild) -> Self {
        let a = &b.artifacts;
        let airs = a.airs();
        let refs = airs.air_refs();
        let stacked = a.stacked_shapes(&airs).expect("stacked shapes");
        let tables: Vec<(String, u8, usize)> = (0..refs.len())
            .map(|t| {
                (
                    refs[t].name().to_string(),
                    a.table_num_vars[t],
                    stacked[t].0,
                )
            })
            .collect();
        let (layouts, _) =
            crate::multilinear_prove::stacks(&stacked, &a.sizes, &a.config).expect("the stacks");
        let n_lfm: usize = a.lfm_chunks.iter().map(Vec::len).sum();
        let n_round = a.b3l.rounds.len();
        let kinds = (0..tables.len())
            .map(|t| {
                if t < n_lfm {
                    Kind::Instr
                } else if t < n_lfm + n_round {
                    Kind::Round
                } else {
                    Kind::Tail
                }
            })
            .collect();
        Self {
            tables,
            kinds,
            stacked,
            sizes: a.sizes.clone(),
            polys: layouts.iter().map(|l| l.num_polys()).collect(),
            cap: a.config.format.stack,
        }
    }

    fn polys(&self) -> usize {
        self.polys.iter().sum()
    }

    fn cells(&self) -> usize {
        self.stacked.iter().map(|&(w, v)| w << v).sum()
    }

    /// Each group's table list, `NAME:nv` joined.
    fn labels(&self) -> Vec<String> {
        let mut at = 0usize;
        self.sizes
            .iter()
            .map(|&n| {
                let l: Vec<String> = self.tables[at..at + n]
                    .iter()
                    .map(|(name, v, _)| format!("{name}:{v}"))
                    .collect();
                at += n;
                l.join(" ")
            })
            .collect()
    }

    fn print(&self, tag: &str) {
        println!(
            "CANON {tag} shape: groups {} tables {} polys {} (per group {:?}) cells {:.3} G",
            self.sizes.len(),
            self.tables.len(),
            self.polys(),
            self.polys,
            self.cells() as f64 / 1e9
        );
        for (g, l) in self.labels().iter().enumerate() {
            println!("CANON {tag}   g{g} [{} polys]: {l}", self.polys[g]);
        }
    }

    /// Group sizes cut at the rack kinds: greedy within each kind.
    fn kind_sizes(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let mut start = 0usize;
        while start < self.kinds.len() {
            let k = self.kinds[start];
            let end = (start..self.kinds.len())
                .find(|&t| self.kinds[t] != k)
                .unwrap_or(self.kinds.len());
            out.extend(
                stark::multilinear_block::block_groups(
                    &self.stacked[start..end],
                    self.cap,
                    crate::lfm::wlfm::WLFM_GROUP_POLYS,
                )
                .expect("the kind's groups"),
            );
            start = end;
        }
        out
    }
}

fn rows_line(rows: &ProgramRows) -> String {
    let names = [
        "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
        "CAP", "CAP_READ", "B2L",
    ];
    names
        .iter()
        .zip(rows.real.iter().zip(&rows.width))
        .map(|(n, (r, w))| format!("{n} {r}x{w}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The canonical plan of level `index`'s rows `rows` against the reference rows `reference`
/// (the first block's at this level), and a description of the tiers it took.
fn canon_plan(
    index: usize,
    rows: &ProgramRows,
    natural: &WlfmBuild,
    reference: &ProgramRows,
    spec: &Spec,
    cand: &Cand,
) -> (CanonPlan, String, f64, f64) {
    use crate::lfm::wlfm::chip_chunk_rows_split;
    let padded = crate::lfm::layout::padded_rows;
    let cuts = level_cuts(index);
    let cut = crate::lfm::wlfm::wlfm_chunk_log();
    let mut plan = CanonPlan {
        real: rows.real.to_vec(),
        ..Default::default()
    };
    // Instruction chips: the least scale of the ladder at which every chip fits.
    // The constant-sized chips (CONST, PUBLIC) keep the format's own list: their rows do not
    // track the block, and a scaled tier would force the joint scale up (`CANON_FIXED_SMALL=0`:
    // scaled like the rest).
    let fixed_small = std::env::var("CANON_FIXED_SMALL").map_or(true, |v| v != "0");
    let small = |c: usize| fixed_small && (c == chip::CONST || c == chip::PUBLIC);
    let lists_at = |s: f64| -> Vec<Option<Vec<usize>>> {
        LFM.iter()
            .map(|&(_, c)| {
                c.map(|c| {
                    if small(c) {
                        return natural.artifacts.lfm_chunks
                            [LFM.iter().position(|&(_, d)| d == Some(c)).expect("a chip")]
                        .clone();
                    }
                    let target = (reference.real[c] as f64 * s).ceil() as usize;
                    chip_chunk_rows_split(
                        target,
                        padded(target),
                        cuts.log_for(Some(c), cut),
                        cuts.1,
                    )
                })
            })
            .collect()
    };
    let fits = |lists: &[Option<Vec<usize>>]| {
        LFM.iter().zip(lists).all(|(&(_, c), l)| match (c, l) {
            (Some(c), Some(l)) => rows.real[c] <= l.iter().sum::<usize>(),
            _ => true,
        })
    };
    let (scale, beyond) = match &cand.instr {
        Some(scales) => {
            let mut ladder = scales.clone();
            while ladder.len() < 64 {
                let top = *ladder.last().expect("a scale");
                ladder.push(top * 2.0);
            }
            if cand.chipwise {
                // Each chip on its own tier of the ladder (no joint scale). The scale returned is
                // the least a scaled chip took, so a fill's floor climbs past it.
                let mut least = f64::INFINITY;
                plan.lfm = (0..LFM.len())
                    .map(|k| {
                        let c = LFM[k].1?;
                        let (s, l) = ladder
                            .iter()
                            .filter(|&&s| s >= cand.instr_floor)
                            .map(|&s| (s, lists_at(s)[k].clone()))
                            .find(|(_, l)| {
                                l.as_ref().is_some_and(|l| rows.real[c] <= l.iter().sum())
                            })?;
                        if !small(c) {
                            least = least.min(s);
                        }
                        l
                    })
                    .collect();
                (
                    if least.is_finite() {
                        least
                    } else {
                        cand.instr_floor
                    },
                    false,
                )
            } else {
                let (scale, lists) = ladder
                    .iter()
                    .map(|&s| (s, lists_at(s)))
                    .find(|(s, l)| *s >= cand.instr_floor && fits(l))
                    .expect("a tier");
                plan.lfm = lists;
                (scale, !scales.contains(&scale))
            }
        }
        None => {
            plan.lfm = vec![None; LFM.len()];
            (0.0, false)
        }
    };
    // Round tables: full chunks, the remainder one table of at least 2^round_rem_log.
    let b3l = &natural.artifacts.b3l;
    let mut rounds_desc = String::from("-");
    if let (Some(cand_q), false) = (cand.rounds, b3l.rounds.is_empty()) {
        let full = *b3l.rounds.iter().max().expect("a round chunk");
        let mut rounds: Vec<usize> = b3l.rounds.iter().copied().filter(|&r| r == full).collect();
        let rem: usize = b3l.rounds.iter().filter(|&&r| r != full).sum();
        if rem > 0 {
            match cand_q.or(spec.round_q) {
                Some(q) => {
                    let r = rem.div_ceil(1 << q) << q;
                    if r >= full {
                        rounds.push(full);
                    } else {
                        rounds.extend(pieces(r));
                    }
                }
                None => rounds.push(
                    rem.next_power_of_two()
                        .max(1 << spec.round_rem_log)
                        .min(full),
                ),
            }
        }
        rounds_desc = format!(
            "{} x 2^{} + {:?}",
            rounds.iter().filter(|&&r| r == full).count(),
            full.trailing_zeros(),
            rounds
                .iter()
                .filter(|&&r| r != full)
                .map(|r| r.trailing_zeros())
                .collect::<Vec<_>>()
        );
        plan.rounds = Some(rounds);
    }
    // The lean tail (heads, muxes, caps, cap reads): one joint tier.
    let mut tail_desc = String::from("-");
    let mut tail_scale = 0.0;
    let fams = [chip::B3L, chip::MUX, chip::CAP, chip::CAP_READ];
    if cand.tail.is_none() {
        tail_desc = String::from("natural");
    } else if let (true, false) = (spec.tail_mantissa, b3l.heads.is_empty()) {
        use crate::lfm::b3l_tables::{CHUNK_LOG, MIN_CHUNK_LOG, MUX_CHUNK_LOG};
        let grid = |real: usize, cap_log: u32| -> Vec<usize> {
            if real == 0 {
                return Vec::new();
            }
            let k = usize::BITS - 1 - real.leading_zeros();
            let lo = 1usize << k;
            let c = if real == lo {
                lo
            } else if k >= 1 && real <= lo + (lo >> 1) {
                lo + (lo >> 1)
            } else {
                lo << 1
            };
            let c = c.max(1 << MIN_CHUNK_LOG);
            let cap = 1usize << cap_log;
            let mut out = vec![cap; c / cap];
            out.extend(pieces(c % cap));
            out
        };
        let (h, m, c, r) = (
            grid(rows.real[chip::B3L], CHUNK_LOG),
            grid(rows.real[chip::MUX], MUX_CHUNK_LOG),
            grid(rows.real[chip::CAP], MUX_CHUNK_LOG),
            grid(rows.real[chip::CAP_READ], MUX_CHUNK_LOG),
        );
        tail_desc = format!(
            "mantissa heads {:?} muxes {:?} caps {:?} cap_reads {:?}",
            logs(&h),
            logs(&m),
            logs(&c),
            logs(&r)
        );
        // A family with no rows keeps the format's own (empty) list.
        plan.heads = Some(h);
        plan.muxes = (rows.real[chip::MUX] > 0).then_some(m);
        plan.caps = (rows.real[chip::CAP] > 0).then_some(c);
        plan.cap_reads = (rows.real[chip::CAP_READ] > 0).then_some(r);
    } else if let Some(tail_scales) = cand.tail.as_ref().filter(|_| {
        !b3l.heads.is_empty()
            && fams
                .iter()
                .all(|&c| rows.real[c] == 0 || reference.real[c] > 0)
    }) {
        let shape_at = |s: f64| {
            let t = |c: usize| (reference.real[c] as f64 * s).ceil() as usize;
            crate::lfm::b3l_tables::B3lShape::of_rows_with_tail(
                t(chip::B3L),
                0,
                t(chip::MUX),
                t(chip::CAP),
                t(chip::CAP_READ),
                rows.greedy_lean_tail,
                rows.lean_tail,
            )
        };
        let fit = |sh: &crate::lfm::b3l_tables::B3lShape| {
            let sum = |v: &[usize]| v.iter().sum::<usize>();
            rows.real[chip::B3L] <= sum(&sh.heads)
                && rows.real[chip::MUX] <= sum(&sh.muxes)
                && rows.real[chip::CAP] <= sum(&sh.caps)
                && rows.real[chip::CAP_READ] <= sum(&sh.cap_reads)
        };
        let mut tl = tail_scales.clone();
        while tl.len() < 64 {
            let top = *tl.last().expect("a scale");
            tl.push(top * 2.0);
        }
        // Per-family tiers: each family's list from the least ladder scale at which it fits.
        let per_family = cand.tail_chipwise.then(|| {
            let mut sh = shape_at(tl[0]);
            let pick = |f: &dyn Fn(&crate::lfm::b3l_tables::B3lShape) -> bool| {
                tl.iter()
                    .filter(|&&s| s >= cand.tail_floor)
                    .map(|&s| (s, shape_at(s)))
                    .find(|(_, sh)| f(sh))
            };
            let sum = |v: &[usize]| v.iter().sum::<usize>();
            let least = [
                pick(&|x| rows.real[chip::B3L] <= sum(&x.heads)).map(|(s, x)| {
                    sh.heads = x.heads;
                    s
                }),
                pick(&|x| rows.real[chip::MUX] <= sum(&x.muxes)).map(|(s, x)| {
                    sh.muxes = x.muxes;
                    s
                }),
                pick(&|x| rows.real[chip::CAP] <= sum(&x.caps)).map(|(s, x)| {
                    sh.caps = x.caps;
                    s
                }),
                pick(&|x| rows.real[chip::CAP_READ] <= sum(&x.cap_reads)).map(|(s, x)| {
                    sh.cap_reads = x.cap_reads;
                    s
                }),
            ];
            let s = least
                .iter()
                .flatten()
                .copied()
                .fold(f64::INFINITY, f64::min);
            (s, sh)
        });
        if let Some((ts, sh)) = per_family.filter(|(_, sh)| fit(sh)).or_else(|| {
            tl.iter()
                .filter(|&&s| s >= cand.tail_floor)
                .map(|&s| (s, shape_at(s)))
                .find(|(_, sh)| fit(sh))
        }) {
            tail_scale = ts;
            tail_desc = format!(
                "scale {ts}{} heads {:?} muxes {:?} caps {:?} cap_reads {:?}",
                if tail_scales.contains(&ts) {
                    ""
                } else {
                    " (BEYOND LADDER)"
                },
                logs(&sh.heads),
                logs(&sh.muxes),
                logs(&sh.caps),
                logs(&sh.cap_reads)
            );
            plan.heads = Some(sh.heads.clone());
            plan.muxes = Some(sh.muxes.clone());
            plan.caps = Some(sh.caps.clone());
            plan.cap_reads = Some(sh.cap_reads.clone());
        }
    }
    let lfm_desc: Vec<String> = LFM
        .iter()
        .zip(&plan.lfm)
        .filter_map(|(&(n, _), l)| l.as_ref().map(|l| format!("{n} {:?}", logs(l))))
        .collect();
    let desc = format!(
        "{} instr scale {scale:.4}{} [{}] | rounds {rounds_desc} | tail {tail_desc}",
        cand.tag,
        if beyond { " (BEYOND LADDER)" } else { "" },
        lfm_desc.join(", ")
    );
    (plan, desc, scale, tail_scale)
}

/// `r`'s binary pieces, largest first.
fn pieces(r: usize) -> Vec<usize> {
    (0..usize::BITS)
        .rev()
        .map(|b| 1usize << b)
        .filter(|&p| r & p != 0)
        .collect()
}

fn logs(v: &[usize]) -> Vec<u32> {
    v.iter().map(|r| r.trailing_zeros()).collect()
}

/// One emitted parent: instructions and its group-granularity segments in order.
struct Leg {
    instrs: usize,
    rows: ProgramRows,
    /// (label, shape hash, instructions) per group-granularity segment, in order.
    order: Vec<(&'static str, u128, u64)>,
    routine_bodies: usize,
    /// Routine-granularity bodies (innermost emitter scope): shape hash -> instructions.
    routines: HashMap<u128, u64>,
    /// The emitted program and its census marks, when [`KEEP_LEGS`] is set.
    prog: Option<KeptProgram>,
}

/// An emitted leg's program and its census marks.
type KeptProgram = (
    Vec<crate::lfm::instr::Instr>,
    Vec<(usize, &'static str, bool)>,
);

thread_local! {
    /// Round 3d piece 6: keep each emitted leg's program and marks (the host page-sum's input).
    static KEEP_LEGS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn leg(child: &WlfmChild, index: usize) -> Leg {
    crate::lfm::s0_census_canon::GROUP_ORDER.with(|o| o.borrow_mut().clear());
    let (program, marks, counted) = marked(|| next_program(child, index, false).map(|(p, _)| p));
    assert_eq!(
        counted,
        program.instrs.len(),
        "the census counted every instruction"
    );
    let c = crate::lfm::s0_census_canon::census_of(&program.instrs, &marks);
    let order =
        crate::lfm::s0_census_canon::GROUP_ORDER.with(|o| std::mem::take(&mut *o.borrow_mut()));
    let rows = ProgramRows::of(&program);
    Leg {
        instrs: program.instrs.len(),
        rows,
        order,
        routine_bodies: c.bodies[0].len(),
        routines: c.bodies[0].iter().map(|(&h, &(n, _))| (h, n)).collect(),
        prog: KEEP_LEGS
            .with(|k| k.get())
            .then_some((program.instrs, marks)),
    }
}

/// Per level: (child shape labels per group, the parent's group bodies in order).
struct Arm {
    /// level -> child shape.
    shapes: BTreeMap<usize, Shape>,
    /// level -> the leg emitted over level-1's child (level 2 over level 1, ...).
    legs: BTreeMap<usize, Leg>,
    tiers: BTreeMap<usize, String>,
    /// level -> whether the chain goes on past it (`level_more`).
    more: BTreeMap<usize, bool>,
    /// level -> the candidate taken (canon arm).
    cands: BTreeMap<usize, &'static str>,
}

/// Whether a candidate tag is the primary tier set (filled or not).
fn primary(tag: &str) -> bool {
    tag.trim_start_matches("fill-") == "primary"
}

/// A candidate's tag when filled.
fn fill_tag(tag: &'static str) -> &'static str {
    match tag {
        "primary" => "fill-primary",
        "up-r16" => "fill-up-r16",
        "up-r15" => "fill-up-r15",
        "up-r14" => "fill-up-r14",
        "fine" => "fill-fine",
        "fine-r14" => "fill-fine-r14",
        "fine-rnat" => "fill-fine-rnat",
        "up-r12" => "fill-up-r12",
        "up-r10" => "fill-up-r10",
        "chip" => "fill-chip",
        "chip-r15" => "fill-chip-r15",
        "chip-r12" => "fill-chip-r12",
        "tailnat" => "fill-tailnat",
        "instrnat" => "fill-instrnat",
        "up-rnat" => "fill-up-rnat",
        "chip-rnat" => "fill-chip-rnat",
        "tailchip" => "fill-tailchip",
        "tailchip-r15" => "fill-tailchip-r15",
        "chip-tailchip-rnat" => "fill-chip-tailchip-rnat",
        _ => "fill-other",
    }
}

/// Why a canonical level's shape is refused against the natural arm's level `index`, if it is.
fn refusal(
    spec: &Spec,
    index: usize,
    canon: &Shape,
    canon_more: bool,
    nat: Option<&Arm>,
) -> Option<String> {
    let nat = nat?;
    let n = nat.shapes.get(&index)?;
    if canon.sizes.len() > n.sizes.len() {
        return Some(format!(
            "groups {} > natural {}",
            canon.sizes.len(),
            n.sizes.len()
        ));
    }
    if spec.strict_polys && index == 1 && canon.polys() > n.polys() {
        return Some(format!("polys {} > natural {}", canon.polys(), n.polys()));
    }
    if index == 1 && canon.polys() > n.polys() + 2 {
        return Some(format!(
            "polys {} > natural {} + 2",
            canon.polys(),
            n.polys()
        ));
    }
    if canon_more && !nat.more.get(&index).copied().unwrap_or(true) {
        return Some("goes on past the natural arm's last level (the wrap line)".into());
    }
    None
}

/// The compression the census chains are built at: 4 (the 128 census), 3 under `blake2b-320`
/// (the 160 build's proofs); `CANON_COMPRESSION=<n>` overrides.
fn census_compression() -> ProofCompression {
    match std::env::var("CANON_COMPRESSION") {
        Ok(v) => v.parse().expect("CANON_COMPRESSION"),
        Err(_) if cfg!(feature = "blake2b-320") => ProofCompression::Three,
        Err(_) => ProofCompression::Four,
    }
}

/// One block's chain under one arm, from level 1's rows. `refs` holds the first block's rows per
/// level (filled by the first block's canon arm). `nat`: the natural arm's chain, the boundary
/// the canonical tiers keep under `CANON3`.
#[allow(clippy::too_many_arguments)]
fn chain(
    name: &str,
    arm: &str,
    plan: &WhirBlockPlan,
    rows1: &ProgramRows,
    canon: Option<(&Spec, &mut BTreeMap<usize, ProgramRows>)>,
    nat: Option<&Arm>,
    max_level: usize,
) -> Arm {
    let compression = census_compression();
    let (stop, last) = (compression.stop(), compression.last());
    let mut out = Arm {
        shapes: BTreeMap::new(),
        legs: BTreeMap::new(),
        tiers: BTreeMap::new(),
        more: BTreeMap::new(),
        cands: BTreeMap::new(),
    };
    let mut plans: Vec<CanonPlan> = Vec::new();
    let (spec, refs) = match canon {
        Some((s, r)) => (Some(s), Some(r)),
        None => (None, None),
    };
    let mut refs = refs;
    let mut rows = *rows1;
    let mut rounds = level_rounds(plan);
    let mut bound: ChainKind = Some(*plan.id()).into();
    let mut index = 1usize;
    loop {
        let tag = format!("{name} {arm} L{index}");
        println!("CANON {tag} rows: {}", rows_line(&rows));
        let natural = build_level_shape(&rows, rounds, (stop, index), last, bound)
            .unwrap_or_else(|e| panic!("{tag} natural shape: {e}"));
        // A leg already emitted while choosing this level's candidate (level 1's L2 check).
        let mut pre_leg: Option<(WlfmChild, Leg)> = None;
        let build = if let Some(spec) = spec {
            let refs = refs.as_mut().expect("refs");
            let reference = *refs.entry(index).or_insert(rows);
            let shape_of = |p: &CanonPlan| {
                let mut with = plans.clone();
                with.push(p.clone());
                let _g = tf::set_canon(with);
                build_level_shape(&rows, rounds, (stop, index), last, bound)
                    .unwrap_or_else(|e| panic!("{tag} canon shape: {e}"))
            };
            if spec.canon3 {
                let mut chosen = None;
                // CANON3_TOTAL: the refused candidates, keyed (goes on past the natural arm's
                // last level, groups, polynomials, order), for the total fallback.
                type Refused = (
                    (bool, usize, usize, usize),
                    CanonPlan,
                    String,
                    WlfmBuild,
                    &'static str,
                );
                let mut refused: Vec<Refused> = Vec::new();
                let nat_more = nat
                    .and_then(|n| n.more.get(&index).copied())
                    .unwrap_or(true);
                // Under CANON3_FILL each candidate is tried filled first (its instruction and
                // tail scales climbed while the boundary holds), then as it is.
                let cands: Vec<(Cand, bool)> = spec
                    .candidates()
                    .into_iter()
                    .flat_map(|c| {
                        let fill = spec.fill && (c.instr.is_some() || c.tail.is_some());
                        [(c.clone(), true), (c, false)]
                            .into_iter()
                            .filter(move |&(_, f)| !f || fill)
                    })
                    .collect();
                for (k, (cand, fill)) in cands.iter().enumerate() {
                    let (mut p, mut desc, s_i, s_t) =
                        canon_plan(index, &rows, &natural, &reference, spec, cand);
                    let mut b = shape_of(&p);
                    let sh = Shape::of(&b);
                    let more = level_more(stop, index, &b);
                    let last_cand = !spec.total && k + 1 == cands.len();
                    if let Some(why) = refusal(spec, index, &sh, more, nat) {
                        println!("CANON3 {tag} refuse {}: {why}", cand.tag);
                        if spec.total {
                            let key = (more && !nat_more, sh.sizes.len(), sh.polys(), k);
                            refused.push((key, p, desc, b, cand.tag));
                            continue;
                        }
                        if !last_cand {
                            continue;
                        }
                    } else if *fill {
                        // Climb each rack's scale one ladder step at a time while it holds.
                        let mut c = cand.clone();
                        let next = |ladder: &Option<Vec<f64>>, s: f64| {
                            ladder
                                .as_ref()
                                .and_then(|l| l.iter().copied().find(|&x| x > s))
                        };
                        let (mut si, mut st) = (s_i, s_t);
                        // Fill to the current polynomial count: never past the polynomials
                        // this candidate (or the natural arm's level) already takes.
                        let cap_polys = sh.polys().max(
                            nat.and_then(|n| n.shapes.get(&index))
                                .map_or(0, |n| n.polys()),
                        );
                        for rack in 0..2 {
                            loop {
                                let up = if rack == 0 {
                                    next(&c.instr, si)
                                } else {
                                    next(&c.tail, st)
                                };
                                let Some(up) = up else { break };
                                let mut t = c.clone();
                                if rack == 0 {
                                    t.instr_floor = up;
                                } else {
                                    t.tail_floor = up;
                                }
                                let (p2, d2, si2, st2) =
                                    canon_plan(index, &rows, &natural, &reference, spec, &t);
                                let b2 = shape_of(&p2);
                                let m2 = level_more(stop, index, &b2);
                                let sh2 = Shape::of(&b2);
                                if sh2.polys() > cap_polys
                                    || refusal(spec, index, &sh2, m2, nat).is_some()
                                {
                                    break;
                                }
                                (p, desc, b, c, si, st) = (p2, d2, b2, t, si2, st2);
                            }
                        }
                        desc = format!("FILL {desc}");
                    }
                    let more = level_more(stop, index, &b);
                    // Level 1: level 2's program within the line of the natural arm's.
                    let nat_leg = nat.and_then(|n| n.legs.get(&(index + 1)));
                    if let (true, Some(nl)) = (
                        spec.legcheck && index == 1 && more && index < max_level,
                        nat_leg,
                    ) {
                        let child = child_of_build(plan, &b, index);
                        let l = {
                            let mut with = plans.clone();
                            with.push(p.clone());
                            let _g = tf::set_canon(with);
                            leg(&child, index + 1)
                        };
                        let pct = 100.0 * (l.instrs as f64 / nl.instrs as f64 - 1.0);
                        if pct > spec.l2_pct && !last_cand {
                            println!(
                                "CANON3 {tag} refuse {}: level 2 {:+.2} % > {} %",
                                cand.tag, pct, spec.l2_pct
                            );
                            continue;
                        }
                        // The wrap line seen from level 1: when the natural arm stops at
                        // level 2, level 2 on its own natural lists must stop there too.
                        if !nat
                            .and_then(|n| n.more.get(&(index + 1)).copied())
                            .unwrap_or(true)
                        {
                            let l2 = build_level_shape(
                                &l.rows,
                                child.artifacts.rounds,
                                (stop, index + 1),
                                last,
                                ChainKind::after(&child.artifacts),
                            )
                            .unwrap_or_else(|e| panic!("{tag} level 2 natural shape: {e}"));
                            if level_more(stop, index + 1, &l2) && !last_cand {
                                println!(
                                    "CANON3 {tag} refuse {}: level 2 crosses the wrap line on its natural lists",
                                    cand.tag
                                );
                                continue;
                            }
                        }
                        pre_leg = Some((child, l));
                    }
                    println!("CANON {tag} tier: {desc}");
                    chosen = Some((
                        p,
                        desc,
                        b,
                        if *fill { fill_tag(cand.tag) } else { cand.tag },
                    ));
                    break;
                }
                if chosen.is_none() && spec.total {
                    // The total fallback: the least refused candidate.
                    refused.sort_by_key(|r| r.0);
                    let (key, p, desc, b, ctag) = refused.swap_remove(0);
                    println!(
                        "CANON {tag} tier: TOTAL {desc} (past the natural last level {}, groups {}, polys {})",
                        key.0, key.1, key.2
                    );
                    chosen = Some((p, format!("TOTAL {desc}"), b, ctag));
                }
                let (p, desc, b, ctag) = chosen.expect("the natural candidate always ends it");
                out.tiers.insert(index, desc);
                out.cands.insert(index, ctag);
                plans.push(p);
                b
            } else {
                let (mut p, desc, _, _) =
                    canon_plan(index, &rows, &natural, &reference, spec, &spec.primary());
                println!("CANON {tag} tier: {desc}");
                out.tiers.insert(index, desc);
                out.cands.insert(index, "primary");
                let b = shape_of(&p);
                let b = if spec.kinds {
                    let sh = Shape::of(&b);
                    p.sizes = Some((sh.stacked.clone(), sh.kind_sizes()));
                    shape_of(&p)
                } else {
                    b
                };
                plans.push(p);
                b
            }
        } else {
            natural
        };
        let shape = Shape::of(&build);
        shape.print(&tag);
        out.shapes.insert(index, shape);
        let more = level_more(stop, index, &build);
        out.more.insert(index, more);
        if index >= max_level || !more {
            println!("CANON {tag} last emitted level (level_more {more})");
            break;
        }
        let (child, l) = match pre_leg.take() {
            Some(cl) => cl,
            None => {
                let child = child_of_build(plan, &build, index);
                let l = {
                    let _g = tf::set_canon(plans.clone());
                    leg(&child, index + 1)
                };
                (child, l)
            }
        };
        index += 1;
        println!(
            "CANON {name} {arm} L{index} program: {} instructions, routine bodies {}, group segments {}",
            l.instrs,
            l.routine_bodies,
            l.order.len()
        );
        rows = l.rows;
        rounds = child.artifacts.rounds;
        bound = ChainKind::after(&child.artifacts);
        out.legs.insert(index, l);
    }
    out
}

/// Design B, B4 step 1: the canonical-shape census for L2 / L3 on the named blocks.
/// `CANON_FILES` = `name=path,...` (published 128 files, the first block is the reference),
/// `POC_B_ELF` the guest.
#[test]
#[ignore = "Design B canon census: emits real level-1 programs (minutes, ~GBs)"]
fn designb_canon_census() {
    let elf_path = std::env::var("POC_B_ELF").expect("POC_B_ELF");
    let elf = std::fs::read(&elf_path).expect("the ELF");
    let files = std::env::var("CANON_FILES").expect("CANON_FILES");
    let spec = spec();
    println!(
        "CANON spec: scales {:?} tail {:?} (mantissa {}) round_rem_log {} round_q {:?} train {} groups {}",
        spec.scales,
        spec.tail_scales,
        spec.tail_mantissa,
        spec.round_rem_log,
        spec.round_q,
        spec.train,
        if spec.kinds { "kinds" } else { "greedy" }
    );
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = crate::lfm::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let mut refs: BTreeMap<usize, ProgramRows> = BTreeMap::new();
    let mut per: Vec<(String, Arm, Arm)> = Vec::new();
    for spec_file in files.split(',') {
        let (name, path) = spec_file.split_once('=').expect("name=path");
        let st = statement_of(path);
        let t = std::time::Instant::now();
        let plan = level_plan_with(
            elf.as_slice().into(),
            &opts,
            &format,
            st.view(),
            PreparedRootsFrom::Commit,
            None,
            false,
        )
        .expect("the plan");
        let program = plan.closed_block_program().expect("level 1");
        let mut rows1 = ProgramRows::of(&program);
        // `CANON_ROWS_SCALE=f` (synthetic extremes): every held-out block's level-1 rows times f
        // (all chips but the constant-sized CONST and PUBLIC); the training blocks as they are.
        if let Some(f) = std::env::var("CANON_ROWS_SCALE")
            .ok()
            .map(|v| v.parse::<f64>().expect("a scale"))
            .filter(|_| per.len() >= spec.train)
        {
            for c in 0..rows1.real.len() {
                if c != chip::CONST && c != chip::PUBLIC && rows1.real[c] > 0 {
                    rows1.real[c] = ((rows1.real[c] as f64 * f).ceil() as usize).max(1);
                }
            }
            println!("CANON {name} L1 rows scaled by {f}");
        }
        println!(
            "CANON {name} L1 program: {} instructions, {} base groups, emitted in {:.1}s",
            program.instrs.len(),
            plan.num_groups(),
            t.elapsed().as_secs_f64()
        );
        drop(program);
        // CANON_NATURAL_LEGS=0: the natural arm's level-1 shape only (the held-out run).
        let natural_legs = std::env::var("CANON_NATURAL_LEGS").map_or(true, |v| v != "0");
        let nat = chain(
            name,
            "natural",
            &plan,
            &rows1,
            None,
            None,
            if natural_legs { 3 } else { 1 },
        );
        let can = chain(
            name,
            "canon",
            &plan,
            &rows1,
            Some((&spec, &mut refs)),
            Some(&nat),
            3,
        );
        for (level, s) in &can.shapes {
            let Some(n) = nat.shapes.get(level) else {
                println!(
                    "CANON {name} SUMMARY L{level} shape: canon polys {}, groups {}",
                    s.polys(),
                    s.sizes.len()
                );
                continue;
            };
            println!(
                "CANON {name} SUMMARY L{level} shape: polys {} -> {} ({:+}), groups {} -> {}, cells {:.3} -> {:.3} G",
                n.polys(),
                s.polys(),
                s.polys() as i64 - n.polys() as i64,
                n.sizes.len(),
                s.sizes.len(),
                n.cells() as f64 / 1e9,
                s.cells() as f64 / 1e9
            );
        }
        for (level, l) in &can.legs {
            let Some(n) = nat.legs.get(level) else {
                println!(
                    "CANON {name} SUMMARY L{level} program: canon {} instructions",
                    l.instrs
                );
                continue;
            };
            println!(
                "CANON {name} SUMMARY L{level} program: instructions {} -> {} ({:+.2} %)",
                n.instrs,
                l.instrs,
                100.0 * (l.instrs as f64 / n.instrs as f64 - 1.0)
            );
        }
        let (np, ng) = (nat.shapes[&1].polys(), nat.shapes[&1].sizes.len());
        let (cp, cg) = (can.shapes[&1].polys(), can.shapes[&1].sizes.len());
        let l2 = match (nat.legs.get(&2), can.legs.get(&2)) {
            (Some(n), Some(c)) => format!(
                "{:+.2} %",
                100.0 * (c.instrs as f64 / n.instrs as f64 - 1.0)
            ),
            _ => "-".into(),
        };
        println!(
            "CANON3 {name} RESULT: cands {:?} | L1 polys {np} -> {cp} ({:+}) groups {ng} -> {cg} | L2 {l2} | levels {} -> {} | covered {}",
            can.cands,
            cp as i64 - np as i64,
            nat.shapes.len(),
            can.shapes.len(),
            can.cands.values().all(|&t| primary(t))
        );
        per.push((name.to_string(), nat, can));
    }
    let held: Vec<&(String, Arm, Arm)> = per.iter().skip(spec.train).collect();
    let covered = held
        .iter()
        .filter(|(_, _, c)| c.cands.values().all(|&t| primary(t)))
        .count();
    // The f8 ladders under any of the up-front round forms (q = 17 .. 14).
    let upfront = held
        .iter()
        .filter(|(_, _, c)| {
            c.cands
                .values()
                .all(|&t| primary(t) || t.trim_start_matches("fill-").starts_with("up-"))
        })
        .count();
    // ... or with chips on their own f8 tiers.
    let chipwise = held
        .iter()
        .filter(|(_, _, c)| {
            c.cands.values().all(|&t| {
                let t = t.trim_start_matches("fill-");
                t == "primary" || t.starts_with("up-") || t.starts_with("chip")
            })
        })
        .count();
    let mut by_cand: BTreeMap<(usize, &'static str), usize> = BTreeMap::new();
    for (_, _, c) in &held {
        for (&l, &t) in &c.cands {
            *by_cand.entry((l, t)).or_default() += 1;
        }
    }
    println!(
        "CANON3 coverage: held-out blocks {}, all levels primary {covered}, all levels on the f8 ladders x round forms {upfront}, with chipwise f8 tiers too {chipwise}; candidates per level {by_cand:?}",
        held.len()
    );
    // Group bodies: per level, per arm, each block's group-glue bodies against the first block's.
    for arm in ["natural", "canon"] {
        let levels: BTreeSet<usize> = per
            .iter()
            .flat_map(|(_, n, c)| (if arm == "natural" { n } else { c }).legs.keys().copied())
            .collect();
        for level in levels {
            // label (child group's table list) -> hashes seen
            let mut by_label: HashMap<String, BTreeSet<u128>> = HashMap::new();
            let mut first: BTreeSet<u128> = BTreeSet::new();
            let mut all: BTreeSet<u128> = BTreeSet::new();
            let mut new_bodies: BTreeSet<u128> = BTreeSet::new();
            let (mut held, mut held_ok) = (0usize, 0usize);
            for (b, (name, nat, can)) in per.iter().enumerate() {
                let a = if arm == "natural" { nat } else { can };
                let Some(l) = a.legs.get(&level) else {
                    continue;
                };
                let child = &a.shapes[&(level - 1)];
                let labels = child.labels();
                let groups: Vec<&(&'static str, u128, u64)> = l
                    .order
                    .iter()
                    .filter(|(lab, _, _)| *lab == "emit_leaf_group")
                    .collect();
                let mut missing = 0usize;
                let mut missing_instrs = 0u64;
                let mut lines = Vec::new();
                for (g, (_, h, n)) in groups.iter().enumerate() {
                    let label = labels.get(g).cloned().unwrap_or_else(|| "?".into());
                    by_label.entry(label.clone()).or_default().insert(*h);
                    all.insert(*h);
                    let known = first.contains(h);
                    if b >= spec.train && !known {
                        missing += 1;
                        missing_instrs += n;
                        new_bodies.insert(*h);
                    }
                    lines.push(format!(
                        "CANON BODIES {arm} L{level} {name} g{g}: {:032x} {n} instrs{} | {label}",
                        h,
                        if b >= spec.train && !known {
                            " NEW"
                        } else {
                            ""
                        }
                    ));
                }
                for line in lines {
                    println!("{line}");
                }
                println!(
                    "CANON BODIES {arm} L{level} {name}: group segments {} (child groups {}), not in the training set {missing} ({missing_instrs} instrs)",
                    groups.len(),
                    labels.len()
                );
                if b < spec.train {
                    first.extend(groups.iter().map(|(_, h, _)| *h));
                } else {
                    held += 1;
                    held_ok += usize::from(missing == 0);
                }
            }
            // (c) Finer bodies: the leg's routine-granularity bodies, the set a group body is
            // assembled from.
            {
                let (mut all_r, mut train_r) = (HashMap::new(), BTreeSet::new());
                let (mut held_r, mut held_r_ok) = (0usize, 0usize);
                for (b, (_, nat, can)) in per.iter().enumerate() {
                    let a = if arm == "natural" { nat } else { can };
                    let Some(l) = a.legs.get(&level) else {
                        continue;
                    };
                    all_r.extend(l.routines.iter().map(|(&h, &n)| (h, n)));
                    if b < spec.train {
                        train_r.extend(l.routines.keys().copied());
                    } else {
                        held_r += 1;
                        held_r_ok += usize::from(l.routines.keys().all(|h| train_r.contains(h)));
                    }
                }
                println!(
                    "CANON ROUTINES {arm} L{level} union: {} distinct routine bodies ({} instrs), training {}; held-out blocks {held_r}, all routine bodies known {held_r_ok}",
                    all_r.len(),
                    all_r.values().sum::<u64>(),
                    train_r.len()
                );
                for (h, n) in &all_r {
                    println!("CANON ROUTINE {arm} L{level} {h:032x} {n}");
                }
            }
            let inconsistent = by_label.values().filter(|s| s.len() > 1).count();
            println!(
                "CANON BODIES {arm} L{level} union: {} distinct group bodies, {} distinct child-group table lists, {} lists with more than one body; training bodies {}; held-out blocks {held}, all bodies known {held_ok}, new distinct bodies {}",
                all.len(),
                by_label.len(),
                inconsistent,
                first.len(),
                new_bodies.len()
            );
        }
    }
}

/// Round 3d piece 6: the level-1 group table lists the up-front tier set can produce, enumerated
/// over its grid without emitting. A level-2 group body is a function of its child group's table
/// list (0 exceptions over 84 lists on 124 blocks, zf/designB-canon3 run d4g), so the distinct
/// lists are the level-2 rack ROM.
///
/// Each rack's tables come from one shape build per tier (instruction scale, tail scale, round
/// sizes); each table's stacked shape is read from those builds (asserted context-free); the
/// groups of a grid point are `block_groups` over the concatenated stacked shapes, as the format
/// cuts them. `ROM_CHECK` grid points are rebuilt through `build_level_shape` and their lists
/// compared (the synthetic cut must equal the format's).
///
/// Grid: instruction scale on the f8 ladder (`CANON_STEPS`, 0.125 .. 8), the full round chunks
/// 0 ..= `ROM_NMAX`, the round remainder on each round form (q = 17, 16, 15, 14, 12, 10: the
/// remainder rounded up to 2^q in binary pieces; `rnat`: the format's own two-piece split), the
/// tail scale on the same ladder (joint) or per family (`ROM_TAILCHIP=1`). Lists are counted
/// cumulatively per round form, greedy groups and groups cut at the rack kinds.
#[test]
#[ignore = "Design B L2 ROM enumeration: emits one real level-1 program (about a minute)"]
fn designb_l2_rom_enum() {
    use crate::lfm::wlfm::chip_chunk_rows_split;
    use std::collections::HashSet;
    let elf = std::fs::read(std::env::var("POC_B_ELF").expect("POC_B_ELF")).expect("the ELF");
    let st = statement_of(&std::env::var("ROM_REF").expect("ROM_REF"));
    let spec = spec();
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = crate::lfm::whir_block::verifier_presets(format);
    let plan = level_plan_with(
        elf.as_slice().into(),
        &presets.base_options,
        &format,
        st.view(),
        PreparedRootsFrom::Commit,
        None,
        false,
    )
    .expect("the plan");
    let rows = ProgramRows::of(&plan.closed_block_program().expect("level 1"));
    println!("ROM reference rows: {}", rows_line(&rows));
    let compression = ProofCompression::Four;
    let (stop, last) = (compression.stop(), compression.last());
    let rounds = level_rounds(&plan);
    let bound: ChainKind = Some(*plan.id()).into();
    let index = 1usize;
    let build = |p: Option<&CanonPlan>| -> Shape {
        let _g = tf::set_canon(p.into_iter().cloned().collect());
        Shape::of(
            &build_level_shape(&rows, rounds, (stop, index), last, bound)
                .unwrap_or_else(|e| panic!("shape: {e}")),
        )
    };
    let natural_build = build_level_shape(&rows, rounds, (stop, index), last, bound).expect("nat");
    let natural = Shape::of(&natural_build);
    let cap = natural.cap;
    // (name, nv) -> stacked shape, from every build.
    let mut cat: HashMap<(String, u8), (usize, usize)> = HashMap::new();
    let mut add = |sh: &Shape| {
        for (t, (name, nv, _)) in sh.tables.iter().enumerate() {
            let s = sh.stacked[t];
            let prev = cat.insert((name.clone(), *nv), s);
            assert!(
                prev.is_none_or(|p| p == s),
                "{name}:{nv} stacked {prev:?} vs {s:?}"
            );
        }
    };
    add(&natural);
    let padded = crate::lfm::layout::padded_rows;
    let cuts = level_cuts(index);
    let cut = crate::lfm::wlfm::wlfm_chunk_log();
    let small = |c: usize| c == chip::CONST || c == chip::PUBLIC;
    let lists_at = |s: f64| -> Vec<Option<Vec<usize>>> {
        LFM.iter()
            .enumerate()
            .map(|(k, &(_, c))| {
                c.map(|c| {
                    if small(c) {
                        return natural_build.artifacts.lfm_chunks[k].clone();
                    }
                    let target = (rows.real[c] as f64 * s).ceil() as usize;
                    chip_chunk_rows_split(
                        target,
                        padded(target),
                        cuts.log_for(Some(c), cut),
                        cuts.1,
                    )
                })
            })
            .collect()
    };
    let tail_at = |s: f64| {
        let t = |c: usize| (rows.real[c] as f64 * s).ceil() as usize;
        crate::lfm::b3l_tables::B3lShape::of_rows_with_tail(
            t(chip::B3L),
            0,
            t(chip::MUX),
            t(chip::CAP),
            t(chip::CAP_READ),
            rows.greedy_lean_tail,
            rows.lean_tail,
        )
    };
    let base = CanonPlan {
        real: rows.real.to_vec(),
        ..Default::default()
    };
    let of_kind = |sh: &Shape, k: Kind| -> Vec<(String, u8)> {
        sh.tables
            .iter()
            .zip(&sh.kinds)
            .filter(|&(_, &kk)| kk == k)
            .map(|((n, v, _), _)| (n.clone(), *v))
            .collect()
    };
    let ladder = spec.scales.clone();
    // Instruction rack per scale.
    let mut instr: Vec<Vec<(String, u8)>> = Vec::new();
    for &s in &ladder {
        let sh = build(Some(&CanonPlan {
            lfm: lists_at(s),
            ..base.clone()
        }));
        add(&sh);
        instr.push(of_kind(&sh, Kind::Instr));
    }
    // Round tables of every size from 2^10 to the full chunk.
    let full = *natural_build
        .artifacts
        .b3l
        .rounds
        .iter()
        .max()
        .expect("round chunks");
    let full_log = full.trailing_zeros();
    {
        let sh = build(Some(&CanonPlan {
            rounds: Some((10..=full_log).rev().map(|l| 1usize << l).collect()),
            ..base.clone()
        }));
        add(&sh);
    }
    let round_name = natural
        .tables
        .iter()
        .zip(&natural.kinds)
        .find(|&(_, &k)| k == Kind::Round)
        .map(|((n, _, _), _)| n.clone())
        .expect("a round table");
    // Lean tail per scale (joint), and per family (`ROM_TAILCHIP`).
    let tailchip = std::env::var("ROM_TAILCHIP").is_ok_and(|v| v != "0");
    let mut tails: Vec<Vec<(String, u8)>> = Vec::new();
    let tail_plan = |sh: &crate::lfm::b3l_tables::B3lShape| CanonPlan {
        heads: Some(sh.heads.clone()),
        muxes: Some(sh.muxes.clone()),
        caps: Some(sh.caps.clone()),
        cap_reads: Some(sh.cap_reads.clone()),
        ..base.clone()
    };
    if tailchip {
        for &sh_s in &ladder {
            for &sm in &ladder {
                let mut sh = tail_at(sh_s);
                let m = tail_at(sm);
                sh.muxes = m.muxes;
                sh.caps = m.caps;
                sh.cap_reads = m.cap_reads;
                let shp = build(Some(&tail_plan(&sh)));
                add(&shp);
                tails.push(of_kind(&shp, Kind::Tail));
            }
        }
    } else {
        for &s in &ladder {
            let shp = build(Some(&tail_plan(&tail_at(s))));
            add(&shp);
            tails.push(of_kind(&shp, Kind::Tail));
        }
    }
    tails.sort();
    tails.dedup();
    instr.sort();
    instr.dedup();
    println!(
        "ROM racks: {} distinct instruction racks over {} scales, {} distinct tails, round chunk 2^{full_log}, {} table kinds catalogued",
        instr.len(),
        ladder.len(),
        tails.len(),
        cat.len()
    );
    // Round remainders per form, cumulative.
    let nmax: usize = std::env::var("ROM_NMAX")
        .ok()
        .map_or(14, |v| v.parse().expect("nmax"));
    let rem_lists = |form: &str| -> Vec<Vec<usize>> {
        let mut out: Vec<Vec<usize>> = Vec::new();
        if form == "rnat" {
            out.push(Vec::new());
            for a in 10..full_log {
                out.push(vec![1 << a]);
                for b in 10..a {
                    out.push(vec![1 << a, 1 << b]);
                }
            }
        } else {
            let q: u32 = form.trim_start_matches('q').parse().expect("q");
            for k in 0..(1usize << (full_log - q)) {
                out.push(pieces(k << q));
            }
        }
        out
    };
    let polys = crate::lfm::wlfm::WLFM_GROUP_POLYS;
    let label = |t: &[(String, u8)]| -> String {
        t.iter()
            .map(|(n, v)| format!("{n}:{v}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let groups_of = |seq: &[(String, u8)], cut_kinds: Option<&[Kind]>| -> Vec<String> {
        let stacked: Vec<(usize, usize)> = seq.iter().map(|k| cat[k]).collect();
        let sizes: Vec<usize> = match cut_kinds {
            None => stark::multilinear_block::block_groups(&stacked, cap, polys).expect("groups"),
            Some(kinds) => {
                let mut out = Vec::new();
                let mut start = 0usize;
                while start < kinds.len() {
                    let end = (start..kinds.len())
                        .find(|&t| kinds[t] != kinds[start])
                        .unwrap_or(kinds.len());
                    out.extend(
                        stark::multilinear_block::block_groups(&stacked[start..end], cap, polys)
                            .expect("groups"),
                    );
                    start = end;
                }
                out
            }
        };
        let mut at = 0usize;
        sizes
            .iter()
            .map(|&n| {
                let l = label(&seq[at..at + n]);
                at += n;
                l
            })
            .collect()
    };
    // Validation: rebuild some grid points through the format.
    let checks: usize = std::env::var("ROM_CHECK")
        .ok()
        .map_or(24, |v| v.parse().expect("checks"));
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut next = |m: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % m as u64) as usize
    };
    for _ in 0..checks {
        let (si, n, ti) = (next(ladder.len()), next(nmax + 1), next(ladder.len()));
        let rems = rem_lists(["q17", "q15", "q12", "q10", "rnat"][next(5)]);
        let rem = rems[next(rems.len())].clone();
        let mut r = vec![full; n];
        r.extend(rem.iter().copied());
        if r.is_empty() {
            continue;
        }
        let ts = tail_at(ladder[ti]);
        let p = CanonPlan {
            lfm: lists_at(ladder[si]),
            rounds: Some(r.clone()),
            ..tail_plan(&ts)
        };
        let sh = build(Some(&p));
        let mut seq = of_kind(&sh, Kind::Instr);
        seq.extend(
            r.iter()
                .map(|&x| (round_name.clone(), x.trailing_zeros() as u8)),
        );
        seq.extend(of_kind(&sh, Kind::Tail));
        let synth = groups_of(&seq, None);
        assert_eq!(
            synth,
            sh.labels(),
            "synthetic groups differ from the format's at scale {} n {n} rem {rem:?} tail {}",
            ladder[si],
            ladder[ti]
        );
    }
    println!("ROM check: {checks} grid points rebuilt through the format, groups equal");
    // Enumerate, in parallel over (remainder, full-chunk count).
    let forms = ["q17", "q16", "q15", "q14", "q12", "q10", "rnat"];
    let mut jobs: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    {
        let mut rems_done: HashSet<Vec<usize>> = HashSet::new();
        for (f, form) in forms.iter().enumerate() {
            for rem in rem_lists(form) {
                if rems_done.insert(rem.clone()) {
                    for n in 0..=nmax {
                        jobs.push((f, rem.clone(), n));
                    }
                }
            }
        }
    }
    let workers = std::thread::available_parallelism()
        .map_or(8, |n| n.get())
        .min(
            std::env::var("ROM_WORKERS")
                .ok()
                .map_or(96, |v| v.parse().expect("workers")),
        );
    for cut_kinds in [false, true] {
        let t0 = std::time::Instant::now();
        // label -> (least form index, least full-chunk count)
        type Seen = HashMap<String, (usize, usize)>;
        let next_job = std::sync::atomic::AtomicUsize::new(0);
        let parts: Vec<Seen> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..workers)
                .map(|_| {
                    sc.spawn(|| {
                        let mut seen: Seen = HashMap::new();
                        loop {
                            let j = next_job.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some((f, rem, n)) = jobs.get(j) else {
                                break;
                            };
                            let mut rr: Vec<(String, u8)> =
                                vec![(round_name.clone(), full_log as u8); *n];
                            rr.extend(
                                rem.iter()
                                    .map(|&x| (round_name.clone(), x.trailing_zeros() as u8)),
                            );
                            for i in &instr {
                                for t in &tails {
                                    let mut seq = i.clone();
                                    seq.extend(rr.iter().cloned());
                                    seq.extend(t.iter().cloned());
                                    let kinds: Vec<Kind> =
                                        std::iter::repeat_n(Kind::Instr, i.len())
                                            .chain(std::iter::repeat_n(Kind::Round, rr.len()))
                                            .chain(std::iter::repeat_n(Kind::Tail, t.len()))
                                            .collect();
                                    for g in groups_of(&seq, cut_kinds.then_some(kinds.as_slice()))
                                    {
                                        let e = seen.entry(g).or_insert((*f, *n));
                                        *e = (e.0.min(*f), e.1.min(*n));
                                    }
                                }
                            }
                        }
                        seen
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("worker")).collect()
        });
        let mut seen: Seen = HashMap::new();
        for part in parts {
            for (g, (f, n)) in part {
                let e = seen.entry(g).or_insert((f, n));
                *e = (e.0.min(f), e.1.min(n));
            }
        }
        let kind_of = |g: &str| {
            if g.contains("LFM_") {
                "instr"
            } else if g.contains("B3L_HEAD") || g.contains("LEAN_") || g.contains("B3L_XOR") {
                "tail"
            } else {
                "round"
            }
        };
        let arm = if cut_kinds { "kinds" } else { "greedy" };
        for (f, form) in forms.iter().enumerate() {
            let mut by_kind: BTreeMap<&'static str, usize> = BTreeMap::new();
            let mut by_n = vec![0usize; nmax + 1];
            for (g, &(gf, gn)) in &seen {
                if gf <= f {
                    *by_kind.entry(kind_of(g)).or_default() += 1;
                    by_n[gn] += 1;
                }
            }
            println!(
                "ROM {arm} through {form}: {} distinct group lists ({by_kind:?}); by least full-chunk count {by_n:?}",
                by_kind.values().sum::<usize>()
            );
        }
        println!(
            "ROM {arm}: {} jobs on {workers} workers in {:.1}s",
            jobs.len(),
            t0.elapsed().as_secs_f64()
        );
        if std::env::var("ROM_DUMP").is_ok_and(|v| v != "0") {
            let mut all: Vec<(&String, &(usize, usize))> = seen.iter().collect();
            all.sort();
            for (g, (f, n)) in all {
                println!("ROM LIST {arm} {} n{n} | {g}", forms[*f]);
            }
        }
    }
}

/// Round 3d piece 6: the host page-sum on the canonical chain's level-2 and level-3 programs.
/// Per block (`CANON_FILES`, the first block is the tier reference): the canon arm's chain
/// (`CANON3` rules, as the census), then each upper program through the design-B host evaluator
/// ([`crate::lfm::designb_host::schedule_of_program`] at the leg's innermost scopes, the bodies
/// learned in block order): columns equal to the program's own rows, the four faults, the time
/// on 12 threads and on one. The program columns of a level are a function of its child's shape
/// alone (the leg is emitted from `artifacts.without_columns()`), so no proof is needed.
#[cfg(not(feature = "blake2b-320"))]
#[test]
#[ignore = "Design B L2 / L3 host: emits real level-1 programs and their legs (minutes, ~GBs)"]
fn designb_host_l2l3() {
    use crate::lfm::designb_host::{
        EvalJob, Rom, eval_job, eval_jobs, mult_mask, schedule_of_program, tests::evaluate,
    };
    use std::sync::{Mutex, RwLock};
    let elf = std::fs::read(std::env::var("POC_B_ELF").expect("POC_B_ELF")).expect("the ELF");
    let files = std::env::var("CANON_FILES").expect("CANON_FILES");
    let spec = spec();
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = crate::lfm::whir_block::verifier_presets(format);
    let mask = mult_mask();
    let rom: Rom = Mutex::new(HashMap::new());
    let gate = RwLock::new(());
    let pools = (
        rayon::ThreadPoolBuilder::new()
            .num_threads(12)
            .build()
            .unwrap(),
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap(),
    );
    let mut refs: BTreeMap<usize, ProgramRows> = BTreeMap::new();
    let mut sums: Vec<(String, f64, f64, f64, bool)> = Vec::new();
    for (k, spec_file) in files.split(',').enumerate() {
        let (name, path) = spec_file.split_once('=').expect("name=path");
        let st = statement_of(path);
        let plan = level_plan_with(
            elf.as_slice().into(),
            &presets.base_options,
            &format,
            st.view(),
            PreparedRootsFrom::Commit,
            None,
            false,
        )
        .expect("the plan");
        let rows1 = ProgramRows::of(&plan.closed_block_program().expect("level 1"));
        let nat = chain(name, "natural", &plan, &rows1, None, None, 3);
        KEEP_LEGS.with(|x| x.set(true));
        let mut can = chain(
            name,
            "canon",
            &plan,
            &rows1,
            Some((&spec, &mut refs)),
            Some(&nat),
            3,
        );
        KEEP_LEGS.with(|x| x.set(false));
        println!(
            "L2HOST {name} cands {:?} levels {} (natural {})",
            can.cands,
            can.shapes.len(),
            nat.shapes.len()
        );
        let (mut t12, mut t1, mut lay, mut ok) = (0.0, 0.0, 0.0, true);
        let mut jobs: Vec<EvalJob> = Vec::new();
        for (&level, l) in can.legs.iter_mut() {
            let (instrs, marks) = l.prog.take().expect("kept leg");
            let n = instrs.len();
            let before: std::collections::HashSet<u128> = rom
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, b)| b.is_some())
                .map(|(h, _)| *h)
                .collect();
            let new_before = before.len();
            let d = schedule_of_program(instrs, &marks, 0, (0.0, 0.0), &rom, &mask, true)
                .unwrap_or_else(|e| panic!("{name} L{level} schedule: {e}"));
            let tag = format!("{name}-L{level}");
            let o = evaluate(
                &tag,
                k as u64 * 1000 + level as u64,
                &d,
                &rom,
                &mask,
                &gate,
                &pools,
            );
            jobs.push(eval_job(&d, &rom, k as u64 * 1000 + level as u64));
            let new_after = rom.lock().unwrap().values().flatten().count();
            if k >= spec.train {
                let r = rom.lock().unwrap();
                let mut by: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
                for (h, b) in r.iter() {
                    if let (Some(b), false) = (b, before.contains(h)) {
                        let e = by.entry(b.label).or_default();
                        e.0 += 1;
                        e.1 += b.n_instrs as u64;
                    }
                }
                println!("L2HOST {tag}: missed by label {by:?}");
            }
            println!(
                "L2HOST {tag}: program {n} instrs, schedule {:.3}s, new bodies {} ({} instrs) of {} held{}",
                d.tpl_s,
                d.new_bodies,
                d.new_instrs,
                new_after,
                if k >= spec.train && new_after > new_before {
                    " MISSED"
                } else {
                    ""
                }
            );
            t12 += o.eval12_ms;
            t1 += o.eval1_ms;
            lay += o.lay_ms;
            ok &= o.ok;
        }
        // L2 and L3 evaluated together (every chip of both levels one parallel set), best of 3.
        let (mut jl, mut je) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            let (l, e, _) = pools.0.install(|| eval_jobs(&jobs));
            jl = jl.min(l);
            je = je.min(e);
        }
        let (_, j1, _) = pools.1.install(|| eval_jobs(&jobs));
        println!(
            "L2HOST {name} JOINT L2+L3 12thr: layout {jl:.2} ms + eval {je:.2} ms = {:.2} ms; 1thr eval {j1:.2} ms",
            jl + je
        );
        println!(
            "L2HOST {name} TOTAL L2+L3: eval 12thr {t12:.2} ms + layout {lay:.2} ms = {:.2} ms; eval 1thr {t1:.2} ms; columns {}",
            t12 + lay,
            if ok { "PASS" } else { "FAIL" }
        );
        sums.push((name.to_string(), t12, lay, t1, ok));
    }
    let r = rom.lock().unwrap();
    let held: Vec<_> = r.values().flatten().collect();
    println!(
        "L2HOST SUMMARY blocks {} fail {:?} | L2+L3 12thr max {:.2} ms | ROM bodies {} instrs {} cells {}",
        sums.len(),
        sums.iter()
            .filter(|s| !s.4)
            .map(|s| s.0.clone())
            .collect::<Vec<_>>(),
        sums.iter().map(|s| s.1 + s.2).fold(0.0, f64::max),
        held.len(),
        held.iter().map(|b| b.n_instrs as u64).sum::<u64>(),
        held.iter().map(|b| b.cells() as u64).sum::<u64>()
    );
    assert!(
        sums.iter().all(|s| s.4),
        "an upper program's columns differ"
    );
}

/// Round 3d piece 6: the L2 / L3 leaf ROM built from the tier grid alone, then checked on blocks.
///
/// Release side (no block but the tier reference, `ROM_REF`): level-1 canonical shapes over a
/// grid of the up-front tiers (every instruction scale of the ladder at the reference's rounds and
/// tail; every tail scale at the reference's instruction rack; round remainders of `ROM_Q` form at
/// 0 ..= 3 full chunks; and the cross of `ROM_CROSS` scales), each with its level-2 leg; each
/// level-2 program under the primary / up-r16 / up-r12 tiers with its level-3 leg; every leg cut
/// into the design-B host's leaf bodies, their union the ROM.
/// Block side (`CANON_FILES`): the canonical chain of each block (`CANON3` rules) and its leg
/// programs scheduled against the ROM; a leaf body not in it is a miss (printed by label, then
/// dropped, so the ROM stays the release one).
#[test]
#[ignore = "Design B L2 / L3 leaf ROM: emits hundreds of legs (minutes, ~GBs)"]
fn designb_l2_leaf_rom() {
    use crate::lfm::designb_host::{Rom, mult_mask, schedule_of_program};
    use crate::lfm::wlfm::chip_chunk_rows_split;
    use std::sync::Mutex;
    let elf = std::fs::read(std::env::var("POC_B_ELF").expect("POC_B_ELF")).expect("the ELF");
    let spec = spec();
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = crate::lfm::whir_block::verifier_presets(format);
    let plan_of = |path: &str| {
        let st = statement_of(path);
        level_plan_with(
            elf.as_slice().into(),
            &presets.base_options,
            &format,
            st.view(),
            PreparedRootsFrom::Commit,
            None,
            false,
        )
        .expect("the plan")
    };
    let mask = mult_mask();
    let rom: Rom = Mutex::new(HashMap::new());
    let compression = census_compression();
    let (stop, last) = (compression.stop(), compression.last());
    // The tier reference: its chain fills the per-level reference rows.
    let ref_path = std::env::var("ROM_REF").expect("ROM_REF");
    let plan = plan_of(&ref_path);
    let rows = ProgramRows::of(&plan.closed_block_program().expect("level 1"));
    let mut refs: BTreeMap<usize, ProgramRows> = BTreeMap::new();
    {
        let nat = chain("ref", "natural", &plan, &rows, None, None, 3);
        let _ = chain(
            "ref",
            "canon",
            &plan,
            &rows,
            Some((&spec, &mut refs)),
            Some(&nat),
            3,
        );
    }
    let rounds = level_rounds(&plan);
    let bound: ChainKind = Some(*plan.id()).into();
    let natural_build = build_level_shape(&rows, rounds, (stop, 1), last, bound).expect("nat");
    let padded = crate::lfm::layout::padded_rows;
    let cuts = level_cuts(1);
    let cut = crate::lfm::wlfm::wlfm_chunk_log();
    let small = |c: usize| c == chip::CONST || c == chip::PUBLIC;
    let lists_at = |s: f64| -> Vec<Option<Vec<usize>>> {
        LFM.iter()
            .enumerate()
            .map(|(k, &(_, c))| {
                c.map(|c| {
                    if small(c) {
                        return natural_build.artifacts.lfm_chunks[k].clone();
                    }
                    let target = (rows.real[c] as f64 * s).ceil() as usize;
                    chip_chunk_rows_split(
                        target,
                        padded(target),
                        cuts.log_for(Some(c), cut),
                        cuts.1,
                    )
                })
            })
            .collect()
    };
    let tail_at = |s: f64| {
        let t = |c: usize| (rows.real[c] as f64 * s).ceil() as usize;
        crate::lfm::b3l_tables::B3lShape::of_rows_with_tail(
            t(chip::B3L),
            t(chip::B2L),
            t(chip::MUX),
            t(chip::CAP),
            t(chip::CAP_READ),
            rows.greedy_lean_tail,
            rows.lean_tail,
        )
    };
    // The round family the grid varies: BLAKE3's, or BLAKE2b's under a BLAKE2b hash (the 160
    // build's levels hash with BLAKE2b only: no BLAKE3 rounds).
    let b2 = natural_build.artifacts.b3l.rounds.is_empty();
    let ref_rounds = if b2 {
        natural_build.artifacts.b3l.b2l_rounds().to_vec()
    } else {
        natural_build.artifacts.b3l.rounds.clone()
    };
    let full = *ref_rounds.iter().max().expect("round chunks");
    let full_log = full.trailing_zeros();
    let n0 = ref_rounds.iter().filter(|&&r| r == full).count();
    // The release grid: the up-front ladder's rungs to 8x (CANON3_TOTAL's rungs past it are a
    // block side matter: a grid point at 2^24 x the reference is no release leg).
    let ladder: Vec<f64> = spec
        .scales
        .iter()
        .copied()
        .filter(|&s| s <= 8.0 + 1e-9)
        .collect();
    let q: u32 = std::env::var("ROM_Q")
        .ok()
        .map_or(15, |v| v.parse().expect("q"));
    // Grid points: (instruction scale, rounds, tail scale, one chip's table override).
    type Point = (f64, Vec<usize>, f64, Option<(usize, u32, bool, u32)>);
    let mut points: Vec<Point> = Vec::new();
    for &s in &ladder {
        points.push((s, ref_rounds.clone(), 1.0, None));
        points.push((1.0, ref_rounds.clone(), s, None));
    }
    // `ROM_KIND_SWEEP=1` (default on): every instruction chip alone as one table of 2^h rows, full
    // and one row short, at every height to its cut: each table kind's term at every height,
    // padded or not, whatever the block.
    if std::env::var("ROM_KIND_SWEEP").map_or(true, |v| v != "0") {
        for (k, &(_, c)) in LFM.iter().enumerate() {
            let Some(c) = c else { continue };
            for h in 1..=cuts.log_for(Some(c), cut) {
                for full in [true, false] {
                    points.push((1.0, ref_rounds.clone(), 1.0, Some((k, h, full, 1))));
                }
            }
            // A chip past its cut is several full tables at the cut, read at one claim point: the
            // second's term shares the first's work (x-keccak-1MB: BITDEC [22, 22, 19]).
            let top = cuts.log_for(Some(c), cut);
            for n in [2u32, 3] {
                points.push((1.0, ref_rounds.clone(), 1.0, Some((k, top, true, n))));
            }
        }
    }
    for n in 0..=3usize {
        for k in 0..(1usize << (full_log - q)) {
            let mut r = vec![full; n];
            r.extend(pieces(k << q));
            if !r.is_empty() {
                points.push((1.0, r, 1.0, None));
            }
        }
    }
    // The cross (default on): instruction x tail scales with the reference's full rounds +-1 and
    // a half round. A small tail beside 3-5 full rounds (tail 0.5: the L1 side chain at 2^24,
    // depth 19) is a chain no one-dimension point makes (p02-sha256-32B, p0c-bls-g1msm-1 under
    // chip-tailchip-rnat). `ROM_CROSS=none` turns it off.
    let cross: Vec<f64> = match std::env::var("ROM_CROSS") {
        Ok(v) if v == "none" => Vec::new(),
        Ok(v) => v.split(',').map(|x| x.parse().expect("scale")).collect(),
        Err(_) => vec![0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 2.6, 3.5, 5.0],
    };
    for &a in &cross {
        for &b in &cross {
            for n in [n0.saturating_sub(1), n0, n0 + 1] {
                let mut r = vec![full; n];
                r.push(full >> 1);
                points.push((a, r, b, None));
            }
        }
    }
    let workers: usize = std::env::var("ROM_WORKERS")
        .ok()
        .map_or(24, |v| v.parse().expect("workers"));
    println!(
        "LEAFROM grid: {} level-1 points (q {q}, cross {cross:?}), {workers} workers",
        points.len()
    );
    let t0 = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let l2cands: Vec<Cand> = spec
        .candidates()
        .into_iter()
        .filter(|c| matches!(c.tag, "primary" | "up-r16" | "up-r12"))
        .collect();
    let legs = std::sync::atomic::AtomicUsize::new(0);
    // The chain and table-term shapes the grid emits (census notes), to name what a block's missed
    // body needs.
    let grid_notes: Mutex<std::collections::BTreeSet<String>> = Mutex::new(Default::default());
    // `LEAFROM_ROM_IN=<file>`: the grid's ROM from an earlier run's `LEAFROM_ROM_OUT` (the grid is
    // skipped; the hash sweeps below still run on top of it).
    let rom_in = std::env::var("LEAFROM_ROM_IN").ok();
    if let Some(path) = &rom_in {
        *rom.lock().unwrap() =
            crate::lfm::designb_host::tests::load_rom(path).expect("the grid ROM");
        println!(
            "LEAFROM grid ROM read from {path}: {} bodies",
            rom.lock().unwrap().len()
        );
    }
    let points: Vec<Point> = if rom_in.is_some() { Vec::new() } else { points };
    let keep_notes = || {
        let n = crate::lfm::designb_host::last_notes();
        grid_notes.lock().unwrap().extend(
            n.into_iter()
                .filter(|t| t.starts_with("shift") || t.starts_with("term")),
        );
    };
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| {
                KEEP_LEGS.with(|x| x.set(true));
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((si, r, ti, ov)) = points.get(i) else {
                        break;
                    };
                    let ts = tail_at(*ti);
                    let mut rows = rows;
                    let mut lfm = lists_at(*si);
                    if let Some((k, h, full, n)) = *ov {
                        let c = LFM[k].1.expect("a chip");
                        let one = if full { 1usize << h } else { (1usize << h) - 1 }.max(1);
                        rows.real[c] = one + (n as usize - 1) * (1usize << h);
                        lfm[k] = Some(vec![1usize << h; n as usize]);
                    }
                    let p1 = CanonPlan {
                        real: rows.real.to_vec(),
                        lfm,
                        rounds: (!b2).then(|| r.clone()),
                        heads: Some(ts.heads.clone()),
                        muxes: Some(ts.muxes.clone()),
                        caps: Some(ts.caps.clone()),
                        cap_reads: Some(ts.cap_reads.clone()),
                        b2l_rounds: b2.then(|| r.clone()),
                        b2l_heads: b2.then(|| ts.b2l_heads().to_vec()),
                        sizes: None,
                    };
                    let (b1, child) = {
                        let _g = tf::set_canon(vec![p1.clone()]);
                        let b = build_level_shape(&rows, rounds, (stop, 1), last, bound)
                            .unwrap_or_else(|e| panic!("point {i}: {e}"));
                        let child = child_of_build(&plan, &b, 1);
                        (b, child)
                    };
                    if !level_more(stop, 1, &b1) {
                        continue;
                    }
                    let l2 = {
                        let _g = tf::set_canon(vec![p1.clone()]);
                        leg(&child, 2)
                    };
                    legs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let rows2 = l2.rows;
                    let (instrs, marks) = l2.prog.expect("kept");
                    schedule_of_program(instrs, &marks, 0, (0.0, 0.0), &rom, &mask, true)
                        .unwrap_or_else(|e| panic!("point {i} L2: {e}"));
                    {
                        let n = crate::lfm::designb_host::last_notes();
                        let r0: Vec<&String> =
                            n.iter().filter(|t| t.starts_with("shift r0")).collect();
                        println!(
                            "LEAFROM POINT {i} s{si:.3} rounds{:?} t{ti:.3} ov{ov:?}: L2 {r0:?}",
                            r
                        );
                    }
                    keep_notes();
                    let rounds2 = child.artifacts.rounds;
                    let bound2 = ChainKind::after(&child.artifacts);
                    let nat2 = {
                        let _g = tf::set_canon(vec![p1.clone()]);
                        build_level_shape(&rows2, rounds2, (stop, 2), last, bound2)
                            .unwrap_or_else(|e| panic!("point {i} L2 shape: {e}"))
                    };
                    // The L2 natural layout's L3 leg too (the natural arm's upper chain).
                    if level_more(stop, 2, &nat2) {
                        let l3 = {
                            let _g = tf::set_canon(vec![p1.clone()]);
                            leg(&child_of_build(&plan, &nat2, 2), 3)
                        };
                        legs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let (instrs, marks) = l3.prog.expect("kept");
                        schedule_of_program(instrs, &marks, 0, (0.0, 0.0), &rom, &mask, true)
                            .unwrap_or_else(|e| panic!("point {i} L3 natural: {e}"));
                        keep_notes();
                    }
                    for c in &l2cands {
                        let (p2, _, _, _) = canon_plan(2, &rows2, &nat2, &refs[&2], &spec, c);
                        let _g = tf::set_canon(vec![p1.clone(), p2]);
                        let b2 = build_level_shape(&rows2, rounds2, (stop, 2), last, bound2)
                            .unwrap_or_else(|e| panic!("point {i} L2 canon: {e}"));
                        if !level_more(stop, 2, &b2) {
                            continue;
                        }
                        let l3 = leg(&child_of_build(&plan, &b2, 2), 3);
                        legs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let (instrs, marks) = l3.prog.expect("kept");
                        schedule_of_program(instrs, &marks, 0, (0.0, 0.0), &rom, &mask, true)
                            .unwrap_or_else(|e| panic!("point {i} L3: {e}"));
                        keep_notes();
                    }
                }
                KEEP_LEGS.with(|x| x.set(false));
            });
        }
    });
    if let (Ok(path), None) = (std::env::var("LEAFROM_ROM_OUT"), &rom_in) {
        let r = rom.lock().unwrap();
        let (_, order) = crate::lfm::designb_host::tests::rom_digest(&r);
        crate::lfm::designb_host::tests::save_rom(&path, &r, &order);
        println!("LEAFROM grid ROM written to {path}: {} bodies", order.len());
    }
    // Every BLAKE3 block a leg compresses (its length and flags are the row's immediates): chains
    // of every length to three blocks, with and without the reversed digest, under the leg builder.
    // Under a BLAKE2b hash the same for its transcript squeeze (`blake2b_bytes`, the node-width
    // output, 128-byte blocks: lengths to three blocks).
    if b2 && std::env::var("ROM_B3").map_or(true, |v| v != "0") {
        // `ROM_B2_MAX` / `ROM_B2_STEP`: the lengths swept (default every length to three blocks).
        let max: usize = std::env::var("ROM_B2_MAX").map_or(384, |v| v.parse().expect("max"));
        let step: usize = std::env::var("ROM_B2_STEP").map_or(1, |v| v.parse().expect("step"));
        let t_b2 = std::time::Instant::now();
        let lens: Vec<usize> = (1..=max).filter(|l| *l <= 384 || l % step == 0).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&len) = lens.get(i / 2) else {
                            break;
                        };
                        let rev = i % 2 == 1;
                        let (instrs, marks, _) =
                            marked(|| -> Result<Vec<crate::lfm::instr::Instr>, String> {
                                let mut b = crate::lfm::wlfm_leg::wlfm_leg_builder();
                                let n = crate::lfm::keccak_host::num_stream_halves(len) as u32;
                                let arena = b.declare_arena(n);
                                let stream: Vec<_> =
                                    (0..n).map(|i| b.hint_felt(arena, i)).collect();
                                let _ = crate::lfm::edsl::blake2b_bytes(
                                    &mut b,
                                    crate::lfm::edsl::B2_OUTLEN,
                                    &stream,
                                    len,
                                    rev,
                                );
                                Ok(b.finish().instrs)
                            });
                        schedule_of_program(instrs, &marks, 0, (0.0, 0.0), &rom, &mask, true)
                            .unwrap_or_else(|e| panic!("BLAKE2b len {len}: {e}"));
                    }
                });
            }
        });
        println!(
            "LEAFROM BLAKE2b sweep: lengths to {max} (step {step} past 384) in {:.1}s",
            t_b2.elapsed().as_secs_f64()
        );
    }
    if !b2 && std::env::var("ROM_B3").map_or(true, |v| v != "0") {
        for len in 1..=192usize {
            for rev in [false, true] {
                let (instrs, marks, _) =
                    marked(|| -> Result<Vec<crate::lfm::instr::Instr>, String> {
                        let mut b = crate::lfm::wlfm_leg::wlfm_leg_builder();
                        let n = crate::lfm::keccak_host::num_stream_halves(len) as u32;
                        let arena = b.declare_arena(n);
                        let stream: Vec<_> = (0..n).map(|i| b.hint_felt(arena, i)).collect();
                        if rev {
                            let _ = crate::lfm::edsl::blake3_256_with_rev(&mut b, &stream, len);
                        } else {
                            let _ = crate::lfm::edsl::blake3_256(&mut b, &stream, len);
                        }
                        Ok(b.finish().instrs)
                    });
                schedule_of_program(instrs, &marks, 0, (0.0, 0.0), &rom, &mask, true)
                    .unwrap_or_else(|e| panic!("BLAKE3 len {len}: {e}"));
            }
        }
    }
    {
        let notes = grid_notes.lock().unwrap();
        let shifts: Vec<&String> = notes.iter().filter(|t| t.starts_with("shift r")).collect();
        let weights: Vec<&String> = notes.iter().filter(|t| t.starts_with("shiftw")).collect();
        let wide: Vec<&String> = notes
            .iter()
            .filter(|t| t.starts_with("term") && (t.contains("vars21") || t.contains("vars22")))
            .collect();
        println!(
            "LEAFROM grid notes: {} shift claims shapes {:?} | {} shift weight shapes {:?} | terms at 2^21-22: {:?}",
            shifts.len(),
            shifts,
            weights.len(),
            weights,
            wide
        );
    }
    let held: std::collections::HashSet<u128> = rom
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, b)| b.is_some())
        .map(|(h, _)| *h)
        .collect();
    {
        let r = rom.lock().unwrap();
        let bodies: Vec<_> = r.values().flatten().collect();
        println!(
            "LEAFROM release ROM: {} legs in {:.1}s, {} leaf bodies, {} instrs, {} cells ({:.1} MB at 12 B a cell)",
            legs.load(std::sync::atomic::Ordering::Relaxed),
            t0.elapsed().as_secs_f64(),
            bodies.len(),
            bodies.iter().map(|b| b.n_instrs as u64).sum::<u64>(),
            bodies.iter().map(|b| b.cells() as u64).sum::<u64>(),
            bodies.iter().map(|b| b.cells() as f64).sum::<f64>() * 12.0 / 1e6
        );
        // The release leaf ROM's digest (the L1 ROM's rule: bodies by position under their ids,
        // the tier rule, the release constants) and, with `LEAFROM_OUT`, its DBROM002 file.
        let held_rom: HashMap<u128, Option<std::sync::Arc<crate::lfm::designb_host::Body>>> = r
            .iter()
            .filter(|(_, b)| b.is_some())
            .map(|(h, b)| (*h, b.clone()))
            .collect();
        let (dig, order) = crate::lfm::designb_host::tests::rom_digest(&held_rom);
        println!(
            "LEAFROM release ROM digest {}",
            dig.iter().map(|x| format!("{x:02x}")).collect::<String>()
        );
        if let Ok(path) = std::env::var("LEAFROM_OUT") {
            crate::lfm::designb_host::tests::save_rom(&path, &held_rom, &order);
            println!("LEAFROM release ROM written to {path}");
        }
    }
    // Blocks against the release ROM: `LEAFROM_BLOCK_WORKERS` at once, each block scheduled against
    // its own copy of the release ROM (a leaf body not in it is a miss).
    let files = std::env::var("CANON_FILES").unwrap_or_default();
    let files: Vec<&str> = files.split(',').filter(|s| !s.is_empty()).collect();
    // `LEAFROM_ARM=natural`: schedule the natural chain's legs (today's layout at every level)
    // against the tier-grid ROM, in place of the canonical chain's (not built then).
    let natural_arm = std::env::var("LEAFROM_ARM").is_ok_and(|v| v == "natural");
    let block_workers: usize = std::env::var("LEAFROM_BLOCK_WORKERS")
        .ok()
        .map_or(1, |v| v.parse().expect("workers"));
    let release: HashMap<u128, Option<std::sync::Arc<crate::lfm::designb_host::Body>>> =
        rom.lock().unwrap().clone();
    let next_block = std::sync::atomic::AtomicUsize::new(0);
    type Tally = (usize, usize, BTreeMap<&'static str, (usize, u64)>);
    let tally: Mutex<Tally> = Mutex::new((0, 0, BTreeMap::new()));
    std::thread::scope(|sc| {
        for _ in 0..block_workers {
            sc.spawn(|| loop {
                let i = next_block.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(spec_file) = files.get(i) else {
                    break;
                };
                let (name, path) = spec_file.split_once('=').expect("name=path");
                let plan_b = plan_of(path);
                let rows_b = ProgramRows::of(&plan_b.closed_block_program().expect("level 1"));
                KEEP_LEGS.with(|x| x.set(natural_arm));
                let nat = chain(name, "natural", &plan_b, &rows_b, None, None, 3);
                KEEP_LEGS.with(|x| x.set(false));
                let mut arm = if natural_arm {
                    nat
                } else {
                    let mut refs_b = refs.clone();
                    KEEP_LEGS.with(|x| x.set(true));
                    let can = chain(
                        name,
                        "canon",
                        &plan_b,
                        &rows_b,
                        Some((&spec, &mut refs_b)),
                        Some(&nat),
                        3,
                    );
                    KEEP_LEGS.with(|x| x.set(false));
                    can
                };
                let rom_b: Rom = Mutex::new(release.clone());
                let mut line = Vec::new();
                let mut block_missed = 0usize;
                let mut by_block: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
                for (&level, l) in arm.legs.iter_mut() {
                    let (instrs, marks) = l.prog.take().expect("kept leg");
                    let n_instrs = instrs.len();
                    let d =
                        schedule_of_program(instrs, &marks, 0, (0.0, 0.0), &rom_b, &mask, true)
                            .unwrap_or_else(|e| panic!("{name} L{level}: {e}"));
                    {
                        let n = crate::lfm::designb_host::last_notes();
                        let sh: Vec<&String> =
                            n.iter().filter(|t| t.starts_with("shift r0")).collect();
                        println!("LEAFROM SHAPES {name} L{level}: {sh:?}");
                    }
                    if !d.new_detail.is_empty() {
                        println!(
                            "LEAFROM NEW {name} L{level}: {}",
                            d.new_detail.join(" | ")
                        );
                        // The release bodies of a missed table term's label and size (+-10 %).
                        let r = rom_b.lock().unwrap();
                        for nb in &d.new_ids {
                            let Some(Some(b)) = r.get(nb) else { continue };
                            if !b.label.starts_with("emit_table_term") {
                                continue;
                            }
                            let near: Vec<String> = release
                                .values()
                                .flatten()
                                .filter(|x| {
                                    x.label == b.label
                                        && x.n_instrs * 10 >= b.n_instrs * 9
                                        && x.n_instrs * 10 <= b.n_instrs * 11
                                })
                                .map(|x| x.describe())
                                .collect();
                            println!(
                                "LEAFROM TERMNEAR {name} L{level}: missed {} | release {near:?}",
                                b.describe()
                            );
                        }
                    }
                    let r = rom_b.lock().unwrap();
                    let mut by: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
                    let mut new = 0usize;
                    for (h, b) in r.iter() {
                        if let (Some(b), false) = (b, held.contains(h)) {
                            new += 1;
                            let e = by.entry(b.label).or_default();
                            e.0 += 1;
                            e.1 += b.n_instrs as u64;
                        }
                    }
                    drop(r);
                    // The ROM copy keeps the block's earlier levels: the counts are cumulative.
                    by_block = by.clone();
                    block_missed = new;
                    line.push(format!("L{level} ({n_instrs} instrs) missed so far {new} {by:?}"));
                }
                let mut t = tally.lock().unwrap();
                t.0 += 1;
                t.1 += usize::from(block_missed == 0);
                for (k, v) in &by_block {
                    let a = t.2.entry(k).or_default();
                    a.0 += v.0;
                    a.1 += v.1;
                }
                println!(
                    "LEAFROM {name} arm {} levels {} cands {:?}: {}",
                    if natural_arm { "natural" } else { "canon" },
                    arm.shapes.len(),
                    arm.cands,
                    line.join(" | ")
                );
            });
        }
    });
    let (total, clean, by_all) = tally.into_inner().unwrap();
    println!(
        "LEAFROM SUMMARY blocks {total}, with no missed leaf body {clean}; missed by label over all {by_all:?}"
    );
}
