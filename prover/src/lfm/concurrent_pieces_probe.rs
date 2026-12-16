//! Kill gate for concurrent in-order level-1 pieces (design D-CONCURRENT-PIECES-lane122): can
//! independent pieces' in-order waves run on their own threads fast enough to pay for a per-piece
//! scratch merge? A synthetic program of `K` independent runs (each hashes its own arena piece,
//! as a base group's verification hashes its own openings) is executed two ways:
//! - serial: one in-order streamed execution, its `K` pieces landed one after another (today);
//! - concurrent proxy: `K` executions of a one-run program, one a thread, each landing its piece at
//!   once (each thread in program order over its own machine, as a per-piece scratch would run),
//!   plus the merge's cost: each piece's written words and record rows copied once.
//! PASS: serial / (concurrent + merge) >= 2.0 with K = 4. Harness inputs `ZF_CP_BYTES` (each
//! run's message bytes) and `ZF_CP_RUNS` (K); not prover settings.

use super::builder::LfmBuilder;
use super::compiler::LfmProgram;
use super::edsl::{WrapHash, wrap_hash_bytes};
use super::executor::{ArenaPiece, StreamedExecution};
use super::word::LfmWord;
use std::time::Instant;

/// A program of `runs` independent runs over one arena, each hashing its own `len` bytes.
fn program(runs: u32, len: usize) -> (LfmProgram, u32) {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let halves = super::keccak_host::num_stream_halves(len) as u32;
    let arena = b.declare_arena(runs * halves);
    for run in 0..runs {
        let stream: Vec<_> = (0..halves)
            .map(|i| b.hint_felt(arena, run * halves + i))
            .collect();
        let digest = wrap_hash_bytes(&mut b, &stream, len);
        b.public(digest[0]);
        b.public(digest[1]);
    }
    (super::compiler::compile(b.finish()), halves)
}

fn words(runs: u32, len: usize) -> Vec<LfmWord> {
    (0..runs)
        .flat_map(|seed| {
            let msg: Vec<u8> = (0..len)
                .map(|i| (37 * i as u32 + 11 + 13 * seed) as u8)
                .collect();
            super::keccak_host::pack_stream(&msg)
                .into_iter()
                .map(super::word::base_word)
        })
        .collect()
}

fn pieces(runs: u32, halves: u32) -> Vec<ArenaPiece> {
    (0..runs)
        .map(|k| ArenaPiece {
            arena: 0,
            start: k * halves,
            len: halves,
            group: k as usize,
        })
        .collect()
}

#[test]
#[ignore = "kill gate probe: run alone, laptop and box"]
fn concurrent_in_order_pieces_kill_gate() {
    let len: usize = std::env::var("ZF_CP_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1 << 20);
    let runs: u32 = std::env::var("ZF_CP_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let t = Instant::now();
    let (whole, halves) = program(runs, len);
    let (one, _) = program(1, len);
    let arena = words(runs, len);
    let built = t.elapsed().as_secs_f64();
    let instrs_per_run = one.instrs.len();
    let addrs_per_run = one.num_addrs as usize;
    let mut trials: Vec<(f64, f64, f64)> = Vec::new();
    for trial in 0..3 {
        // Serial: today's in-order waves, one piece after another.
        let ps = pieces(runs, halves);
        let mut ex =
            StreamedExecution::new_pieced_in_order(&whole, ps.clone(), false, true, true, true)
                .expect("starts");
        let t = Instant::now();
        for p in &ps {
            let w = &arena[p.start as usize..(p.start + p.len) as usize];
            ex.land_piece(p.group, w).expect("lands");
        }
        let serial = t.elapsed().as_secs_f64();
        ex.finish().expect("finishes");
        // Concurrent proxy: one execution a piece, each on its own thread, landing at once.
        let one_pieces = pieces(1, halves);
        let mut exs: Vec<StreamedExecution<'_, '_>> = (0..runs)
            .map(|_| {
                StreamedExecution::new_pieced_in_order(
                    &one,
                    one_pieces.clone(),
                    false,
                    true,
                    true,
                    true,
                )
                .expect("starts")
            })
            .collect();
        let barrier = std::sync::Barrier::new(runs as usize + 1);
        let (concurrent, _) = std::thread::scope(|scope| {
            let handles: Vec<_> = exs
                .iter_mut()
                .enumerate()
                .map(|(k, ex)| {
                    let barrier = &barrier;
                    let w = &arena[k * halves as usize..(k + 1) * halves as usize];
                    scope.spawn(move || {
                        barrier.wait();
                        ex.land_piece(0, w).expect("lands");
                    })
                })
                .collect();
            barrier.wait();
            let t = Instant::now();
            for h in handles {
                h.join().expect("joins");
            }
            (t.elapsed().as_secs_f64(), ())
        });
        for ex in exs {
            ex.finish().expect("finishes");
        }
        // The merge: each piece's written words and its record rows (about one 32-byte word an
        // address and one row an instruction) copied once, serially (an upper bound).
        let src: Vec<LfmWord> = vec![[crate::tables::types::FE::from(3u64); 4]; addrs_per_run + instrs_per_run];
        let mut dst: Vec<LfmWord> = vec![[crate::tables::types::FE::from(0u64); 4]; src.len()];
        let t = Instant::now();
        for _ in 0..runs {
            dst.copy_from_slice(&src);
            std::hint::black_box(&dst);
        }
        let merge = t.elapsed().as_secs_f64();
        println!(
            "CP TRIAL {trial}: runs {runs} bytes {len} instrs/run {instrs_per_run} addrs/run {addrs_per_run} | serial {serial:.4} s | concurrent {concurrent:.4} s | merge {merge:.4} s | speedup {:.2}",
            serial / (concurrent + merge)
        );
        trials.push((serial, concurrent, merge));
    }
    // The median trial by speedup.
    trials.sort_by(|a, b| (a.0 / (a.1 + a.2)).total_cmp(&(b.0 / (b.1 + b.2))));
    let mid = trials[trials.len() / 2];
    let speedup = mid.0 / (mid.1 + mid.2);
    println!(
        "CP GATE: build {built:.2} s | median serial {:.4} concurrent {:.4} merge {:.4} | speedup {speedup:.2} | {}",
        mid.0,
        mid.1,
        mid.2,
        if speedup >= 2.0 { "PASS" } else { "KILL" }
    );
}
