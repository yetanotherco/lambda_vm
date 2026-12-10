//! PoC closed ranges on the block prover (`crate::closedr`, branch
//! `zf/poc-closedr-sound` piece 3): a run cut in two at a window boundary,
//! each range a standard block proof under its own header, verified as a
//! pair. Box tests (they prove).

use crate::block_whir::{self, BlockFormat, BlockOptions, BlockWhirProof, Deviations};
use crate::closedr::{self, PairRefusal, RangeHeader};
use crate::tables::MaxRowsConfig;
use crate::tables::register::{self, inrow};
use crate::tables::trace_builder::{Traces, WindowedTraceBuilder};
use executor::elf::Elf;
use executor::vm::logs::Log;
use stark::proof::options::ProofOptions;

/// One run to cut: its program, input and logs, and how it is built.
pub(crate) struct Run {
    pub elf: Vec<u8>,
    pub program: Elf,
    pub private: Vec<u8>,
    pub logs: Vec<Log>,
    pub max_rows: MaxRowsConfig,
    pub window: usize,
    pub format: BlockFormat,
    pub options: BlockOptions,
    pub opts: ProofOptions,
}

/// The two ranges proved, with their headers.
pub(crate) struct Pair {
    pub proofs: [BlockWhirProof; 2],
    pub headers: [RangeHeader; 2],
    /// Seconds: each range's build, its phase A end (its commit end: when its
    /// openings may start), its whole prove.
    pub stamps: [RangeTimes; 2],
}

/// What a test makes the pair's prover do wrong (default honest).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Faults {
    /// Range 1 starts one word of an EDGE page (one it never touches) at
    /// another value, its own EDGE table and PAGE_W consistent with it.
    pub edge_word: bool,
    /// One DECODE lookup of range 0 counted in range 1's DECODE instead.
    pub moved_lookup: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RangeTimes {
    pub build: f64,
    pub phase_a: f64,
    pub prove: f64,
}

impl Run {
    pub fn asm(name: &str) -> Self {
        let elf = crate::test_utils::asm_elf_bytes(name);
        let program = Elf::load(&elf).expect("the ELF loads");
        let logs = executor::vm::execution::Executor::new(&program, vec![])
            .expect("the executor")
            .run()
            .expect("the run")
            .logs;
        Self {
            elf,
            program,
            private: Vec::new(),
            logs,
            max_rows: MaxRowsConfig::small(),
            window: 1 << 3,
            format: BlockFormat::production().with_page_run(0),
            options: super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9),
            opts: ProofOptions::default_test_options(),
        }
    }

    /// The middle cut: a multiple of the CPU table height, so range 0's
    /// CPU tables hold no padding row.
    pub fn middle_cut(&self) -> usize {
        let rows = self.max_rows.cpu;
        let cut = (self.logs.len() / 2) / rows * rows;
        assert!(cut > 0 && cut < self.logs.len(), "a run long enough to cut");
        cut
    }

    fn builder<'a>(&'a self, b: WindowedTraceBuilder<'a>) -> WindowedTraceBuilder<'a> {
        b.keccak_rnd_form(self.format.keccak_rnd)
            .ecdas_form(self.format.ecdas)
            .page_run_log2(self.format.page_run_log2)
            .expect("the builder")
    }

    /// `logs` walked a window at a time, the last window kept for the finish.
    fn walk<'l>(
        &self,
        builder: &mut WindowedTraceBuilder<'_>,
        logs: &'l [Log],
    ) -> (Vec<crate::tables::trace_builder::StreamedChunk>, &'l [Log]) {
        let body = logs.len() - 1;
        let cut = body - body % self.window;
        let mut chunks = Vec::new();
        for w in logs[..cut].chunks(self.window) {
            chunks.extend(builder.push(w).expect("a window"));
        }
        (chunks, &logs[cut..])
    }

    /// Range 0's traces, the cut image and the exit file.
    pub fn build_range0(
        &self,
        cut: usize,
    ) -> (Traces, crate::paged_mem::PagedMem<u8>, Vec<u32>) {
        let mut builder = self.builder(
            WindowedTraceBuilder::new(&self.program, &self.private, &self.max_rows)
                .expect("the builder"),
        );
        let (chunks, last) = self.walk(&mut builder, &self.logs[..cut]);
        let (mut traces, image, exit) = builder.finish_at_cut(last).expect("range 0's finish");
        traces.insert_streamed(chunks).expect("placeholders");
        (traces, image, exit)
    }

    /// Range 1's traces from the cut image and entry file.
    pub fn build_range1(
        &self,
        cut: usize,
        image: crate::paged_mem::PagedMem<u8>,
        entry: Vec<u32>,
    ) -> Traces {
        let mut builder = self.builder(
            WindowedTraceBuilder::new_from_cut(
                &self.program,
                &self.private,
                &self.max_rows,
                image,
                entry,
            )
            .expect("the builder"),
        );
        let (chunks, last) = self.walk(&mut builder, &self.logs[cut..]);
        let mut traces = builder.finish(last).expect("range 1's finish");
        traces.insert_streamed(chunks).expect("placeholders");
        traces
    }

    /// `traces` proved under `header`.
    pub fn prove_range(
        &self,
        traces: &mut Traces,
        header: &RangeHeader,
        deviations: &Deviations,
    ) -> Result<(BlockWhirProof, block_whir::BlockStamps), crate::Error> {
        set_register_files(traces, &header.entry, &header.exit);
        closedr::set(Some(header.clone()));
        let mut stamps = block_whir::BlockStamps::default();
        let proof = block_whir::prove_traces(
            &self.program,
            &self.elf,
            traces,
            &self.opts,
            &self.format,
            &self.options,
            deviations,
            true,
            &|_, _| {},
            &mut stamps,
        );
        closedr::set(None);
        proof.map(|p| (p, stamps))
    }

    /// The honest pair at `cut`.
    pub fn prove_pair(&self, cut: usize) -> Pair {
        self.prove_pair_with(cut, Faults::default())
    }

    /// The pair at `cut` under `faults`.
    pub fn prove_pair_with(&self, cut: usize, faults: Faults) -> Pair {
        let t = std::time::Instant::now();
        let (mut traces0, mut image, exit0) = self.build_range0(cut);
        let entry0 = register::register_init_from_entry_point(self.program.entry_point);
        let edge_pages: Vec<u64> = traces0.page_configs.iter().map(|c| c.page_base).collect();
        let committed0 = traces0.public_output_bytes.len() as u32;
        let header0 = RangeHeader {
            id: 0,
            entry: entry0,
            exit: exit0.clone(),
            halts: false,
            commit_start: 0,
            edge_pages: edge_pages.clone(),
        };
        traces0.edges = edge_traces(&image, &edge_pages);
        let moved_row = faults.moved_lookup.then(|| moved_row(&traces0));
        if faults.moved_lookup {
            move_decode_lookup(&mut traces0, 1);
        }
        if std::env::var_os("CLOSEDR_NETS").is_some() {
            print_nets(&self.program, &mut traces0, &header0, "range 0");
        }
        let build0 = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let (proof0, s0) = self
            .prove_range(&mut traces0, &header0, &Deviations::default())
            .expect("range 0 proves");
        let prove0 = t.elapsed().as_secs_f64();
        drop(traces0);
        let t = std::time::Instant::now();
        if faults.edge_word {
            // The last word of the first EDGE page: one range 1 never touches.
            let address = edge_pages[0] + (crate::tables::page_w::ROWS as u64 - 1) * 8;
            let byte = image.get(address);
            image.set(address, byte ^ 0x5a);
        }
        let header1 = |exit: Vec<u32>| RangeHeader {
            id: 1,
            entry: exit0.clone(),
            exit,
            halts: true,
            commit_start: committed0,
            edge_pages: edge_pages.clone(),
        };
        // Range 1 takes every page of range 0 (its memory is the cut image).
        closedr::set(Some(header1(Vec::new())));
        let edges1 = edge_traces(&image, &edge_pages);
        let mut traces1 = self.build_range1(cut, image, exit0.clone());
        closedr::set(None);
        traces1.edges = edges1;
        if let Some(row) = moved_row.flatten() {
            let t = &mut traces1.decode;
            let mu = crate::tables::decode::cols::MU;
            let v = *t.get_main(row, mu) + crate::tables::types::FE::one();
            t.main_table.set(row, mu, v);
        }
        let total = committed0 + traces1.public_output_bytes.len() as u32;
        let header1 = header1(register::halted_fini(total));
        if std::env::var_os("CLOSEDR_NETS").is_some() {
            print_nets(&self.program, &mut traces1, &header1, "range 1");
        }
        let build1 = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let (proof1, s1) = self
            .prove_range(&mut traces1, &header1, &Deviations::default())
            .expect("range 1 proves");
        let prove1 = t.elapsed().as_secs_f64();
        Pair {
            proofs: [proof0, proof1],
            headers: [header0, header1],
            stamps: [
                RangeTimes {
                    build: build0,
                    phase_a: s0.phase_a,
                    prove: prove0,
                },
                RangeTimes {
                    build: build1,
                    phase_a: s1.phase_a,
                    prove: prove1,
                },
            ],
        }
    }

    pub fn verify_pair(&self, pair: &Pair, headers: [&RangeHeader; 2]) -> Result<(), PairRefusal> {
        closedr::verify_pair(
            [&pair.proofs[0], &pair.proofs[1]],
            headers,
            &self.elf,
            &self.opts,
            &self.format,
        )
    }
}

/// The EDGE tables' traces: each EDGE page's words in `image`.
fn edge_traces(image: &crate::paged_mem::PagedMem<u8>, pages: &[u64]) -> Vec<Traces_Table> {
    pages
        .iter()
        .map(|&base| {
            crate::tables::page_w::edge::generate_trace(
                |address| {
                    (0..8).fold(0u64, |w, k| w | u64::from(image.get(address + k)) << (8 * k))
                },
                base,
            )
        })
        .collect()
}

type Traces_Table = stark::trace::TraceTable<
    crate::tables::types::GoldilocksField,
    crate::tables::types::GoldilocksExtension,
>;

/// The first DECODE row with a nonzero count, taken one lower in `traces`
/// (`by`): the lookup [`Faults::moved_lookup`] moves.
fn move_decode_lookup(traces: &mut Traces, by: u64) {
    let row = moved_row(traces).expect("a DECODE row with a count");
    let t = &mut traces.decode;
    let mu = crate::tables::decode::cols::MU;
    let v = *t.get_main(row, mu) - crate::tables::types::FE::from(by);
    t.main_table.set(row, mu, v);
}

/// The DECODE row [`move_decode_lookup`] moves (the first with a count).
fn moved_row(traces: &Traces) -> Option<usize> {
    let t = &traces.decode;
    let mu = crate::tables::decode::cols::MU;
    (0..t.num_rows()).find(|&r| *t.get_main(r, mu) != crate::tables::types::FE::zero())
}

/// REGISTER's preprocessed columns set to the header's files.
fn set_register_files(traces: &mut Traces, init: &[u32], fini: &[u32]) {
    let columns = inrow::preprocessed_columns(init, fini);
    let table = &mut traces.register;
    assert!(table.narrow_main().is_none(), "REGISTER wide");
    for (c, column) in columns.iter().enumerate() {
        for (row, value) in column.iter().enumerate() {
            table.main_table.set(row, c, *value);
        }
    }
}

/// Every bus's tuples left over on `traces` under `header` (the block's AIRs
/// as the header makes them), printed: a debugging aid.
pub(crate) fn print_nets(program: &Elf, traces: &mut Traces, header: &RangeHeader, label: &str) {
    use crate::tables::types::FE;
    use stark::lookup::{LinearTerm, Multiplicity};
    use std::collections::HashMap;
    set_register_files(traces, &header.entry, &header.exit);
    closedr::set(Some(header.clone()));
    let opts = ProofOptions::default_test_options();
    let airs = crate::test_utils::word_trace_airs(program, &opts, traces);
    let mut net: HashMap<(u64, Vec<u64>), (FE, String)> = HashMap::new();
    for (air, trace, _) in airs.air_trace_pairs(traces) {
        for row in 0..trace.num_rows() {
            let g = |c: usize| *trace.get_main(row, c);
            for bi in air.bus_interactions() {
                let m = match &bi.multiplicity {
                    Multiplicity::One => FE::one(),
                    Multiplicity::Column(c) => g(*c),
                    Multiplicity::Sum(a, b) => g(*a) + g(*b),
                    Multiplicity::Negated(c) => FE::one() - g(*c),
                    Multiplicity::Diff(a, b) => g(*a) - g(*b),
                    Multiplicity::Sum3(a, b, c) => g(*a) + g(*b) + g(*c),
                    Multiplicity::Linear(ts) => ts.iter().fold(FE::zero(), |acc, t| match *t {
                        LinearTerm::Column { coefficient, column } => {
                            acc + g(column) * FE::from(coefficient)
                        }
                        LinearTerm::ColumnUnsigned { coefficient, column } => {
                            acc + g(column) * FE::from(coefficient)
                        }
                        LinearTerm::Constant(v) => acc + FE::from(v),
                    }),
                };
                if m == FE::zero() {
                    continue;
                }
                let tuple: Vec<u64> = bi
                    .values
                    .iter()
                    .flat_map(|v| v.combine_from(g))
                    .map(|x: FE| x.canonical_u64())
                    .collect();
                let e = net
                    .entry((bi.bus_id, tuple))
                    .or_insert((FE::zero(), String::new()));
                e.0 = if bi.is_sender { e.0 + m } else { e.0 - m };
                let family = air.name().split('[').next().unwrap_or("");
                if !e.1.contains(family) {
                    e.1.push_str(family);
                    e.1.push(' ');
                }
            }
        }
    }
    closedr::set(None);
    let mut left: Vec<_> = net.into_iter().filter(|(_, (v, _))| *v != FE::zero()).collect();
    left.sort_by(|a, b| a.0.cmp(&b.0));
    eprintln!("CLOSEDR NETS {label}: {} tuples left over", left.len());
    for ((bus, tuple), (v, tables)) in left.iter().take(40) {
        let v = v.canonical_u64();
        let signed = if v > u64::MAX / 2 {
            -((FE::zero() - FE::from(v)).canonical_u64() as i128)
        } else {
            v as i128
        };
        eprintln!("CLOSEDR NETS {label}: bus {bus} {tuple:?} net {signed:+} ({tables})");
    }
}

fn lock() -> std::sync::MutexGuard<'static, ()> {
    closedr::SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// ★ A small program cut in two proves and verifies as a pair; the
/// header checks refuse a changed register, a different cut PC, a wrong
/// commit start and a missing EDGE page.
#[test]
fn closedr_small_program_two_ranges() {
    let _guard = lock();
    let run = Run::asm("closedr_two_ranges");
    let cut = run.middle_cut();
    eprintln!("CLOSEDR small: {} cycles, cut at {cut}", run.logs.len());
    let pair = run.prove_pair(cut);
    let [h0, h1] = &pair.headers;
    eprintln!(
        "CLOSEDR small: range 0 output {:?}, range 1 output {:?}, edge pages {}",
        pair.proofs[0].public_output,
        pair.proofs[1].public_output,
        h1.edge_pages.len()
    );
    assert!(!pair.proofs[0].public_output.is_empty() && !pair.proofs[1].public_output.is_empty());
    assert_eq!(run.verify_pair(&pair, [h0, h1]), Ok(()), "the honest pair");

    // Condition 3: one register of range 1's entry changed.
    let mut bad = h1.clone();
    bad.entry[2 * 5] ^= 1; // x5 low word
    assert_eq!(
        run.verify_pair(&pair, [h0, &bad]),
        Err(PairRefusal::Header("range 1's entry is not range 0's exit"))
    );
    // ... and both headers changed alike: range 0's own proof refuses its
    // exit file.
    let mut bad0 = h0.clone();
    bad0.exit[2 * 5] ^= 1;
    let r = run.verify_pair(&pair, [&bad0, &bad]);
    assert!(matches!(r, Err(PairRefusal::Range(0, _))), "{r:?}");
    // Condition 4: range 1 starts at another PC (both headers agree).
    let mut bad0 = h0.clone();
    let mut bad1 = h1.clone();
    bad0.exit[register::PC_LO_INDEX] += 4;
    bad1.entry[register::PC_LO_INDEX] += 4;
    let r = run.verify_pair(&pair, [&bad0, &bad1]);
    assert!(matches!(r, Err(PairRefusal::Range(0, _))), "{r:?}");
    // Commit start.
    let mut bad = h1.clone();
    bad.commit_start += 1;
    assert!(run.verify_pair(&pair, [h0, &bad]).is_err());
    // Condition 1: an EDGE page left out.
    let mut bad = h1.clone();
    bad.edge_pages.pop();
    assert_eq!(
        run.verify_pair(&pair, [h0, &bad]),
        Err(PairRefusal::Header("the EDGE pages are not range 0's pages"))
    );
    // A page handed off twice: an EDGE page listed twice in both headers.
    let (mut bad0, mut bad1) = (h0.clone(), h1.clone());
    for h in [&mut bad0, &mut bad1] {
        let p = h.edge_pages[0];
        h.edge_pages.insert(0, p);
    }
    assert_eq!(
        run.verify_pair(&pair, [&bad0, &bad1]),
        Err(PairRefusal::Header("the EDGE pages are not range 0's pages"))
    );
    // Each proof under the other range's header (its transcript, its files).
    let swapped = closedr::verify_pair(
        [&pair.proofs[1], &pair.proofs[0]],
        [h0, h1],
        &run.elf,
        &run.opts,
        &run.format,
    );
    assert!(swapped.is_err(), "{swapped:?}");
    eprintln!("CLOSEDR small: header probes refused; swapped proofs: {swapped:?}");
}

/// ★ The hand-over is bound: range 1 starting one EDGE word at another value
/// (each range consistent by itself) is refused by the EDGE root check, and
/// accepted when that check is off (the check is load-bearing).
#[test]
fn closedr_small_edge_word_changed() {
    let _guard = lock();
    let run = Run::asm("closedr_two_ranges");
    let cut = run.middle_cut();
    let pair = run.prove_pair_with(cut, Faults { edge_word: true, ..Faults::default() });
    let [h0, h1] = &pair.headers;
    let verdict = run.verify_pair(&pair, [h0, h1]);
    eprintln!("CLOSEDR edge word changed: {verdict:?}");
    assert_eq!(
        verdict,
        Err(PairRefusal::Header("the two ranges' EDGE commitments differ"))
    );
    closedr::SKIP_EDGE_ROOTS.store(true, std::sync::atomic::Ordering::SeqCst);
    let mutant = run.verify_pair(&pair, [h0, h1]);
    closedr::SKIP_EDGE_ROOTS.store(false, std::sync::atomic::Ordering::SeqCst);
    eprintln!("CLOSEDR edge word changed, root check off: {mutant:?}");
    assert_eq!(mutant, Ok(()), "the root check is what refuses it");
}

/// ★ A lookup moved across ranges (one DECODE count of range 0 counted in
/// range 1's DECODE): both ranges' own balances refuse.
#[test]
fn closedr_small_lookup_moved() {
    let _guard = lock();
    let run = Run::asm("closedr_two_ranges");
    let cut = run.middle_cut();
    let pair = run.prove_pair_with(cut, Faults { moved_lookup: true, ..Faults::default() });
    let [h0, h1] = &pair.headers;
    let verdict = run.verify_pair(&pair, [h0, h1]);
    eprintln!("CLOSEDR lookup moved: {verdict:?}");
    assert!(matches!(verdict, Err(PairRefusal::Range(0, _))), "{verdict:?}");
    // Range 1 alone refuses too.
    closedr::set(Some(h1.clone()));
    let one = block_whir::verify_block_whir_traced(
        &pair.proofs[1],
        &run.elf,
        &run.opts,
        &run.format,
        stark::multilinear_table::batched::VerifierChecks::ALL,
    );
    closedr::set(None);
    eprintln!("CLOSEDR lookup moved, range 1 alone: {one:?}");
    assert!(!matches!(one, Ok(Ok(()))));
}
