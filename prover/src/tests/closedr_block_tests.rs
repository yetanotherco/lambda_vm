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
    /// The run's committed bytes, from the executor: the output a pair of
    /// this run must show.
    pub output: Vec<u8>,
    pub max_rows: MaxRowsConfig,
    pub window: usize,
    pub format: BlockFormat,
    pub options: BlockOptions,
    pub opts: ProofOptions,
    /// The block's chunked tables cut at the finish (a real block).
    pub chunked: bool,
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
    pub prep: f64,
    pub phase_a: f64,
    pub phase_b: f64,
    pub prove: f64,
}

impl Run {
    pub fn asm(name: &str) -> Self {
        let elf = crate::test_utils::asm_elf_bytes(name);
        let program = Elf::load(&elf).expect("the ELF loads");
        let ran = executor::vm::execution::Executor::new(&program, vec![])
            .expect("the executor")
            .run()
            .expect("the run");
        Self {
            elf,
            program,
            private: Vec::new(),
            logs: ran.logs,
            output: ran.return_values.memory_values,
            max_rows: MaxRowsConfig::small(),
            window: 1 << 3,
            format: BlockFormat::production().with_page_run(0),
            options: super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9),
            opts: ProofOptions::default_test_options(),
            chunked: false,
        }
    }

    /// A real block: the guest at `elf` on the input at `input`, at the
    /// block's table heights and windows.
    pub fn real(elf: &str, input: &str) -> Self {
        let elf = std::fs::read(elf).expect("the ELF");
        let private = std::fs::read(input).expect("the input");
        let program = Elf::load(&elf).expect("the ELF loads");
        let t = std::time::Instant::now();
        let ran = executor::vm::execution::Executor::new(&program, private.clone())
            .expect("the executor")
            .run()
            .expect("the run");
        let (logs, output) = (ran.logs, ran.return_values.memory_values);
        eprintln!(
            "CLOSEDR real: executed {} cycles in {:.2}s",
            logs.len(),
            t.elapsed().as_secs_f64()
        );
        let format = BlockFormat::production().with_page_run(0);
        let mut options = BlockOptions::production();
        options.regen = None;
        Self {
            opts: crate::lfm::proof::block_base_options_under(&format.zf),
            elf,
            program,
            private,
            logs,
            output,
            max_rows: options.max_rows.clone(),
            window: 1 << block_whir::BLOCK_WINDOW_LOG2,
            format,
            options,
            chunked: true,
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
        let b = b
            .keccak_rnd_form(self.format.keccak_rnd)
            .ecdas_form(self.format.ecdas)
            .page_run_log2(self.format.page_run_log2)
            .expect("the builder");
        if !self.chunked {
            return b;
        }
        let o = &self.options;
        b.keccak_rnd_chunks_at_finish(1 << o.keccak_rnd_rows_log2)
            .and_then(|b| {
                b.cuts_at_finish(
                    1 << o.keccak_rows_log2,
                    1 << o.ecdas_rows_log2,
                    1 << o.copy_rows_log2,
                )
            })
            .expect("the block's cuts")
    }

    /// Today's proof of the whole run (no header): its proof, stamps and
    /// seconds (build, prove).
    pub fn prove_whole(&self) -> (BlockWhirProof, block_whir::BlockStamps, f64, f64) {
        let t = std::time::Instant::now();
        let mut builder = self.builder(
            WindowedTraceBuilder::new(&self.program, &self.private, &self.max_rows)
                .expect("the builder"),
        );
        let (chunks, last) = self.walk(&mut builder, &self.logs);
        let mut traces = builder.finish(last).expect("the finish");
        traces.insert_streamed(chunks).expect("placeholders");
        let entry = register::register_init_from_entry_point(self.program.entry_point);
        let exit = register::halted_fini(traces.public_output_bytes.len() as u32);
        set_register_files(&mut traces, &entry, &exit);
        let build = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut stamps = block_whir::BlockStamps::default();
        let proof = block_whir::prove_traces(
            &self.program,
            &self.elf,
            &mut traces,
            &self.opts,
            &self.format,
            &self.options,
            &Deviations::default(),
            true,
            &|_, _| {},
            &mut stamps,
        )
        .expect("the whole block proves");
        (proof, stamps, build, t.elapsed().as_secs_f64())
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
    pub fn build_range0(&self, cut: usize) -> (Traces, crate::paged_mem::PagedMem<u8>, Vec<u32>) {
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
                    prep: s0.prep,
                    phase_a: s0.phase_a,
                    phase_b: s0.phase_b,
                    prove: prove0,
                },
                RangeTimes {
                    build: build1,
                    prep: s1.prep,
                    phase_a: s1.phase_a,
                    phase_b: s1.phase_b,
                    prove: prove1,
                },
            ],
        }
    }

    pub fn verify_pair(&self, pair: &Pair, headers: [&RangeHeader; 2]) -> Result<(), PairRefusal> {
        self.verify_pair_as(pair, headers, &self.output)
    }

    /// [`Self::verify_pair`] against `expected` output.
    pub fn verify_pair_as(
        &self,
        pair: &Pair,
        headers: [&RangeHeader; 2],
        expected: &[u8],
    ) -> Result<(), PairRefusal> {
        closedr::verify_pair(
            [&pair.proofs[0], &pair.proofs[1]],
            headers,
            &self.elf,
            expected,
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
                    (0..8).fold(0u64, |w, k| {
                        w | u64::from(image.get(address + k)) << (8 * k)
                    })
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
                        LinearTerm::Column {
                            coefficient,
                            column,
                        } => acc + g(column) * FE::from(coefficient),
                        LinearTerm::ColumnUnsigned {
                            coefficient,
                            column,
                        } => acc + g(column) * FE::from(coefficient),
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
    let mut left: Vec<_> = net
        .into_iter()
        .filter(|(_, (v, _))| *v != FE::zero())
        .collect();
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
        Err(PairRefusal::Header(
            "the EDGE pages are not range 0's pages"
        ))
    );
    // A page handed off twice: an EDGE page listed twice in both headers.
    let (mut bad0, mut bad1) = (h0.clone(), h1.clone());
    for h in [&mut bad0, &mut bad1] {
        let p = h.edge_pages[0];
        h.edge_pages.insert(0, p);
    }
    assert_eq!(
        run.verify_pair(&pair, [&bad0, &bad1]),
        Err(PairRefusal::Header(
            "the EDGE pages are not range 0's pages"
        ))
    );
    // Each proof under the other range's header (its transcript, its files).
    let swapped = closedr::verify_pair(
        [&pair.proofs[1], &pair.proofs[0]],
        [h0, h1],
        &run.elf,
        &run.output,
        &run.opts,
        &run.format,
    );
    assert!(swapped.is_err(), "{swapped:?}");
    eprintln!("CLOSEDR small: header probes refused; swapped proofs: {swapped:?}");
    // Finding 1: equal EDGE roots, one range's EDGE OOD answer changed (the
    // last answer of range 1's proof: its last EDGE group's last polynomial).
    // A real second codeword under the same root is impractical to build;
    // the proof's answer is tampered in the decoded proof instead. The join
    // refuses it on the answers, and range 1's own opening refuses it too.
    let mut tampered = pair.proofs[1].clone();
    let last = tampered.commit_ood.last_mut().expect("answers");
    *last += math::field::element::FieldElement::<crate::table_airs::E>::one();
    let forged = Pair {
        proofs: [pair.proofs[0].clone(), tampered],
        headers: pair.headers.clone(),
        stamps: pair.stamps,
    };
    assert_eq!(
        run.verify_pair(&forged, [h0, h1]),
        Err(PairRefusal::Header("the two ranges' EDGE answers differ"))
    );
    let alone = block_whir::verify_block_whir_ranged(
        &forged.proofs[1],
        &run.elf,
        &run.opts,
        &run.format,
        stark::multilinear_table::batched::VerifierChecks::ALL,
        h1,
    );
    eprintln!("CLOSEDR small: EDGE answer changed, range 1 alone: {alone:?}");
    assert!(!matches!(alone, Ok(Ok(()))));
    // The EDGE points are drawn under the shared label: equal in both ranges
    // although range 0 has more groups before its EDGE groups.
    eprintln!(
        "CLOSEDR small: groups {} / {}, EDGE groups from {:?} / {:?}",
        pair.proofs[0].groups.len(),
        pair.proofs[1].groups.len(),
        closedr::edge_from(
            &pair.proofs[0].groups,
            pair.proofs[0].table_num_vars.len(),
            h0.edge_pages.len(),
            0
        ),
        closedr::edge_from(
            &pair.proofs[1].groups,
            pair.proofs[1].table_num_vars.len(),
            h1.edge_pages.len(),
            0
        ),
    );
    // The pair checked as another block's (one output byte different, or
    // one byte more) is refused: a valid pair is not reported as block B.
    let not_this = Err(PairRefusal::Header(
        "the pair's output is not the expected block's",
    ));
    let mut other = run.output.clone();
    *other.last_mut().expect("an output") ^= 1;
    assert_eq!(run.verify_pair_as(&pair, [h0, h1], &other), not_this);
    let mut longer = run.output.clone();
    longer.push(0);
    assert_eq!(run.verify_pair_as(&pair, [h0, h1], &longer), not_this);
    assert_eq!(run.verify_pair_as(&pair, [h0, h1], &[]), not_this);
}

/// ★ The hand-over is bound: range 1 starting one EDGE word at another value
/// (each range consistent by itself) is refused by the EDGE root check, and
/// accepted when that check is off (the check is load-bearing).
#[test]
fn closedr_small_edge_word_changed() {
    let _guard = lock();
    let run = Run::asm("closedr_two_ranges");
    let cut = run.middle_cut();
    let pair = run.prove_pair_with(
        cut,
        Faults {
            edge_word: true,
            ..Faults::default()
        },
    );
    let [h0, h1] = &pair.headers;
    let verdict = run.verify_pair(&pair, [h0, h1]);
    eprintln!("CLOSEDR edge word changed: {verdict:?}");
    assert_eq!(
        verdict,
        Err(PairRefusal::Header(
            "the two ranges' EDGE commitments differ"
        ))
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
    let pair = run.prove_pair_with(
        cut,
        Faults {
            moved_lookup: true,
            ..Faults::default()
        },
    );
    let [h0, h1] = &pair.headers;
    let verdict = run.verify_pair(&pair, [h0, h1]);
    eprintln!("CLOSEDR lookup moved: {verdict:?}");
    assert!(
        matches!(verdict, Err(PairRefusal::Range(0, _))),
        "{verdict:?}"
    );
    // Range 1 alone refuses too.
    let one = block_whir::verify_block_whir_ranged(
        &pair.proofs[1],
        &run.elf,
        &run.opts,
        &run.format,
        stark::multilinear_table::batched::VerifierChecks::ALL,
        h1,
    );
    eprintln!("CLOSEDR lookup moved, range 1 alone: {one:?}");
    assert!(!matches!(one, Ok(Ok(()))));
}

/// ★ The header is each verification's own: two pairs with different
/// headers (cuts at 96 and 128 cycles), a refused header set and a cross
/// pairing verified at once on four threads, a process header set meanwhile
/// (as a prover would) — every verdict is the one it gets alone; and an
/// ordinary block verifies while that process header is set.
#[test]
fn closedr_small_concurrent_pairs() {
    let _guard = lock();
    let run = Run::asm("closedr_two_ranges");
    let cut = run.middle_cut();
    let (whole, ..) = run.prove_whole();
    let a = run.prove_pair(cut);
    let b = run.prove_pair(cut + run.max_rows.cpu);
    assert_ne!(a.headers[1].entry, b.headers[1].entry, "different headers");
    let (mut bad0, mut bad1) = (a.headers[0].clone(), a.headers[1].clone());
    bad0.exit[register::PC_LO_INDEX] += 4;
    bad1.entry[register::PC_LO_INDEX] += 4;
    // A prover's process header, set while every verification runs.
    closedr::set(Some(b.headers[1].clone()));
    let rounds = 6;
    let verdicts: Vec<bool> = std::thread::scope(|s| {
        let jobs = [
            s.spawn(|| {
                (0..rounds).all(|_| run.verify_pair(&a, [&a.headers[0], &a.headers[1]]) == Ok(()))
            }),
            s.spawn(|| {
                (0..rounds).all(|_| run.verify_pair(&b, [&b.headers[0], &b.headers[1]]) == Ok(()))
            }),
            s.spawn(|| {
                (0..rounds).all(|_| {
                    matches!(
                        run.verify_pair(&a, [&bad0, &bad1]),
                        Err(PairRefusal::Range(0, _))
                    )
                })
            }),
            s.spawn(|| {
                (0..rounds).all(|_| run.verify_pair(&a, [&b.headers[0], &b.headers[1]]).is_err())
            }),
            s.spawn(|| {
                (0..rounds).all(|_| {
                    matches!(
                        block_whir::verify_block_whir_traced(
                            &whole,
                            &run.elf,
                            &run.opts,
                            &run.format,
                            stark::multilinear_table::batched::VerifierChecks::ALL,
                        ),
                        Ok(Ok(()))
                    )
                })
            }),
        ];
        jobs.into_iter()
            .map(|j| j.join().expect("no panic"))
            .collect()
    });
    closedr::set(None);
    eprintln!(
        "CLOSEDR concurrent: a ok, b ok, a bad refused, a under b refused, whole ok: {verdicts:?}"
    );
    assert_eq!(verdicts, [true; 5]);
}

fn proof_bytes(proof: &BlockWhirProof) -> usize {
    rkyv::to_bytes::<rkyv::rancor::Error>(proof)
        .expect("the proof serializes")
        .len()
}

/// ★ A real block (`CLOSEDR_ELF`, `CLOSEDR_INPUT`; skipped without them) cut
/// in two at the middle CPU table boundary: both ranges prove and the pair
/// verifies; today's whole-block proof on the same path for comparison.
#[test]
fn closedr_real_block() {
    let (Some(elf), Some(input)) = (
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
    ) else {
        eprintln!("CLOSEDR real: CLOSEDR_ELF / CLOSEDR_INPUT unset, skipped");
        return;
    };
    let _guard = lock();
    let run = Run::real(elf.to_str().unwrap(), input.to_str().unwrap());
    let cut = run.middle_cut();
    eprintln!(
        "CLOSEDR real: {} cycles, cut at {cut} ({} CPU tables of 2^21 before it)",
        run.logs.len(),
        cut >> 21
    );
    if std::env::var_os("CLOSEDR_SKIP_WHOLE").is_none() {
        let (whole, s, build, prove) = run.prove_whole();
        let t = std::time::Instant::now();
        let ok = block_whir::verify_block_whir_traced(
            &whole,
            &run.elf,
            &run.opts,
            &run.format,
            stark::multilinear_table::batched::VerifierChecks::ALL,
        );
        eprintln!(
            "CLOSEDR real WHOLE: build {build:.2}s prove {prove:.2}s (prep {:.2} phase_a {:.2} phase_b {:.2}) \
             tables {} groups {} bytes {} verify {:?} in {:.2}s",
            s.prep,
            s.phase_a,
            s.phase_b,
            s.tables,
            whole.groups.len(),
            proof_bytes(&whole),
            ok.as_ref().map(|r| r.is_ok()),
            t.elapsed().as_secs_f64()
        );
        assert!(matches!(ok, Ok(Ok(()))), "today's proof verifies");
    }
    let pair = run.prove_pair(cut);
    for r in 0..2 {
        let p = &pair.proofs[r];
        let t = &pair.stamps[r];
        eprintln!(
            "CLOSEDR real RANGE {r}: build {:.2}s prove {:.2}s (prep {:.2} phase_a {:.2} phase_b {:.2}) \
             tables {} groups {} edge pages {} bytes {}",
            t.build,
            t.prove,
            t.prep,
            t.phase_a,
            t.phase_b,
            p.table_num_vars.len(),
            p.groups.len(),
            pair.headers[r].edge_pages.len(),
            proof_bytes(p)
        );
    }
    let t = std::time::Instant::now();
    let verdict = run.verify_pair(&pair, [&pair.headers[0], &pair.headers[1]]);
    eprintln!(
        "CLOSEDR real PAIR verify: {verdict:?} in {:.2}s",
        t.elapsed().as_secs_f64()
    );
    assert_eq!(verdict, Ok(()));
}

/// Range 0's traces and header, the cut image (range 1's memory).
fn prepare_range0(run: &Run, cut: usize) -> (Traces, crate::paged_mem::PagedMem<u8>, RangeHeader) {
    let (mut traces0, image, exit0) = run.build_range0(cut);
    let edge_pages: Vec<u64> = traces0.page_configs.iter().map(|c| c.page_base).collect();
    let header0 = RangeHeader {
        id: 0,
        entry: register::register_init_from_entry_point(run.program.entry_point),
        exit: exit0,
        halts: false,
        commit_start: 0,
        edge_pages: edge_pages.clone(),
    };
    traces0.edges = edge_traces(&image, &edge_pages);
    (traces0, image, header0)
}

/// Range 1's traces and header from range 0's cut.
fn prepare_range1(
    run: &Run,
    cut: usize,
    image: crate::paged_mem::PagedMem<u8>,
    header0: &RangeHeader,
    committed0: u32,
) -> (Traces, RangeHeader) {
    let header1 = |exit: Vec<u32>| RangeHeader {
        id: 1,
        entry: header0.exit.clone(),
        exit,
        halts: true,
        commit_start: committed0,
        edge_pages: header0.edge_pages.clone(),
    };
    closedr::set(Some(header1(Vec::new())));
    let edges1 = edge_traces(&image, &header0.edge_pages);
    let mut traces1 = run.build_range1(cut, image, header0.exit.clone());
    closedr::set(None);
    traces1.edges = edges1;
    let total = committed0 + traces1.public_output_bytes.len() as u32;
    (traces1, header1(register::halted_fini(total)))
}

fn print_stamps(
    label: &str,
    build: f64,
    prove: f64,
    s: &block_whir::BlockStamps,
    proof: &BlockWhirProof,
) {
    eprintln!(
        "CLOSEDR PART {label}: build {build:.2}s prove {prove:.2}s (prep {:.2} phase_a {:.2} phase_b {:.2}; \
         commit end = prep+phase_a = {:.2}s into the prove) tables {} groups {} bytes {}",
        s.prep,
        s.phase_a,
        s.phase_b,
        s.prep + s.phase_a,
        proof.table_num_vars.len(),
        proof.groups.len(),
        proof_bytes(proof)
    );
}

/// One part of a real block on this machine (`CLOSEDR_PART` = `whole`, `0`
/// or `1`; `CLOSEDR_CUT` cycles, default the middle CPU table boundary),
/// its proof and header written under `CLOSEDR_OUT`. Range 1 builds range
/// 0's traces too (for the cut image), unproved and untimed. Skipped without
/// `CLOSEDR_PART`.
#[test]
fn closedr_real_part() {
    let (Some(part), Some(elf), Some(input)) = (
        std::env::var("CLOSEDR_PART").ok(),
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
    ) else {
        eprintln!("CLOSEDR part: CLOSEDR_PART / CLOSEDR_ELF / CLOSEDR_INPUT unset, skipped");
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("CLOSEDR_OUT").expect("CLOSEDR_OUT"));
    std::fs::create_dir_all(&out).expect("the output directory");
    let _guard = lock();
    let run = Run::real(elf.to_str().unwrap(), input.to_str().unwrap());
    let cut = std::env::var("CLOSEDR_CUT")
        .ok()
        .map(|c| c.parse::<usize>().expect("a cycle count"))
        .unwrap_or_else(|| run.middle_cut());
    assert_eq!(cut % run.max_rows.cpu, 0, "a cut at a CPU table boundary");
    eprintln!(
        "CLOSEDR PART {part}: {} cycles, cut at {cut} (range 0 {cut} cycles, range 1 {})",
        run.logs.len(),
        run.logs.len() - cut
    );
    let write = |name: &str, proof: &BlockWhirProof, header: Option<&RangeHeader>| {
        std::fs::write(
            out.join(format!("{name}.proof")),
            rkyv::to_bytes::<rkyv::rancor::Error>(proof).unwrap(),
        )
        .unwrap();
        if let Some(h) = header {
            std::fs::write(
                out.join(format!("{name}.header")),
                rkyv::to_bytes::<rkyv::rancor::Error>(h).unwrap(),
            )
            .unwrap();
        }
    };
    let repeat: usize = std::env::var("CLOSEDR_REPEAT")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(1);
    match part.as_str() {
        "whole" => {
            for _ in 0..repeat {
                let (proof, s, build, prove) = run.prove_whole();
                print_stamps("whole", build, prove, &s, &proof);
                write("whole", &proof, None);
            }
        }
        "0" => {
            for _ in 0..repeat {
                let t = std::time::Instant::now();
                let (mut traces0, _, header0) = prepare_range0(&run, cut);
                let build = t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let (proof, s) = run
                    .prove_range(&mut traces0, &header0, &Deviations::default())
                    .expect("range 0 proves");
                print_stamps("range0", build, t.elapsed().as_secs_f64(), &s, &proof);
                write("range0", &proof, Some(&header0));
            }
        }
        "1" => {
            for _ in 0..repeat {
                let t = std::time::Instant::now();
                let (traces0, image, header0) = prepare_range0(&run, cut);
                let committed0 = traces0.public_output_bytes.len() as u32;
                drop(traces0);
                let (mut traces1, header1) = prepare_range1(&run, cut, image, &header0, committed0);
                let build = t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let (proof, s) = run
                    .prove_range(&mut traces1, &header1, &Deviations::default())
                    .expect("range 1 proves");
                print_stamps("range1", build, t.elapsed().as_secs_f64(), &s, &proof);
                write("range1", &proof, Some(&header1));
            }
        }
        other => panic!("CLOSEDR_PART {other}"),
    }
}

/// The pair under `CLOSEDR_OUT` (range0/range1 proofs and headers) and,
/// when present, the whole proof, verified. Skipped without `CLOSEDR_VERIFY`.
#[test]
fn closedr_real_verify() {
    let (Some(dir), Some(elf)) = (
        std::env::var_os("CLOSEDR_VERIFY"),
        std::env::var_os("CLOSEDR_ELF"),
    ) else {
        eprintln!("CLOSEDR verify: CLOSEDR_VERIFY / CLOSEDR_ELF unset, skipped");
        return;
    };
    let _guard = lock();
    let dir = std::path::PathBuf::from(dir);
    let elf = std::fs::read(elf).unwrap();
    let (format, opts, _) = closedr_format();
    let read_proof = |name: &str| -> BlockWhirProof {
        let bytes = std::fs::read(dir.join(format!("{name}.proof"))).unwrap();
        rkyv::from_bytes::<BlockWhirProof, rkyv::rancor::Error>(&bytes).unwrap()
    };
    let read_header = |name: &str| -> RangeHeader {
        let bytes = std::fs::read(dir.join(format!("{name}.header"))).unwrap();
        rkyv::from_bytes::<RangeHeader, rkyv::rancor::Error>(&bytes).unwrap()
    };
    let (p0, p1) = (read_proof("range0"), read_proof("range1"));
    let (h0, h1) = (read_header("range0"), read_header("range1"));
    // The block's output, from the executor on the block's input.
    let input = std::fs::read(std::env::var_os("CLOSEDR_INPUT").expect("CLOSEDR_INPUT")).unwrap();
    let expected = executor::vm::execution::Executor::new(&Elf::load(&elf).unwrap(), input)
        .expect("the executor")
        .run()
        .expect("the run")
        .return_values
        .memory_values;
    let t = std::time::Instant::now();
    let verdict = closedr::verify_pair([&p0, &p1], [&h0, &h1], &elf, &expected, &opts, &format);
    eprintln!(
        "CLOSEDR VERIFY pair: {verdict:?} in {:.2}s; bytes {} + {} = {}; outputs {} + {} bytes",
        t.elapsed().as_secs_f64(),
        proof_bytes(&p0),
        proof_bytes(&p1),
        proof_bytes(&p0) + proof_bytes(&p1),
        p0.public_output.len(),
        p1.public_output.len()
    );
    if dir.join("whole.proof").exists() {
        let w = read_proof("whole");
        let t = std::time::Instant::now();
        let ok = block_whir::verify_block_whir_traced(
            &w,
            &elf,
            &opts,
            &format,
            stark::multilinear_table::batched::VerifierChecks::ALL,
        );
        eprintln!(
            "CLOSEDR VERIFY whole: {:?} in {:.2}s; bytes {}; output equal to the pair's: {}",
            ok.as_ref().map(|r| r.is_ok()),
            t.elapsed().as_secs_f64(),
            proof_bytes(&w),
            w.public_output == [p0.public_output.clone(), p1.public_output.clone()].concat()
        );
    }
    assert_eq!(verdict, Ok(()));
    // The same pair as another block's output: refused.
    let mut other = expected.clone();
    other[0] ^= 1;
    let as_other = closedr::verify_pair([&p0, &p1], [&h0, &h1], &elf, &other, &opts, &format);
    eprintln!("CLOSEDR VERIFY pair as another block: {as_other:?}");
    assert_eq!(
        as_other,
        Err(PairRefusal::Header(
            "the pair's output is not the expected block's"
        ))
    );
}

/// ★ Piece 4: one part of a real block on the PRODUCTION streamed prover
/// (`prove_block_whir`, the executor, walkers and streamed commit of a
/// one-machine prove): `CLOSEDR_PROD_PART` = `whole`, `0` or `1`, the cut at
/// `CLOSEDR_CUT` cycles (a multiple of the CPU table height). Its proof and
/// header written under `CLOSEDR_OUT` (`range0`, `range1`, `whole`), for
/// [`closedr_real_verify`]. Skipped without `CLOSEDR_PROD_PART`.
#[test]
fn closedr_prod_part() {
    let (Some(part), Some(elf), Some(input)) = (
        std::env::var("CLOSEDR_PROD_PART").ok(),
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
    ) else {
        eprintln!("CLOSEDR prod: CLOSEDR_PROD_PART / CLOSEDR_ELF / CLOSEDR_INPUT unset, skipped");
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("CLOSEDR_OUT").expect("CLOSEDR_OUT"));
    std::fs::create_dir_all(&out).expect("the output directory");
    let elf = std::fs::read(elf).expect("the ELF");
    let input = std::fs::read(input).expect("the input");
    let (format, opts, options) = closedr_format();
    let repeat: usize = std::env::var("CLOSEDR_REPEAT")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(1);
    if part == "default" {
        // Today's product base (`cli prove-base`): the DEFAULT format (local
        // lookups, page runs on), its own proof type; timed for reference.
        let (format, opts, options) =
            crate::lfm::levels::default_block_base().expect("the default base");
        let _guard = lock();
        for run in 0..repeat {
            let t = std::time::Instant::now();
            let (proof, stamps) = block_whir::prove_block_whir_local_observed_groups(
                &elf,
                &input,
                &opts,
                &format,
                &options,
                &|_, _| {},
                &|_| {},
            )
            .expect("the default base proves");
            let secs = t.elapsed().as_secs_f64();
            eprint!("{}", stamps.report());
            eprintln!(
                "CLOSEDR PROD default run {run}: prove {secs:.2}s · tables {} groups {} bytes {}",
                proof.table_num_vars.len(),
                proof.groups.len(),
                proof_bytes(&proof),
            );
        }
        return;
    }
    let range = match part.as_str() {
        "whole" => None,
        "0" | "1" => Some(closedr::ProverRange {
            id: part.parse().unwrap(),
            cut: std::env::var("CLOSEDR_CUT")
                .expect("CLOSEDR_CUT")
                .parse()
                .expect("a cycle count"),
        }),
        other => panic!("CLOSEDR_PROD_PART {other}"),
    };
    let name = match range {
        None => "whole".to_string(),
        Some(r) => format!("range{}", r.id),
    };
    let _guard = lock();
    for run in 0..repeat {
        closedr::set(None);
        closedr::set_prover_range(range);
        let t = std::time::Instant::now();
        let proved = prove_in(&elf, &input, &opts, &format, &options);
        let secs = t.elapsed().as_secs_f64();
        let header = closedr::get();
        closedr::set_prover_range(None);
        closedr::set(None);
        let (proof, stamps) = proved.expect("the part proves");
        eprint!("{}", stamps.report());
        eprintln!(
            "CLOSEDR PROD {name} run {run}: prove {secs:.2}s · tables {} groups {} bytes {} · output {} bytes · edge pages {}",
            proof.table_num_vars.len(),
            proof.groups.len(),
            proof_bytes(&proof),
            proof.public_output.len(),
            header.as_ref().map_or(0, |h| h.edge_pages.len())
        );
        std::fs::write(
            out.join(format!("{name}.proof")),
            rkyv::to_bytes::<rkyv::rancor::Error>(&proof).unwrap(),
        )
        .unwrap();
        if let Some(h) = &header {
            std::fs::write(
                out.join(format!("{name}.header")),
                rkyv::to_bytes::<rkyv::rancor::Error>(h).unwrap(),
            )
            .unwrap();
        }
    }
}

/// ★ Piece 4 on the small program: each range proved by the streamed prover
/// (`prove_block_whir`: executor, record-mode walkers, streamed rest), range 1
/// from its own checkpoint pass to the cut; the pair verifies, and range 1
/// proved from a cut one CPU table later is refused against range 0.
#[test]
fn closedr_small_streamed_pair() {
    let _guard = lock();
    let mut run = Run::asm("closedr_two_ranges");
    run.options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 5, 3);
    run.options.layout_workers = 2;
    let prove = |id: u8, cut: usize| {
        closedr::set(None);
        closedr::set_prover_range(Some(closedr::ProverRange { id, cut }));
        let proved = block_whir::prove_block_whir(
            &run.elf,
            &run.private,
            &run.opts,
            &run.format,
            &run.options,
        );
        let header = closedr::get();
        closedr::set_prover_range(None);
        closedr::set(None);
        let (proof, _) = proved.unwrap_or_else(|e| panic!("range {id} at {cut}: {e:?}"));
        (proof, header.expect("a header"))
    };
    let (p0, h0) = prove(0, 96);
    let (p1, h1) = prove(1, 96);
    eprintln!(
        "CLOSEDR small streamed: range 0 {} tables {} groups, range 1 {} tables {} groups, {} EDGE pages",
        p0.table_num_vars.len(),
        p0.groups.len(),
        p1.table_num_vars.len(),
        p1.groups.len(),
        h0.edge_pages.len()
    );
    let pair = Pair {
        proofs: [p0, p1],
        headers: [h0, h1],
        stamps: Default::default(),
    };
    assert_eq!(
        run.verify_pair(&pair, [&pair.headers[0], &pair.headers[1]]),
        Ok(())
    );
    // Range 1 from a later cut: its entry is not range 0's exit.
    let (q1, g1) = prove(1, 128);
    let later = Pair {
        proofs: [pair.proofs[0].clone(), q1],
        headers: [pair.headers[0].clone(), g1],
        stamps: Default::default(),
    };
    assert!(
        run.verify_pair(&later, [&later.headers[0], &later.headers[1]])
            .is_err()
    );
}

/// The closed ranges' format (`CLOSEDR_FORMAT`): `pr0` (default: the
/// production format with page runs off, no local lookups) or `default`
/// (today's DEFAULT: local lookups per group, page runs on), with its proof
/// options and the production block options.
fn closedr_format() -> (BlockFormat, ProofOptions, BlockOptions) {
    match std::env::var("CLOSEDR_FORMAT").as_deref() {
        Ok("default") => crate::lfm::levels::default_block_base().expect("the default base"),
        _ => {
            let format = BlockFormat::production().with_page_run(0);
            let opts = crate::lfm::proof::block_base_options_under(&format.zf);
            (format, opts, BlockOptions::production())
        }
    }
}

/// The streamed prove under `format`: the local-lookup entry for a format
/// with local lookups.
fn prove_in(
    elf: &[u8],
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<(BlockWhirProof, block_whir::BlockStamps), crate::Error> {
    if format.local_lookups() {
        block_whir::prove_block_whir_local_observed_groups(
            elf,
            input,
            opts,
            format,
            options,
            &|_, _| {},
            &|_| {},
        )
    } else {
        block_whir::prove_block_whir(elf, input, opts, format, options)
    }
}

/// ★ Piece 4 under today's DEFAULT format (local lookups per group, page runs
/// on) on the small program: both ranges proved by the streamed prover, the
/// pair verifies; range 1 from a later cut refused.
#[test]
fn closedr_small_streamed_pair_default() {
    let _guard = lock();
    let mut run = Run::asm("closedr_two_ranges");
    let (format, opts, _) = crate::lfm::levels::default_block_base().expect("the default base");
    run.format = format;
    run.opts = opts;
    run.options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 5, 3);
    run.options.layout_workers = 2;
    let prove = |id: u8, cut: usize| {
        closedr::set(None);
        closedr::set_prover_range(Some(closedr::ProverRange { id, cut }));
        let proved = prove_in(&run.elf, &run.private, &run.opts, &run.format, &run.options);
        let header = closedr::get();
        closedr::set_prover_range(None);
        closedr::set(None);
        let (proof, _) = proved.unwrap_or_else(|e| panic!("range {id} at {cut}: {e:?}"));
        (proof, header.expect("a header"))
    };
    let (p0, h0) = prove(0, 96);
    let (p1, h1) = prove(1, 96);
    eprintln!(
        "CLOSEDR small DEFAULT: range 0 {} tables {} groups ({} local), range 1 {} tables {} groups ({} local), {} EDGE pages",
        p0.table_num_vars.len(),
        p0.groups.len(),
        p0.local.len(),
        p1.table_num_vars.len(),
        p1.groups.len(),
        p1.local.len(),
        h0.edge_pages.len()
    );
    let pair = Pair {
        proofs: [p0, p1],
        headers: [h0, h1],
        stamps: Default::default(),
    };
    assert_eq!(
        run.verify_pair(&pair, [&pair.headers[0], &pair.headers[1]]),
        Ok(())
    );
    let (q1, g1) = prove(1, 128);
    let later = Pair {
        proofs: [pair.proofs[0].clone(), q1],
        headers: [pair.headers[0].clone(), g1],
        stamps: Default::default(),
    };
    assert!(
        run.verify_pair(&later, [&later.headers[0], &later.headers[1]])
            .is_err()
    );
}

/// ★ Piece 5 C1: one part of a real block through today's levels driver to
/// compression 4 (`prove_blake3_block_compression`, DEFAULT format: the base,
/// level 1's leaves, the levels and the wrap), as `cli prove` runs it:
/// `CLOSEDR_LEVELS_PART` = `whole`, `0` or `1`, the cut at `CLOSEDR_CUT`.
/// Prints the wall, the base's end and each level's clock, and the file's
/// bytes. Skipped without `CLOSEDR_LEVELS_PART`.
#[test]
fn closedr_prod_levels() {
    use crate::lfm::last_level::ProofCompression;
    let (Some(part), Some(elf), Some(input)) = (
        std::env::var("CLOSEDR_LEVELS_PART").ok(),
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
    ) else {
        eprintln!(
            "CLOSEDR levels: CLOSEDR_LEVELS_PART / CLOSEDR_ELF / CLOSEDR_INPUT unset, skipped"
        );
        return;
    };
    let elf = std::fs::read(elf).expect("the ELF");
    let input = std::fs::read(input).expect("the input");
    let repeat: usize = std::env::var("CLOSEDR_REPEAT")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(1);
    let range = match part.as_str() {
        "whole" => None,
        "0" | "1" => Some(closedr::ProverRange {
            id: part.parse().unwrap(),
            cut: std::env::var("CLOSEDR_CUT")
                .expect("CLOSEDR_CUT")
                .parse()
                .expect("a cycle count"),
        }),
        other => panic!("CLOSEDR_LEVELS_PART {other}"),
    };
    // The levels driver's guard for a test process.
    // SAFETY: set before any thread of this test reads the environment.
    unsafe { std::env::set_var(crate::lfm::levels::DEFAULT_BLOCK_CHILD_ENV, "1") };
    let stream_wrap = crate::lfm::last_level::wrap_stream_setting().expect("the wrap stream");
    let compression = ProofCompression::Four;
    let _guard = lock();
    for run in 0..repeat {
        closedr::set(None);
        closedr::set_prover_range(range);
        let t = std::time::Instant::now();
        let proved = crate::lfm::levels::prove_blake3_block_compression(
            &elf,
            &input,
            compression,
            stream_wrap,
        );
        let wall = t.elapsed().as_secs_f64();
        let header = closedr::get();
        closedr::set_prover_range(None);
        closedr::set(None);
        let levels = proved.unwrap_or_else(|e| panic!("part {part} run {run}: {e}"));
        let file = crate::lfm::levels_file::BlockLevelsFile::of_compression(&levels, compression)
            .expect("the file");
        let bytes = file.to_published_bytes(compression).expect("the bytes");
        let clocks: Vec<String> = levels
            .times
            .levels
            .iter()
            .enumerate()
            .map(|(k, l)| {
                format!(
                    "L{} exec {:.2}->{:.2} fill {:.2} prove {:.2} end {:.2}",
                    k + 1,
                    l.execute_from,
                    l.executed,
                    l.fill,
                    l.prove,
                    l.end
                )
            })
            .collect();
        eprintln!(
            "CLOSEDR LEVELS part {part} run {run}: wall {wall:.2}s · proving {:.2}s · base end {:.2}s · {} · file {} bytes · edge pages {} · output {} bytes",
            levels.proving_seconds(),
            levels.times.base,
            clocks.join(" · "),
            bytes.len(),
            header.as_ref().map_or(0, |h| h.edge_pages.len()),
            file.statement.public_output.len()
        );
        if let Some(out) = std::env::var_os("CLOSEDR_OUT") {
            let out = std::path::PathBuf::from(out);
            std::fs::create_dir_all(&out).unwrap();
            let name = range.map_or("whole".to_string(), |r| format!("range{}", r.id));
            std::fs::write(out.join(format!("{name}.levels")), &bytes).unwrap();
            if let Some(h) = &header {
                std::fs::write(
                    out.join(format!("{name}.header")),
                    rkyv::to_bytes::<rkyv::rancor::Error>(h).unwrap(),
                )
                .unwrap();
            }
        }
    }
}

// ============================ piece 5 C2: the join ============================

use crate::lfm::cluster_levels::closedr_join::{self as cj, EdgeChecks, RangeLayout};
use crate::lfm::whir_block::{EdgeWord, LeafChecks, WhirBlockPlan};

/// One range proved by the streamed prover under `format` (the local-lookup
/// entry under DEFAULT): its proof and header; the process statics cleared.
fn prove_range_streamed(
    elf: &[u8],
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    id: u8,
    cut: usize,
) -> (BlockWhirProof, RangeHeader) {
    closedr::set(None);
    closedr::set_prover_range(Some(closedr::ProverRange { id, cut }));
    let proved = prove_in(elf, input, opts, format, options);
    let header = closedr::get();
    closedr::set_prover_range(None);
    closedr::set(None);
    let (proof, _) = proved.unwrap_or_else(|e| panic!("range {id} at {cut}: {e:?}"));
    (proof, header.expect("a header"))
}

/// A range's levels plan, derived as a verifier derives it: under the
/// range's header as this thread's context (no process static).
fn range_plan(
    elf: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    proof: &BlockWhirProof,
    header: &RangeHeader,
) -> WhirBlockPlan {
    closedr::with_header(Some(header), || {
        crate::lfm::levels::level_plan_measured(elf, opts, format, proof.statement(), None, false)
    })
    .unwrap_or_else(|e| panic!("range {}'s plan: {e}", header.id))
}

type Leaf = (
    crate::lfm::wlfm_leg::WlfmChild,
    crate::lfm::wlfm::WlfmProof,
    RangeLayout,
);

fn range_leaf(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    header: &RangeHeader,
    checks: LeafChecks,
) -> Leaf {
    range_leaf_clocked(plan, proof, header, checks, Default::default())
}

fn range_leaf_clocked(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    header: &RangeHeader,
    checks: LeafChecks,
    clock: crate::block_whir::cluster::stages::Clock,
) -> Leaf {
    closedr::with_header(Some(header), || {
        cj::prove_range_leaf(plan, header.id, proof, checks, false, clock)
    })
    .unwrap_or_else(|e| panic!("range {}'s leaf: {e}", header.id))
}

fn edge_words(leaf: &Leaf) -> Vec<crate::lfm::LfmWord> {
    let layout = &leaf.2;
    let words = &leaf.1.public_words;
    assert_eq!(words.len(), layout.total(), "a leaf's word count");
    words[layout.top.total()..]
        .iter()
        .map(|(_, w)| *w)
        .collect()
}

fn join(a: &Leaf, b: &Leaf, checks: EdgeChecks) -> Result<usize, String> {
    cj::execute_range_join(
        &[a.0.clone(), b.0.clone()],
        &[a.2.clone(), b.2.clone()],
        &[a.1.clone(), b.1.clone()],
        checks,
    )
    .map(|words| words.len())
}

/// ★ Piece 5 C2, J1 + J2 on the small program (DEFAULT format, both ranges
/// on the streamed prover): each range's leaf proves (bound by evaluation to
/// its own id and range) and publishes its EDGE words, equal word for word
/// across the ranges whose EDGE groups sit at their own indices; the join
/// over both executes. Probes: a leaf publishing one EDGE word other than the
/// one it checked (a root cell, the point, an answer) is refused by the join
/// and accepted by the join without that kind's assert; range 1 from a later
/// cut is refused (by its EDGE words or by their layout).
#[test]
fn closedr_small_join() {
    let _guard = lock();
    let mut run = Run::asm("closedr_two_ranges");
    let (format, opts, _) = crate::lfm::levels::default_block_base().expect("the default base");
    run.format = format;
    run.opts = opts;
    run.options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 5, 3);
    run.options.layout_workers = 2;
    let prove = |id: u8, cut: usize| {
        prove_range_streamed(
            &run.elf,
            &run.private,
            &run.opts,
            &run.format,
            &run.options,
            id,
            cut,
        )
    };
    let (p0, h0) = prove(0, 96);
    let (p1, h1) = prove(1, 96);
    let plan0 = range_plan(&run.elf, &run.opts, &run.format, &p0, &h0);
    let plan1 = range_plan(&run.elf, &run.opts, &run.format, &p1, &h1);
    eprintln!(
        "CLOSEDR JOIN small: range 0 {} groups, EDGE groups {:?}; range 1 {} groups, EDGE groups {:?}; {} EDGE words",
        plan0.num_groups(),
        plan0.edge_groups(),
        plan1.num_groups(),
        plan1.edge_groups(),
        plan0.edge_word_count()
    );
    assert_ne!(plan0.id(), plan1.id());
    assert_eq!(plan0.edge_words(), plan1.edge_words());
    let l0 = range_leaf(&plan0, &p0, &h0, LeafChecks::ALL);
    let l1 = range_leaf(&plan1, &p1, &h1, LeafChecks::ALL);
    assert_eq!(edge_words(&l0), edge_words(&l1), "the EDGE words agree");
    let words = join(&l0, &l1, EdgeChecks::ALL).expect("the honest join executes");
    eprintln!("CLOSEDR JOIN small honest: the join publishes {words} words");

    // Every EDGE word, by position: a leaf that publishes another one than
    // it checked is refused by the join, and accepted without the assert on
    // that word's kind.
    for (at, &kind) in plan1.edge_words().iter().enumerate() {
        let lying = range_leaf(
            &plan1,
            &p1,
            &h1,
            LeafChecks {
                edge_lie: Some(at),
                ..LeafChecks::ALL
            },
        );
        let (honest, lie) = (edge_words(&l0), edge_words(&lying));
        assert!(
            (0..honest.len()).all(|i| (honest[i] == lie[i]) == (i != at)),
            "word {at} ({kind:?}) alone lies"
        );
        let refused = join(&l0, &lying, EdgeChecks::ALL);
        let weakened = join(&l0, &lying, EdgeChecks::without(kind));
        eprintln!(
            "CLOSEDR JOIN small word {at} ({kind:?}) lie: join {:?}, without the {kind:?} assert {:?}",
            refused.as_ref().map(|_| ()),
            weakened.as_ref().map(|_| ())
        );
        assert!(refused.is_err(), "the join refuses a {kind:?} lie");
        assert!(weakened.is_ok(), "the {kind:?} assert is the one refusing");
    }

    // Published = opened: range 1's last EDGE answer changed in its base
    // proof; its leaf (every check) cannot execute.
    let mut tampered = p1.clone();
    let last = tampered.commit_ood.len() - 1;
    tampered.commit_ood[last] += crate::tables::types::FEE::one();
    let refused = closedr::with_header(Some(&h1), || {
        cj::prove_range_leaf(
            &plan1,
            1,
            &tampered,
            LeafChecks::ALL,
            false,
            Default::default(),
        )
    });
    eprintln!(
        "CLOSEDR JOIN small EDGE answer tampered in the base proof: leaf {:?}",
        refused.as_ref().map(|_| ())
    );
    assert!(refused.is_err(), "a leaf opens the answers it publishes");

    // Range 1 from a later cut against range 0: other EDGE words.
    let (q1, g1) = prove(1, 128);
    let later = closedr::with_header(Some(&g1), || {
        crate::lfm::levels::level_plan_measured(
            &run.elf,
            &run.opts,
            &run.format,
            q1.statement(),
            None,
            false,
        )
    });
    // The cut at 128 gives range 1 the same EDGE word layout (one EDGE group)
    // over other EDGE contents: the EDGE asserts alone refuse it.
    let plan = later.expect("the later range's plan");
    assert_eq!(
        plan.edge_words(),
        plan0.edge_words(),
        "the same EDGE layout"
    );
    let m1 = range_leaf(&plan, &q1, &g1, LeafChecks::ALL);
    assert_ne!(edge_words(&l0), edge_words(&m1));
    let refused = join(&l0, &m1, EdgeChecks::ALL);
    let none = join(&l0, &m1, EdgeChecks::NONE);
    eprintln!(
        "CLOSEDR JOIN small later cut: join {:?}, without EDGE asserts {:?}",
        refused.as_ref().map(|_| ()),
        none.as_ref().map(|_| ())
    );
    assert!(refused.is_err());
    assert!(none.is_ok(), "the EDGE asserts are what refuse it");
}

/// ★ Piece 5 C2, J3a: a real block's two ranges proved one after the other
/// in this process (base on the streamed prover, DEFAULT format; the range's
/// leaf), then the join at compression 4's format, built and proved
/// `CLOSEDR_REPEAT` times. Prints each leaf's and the join's seconds.
/// `CLOSEDR_ELF`, `CLOSEDR_INPUT`, `CLOSEDR_CUT`; skipped without them.
#[test]
fn closedr_real_join() {
    use crate::lfm::last_level::ProofCompression;
    let (Some(elf), Some(input), Some(cut)) = (
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
        std::env::var("CLOSEDR_CUT").ok(),
    ) else {
        eprintln!("CLOSEDR JOIN real: CLOSEDR_ELF / CLOSEDR_INPUT / CLOSEDR_CUT unset, skipped");
        return;
    };
    let elf = std::fs::read(elf).expect("the ELF");
    let input = std::fs::read(input).expect("the input");
    let cut: usize = cut.parse().expect("a cycle count");
    let repeat: usize = std::env::var("CLOSEDR_REPEAT")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(1);
    let streamed = std::env::var_os("CLOSEDR_JOIN_STREAMED").is_some();
    let _guard = lock();
    let (format, opts, options) =
        crate::lfm::levels::default_block_base().expect("the default base");
    let mut leaves = Vec::new();
    let mut plans = Vec::new();
    let mut statements = Vec::new();
    let mut cut_file = Vec::new();
    let mut bases = Vec::new();
    for id in 0..2u8 {
        let t = std::time::Instant::now();
        let (proof, header) = prove_range_streamed(&elf, &input, &opts, &format, &options, id, cut);
        let base = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let plan = range_plan(&elf, &opts, &format, &proof, &header);
        let planned = t.elapsed().as_secs_f64();
        statements.push(proof.statement().to_owned());
        if id == 0 {
            cut_file = header.exit.clone();
        }
        // Twice: the first is cold.
        let mut leaf = None;
        for k in 0..2 {
            let t = std::time::Instant::now();
            let clock = crate::block_whir::cluster::stages::Clock::reference();
            leaf = Some(range_leaf_clocked(
                &plan,
                &proof,
                &header,
                LeafChecks::ALL,
                clock,
            ));
            eprintln!(
                "CLOSEDR JOIN real range {id} leaf run {k}: {:.2}s (base {base:.2}s, plan {planned:.2}s, {} groups, EDGE groups {:?}, {} EDGE words)",
                t.elapsed().as_secs_f64(),
                plan.num_groups(),
                plan.edge_groups(),
                plan.edge_word_count()
            );
        }
        leaves.push(leaf.unwrap());
        plans.push(plan);
        bases.push(proof);
    }
    assert_eq!(
        edge_words(&leaves[0]),
        edge_words(&leaves[1]),
        "the EDGE words agree"
    );
    let format = crate::lfm::cluster_levels::JoinFormat::compression(ProofCompression::Four);
    let children = [leaves[0].0.clone(), leaves[1].0.clone()];
    let layouts = [leaves[0].2.clone(), leaves[1].2.clone()];
    if streamed {
        let plans = [&plans[0], &plans[1]];
        let mut last_file = Vec::new();
        for run in 0..repeat {
            let clock = crate::block_whir::cluster::stages::Clock::reference();
            let (file, times) = streamed_pair_run(
                plans,
                [&bases[0], &bases[1]],
                [&statements[0], &statements[1]],
                &cut_file,
                format,
                clock,
            );
            let [leaf0, leaf1, joined, wrapped] = times;
            eprintln!(
                "CLOSEDR JOIN real streamed run {run}: leaf 0 {leaf0:.2}s, leaf 1 {leaf1:.2}s, leaf 1 end -> join proved {joined:.2}s, -> file {wrapped:.2}s, join + wrap {:.2}s, file {} bytes",
                joined + wrapped,
                file.len()
            );
            if let Some(out) = std::env::var_os("CLOSEDR_OUT") {
                std::fs::create_dir_all(&out).unwrap();
                std::fs::write(std::path::Path::new(&out).join("pair.file"), &file).unwrap();
            }
            last_file = file;
        }
        // Review L2: the streamed file verifies (and as another output is refused).
        let program = Elf::load(&elf).expect("the ELF loads");
        let output = executor::vm::execution::Executor::new(&program, input.clone())
            .expect("the executor")
            .run()
            .expect("the run")
            .return_values
            .memory_values;
        let t = std::time::Instant::now();
        let verdict = cj::verify_pair_file(&elf, &output, &last_file, ProofCompression::Four);
        eprintln!(
            "CLOSEDR JOIN real streamed file verify: {verdict:?} in {:.2}s",
            t.elapsed().as_secs_f64()
        );
        assert_eq!(verdict, Ok(()));
        let mut other = output;
        let last = other.len() - 1;
        other[last] ^= 1;
        let refused = cj::verify_pair_file(&elf, &other, &last_file, ProofCompression::Four);
        eprintln!("CLOSEDR JOIN real streamed file as another output: {refused:?}");
        assert!(refused.is_err());
        return;
    }
    for run in 0..repeat {
        let clock = crate::block_whir::cluster::stages::Clock::reference();
        let t = std::time::Instant::now();
        let level =
            cj::build_range_join([&plans[0], &plans[1]], &children, &layouts, format, clock)
                .expect("the join builds");
        let built = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let (proof, points, streamed) = cj::prove_range_join(
            &level,
            &children,
            [leaves[0].1.clone(), leaves[1].1.clone()],
            format,
            clock,
        )
        .expect("the join proves");
        let proved = t.elapsed().as_secs_f64();
        let words = proof.public_words.len();
        let t = std::time::Instant::now();
        let file = cj::prove_pair_wrap(
            [&plans[0], &plans[1]],
            &layouts,
            [&statements[0], &statements[1]],
            &cut_file,
            ProofCompression::Four,
            (
                level,
                proof,
                crate::lfm::cluster_levels::JoinPoints::ready(points),
                streamed,
            ),
            clock,
        )
        .expect("the wrap proves");
        let wrapped = t.elapsed().as_secs_f64();
        eprintln!(
            "CLOSEDR JOIN real join run {run}: build {built:.2}s, prove {proved:.2}s ({words} words), wrap + file {wrapped:.2}s, join + wrap {:.2}s, file {} bytes",
            proved + wrapped,
            file.len()
        );
        if let Some(out) = std::env::var_os("CLOSEDR_OUT") {
            std::fs::create_dir_all(&out).unwrap();
            std::fs::write(std::path::Path::new(&out).join("pair.file"), &file).unwrap();
        }
    }
}

/// J3c: both leaves proved one after the other, each streaming its leg
/// pieces to the join's lander; the join built from their children before
/// their proofs and executed over the pieces as they land, proved once the
/// second leaf's prove ends (the card free), then the wrap and the file.
/// Returns the file and the seconds: leaf 0, leaf 1, leaf 1's end to the
/// join proved, the join proved to the file.
fn streamed_pair_run(
    plans: [&WhirBlockPlan; 2],
    bases: [&BlockWhirProof; 2],
    statements: [&crate::block_whir::OwnedBlockStatement; 2],
    cut: &[u32],
    format: crate::lfm::cluster_levels::JoinFormat,
    clock: crate::block_whir::cluster::stages::Clock,
) -> (Vec<u8>, [f64; 4]) {
    use crate::lfm::cluster_levels::JoinInput;
    use crate::lfm::last_level::ProofCompression;
    use std::sync::mpsc;
    let (child_tx, child_rx) = mpsc::channel();
    let (input_tx, input_rx) = mpsc::channel::<JoinInput>();
    let (free_tx, free_rx) = mpsc::channel::<()>();
    let mut layouts = Vec::new();
    let (built, ends) = std::thread::scope(|scope| {
        let join = scope.spawn(move || {
            let mut children: [Option<crate::lfm::wlfm_leg::WlfmChild>; 2] = [None, None];
            for _ in 0..2 {
                let (r, child): (usize, _) = child_rx.recv().map_err(|_| "a leaf's child")?;
                children[r] = Some(child);
            }
            let children = children.map(|c| c.expect("both children"));
            let layouts = [RangeLayout::of(plans[0]), RangeLayout::of(plans[1])];
            let mut built =
                cj::build_streamed_range_join(plans, &children, &layouts, format, clock, input_rx)?;
            free_rx.recv().map_err(|_| "the leaves' card")?;
            built.prove_filled(clock)?;
            Ok::<_, String>((built, std::time::Instant::now()))
        });
        let mut ends = Vec::new();
        for r in 0..2u8 {
            let t = std::time::Instant::now();
            let tx = input_tx.clone();
            let sink = move |index: usize, words: Vec<crate::lfm::LfmWord>| {
                let _ = tx.send(JoinInput::Piece(usize::from(r), index, words));
            };
            let child_tx = child_tx.clone();
            let (_, proof, layout) = cj::prove_range_leaf_in_pieces(
                plans[usize::from(r)],
                r,
                bases[usize::from(r)],
                clock,
                |child| {
                    child_tx
                        .send((usize::from(r), child.clone()))
                        .map_err(|_| "the join stopped".to_string())
                },
                &sink,
            )
            .unwrap_or_else(|e| panic!("range {r}'s streamed leaf: {e}"));
            let _ = input_tx.send(JoinInput::Proof(usize::from(r), proof));
            layouts.push(layout);
            ends.push((t.elapsed().as_secs_f64(), std::time::Instant::now()));
        }
        let _ = free_tx.send(());
        drop(input_tx);
        let built = join
            .join()
            .expect("the join thread")
            .unwrap_or_else(|e| panic!("the streamed join: {e}"));
        (built, ends)
    });
    let (built, joined_at) = built;
    let leaf1_end = ends[1].1;
    let mut retained = None;
    let (proof, points) = built
        .prove_streamed(clock, &mut retained)
        .expect("the streamed join's proof");
    let (level, streamed) = cj::take_retained(&mut retained).expect("the join level");
    let layouts = [layouts[0].clone(), layouts[1].clone()];
    let file = cj::prove_pair_wrap(
        plans,
        &layouts,
        statements,
        cut,
        ProofCompression::Four,
        (level, proof, points, streamed),
        clock,
    )
    .expect("the wrap proves");
    let done = std::time::Instant::now();
    (
        file,
        [
            ends[0].0,
            ends[1].0,
            joined_at.duration_since(leaf1_end).as_secs_f64(),
            done.duration_since(joined_at).as_secs_f64(),
        ],
    )
}

/// The pair file of two proved ranges: leaves, join and wrap at compression
/// 4 (the join not streamed).
fn small_pair_file(
    plans: [&WhirBlockPlan; 2],
    leaves: [&Leaf; 2],
    statements: [&crate::block_whir::OwnedBlockStatement; 2],
    cut: &[u32],
) -> Vec<u8> {
    use crate::lfm::last_level::ProofCompression;
    let format = crate::lfm::cluster_levels::JoinFormat::compression(ProofCompression::Four);
    let clock = crate::block_whir::cluster::stages::Clock::default();
    let children = [leaves[0].0.clone(), leaves[1].0.clone()];
    let layouts = [leaves[0].2.clone(), leaves[1].2.clone()];
    let level = cj::build_range_join(plans, &children, &layouts, format, clock).expect("the join");
    let (proof, points, streamed) = cj::prove_range_join(
        &level,
        &children,
        [leaves[0].1.clone(), leaves[1].1.clone()],
        format,
        clock,
    )
    .expect("the join proves");
    cj::prove_pair_wrap(
        plans,
        &layouts,
        statements,
        cut,
        ProofCompression::Four,
        (
            level,
            proof,
            crate::lfm::cluster_levels::JoinPoints::ready(points),
            streamed,
        ),
        clock,
    )
    .expect("the wrap proves")
}

/// ★ Piece 5 C2, J4 on the small program: the pair file verifies for the
/// ELF and the run's output; each probe of D-CLOSEDR-JOIN-fable §4.2 a file
/// can carry is refused: the output (a changed byte, the split moved by one),
/// the ELF (truncated), the leaves swapped, the cut register file changed (a
/// leaf proved under one header refused under another: J0 at the file), range
/// 1's EDGE tables out of order (review F1), range 0's page counts past the
/// cap, the wrong compression, a changed proof byte.
#[test]
fn closedr_small_file() {
    use crate::lfm::last_level::ProofCompression;
    let _guard = lock();
    let mut run = Run::asm("closedr_two_ranges");
    let (format, opts, _) = crate::lfm::levels::default_block_base().expect("the default base");
    run.format = format;
    run.opts = opts;
    run.options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 5, 3);
    run.options.layout_workers = 2;
    let prove = |id: u8| {
        prove_range_streamed(
            &run.elf,
            &run.private,
            &run.opts,
            &run.format,
            &run.options,
            id,
            96,
        )
    };
    let (p0, h0) = prove(0);
    let (p1, h1) = prove(1);
    let plan0 = range_plan(&run.elf, &run.opts, &run.format, &p0, &h0);
    let plan1 = range_plan(&run.elf, &run.opts, &run.format, &p1, &h1);
    let l0 = range_leaf(&plan0, &p0, &h0, LeafChecks::ALL);
    let l1 = range_leaf(&plan1, &p1, &h1, LeafChecks::ALL);
    let statements = [p0.statement().to_owned(), p1.statement().to_owned()];
    let cut = h0.exit.clone();
    let file = small_pair_file(
        [&plan0, &plan1],
        [&l0, &l1],
        [&statements[0], &statements[1]],
        &cut,
    );
    let verify = |elf: &[u8], expected: &[u8], file: &[u8], c: ProofCompression| {
        cj::verify_pair_file(elf, expected, file, c)
    };
    let t = std::time::Instant::now();
    let honest = verify(&run.elf, &run.output, &file, ProofCompression::Four);
    eprintln!(
        "CLOSEDR FILE small: {} bytes, verify {:?} in {:.2}s",
        file.len(),
        honest,
        t.elapsed().as_secs_f64()
    );
    assert_eq!(honest, Ok(()));

    // The streamed join's file (J3c: leaves in pieces, the join landed from
    // them) verifies by the same verifier (review L2).
    let (streamed, _) = streamed_pair_run(
        [&plan0, &plan1],
        [&p0, &p1],
        [&statements[0], &statements[1]],
        &cut,
        crate::lfm::cluster_levels::JoinFormat::compression(ProofCompression::Four),
        crate::block_whir::cluster::stages::Clock::default(),
    );
    let verdict = verify(&run.elf, &run.output, &streamed, ProofCompression::Four);
    eprintln!(
        "CLOSEDR FILE small streamed: {} bytes, verify {verdict:?}",
        streamed.len()
    );
    assert_eq!(verdict, Ok(()));

    // The file's head re-written with other statements or another cut.
    let head_len = cj::pair_file_head(
        ProofCompression::Four,
        [&statements[0], &statements[1]],
        &cut,
    )
    .unwrap()
    .len();
    let rehead = |s: [&crate::block_whir::OwnedBlockStatement; 2], cut: &[u32]| {
        let mut out = cj::pair_file_head(ProofCompression::Four, s, cut).unwrap();
        out.extend_from_slice(&file[head_len..]);
        out
    };
    let mut probes: Vec<(&str, Result<(), String>)> = Vec::new();
    let mut flipped = run.output.clone();
    flipped[0] ^= 1;
    probes.push((
        "an output byte",
        verify(&run.elf, &flipped, &file, ProofCompression::Four),
    ));
    let (mut a, mut b) = (statements[0].clone(), statements[1].clone());
    let byte = a.public_output.pop().expect("range 0 commits");
    b.public_output.insert(0, byte);
    probes.push((
        "the output split moved by one",
        verify(
            &run.elf,
            &run.output,
            &rehead([&a, &b], &cut),
            ProofCompression::Four,
        ),
    ));
    probes.push((
        "a truncated ELF",
        verify(
            &run.elf[..run.elf.len() / 2],
            &run.output,
            &file,
            ProofCompression::Four,
        ),
    ));
    probes.push((
        "the leaves swapped",
        verify(
            &run.elf,
            &run.output,
            &rehead([&statements[1], &statements[0]], &cut),
            ProofCompression::Four,
        ),
    ));
    let mut other = cut.clone();
    other[5] ^= 1;
    probes.push((
        "a cut register changed (headers other than the leaves')",
        verify(
            &run.elf,
            &run.output,
            &rehead([&statements[0], &statements[1]], &other),
            ProofCompression::Four,
        ),
    ));
    let mut swapped = statements[1].clone();
    let last = swapped.groups.len() - 1;
    assert!(
        swapped.groups[last].len() >= 2,
        "two EDGE tables in one group"
    );
    swapped.groups[last].swap(0, 1);
    probes.push((
        "range 1's EDGE tables out of order",
        verify(
            &run.elf,
            &run.output,
            &rehead([&statements[0], &swapped], &cut),
            ProofCompression::Four,
        ),
    ));
    let mut pages = statements[0].clone();
    pages.runtime_page_ranges = vec![crate::RuntimePageRange {
        base: 0x1000_0000,
        count: 1 << 40,
    }];
    let t = std::time::Instant::now();
    probes.push((
        "range 0's runtime pages past the cap",
        verify(
            &run.elf,
            &run.output,
            &rehead([&pages, &statements[1]], &cut),
            ProofCompression::Four,
        ),
    ));
    let caps = t.elapsed().as_secs_f64();
    probes.push((
        "another compression",
        verify(&run.elf, &run.output, &file, ProofCompression::Three),
    ));
    let mut bad = file.clone();
    let at = bad.len() - 100;
    bad[at] ^= 1;
    probes.push((
        "a proof byte",
        verify(&run.elf, &run.output, &bad, ProofCompression::Four),
    ));
    for (what, verdict) in &probes {
        eprintln!("CLOSEDR FILE small probe {what}: {verdict:?}");
    }
    eprintln!("CLOSEDR FILE small: the page-cap probe refused in {caps:.3}s");
    for (what, verdict) in probes {
        assert!(verdict.is_err(), "{what} must be refused");
    }
}

/// ★ Piece 5 C2, J4 on a real block: the pair file at `CLOSEDR_PAIR_FILE`
/// verified for `CLOSEDR_ELF` and the output of its run on `CLOSEDR_INPUT`
/// (executed here), twice; then as another output (a changed byte) refused.
/// Prints the verify seconds and the process's peak RSS.
#[test]
fn closedr_real_file_verify() {
    use crate::lfm::last_level::ProofCompression;
    let (Some(file), Some(elf), Some(input)) = (
        std::env::var_os("CLOSEDR_PAIR_FILE"),
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
    ) else {
        eprintln!(
            "CLOSEDR FILE real: CLOSEDR_PAIR_FILE / CLOSEDR_ELF / CLOSEDR_INPUT unset, skipped"
        );
        return;
    };
    let file = std::fs::read(file).expect("the file");
    let elf = std::fs::read(elf).expect("the ELF");
    let input = std::fs::read(input).expect("the input");
    let program = Elf::load(&elf).expect("the ELF loads");
    let output = executor::vm::execution::Executor::new(&program, input)
        .expect("the executor")
        .run()
        .expect("the run")
        .return_values
        .memory_values;
    let peak = || {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM"))
                    .map(str::to_string)
            })
            .unwrap_or_default()
    };
    for k in 0..2 {
        let t = std::time::Instant::now();
        let verdict = cj::verify_pair_file(&elf, &output, &file, ProofCompression::Four);
        eprintln!(
            "CLOSEDR FILE real verify run {k}: {verdict:?} in {:.2}s, {} bytes, {}",
            t.elapsed().as_secs_f64(),
            file.len(),
            peak()
        );
        assert_eq!(verdict, Ok(()));
    }
    let mut other = output.clone();
    let last = other.len() - 1;
    other[last] ^= 1;
    let verdict = cj::verify_pair_file(&elf, &other, &file, ProofCompression::Four);
    eprintln!("CLOSEDR FILE real as another output: {verdict:?}");
    assert!(verdict.is_err());
}

/// ★ Piece 5 C2, J5 (one machine's side): range `CLOSEDR_LEVELS_PART` (0 or
/// 1) cut at `CLOSEDR_CUT` proved by the levels driver to its leaf
/// (`closedr_join::prove_range_leaf_levels`), `CLOSEDR_REPEAT` times. Prints
/// the base's end and level 1's execute, fill, prove and end (seconds from
/// the prove's start) and writes the statement, the header and the leaf's
/// proof (rkyv) to `CLOSEDR_OUT` for the coordinator's join
/// ([`closedr_pair_files_join`]).
#[test]
fn closedr_range_leaf_part() {
    let (Some(part), Some(elf), Some(input), Some(cut)) = (
        std::env::var("CLOSEDR_LEVELS_PART").ok(),
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
        std::env::var("CLOSEDR_CUT").ok(),
    ) else {
        eprintln!(
            "CLOSEDR LEAF part: CLOSEDR_LEVELS_PART / CLOSEDR_ELF / CLOSEDR_INPUT / CLOSEDR_CUT unset, skipped"
        );
        return;
    };
    let elf = std::fs::read(elf).expect("the ELF");
    let input = std::fs::read(input).expect("the input");
    let id: u8 = part.parse().expect("0 or 1");
    let cut: usize = cut.parse().expect("a cycle count");
    let repeat: usize = std::env::var("CLOSEDR_REPEAT")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(1);
    let _guard = lock();
    for run in 0..repeat {
        closedr::set(None);
        closedr::set_prover_range(Some(closedr::ProverRange { id, cut }));
        let t = std::time::Instant::now();
        let proved = cj::prove_range_leaf_levels(&elf, &input);
        let wall = t.elapsed().as_secs_f64();
        let header = closedr::get();
        closedr::set_prover_range(None);
        closedr::set(None);
        let (levels, _child, layout) =
            proved.unwrap_or_else(|e| panic!("range {id} run {run}: {e}"));
        let l = &levels.times.levels[0];
        eprintln!(
            "CLOSEDR LEAF part {id} run {run}: wall {wall:.2}s · base end {:.2}s · L1 exec {:.2}->{:.2} fill {:.2} prove {:.2} end {:.2} · base end -> leaf end {:.2}s · {} groups, EDGE {:?}, {} words",
            levels.times.base,
            l.execute_from,
            l.executed,
            l.fill,
            l.prove,
            l.end,
            l.end - levels.times.base,
            levels.plan.num_groups(),
            levels.plan.edge_groups(),
            layout.total()
        );
        if let Some(out) = std::env::var_os("CLOSEDR_OUT") {
            let out = std::path::PathBuf::from(out);
            std::fs::create_dir_all(&out).unwrap();
            let write = |name: &str, bytes: &[u8]| std::fs::write(out.join(name), bytes).unwrap();
            write(
                "statement.bin",
                &rkyv::to_bytes::<rkyv::rancor::Error>(&levels.base_proof.statement().to_owned())
                    .unwrap(),
            );
            write(
                "header.bin",
                &rkyv::to_bytes::<rkyv::rancor::Error>(header.as_ref().expect("a header")).unwrap(),
            );
            write(
                "leaf.bin",
                &rkyv::to_bytes::<rkyv::rancor::Error>(&levels.proofs[0]).unwrap(),
            );
        }
    }
}

/// ★ Piece 5 C2, J5 (the coordinator's side, from files): the two ranges'
/// statements, headers and leaf proofs from `CLOSEDR_DIR0` / `CLOSEDR_DIR1`
/// ([`closedr_range_leaf_part`]); the leaves' children derived here, the join
/// and the wrap proved (the join not streamed: its seconds after both
/// proofs are in), the file written to `CLOSEDR_OUT` and verified for
/// `CLOSEDR_ELF` and the run's output on `CLOSEDR_INPUT`.
#[test]
fn closedr_pair_files_join() {
    use crate::lfm::last_level::ProofCompression;
    let (Some(d0), Some(d1), Some(elf), Some(input)) = (
        std::env::var_os("CLOSEDR_DIR0"),
        std::env::var_os("CLOSEDR_DIR1"),
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var_os("CLOSEDR_INPUT"),
    ) else {
        eprintln!(
            "CLOSEDR PAIR files: CLOSEDR_DIR0 / CLOSEDR_DIR1 / CLOSEDR_ELF / CLOSEDR_INPUT unset, skipped"
        );
        return;
    };
    let elf = std::fs::read(elf).expect("the ELF");
    let input = std::fs::read(input).expect("the input");
    let _guard = lock();
    let (format, opts, _) = crate::lfm::levels::default_block_base().expect("the default base");
    let read = |dir: &std::ffi::OsStr, name: &str| {
        std::fs::read(std::path::Path::new(dir).join(name)).expect(name)
    };
    let mut plans = Vec::new();
    let mut leaves = Vec::new();
    let mut statements = Vec::new();
    let mut cut = Vec::new();
    for (r, dir) in [d0, d1].iter().enumerate() {
        let statement: crate::block_whir::OwnedBlockStatement =
            rkyv::from_bytes::<_, rkyv::rancor::Error>(&read(dir, "statement.bin")).unwrap();
        let header: RangeHeader =
            rkyv::from_bytes::<_, rkyv::rancor::Error>(&read(dir, "header.bin")).unwrap();
        let proof: crate::lfm::wlfm::WlfmProof =
            rkyv::from_bytes::<_, rkyv::rancor::Error>(&read(dir, "leaf.bin")).unwrap();
        assert_eq!(usize::from(header.id), r);
        if r == 0 {
            cut = header.exit.clone();
        }
        let t = std::time::Instant::now();
        let plan = closedr::with_header(Some(&header), || {
            crate::lfm::levels::level_plan_measured(
                &elf,
                &opts,
                &format,
                statement.view(),
                None,
                false,
            )
        })
        .expect("the plan");
        let layout = RangeLayout::of(&plan);
        let (program, _) = cj::range_leaf_program(&plan, Default::default()).expect("the leaf");
        let level = crate::lfm::levels::build_level_bound(
            program,
            crate::lfm::levels::level_rounds(&plan),
            false,
            (crate::lfm::levels::LevelStop::DEFAULT, 1),
            crate::lfm::last_level::LastLevel::pinned(),
            Some(cj::leaf_bound(&plan, r as u8)),
        )
        .expect("the leaf's build");
        eprintln!(
            "CLOSEDR PAIR files: range {r}'s plan and leaf build {:.2}s",
            t.elapsed().as_secs_f64()
        );
        leaves.push((cj::range_child(&layout, &level.build), proof, layout));
        plans.push(plan);
        statements.push(statement);
    }
    assert_eq!(
        edge_words(&leaves[0]),
        edge_words(&leaves[1]),
        "the EDGE words agree"
    );
    let clock = crate::block_whir::cluster::stages::Clock::reference();
    let format = crate::lfm::cluster_levels::JoinFormat::compression(ProofCompression::Four);
    let children = [leaves[0].0.clone(), leaves[1].0.clone()];
    let layouts = [leaves[0].2.clone(), leaves[1].2.clone()];
    let level = cj::build_range_join([&plans[0], &plans[1]], &children, &layouts, format, clock)
        .expect("the join builds");
    let t = std::time::Instant::now();
    let (proof, points, streamed) = cj::prove_range_join(
        &level,
        &children,
        [leaves[0].1.clone(), leaves[1].1.clone()],
        format,
        clock,
    )
    .expect("the join proves");
    let joined = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let file = cj::prove_pair_wrap(
        [&plans[0], &plans[1]],
        &layouts,
        [&statements[0], &statements[1]],
        &cut,
        ProofCompression::Four,
        (
            level,
            proof,
            crate::lfm::cluster_levels::JoinPoints::ready(points),
            streamed,
        ),
        clock,
    )
    .expect("the wrap proves");
    let wrapped = t.elapsed().as_secs_f64();
    if let Some(out) = std::env::var_os("CLOSEDR_OUT") {
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(std::path::Path::new(&out).join("pair.file"), &file).unwrap();
    }
    let program = Elf::load(&elf).expect("the ELF loads");
    let output = executor::vm::execution::Executor::new(&program, input)
        .expect("the executor")
        .run()
        .expect("the run")
        .return_values
        .memory_values;
    let t = std::time::Instant::now();
    let verdict = cj::verify_pair_file(&elf, &output, &file, ProofCompression::Four);
    eprintln!(
        "CLOSEDR PAIR files: join {joined:.2}s (not streamed), wrap + file {wrapped:.2}s, file {} bytes, verify {verdict:?} in {:.2}s",
        file.len(),
        t.elapsed().as_secs_f64()
    );
    assert_eq!(verdict, Ok(()));
}

fn token_from_env() -> [u8; 32] {
    let hex = std::env::var("CLOSEDR_TOKEN").expect("CLOSEDR_TOKEN (64 hex digits)");
    assert_eq!(hex.len(), 64, "CLOSEDR_TOKEN is 64 hex digits");
    let mut token = [0u8; 32];
    for (i, byte) in token.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
    }
    token
}

/// ★ Piece 6, the resident pair's worker: listens on `CLOSEDR_LISTEN`
/// (token `CLOSEDR_TOKEN`, guest `CLOSEDR_ELF`) and proves range 1 of
/// `CLOSEDR_RUNS` jobs on one coordinator link
/// (`cluster::closedr_pair::serve`).
#[test]
fn closedr_pair_worker() {
    let (Some(listen), Some(elf)) = (
        std::env::var("CLOSEDR_LISTEN").ok(),
        std::env::var_os("CLOSEDR_ELF"),
    ) else {
        eprintln!("CLOSEDR PAIR worker: CLOSEDR_LISTEN / CLOSEDR_ELF unset, skipped");
        return;
    };
    let elf = std::fs::read(elf).expect("the ELF");
    let runs: usize = std::env::var("CLOSEDR_RUNS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(1);
    let _guard = lock();
    crate::block_whir::cluster::closedr_pair::serve(
        listen.parse().expect("an address"),
        &token_from_env(),
        &elf,
        runs,
    )
    .unwrap_or_else(|e| panic!("the worker: {e}"));
}

/// ★ Piece 6, the resident pair's coordinator: one link to the worker at
/// `CLOSEDR_WORKER`, then each `input:cut` of `CLOSEDR_SERIES` (spaces
/// between) proved by the pair (range 0 here, range 1 on the worker, the
/// join streamed from both leaves, the wrap), the file written under
/// `CLOSEDR_OUT` and verified (`verify_pair_file`, outside the wall) for
/// `CLOSEDR_ELF` and the run's output. Prints the wall and the phases.
#[test]
fn closedr_pair_coordinator() {
    use crate::lfm::last_level::ProofCompression;
    let (Some(worker), Some(elf), Some(series)) = (
        std::env::var("CLOSEDR_WORKER").ok(),
        std::env::var_os("CLOSEDR_ELF"),
        std::env::var("CLOSEDR_SERIES").ok(),
    ) else {
        eprintln!(
            "CLOSEDR PAIR coordinator: CLOSEDR_WORKER / CLOSEDR_ELF / CLOSEDR_SERIES unset, skipped"
        );
        return;
    };
    let elf = std::fs::read(elf).expect("the ELF");
    let _guard = lock();
    let program = Elf::load(&elf).expect("the ELF loads");
    // Each block executed once first (outside every wall): its output for the
    // verify and its cycles for an `auto` cut (`CLOSEDR_CUT_FRAC` of the
    // cycles, default 0.5, in whole CPU tables of 2^21 rows).
    let frac: f64 = std::env::var("CLOSEDR_CUT_FRAC")
        .ok()
        .and_then(|f| f.parse().ok())
        .unwrap_or(0.5);
    let blocks: Vec<(String, Vec<u8>, usize, Vec<u8>)> = series
        .split_whitespace()
        .map(|item| {
            let (path, cut) = item.rsplit_once(':').expect("input:cut");
            let input = std::fs::read(path).expect("the input");
            let result = executor::vm::execution::Executor::new(&program, input.clone())
                .expect("the executor")
                .run()
                .expect("the run");
            let cycles = result.logs.len();
            let output = result.return_values.memory_values;
            let cut = match cut {
                "auto" => ((cycles as f64 * frac / (1u64 << 21) as f64).round() as usize) << 21,
                cut => cut.parse().expect("a cycle count"),
            };
            let name = std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            eprintln!(
                "CLOSEDR PAIR block {name}: {cycles} cycles, cut {cut} ({} CPU tables, {:.1} %)",
                cut >> 21,
                100.0 * cut as f64 / cycles as f64
            );
            (name, input, cut, output)
        })
        .collect();
    let pair = crate::block_whir::cluster::closedr_pair::PairCoordinator::connect(
        worker.parse().expect("an address"),
        &token_from_env(),
        &elf,
    )
    .unwrap_or_else(|e| panic!("the link: {e}"));
    let mut failures = 0;
    for (k, (name, input, cut, output)) in blocks.iter().enumerate() {
        let cut = *cut;
        let run = pair.prove(input, cut);
        let run = match run {
            Ok(run) => run,
            Err(e) => {
                eprintln!("CLOSEDR PAIR SERIES {k}: {name} FAILED: {e}");
                failures += 1;
                continue;
            }
        };
        let w = &run.worker;
        let tail = run.proof_in_unix_ms as i64 - w.proof_sent_unix_ms as i64;
        let marks = run
            .marks
            .iter()
            .map(|(m, t)| format!("{m} {t:.2}"))
            .collect::<Vec<_>>()
            .join(" · ");
        eprintln!(
            "CLOSEDR PAIR SERIES {k}: {name} cut {cut} · wall {:.3}s · file {} B · link tail (worker proof sent -> in, two clocks) {tail} ms · coordinator [{marks}] · worker [input in {:.2} · base end {:.2} · L1 exec {:.2}->{:.2} prove {:.2} · leaf end {:.2} · artifacts sent {:.2} · proof sent {:.2} · {} pieces {} B · proof {} B · job at unix {} ms]",
            run.wall,
            run.file.len(),
            w.input_in,
            w.base_end,
            w.leaf_exec_from,
            w.leaf_executed,
            w.leaf_prove,
            w.leaf_end,
            w.artifacts_sent,
            w.proof_sent,
            w.pieces,
            w.piece_bytes,
            w.proof_bytes,
            w.job_unix_ms,
        );
        if let Some(out) = std::env::var_os("CLOSEDR_OUT") {
            let dir = std::path::Path::new(&out).join(format!("{k:02}-{name}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("pair.file"), &run.file).unwrap();
        }
        let t = std::time::Instant::now();
        let verdict = cj::verify_pair_file(&elf, output, &run.file, ProofCompression::Four);
        eprintln!(
            "CLOSEDR PAIR SERIES {k}: {name} verify {verdict:?} in {:.2}s",
            t.elapsed().as_secs_f64()
        );
        if verdict.is_err() {
            failures += 1;
        }
    }
    assert_eq!(failures, 0, "every block proved and verified");
}
