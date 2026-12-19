//! Execution and trace fill shared by the BLAKE3 W-LFM levels.

use std::cell::Cell;
use std::time::Instant;

use crate::tables::types::{BusId, GoldilocksExtension as E, GoldilocksField};
use math::field::element::FieldElement;
use math::field::traits::IsPrimeField;
use stark::proof::options::ProofOptions;

use super::compiler::LfmProgram;
use super::executor::LfmExecution;
use super::hash::HasherKind;
use super::trace::LfmTraces;
use super::word::LfmWord;

/// The three phases of a prove, in seconds: the LFM interpreter, the chip
/// trace fill, and `multi_prove`.
///
/// ★ RECORDED, NOT PRINTED. This file is a production path — every shipped
/// prove goes through [`lfm_prove`] — so a `println!` beside the three
/// statements would put a timing line on the stdout of everything that proves,
/// which the rest of the module deliberately does not do (its one diagnostic is
/// a `log::info!`). The driver that wants the split takes it and prints it
/// beside the stage label it already holds.
///
/// ⇒ Two things fall out of recording instead of printing, and both are why it
/// is worth the extra type. A stage LOADED from cache did not prove, so
/// [`take_prove_split`] returns `None` and the driver prints nothing rather
/// than reprinting the previous stage's numbers. And the cell is PER-THREAD,
/// so when sibling proofs run concurrently each worker fills and reads its own
/// — a shared print would emit unattributable lines the moment a second proof
/// is in flight.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProveSplit {
    /// `execute` — the LFM interpreter's walk over the program.
    pub execute: f64,
    /// `build_traces` — the chip trace fill.
    pub fill: f64,
    /// `prove_traces_with_hasher` — AIR construction, the transcript and
    /// `multi_prove` itself, NET of any wait for the card.
    ///
    /// ⛔ Net on purpose. Gross, this field absorbs however long a sibling held
    /// the card, so the same work reads differently at one worker and at two
    /// and the arms stop being comparable — which is exactly what a scheduling
    /// A/B needs them to be.
    pub multi_prove: f64,
    /// Seconds spent BLOCKED waiting for the card before `multi_prove` began.
    /// Zero whenever the permit is inert, so a serial line is unchanged.
    pub permit_wait: f64,
    /// The phases INSIDE `execute`. Carried beside it rather than folded into
    /// it: a lever that moves one phase and not another cannot be read off their
    /// sum, which is the lesson the three fields above were split out for in the
    /// first place.
    pub exec: super::executor::ExecSplit,
}

thread_local! {
    static LAST_PROVE_SPLIT: Cell<Option<ProveSplit>> = const { Cell::new(None) };
    static LAST_FILL_SPLIT: Cell<Option<(f64, f64)>> = const { Cell::new(None) };
    static LAST_LEAN_PARTS: Cell<Option<(f64, f64)>> = const { Cell::new(None) };
}

/// Take the most recent executed fill's lean part ON THIS THREAD, split,
/// clearing it: the seconds of the lean BLAKE3 tables (rounds, heads, byte
/// table), then of the one-output selects' and the cap tables'. `None` when
/// nothing filled here since the last take.
pub fn take_lean_parts() -> Option<(f64, f64)> {
    LAST_LEAN_PARTS.with(|c| c.take())
}

/// Take the most recent executed fill's split ON THIS THREAD, clearing it:
/// the seconds of the fixed chip set's traces, then of the lean BLAKE3
/// tables'. `None` when nothing filled here since the last take.
pub fn take_fill_split() -> Option<(f64, f64)> {
    LAST_FILL_SPLIT.with(|c| c.take())
}

/// Take the split of the most recent prove ON THIS THREAD, clearing it.
///
/// `None` when nothing has proved on this thread since the last take. A caller
/// that prints on `Some` therefore stays silent for a cached stage, which is
/// the reading it wants: a line that appears is a prove that happened.
pub fn take_prove_split() -> Option<ProveSplit> {
    LAST_PROVE_SPLIT.with(|c| c.take())
}

/// Record `split` as this thread's most recent prove: what a prover other than
/// the STARK one (the W-LFM one, `wlfm`) reports through [`take_prove_split`].
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn record_prove_split(split: ProveSplit) {
    LAST_PROVE_SPLIT.with(|c| c.set(Some(split)));
}

/// A program executed and its traces filled: everything [`lfm_prove`] does
/// before the card, held for [`LfmFilled::prove`].
///
/// Split out so a driver can run the host phase while the program's artifacts
/// are still being built (they hold the card; the execution and the fill do
/// not read them). The two halves are [`lfm_prove_with_residency`] cut in
/// two, in the same order, on whatever thread calls each.
pub(crate) struct LfmFilled {
    traces: LfmTraces,
    public_words: Vec<(u32, LfmWord)>,
    hasher: HasherKind,
    execute_secs: f64,
    fill_secs: f64,
    exec_split: super::executor::ExecSplit,
    /// The program's lean BLAKE3 tables, filled: the block prover's (W-LFM).
    /// Present refuses the STARK prove.
    b3l: Option<super::b3l_tables::B3lTraces>,
    /// The chips held as their records (the W-LFM prover's, under its
    /// chip-records knob), their own tables in `traces` empty. Present refuses
    /// the STARK prove.
    chips: Option<super::chip_records::LfmChipValues>,
    /// The lean round tables came from a prefill made beside the execution.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    lean_prefilled: bool,
}

/// Fill an already executed program without holding chips as records.
#[cfg(test)]
pub(crate) fn lfm_fill_executed_under(
    program: &LfmProgram,
    execution: LfmExecution,
    hasher: HasherKind,
    execute_secs: f64,
) -> LfmFilled {
    lfm_fill_executed_holding(program, execution, hasher, execute_secs, false)
}

/// [`lfm_fill_executed_under`] with, when `hold_chips` (the W-LFM prover's
/// chip-records knob), the chips it can hold as records
/// kept as the executor's records instead of filled
/// ([`super::chip_records::LfmChipValues`]): their tables in the traces are
/// empty, and only the W-LFM prove takes the result.
pub(crate) fn lfm_fill_executed_holding(
    program: &LfmProgram,
    execution: LfmExecution,
    hasher: HasherKind,
    execute_secs: f64,
    hold_chips: bool,
) -> LfmFilled {
    lfm_fill_executed_prefilled(program, execution, hasher, execute_secs, hold_chips, None)
}

/// [`lfm_fill_executed_holding`] with, when `lean` is given, the lean round
/// tables' work already done beside the execution
/// ([`super::b3l_tables::LeanFillBeside`]): the round chunks are held as
/// those records and only the head chunks and the byte table are filled here
/// ([`super::b3l_tables::build_b3l_traces_prefilled`]). A prefill the tables
/// cannot take falls back to the usual fill; [`LfmFilled::lean_prefilled`]
/// says which ran.
pub(crate) fn lfm_fill_executed_prefilled(
    program: &LfmProgram,
    execution: LfmExecution,
    hasher: HasherKind,
    execute_secs: f64,
    hold_chips: bool,
    lean: Option<super::b3l_tables::LeanPrefilled>,
) -> LfmFilled {
    lfm_fill_executed_parts(
        program,
        execution,
        hasher,
        execute_secs,
        hold_chips,
        lean,
        false,
    )
}

/// [`lfm_fill_executed_prefilled`] with, when `at_once` (the levels'
/// `levels::fill_parts`), its three parts run at the same time on
/// threads of their own: the fixed chip set's traces on this thread, the lean
/// BLAKE3 tables on one, the one-output selects' and the cap tables on
/// another. Each part reads records of its own (the chips' traces read none
/// of the lean records), so the same tables from the same records: the same
/// [`LfmFilled`]. A part that panics panics here, at the join, as it does
/// today in series. The split stamps keep their meaning: the chips' seconds
/// and the fill's past them; the lean tables' and the selects' and caps' own.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lfm_fill_executed_parts(
    program: &LfmProgram,
    execution: LfmExecution,
    hasher: HasherKind,
    execute_secs: f64,
    hold_chips: bool,
    lean: Option<super::b3l_tables::LeanPrefilled>,
    at_once: bool,
) -> LfmFilled {
    if at_once {
        return lfm_fill_parts_at_once(program, execution, hasher, execute_secs, hold_chips, || {
            lean
        });
    }
    let LfmExecution {
        mut records,
        public_words,
        memory,
        split: exec_split,
    } = execution;
    // The lean BLAKE3 records fill their own tables (the block prover's);
    // the fixed chip set's traces are built from the rest.
    let b3l_records = core::mem::take(&mut records.b3l);
    let b2l_records = core::mem::take(&mut records.b2l);
    // The final write-once array: 32 bytes per address, a few hundred MB for a
    // wrap. It is a diagnostic surface for tests — nothing on the proving path
    // reads it — so held to the end of this scope it would stay live through the
    // fill AND the whole device phase, on every worker at once, for nothing.
    drop(memory);

    let t = Instant::now();
    let chips = hold_chips.then(|| super::chip_records::LfmChipValues::take(&mut records));
    let traces = match chips {
        Some(_) => super::trace::build_traces_chips_held(program, &records),
        None => super::trace::build_traces(program, &records),
    };
    let chips_secs = t.elapsed().as_secs_f64();
    let t_lean = Instant::now();
    let prefilled =
        lean.and_then(|p| super::b3l_tables::build_b3l_traces_prefilled(program, &b3l_records, p));
    let lean_prefilled = prefilled.is_some();
    let b3l = prefilled.or_else(|| super::b3l_tables::build_b3l_traces(program, &b3l_records));
    drop(b3l_records);
    let mut b3l = super::b3l_tables::add_b2l_traces(
        b3l,
        program,
        &b2l_records,
        super::b3l_tables::fill_hold(),
    );
    drop(b2l_records);
    let tables_secs = t_lean.elapsed().as_secs_f64();
    // The one-output selects ride the lean tables (only a program with
    // compressions has them).
    let mux_records = core::mem::take(&mut records.mux);
    let cap_records = core::mem::take(&mut records.cap);
    let read_records = core::mem::take(&mut records.cap_read);
    if let Some(lean) = b3l.as_mut() {
        lean.muxes = super::b3l_tables::build_mux_tables(program, &mux_records);
        (lean.caps, lean.cap_reads) =
            super::b3l_tables::build_cap_tables(program, &cap_records, &read_records);
    } else {
        assert!(
            mux_records.is_empty() && cap_records.is_empty() && read_records.is_empty(),
            "one-output selects or cap reads in a program with no lean compression"
        );
    }
    drop((mux_records, cap_records, read_records));
    let fill_secs = t.elapsed().as_secs_f64();
    LAST_FILL_SPLIT.with(|c| c.set(Some((chips_secs, fill_secs - chips_secs))));
    LAST_LEAN_PARTS.with(|c| {
        c.set(Some((
            tables_secs,
            (fill_secs - chips_secs - tables_secs).max(0.0),
        )))
    });
    // Same reason, larger: the records are what the fill consumes, and they are
    // dead the moment it returns. The traces it produced are the live set from
    // here on; holding the records as well doubles the values through the card
    // phase.
    drop(records);
    LfmFilled {
        traces,
        public_words,
        hasher,
        execute_secs,
        fill_secs,
        exec_split,
        b3l,
        chips,
        lean_prefilled,
    }
}

/// Design A15: [`lfm_fill_executed_parts`]' parts at once with the lean prefill handed in
/// late: `lean` runs on the lean part's thread (a join of the prefill made beside the
/// execution), so its wait overlaps the chips' traces. The same tables from the same records.
pub(crate) fn lfm_fill_executed_parts_lean_late(
    program: &LfmProgram,
    execution: LfmExecution,
    hasher: HasherKind,
    execute_secs: f64,
    hold_chips: bool,
    lean: impl FnOnce() -> Option<super::b3l_tables::LeanPrefilled> + Send,
) -> LfmFilled {
    lfm_fill_parts_at_once(program, execution, hasher, execute_secs, hold_chips, lean)
}

/// [`lfm_fill_executed_parts`]' three parts at once. The lean records are
/// taken before the chips' traces are built (they read none of them); the
/// holding the lean tables take is read on this thread, where a test's
/// override lives ([`super::b3l_tables::fill_hold`]).
fn lfm_fill_parts_at_once(
    program: &LfmProgram,
    execution: LfmExecution,
    hasher: HasherKind,
    execute_secs: f64,
    hold_chips: bool,
    lean: impl FnOnce() -> Option<super::b3l_tables::LeanPrefilled> + Send,
) -> LfmFilled {
    use super::b3l_tables::{
        build_b3l_traces_held, build_b3l_traces_prefilled, build_cap_tables, build_mux_tables,
        fill_hold,
    };
    let LfmExecution {
        mut records,
        public_words,
        memory,
        split: exec_split,
    } = execution;
    let b3l_records = core::mem::take(&mut records.b3l);
    let b2l_records = core::mem::take(&mut records.b2l);
    let mux_records = core::mem::take(&mut records.mux);
    let cap_records = core::mem::take(&mut records.cap);
    let read_records = core::mem::take(&mut records.cap_read);
    // As in series: a diagnostic surface nothing on the proving path reads.
    drop(memory);
    let selects_empty = mux_records.is_empty() && cap_records.is_empty() && read_records.is_empty();
    // A program with no compression has no lean tables (both builders return
    // `None` at zero rows): its selects and caps are not built, only checked
    // absent, as in series.
    let has_lean = program.groups.b3l.real_rows > 0 || program.groups.b2l.real_rows > 0;
    let hold = fill_hold();
    // A part's panic is resumed here, as the same panic in series would be.
    fn joined<T>(h: std::thread::ScopedJoinHandle<'_, T>) -> T {
        h.join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }
    let t = Instant::now();
    let (traces, chips, chips_secs, (b3l, lean_prefilled, tables_secs), selects) =
        std::thread::scope(|scope| {
            let lean_part = scope.spawn(move || {
                let t = Instant::now();
                let prefilled =
                    lean().and_then(|p| build_b3l_traces_prefilled(program, &b3l_records, p));
                let lean_prefilled = prefilled.is_some();
                let b3l = prefilled.or_else(|| build_b3l_traces_held(program, &b3l_records, hold));
                drop(b3l_records);
                let b3l = super::b3l_tables::add_b2l_traces(b3l, program, &b2l_records, hold);
                drop(b2l_records);
                (b3l, lean_prefilled, t.elapsed().as_secs_f64())
            });
            let selects_part = has_lean.then(|| {
                scope.spawn(move || {
                    let t = Instant::now();
                    let muxes = build_mux_tables(program, &mux_records);
                    let (caps, cap_reads) = build_cap_tables(program, &cap_records, &read_records);
                    drop((mux_records, cap_records, read_records));
                    (muxes, caps, cap_reads, t.elapsed().as_secs_f64())
                })
            });
            let t = Instant::now();
            let chips = hold_chips.then(|| super::chip_records::LfmChipValues::take(&mut records));
            let traces = match chips {
                Some(_) => super::trace::build_traces_chips_held(program, &records),
                None => super::trace::build_traces(program, &records),
            };
            let chips_secs = t.elapsed().as_secs_f64();
            // The chips' records are dead once their traces exist.
            drop(records);
            let lean = joined(lean_part);
            let selects = selects_part.map(joined);
            (traces, chips, chips_secs, lean, selects)
        });
    let mut b3l = b3l;
    let selects_secs = match (b3l.as_mut(), selects) {
        (Some(lean), Some((muxes, caps, cap_reads, secs))) => {
            lean.muxes = muxes;
            (lean.caps, lean.cap_reads) = (caps, cap_reads);
            secs
        }
        _ => {
            assert!(
                selects_empty,
                "one-output selects or cap reads in a program with no lean compression"
            );
            0.0
        }
    };
    let fill_secs = t.elapsed().as_secs_f64();
    LAST_FILL_SPLIT.with(|c| c.set(Some((chips_secs, (fill_secs - chips_secs).max(0.0)))));
    LAST_LEAN_PARTS.with(|c| c.set(Some((tables_secs, selects_secs))));
    LfmFilled {
        traces,
        public_words,
        hasher,
        execute_secs,
        fill_secs,
        exec_split,
        b3l,
        chips,
        lean_prefilled,
    }
}

impl LfmFilled {
    #[cfg(feature = "parallel")]
    pub(crate) fn execute_and_fill_secs(&self) -> (f64, f64) {
        (self.execute_secs, self.fill_secs)
    }

    /// Whether the lean round tables came from a prefill made beside the
    /// execution ([`lfm_fill_executed_prefilled`]).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn lean_prefilled(&self) -> bool {
        self.lean_prefilled
    }

    /// The program's lean BLAKE3 tables, moved out (the W-LFM prover's).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn take_b3l(&mut self) -> Option<super::b3l_tables::B3lTraces> {
        self.b3l.take()
    }

    /// The chips held as their records, moved out (the W-LFM prover's).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn take_chips(&mut self) -> Option<super::chip_records::LfmChipValues> {
        self.chips.take()
    }

    /// The words the execution published, in emission order: what the next
    /// level's arena starts with.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn public_words(&self) -> &[(u32, LfmWord)] {
        &self.public_words
    }

    /// The chips held as their records, for the levels' upload tally.
    pub(crate) fn chips(&self) -> Option<&super::chip_records::LfmChipValues> {
        self.chips.as_ref()
    }

    /// The program's lean BLAKE3 tables, for a test that corrupts one.
    #[cfg(test)]
    pub(crate) fn b3l_mut(&mut self) -> Option<&mut super::b3l_tables::B3lTraces> {
        self.b3l.as_mut()
    }

    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn into_parts(
        self,
    ) -> (
        LfmTraces,
        Vec<(u32, LfmWord)>,
        HasherKind,
        f64,
        f64,
        super::executor::ExecSplit,
    ) {
        (
            self.traces,
            self.public_words,
            self.hasher,
            self.execute_secs,
            self.fill_secs,
            self.exec_split,
        )
    }
}

/// The buses the verifier balances against public terms (the claimed words), not only against
/// other tables: [`expected_public_balance`]'s bus. The depth-3 guard's idle-bus rule
/// (`wire::idle_buses`) never pins a multiplicity on one of them.
pub(crate) const PUBLIC_TERM_BUSES: [BusId; 1] = [BusId::LfmPublic];

/// `Σ_i 1/(z − (LfmPublic + index_i·α + Σ_l v_l·α^{2+l}))` — the fingerprint
/// layout matches the `LFM_PUBLIC` sender token `(index, v0..v3)`.
///
/// `pub(crate)` because the W-LFM verifier (`whir_proof`) closes its bus
/// against the same target: the `LFM_PUBLIC` chip is the same chip whichever
/// prover proved it.
pub(crate) fn expected_public_balance(
    words: &[(u32, LfmWord)],
    z: &FieldElement<E>,
    alpha: &FieldElement<E>,
) -> Option<FieldElement<E>> {
    let bus = FieldElement::<E>::from(PUBLIC_TERM_BUSES[0] as u64);
    let mut powers = [FieldElement::<E>::zero(); 5];
    powers[0] = *alpha;
    for i in 1..5 {
        powers[i] = &powers[i - 1] * alpha;
    }
    let mut fingerprints: Vec<FieldElement<E>> = words
        .iter()
        .map(|(index, word)| {
            let mut acc = &bus + FieldElement::<E>::from(*index as u64) * &powers[0];
            for (l, lane) in word.iter().enumerate() {
                let v = GoldilocksField::canonical(lane.value());
                acc += FieldElement::<E>::from(v) * &powers[1 + l];
            }
            z - acc
        })
        .collect();
    // A zero fingerprint (a collision with z) is a failure, like COMMIT's.
    FieldElement::inplace_batch_inverse(&mut fingerprints).ok()?;
    Some(
        fingerprints
            .iter()
            .fold(FieldElement::<E>::zero(), |acc, t| acc + t),
    )
}

/// Tests only: [`aggregation_wrap_options_under`] the process format.
#[cfg(test)]
pub fn aggregation_wrap_options() -> ProofOptions {
    aggregation_wrap_options_under(crate::zf_format::ZfFormat::global())
}

/// [`aggregation_wrap_options`] under the format `zf` rather than the
/// process's: what a verifier that pins its format checks the tree under.
pub fn aggregation_wrap_options_under(zf: &crate::zf_format::ZfFormat) -> ProofOptions {
    let mut opts = stark::proof::options::GoldilocksCubicProofOptions::with_blowup(4)
        .expect("blowup=4 is valid");
    opts.fri_number_of_queries = LFM_QUERIES;
    opts.fri_final_poly_log_degree = 8;
    crate::security_posture::stark_options(zf.options(opts))
}

/// The LFM proofs' query count: two above the blowup-4 preset's 110, which
/// the preset derives for 128 bits at the Johnson radius with a 20-bit grind
/// (`with_params`: ⌈108 / −log2(1/2 + 1/300)⌉). Each query adds ≈ 0.99 bits
/// there, so the two keep the query term ≈ 2 bits above 128 (≈ 130.9) — a
/// margin bought with queries rather than grinding, which costs the LFM
/// prover four times the nonce search for the same two bits.
pub const LFM_QUERIES: usize = 112;

/// The STARK block's base-epoch options: the blowup-4 preset the production
/// tree proves its epochs under, with the process's
/// [`ZfFormat`](crate::zf_format::ZfFormat) stamped on — a PRODUCTION FORMAT
/// SITE. Tests only: production builds name their format
/// ([`block_base_options_under`]).
#[cfg(test)]
pub fn block_base_options() -> ProofOptions {
    block_base_options_under(crate::zf_format::ZfFormat::global())
}

/// [`block_base_options`] under the format `zf` rather than the process's.
pub fn block_base_options_under(zf: &crate::zf_format::ZfFormat) -> ProofOptions {
    let options = crate::GoldilocksCubicProofOptions::with_blowup(4).expect("blowup=4 is valid");
    crate::security_posture::stark_options(zf.options(options))
}
