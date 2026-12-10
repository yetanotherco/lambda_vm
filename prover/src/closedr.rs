//! PoC only (branch `zf/poc-closedr-sound`, piece 3; never merged): closed
//! ranges on the block prover.
//!
//! A block is cut at a window boundary into two ranges. Each range is a
//! STANDARD block proof of its own sub-run: its own transcript, its own
//! lookup tables (BITWISE, DECODE, ...), its own REGISTER, its own bus
//! balance. What differs from today's block proof is fixed by a
//! [`RangeHeader`], public and set by the caller on both sides (the prover
//! and the verifier read the same process-wide header, [`set`]):
//!
//! - REGISTER's INIT and FINI are the header's entry and exit files (today:
//!   the ELF entry file and the halted file);
//! - range 0 ends at the cut without HALT (`halts = false`): no HALT table,
//!   its final PC token at `4·N + 1` as today (the cut is at a CPU table
//!   boundary, so no padding row);
//! - range 1 restarts its clock at 0: nothing timestamped crosses the cut.
//!   Its memory starts from the cut image: every page of range 0 (the EDGE
//!   pages) is a private-init PAGE_W (INIT committed, `IS_HALF`-checked);
//!   its other pages are zero runtime pages, disjoint from range 0's;
//! - the commit index starts at the header's `commit_start` (x254 at entry).
//!
//! The header is absorbed after the block statement (`absorb_block`), so
//! every challenge of a range depends on it.
//!
//! The PROVER reads a process-wide header (a PoC shortcut: a test sets it,
//! proves a range and clears it; tests that use it hold [`SERIAL`]). The
//! VERIFIER never does: [`verify_pair`] passes each range's header into its
//! verification ([`crate::block_whir::verify_block_whir_ranged`]), which
//! installs it as a per-call context on the verifying thread
//! ([`with_header`]); an ordinary block's verification installs an explicit
//! header-free one. Every header read made inside a verification reads that
//! context. (Each such read is on the verifying thread: the frame, its AIRs,
//! the transcript's absorb and the COMMIT offset are built there, not on a
//! pool.)

use std::cell::RefCell;
use std::sync::Mutex;

use crypto::fiat_shamir::is_transcript::IsTranscript;

use crate::table_airs::E;
use crate::tables::page::PageConfig;
use crate::tables::register;

/// A range's public header.
#[derive(Clone, Debug, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct RangeHeader {
    /// 0 or 1.
    pub id: u8,
    /// REGISTER INIT, in `register_word_address_list` order.
    pub entry: Vec<u32>,
    /// REGISTER FINI, in the same order.
    pub exit: Vec<u32>,
    /// The range ends on the program's halt (it holds HALT).
    pub halts: bool,
    /// x254 at entry: the index of the range's first committed byte.
    pub commit_start: u32,
    /// The EDGE pages: range 0's pages, sorted, each once, the same list in
    /// both headers. Range 0's PAGE_W of each sends its final word on the EDGE
    /// bus; range 1's PAGE_W of each is private-init and sends its initial
    /// word; both ranges commit one EDGE table a page that receives them.
    pub edge_pages: Vec<u64>,
}

static HEADER: Mutex<Option<RangeHeader>> = Mutex::new(None);

/// Test mutant: [`verify_pair`] skips the EDGE root check (to show the
/// check is what refuses a changed hand-over). Compiled into tests only: no
/// other build has a switch that turns the check off.
#[cfg(test)]
pub static SKIP_EDGE_ROOTS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether the EDGE check is skipped: never outside tests.
fn skip_edge_check() -> bool {
    #[cfg(test)]
    {
        SKIP_EDGE_ROOTS.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Held by every test that sets a header.
pub static SERIAL: Mutex<()> = Mutex::new(());

thread_local! {
    /// A verification's context on this thread: `Some(header)` inside one
    /// (`Some(None)` for an ordinary block), `None` outside any.
    static VERIFYING: RefCell<Option<Option<RangeHeader>>> = const { RefCell::new(None) };
}

/// The tag a range leaf's bound statement opens with ([`leaf_bound`]).
pub const CLOSEDR_LEAF_BOUND_TAG: &[u8] = b"LAMBDAVM_CLOSEDR_LEAF_BOUND_V1";

/// Range `r`'s leaf's bound statement: `Keccak256(tag ‖ id ‖ r)`, `id` its
/// plan's (which binds its statement and header).
pub(crate) fn leaf_bound(id: &[u8; 32], r: u8) -> [u8; 32] {
    use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
    use digest::Digest;
    let mut h = Keccak256::new();
    h.update(CLOSEDR_LEAF_BOUND_TAG);
    h.update(id);
    h.update([r]);
    h.finalize().into()
}

/// Sets (or clears) the process's range header: the PROVER's (tests only).
pub fn set(header: Option<RangeHeader>) {
    *HEADER.lock().unwrap_or_else(|e| e.into_inner()) = header;
}

/// The range header in effect: inside a verification, its own context
/// ([`with_header`]); outside one, the prover's process-wide header.
pub fn get() -> Option<RangeHeader> {
    if let Some(context) = VERIFYING.with(|v| v.borrow().clone()) {
        return context;
    }
    HEADER.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Runs `f` as a verification under `header` (`None`: an ordinary block) on
/// this thread, the previous context restored after (also on a panic).
pub fn with_header<R>(header: Option<&RangeHeader>, f: impl FnOnce() -> R) -> R {
    let previous = VERIFYING.with(|v| v.replace(Some(header.cloned())));
    let _restore = Restore(Some(previous));
    f()
}

/// Runs `f` inside the current verification's context, or, outside one, as
/// an ordinary block's verification (no header).
pub fn within_verifier<R>(f: impl FnOnce() -> R) -> R {
    // PoC piece 5: a closed-range PROVER (its levels plan derives the frame
    // too) reads its process header.
    if VERIFYING.with(|v| v.borrow().is_some()) || prover_range().is_some() {
        f()
    } else {
        with_header(None, f)
    }
}

struct Restore(Option<Option<Option<RangeHeader>>>);

impl Drop for Restore {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            VERIFYING.with(|v| *v.borrow_mut() = previous);
        }
    }
}

/// Binds the header (when set) into `t`, after the block statement.
pub(crate) fn absorb(t: &mut impl IsTranscript<E>) {
    let bytes = header_bytes(get().as_ref());
    if !bytes.is_empty() {
        t.append_bytes(&bytes);
    }
}

/// The bytes [`absorb`] appends for `header` (none for `None`), padded to a
/// field element boundary. `block_statement_bytes` ends with them, so the
/// statement's digest (a leaf's id, its level-1 bound) binds the header.
pub(crate) fn header_bytes(header: Option<&RangeHeader>) -> Vec<u8> {
    let Some(h) = header else {
        return Vec::new();
    };
    let words = |t: &mut dyn FnMut(&[u8]), v: &[u32]| {
        t(&(v.len() as u64).to_le_bytes());
        for w in v {
            t(&w.to_le_bytes());
        }
    };
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"LAMBDAVM_CLOSEDR_RANGE_V1");
    bytes.push(h.id);
    {
        let mut push = |b: &[u8]| bytes.extend_from_slice(b);
        words(&mut push, &h.entry);
        words(&mut push, &h.exit);
        push(&[u8::from(h.halts)]);
        push(&h.commit_start.to_le_bytes());
        push(&(h.edge_pages.len() as u64).to_le_bytes());
        for p in &h.edge_pages {
            push(&p.to_le_bytes());
        }
    }
    // Pad to a field element boundary (8 bytes) so what follows is aligned.
    while bytes.len() % 8 != 0 {
        bytes.push(0);
    }
    bytes
}

/// The prover's page configs under the header: an EDGE page becomes
/// private-init (its INIT committed, the cut image's bytes).
pub(crate) fn prover_pages(configs: Vec<PageConfig>) -> Vec<PageConfig> {
    let Some(h) = get() else {
        return configs;
    };
    if h.id != 1 || h.edge_pages.is_empty() {
        return configs;
    }
    configs
        .into_iter()
        .map(|c| {
            if h.edge_pages.binary_search(&c.page_base).is_ok() {
                PageConfig::with_private_input(c.page_base, c.init_values.unwrap_or_default())
            } else {
                c
            }
        })
        .collect()
}

/// The verifier's page configs of range 1: its EDGE pages private-init,
/// its runtime pages zero, sorted by base; refused when a runtime page is an
/// EDGE page (a page range 0 holds is never genesis in range 1). At most
/// `room` pages: the runtime cap and `room` are checked before any range is
/// expanded.
pub(crate) fn verifier_pages(
    edge_pages: &[u64],
    runtime_page_ranges: &[crate::RuntimePageRange],
    room: usize,
) -> Result<Vec<PageConfig>, crate::Error> {
    let page_size = crate::tables::page::DEFAULT_PAGE_SIZE as u64;
    crate::block_whir::check_runtime_pages(runtime_page_ranges)?;
    let stated = runtime_page_ranges
        .iter()
        .fold(edge_pages.len() as u64, |n, r| n.saturating_add(r.count));
    if stated > room as u64 {
        return Err(crate::Error::MalformedPageLayout(format!(
            "closedr: range 1 states {stated} pages, room for {room}"
        )));
    }
    let mut configs: Vec<PageConfig> = edge_pages
        .iter()
        .map(|&page_base| PageConfig {
            page_base,
            init_values: None,
            is_private_input: true,
        })
        .collect();
    for r in runtime_page_ranges {
        for i in 0..r.count {
            let base = r
                .base
                .checked_add(i.checked_mul(page_size).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
            if base % page_size != 0 {
                return Err(crate::Error::MalformedPageLayout(
                    "closedr: a runtime page is not aligned".into(),
                ));
            }
            configs.push(PageConfig::zero_init(base));
        }
    }
    configs.sort_by_key(|c| c.page_base);
    if let Some(w) = configs
        .windows(2)
        .find(|w| w[0].page_base == w[1].page_base)
    {
        return Err(crate::Error::MalformedPageLayout(format!(
            "closedr: page 0x{:x} twice in range 1 (an EDGE page stated as a runtime page)",
            w[0].page_base
        )));
    }
    Ok(configs)
}

fn overflow() -> crate::Error {
    crate::Error::MalformedPageLayout("closedr: runtime page range overflows".into())
}

/// The register files and HALT under the header, checked: a halting range's
/// exit file is the halted file at its last commit index. `None` without a
/// header.
pub(crate) fn register_files(
    public_output_len: usize,
) -> Option<Result<(Vec<u32>, Vec<u32>, bool), crate::Error>> {
    let h = get()?;
    Some((|| {
        let words = register::NUM_REGISTER_ADDRESSES;
        if h.entry.len() != words || h.exit.len() != words {
            return Err(crate::Error::InvalidTableCounts(
                "closedr: a register file of the wrong length".into(),
            ));
        }
        if h.entry[register::X254_INDEX] != h.commit_start {
            return Err(crate::Error::InvalidTableCounts(
                "closedr: the entry file's x254 is not the commit start".into(),
            ));
        }
        if h.halts {
            let last = u64::from(h.commit_start) + public_output_len as u64;
            let last = u32::try_from(last).map_err(|_| {
                crate::Error::InvalidTableCounts("closedr: commit index past u32".into())
            })?;
            if h.exit != register::halted_fini(last) {
                return Err(crate::Error::InvalidTableCounts(
                    "closedr: a halting range's exit is not the halted file".into(),
                ));
            }
        }
        Ok((h.entry.clone(), h.exit.clone(), h.halts))
    })())
}

/// Whether the header (if any) drops HALT.
pub(crate) fn drops_halt() -> bool {
    get().is_some_and(|h| !h.halts)
}

/// The commit index the range's output starts at (0 without a header).
pub(crate) fn commit_start() -> u64 {
    get().map_or(0, |h| u64::from(h.commit_start))
}

/// The EDGE pages, when the header is range 1's.
pub(crate) fn edge_pages() -> Option<Vec<u64>> {
    get().filter(|h| h.id == 1).map(|h| h.edge_pages)
}

// ---------------------------------------------------------------------------
// Piece 4: a range on the production streamed prover (`prove_block_whir`).
// ---------------------------------------------------------------------------

/// The range the production streamed prover proves (PoC: set by the caller
/// before `prove_block_whir`, read by it; `None` proves the whole block).
/// `cut` is in cycles, a multiple of the CPU table height and of the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProverRange {
    pub id: u8,
    pub cut: usize,
}

static PROVER_RANGE: Mutex<Option<ProverRange>> = Mutex::new(None);

/// Sets (or clears) the range the streamed prover proves.
pub fn set_prover_range(range: Option<ProverRange>) {
    *PROVER_RANGE.lock().unwrap_or_else(|e| e.into_inner()) = range;
}

/// The range the streamed prover proves, if any.
pub fn prover_range() -> Option<ProverRange> {
    *PROVER_RANGE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the streamed prover's run ends at a cut (range 0: no HALT).
pub(crate) fn prover_open_end() -> bool {
    prover_range().is_some_and(|r| r.id == 0)
}

type Trace = stark::trace::TraceTable<
    crate::tables::types::GoldilocksField,
    crate::tables::types::GoldilocksExtension,
>;

/// The EDGE tables' traces the streamed prover lays out after its rest
/// (set at the cut by the executor's thread).
static PROVER_EDGES: Mutex<Vec<Trace>> = Mutex::new(Vec::new());

pub(crate) fn set_prover_edges(edges: Vec<Trace>) {
    *PROVER_EDGES.lock().unwrap_or_else(|e| e.into_inner()) = edges;
}

pub(crate) fn take_prover_edges() -> Vec<Trace> {
    std::mem::take(&mut *PROVER_EDGES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The first EDGE table's AIR index in the streamed prove (`usize::MAX`:
/// none yet), set by the rest's layout once the AIR set is built; the packer
/// holds those tables back for the trailing groups.
pub(crate) static EDGE_AIR_FROM: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// What range 1's builder starts from: the cut image and the cut register
/// file.
pub(crate) struct CutStart {
    pub image: crate::paged_mem::PagedMem<u8>,
    pub entry: Vec<u32>,
}

/// A register file ([`register::register_word_address_list`] order) from the
/// executor's register cells.
pub(crate) fn register_file(cells: &executor::vm::history::RegisterCells) -> Vec<u32> {
    let mut file = vec![0u32; register::NUM_REGISTER_ADDRESSES];
    for (r, &(value, _)) in cells.regs.iter().enumerate().skip(1) {
        file[2 * r] = value as u32;
        file[2 * r + 1] = (value >> 32) as u32;
    }
    file[register::X254_INDEX] = cells.index.0;
    file[register::PC_LO_INDEX] = cells.pc.0 as u32;
    file[register::PC_HI_INDEX] = (cells.pc.0 >> 32) as u32;
    file
}

/// The memory at the cut as range 0's finish holds its pages: the initial
/// image's pages and every page holding a word the run stamped (`stamped`:
/// 64 KiB bases), each page's bytes as `read` gives them.
pub(crate) fn cut_image(
    elf: &executor::elf::Elf,
    private_input: &[u8],
    stamped: &[u64],
    read: impl Fn(u64, &mut [u8]) + Sync,
) -> crate::paged_mem::PagedMem<u8> {
    use crate::paged_mem::PagedMem;
    use rayon::prelude::*;
    let page = crate::tables::page::DEFAULT_PAGE_SIZE;
    let initial = crate::tables::trace_builder::build_initial_image_paged(elf, private_input);
    let mut bases: Vec<u64> = initial.page_bases().collect();
    bases.extend(stamped.iter().map(|&b| PagedMem::<u8>::page_of(b).0));
    bases.sort_unstable();
    bases.dedup();
    let pages: Vec<(u64, Vec<u8>)> = bases
        .par_iter()
        .map(|&base| {
            let mut bytes = vec![0u8; page];
            read(base, &mut bytes);
            (base, bytes)
        })
        .collect();
    let mut image = PagedMem::new(0u8);
    for (base, bytes) in pages {
        image.set_slice(base, &bytes);
    }
    image
}

/// The EDGE tables' traces: each EDGE page's words in `image`.
pub fn edge_traces(image: &crate::paged_mem::PagedMem<u8>, pages: &[u64]) -> Vec<Trace> {
    use rayon::prelude::*;
    pages
        .par_iter()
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

/// Why [`verify_pair`] refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairRefusal {
    /// A header check (the string names it).
    Header(&'static str),
    /// Range `r`'s proof refused (or errored).
    Range(u8, String),
}

/// The verifier of a block cut in two closed ranges: the headers checked
/// against each other and against the statement, then each range's proof
/// under its own header.
///
/// - range 0 starts at the program's entry file, at commit index 0, and
///   does not halt; range 1 halts;
/// - range 1's entry file is range 0's exit file (registers, the cut PC in
///   x255, the commit index in x254), and its commit start is range 0's
///   output length;
/// - the two outputs, concatenated, are `expected_output` (the block the
///   caller asks about: a valid pair of another block is refused, not
///   reported as this one);
/// - range 1's EDGE pages are exactly range 0's pages, each once, sorted,
///   as the verifier derives them from range 0's statement; range 1's other
///   pages are zero runtime pages and none is an EDGE page (refused in its
///   frame, [`verifier_pages`]).
pub fn verify_pair(
    proofs: [&crate::block_whir::BlockWhirProof; 2],
    headers: [&RangeHeader; 2],
    elf_bytes: &[u8],
    expected_output: &[u8],
    opts: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
) -> Result<(), PairRefusal> {
    let [h0, h1] = headers;
    let (out0, out1) = (&proofs[0].public_output, &proofs[1].public_output);
    if out0.len().checked_add(out1.len()) != Some(expected_output.len())
        || expected_output[..out0.len()] != out0[..]
        || expected_output[out0.len()..] != out1[..]
    {
        return Err(PairRefusal::Header(
            "the pair's output is not the expected block's",
        ));
    }
    let program = executor::elf::Elf::load(elf_bytes)
        .map_err(|_| PairRefusal::Header("the ELF does not load"))?;
    if h0.id != 0 || h1.id != 1 {
        return Err(PairRefusal::Header("range ids"));
    }
    if h0.halts || !h1.halts {
        return Err(PairRefusal::Header("only the last range halts"));
    }
    if h0.commit_start != 0 {
        return Err(PairRefusal::Header("range 0 starts the block"));
    }
    if h0.entry != register::register_init_from_entry_point(program.entry_point) {
        return Err(PairRefusal::Header("range 0's entry is not the program's"));
    }
    if h1.entry != h0.exit {
        return Err(PairRefusal::Header("range 1's entry is not range 0's exit"));
    }
    check_output_total(proofs[0].public_output.len(), proofs[1].public_output.len())?;
    if u64::from(h1.commit_start) != proofs[0].public_output.len() as u64 {
        return Err(PairRefusal::Header(
            "range 1's commit start is not range 0's output",
        ));
    }
    // Range 0's page list from its untrusted counts: the block's own limits
    // (runtime pages, private-input pages, one page a table at most) before
    // anything is expanded.
    crate::block_whir::check_runtime_pages(&proofs[0].runtime_page_ranges)
        .map_err(|_| PairRefusal::Header("range 0's runtime pages pass the cap"))?;
    if proofs[0].num_private_input_pages > crate::tables::page::max_private_input_pages() {
        return Err(PairRefusal::Header("range 0's private pages pass the cap"));
    }
    let range0_room = crate::block_whir::max_block_pages(proofs[0].table_num_vars.len(), format);
    let range0_pages: Vec<u64> =
        crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
            &program,
            &proofs[0].runtime_page_ranges,
            proofs[0].num_private_input_pages,
            range0_room,
        )
        .map_err(|_| PairRefusal::Header("range 0's page list"))?
        .iter()
        .map(|c| c.page_base)
        .collect();
    if h1.edge_pages != range0_pages || h0.edge_pages != range0_pages {
        return Err(PairRefusal::Header(
            "the EDGE pages are not range 0's pages",
        ));
    }
    // The EDGE tables: their groups and commitments (see below).
    let mut edge_claims = Vec::new();
    let mut cpu_rows = Vec::new();
    for (proof, header) in proofs.iter().zip(headers) {
        let (frame, heights) = with_header(Some(header), || {
            (
                crate::block_whir::block_frame(proof.statement(), elf_bytes, opts, format),
                crate::block_whir::block_cpu_heights(
                    proof.statement().table_counts,
                    proof.statement().table_num_vars,
                ),
            )
        });
        let frame = frame.map_err(|_| PairRefusal::Header("a range's statement"))?;
        let heights = heights.map_err(|_| PairRefusal::Header("a range's CPU heights"))?;
        cpu_rows.push(heights.iter().map(|&h| h as u64).sum::<u64>());
        edge_claims.push(edge_claim(proof, &frame, header.edge_pages.len())?);
    }
    check_cpu_rows(cpu_rows[0], cpu_rows[1])?;
    // The EDGE commitment is WHIR's whole commitment, the same in both:
    // tables, code and layout, roots, the point (drawn under the shared EDGE
    // label, so equal in both) and the answers. Each range's opening then
    // verifies that one claim.
    if !skip_edge_check() {
        let [c0, c1] = [&edge_claims[0], &edge_claims[1]];
        if c0.groups != c1.groups || c0.codes != c1.codes {
            return Err(PairRefusal::Header(
                "the two ranges' EDGE groups or codes differ",
            ));
        }
        if c0.roots != c1.roots {
            return Err(PairRefusal::Header(
                "the two ranges' EDGE commitments differ",
            ));
        }
        if c0.points != c1.points {
            return Err(PairRefusal::Header("the two ranges' EDGE points differ"));
        }
        if c0.answers != c1.answers {
            return Err(PairRefusal::Header("the two ranges' EDGE answers differ"));
        }
    }
    for (r, (proof, header)) in proofs.iter().zip(headers).enumerate() {
        let verdict = crate::block_whir::verify_block_whir_ranged(
            proof,
            elf_bytes,
            opts,
            format,
            stark::multilinear_table::batched::VerifierChecks::ALL,
            header,
        );
        match verdict {
            Ok(Ok(())) => {}
            Ok(Err(refusal)) => return Err(PairRefusal::Range(r as u8, format!("{refusal:?}"))),
            Err(e) => return Err(PairRefusal::Range(r as u8, format!("{e:?}"))),
        }
    }
    Ok(())
}

/// ★ PoC piece 5 J4: the pair's two headers as a verifier builds them from
/// the ELF, the two ranges' statements and the cut register file (range 0's
/// exit, range 1's entry), and every check of [`verify_pair`] a statement
/// allows: the output (range 0's then range 1's, split at range 0's length,
/// equal to `expected_output`) and its cap; range 0's page list under the
/// block's page caps, before anything is expanded; each range's frame under
/// its header (register files, x254, HALT, page roles, CPU heights); the CPU
/// rows over both; the EDGE groups (tables relative to the first EDGE table,
/// in order) and their codes and layouts equal. What a header holds is the
/// verifier's alone: range 0 = id 0, the ELF's entry file, commit 0, no HALT,
/// exit = the cut; range 1 = id 1, entry = the cut, commit start = range 0's
/// output length, HALT, exit = the halted file. Every derivation runs on this
/// thread under its header ([`with_header`]).
pub fn derive_pair_headers(
    statements: [crate::block_whir::BlockStatement<'_>; 2],
    cut: &[u32],
    elf_bytes: &[u8],
    expected_output: &[u8],
    opts: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
) -> Result<[RangeHeader; 2], PairRefusal> {
    let (out0, out1) = (statements[0].public_output, statements[1].public_output);
    check_output_total(out0.len(), out1.len())?;
    if out0.len() + out1.len() != expected_output.len()
        || expected_output[..out0.len()] != out0[..]
        || expected_output[out0.len()..] != out1[..]
    {
        return Err(PairRefusal::Header(
            "the pair's output is not the expected block's",
        ));
    }
    let program = executor::elf::Elf::load(elf_bytes)
        .map_err(|_| PairRefusal::Header("the ELF does not load"))?;
    let s0 = &statements[0];
    crate::block_whir::check_runtime_pages(s0.runtime_page_ranges)
        .map_err(|_| PairRefusal::Header("range 0's runtime pages pass the cap"))?;
    if s0.num_private_input_pages > crate::tables::page::max_private_input_pages() {
        return Err(PairRefusal::Header("range 0's private pages pass the cap"));
    }
    let room = crate::block_whir::max_block_pages(s0.table_num_vars.len(), format);
    let edge_pages: Vec<u64> =
        crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
            &program,
            s0.runtime_page_ranges,
            s0.num_private_input_pages,
            room,
        )
        .map_err(|_| PairRefusal::Header("range 0's page list"))?
        .iter()
        .map(|c| c.page_base)
        .collect();
    let commit_start = u32::try_from(out0.len())
        .map_err(|_| PairRefusal::Header("range 0's output passes u32"))?;
    let total = u32::try_from(out0.len() + out1.len())
        .map_err(|_| PairRefusal::Header("the output passes u32"))?;
    let headers = [
        RangeHeader {
            id: 0,
            entry: register::register_init_from_entry_point(program.entry_point),
            exit: cut.to_vec(),
            halts: false,
            commit_start: 0,
            edge_pages: edge_pages.clone(),
        },
        RangeHeader {
            id: 1,
            entry: cut.to_vec(),
            exit: register::halted_fini(total),
            halts: true,
            commit_start,
            edge_pages,
        },
    ];
    let mut structures = Vec::new();
    let mut cpu_rows = Vec::new();
    for (statement, header) in statements.iter().zip(&headers) {
        let (frame, heights) = with_header(Some(header), || {
            (
                crate::block_whir::block_frame(*statement, elf_bytes, opts, format),
                crate::block_whir::block_cpu_heights(
                    statement.table_counts,
                    statement.table_num_vars,
                ),
            )
        });
        let frame = frame.map_err(|_| PairRefusal::Header("a range's statement"))?;
        let heights = heights.map_err(|_| PairRefusal::Header("a range's CPU heights"))?;
        cpu_rows.push(heights.iter().map(|&h| h as u64).sum::<u64>());
        structures.push(edge_structure(
            statement.groups,
            &frame,
            header.edge_pages.len(),
        )?);
    }
    check_cpu_rows(cpu_rows[0], cpu_rows[1])?;
    if structures[0] != structures[1] {
        return Err(PairRefusal::Header(
            "the two ranges' EDGE groups or codes differ",
        ));
    }
    Ok(headers)
}

/// The executor's cap on the committed bytes holds for the whole run, not
/// per range: a prefix that commits the cap and a suffix that commits one more
/// byte each pass their own check, yet the run has no execution.
pub(crate) fn check_output_total(len0: usize, len1: usize) -> Result<(), PairRefusal> {
    let total = (len0 as u64).checked_add(len1 as u64);
    if total.is_none_or(|t| t > executor::vm::memory::MAX_PUBLIC_OUTPUT_TOTAL_SIZE) {
        return Err(PairRefusal::Header(
            "the two ranges' output passes the executor's cap",
        ));
    }
    Ok(())
}

/// The clock's bound is the whole run's: both ranges' CPU rows (padding
/// included) together at most a monolithic proof's
/// ([`crate::tables::cpu::MAX_CPU_ROWS`]), so a pair claims no run a single
/// block could not.
pub(crate) fn check_cpu_rows(rows0: u64, rows1: u64) -> Result<(), PairRefusal> {
    if rows0
        .checked_add(rows1)
        .is_none_or(|t| t > crate::tables::cpu::MAX_CPU_ROWS)
    {
        return Err(PairRefusal::Header(
            "the two ranges' CPU rows pass the block's clock bound",
        ));
    }
    Ok(())
}

/// Which word a PAGE_W of `page_base` sends on the EDGE bus under the header:
/// `Some(true)` its final word (range 0), `Some(false)` its initial word
/// (range 1), `None` none (no header, or not an EDGE page).
pub(crate) fn edge_send(page_base: u64) -> Option<bool> {
    let h = get()?;
    h.edge_pages
        .binary_search(&page_base)
        .is_ok()
        .then_some(h.id == 0)
}

/// The EDGE tables' AIRs under the header, one an EDGE page (none without).
pub(crate) fn edge_airs(opts: &crate::ProofOptions) -> Vec<crate::VmAir> {
    get().map_or_else(Vec::new, |h| {
        h.edge_pages
            .iter()
            .map(|&base| crate::table_airs::create_edge_air(opts, base))
            .collect()
    })
}

/// The number of EDGE tables under the header.
pub(crate) fn edge_count() -> usize {
    get().map_or(0, |h| h.edge_pages.len())
}

/// The first EDGE group of a statement's `groups` over `tables` tables, the
/// last `edges` of them the EDGE tables (`None` without EDGE tables): the
/// EDGE groups are the trailing groups, each holding EDGE tables only, and
/// no earlier group holds one. The verifier's own, from the statement.
pub(crate) fn edge_from(
    groups: &[Vec<u32>],
    tables: usize,
    edges: usize,
    locals: usize,
) -> Result<Option<usize>, &'static str> {
    if edges == 0 {
        return Ok(None);
    }
    // The EDGE tables are the `edges` tables before the `locals` LOCAL_BYTES
    // tables, which close the table list.
    let end_table = tables
        .checked_sub(locals)
        .ok_or("fewer tables than LOCAL_BYTES tables")? as u64;
    let first_table = (end_table as usize)
        .checked_sub(edges)
        .ok_or("fewer tables than EDGE pages")? as u64;
    let is_edge = |i: u32| (first_table..end_table).contains(&u64::from(i));
    let first = groups
        .iter()
        .position(|g| g.iter().any(|&i| is_edge(i)))
        .ok_or("no EDGE group")?;
    if groups[first..]
        .iter()
        .any(|g| g.iter().any(|&i| !is_edge(i)))
        || groups[..first]
            .iter()
            .any(|g| g.iter().any(|&i| is_edge(i)))
    {
        return Err("a group mixes EDGE and other tables, or an EDGE group is not trailing");
    }
    let covered: usize = groups[first..].iter().map(Vec::len).sum();
    if covered != edges {
        return Err("the EDGE groups do not hold every EDGE table");
    }
    // In their order: EDGE table k (EDGE page k's) is the k-th table of the
    // EDGE groups, so two ranges whose EDGE groups agree hold each page's
    // table at the same place.
    if !groups[first..]
        .iter()
        .flatten()
        .map(|&i| u64::from(i))
        .eq(first_table..end_table)
    {
        return Err("the EDGE tables are not in their pages' order");
    }
    Ok(Some(first))
}

/// One range's EDGE commitment, everything WHIR's commitment is: for each
/// EDGE group (in order), its tables relative to the first EDGE table, its
/// code and layout (the commit-time prefix under the shared EDGE label, and
/// the stack layout), its roots, its commit-time point and its answers in
/// polynomial order. Two ranges hand over the same words only if all of it
/// is equal: equal roots alone leave each range free to name a different
/// codeword close to the same word by its own point and answers.
#[derive(Debug, PartialEq, Eq)]
struct EdgeClaim {
    groups: Vec<Vec<u32>>,
    codes: Vec<(Vec<u8>, String)>,
    roots: Vec<multilinear::whir_commit::Commitment>,
    points: Vec<E4>,
    answers: Vec<E4>,
}

type E4 = math::field::element::FieldElement<E>;

/// The EDGE groups' structure of a statement's `groups` under its `frame`
/// (`edges` EDGE tables): per EDGE group its tables relative to the first
/// EDGE table, and its code and layout (the commit-time prefix under the
/// shared EDGE label, the stack layout).
type EdgeStructure = (Vec<Vec<u32>>, Vec<(Vec<u8>, String)>);

fn edge_structure(
    groups: &[Vec<u32>],
    frame: &crate::block_whir::BlockFrame,
    edges: usize,
) -> Result<EdgeStructure, PairRefusal> {
    let tables = frame.shapes.len();
    let locals = frame.airs.local_bytes.len();
    let first = edge_from(groups, tables, edges, locals)
        .map_err(PairRefusal::Header)?
        .ok_or(PairRefusal::Header("no EDGE tables"))?;
    let first_table = (tables - locals - edges) as u32;
    let mut structure: EdgeStructure = (Vec::new(), Vec::new());
    for (g, group) in groups.iter().enumerate().skip(first) {
        let layout = frame
            .stack_layouts
            .get(g)
            .ok_or(PairRefusal::Header("a group without a layout"))?;
        let label = stark::multilinear_block::ood_label(g, Some(first));
        structure
            .0
            .push(group.iter().map(|&i| i - first_table).collect());
        structure.1.push((
            stark::multilinear_block::commit_ood_prefix(label, layout, &frame.config),
            format!("{layout:?}"),
        ));
    }
    Ok(structure)
}

/// [`EdgeClaim`] of `proof` under its `frame` (`edges` EDGE tables).
fn edge_claim(
    proof: &crate::block_whir::BlockWhirProof,
    frame: &crate::block_whir::BlockFrame,
    edges: usize,
) -> Result<EdgeClaim, PairRefusal> {
    let tables = frame.shapes.len();
    let locals = frame.airs.local_bytes.len();
    let first = edge_from(&proof.groups, tables, edges, locals)
        .map_err(PairRefusal::Header)?
        .ok_or(PairRefusal::Header("no EDGE tables"))?;
    let first_table = (tables - locals - edges) as u32;
    let mut claim = EdgeClaim {
        groups: Vec::new(),
        codes: Vec::new(),
        roots: Vec::new(),
        points: Vec::new(),
        answers: Vec::new(),
    };
    let (mut root_at, mut answer_at) = (0usize, 0usize);
    for (g, group) in proof.groups.iter().enumerate() {
        let layout = frame
            .stack_layouts
            .get(g)
            .ok_or(PairRefusal::Header("a group without a layout"))?;
        let trees =
            multilinear::stacked_eval::round0_trees(layout.num_polys(), &frame.config).len();
        let polys = layout.num_polys();
        if g >= first {
            let label = stark::multilinear_block::ood_label(g, Some(first));
            let roots = proof
                .proof
                .roots
                .get(root_at..root_at + trees)
                .ok_or(PairRefusal::Header("roots"))?;
            let answers = proof
                .commit_ood
                .get(answer_at..answer_at + polys)
                .ok_or(PairRefusal::Header("EDGE answers"))?;
            let point = stark::multilinear_block::commit_ood_point::<
                E,
                multilinear::whir_hash::WhirSponge,
            >(label, layout, roots, &frame.config)
            .map_err(|_| PairRefusal::Header("an EDGE group's point"))?;
            claim
                .groups
                .push(group.iter().map(|&i| i - first_table).collect());
            claim.codes.push((
                stark::multilinear_block::commit_ood_prefix(label, layout, &frame.config),
                format!("{layout:?}"),
            ));
            claim.roots.extend_from_slice(roots);
            claim.points.push(point);
            claim.answers.extend_from_slice(answers);
        }
        root_at += trees;
        answer_at += polys;
    }
    Ok(claim)
}

#[cfg(test)]
mod join_tests {
    use super::*;

    /// ★ J0: the statement's bytes (whose digest is a leaf's id and its
    /// level-1 bound) bind the range header. One statement under two headers
    /// gives two byte runs and two ids; without a header the bytes are
    /// today's; under a header they are still the concatenation of the calls
    /// the transcript absorbs.
    #[test]
    fn closedr_statement_bytes_bind_the_header() {
        let zero = crate::TableCounts {
            cpu: 0,
            lt: 0,
            memw: 0,
            memw_aligned: 0,
            load: 0,
            mul: 0,
            dvrm: 0,
            shift: 0,
            branch: 0,
            memw_register: 0,
            eq: 0,
            bytewise: 0,
            store: 0,
            cpu32: 0,
            keccak: 0,
            keccak_rnd: 0,
            ecsm: 0,
            ecdas: 0,
            hint: 0,
            copy: 0,
            blake3: 0,
            is_wh: 0,
            ecrec: 0,
        };
        let groups = vec![vec![0u32, 1], vec![2]];
        let statement = crate::block_whir::BlockStatement {
            table_num_vars: &[5, 5, 6],
            runtime_page_ranges: &[],
            table_counts: &zero,
            public_output: b"out",
            num_private_input_pages: 0,
            groups: &groups,
            fused_memory: [0; 2],
            word_memory: [0; 7],
            call_tables: &[],
        };
        let config = multilinear::whir_chain::ChainConfig::with_security(
            2,
            4,
            20,
            128,
            multilinear::whir_chain::GrindBits::default(),
        );
        let digest = [7u8; 32];
        let bytes = |header: Option<&RangeHeader>| {
            with_header(header, || {
                crate::block_whir::block_statement_bytes(statement, b"tag", &digest, &config)
            })
        };
        let calls = |header: Option<&RangeHeader>| {
            with_header(header, || {
                crate::block_whir::block_statement_calls_with_digest(
                    statement, b"tag", &digest, &config,
                )
                .expect("byte calls")
                .concat()
            })
        };
        let h0 = RangeHeader {
            id: 0,
            entry: vec![1, 2, 3],
            exit: vec![4, 5, 6],
            halts: false,
            commit_start: 0,
            edge_pages: vec![0x1000, 0x2000],
        };
        let mut h1 = h0.clone();
        h1.exit[2] = 7;
        let plain = bytes(None);
        let (b0, b1) = (bytes(Some(&h0)), bytes(Some(&h1)));
        assert_eq!(plain, calls(None));
        assert_eq!(b0, calls(Some(&h0)));
        assert_eq!(b1, calls(Some(&h1)));
        assert!(b0.starts_with(&plain) && b0.len() > plain.len());
        assert_ne!(b0, b1);
        let id = |b: &[u8]| crate::statement::elf_digest(b);
        assert_ne!(id(&b0), id(&b1));
        assert_ne!(id(&b0), id(&plain));
        // Every field of the header moves the bytes.
        for change in [
            |h: &mut RangeHeader| h.id = 1,
            |h: &mut RangeHeader| h.entry[0] ^= 1,
            |h: &mut RangeHeader| h.halts = true,
            |h: &mut RangeHeader| h.commit_start = 4,
            |h: &mut RangeHeader| h.edge_pages.pop().map(drop).unwrap_or(()),
        ] {
            let mut h = h0.clone();
            change(&mut h);
            assert_ne!(bytes(Some(&h)), b0, "{h:?}");
        }
    }

    /// ★ The output cap is the whole run's: 1 MiB then one byte is refused,
    /// 1 MiB split anywhere passes.
    #[test]
    fn closedr_join_output_cap_is_cumulative() {
        let cap = executor::vm::memory::MAX_PUBLIC_OUTPUT_TOTAL_SIZE as usize;
        assert_eq!(cap, 1 << 20);
        assert_eq!(
            check_output_total(cap, 1),
            Err(PairRefusal::Header(
                "the two ranges' output passes the executor's cap"
            ))
        );
        assert_eq!(check_output_total(cap - 1, 1), Ok(()));
        assert_eq!(check_output_total(0, cap), Ok(()));
        assert!(check_output_total(usize::MAX, usize::MAX).is_err());
    }

    /// ★ The CPU-row bound is the whole run's: two ranges each within
    /// `2^30 − 1` rows but over it together are refused.
    #[test]
    fn closedr_join_cpu_rows_bound_the_pair() {
        let max = crate::tables::cpu::MAX_CPU_ROWS;
        let refused = Err(PairRefusal::Header(
            "the two ranges' CPU rows pass the block's clock bound",
        ));
        assert_eq!(check_cpu_rows(1 << 29, 1 << 29), refused);
        assert_eq!(check_cpu_rows(max, 1), refused);
        assert_eq!(check_cpu_rows(u64::MAX, 1), refused);
        assert_eq!(check_cpu_rows(max - (1 << 21), 1 << 21), Ok(()));
        assert_eq!(check_cpu_rows(29_360_128, 33_554_432), Ok(()));
    }

    /// ★ Range 1's untrusted runtime ranges are bounded before expansion: a
    /// count of 2^40 pages is refused at once (no allocation of that size),
    /// as is a count within the runtime cap but past the room.
    #[test]
    fn closedr_join_oversized_page_counts_refused_before_expansion() {
        let huge = [crate::RuntimePageRange {
            base: 1 << 32,
            count: 1 << 40,
        }];
        let t = std::time::Instant::now();
        assert!(verifier_pages(&[0], &huge, usize::MAX).is_err());
        let small = [crate::RuntimePageRange {
            base: 1 << 32,
            count: 8,
        }];
        assert!(verifier_pages(&[0], &small, 8).is_err());
        assert_eq!(
            verifier_pages(&[0], &small, 9).map(|c| c.len()).ok(),
            Some(9)
        );
        assert!(
            t.elapsed().as_secs_f64() < 1.0,
            "no expansion before the bound"
        );
    }
}
