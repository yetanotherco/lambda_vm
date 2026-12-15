//! Route 2, D12.2 (review R-ROUTE2-FRONT M1): a local group's table digests at data shape.
//!
//! A group's local transcript absorbs, after its commit-time answers, the local label and ONE
//! table digest per table of the group in member order (`multilinear_block::local_challenges`),
//! then draws `z_g, α_g`. A table's digest ([`stark::multilinear_block::table_digest`]) hashes
//! its height first, then its width, preprocessed count and every interaction (constants
//! included). A level-1 program shared by a tuple holds neither the heights nor which slots are
//! present nor the member order as constants, so it rebuilds the suffix from cells:
//!
//! - **Per slot position** (the group's slot list, [`emit_slot_digest`]): a kind whose digest is
//!   a function of (kind, height) alone selects its digest from per-height constants of its
//!   canonical AIR over every ADMITTED height (the kind's floor to its capacity) by the slot's
//!   height one-hot `e_h = u_h − u_{h+1}` from B1's unary cells (digest-bound), and asserts
//!   `Σ e_h = presence` (a present slot's height is admitted; an absent slot selects zero). CPU
//!   (D10: `ts_base` sits in its bus constants, so its digest also varies with the instance)
//!   hashes its digest's byte string in-circuit from the canonical CPU AIR's template, with the
//!   height word from the slot's height cell and every `ts_base` word from the slot's `ts_base`
//!   cell (D10's `θ`, from B1's cells).
//! - **Per walk step** (member order; the partition walk's cells in the replacing mode, so step
//!   `i` visits member `i`'s slot): the digest of the slot the step visits (eight cap tables over
//!   the positions, read at `walk[i]`), times the step's liveness.
//! - **The tail** ([`emit_local_digest_tail`]): `answers[..t] ‖ label ‖ D_0 ‖ … ‖ D_{S−1}` as ONE
//!   bounded tail whose length `24·t + 32 + 32·Σ live_i` follows `t`'s one-hot and the live
//!   steps; the dead steps' digests are zero and past the length.

use super::builder::{Ext, Felt, LfmBuilder};
use super::whir_transcript::WhirTranscript;
use crate::tables::types::FE;

/// Bytes of a table digest: a node ([`stark::multilinear_block::TableDigest`]), 32 under BLAKE3,
/// 40 under `blake2b-320`.
const DIGEST_BYTES: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;
/// `u32` halves of a table digest.
pub(crate) const DIGEST_HALVES: usize = DIGEST_BYTES / 4;
/// Bytes before a digest's first word: [`stark::multilinear_block::TABLE_DIGEST_LABEL`].
const LABEL_BYTES: usize = 32;

/// What one slot's table digest is a function of, as the fixed program holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SlotDigest {
    /// A kind whose digest is a function of (kind, height) alone: per admitted height `h`
    /// (ascending, contiguous, the kind's floor to its capacity), its canonical AIR's digest at
    /// `h`.
    ByHeight(Vec<(usize, stark::multilinear_block::TableDigest)>),
    /// CPU (D10): the digest's byte string at height 0 and `ts_base` 0
    /// ([`stark::multilinear_block::table_digest_bytes`]), and each word carrying `ts_base` (its
    /// index among the words, its constant at `ts_base` 0).
    Cpu {
        template: Vec<u8>,
        ts_words: Vec<(usize, i64)>,
    },
}

/// A test's (or a card fault's) deviation from the honest selection, each dropping or moving
/// one rule so a test can show it is load-bearing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DigestMutation {
    Honest,
    /// A by-height slot selects the digest of the NEXT admitted height (the previous one at the
    /// capacity): FRONT M1's mutant "the other height's digest".
    OtherHeight,
    /// No `Σ e_h = presence`: a present slot past its kind's capacity selects zero.
    NoRangeSum,
}

/// The canonical table digest's words that carry `ts_base`, from the canonical AIR's bus at
/// `ts_base` 0 (`bus0`) and 1 (`bus1`): every word that differs differs by exactly one (D10:
/// `ts_base` is affine in the bus constants with coefficient one), and its constant at 0 is at
/// least `−stride` (so `c + θ ≥ 0` whenever `θ ≥ stride`: every `θ` but the first CPU record's).
/// Refused otherwise, and when no word carries `ts_base`.
pub(crate) fn cpu_digest_template(
    bus0: &[stark::lookup::BusInteraction],
    bus1: &[stark::lookup::BusInteraction],
    width: usize,
    preprocessed: usize,
    stride: u64,
) -> Result<SlotDigest, String> {
    let t0 = stark::multilinear_block::table_digest_bytes(0, width, preprocessed, bus0);
    let t1 = stark::multilinear_block::table_digest_bytes(0, width, preprocessed, bus1);
    if t0.len() != t1.len()
        || t0.len() < LABEL_BYTES + 8
        || !(t0.len() - LABEL_BYTES).is_multiple_of(8)
    {
        return Err(format!(
            "route 2 D12.2: the CPU digest templates are {} and {} bytes",
            t0.len(),
            t1.len()
        ));
    }
    let word = |t: &[u8], k: usize| {
        let at = LABEL_BYTES + 8 * k;
        u64::from_le_bytes(t[at..at + 8].try_into().expect("eight bytes"))
    };
    let mut ts_words = Vec::new();
    for k in 0..(t0.len() - LABEL_BYTES) / 8 {
        let (w0, w1) = (word(&t0, k), word(&t1, k));
        if w0 == w1 {
            continue;
        }
        let c = w0 as i64;
        if k == 0 || w1 != w0.wrapping_add(1) || c < -(stride as i64) || c > i64::from(i32::MAX) {
            return Err(format!(
                "route 2 D12.2: CPU digest word {k} is {w0:#x} at ts_base 0 and {w1:#x} at 1 \
                 (not the height, one more, its constant at least -{stride})"
            ));
        }
        ts_words.push((k, c));
    }
    if ts_words.is_empty() {
        return Err("route 2 D12.2: no CPU digest word carries ts_base".into());
    }
    Ok(SlotDigest::Cpu {
        template: t0,
        ts_words,
    })
}

/// The host's value of [`emit_slot_digest`] for a PRESENT slot at height `h` (and, CPU, its
/// `ts_base`), under the transcript `T`: `None` when `h` is not an admitted height.
pub(crate) fn slot_digest_host<T>(
    d: &SlotDigest,
    h: usize,
    ts: u64,
) -> Option<stark::multilinear_block::TableDigest>
where
    T: crypto::fiat_shamir::is_transcript::IsTranscript<crate::tables::types::GoldilocksExtension>
        + Default,
{
    match d {
        SlotDigest::ByHeight(by) => by.iter().find(|x| x.0 == h).map(|x| x.1),
        SlotDigest::Cpu { template, ts_words } => {
            let mut bytes = template.clone();
            bytes[LABEL_BYTES..LABEL_BYTES + 8].copy_from_slice(&(h as u64).to_le_bytes());
            for &(k, c) in ts_words {
                let at = LABEL_BYTES + 8 * k;
                let v = c.checked_add(i64::try_from(ts).ok()?)?;
                bytes[at..at + 8].copy_from_slice(&(v as u64).to_le_bytes());
            }
            let mut t = T::default();
            t.append_bytes(&bytes);
            // The table digest is the transcript's whole binding state (a node wide).
            let state = t.binding_state();
            let mut out = [0u8; DIGEST_BYTES];
            out.get_mut(..state.len())?.copy_from_slice(&state);
            Some(out)
        }
    }
}

/// A digest's [`DIGEST_HALVES`] `u32` halves (four little-endian bytes each), as constants.
fn const_halves(
    b: &mut LfmBuilder,
    d: &stark::multilinear_block::TableDigest,
) -> [Felt; DIGEST_HALVES] {
    core::array::from_fn(|w| {
        let v = u32::from_le_bytes(d[4 * w..4 * w + 4].try_into().expect("four bytes"));
        b.felt_const(FE::from(u64::from(v)))
    })
}

/// One slot's cells as [`emit_slot_digest`] reads them: B1's presence, height and unary height
/// (`unary[k − 1] = [height ≥ k]`), and (CPU) D10's `ts_base` cell.
pub(crate) struct DigestSlotCells<'a> {
    pub presence: Felt,
    pub height: Felt,
    pub unary: &'a [Felt],
    pub ts: Option<Felt>,
}

/// ★ One slot position's table digest as [`DIGEST_HALVES`] `u32` halves (module header): by height, the
/// one-hot selection of its kind's per-height constants with `Σ e_h = presence` asserted; CPU,
/// the in-circuit hash of its template with the height and `ts_base` words from cells. An absent
/// by-height slot gives zeros; an absent CPU slot gives the hash at height 0 (never read on a
/// live step: the walk visits present slots only).
pub(crate) fn emit_slot_digest(
    b: &mut LfmBuilder,
    d: &SlotDigest,
    cells: &DigestSlotCells<'_>,
    mutation: DigestMutation,
) -> Result<[Felt; DIGEST_HALVES], String> {
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    let u = |k: usize| -> Felt {
        match k {
            0 => cells.presence,
            k => cells.unary.get(k - 1).copied().unwrap_or(zero),
        }
    };
    match d {
        SlotDigest::ByHeight(by) => {
            let hs: Vec<usize> = by.iter().map(|x| x.0).collect();
            if hs.is_empty()
                || hs.windows(2).any(|w| w[1] != w[0] + 1)
                || hs[hs.len() - 1] > cells.unary.len()
            {
                return Err(format!(
                    "route 2 D12.2: a slot's admitted heights {hs:?} are not contiguous within {} \
                     unary cells",
                    cells.unary.len()
                ));
            }
            let mut halves = [zero; DIGEST_HALVES];
            let mut sum = zero;
            for (i, (h, _)) in by.iter().enumerate() {
                let e = b.sub(u(*h), u(*h + 1));
                sum = b.add(sum, e);
                let pick = if mutation == DigestMutation::OtherHeight && by.len() > 1 {
                    if i + 1 < by.len() { i + 1 } else { i - 1 }
                } else {
                    i
                };
                let c = const_halves(b, &by[pick].1);
                for w in 0..DIGEST_HALVES {
                    halves[w] = b.mul_add(e, c[w], halves[w]);
                }
            }
            if mutation != DigestMutation::NoRangeSum {
                b.assert_eq(sum, cells.presence);
            }
            Ok(halves)
        }
        SlotDigest::Cpu { template, ts_words } => {
            let ts = cells
                .ts
                .ok_or("route 2 D12.2: a CPU slot without its ts_base cell")?;
            let mut halves: Vec<Felt> = template
                .chunks_exact(4)
                .map(|c| {
                    let v = u32::from_le_bytes(c.try_into().expect("four bytes"));
                    b.felt_const(FE::from(u64::from(v)))
                })
                .collect();
            let h0 = LABEL_BYTES / 4;
            halves[h0] = cells.height;
            // `θ = 0` (the first CPU record): a negative constant's word wraps (two's
            // complement, as `table_digest` writes `value as u64`).
            let first = {
                let nz = super::edsl::is_nonzero(b, ts);
                b.sub(one, nz.as_felt())
            };
            let two32 = b.felt_const(FE::from(1u64 << 32));
            let ones = b.felt_const(FE::from(u64::from(u32::MAX)));
            for &(k, c) in ts_words {
                let at = (LABEL_BYTES + 8 * k) / 4;
                let cf = if c >= 0 {
                    b.felt_const(FE::from(c as u64))
                } else {
                    let m = b.felt_const(FE::from(c.unsigned_abs()));
                    b.sub(zero, m)
                };
                // Review R-ROUTE2-LOCALARGUE L3: the word is `ts_base + c` as a u64, written here
                // as its low half with a zero high half: exact only while `ts_base + c < 2^32`.
                // `validate_heights` (`lib.rs` `BlockAirInputs::new`, `cpu.rs`) caps the CPU rows
                // at `MAX_CPU_ROWS = 2^30 − 1`, so every `ts_base ≤ 4·(2^30 − 1 − 4)` and, with the
                // CPU AIR's constants on these words (timestamp offsets −4..=2; the template check
                // above bounds them below by `−stride`), `ts_base + c < 2^32`. The fixed-key
                // verifier relies on that cap (D2's rebuild list).
                let lo = b.add(ts, cf);
                if c >= 0 {
                    halves[at] = lo;
                    halves[at + 1] = zero;
                } else {
                    halves[at] = b.mul_add(first, two32, lo);
                    halves[at + 1] = b.mul(first, ones);
                }
            }
            // The table digest is the fresh transcript's binding state over the template, one node
            // wide (`stark::multilinear_block::node_digest`): 40 bytes under `blake2b-320`, its
            // tail word's two padding lanes dropped.
            let mut t = WhirTranscript::for_builder(b);
            t.absorb_runtime_halves(&halves);
            let digest = t.state_digest_wide(b);
            let mut lanes: Vec<Felt> = digest.iter().flat_map(|c| b.unpack(*c)).collect();
            lanes.truncate(DIGEST_HALVES);
            lanes.try_into().map_err(|l: Vec<Felt>| {
                format!("route 2 D12.2: a CPU digest of {} halves", l.len())
            })
        }
    }
}

/// ★ A local group's continuation `answers[..t] ‖ label ‖ D_0 ‖ … ‖ D_{S−1}` as ONE bounded tail
/// of its local sponge's segment (module header). `by_pos` is each slot position's digest
/// ([`emit_slot_digest`]); step `i` contributes `live_i · by_pos[walk[i]]` ([`DIGEST_HALVES`] cap
/// tables over the positions, read at `walk[i]`: the caller binds `walk` and `live`, the partition
/// walk's cells, `live` a prefix unary). The length `E·t + 32 + D·Σ live_i` (`E` an answer's
/// bytes, `8·EXT_DEGREE`: 24, 32 on the quartic; `D` a digest's, 32, 40 under `blake2b-320`) is
/// muxed by `t`'s one-hot (`(t, bit)` pairs); the reachable lengths are every (t, n ≥ 1) pair,
/// distinct (asserted).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_local_digest_tail(
    b: &mut LfmBuilder,
    own: &mut WhirTranscript,
    answers: &[Ext],
    t_onehot: &[(usize, Felt)],
    label: &[u8],
    by_pos: &[[Felt; DIGEST_HALVES]],
    walk: &[Felt],
    live: &[Felt],
) -> Result<(), String> {
    use super::transcript_replay::felt_be_halves;
    use crate::tables::types::EXT_DEGREE;
    const PER_EXT: usize = 8 * EXT_DEGREE;
    let s = walk.len();
    if label.len() != LABEL_BYTES || live.len() != s || s == 0 || by_pos.len() < s {
        return Err(format!(
            "route 2 D12.2: a local digest tail of a {}-byte label, {s} steps, {} live cells, {} \
             positions",
            label.len(),
            live.len(),
            by_pos.len()
        ));
    }
    let t_max = t_onehot.iter().map(|x| x.0).max().unwrap_or(0);
    if t_max > answers.len() || t_onehot.iter().any(|x| x.0 == 0) {
        return Err(format!(
            "route 2 D12.2: the t one-hot over {:?}, {} answer slots",
            t_onehot.iter().map(|x| x.0).collect::<Vec<_>>(),
            answers.len()
        ));
    }
    let ans: Vec<Vec<Felt>> = answers[..t_max]
        .iter()
        .map(|a| {
            let lanes = b.unpack(a.as_cell());
            lanes[..EXT_DEGREE]
                .iter()
                .flat_map(|&c| felt_be_halves(b, c))
                .collect()
        })
        .collect();
    let lab: Vec<Felt> = label
        .chunks_exact(4)
        .map(|c| {
            let v = u32::from_le_bytes(c.try_into().expect("four bytes"));
            b.felt_const(FE::from(u64::from(v)))
        })
        .collect();
    // Step i's digest: one table a half over the positions, each read at walk[i], times live_i.
    let tables: Vec<super::builder::CapHandle> = (0..DIGEST_HALVES)
        .map(|w| {
            let col: Vec<super::builder::Cell> = by_pos.iter().map(|d| d[w].as_cell()).collect();
            b.cap_table(&col)
        })
        .collect();
    let mut digests: Vec<Felt> = Vec::with_capacity(DIGEST_HALVES * s);
    for i in 0..s {
        for &tab in &tables {
            let v = Felt(b.cap_read_at(tab, walk[i]).addr());
            digests.push(b.mul(live[i], v));
        }
    }
    let zero = b.felt_const(FE::zero());
    let total = ans.len() * PER_EXT / 4 + lab.len() + digests.len();
    let mut out: Vec<Option<Felt>> = vec![None; total];
    let mut len = zero;
    let mut reachable = Vec::new();
    for &(t, bit) in t_onehot {
        let cand = ans[..t].iter().flatten().chain(&lab).chain(&digests);
        for (i, &h) in cand.enumerate() {
            let w = b.mul(bit, h);
            out[i] = Some(match out[i] {
                None => w,
                Some(acc) => b.add(acc, w),
            });
        }
        let c = b.felt_const(FE::from((PER_EXT * t) as u64));
        len = b.mul_add(bit, c, len);
        for n in 1..=s {
            reachable.push(PER_EXT * t + LABEL_BYTES + DIGEST_BYTES * n);
        }
    }
    let mut sorted = reachable.clone();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err("route 2 D12.2: two (t, n) pairs reach one length".into());
    }
    let label_len = b.felt_const(FE::from(LABEL_BYTES as u64));
    len = b.add(len, label_len);
    let per = b.felt_const(FE::from(DIGEST_BYTES as u64));
    for &l in live {
        len = b.mul_add(l, per, len);
    }
    let halves: Vec<Felt> = out.into_iter().map(|h| h.unwrap_or(zero)).collect();
    // B2CTR: the bounded tail's length is a cell; under BLAKE2b its final compression's counter is
    // that length past the segment's fixed bytes (lane 118's data-counter head).
    own.absorb_halves_bounded(&halves, len, &reachable);
    Ok(())
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl::WrapHash;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_base, word_as_ext};
    use crate::tables::types::{FEE, GoldilocksExtension};
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use multilinear::whir_hash::WhirSponge;
    use stark::multilinear_block::TableDigest;

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true)
    }

    /// A slot's arena words: presence, height, its 27 unary cells, its `ts_base`.
    fn slot_words(present: bool, h: usize, ts: u64) -> Vec<LfmWord> {
        let h = if present { h } else { 0 };
        let mut w = vec![
            base_word(FE::from(u64::from(present))),
            base_word(FE::from(h as u64)),
        ];
        w.extend((1..=27).map(|k| base_word(FE::from(u64::from(h >= k)))));
        w.push(base_word(FE::from(ts)));
        w
    }

    const SLOT_WORDS: u32 = 30;

    /// The slot cells at arena words `at..at + SLOT_WORDS` ([`slot_words`]).
    fn hint_slot(
        b: &mut LfmBuilder,
        a: crate::lfm::instr::ArenaId,
        at: u32,
    ) -> (Felt, Felt, Vec<Felt>, Felt) {
        let presence = b.hint_felt(a, at);
        let height = b.hint_felt(a, at + 1);
        let unary = (0..27).map(|k| b.hint_felt(a, at + 2 + k)).collect();
        let ts = b.hint_felt(a, at + 29);
        (presence, height, unary, ts)
    }

    fn halves_of(d: &[u8]) -> Vec<u64> {
        d.chunks_exact(4)
            .map(|c| u64::from(u32::from_le_bytes(c.try_into().unwrap())))
            .collect()
    }

    fn publics(words: &[(u32, LfmWord)]) -> Vec<u64> {
        words
            .iter()
            .map(|(_, w)| word_as_base(w).expect("a base word").canonical())
            .collect()
    }

    /// ★ D12.2 (FRONT M1, the CPU part; "CPU with ts_base 0 and nonzero"): the in-circuit CPU
    /// digest (the canonical CPU AIR's template, height and `ts_base` words from cells) is the
    /// native `table_digest` of the CPU AIR built at that `ts_base`, at three (height, ts_base)
    /// pairs: the first CPU record (`ts_base` 0: negative constants wrap), the smallest nonzero
    /// (4), and a two-table base. The host value [`slot_digest_host`] too.
    #[test]
    fn a_cpu_digest_in_circuit_is_the_native_digest() {
        let opts = crate::ProofOptions::default_test_options();
        let air = |ts: u64| crate::table_airs::create_cpu_air(&opts, ts);
        let (width, pre) = (113usize, crate::tables::cpu::NUM_PRECOMPUTED_COLS);
        use stark::traits::AIR;
        let d = cpu_digest_template(
            air(0).bus_interactions(),
            air(1).bus_interactions(),
            width,
            pre,
            crate::tables::cpu::TIMESTAMP_STRIDE,
        )
        .expect("the canonical CPU's template");
        let SlotDigest::Cpu { ts_words, .. } = &d else {
            panic!("a CPU template")
        };
        assert!(
            ts_words.iter().any(|w| w.1 < 0),
            "a negative constant is exercised at ts_base 0"
        );
        for (h, ts) in [(18usize, 0u64), (20, 4), (21, 4 * ((1 << 21) + (1 << 20)))] {
            let native = stark::multilinear_block::table_digest::<GoldilocksExtension, WhirSponge>(
                h,
                width,
                pre,
                air(ts).bus_interactions(),
            );
            assert_eq!(
                slot_digest_host::<WhirSponge>(&d, h, ts),
                Some(native),
                "host at ({h}, {ts})"
            );
            let mut b = builder();
            let a = b.declare_arena(SLOT_WORDS);
            let (presence, height, unary, tsc) = hint_slot(&mut b, a, 0);
            let halves = emit_slot_digest(
                &mut b,
                &d,
                &DigestSlotCells {
                    presence,
                    height,
                    unary: &unary,
                    ts: Some(tsc),
                },
                DigestMutation::Honest,
            )
            .expect("emits");
            for f in halves {
                b.public(f.as_cell());
            }
            let got = execute(&compile(b.finish()), &[slot_words(true, h, ts)])
                .expect("executes")
                .public_words;
            assert_eq!(publics(&got), halves_of(&native), "circuit at ({h}, {ts})");
        }
    }

    /// The by-height selection: per-height constants (arbitrary), slots present at two heights
    /// of one kind and an absent one. Honest: each present slot's halves are its height's
    /// digest, the absent slot's zero. `OtherHeight` (FRONT M1's mutant) moves them. A present
    /// slot past the capacity has no execution (`Σ e_h = presence`), and executes under
    /// `NoRangeSum` (the assert is the barrier).
    #[test]
    fn a_by_height_digest_is_the_slots_heights() {
        let by: Vec<(usize, TableDigest)> = (1..=5)
            .map(|h| (h, core::array::from_fn(|i| (h * 31 + i * 7) as u8)))
            .collect();
        let d = SlotDigest::ByHeight(by.clone());
        let run = |present: bool, h: usize, m: DigestMutation| {
            let mut b = builder();
            let a = b.declare_arena(SLOT_WORDS);
            let (presence, height, unary, _) = hint_slot(&mut b, a, 0);
            let halves = emit_slot_digest(
                &mut b,
                &d,
                &DigestSlotCells {
                    presence,
                    height,
                    unary: &unary,
                    ts: None,
                },
                m,
            )
            .expect("emits");
            for f in halves {
                b.public(f.as_cell());
            }
            execute(&compile(b.finish()), &[slot_words(present, h, 0)])
                .map(|o| publics(&o.public_words))
        };
        for h in [2usize, 5] {
            let want = halves_of(&by[h - 1].1);
            assert_eq!(run(true, h, DigestMutation::Honest).unwrap(), want);
            assert_ne!(run(true, h, DigestMutation::OtherHeight).unwrap(), want);
        }
        assert_eq!(
            run(false, 0, DigestMutation::Honest).unwrap(),
            vec![0; DIGEST_HALVES]
        );
        assert!(
            run(true, 6, DigestMutation::Honest).is_err(),
            "past the capacity: no execution"
        );
        assert_eq!(
            run(true, 6, DigestMutation::NoRangeSum).unwrap(),
            vec![0; DIGEST_HALVES],
            "without the range sum it executes (the assert is the barrier)"
        );
    }

    /// ★ D12.2 (FRONT M1's test): a local group's `answers[..t] ‖ label ‖ digests` at data shape
    /// is the host transcript, `(z_g, α_g)` the host's, at every t from 1 to 4. The slot list
    /// holds two tables of ONE kind at different heights, an absent slot BEFORE a present one,
    /// member order unlike slot order (the walk `[3, 1, 2]` then two dead steps), so the dead
    /// steps and the compaction are exercised. Mutants: the walk's second step reads the third
    /// table's slot (member order lost), a step past the members live (one more digest), and
    /// the other height's digest for one of the two same-kind tables: each moves the draws.
    #[test]
    fn a_local_digest_tail_is_the_host_transcript() {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum M {
            Honest,
            WalkSwap,
            ExtraLive,
            OtherHeight,
        }
        let kind_a: Vec<(usize, TableDigest)> = (1..=4)
            .map(|h| (h, core::array::from_fn(|i| (h * 13 + i * 3 + 1) as u8)))
            .collect();
        let kind_b: Vec<(usize, TableDigest)> = (1..=6)
            .map(|h| (h, core::array::from_fn(|i| (h * 17 + i * 5 + 2) as u8)))
            .collect();
        // Positions: (kind, present, height).
        let pos: [(usize, bool, usize); 5] = [
            (0, false, 0),
            (0, true, 3),
            (0, true, 1),
            (1, true, 4),
            (1, false, 0),
        ];
        let members = [3usize, 1, 2];
        let walk_honest = [3usize, 1, 2, 0, 4];
        let label: [u8; 32] = core::array::from_fn(|i| (200 - i) as u8);
        let lprefix = *b"local-prefix-16b";
        // Every coordinate nonzero, the fourth too on the quartic.
        let fee = |k: u64| {
            FEE::new(core::array::from_fn(|i| {
                FE::from([k, k + 11, 5 * k + 3, 7 * k + 5][i])
            }))
        };
        let digest_of = |p: usize| -> TableDigest {
            let (k, _, h) = pos[p];
            let by = if k == 0 { &kind_a } else { &kind_b };
            by.iter().find(|x| x.0 == h).unwrap().1
        };
        for t in 1..=4usize {
            let answers: Vec<FEE> = (0..4)
                .map(|p| {
                    if p < t {
                        fee(p as u64 + 1)
                    } else {
                        FEE::zero()
                    }
                })
                .collect();
            let run = |m: M| -> Vec<FEE> {
                let mut words: Vec<LfmWord> = answers.iter().map(ext_word).collect();
                words.push(base_word(FE::from(t as u64)));
                for &(_, present, h) in &pos {
                    words.extend(slot_words(present, h, 0));
                }
                let mut walk = walk_honest;
                if m == M::WalkSwap {
                    walk.swap(1, 2);
                }
                words.extend(walk.iter().map(|&s| base_word(FE::from(s as u64))));
                let live_n = if m == M::ExtraLive { 4 } else { 3 };
                words.extend((0..5).map(|i| base_word(FE::from(u64::from(i < live_n)))));
                let mut b = builder();
                let a = b.declare_arena(words.len() as u32);
                let mut at = 0u32;
                let ans: Vec<Ext> = (0..4)
                    .map(|_| {
                        at += 1;
                        b.hint_word(a, at - 1).as_ext()
                    })
                    .collect();
                let tc = b.hint_felt(a, at);
                at += 1;
                let onehot =
                    super::super::route2_open::emit_value_onehot(&mut b, tc, &[1, 2, 3, 4]);
                let mut by_pos = Vec::new();
                for (p, &(k, _, _)) in pos.iter().enumerate() {
                    let (presence, height, unary, _) = hint_slot(&mut b, a, at);
                    at += SLOT_WORDS;
                    let d = SlotDigest::ByHeight(if k == 0 {
                        kind_a.clone()
                    } else {
                        kind_b.clone()
                    });
                    let mm = if m == M::OtherHeight && p == 1 {
                        DigestMutation::OtherHeight
                    } else {
                        DigestMutation::Honest
                    };
                    by_pos.push(
                        emit_slot_digest(
                            &mut b,
                            &d,
                            &DigestSlotCells {
                                presence,
                                height,
                                unary: &unary,
                                ts: None,
                            },
                            mm,
                        )
                        .expect("emits"),
                    );
                }
                let walk: Vec<Felt> = (0..5).map(|i| b.hint_felt(a, at + i)).collect();
                let live: Vec<Felt> = (0..5).map(|i| b.hint_felt(a, at + 5 + i)).collect();
                let mut own = WhirTranscript::for_builder(&mut b);
                own.absorb_const_bytes(&lprefix);
                let _ = own.sample_ext(&mut b);
                emit_local_digest_tail(
                    &mut b, &mut own, &ans, &onehot, &label, &by_pos, &walk, &live,
                )
                .expect("the tail emits");
                for _ in 0..2 {
                    let d = own.sample_ext(&mut b);
                    b.public(d.as_cell());
                }
                execute(&compile(b.finish()), &[words])
                    .unwrap_or_else(|e| panic!("{m:?} at t {t} executes: {e:?}"))
                    .public_words
                    .iter()
                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                    .collect()
            };
            let mut h = WhirSponge::new(&[]);
            h.append_bytes(&lprefix);
            let _: FEE = h.sample_field_element();
            for v in &answers[..t] {
                h.append_field_element(v);
            }
            h.append_bytes(&label);
            for &p in &members {
                h.append_bytes(&digest_of(p));
            }
            let want: Vec<FEE> = vec![h.sample_field_element(), h.sample_field_element()];
            assert_eq!(run(M::Honest), want, "t {t}: (z_g, α_g) are the host's");
            for m in [M::WalkSwap, M::ExtraLive, M::OtherHeight] {
                assert_ne!(run(m), want, "t {t}: {m:?} moves the draws");
            }
        }
    }
}
