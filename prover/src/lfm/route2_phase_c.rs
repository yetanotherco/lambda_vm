//! Route 2, B5: phase C's consumers at bounded size, after a routed stream's phase G and
//! [`super::route2_routing::emit_phase_c_entry`] (`ξ`, the claims, `λ`).
//!
//! **Counted constraint rounds** ([`emit_counted_rounds`]). Natively `sumcheck::verify` runs
//! `num_vars_max` rounds of `degree_max` evaluations each (the value at 0 recovered from the
//! running claim), absorbing a round's evaluations and drawing its challenge. A tuple program
//! runs `K` round slots (`K` = the height cap): slot `k` is live iff `k < num_vars_max` (the
//! group's unary height, from B1's cells); a live slot absorbs its first `D` values as one bounded
//! segment (`D` the degree, a cell over the reachable degrees) and draws; a dead slot's
//! transcript state is muxed back (an exact no-op; its values are canonical zeros, the bounded
//! segment's zero tail at length 0). The running claim is interpolated at every reachable degree
//! and the degree's one-hot selects it; a dead slot keeps it.
#![allow(
    clippy::cloned_ref_to_slice_refs,
    reason = "tests: one-element slices kept as written"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]
#![allow(
    dead_code,
    reason = "route-2 PoC: items kept for the staged pieces and their tests"
)]

use super::builder::{Bit, Ext, Felt, LfmBuilder};
use super::route2_counts::mux_squeezed_state;
use super::whir_poly::emit_sumcheck_round;
use super::whir_transcript::WhirTranscript;
use crate::tables::types::FE;

/// The batched-rule degree `D_T = max(d_C + 1, 2)` (`ArgueShape::degree`) of a record kind's table.
/// MEASURED one value a kind over the 51 v0.3.1 statements
/// (`route2_routing::tests::route2_b5_kind_degrees_of_fresh_statements`); a verifier constant,
/// and admission refuses a table whose degree differs ([`check_kind_degrees`]).
pub(crate) fn kind_degree(kind: &str) -> Option<usize> {
    Some(match kind {
        #[cfg(feature = "route2-160")]
        "ARITH256_WIDE" | "BLAKE2B" => 3,
        #[cfg(feature = "route2-160")]
        "BLAKE2B_ROUND" => 4,
        "BITWISE" | "BYTEWISE" | "DECODE" | "HALT" | "JUMPDEST_STEP" | "KECCAK_RC"
        | "LOCAL_BYTES" | "PAGE_P" | "PAGE_W" | "PAGE_Z" | "REGISTER" | "SHA256_K" => 2,
        "ARITH256_DIV" | "BN254" | "BSWAP64" | "DVRM" | "EQ" | "JUMPDEST" | "KECCAK_RND"
        | "MEMW_R" | "MEMW_W" | "MEM_LOAD8" | "MEM_STORE8" | "MUL" | "SHA256" => 3,
        "ARITH256" | "BRANCH" | "COPY_W" | "CPU" | "CPU32" | "ECDAS" | "ECDAS_BN254"
        | "ECREC_W" | "FP254" | "FP2_254" | "FP2_381" | "FP381" | "KECCAK_W" | "LT"
        | "MEM_LOAD2W" | "MEM_LOADW" | "MEM_STORE2W" | "MEM_STOREW" | "SHA256_ROUND"
        | "SHA256_SCHEDULE" | "SHIFT" => 4,
        _ => return None,
    })
}

/// A record kind's capacity: the tallest log height its typed phase-C body is compiled at (the
/// slot's `shape.num_vars`). The 160-bit suite covers production chunk limits and the
/// reachable heights of unchunked tables under their class's stack envelope. The 128-bit
/// suite keeps the observed maxima from the 51 v0.3.1 statements
/// (`route2_routing::tests::route2_kind_heights_of_fresh_statements`).
pub(crate) fn kind_capacity(kind: &str) -> Option<usize> {
    #[cfg(feature = "route2-160")]
    {
        use crate::block_whir::slot_plan::{CAP, GROUP_CELLS};
        use crate::call_tables::{
            ARITHMETIC_ROWS_PER_TABLE, BN254_CALL_MAX_VARS, FIELD_CALL_MAX_VARS,
        };
        use crate::tables::{decode, ecrec_w, sha256};

        // Use the block producer's cuts. DECODE and ECREC_W are unchunked,
        // so bound their typed bodies by the cells their class can open.
        match kind {
            "ARITH256" | "ARITH256_DIV" | "ARITH256_WIDE" => {
                return Some(ARITHMETIC_ROWS_PER_TABLE.ilog2() as usize);
            }
            "BLAKE2B" => return Some(crate::tables::blake2b::CALL_CUT_LOG2),
            "BLAKE2B_ROUND" => return Some(crate::tables::blake2b::ROUND_CUT_LOG2),
            "BN254" => return Some(BN254_CALL_MAX_VARS),
            "BRANCH" | "BYTEWISE" | "CPU32" | "DVRM" | "LT" | "MEM_STORE2W" | "MEM_STOREW" => {
                return Some(crate::block_whir::BLOCK_MAX_ROWS.ilog2() as usize);
            }
            "DECODE" => return Some(((1usize << CAP) / decode::cols::NUM_COLUMNS).ilog2() as usize),
            "ECREC_W" => {
                return Some((GROUP_CELLS / ecrec_w::cols::NUM_COLUMNS as u128).ilog2() as usize);
            }
            "FP254" => return Some(FIELD_CALL_MAX_VARS),
            "SHA256" => return Some(sha256::CUT_LOG2),
            _ => {}
        }
    }
    Some(match kind {
        "HALT" => 0,
        "KECCAK_RC" => 5,
        "REGISTER" | "SHA256_K" => 6,
        "BN254" => 10,
        "ECREC_W" | "SHA256" => 11,
        "DVRM" => 13,
        "JUMPDEST_STEP" => 14,
        "ARITH256_DIV" | "FP254" => 15,
        "KECCAK_RND" | "LOCAL_BYTES" => 16,
        "ARITH256" | "ECDAS" | "ECDAS_BN254" | "JUMPDEST" | "KECCAK_W" | "SHA256_ROUND"
        | "SHA256_SCHEDULE" => 17,
        "BRANCH" | "FP2_254" | "FP2_381" | "FP381" => 18,
        "BSWAP64" | "CPU32" | "MEM_STORE2W" | "PAGE_P" | "PAGE_Z" => 19,
        "BITWISE" | "BYTEWISE" | "COPY_W" | "LT" | "MEM_STOREW" => 20,
        "CPU" | "DECODE" | "EQ" | "MEMW_R" | "MEMW_W" | "MEM_LOAD2W" | "MEM_LOAD8"
        | "MEM_LOADW" | "MEM_STORE8" | "MUL" | "SHIFT" => 21,
        "PAGE_W" => 15,
        _ => return None,
    })
}

/// A record kind's lowest admitted height in phase C (the one-hot's floor): 0 for HALT, the only
/// kind with a one-row table (the lead's ruling 12-12: its presence comes from B1's presence
/// cell, never the unary cells), 1 for every other kind (floor = presence).
pub(crate) fn kind_lo(kind: &str) -> usize {
    usize::from(kind != "HALT")
}

/// Admission (host): every table of the frame has its kind's degree ([`kind_degree`]) and reads
/// no shifted row ([`check_table_kind`]); a named refusal otherwise.
pub(crate) fn check_kind_degrees(frame: &crate::block_whir::BlockFrame) -> Result<(), String> {
    use stark::multilinear_table::ArgueShape;
    let refs = frame.airs.air_refs();
    for &air in &frame.order {
        let (w, v) = frame.shapes[air];
        let layout = crate::multilinear_prove::layout_of(refs[air], w, v)
            .map_err(|e| format!("route 2: table {}: layout {e:?}", refs[air].name()))?;
        check_table_kind(refs[air].name(), &ArgueShape::of(&layout.statement()))?;
    }
    Ok(())
}

/// One table's kind rules under route 2: its degree is its kind's ([`kind_degree`]), and no
/// committed factor reads a shifted row. The second is Rd at data shape: a tuple program has no
/// claim reduction (natively only a shifted table keeps one), so every member's column claims
/// are its factor values at its row point (`emit_direct_columns` in its typed body). MEASURED: no
/// table of the 51 v0.3.1 statements is shifted
/// (`route2_routing::tests::route2_b5_kind_degrees_of_fresh_statements`); `ArgueShape::shifted`
/// is a property of the kind's constraints, not of its height. A shifted kind is a completeness
/// refusal, never a soundness one.
pub(crate) fn check_table_kind(
    name: &str,
    shape: &stark::multilinear_table::ArgueShape,
) -> Result<(), String> {
    let kind = crate::block_whir::slot_plan::kind_of(name);
    if kind_degree(&kind) != Some(shape.degree) {
        return Err(format!(
            "route 2: table {name} (kind {kind}) has degree {}, the kind's is {:?}",
            shape.degree,
            kind_degree(&kind)
        ));
    }
    no_shift(name, shape)
}

/// The no-shift rule alone (review R-ROUTE2-8C): a table none of whose committed factors reads a
/// shifted row, so its column claims are its factor values (the fixed entry's direct projection)
/// and the carried opening's entry is phase C's factor occurrence followed by the columns.
pub(crate) fn no_shift(
    name: &str,
    shape: &stark::multilinear_table::ArgueShape,
) -> Result<(), String> {
    if shape.shifted {
        let kind = crate::block_whir::slot_plan::kind_of(name);
        return Err(format!(
            "route 2: table {name} (kind {kind}) reads a shifted row: a tuple program has no \
             claim reduction"
        ));
    }
    Ok(())
}

/// [`no_shift`] over every table of an admitted frame, each AIR on its own: shiftedness is a
/// property of the AIR's constraint program, and one (name, width) can denote several programs
/// (CPU's AIR carries its timestamp base, REGISTER's its final PC timestamp; review
/// R-ROUTE2-8C-R2 (b)), so no table is skipped by key. One of route 2's statement rules
/// (`slot_plan::r2_statement_checks`), run by governance (`whir_block::r2_leaf_governs`, D14).
pub(crate) fn check_no_shift(frame: &crate::block_whir::BlockFrame) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    for &air in &frame.order {
        if reads_shifted_row(refs[air]) {
            let name = refs[air].name();
            let kind = crate::block_whir::slot_plan::kind_of(name);
            return Err(format!(
                "route 2: table {name} (kind {kind}) reads a shifted row: a tuple program has no \
                 claim reduction"
            ));
        }
    }
    Ok(())
}

/// Whether `air`'s multilinear statement reads a shifted row (`ArgueShape::shifted` of its
/// layout), without building the layout: a trace read at a nonzero frame offset among the nodes
/// its base roots reach. The layout's factor sources are exactly those live reads (and the
/// unshifted main columns), so this is the same predicate (checked equal on every release AIR
/// variant and on a shifted one), at about 0.5 ms a statement against 10.7 ms through the
/// layouts (MEASURED, laptop, 51 statements).
pub(crate) fn reads_shifted_row(
    air: &dyn stark::traits::AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = crate::tables::types::GoldilocksExtension,
        PublicInputs = (),
    >,
) -> bool {
    let program = air.constraint_program();
    let live = stark::multilinear_air::live_nodes(program, &program.roots[..program.num_base]);
    program.nodes.iter().zip(&live).any(|(op, &l)| {
        l && matches!(op, stark::constraint_ir::Op::Var { offset, .. } if *offset != 0)
    })
}

/// A group's `degree_max` as a one-hot over `reachable` (ascending, starting at 2: natively the
/// default of a group with no table), derived from its B1 slots' presence cells and their kinds'
/// degrees (program constants of the tuple): `[D ≥ d] = OR` of the presence of the slots whose
/// kind's degree is at least `d`, and `[D = d] = [D ≥ d] − [D ≥ next]`. Refuses (at build) a kind
/// whose degree is outside `reachable`.
pub(crate) fn emit_group_degree(
    b: &mut LfmBuilder,
    slots: &[super::route2_descriptor::SlotCells],
    kinds: &[&str],
    reachable: &[usize],
) -> Result<Vec<Felt>, String> {
    assert_eq!(slots.len(), kinds.len(), "a kind a slot");
    assert!(
        reachable.first() == Some(&2) && reachable.windows(2).all(|w| w[1] == w[0] + 1),
        "reachable degrees are 2, 3, … consecutive"
    );
    let top = *reachable.last().expect("a degree");
    let degrees: Vec<usize> = kinds
        .iter()
        .map(|k| kind_degree(k).ok_or_else(|| format!("{k}: no kind degree")))
        .collect::<Result<_, _>>()?;
    if let Some(d) = degrees.iter().find(|&&d| d > top) {
        return Err(format!(
            "a kind of degree {d} past the reachable {reachable:?}"
        ));
    }
    let one = b.felt_const(FE::one());
    let ge: Vec<Felt> = reachable
        .iter()
        .map(|&d| {
            if d == 2 {
                return one;
            }
            let mut none = one;
            for (s, &dk) in slots.iter().zip(&degrees) {
                if dk >= d {
                    let not = b.sub(one, s.presence);
                    none = b.mul(none, not);
                }
            }
            b.sub(one, none)
        })
        .collect();
    Ok((0..ge.len())
        .map(|i| match ge.get(i + 1) {
            Some(&next) => b.sub(ge[i], next),
            None => ge[i],
        })
        .collect())
}

/// A test-only deviation (see `route2_sponge::Mutation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum RoundsMutation {
    Honest,
    /// A dead round slot's transcript state is kept (not muxed back).
    DeadRoundAdvances,
    /// Every round absorbs `D_cap` values whatever the degree.
    FullWidth,
}

/// The degree as a one-hot over `reachable` (ascending): `bits[i] = [D = reachable[i]]`, each held
/// boolean, summing to one; returns `D` as a cell. NOT YET BOUND: the caller must tie the bits to
/// the admitted statement (natively `degree_max` over the group's tables, a function of which
/// kinds are present: derivable from B1's presence cells and a per-kind degree constant).
pub(crate) fn emit_degree_onehot(b: &mut LfmBuilder, bits: &[Felt], reachable: &[usize]) -> Felt {
    assert_eq!(bits.len(), reachable.len(), "one bit a reachable degree");
    let one = b.felt_const(FE::one());
    let zero = b.felt_const(FE::zero());
    let mut sum = zero;
    let mut d = zero;
    for (&x, &deg) in bits.iter().zip(reachable) {
        let sq = b.mul(x, x);
        b.assert_eq(sq, x);
        sum = b.add(sum, x);
        let c = b.felt_const(FE::from(deg as u64));
        d = b.mul_add(x, c, d);
    }
    b.assert_eq(sum, one);
    d
}

/// Counted constraint rounds (module header). `nv` the live slots in unary (non-increasing,
/// boolean, held by the caller), `degree` the one-hot over `reachable` ([`emit_degree_onehot`]),
/// `rounds[k]` slot `k`'s `D_cap = max(reachable)` values. The transcript is post-squeeze on
/// entry (after `λ`) and stays so. Returns the `K` challenges (the first `num_vars_max` are the
/// point) and the residual claim.
pub(crate) fn emit_counted_rounds(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    claimed: Ext,
    nv: &[Felt],
    degree: (&[Felt], &[usize]),
    rounds: &[Vec<Ext>],
    mutation: RoundsMutation,
) -> (Vec<Ext>, Ext) {
    let (bits, reachable) = degree;
    let d_cap = *reachable.iter().max().expect("a reachable degree");
    assert_eq!(rounds.len(), nv.len(), "one round slot a live bit");
    let d = {
        let zero = b.felt_const(FE::zero());
        let mut d = zero;
        for (&x, &deg) in bits.iter().zip(reachable) {
            let c = b.felt_const(FE::from(deg as u64));
            d = b.mul_add(x, c, d);
        }
        d
    };
    let mut counts: Vec<usize> = std::iter::once(0)
        .chain(reachable.iter().copied())
        .collect();
    counts.sort_unstable();
    counts.dedup();
    let mut current = claimed;
    let mut point = Vec::with_capacity(rounds.len());
    for (values, &live) in rounds.iter().zip(nv) {
        assert_eq!(values.len(), d_cap, "D_cap values a round slot");
        let before = transcript
            .squeezed_state()
            .expect("a round slot starts post-squeeze");
        let count = match mutation {
            RoundsMutation::FullWidth => b.felt_const(FE::from(d_cap as u64)),
            _ => b.mul(live, d),
        };
        transcript.absorb_exts_bounded(b, values, count, &counts);
        let r = transcript.sample_ext(b);
        let after = transcript.squeezed_state().expect("a draw squeezes");
        if mutation != RoundsMutation::DeadRoundAdvances {
            *transcript = WhirTranscript::from_squeezed_state(mux_squeezed_state(
                b,
                Bit(live.addr()),
                &before,
                &after,
            ));
        }
        // The round at each reachable degree, selected by the one-hot; a dead slot keeps the
        // running claim.
        let mut next: Option<Ext> = None;
        for (&x, &deg) in bits.iter().zip(reachable) {
            let v = emit_sumcheck_round(b, current, &values[..deg], r);
            next = Some(match next {
                None => b.emul_base(v, x),
                Some(acc) => {
                    let t = b.emul_base(v, x);
                    b.eadd(acc, t)
                }
            });
        }
        let next = next.expect("a reachable degree");
        current = Ext(b
            .select(Bit(live.addr()), current.as_cell(), next.as_cell())
            .0
            .addr());
        point.push(r);
    }
    (point, current)
}

/// A test-only deviation of [`emit_claimed_sum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum ClaimedMutation {
    Honest,
    /// An absent member's claim enters the sum (its `p = 0, q = 1` give `λ²` a slot).
    AbsentCounted,
    /// Every member weighted by stride 5 (a local group's) in a global-only group.
    LocalStride,
}

/// Route 2, B5: phase C's claimed sum for one group, natively `verify_argue_classed`'s
/// `claimed = Σ_t λ^{s·t} · (λ·p_t + λ²·q_t [+ λ³·p^L_t + λ⁴·q^L_t])` over the group's tables
/// (stride `s` 3, or 5 in a group that argues local lookups). The tables are the stream's members,
/// present ones a prefix (each `present` a boolean cell the caller binds), so table `t`'s weight is
/// the fixed power `λ^{s·t}`; an absent member is multiplied by zero. `local` holds each member's
/// local pair where the group argues local lookups.
pub(crate) fn emit_claimed_sum(
    b: &mut LfmBuilder,
    lambda: Ext,
    present: &[Felt],
    global: &[(Ext, Ext)],
    local: Option<&[(Ext, Ext)]>,
    mutation: ClaimedMutation,
) -> Ext {
    use crate::tables::types::FEE;
    assert_eq!(present.len(), global.len(), "a claim a member");
    if let Some(l) = local {
        assert_eq!(l.len(), global.len(), "a local pair a member");
    }
    let l2 = b.emul(lambda, lambda);
    let l3 = b.emul(l2, lambda);
    let (l4, stride) = if local.is_some() || mutation == ClaimedMutation::LocalStride {
        let l4 = b.emul(l3, lambda);
        (Some(l4), b.emul(l4, lambda))
    } else {
        (None, l3)
    };
    let weights = super::whir_poly::emit_challenge_powers(b, stride, present.len());
    let mut acc = b.ext_const(&FEE::zero());
    for (t, &(p, q)) in global.iter().enumerate() {
        let lp = b.emul(lambda, p);
        let mut inner = b.emul_add(l2, q, lp);
        if let (Some(local), Some(l4)) = (local, l4) {
            let (pl, ql) = local[t];
            inner = b.emul_add(l3, pl, inner);
            inner = b.emul_add(l4, ql, inner);
        }
        let term = b.emul(weights[t], inner);
        let term = if mutation == ClaimedMutation::AbsentCounted {
            term
        } else {
            b.emul_base(term, present[t])
        };
        acc = b.eadd(acc, term);
    }
    acc
}

/// Route 2, B6 (kinds slice 5b in production form): one table's C-phase term at a data height,
/// natively [`super::whir_batch::emit_table_term`] at the table's own height `n`.
///
/// - `unary` holds `n` in unary over `cap` cells (`[n > i]`, B1's slot cells, boolean and
///   non-increasing: the caller holds them); `lo ≥ 1` is the kind's lowest admitted height. The
///   one-hot over `lo..=cap` is `[n > h − 1] − [n > h]` (a difference of unary cells); its sum
///   telescopes to `[n > lo − 1]`, asserted one (a height below `lo` has no execution).
/// - Each public selector is the one-hot sum of the selector at every admitted height, `eq(ξ, r)`
///   and the pair's row `eq` are products masked by the active bits (`r`, `ξ` and `claim_row` hold
///   `cap` coordinates, `claim_row` the claim's row coordinates, entries past the height unread:
///   [`emit_claim_split`]), and the bus statements
///   read the claim's interaction coordinates alone (`interaction`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_term_at_height(
    b: &mut LfmBuilder,
    shape: &super::whir_table::TableShape<'_>,
    unary: &[Felt],
    lo: usize,
    interaction: &[Ext],
    claim_row: &[Ext],
    z: Ext,
    alpha_powers: &[Ext],
    factor_values: &[Ext],
    ctx: &super::whir_batch::TermContext<'_>,
    padding: Option<Ext>,
) -> Ext {
    let one = b.felt_const(FE::one());
    emit_term_at_height_with(
        b,
        shape,
        unary,
        lo,
        interaction,
        claim_row,
        z,
        alpha_powers,
        factor_values,
        ctx,
        padding,
        one,
        TermMutation::Honest,
    )
}

/// A test-only deviation of [`emit_term_at_height`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum TermMutation {
    Honest,
    /// The one-hot reads one height up (`[n > h] − [n > h + 1]`): the selectors of height `h`
    /// for a table at `h + 1`.
    OneHotUp,
    /// `eq(ξ, r)` over every capped coordinate (the active bits ignored).
    FreeXiEq,
    /// The pair's row `eq` over every capped coordinate (the active bits ignored).
    FreeRowEq,
}

/// [`emit_term_at_height`] under a test mutation, with the floor cell `[n > lo − 1]` asserted equal
/// to `floor` at `lo ≥ 1` (one for a member that is always present; a typed slot's presence cell
/// otherwise, [`emit_slot_term`]: an absent slot's unary cells are all zero, B1); at `lo = 0` the
/// presence `floor` is the one-hot's top and nothing is asserted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_term_at_height_with(
    b: &mut LfmBuilder,
    shape: &super::whir_table::TableShape<'_>,
    unary: &[Felt],
    lo: usize,
    interaction: &[Ext],
    claim_row: &[Ext],
    z: Ext,
    alpha_powers: &[Ext],
    factor_values: &[Ext],
    ctx: &super::whir_batch::TermContext<'_>,
    padding: Option<Ext>,
    floor: Felt,
    mutation: TermMutation,
) -> Ext {
    let pair = TermPair {
        interaction,
        claim_row,
        bus: shape.bus,
        z,
        alpha_powers,
        extras: None,
    };
    emit_term_at_height_pairs(
        b,
        shape,
        unary,
        lo,
        [Some(pair), None],
        factor_values,
        ctx,
        padding,
        floor,
        mutation,
    )
}

/// A bus interaction's shape (the challenges factored out).
pub(crate) type BusShape =
    stark::multilinear_logup::InteractionShape<crate::tables::types::GoldilocksExtension>;

/// One LogUp pair of a term at a data height: the claim's interaction coordinates and its row
/// coordinates (`cap` entries, [`emit_claim_split`]), the class's interactions of the table, `z`
/// and the `α` powers of the class (route 2, item 1 (b): a group that argues local lookups gives a
/// table a global pair, a local pair, or both).
#[derive(Clone, Copy)]
pub(crate) struct TermPair<'a> {
    pub interaction: &'a [Ext],
    pub claim_row: &'a [Ext],
    pub bus: &'a [BusShape],
    pub z: Ext,
    pub alpha_powers: &'a [Ext],
    /// D10: per interaction, the fingerprint's instance constant the canonical `bus` leaves out
    /// (`None`: the bus is the instance's own).
    pub extras: Option<&'a [Ext]>,
}

/// [`emit_term_at_height_with`] over a table's two class pairs `[global, local]` (at least one;
/// natively `emit_table_term`'s `TablePairWires`): each present pair's row `eq` is counted by the
/// unary cells and enters as the pair's weight slot, as the native leg's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_term_at_height_pairs(
    b: &mut LfmBuilder,
    shape: &super::whir_table::TableShape<'_>,
    unary: &[Felt],
    lo: usize,
    pairs: [Option<TermPair<'_>>; 2],
    factor_values: &[Ext],
    ctx: &super::whir_batch::TermContext<'_>,
    padding: Option<Ext>,
    floor: Felt,
    mutation: TermMutation,
) -> Ext {
    use super::whir_batch::{PairWires, TablePairWires};
    use crate::tables::types::FEE;
    let cap = unary.len();
    assert!(lo <= cap, "admitted heights lo..=cap");
    assert!(
        pairs.iter().any(Option::is_some),
        "a table argues in a class"
    );
    assert!(
        ctx.r.len() >= cap
            && ctx.xi.len() >= cap
            && pairs.iter().flatten().all(|p| p.claim_row.len() == cap),
        "cap coordinates"
    );
    // The floor `[n > lo − 1] = floor` at `lo ≥ 1`. At `lo = 0` (a one-row kind: HALT, the lead's
    // ruling 12-12 and review R-ROUTE2-SHARES M2) the unary cells cannot carry presence, so
    // `[n > −1]` IS the presence cell (`floor`): the one-hot at height 0 is `presence − [n > 0]`
    // and the one-hots telescope to the presence, with no floor asserted.
    if lo >= 1 {
        b.assert_eq(unary[lo - 1], floor);
    }
    let zero_f = b.felt_const(FE::zero());
    let up = usize::from(mutation == TermMutation::OneHotUp);
    // `[n > j]` for `j ≥ −1` (index `j + 1`): the floor cell at `j = −1`, zero past the capacity.
    let ge = |j1: usize| match j1 {
        0 => floor,
        _ if j1 - 1 < cap => unary[j1 - 1],
        _ => zero_f,
    };
    let onehot: Vec<Felt> = (lo..=cap)
        .map(|h| b.sub(ge(h + up), ge(h + 1 + up)))
        .collect();
    let zero = b.ext_const(&FEE::zero());
    let one_e = b.ext_const(&FEE::one());
    let mut public: Vec<Ext> = shape
        .ir
        .public_selectors()
        .iter()
        .map(|sel| {
            let mut acc = zero;
            for h in lo..=cap {
                let v = super::whir_table::emit_selector(b, *sel, &ctx.r[..h]);
                let t = b.emul_base(v, onehot[h - lo]);
                acc = b.eadd(acc, t);
            }
            acc
        })
        .collect();
    let counted_eq = |b: &mut LfmBuilder, x: &[Ext], free: bool| -> Ext {
        let mut acc = one_e;
        for ((&xi, &ri), &a) in x.iter().zip(ctx.r).zip(unary) {
            let e = super::whir_poly::emit_eq_eval(b, &[xi], &[ri]);
            let f = if free {
                e
            } else {
                let m = b.esub(e, one_e);
                let f = b.emul_base(m, a);
                b.eadd(one_e, f)
            };
            acc = b.emul(acc, f);
        }
        acc
    };
    let free_xi = mutation == TermMutation::FreeXiEq;
    let free_row = mutation == TermMutation::FreeRowEq;
    public.push(counted_eq(b, &ctx.xi[..cap], free_xi));
    for pair in pairs.iter().flatten() {
        public.push(counted_eq(b, pair.claim_row, free_row));
    }
    let claims: Vec<Option<(Vec<Ext>, Ext, Ext)>> = pairs
        .iter()
        .map(|p| p.map(|p| (p.interaction.to_vec(), zero, zero)))
        .collect();
    let wires = |k: usize| -> Option<PairWires<'_>> {
        match (&pairs[k], &claims[k]) {
            (Some(p), Some(claim)) => Some(PairWires {
                claim,
                bus: p.bus,
                z: p.z,
                alpha_powers: p.alpha_powers,
            }),
            _ => None,
        }
    };
    super::whir_batch::emit_table_term_at_with(
        b,
        shape,
        TablePairWires {
            global: wires(0),
            local: wires(1),
        },
        factor_values,
        ctx,
        &public,
        0,
        padding,
        [
            pairs[0].as_ref().and_then(|p| p.extras),
            pairs[1].as_ref().and_then(|p| p.extras),
        ],
    )
}

/// A test-only deviation of [`emit_claim_split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum SplitMutation {
    Honest,
    /// The combine coordinates' count ignored (`ℓ` read as zero: the reads start at `L_cap`).
    NoShift,
    /// The row coordinates read from the point's start (the interaction count ignored).
    RowFromStart,
}

/// Route 2, B6: a member's claim point split at data shape into its interaction coordinates and
/// its row coordinates, the inputs of [`emit_term_at_height`].
///
/// The native claim point is `s' ‖ point[..tree]` (`ℓ` combine coordinates, then the tree's);
/// its first `k` coordinates are the interaction's and the last `n` the rows' (`ℓ + tree = k +
/// n`, a property of the admitted statement's routing: the verifier rebuilds the descriptor).
/// Here `claim` is a routed member's ([`super::route2_routing::MemberClaim`]: `s'` front-padded
/// to `L_cap` with zeros, `point` zero-padded), `chunks` its chunk count in unary (`C_cap` cells
/// `[c > j]`, the descriptor's), `k` the kind's interaction count (a program constant of the
/// typed body), `unary` its row height in unary (`[n > i]`, B1's cells). `ℓ = ⌈log₂ c⌉` is
/// counted from the chunk cells (`[ℓ > j] = [c > 2^j]`), and coordinate `i` of the native
/// point is entry `L_cap − ℓ + i` of `combine ‖ point`, read from one CAP table at a computed
/// index (zero sentinels past the end). The row coordinates are returned at `unary.len()`
/// entries; entries `i ≥ n` are whatever follows the point (unread: [`emit_term_at_height`]'s
/// row `eq` takes `1` at an inactive coordinate, so no mask is paid here).
pub(crate) fn emit_claim_split(
    b: &mut LfmBuilder,
    claim: &super::route2_routing::MemberClaim,
    chunks: &[Felt],
    k: usize,
    unary: &[Felt],
    mutation: SplitMutation,
) -> (Vec<Ext>, Vec<Ext>) {
    use crate::tables::types::FEE;
    let l_cap = claim.combine.len();
    let cap = unary.len();
    assert!(chunks.len() <= 1 << l_cap, "C_cap ≤ 2^L_cap");
    let zero_f = b.felt_const(FE::zero());
    // `ℓ = Σ_j [c > 2^j]` over `j < L_cap` (a cell past `C_cap` is zero).
    let mut ell = zero_f;
    if mutation != SplitMutation::NoShift {
        for j in 0..l_cap {
            if let Some(&c) = chunks.get(1 << j) {
                ell = b.add(ell, c);
            }
        }
    }
    let zero = b.ext_const(&FEE::zero());
    let mut nodes: Vec<super::builder::Cell> = claim
        .combine
        .iter()
        .chain(&claim.point)
        .map(Ext::as_cell)
        .collect();
    nodes.extend(std::iter::repeat_n(zero.as_cell(), k + cap));
    let table = b.cap_table(&nodes);
    let lc = b.felt_const(FE::from(l_cap as u64));
    let base = b.sub(lc, ell);
    let read = |b: &mut LfmBuilder, i: usize| {
        let ic = b.felt_const(FE::from(i as u64));
        let idx = b.add(base, ic);
        b.cap_read_at(table, idx).as_ext()
    };
    let interaction: Vec<Ext> = (0..k).map(|i| read(b, i)).collect();
    let skip = if mutation == SplitMutation::RowFromStart {
        0
    } else {
        k
    };
    let row: Vec<Ext> = (0..cap).map(|i| read(b, skip + i)).collect();
    (interaction, row)
}

/// A test-only deviation of [`emit_rebuilt_sum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum RebuiltMutation {
    Honest,
    /// An absent member's term enters the sum.
    AbsentCounted,
    /// The padding runs over every round slot past the member's height (the group's round count
    /// ignored: a dead slot's challenge enters).
    PaddingIgnoresCount,
    /// Stride 3 in a group that argues local lookups.
    GlobalStride,
}

/// Route 2, B5: phase C's `BatchMismatch` sum for one group, natively `verify_argue_classed`'s
/// `rebuilt = Σ_t λ^{s·t} · value_t · Π_{n_t ≤ j < nv} r_j` (`front_loaded::padding_product` over
/// the `num_vars_max` point; stride `s` 3, or 5 in a group that argues local lookups). The
/// caller asserts it equal to the counted rounds' residual ([`emit_counted_rounds`]).
///
/// - `terms[t]` is member `t`'s value at its own row point (the kinds bank's term, B6); the
///   present members are a prefix (each `present` a boolean cell the caller binds), so member
///   `t`'s weight is the fixed power `λ^{s·t}`; an absent member is multiplied by zero.
/// - `heights[t]` is member `t`'s row variables in unary (`K` cells, its B1 slot's) and `nv` the
///   group's `num_vars_max` in unary over the same `K` slots ([`super::route2_routing::
///   group_height_unary`] over the group's slots, so `[n_t > j] ≤ [nv > j]`), `r` the `K` round
///   challenges. The padding factor at slot `j` is `1 + ([nv > j] − [n_t > j])·(r_j − 1)`: `r_j`
///   where the group has a live round past the member's variables, else one (the difference is
///   boolean by the precondition). A dead slot's challenge never enters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_rebuilt_sum(
    b: &mut LfmBuilder,
    lambda: Ext,
    local: bool,
    present: &[Felt],
    terms: &[Ext],
    heights: &[Vec<Felt>],
    nv: &[Felt],
    r: &[Ext],
    mutation: RebuiltMutation,
) -> Ext {
    use crate::tables::types::FEE;
    assert_eq!(present.len(), terms.len(), "a term a member");
    assert_eq!(present.len(), heights.len(), "a height a member");
    assert_eq!(nv.len(), r.len(), "a challenge a round slot");
    assert!(
        heights.iter().all(|h| h.len() == nv.len()),
        "a member's height over the round slots"
    );
    let l2 = b.emul(lambda, lambda);
    let l3 = b.emul(l2, lambda);
    let stride = if local && mutation != RebuiltMutation::GlobalStride {
        let l4 = b.emul(l3, lambda);
        b.emul(l4, lambda)
    } else {
        l3
    };
    let weights = super::whir_poly::emit_challenge_powers(b, stride, present.len());
    let one = b.felt_const(FE::one());
    let one_e = b.ext_const(&FEE::one());
    let r_minus_one: Vec<Ext> = r.iter().map(|&x| b.esub(x, one_e)).collect();
    let mut acc = b.ext_const(&FEE::zero());
    for (t, (&term, h)) in terms.iter().zip(heights).enumerate() {
        let mut value = b.emul(weights[t], term);
        for (j, (&hj, &rm)) in h.iter().zip(&r_minus_one).enumerate() {
            let live = match mutation {
                RebuiltMutation::PaddingIgnoresCount => one,
                _ => nv[j],
            };
            let past = b.sub(live, hj);
            let step = b.emul_base(rm, past);
            let factor = b.eadd(one_e, step);
            value = b.emul(value, factor);
        }
        let value = if mutation == RebuiltMutation::AbsentCounted {
            value
        } else {
            b.emul_base(value, present[t])
        };
        acc = b.eadd(acc, value);
    }
    acc
}

/// A test-only deviation of [`emit_rebuilt_sum_member_rank`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum RankMutation {
    Honest,
    /// Step `i` weighs slot `i`'s term (the slot position as the rank, [`emit_rebuilt_sum`]'s
    /// order) instead of the member the walk visits.
    SlotIndex,
}

/// Review R-ROUTE2-ADMISSION condition 8 (D-ROUTE2-KINDS-astra item 3): phase C's rebuilt sum at
/// data shape, each live member's term at its NATIVE member index. [`emit_rebuilt_sum`] weighs
/// member `t` by `λ^{s·t}` with `t` the slot position, which is the native index only when slot
/// order is member order; most F groups and every P and W group differ (census
/// `route2_member_order_vs_slot_order`). Here `slot_terms[s]` is slot `s`'s term with its padding
/// factor applied (an absent slot's is never read by a live step), and `walk` / `live` are the
/// partition walk's own cells ([`super::route2_open::emit_member_partition`]: step `i` visits slot
/// `walk[i]`, the `i`-th member in member order, and authenticates the index as a row `0..S`), so
/// the live step `i` weighs its member's term by `stride^i`. One lookup table over the slot terms,
/// read at `walk[i]` on every step; a dead step's read is multiplied by zero. Returns
/// `Σ_i live_i · stride^i · T[walk[i]]`, stride `λ^5` local and `λ^3` global.
pub(crate) fn emit_rebuilt_sum_member_rank(
    b: &mut LfmBuilder,
    lambda: Ext,
    local: bool,
    slot_terms: &[Ext],
    walk: &[Felt],
    live: &[Felt],
    mutation: RankMutation,
) -> Ext {
    let stride = if local {
        emit_group_stride(b, lambda, None)
    } else {
        let l2 = b.emul(lambda, lambda);
        b.emul(l2, lambda)
    };
    emit_rebuilt_sum_member_rank_at(b, stride, slot_terms, walk, live, mutation)
}

/// [`emit_rebuilt_sum_member_rank`] at a given `stride` ([`emit_group_stride`] in a group that
/// runs the local form, D12.3b part 2).
pub(crate) fn emit_rebuilt_sum_member_rank_at(
    b: &mut LfmBuilder,
    stride: Ext,
    slot_terms: &[Ext],
    walk: &[Felt],
    live: &[Felt],
    mutation: RankMutation,
) -> Ext {
    use crate::tables::types::FEE;
    assert_eq!(walk.len(), live.len(), "a liveness cell a step");
    assert!(!slot_terms.is_empty(), "a group's slots");
    let weights = super::whir_poly::emit_challenge_powers(b, stride, walk.len());
    let cells: Vec<super::builder::Cell> = slot_terms.iter().map(|e| e.as_cell()).collect();
    let table = b.cap_table(&cells);
    let mut acc = b.ext_const(&FEE::zero());
    for (i, (&s, &l)) in walk.iter().zip(live).enumerate() {
        let at = match mutation {
            RankMutation::SlotIndex => b.felt_const(FE::from(i as u64)),
            RankMutation::Honest => s,
        };
        let term = b.cap_read_at(table, at).as_ext();
        let weighted = b.emul(weights[i], term);
        let gated = b.emul_base(weighted, l);
        acc = b.eadd(acc, gated);
    }
    acc
}

/// One typed slot of a tuple group's phase C: its kind's shape compiled at the kind's capacity
/// (`shape.num_vars`, a program constant of the slot position) and lowest admitted height `lo`,
/// and its descriptor cells: B1's presence and height (`height[j] = [n > j]` over the group's `K`
/// round slots), v4's first ordinal, and the member's claim split ([`emit_claim_split`]:
/// `interaction`, `claim_row` at the capacity's cells).
pub(crate) struct PhaseCSlot<'a, 'b> {
    pub shape: &'a super::whir_table::TableShape<'b>,
    pub lo: usize,
    pub present: Felt,
    pub ord0: Felt,
    pub height: &'a [Felt],
    pub interaction: &'a [Ext],
    pub claim_row: &'a [Ext],
    /// Route 2, item 1 (b): in a group that argues local lookups, the table's `[global, local]`
    /// pairs, each with its class's interactions (`None`: the one global pair above over the
    /// shape's interactions).
    pub pairs: Option<[Option<TermPair<'a>>; 2]>,
    /// D10 (the one global pair over the canonical shape): per interaction, the instance's
    /// fingerprint constant as a cell ([`TypedPhaseC::cpu`]).
    pub extras: Option<Vec<Ext>>,
}

/// A test-only deviation of [`emit_slot_term`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum SlotTermMutation {
    Honest,
    /// The height cell past the kind's capacity not asserted zero.
    NoCapBound,
}

/// Review R-ROUTE2-ADMISSION condition 8 (phase C's factor reads at data shape): one typed slot's
/// term in its group's rebuilt sum, padded. The kind's term at the slot's data height
/// ([`emit_term_at_height_with`], floor = presence: an absent slot's unary cells are all zero and
/// its term is never read by a live step of [`emit_rebuilt_sum_member_rank`]) times the counted
/// padding `Π_j (1 + ([nv > j] − [n > j])·(r_j − 1))` over the group's round slots
/// ([`emit_rebuilt_sum`]'s factor; `nv` the group's height unary, the OR of its slots', so the
/// difference is boolean). A height above the kind's capacity has no execution (`[n > cap] = 0`):
/// the term reads the first `cap` cells and the padding all `K`, so a taller slot would be
/// evaluated at the capacity and padded at its own height.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_slot_term(
    b: &mut LfmBuilder,
    slot: &PhaseCSlot<'_, '_>,
    factor_values: &[Ext],
    nv: &[Felt],
    z: Ext,
    alpha_powers: &[Ext],
    ctx: &super::whir_batch::TermContext<'_>,
    mutation: SlotTermMutation,
) -> Ext {
    use crate::tables::types::FEE;
    let cap = slot.shape.num_vars;
    let k = nv.len();
    assert_eq!(
        slot.height.len(),
        k,
        "a slot's height over the group's round slots"
    );
    assert!(
        cap <= k && ctx.r.len() >= k,
        "the kind's capacity within the round slots"
    );
    if cap < k && mutation != SlotTermMutation::NoCapBound {
        let zero = b.felt_const(FE::zero());
        b.assert_eq(slot.height[cap], zero);
    }
    let pairs = slot.pairs.unwrap_or([
        Some(TermPair {
            interaction: slot.interaction,
            claim_row: slot.claim_row,
            bus: slot.shape.bus,
            z,
            alpha_powers,
            extras: slot.extras.as_deref(),
        }),
        None,
    ]);
    let term = emit_term_at_height_pairs(
        b,
        slot.shape,
        &slot.height[..cap],
        slot.lo,
        pairs,
        factor_values,
        ctx,
        None,
        slot.present,
        TermMutation::Honest,
    );
    let one_e = b.ext_const(&FEE::one());
    let mut value = term;
    for ((&live, &h), &r) in nv.iter().zip(slot.height).zip(ctx.r) {
        let past = b.sub(live, h);
        let rm = b.esub(r, one_e);
        let step = b.emul_base(rm, past);
        let factor = b.eadd(one_e, step);
        value = b.emul(value, factor);
    }
    value
}

/// Condition 8 / review R-ROUTE2-8C-R2 piece 10 ("ONE stream producer for phase-C factors"): every
/// typed slot's term with its factor values read from the group's ONE [`super::route2_open::
/// StreamTable`] at the slot's first ordinal ([`super::route2_open::emit_member_columns`], gated by
/// presence), the same table the carried absorb hashes and copy-checks
/// ([`super::route2_open::emit_carried_absorb`]) and the partition walk tiles. A kind's factors
/// are its columns at offset zero in column order (the unshifted release: `TraceLeaves::record`;
/// asserted here per kind, a static property, and a shifted table is refused at admission), so
/// factor `j` of a slot is stream cell `ord0 + j`. The caller sums the returned slot terms at
/// their members' native indices ([`emit_rebuilt_sum_member_rank`] over the partition walk's own
/// cells) and asserts the sum equal to the counted rounds' residual.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_slot_terms_from_stream(
    b: &mut LfmBuilder,
    stream: &super::route2_open::StreamTable,
    slots: &[PhaseCSlot<'_, '_>],
    nv: &[Felt],
    z: Ext,
    alpha_powers: &[Ext],
    ctx: &super::whir_batch::TermContext<'_>,
) -> Vec<Ext> {
    slots
        .iter()
        .map(|slot| {
            let width = slot.shape.num_columns;
            let direct: Vec<multilinear::claim_reduce::FactorSource> = (0..width)
                .map(multilinear::claim_reduce::FactorSource::direct)
                .collect();
            assert_eq!(
                slot.shape.sources(),
                direct,
                "a typed slot's factors are its columns, unshifted, in column order"
            );
            let values =
                super::route2_open::emit_member_columns(b, stream, slot.present, slot.ord0, width);
            emit_slot_term(
                b,
                slot,
                &values,
                nv,
                z,
                alpha_powers,
                ctx,
                SlotTermMutation::Honest,
            )
        })
        .collect()
}

/// What [`emit_phase_c_in_leaf`] hands the leaf's differential: the `K` constraint challenges (the
/// first `num_vars_max` are the native point), `λ` and the transcript after the counted rounds
/// (natively the phase-C tap: before the factor values' absorb); the claimed sum, the residual,
/// each member's padded term (member order) and the rebuilt sum (review R-ROUTE2-PHASEC-LEAF L1);
/// under the typed bodies the partition walk's column count.
pub(crate) struct PhaseCInLeaf {
    pub point: Vec<Ext>,
    pub lambda: Ext,
    pub transcript: WhirTranscript,
    pub claimed: Ext,
    pub residual: Ext,
    pub terms: Vec<Ext>,
    pub rebuilt: Ext,
    pub count: Option<Felt>,
}

/// Item 1 (a), the typed capacity bodies (per block, B7a): each present member's kind compiled at
/// the kind's capacity ([`kind_capacity`]), its factor values read from the group's ONE stream
/// table at its first ordinal ([`emit_slot_terms_from_stream`]), the members laid out as slots in
/// B1 record order (kind-major) and the rebuilt sum taken at member rank over the walk
/// ([`emit_rebuilt_sum_member_rank`]), the walk also tiling the stream ([`super::route2_open::
/// emit_member_partition`]: its count is the carried absorb's). Per block the ordinals, the walk
/// and the heights are plan constants (item 3 makes them descriptor cells).
pub(crate) struct TypedPhaseC<'a, 'b> {
    /// Per position of the group's SLOT LIST (record order; piece A.2a: every slot of its class
    /// range under the tuple slot iteration, its present slots otherwise): its kind at the kind's
    /// capacity.
    pub cap_shapes: &'a [super::whir_table::TableShape<'b>],
    /// Per list position: its kind's lowest admitted height ([`kind_lo`]).
    pub lo: &'a [usize],
    /// Piece A.2b: per list position, its KIND has a global pair (`gmark`: an interaction off
    /// `LOCAL_BUSES`) / a local pair (`lmark`: one on them), from its body; checked equal to the
    /// per-block classes of every present table at emission (review R-ROUTE2-KINDAIRS L7).
    pub gmark: &'a [bool],
    pub lmark: &'a [bool],
    /// Per list position: its body's bus split (global class, local class), AIR order: an ABSENT
    /// slot's pairs in a local group.
    pub class_bus: &'a [(Vec<BusShape>, Vec<BusShape>)],
    /// The group's ONE stream table (the carried absorb's).
    pub stream: &'a super::route2_open::StreamTable,
    /// Per member (table order): its position in the slot list.
    pub slot: &'a [usize],
    /// Per list position: its position in the group's class range (the [`GroupCells`] index of
    /// its presence, height and first-ordinal cells).
    pub positions: &'a [usize],
    /// Item 3 (c), review R-ROUTE2-TYPED M2: per slot (slot order) its member-rank cell `ρ_s`
    /// (the prover's: hinted), bound by the walk (`ρ_{walk[i]} = i` on every live step) and read
    /// as the index of the slot's claim in a table-ordered claim table. `None`: the pairing is
    /// Rust's (the differential).
    pub rank: Option<&'a [Felt]>,
    /// Review R-ROUTE2-DESC-LEAF H2: the partition walk's cells, the prover's (hinted after the
    /// rank cells): `walk[i]` the slot step `i` visits and `live[i]` the step's liveness, a prefix
    /// unary (boolean, non-increasing: [`super::route2_open::emit_member_partition`]). The walk
    /// is bound by the partition alone (live steps visit present slots at the running position,
    /// so in ordinal order, each once, all of them), so no descriptor word carries it. `None`:
    /// the walk is the plan's constants (the differential).
    pub walk: Option<(&'a [Felt], &'a [Felt])>,
    /// Per list position: its B1 record index (the walk tie's table from the partition's slot
    /// positions to record indices; under the slot iteration the group's records).
    pub records: &'a [usize],
    /// D10 (CPU): per list position, `None` or its `ts_base` cell (from B1's height cells,
    /// [`emit_cpu_ts_bases`]) and, per interaction of its canonical shape, which elements carry
    /// `ts_base` (`δ`): the term adds `θ·Σ_p δ_p·α^{p+1}` to each fingerprint (always, never
    /// folded: `θ = 0` is a cell too).
    /// D10 (piece B): REGISTER's `final_pc_ts` is one such term; a PAGE_* slot has two (its base's
    /// low and high halves, [`emit_page_base_halves`]).
    pub cpu: Option<&'a [Option<D10Terms>]>,
    /// M4: per list position, its preprocessed leg in data form ([`SlotLeg`], by kind; the
    /// caller then emits no per-table leg). `None`: the caller's per-table legs (the
    /// differential).
    pub legs: Option<&'a [SlotLeg]>,
}

/// D10: a slot's instance terms, each `(θ, δ)`: the cell and, per interaction of the canonical
/// shape, the elements that move with it at slope one. The fingerprint extra is the sum over the
/// terms of `θ·Σ_p δ_p·α^{p+1}`.
pub(crate) type D10Terms = Vec<(Felt, Vec<Vec<bool>>)>;

/// A test-only deviation of [`emit_cpu_ts_bases`] or [`emit_cpu_extras`] (review R-ROUTE2-D10's
/// mutants, section D); `Honest` outside tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum D10Mutant {
    Honest,
    /// `θ` summed over the CPU records in reversed record order.
    ReversedOrder,
    /// An absent slot's rows counted (`Π (1 + u_k)` without the presence factor: 1).
    PresenceIgnored,
    /// `θ` without the timestamp stride 4.
    NoStride,
    /// The last interaction carrying `ts_base` gets no extra.
    ExtraDropped,
    /// `δ` on the next element: `α^{p+2}` (`α^p` for the last element).
    DeltaShifted,
    /// `α^p` for `α^{p+1}`.
    AlphaP,
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static D10_MUTANT: std::cell::Cell<D10Mutant> =
        const { std::cell::Cell::new(D10Mutant::Honest) };
}

fn d10_mutant() -> D10Mutant {
    #[cfg(test)]
    return D10_MUTANT.with(std::cell::Cell::get);
    #[cfg(not(test))]
    D10Mutant::Honest
}

/// D10 (CPU): every CPU slot's `ts_base` cell from B1's cells, in record order (the native
/// timestamp order: the canonical (group, record) order, census 51/51, and an admission rule,
/// `slot_plan::check_cpu_record_order`): `θ_r = 4·Σ_{CPU r' < r} presence_{r'}·2^{h_{r'}}`,
/// `2^h = Π_k (1 + u_k)` over the slot's unary height cells. `None` for a slot of another kind.
pub(crate) fn emit_cpu_ts_bases(
    b: &mut LfmBuilder,
    classes: &str,
    slots: &[super::route2_descriptor::SlotCells],
) -> Result<Vec<Option<Felt>>, String> {
    let kinds = super::route2_descriptor::slots_of(classes)?;
    if kinds.len() != slots.len() {
        return Err(format!(
            "route 2 D10: {} slot kinds for {} slot cells",
            kinds.len(),
            slots.len()
        ));
    }
    let cpu = crate::block_whir::slot_plan::RECORD_KINDS
        .iter()
        .position(|k| *k == "CPU")
        .ok_or("route 2 D10: no CPU record kind")?;
    let mutant = d10_mutant();
    let one = b.felt_const(FE::one());
    let stride = b.felt_const(FE::from(crate::tables::cpu::TIMESTAMP_STRIDE));
    let mut rows_before = b.felt_const(FE::zero());
    let mut out = vec![None; slots.len()];
    let mut order: Vec<usize> = (0..slots.len()).collect();
    if mutant == D10Mutant::ReversedOrder {
        order.reverse();
    }
    for r in order {
        let (cell, kind) = (&slots[r], kinds[r].1);
        if usize::from(kind) != cpu {
            continue;
        }
        out[r] = Some(if mutant == D10Mutant::NoStride {
            rows_before
        } else {
            b.mul(rows_before, stride)
        });
        let mut rows = one;
        for &u in &cell.unary {
            let f = b.add(one, u);
            rows = b.mul(rows, f);
        }
        if mutant != D10Mutant::PresenceIgnored {
            rows = b.mul(rows, cell.presence);
        }
        rows_before = b.add(rows_before, rows);
    }
    // D10 (REGISTER, piece B): REGISTER's record takes `final_pc_ts` = 4·Σ rows of every CPU slot
    // + 1 (`cpu.rs` `final_pc_timestamp` at `cpu_start` 0), from the same B1 cells.
    let register = crate::block_whir::slot_plan::RECORD_KINDS
        .iter()
        .position(|k| *k == "REGISTER")
        .ok_or("route 2 D10: no REGISTER record kind")?;
    let total = b.mul(rows_before, stride);
    let fpts = b.add(total, one);
    // TEST FAULT (feature `r2-fault`; must not exist in any PR): `d10-fpts-bump` moves REGISTER's
    // cell by 4 (one CPU row): the bus fingerprint moves, level 1 must refuse.
    #[cfg(feature = "r2-fault")]
    let fpts = if matches!(
        super::route2_open::r2_fault_word().as_deref(),
        Some("d10-fpts-bump" | "d10-fpts-bump-noassert")
    ) {
        eprintln!("R2FAULT d10-fpts-bump: REGISTER final_pc_ts + 4");
        let four = b.felt_const(FE::from(4u64));
        b.add(fpts, four)
    } else {
        fpts
    };
    for (r, k) in kinds.iter().enumerate() {
        if usize::from(k.1) == register {
            out[r] = Some(fpts);
        }
    }
    Ok(out)
}

/// D10 for PAGE_* (piece B; the lead's ruling 12-13 ~03:05Z, option (b)): a page slot's base
/// halves from B1's aux cell (`(base >> 12) as u32`, bits 12..43 of a base the admission rule
/// `slot_plan::page_base_admitted` keeps sign-extended from bit 43). `aux` is decomposed into 32
/// bits, RECOMPOSED and asserted equal (so `aux < 2^32`), and split 20 + 11 + 1: `low20` = base
/// bits 12..31, `mid11` = bits 32..42, `sign` = bit 43 (= bits 44..63). The page AIR's two bus
/// constants: `base_lo = 4096·low20`, `base_hi = mid11 + sign·0xFFFFF800` (bits 0..10 mid11, bit
/// 11 and 12..31 the sign). An absent slot's aux is zero (B1's "absent states nothing"): every
/// bit is zero, both halves zero, every assert holds.
pub(crate) fn emit_page_base_halves(b: &mut LfmBuilder, aux: Felt) -> (Felt, Felt) {
    use super::edsl::bits_to_felt;
    let bits = b.bit_dec(aux, 32);
    let whole = bits_to_felt(b, &bits);
    b.assert_eq(whole, aux);
    let low20 = bits_to_felt(b, &bits[..20]);
    let mid11 = bits_to_felt(b, &bits[20..31]);
    let sign = bits[31].as_felt();
    let page = b.felt_const(FE::from(4096u64));
    let lo = b.mul(low20, page);
    let ext = b.felt_const(FE::from(0xFFFF_F800u64));
    let hi = b.mul_add(sign, ext, mid11);
    // TEST FAULTS (feature `r2-fault`; must not exist in any PR; review R-ROUTE2-D10B L1):
    // `d10-page-nosign` drops the sign term (base_hi = mid11: wrong only on the stack page);
    // `d10-page-hi-bump` adds one to base_hi alone (base_lo kept).
    #[cfg(feature = "r2-fault")]
    let hi = match super::route2_open::r2_fault_word().as_deref() {
        Some("d10-page-nosign") => {
            eprintln!("R2FAULT d10-page-nosign: base_hi without the sign term");
            mid11
        }
        Some("d10-page-hi-bump") => {
            eprintln!("R2FAULT d10-page-hi-bump: base_hi + 1, base_lo kept");
            let one = b.felt_const(FE::one());
            b.add(hi, one)
        }
        _ => hi,
    };
    (lo, hi)
}

/// D10 (CPU, the one global pair over the canonical shape): per interaction, the instance's
/// fingerprint constant the canonical bus leaves out, `θ·Σ_p δ_p·α^{p+1}` (`alpha_powers[p + 1]`
/// is element `p`'s power in `whir_bus::emit_interaction`). Always emitted, never folded:
/// `θ = 0` is a cell too.
pub(crate) fn emit_cpu_extras(
    b: &mut LfmBuilder,
    delta: &[Vec<bool>],
    theta: Felt,
    alpha_powers: &[Ext],
) -> Vec<Ext> {
    use crate::tables::types::FEE;
    let mutant = d10_mutant();
    let last_on = delta.iter().rposition(|d| d.contains(&true));
    delta
        .iter()
        .enumerate()
        .map(|(j, d)| {
            let mut acc = b.ext_const(&FEE::zero());
            if !(mutant == D10Mutant::ExtraDropped && Some(j) == last_on) {
                for (p, &on) in d.iter().enumerate() {
                    if on {
                        let q = match mutant {
                            D10Mutant::AlphaP => p,
                            D10Mutant::DeltaShifted if p + 2 < alpha_powers.len() => p + 2,
                            D10Mutant::DeltaShifted => p,
                            _ => p + 1,
                        };
                        acc = b.eadd(acc, alpha_powers[q]);
                    }
                }
            }
            b.emul_base(acc, theta)
        })
        .collect()
}

/// Review R-ROUTE2-DESC-LEAF M1 (the walk tie, a non-local routed group): routed member `i` IS the
/// walk's step `i` (both in member order; asserted at emission): `present_i = live_i` and, on a
/// live step, its hashed slot word equals the record of the slot the walk visits (`records` read
/// at `walk[i]`, a row of the partition's slot list); a unit past the walk's steps is absent.
/// With the partition, every routed presence the consumers read (phase G, the absorb's count,
/// the claimed sum) is B1's, and a unit with no table is forced absent. `dropped` (test fault
/// only): no tie.
pub(crate) fn emit_walk_tie(
    b: &mut LfmBuilder,
    members: &[super::route2_routing::RoutedMember],
    walk: &[Felt],
    live: &[Felt],
    records: &[usize],
    dropped: bool,
) -> Result<(), String> {
    if walk.len() != live.len() || records.len() != walk.len() {
        return Err(format!(
            "route 2 walk tie: {} units, {} steps, {} live cells, {} records",
            members.len(),
            walk.len(),
            live.len(),
            records.len()
        ));
    }
    if dropped {
        return Ok(());
    }
    let zero = b.felt_const(FE::zero());
    let cells: Vec<super::builder::Cell> = records
        .iter()
        .map(|&r| b.felt_const(FE::from(r as u64)).as_cell())
        .collect();
    let rt = b.cap_table(&cells);
    // A step past the routed units is dead (review R-ROUTE2-WALK B: the tuple program's walk has
    // more slots than its class's unit cap; a group with more present slots than units is
    // refused).
    if !tie_cap_dropped() {
        for &l in live.iter().skip(members.len()) {
            b.assert_eq(l, zero);
        }
    }
    for (i, m) in members.iter().enumerate() {
        if i >= walk.len() {
            b.assert_eq(m.present, zero);
            continue;
        }
        b.assert_eq(m.present, live[i]);
        let r = Felt(b.cap_read_at(rt, walk[i]).addr());
        let d = b.sub(m.slot, r);
        let gated = b.mul(d, live[i]);
        b.assert_eq(gated, zero);
    }
    Ok(())
}

/// LOCALC M2 (review R-ROUTE2-LOCALTIE M1): a LOCAL group's walk with each step's global rank, the
/// ONE pairing of a table (a walk step) and its routed member that the tie, the claim table's
/// reads, the claimed sum and the presence assert all use. `e_i = live_i·g(walk[i])` (`g` the
/// per-position global marks), `ρ_i = Σ_{i' < i} e_{i'}`; cap tables over the routed members'
/// presence, slot word, `p` and `q` (one absent entry past the cap, so `ρ` may reach the unit
/// count) and over the steps' `ρ` (read at a slot's rank cell).
pub(crate) struct LocalSteps {
    pub walk: Vec<Felt>,
    pub live: Vec<Felt>,
    pub e: Vec<Felt>,
    pub rho: Vec<Felt>,
    pub total: Felt,
    pub marks: Vec<bool>,
    pub rho_table: super::builder::CapHandle,
    pub present_table: super::builder::CapHandle,
    pub slot_table: super::builder::CapHandle,
    pub p_table: super::builder::CapHandle,
    pub q_table: super::builder::CapHandle,
}

/// Test-only deviations of a local group's pairing (review R-ROUTE2-LOCALTIE: a mutant per site):
/// the routed member read at the TABLE index's Rust rank (counting absent global slots, as
/// `global_of` over slot positions would) instead of the step's `ρ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum PairingMutant {
    Honest,
    /// The local tie's presence assert dropped (slot and count asserts kept).
    TieNoPresence,
    /// The local tie's slot-word assert dropped.
    TieNoSlot,
    /// The local tie's count assert dropped.
    TieNoCount,
    /// Review R-ROUTE2-LOCALRANK M1's old form: the presence and the local pair read at the STEP
    /// index `i` (Rust's step = table), not at `walk[i]`.
    StepIndexed,
    /// The claimed sum's local term gated by the visited position's presence instead of `live_i`
    /// (a dead step pointed at a present local slot counts its pair again).
    LocalByPresence,
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static PAIRING_MUTANT: std::cell::Cell<PairingMutant> =
        const { std::cell::Cell::new(PairingMutant::Honest) };
}

fn pairing_mutant() -> PairingMutant {
    #[cfg(test)]
    return PAIRING_MUTANT.with(std::cell::Cell::get);
    #[cfg(not(test))]
    PairingMutant::Honest
}

/// [`LocalSteps`] over `walk` / `live` (the partition's cells) and the per-position marks.
pub(crate) fn emit_local_steps(
    b: &mut LfmBuilder,
    members: &[super::route2_routing::RoutedMember],
    claims: &[(Ext, Ext)],
    walk: &[Felt],
    live: &[Felt],
    marks: &[bool],
) -> Result<LocalSteps, String> {
    use crate::tables::types::FEE;
    let n = walk.len();
    if live.len() != n || marks.len() != n || claims.len() != members.len() {
        return Err(format!(
            "route 2 local steps: {n} steps, {} live cells, {} marks, {} claims for {} units",
            live.len(),
            marks.len(),
            claims.len(),
            members.len()
        ));
    }
    let zero = b.felt_const(FE::zero());
    let zero_e = b.ext_const(&FEE::zero());
    let mark_cells: Vec<super::builder::Cell> = marks
        .iter()
        .map(|&g| b.felt_const(FE::from(u64::from(g))).as_cell())
        .collect();
    let gt = b.cap_table(&mark_cells);
    let mut e = Vec::with_capacity(n);
    let mut rho = Vec::with_capacity(n);
    let mut r = zero;
    for i in 0..n {
        let g = Felt(b.cap_read_at(gt, walk[i]).addr());
        let ei = b.mul(live[i], g);
        rho.push(r);
        e.push(ei);
        r = b.add(r, ei);
    }
    let padded = |cells: Vec<super::builder::Cell>, pad: super::builder::Cell| {
        cells
            .into_iter()
            .chain(std::iter::once(pad))
            .collect::<Vec<_>>()
    };
    let present_table = b.cap_table(&padded(
        members.iter().map(|m| m.present.as_cell()).collect(),
        zero.as_cell(),
    ));
    let slot_table = b.cap_table(&padded(
        members.iter().map(|m| m.slot.as_cell()).collect(),
        zero.as_cell(),
    ));
    let p_table = b.cap_table(&padded(
        claims.iter().map(|c| c.0.as_cell()).collect(),
        zero_e.as_cell(),
    ));
    let q_table = b.cap_table(&padded(
        claims.iter().map(|c| c.1.as_cell()).collect(),
        zero_e.as_cell(),
    ));
    let rho_table = b.cap_table(&padded(
        rho.iter().map(Felt::as_cell).collect(),
        zero.as_cell(),
    ));
    Ok(LocalSteps {
        walk: walk.to_vec(),
        live: live.to_vec(),
        e,
        rho,
        total: r,
        marks: marks.to_vec(),
        rho_table,
        present_table,
        slot_table,
        p_table,
        q_table,
    })
}

/// ★ LOCALC M2 (the walk tie, a LOCAL group): the routed units are the group's global-class tables
/// in walk order (`ClassTables::split` keeps table order; the walk visits the tables in member
/// order). `global[s]` marks the slot positions whose kind has a global pair (a kind constant: the
/// interactions' bus ids against `LOCAL_BUSES`); step `i` visits one when `e_i = live_i·g(walk[i])`,
/// and its global rank `ρ_i = Σ_{i' < i} e_{i'}` names its unit. On such a step unit `ρ_i` is
/// present and its hashed slot word is the record of the slot the step visits; the present units
/// are exactly as many as those steps. So units `0..G` (G the live global steps) are present, each
/// at its step's record in walk order, and every other unit is absent (the count, the presences
/// being boolean): the tie forces the prefix itself. The member tables carry one entry past the cap (absent, slot 0): `ρ`
/// after the last global step may equal the unit count. `dropped` (test fault only): no tie.
pub(crate) fn emit_walk_tie_local(
    b: &mut LfmBuilder,
    members: &[super::route2_routing::RoutedMember],
    walk: &[Felt],
    live: &[Felt],
    records: &[usize],
    global: &[bool],
    dropped: bool,
) -> Result<(), String> {
    use crate::tables::types::FEE;
    let zero = b.ext_const(&FEE::zero());
    let claims = vec![(zero, zero); members.len()];
    let steps = emit_local_steps(b, members, &claims, walk, live, global)?;
    emit_walk_tie_local_at(b, members, &steps, records, dropped)
}

/// [`emit_walk_tie_local`] over a group's [`LocalSteps`].
pub(crate) fn emit_walk_tie_local_at(
    b: &mut LfmBuilder,
    members: &[super::route2_routing::RoutedMember],
    steps: &LocalSteps,
    records: &[usize],
    dropped: bool,
) -> Result<(), String> {
    let n = steps.walk.len();
    if records.len() != n {
        return Err(format!(
            "route 2 local walk tie: {n} steps, {} records",
            records.len()
        ));
    }
    if dropped {
        return Ok(());
    }
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    let rec: Vec<super::builder::Cell> = records
        .iter()
        .map(|&r| b.felt_const(FE::from(r as u64)).as_cell())
        .collect();
    let rt = b.cap_table(&rec);
    let mutant = pairing_mutant();
    for i in 0..n {
        let e = steps.e[i];
        if mutant != PairingMutant::TieNoSlot {
            let unit_slot = Felt(b.cap_read_at(steps.slot_table, steps.rho[i]).addr());
            let r = Felt(b.cap_read_at(rt, steps.walk[i]).addr());
            let d = b.sub(unit_slot, r);
            let d = b.mul(d, e);
            b.assert_eq(d, zero);
        }
        if mutant != PairingMutant::TieNoPresence {
            let unit_present = Felt(b.cap_read_at(steps.present_table, steps.rho[i]).addr());
            let p = b.sub(unit_present, one);
            let p = b.mul(p, e);
            b.assert_eq(p, zero);
        }
    }
    if mutant != PairingMutant::TieNoCount {
        let mut present = zero;
        for m in members {
            present = b.add(present, m.present);
        }
        b.assert_eq(present, steps.total);
    }
    Ok(())
}

/// Review R-ROUTE2-LOCALRANK M1: a LOCAL group's per-POSITION cells (the walk's index space: the
/// slot positions), as cap tables a step reads at `walk[i]`: each position's B1 presence cell, its
/// local pair (zero for a kind without one) and the kind constant "has a local pair" (`lmark`,
/// review R-ROUTE2-LOCALTIE M2: a kind constant, not a table list).
pub(crate) struct LocalPositions {
    pub presence: super::builder::CapHandle,
    pub pl: super::builder::CapHandle,
    pub ql: super::builder::CapHandle,
    pub lmark: super::builder::CapHandle,
    pub n: usize,
}

/// [`LocalPositions`] over `presence` and `local` (both by POSITION).
pub(crate) fn emit_local_positions(
    b: &mut LfmBuilder,
    presence: &[Felt],
    local: &[Option<(Ext, Ext)>],
) -> Result<LocalPositions, String> {
    use crate::tables::types::FEE;
    let n = presence.len();
    if local.len() != n {
        return Err(format!(
            "route 2 local positions: {n} presences, {} local pairs",
            local.len()
        ));
    }
    let zero = b.ext_const(&FEE::zero());
    let pl: Vec<super::builder::Cell> = local
        .iter()
        .map(|c| c.map_or(zero, |c| c.0).as_cell())
        .collect();
    let ql: Vec<super::builder::Cell> = local
        .iter()
        .map(|c| c.map_or(zero, |c| c.1).as_cell())
        .collect();
    let marks: Vec<super::builder::Cell> = local
        .iter()
        .map(|c| b.felt_const(FE::from(u64::from(c.is_some()))).as_cell())
        .collect();
    let pres: Vec<super::builder::Cell> = presence.iter().map(Felt::as_cell).collect();
    Ok(LocalPositions {
        presence: b.cap_table(&pres),
        pl: b.cap_table(&pl),
        ql: b.cap_table(&ql),
        lmark: b.cap_table(&marks),
        n,
    })
}

/// The index a step reads the position tables at: `walk[i]` (the mutant: the step index).
fn position_of(b: &mut LfmBuilder, steps: &LocalSteps, i: usize) -> Felt {
    if pairing_mutant() == PairingMutant::StepIndexed {
        b.felt_const(FE::from(i as u64))
    } else {
        steps.walk[i]
    }
}

/// LOCALC M2 (review R-ROUTE2-LOCALTIE M1, the presence site; LOCALRANK M1): at each step that
/// visits a global slot (`e_i`), the routed member at the step's global rank has the VISITED
/// position's presence (B1's cell, read at `walk[i]`): `e_i·(present[ρ_i] − presence(walk[i])) =
/// 0`. The one copy of a table's presence the routed stream reads, paired by `ρ`, never by a Rust
/// table-to-member map.
pub(crate) fn emit_local_presence(b: &mut LfmBuilder, steps: &LocalSteps, pos: &LocalPositions) {
    let zero = b.felt_const(FE::zero());
    for i in 0..steps.walk.len() {
        let at = position_of(b, steps, i);
        let p = Felt(b.cap_read_at(pos.presence, at).addr());
        let unit = Felt(b.cap_read_at(steps.present_table, steps.rho[i]).addr());
        let d = b.sub(unit, p);
        let d = b.mul(d, steps.e[i]);
        b.assert_eq(d, zero);
    }
}

/// Review R-ROUTE2-LOCALRANK M2: the local pairs in STEP order for the absorb's compaction: entry
/// `i` is the local pair at `walk[i]`, gated by `live_i·lmark(walk[i])` (boolean: both are). The
/// partition fixes the order (member order, the walk's), so no prover cell reorders two present
/// local pairs; per block it is native's (every table's local pair in table order).
pub(crate) fn emit_local_step_list(
    b: &mut LfmBuilder,
    steps: &LocalSteps,
    pos: &LocalPositions,
) -> Vec<(Ext, Ext, Felt)> {
    (0..steps.walk.len())
        .map(|i| {
            let at = position_of(b, steps, i);
            let p = b.cap_read_at(pos.pl, at).as_ext();
            let q = b.cap_read_at(pos.ql, at).as_ext();
            let m = Felt(b.cap_read_at(pos.lmark, at).addr());
            let gate = b.mul(steps.live[i], m);
            (p, q, gate)
        })
        .collect()
}

/// LOCALC M2 (review R-ROUTE2-LOCALTIE M1, the claimed-sum site; LOCALRANK M1): a local group's
/// claimed sum, natively `Σ_t λ^{5t}·(λ·p_t + λ²·q_t [global] + λ³·p^L_t + λ⁴·q^L_t [local])` over
/// the PRESENT tables in member (walk) order. Step `i`'s global pair is the routed member's at its
/// global rank `ρ_i`, counted when `e_i = 1`; its local pair is the visited position's (read at
/// `walk[i]`, zero for a kind without one), counted when `live_i = 1` (a live step visits a present
/// slot; a dead step may point anywhere and counts nothing).
pub(crate) fn emit_local_claimed_sum(
    b: &mut LfmBuilder,
    lambda: Ext,
    steps: &LocalSteps,
    pos: &LocalPositions,
) -> Ext {
    let stride = emit_group_stride(b, lambda, None);
    emit_local_claimed_sum_at(b, lambda, stride, steps, pos)
}

/// [`emit_local_claimed_sum`] at a given `stride` ([`emit_group_stride`]: `λ^5`, or muxed on the
/// group's `any_local` in the replacing mode, D12.3b part 2).
pub(crate) fn emit_local_claimed_sum_at(
    b: &mut LfmBuilder,
    lambda: Ext,
    stride: Ext,
    steps: &LocalSteps,
    pos: &LocalPositions,
) -> Ext {
    use crate::tables::types::FEE;
    let n = steps.walk.len();
    let zero = b.ext_const(&FEE::zero());
    let l2 = b.emul(lambda, lambda);
    let l3 = b.emul(l2, lambda);
    let l4 = b.emul(l3, lambda);
    let weights = super::whir_poly::emit_challenge_powers(b, stride, n);
    let mut acc = zero;
    for i in 0..n {
        let p = b.cap_read_at(steps.p_table, steps.rho[i]).as_ext();
        let q = b.cap_read_at(steps.q_table, steps.rho[i]).as_ext();
        let lp = b.emul(lambda, p);
        let g = b.emul_add(l2, q, lp);
        let global = b.emul_base(g, steps.e[i]);
        let at = position_of(b, steps, i);
        let pl = b.cap_read_at(pos.pl, at).as_ext();
        let ql = b.cap_read_at(pos.ql, at).as_ext();
        let lt = b.emul(l3, pl);
        let lt = b.emul_add(l4, ql, lt);
        let gate = if pairing_mutant() == PairingMutant::LocalByPresence {
            Felt(b.cap_read_at(pos.presence, at).addr())
        } else {
            steps.live[i]
        };
        let lt = b.emul_base(lt, gate);
        let inner = b.eadd(global, lt);
        acc = b.emul_add(weights[i], inner, acc);
    }
    acc
}

/// Test only (the S > U_cap fixture's twin): the dead-step assert past the unit cap dropped.
#[cfg(test)]
pub(crate) mod tie_cap {
    std::thread_local! {
        static DROPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    pub(crate) fn get() -> bool {
        DROPPED.with(std::cell::Cell::get)
    }
    pub(crate) fn set(on: bool) {
        DROPPED.with(|c| c.set(on));
    }
}
#[cfg(test)]
fn tie_cap_dropped() -> bool {
    tie_cap::get()
}
#[cfg(not(test))]
fn tie_cap_dropped() -> bool {
    false
}

/// Test fault (r2-fault `routed-*-notie`): the walk tie dropped.
#[cfg(feature = "r2-fault")]
fn walk_tie_dropped() -> bool {
    matches!(
        super::route2_open::r2_fault_word().as_deref(),
        Some(
            "routed-slot-move-notie"
                | "routed-present-flip-notie"
                | "routed-present-flip-nochunknotie"
                | "routed-local-slot-move-notie"
                | "routed-local-present-flip-nochunknotie"
                | "routed-page-slot-move-notie"
                | "routed-local-f-slot-move-notie"
                | "phasec-walk-swap-notierank"
                | "phasec-walk-swap-partonly"
                | "phasec-walk-swap-rebuiltonly"
                | "phasec-walk-swap-bare"
        )
    )
}
#[cfg(not(feature = "r2-fault"))]
fn walk_tie_dropped() -> bool {
    false
}

/// Test fault (r2-fault `phasec-rank-swap-noassert`): the walk's rank asserts dropped.
#[cfg(feature = "r2-fault")]
fn rank_assert_dropped() -> bool {
    matches!(
        super::route2_open::r2_fault_word().as_deref(),
        Some(
            "phasec-rank-swap-noassert"
                | "slot-absent-rank-noassert"
                | "phasec-rank-swap-bare"
                | "phasec-walk-swap-notierank"
                | "phasec-walk-swap-partonly"
                | "phasec-walk-swap-rebuiltonly"
                | "phasec-walk-swap-bare"
        )
    )
}

/// Test fault (r2-fault `phasec-walk-swap-nopart*` / `-bare`): the partition's walk dropped
/// (the count from the cells alone).
#[cfg(feature = "r2-fault")]
fn partition_dropped() -> bool {
    matches!(
        super::route2_open::r2_fault_word().as_deref(),
        Some("phasec-walk-swap-rebuiltonly" | "phasec-walk-swap-bare")
    )
}
#[cfg(not(feature = "r2-fault"))]
fn partition_dropped() -> bool {
    false
}
#[cfg(not(feature = "r2-fault"))]
fn rank_assert_dropped() -> bool {
    false
}

/// Route 2, item 1 (b): a group that argues local lookups. Its tables are the routed stream's
/// global members plus tables with only a local pair (LOCAL_BYTES); phase C runs over TABLES at
/// stride `λ^5` with each table's `[global, local]` pairs. Per block the local argue is the
/// native one (its claims here are its wires) and the local claims' splits are static: section
/// G constants (the routed local stream is a later piece).
pub(crate) struct LocalPhaseC<'a> {
    /// Per table (table order): its routed global member (`None`: a local-only table).
    pub global_of: &'a [Option<usize>],
    /// Per table: its global class interactions (`None` off the global class).
    pub global_bus: &'a [Option<&'a [BusShape]>],
    /// Per table: its local claim `(point, p, q)` and its local class interactions.
    pub local: &'a [Option<(&'a (Vec<Ext>, Ext, Ext), &'a [BusShape])>],
    /// The local class's `z` and `α` powers.
    pub z: Ext,
    pub alpha_powers: &'a [Ext],
    /// D12.3b part 2 (the replacing mode): the group's `any_local` cell (LOCAL_BYTES' presence,
    /// [`emit_group_stride`]); `None`: a native local group at stride `λ^5` (the differential).
    pub any: Option<Felt>,
    /// D12.4 (review R-ROUTE2-LOCALARGUE M1; the replacing mode): the local pairs BY LIST
    /// POSITION, from the data-shape local stream's units (`Some` exactly at the positions whose
    /// kind has a local pair); the global pairs' buses by position from the slot bodies' global
    /// class (`TypedPhaseC::class_bus`). When `Some`, `global_of`, `global_bus` and `local` (the
    /// per-table, per-block maps) are not read.
    pub by_pos: Option<&'a [Option<LocalPos>]>,
}

/// D12.4: one local position's pair at data shape: the stream unit's claim at that position, its
/// interaction coordinates (the kind's local bits, a constant), its row coordinates over the slot
/// body's capacity each times the slot's height unary `[h > j]` (zero past the height: the
/// native claim's rows padded with zeros, no per-block cut), and `p`, `q`; every value times the
/// slot's presence (an absent position: zeros, as the per-table form's absent pairs).
#[derive(Clone, Debug)]
pub(crate) struct LocalPos {
    pub interaction: Vec<Ext>,
    pub rows: Vec<Ext>,
    pub p: Ext,
    pub q: Ext,
}

/// D12.3b part 2 (section 9 D12, the lead's stride correction 12-13 ~02:15Z): a group's `λ`
/// stride in phase C. The base proof format does not change, so the fixed program reproduces the
/// NATIVE algebra in both branches: natively a group that argues local lookups weighs its tables
/// by `λ^5` and a group without one by `λ^3` (`verify_argue_classed`), so the stride is MUXED on
/// the group's `any_local` cell (boolean: a B1 presence): `λ^3 + any·(λ^5 − λ^3)`. `None` (a
/// native local group outside the replacing mode): `λ^5`. ONE function for the claimed sum
/// ([`emit_local_claimed_sum_at`]) and the rebuilt sum ([`emit_rebuilt_sum_member_rank_at`]).
pub(crate) fn emit_group_stride(b: &mut LfmBuilder, lambda: Ext, any: Option<Felt>) -> Ext {
    let l2 = b.emul(lambda, lambda);
    let l3 = b.emul(l2, lambda);
    let l4 = b.emul(l3, lambda);
    let l5 = b.emul(l4, lambda);
    match any {
        None => l5,
        Some(any) => {
            let d = b.esub(l5, l3);
            let d = b.emul_base(d, any);
            b.eadd(l3, d)
        }
    }
}

/// A test-only deviation of [`emit_phase_c_in_leaf`]'s closing check (the r2-fault arms
/// `phasec-bump` / `phasec-bump-noassert`): the rebuilt sum plus one, asserted or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RebuiltFault {
    Honest,
    Bump,
    BumpNoAssert,
    /// Review R-ROUTE2-TYPED M2 (`phasec-slot-claimswap`): the typed path pairs the first two
    /// tables of one kind (same capacity, interactions and width) with each other's claim split,
    /// transcript intact; level 1 must fail at `rebuilt = residual`.
    ClaimSwap,
    /// Its twin: the same swap with that assert dropped (must prove).
    ClaimSwapNoAssert,
    /// Item 3 (c) (`phasec-rank-swap-norebuilt` / `-bare`): the `rebuilt = residual` assert dropped,
    /// nothing bumped.
    NoAssert,
}

/// The reachable batched-rule degrees ([`kind_degree`]'s values).
pub(crate) const REACHABLE_DEGREES: [usize; 3] = [2, 3, 4];

/// Item 3 (b): a routed group's descriptor v4 cells, the ONE copy phase C reads (and the leaf's
/// opening share with it): the group's B1 slots and their kinds (every slot of its class list,
/// absent ones included: nv is their heights' OR, the degree comes from their presence), each
/// table's slot among them (table order), and each table's first column in the member-ordered
/// stream from the member record. Review R-ROUTE2-LOCALC M1: a table's presence is its B1 slot's
/// cell, for a local-only table too, and it gates the global pair, the local pair and the term.
pub(crate) struct GroupCells<'a> {
    pub slots: &'a [super::route2_descriptor::SlotCells],
    pub kinds: &'a [&'a str],
    pub table_slot: &'a [usize],
    pub ord0: &'a [Felt],
    /// Per slot of the class range (absent ones included): its member record's first-ordinal
    /// cell (zero for an absent slot: the partition asserts it).
    pub ord0_all: &'a [Felt],
}

/// Pieces A.2a / A.2b: a typed group's slot list seen from its members: `inv[s]` the member
/// (table) at list position `s` (`None`: an absent slot), each list position's presence cell (its
/// class-range slot's descriptor cell; without the descriptor its member's, the list then being
/// the members) and the PLAN walk order (the differential's: the members' positions in member
/// order, then the absent positions; live = the visited position's presence). ONE function for
/// both readers ([`emit_phase_c_in_leaf`]'s local steps and [`emit_typed_terms`]).
fn slot_list_view(
    ty: &TypedPhaseC<'_, '_>,
    cells: Option<&GroupCells<'_>>,
    table_presence: &[Felt],
) -> Result<(Vec<Option<usize>>, Vec<Felt>, Vec<usize>), String> {
    let n = ty.slot.len();
    let ns = ty.cap_shapes.len();
    if ns < n || ty.positions.len() != ns || table_presence.len() != n {
        return Err(format!(
            "route 2 phase C (typed): {n} members, {ns} slots, {} positions, {} presences",
            ty.positions.len(),
            table_presence.len()
        ));
    }
    let mut inv: Vec<Option<usize>> = vec![None; ns];
    for (m, &s) in ty.slot.iter().enumerate() {
        if s >= ns || inv[s].is_some() {
            return Err(format!(
                "route 2 phase C (typed): member slots {:?} are not distinct positions of {ns}",
                ty.slot
            ));
        }
        inv[s] = Some(m);
    }
    let presence: Vec<Felt> = match cells {
        Some(c) => {
            if ty.positions.iter().any(|&p| p >= c.slots.len()) {
                return Err(format!(
                    "route 2 phase C (typed): positions {:?} past {} slots",
                    ty.positions,
                    c.slots.len()
                ));
            }
            ty.positions.iter().map(|&p| c.slots[p].presence).collect()
        }
        None => {
            if ns != n {
                return Err("route 2 phase C (typed): absent slots without the descriptor".into());
            }
            (0..ns)
                .map(|s| table_presence[inv[s].expect("a member at every position")])
                .collect()
        }
    };
    let order: Vec<usize> = ty
        .slot
        .iter()
        .copied()
        .chain((0..ns).filter(|s| inv[*s].is_none()))
        .collect();
    Ok((inv, presence, order))
}

/// ★ Route 2, item 2 (B7a, per block): a routed group's phase C at data shape in the real leaf,
/// composed as `whir_batch_tests::a_routed_group_phase_c_at_data_shape_is_the_host` composes it:
/// from the routed stream's [`super::route2_routing::DualState`], its per-member claims and the
/// members' cells, `ξ` over `K = HEIGHT_CAP` slots counted by the group's height unary
/// ([`super::route2_routing::emit_phase_c_entry`]), the claimed sum over present members
/// ([`emit_claimed_sum`]), the counted constraint rounds ([`emit_counted_rounds`]: the native
/// round values at `D_cap` per slot, zero past the group's rounds and the degree, the degree a
/// one-hot), each member's term at its data height ([`emit_claim_split`] +
/// [`emit_term_at_height`]; lo = 1, or 0 for a one-row member), the rebuilt sum with the counted
/// padding ([`emit_rebuilt_sum`]) asserted equal to the residual. Per block the heights and the
/// degree's one-hot are plan constants (the tuple program reads B1's cells); `constraint` is the
/// native proof's round values (`num_vars_max` rounds of `degree` values).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_phase_c_in_leaf(
    b: &mut LfmBuilder,
    dual: &super::route2_routing::DualState,
    members: &[super::route2_routing::RoutedMember],
    claims: &[super::route2_routing::MemberClaim],
    shapes: &[super::whir_table::TableShape<'_>],
    constraint: &[Vec<Ext>],
    degree: usize,
    factor_values: &[Vec<Ext>],
    z: Ext,
    alpha_powers: &[Ext],
    beta: Ext,
    rounds_mutation: RoundsMutation,
    rebuilt_fault: RebuiltFault,
    typed: Option<&TypedPhaseC<'_, '_>>,
    local: Option<&LocalPhaseC<'_>>,
    cells: Option<&GroupCells<'_>>,
    rounds_at_data: Option<usize>,
) -> Result<PhaseCInLeaf, String> {
    use crate::tables::types::FEE;
    let k = super::route2_descriptor::HEIGHT_CAP;
    let n = shapes.len();
    let m_cap = members.len();
    if claims.len() != m_cap || (n > m_cap && local.is_none()) || factor_values.len() != n {
        return Err(format!(
            "route 2 phase C: {n} tables, {m_cap} members, {} claims, {} factor sets",
            claims.len(),
            factor_values.len()
        ));
    }
    // Lane r2e2e-25 (the leaf tail): with `rounds_at_data = Some(native rounds)` the hinted rounds
    // are already at the data shape (`K` slots of `D_cap` values: the tuple's hint count), the
    // native count kept for the emission checks below.
    let d_cap_all = *REACHABLE_DEGREES.last().expect("a degree");
    if rounds_at_data.is_some()
        && (constraint.len() != k || constraint.iter().any(|r| r.len() != d_cap_all))
    {
        return Err(format!(
            "route 2 phase C: {} hinted round slots, the data shape is {k} x {d_cap_all}",
            constraint.len()
        ));
    }
    let num_vars = rounds_at_data.unwrap_or(constraint.len());
    if num_vars > k || shapes.iter().any(|s| s.num_vars > num_vars) {
        return Err(format!(
            "route 2 phase C: {num_vars} rounds past the cap {k}"
        ));
    }
    // Review R-ROUTE2-PHASEC-LEAF L6: the hinted rounds are exactly the tallest member's height
    // (natively `constraint.len() == plan.num_vars`), never more rounds than the members state.
    let tallest = shapes.iter().map(|s| s.num_vars).max().unwrap_or(0);
    if num_vars != tallest {
        return Err(format!(
            "route 2 phase C: {num_vars} hinted rounds, the tallest member has {tallest}"
        ));
    }
    let d_cap = *REACHABLE_DEGREES.last().expect("a degree");
    if !REACHABLE_DEGREES.contains(&degree)
        || (rounds_at_data.is_none() && constraint.iter().any(|r| r.len() != degree))
    {
        return Err(format!(
            "route 2 phase C: degree {degree} outside {REACHABLE_DEGREES:?}"
        ));
    }
    let one = b.felt_const(FE::one());
    let zero_f = b.felt_const(FE::zero());
    let zero = b.ext_const(&FEE::zero());
    // Per block: each member's height in unary (B1's cells in the tuple program), the group's
    // height as their OR, the degree's one-hot.
    // Rows of `heights`: the members (member m = table m) or, in a local group, the tables.
    let rows = if local.is_some() { n } else { m_cap };
    if let Some(l) = local {
        let per_table = l.by_pos.is_none();
        if typed.is_none()
            || (per_table
                && (l.global_of.len() != n
                    || l.global_bus.len() != n
                    || l.local.len() != n
                    || l.global_of.iter().flatten().any(|&k| k >= m_cap)))
            || l.by_pos.zip(typed).is_some_and(|(bp, ty)| {
                bp.len() != ty.cap_shapes.len()
                    || bp.iter().zip(ty.lmark).any(|(x, &lm)| x.is_some() != lm)
            })
        {
            return Err(format!(
                "route 2 phase C (local): {n} tables, {} / {} / {} per-table cells, typed {}",
                l.global_of.len(),
                l.global_bus.len(),
                l.local.len(),
                typed.is_some()
            ));
        }
    }
    // Item 3 (b): with the descriptor's cells, each table's height is its B1 slot's unary (ONE
    // copy: the opening share reads the same cells), nv their OR over the group's slots and the
    // degree from the slots' presence and kinds; otherwise (laptop tests) plan constants.
    if let Some(c) = cells {
        if c.table_slot.len() != n
            || c.ord0.len() != n
            || c.kinds.len() != c.slots.len()
            || c.table_slot.iter().any(|&s| s >= c.slots.len())
        {
            return Err(format!(
                "route 2 phase C: {n} tables, {} table slots, {} ordinals, {} slots, {} kinds",
                c.table_slot.len(),
                c.ord0.len(),
                c.slots.len(),
                c.kinds.len()
            ));
        }
        // The degree the rounds are hinted at is the present kinds' (fails closed otherwise).
        let mut host = 2;
        for &s in c.table_slot {
            let kind = c.kinds[s];
            host = host.max(kind_degree(kind).ok_or_else(|| format!("{kind}: no kind degree"))?);
        }
        if host != degree {
            return Err(format!(
                "route 2 phase C: the present kinds' degree {host}, the group's {degree}"
            ));
        }
    }
    let heights: Vec<Vec<Felt>> = (0..rows)
        .map(|m| match (cells, m < n) {
            (Some(c), true) => c.slots[c.table_slot[m]].unary.clone(),
            _ => {
                let h = shapes.get(m).map_or(0, |s| s.num_vars);
                (0..k).map(|i| if i < h { one } else { zero_f }).collect()
            }
        })
        .collect();
    let nv: Vec<Felt> = match cells {
        Some(c) => super::route2_routing::group_height_unary(b, c.slots),
        None => (0..k)
            .map(|i| {
                let mut none = one;
                for h in &heights {
                    let not = b.sub(one, h[i]);
                    none = b.mul(none, not);
                }
                b.sub(one, none)
            })
            .collect(),
    };
    let bits: Vec<Felt> = match cells {
        Some(c) => emit_group_degree(b, c.slots, c.kinds, &REACHABLE_DEGREES)?,
        None => REACHABLE_DEGREES
            .iter()
            .map(|&d| if d == degree { one } else { zero_f })
            .collect(),
    };
    let _ = emit_degree_onehot(b, &bits, &REACHABLE_DEGREES);
    // Each table's presence: its B1 slot's cell (LOCALC M1), its routed member's cell asserted
    // equal to it (one copy); without the descriptor the routed member's (a local-only table: 1).
    // A local group (review R-ROUTE2-LOCALTIE M1): the routed member is paired with its table by
    // the step's global rank (`LocalSteps`), never by Rust's table-to-member map.
    let table_presence: Vec<Felt> = (0..n)
        .map(|t| {
            // D12.4: by position there is no per-table map (the value is read only without the
            // descriptor's cells, the laptop form).
            let member = match local {
                None => Some(t),
                Some(l) if l.by_pos.is_some() => None,
                Some(l) => l.global_of[t],
            };
            match cells {
                Some(c) => {
                    let p = c.slots[c.table_slot[t]].presence;
                    // Lane r2e2e-25 (one assert a PRESENT table: per-block instructions): with the
                    // typed walk the tie (`emit_walk_tie`) already asserts every routed unit's
                    // presence equal to its step's liveness, and the partition makes the live
                    // steps exactly the present slots (a prefix of `n` steps), so unit `t < n` is
                    // present = this slot's presence: implied, not emitted.
                    if local.is_none() && typed.is_none_or(|ty| ty.walk.is_none()) {
                        b.assert_eq(members[t].present, p);
                    }
                    p
                }
                None => member.map_or(one, |g| members[g].present),
            }
        })
        .collect();
    // Pieces A.2a / A.2b: the slot list's view (members at positions, presence by position, the
    // plan walk), one copy for the local steps and the typed terms.
    let slot_view = match typed {
        Some(ty) => Some(slot_list_view(ty, cells, &table_presence)?),
        None => None,
    };
    let local_steps: Option<LocalSteps> = match (local, typed, &slot_view) {
        (Some(l), Some(ty), Some((inv, pos_presence, order))) => {
            let ns = inv.len();
            let (walk, live): (Vec<Felt>, Vec<Felt>) = match ty.walk {
                Some((walk, live)) => (walk.to_vec(), live.to_vec()),
                None => (
                    order
                        .iter()
                        .map(|&s| b.felt_const(FE::from(s as u64)))
                        .collect(),
                    order.iter().map(|&s| pos_presence[s]).collect(),
                ),
            };
            // Review R-ROUTE2-KINDAIRS L7: the marks are the slot KINDS' (every position, absent
            // ones included), equal to the per-block classes at every present table.
            if ty.gmark.len() != ns || ty.lmark.len() != ns {
                return Err(format!(
                    "route 2 phase C (local): {} / {} marks for {ns} slots",
                    ty.gmark.len(),
                    ty.lmark.len()
                ));
            }
            for (m, &s) in ty.slot.iter().enumerate() {
                if l.by_pos.is_some() {
                    // D12.4: the marks are the slot kinds' (constants); no per-table map.
                    break;
                }
                if ty.gmark[s] != l.global_of[m].is_some() || ty.lmark[s] != l.local[m].is_some() {
                    return Err(format!(
                        "route 2 phase C (local): table {m}'s classes (global {}, local {}) are not \
                         its slot kind's ({}, {})",
                        l.global_of[m].is_some(),
                        l.local[m].is_some(),
                        ty.gmark[s],
                        ty.lmark[s]
                    ));
                }
            }
            let pairs: Vec<(Ext, Ext)> = claims.iter().map(|c| (c.p, c.q)).collect();
            Some(emit_local_steps(
                b, members, &pairs, &walk, &live, ty.gmark,
            )?)
        }
        _ => None,
    };
    // Review R-ROUTE2-LOCALRANK M1: a local group's presence and local pairs by POSITION (the
    // walk's index space: `ty.slot[m]` is table m's position), read at `walk[i]`.
    // Piece A.2b: every position of the slot list; an ABSENT position of a kind with a local
    // pair holds a zero pair (never counted: the local term and the step list are gated by the
    // step's liveness, and a live step visits a present position).
    let positions: Option<LocalPositions> = match (local, typed, &local_steps, &slot_view) {
        (Some(l), Some(ty), Some(_), Some((inv, pos_presence, _))) => {
            let pairs: Vec<Option<(Ext, Ext)>> = inv
                .iter()
                .enumerate()
                .map(|(s, m)| match (l.by_pos, m) {
                    (Some(bp), _) => bp[s].as_ref().map(|lp| (lp.p, lp.q)),
                    (None, Some(m)) => l.local[*m].map(|(c, _)| (c.1, c.2)),
                    (None, None) => ty.lmark[s].then_some((zero, zero)),
                })
                .collect();
            Some(emit_local_positions(b, pos_presence, &pairs)?)
        }
        _ => None,
    };
    if let (Some(steps), Some(pos), Some(_)) = (&local_steps, &positions, cells) {
        emit_local_presence(b, steps, pos);
    }
    let rounds: Vec<Vec<Ext>> = (0..k)
        .map(|j| {
            let mut v = constraint.get(j).cloned().unwrap_or_default();
            v.resize(d_cap, zero);
            v
        })
        .collect();
    // A local group's local pairs, gathered after the present global pairs (review
    // R-ROUTE2-DESC-LEAF M4): in STEP order, each gated by its step's liveness and its position's
    // kind mark (review R-ROUTE2-LOCALRANK M2).
    let local_values: Vec<(Ext, Ext, Felt)> = match (&local_steps, &positions) {
        (Some(steps), Some(pos)) => emit_local_step_list(b, steps, pos),
        _ => local
            .map(|l| {
                l.local
                    .iter()
                    .enumerate()
                    .filter_map(|(t, c)| c.map(|(c, _)| (c.1, c.2, table_presence[t])))
                    .collect()
            })
            .unwrap_or_default(),
    };
    // D12.4: the by-position form runs only through the steps (no per-table fallback).
    if local.is_some_and(|l| l.by_pos.is_some()) && (local_steps.is_none() || positions.is_none()) {
        return Err("route 2 phase C (by position): no walk steps or positions".into());
    }
    let (xis, lambda, mut t) = super::route2_routing::emit_phase_c_entry_local(
        b,
        dual,
        &nv,
        members,
        claims,
        &local_values,
        super::route2_routing::RouteMutation::Honest,
    );
    let present: Vec<Felt> = members.iter().map(|m| m.present).collect();
    let pairs: Vec<(Ext, Ext)> = claims.iter().map(|c| (c.p, c.q)).collect();
    let claimed = match local {
        None => emit_claimed_sum(b, lambda, &present, &pairs, None, ClaimedMutation::Honest),
        Some(_) if local_steps.is_some() => {
            let steps = local_steps.as_ref().expect("local steps");
            let pos = positions
                .as_ref()
                .ok_or("route 2 phase C (local): positions")?;
            let stride = emit_group_stride(b, lambda, local.and_then(|l| l.any));
            emit_local_claimed_sum_at(b, lambda, stride, steps, pos)
        }
        Some(l) => {
            // Natively `Σ_t λ^{5t}·(λ·p_t + λ²·q_t [global] + λ³·p^L_t + λ⁴·q^L_t [local])` over
            // the TABLES; a global pair gated by its member's presence.
            let l2 = b.emul(lambda, lambda);
            let l3 = b.emul(l2, lambda);
            let l4 = b.emul(l3, lambda);
            let stride = emit_group_stride(b, lambda, l.any);
            let weights = super::whir_poly::emit_challenge_powers(b, stride, n);
            let mut acc = zero;
            for tt in 0..n {
                let mut inner = zero;
                if let Some(k) = l.global_of[tt] {
                    let lp = b.emul(lambda, claims[k].p);
                    let g = b.emul_add(l2, claims[k].q, lp);
                    inner = b.eadd(inner, g);
                }
                if let Some((c, _)) = l.local[tt] {
                    inner = b.emul_add(l3, c.1, inner);
                    inner = b.emul_add(l4, c.2, inner);
                }
                // Review R-ROUTE2-LOCALC M1: the table's ONE presence gates both pairs.
                let inner = b.emul_base(inner, table_presence[tt]);
                acc = b.emul_add(weights[tt], inner, acc);
            }
            acc
        }
    };
    let (point, residual) = emit_counted_rounds(
        b,
        &mut t,
        claimed,
        &nv,
        (&bits, &REACHABLE_DEGREES),
        &rounds,
        rounds_mutation,
    );
    let l2 = b.emul(lambda, lambda);
    let l3 = b.emul(l2, lambda);
    // Piece A.2a: over the slot bodies too (an absent slot's kind may have more roots than any
    // present table).
    let max_roots = shapes
        .iter()
        .map(|s| s.ir.num_roots())
        .chain(
            typed
                .iter()
                .flat_map(|t| t.cap_shapes.iter().map(|s| s.ir.num_roots())),
        )
        .max()
        .unwrap_or(0);
    let betas = super::whir_poly::emit_challenge_powers(b, beta, max_roots);
    let ctx = super::whir_batch::TermContext {
        r: &point,
        xi: &xis,
        betas: &betas,
        lambdas: [lambda, l2, l3],
        lambda4: local.map(|_| b.emul(l3, lambda)),
    };
    // Review R-ROUTE2-TYPED L5: the leaf always runs the typed bodies; the per-member own-shape
    // form is gone (its pieces stay covered by their laptop tests).
    let ty = typed.ok_or("route 2 phase C: the typed bodies are required")?;
    let (terms, rebuilt, count) = match Some(ty) {
        None => unreachable!("typed bodies"),
        Some(ty) => {
            let (terms, rebuilt, count) = emit_typed_terms(
                b,
                ty,
                members,
                claims,
                shapes,
                &heights,
                &table_presence,
                cells,
                &nv,
                &ctx,
                z,
                alpha_powers,
                lambda,
                local,
                local_steps.as_ref(),
                matches!(
                    rebuilt_fault,
                    RebuiltFault::ClaimSwap | RebuiltFault::ClaimSwapNoAssert
                ),
            )?;
            (terms, rebuilt, Some(count))
        }
    };
    // Test faults (review R-ROUTE2-PHASEC-LEAF, item 4): the rebuilt sum moved by one with the
    // transcript intact; its twin also drops the assert.
    let rebuilt = match rebuilt_fault {
        RebuiltFault::Honest
        | RebuiltFault::ClaimSwap
        | RebuiltFault::ClaimSwapNoAssert
        | RebuiltFault::NoAssert => rebuilt,
        RebuiltFault::Bump | RebuiltFault::BumpNoAssert => {
            let one_e = b.ext_const(&FEE::one());
            b.eadd(rebuilt, one_e)
        }
    };
    if !matches!(
        rebuilt_fault,
        RebuiltFault::BumpNoAssert | RebuiltFault::ClaimSwapNoAssert | RebuiltFault::NoAssert
    ) {
        b.assert_eq_ext(rebuilt, residual);
    }
    Ok(PhaseCInLeaf {
        point,
        lambda,
        transcript: t,
        claimed,
        residual,
        terms,
        rebuilt,
        count,
    })
}

/// Item 3 (c), review R-ROUTE2-TYPED M2: the walk binds each visited slot's member-rank cell to
/// its step: `ρ_{walk[i]} = i` on a live step (`live[i]`), read from ONE table over the rank
/// cells at the walk cell; an absent slot's rank is zero (`ρ_s·(1 − present_s) = 0`). The walk
/// tiles the member-ordered stream (`emit_member_partition`), so step `i` is member rank `i` and a
/// slot whose claim is read at `ρ_s` reads its own member's. `dropped` (test fault only) emits
/// nothing. Prints the asserts' address range under the r2-fault build.
pub(crate) fn emit_rank_binding(
    b: &mut LfmBuilder,
    rank: &[Felt],
    walk: &[Felt],
    live: &[Felt],
    slot_presence: &[Felt],
    dropped: bool,
) {
    assert_eq!(walk.len(), live.len(), "a live cell a step");
    assert_eq!(rank.len(), slot_presence.len(), "a presence a slot");
    let rank_cells: Vec<super::builder::Cell> = rank
        .iter()
        .map(|r| super::builder::Cell(r.addr()))
        .collect();
    let rt = b.cap_table(&rank_cells);
    let a0 = b.next_addr();
    if !dropped {
        let zero = b.felt_const(FE::zero());
        let one = b.felt_const(FE::one());
        for (i, (&w, &l)) in walk.iter().zip(live).enumerate() {
            let r = Felt(b.cap_read_at(rt, w).addr());
            let ic = b.felt_const(FE::from(i as u64));
            let d = b.sub(r, ic);
            let gated = b.mul(d, l);
            b.assert_eq(gated, zero);
        }
        for (&r, &p) in rank.iter().zip(slot_presence) {
            let not = b.sub(one, p);
            let z = b.mul(r, not);
            b.assert_eq(z, zero);
        }
    }
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word().is_some() {
        eprintln!("R2FAULT rank asserts addr [{a0}, {})", b.next_addr());
    }
    let _ = a0;
}

/// M4 (reviews R-ROUTE2-BYPOS M4 and R-ROUTE2-D10B M2): one slot's preprocessed leg in data form,
/// by its KIND (never by the block's present tables). Every leg reads the slot's preprocessed
/// columns from the group's ONE stream table at its first ordinal ([`super::route2_open::
/// emit_member_columns`]: presence-gated, an absent slot reads zeros) and asserts each equal to
/// presence times the column's multilinear extension at the slot's row point `r[..h]`, `h` its
/// data height (the phase-C point's prefix, as the native leg's `point[..num_vars]`).
#[derive(Clone)]
pub(crate) enum SlotLeg {
    /// No preprocessed column.
    None,
    /// Every preprocessed column settled by the prepared opening (DECODE): no instruction here.
    Prepared,
    /// PAGE_Z / PAGE_P: OFFSET (column 0) at the slot's DATA height, a closed form of its unary
    /// height cells ([`emit_ramp_at_height`]).
    Ramp,
    /// CPU: TIMESTAMP (column 0) `= 4·(row + 1)` at the slot's DATA height: four times the ramp
    /// plus four ([`super::preprocessed::emit_timestamp_ramp`]'s form; `ts_base` is the bus's,
    /// D10's cell, never this column).
    Timestamp,
    /// A kind at one fixed height `vars` (its capacity): the slot's height pinned to it when
    /// present (`u_{vars-1} = presence`; the body's cap bound gives `u_vars = 0`), its columns'
    /// closed form at `r[..vars]`.
    Fixed { vars: usize, form: FixedLeg },
    /// A slot the program pins ABSENT (a PAGE_W slot past the ELF's data pages): presence = 0.
    PinnedAbsent,
}

/// [`SlotLeg::Fixed`]'s closed forms.
#[derive(Clone)]
pub(crate) enum FixedLeg {
    Bitwise,
    LocalBytes,
    JumpdestStep,
    /// Constant columns (KECCAK_RC, SHA256_K: block-independent).
    Const(Vec<Vec<FE>>),
    /// REGISTER: the program's constant columns (OFFSET, INIT with STACK_TOP and the ELF's entry
    /// point, FINI with PC = 1, IS_PC) with FINI_0's committed-bytes entry zero, plus ONE
    /// `committed` cell at (FINI_0, row x254).
    Register {
        columns: Vec<Vec<FE>>,
        committed: Felt,
    },
    /// PAGE_W at slot `i` of its kind: OFFSET and the four INIT halves of the ELF's `i`-th data
    /// page; presence pinned to 1 and the slot's aux cell (B1's page word, `base >> 12`) pinned to
    /// that page's, so the INIT the program checks is the page the slot's D10 terms address.
    PageW {
        init: Vec<Vec<FE>>,
        aux: u64,
    },
    /// PAGE_W at slot `i` whose ELF page is DENSE (the genesis rule's prepared page: its five
    /// columns are settled by the prepared stack's opening): presence pinned to 1 and the aux cell
    /// pinned to the page's, no value check here (the opening's).
    PageWPrepared {
        aux: u64,
    },
}

impl SlotLeg {
    /// How many preprocessed columns the leg reads and checks (held equal to the body's count at
    /// emission; a prepared or pinned-absent slot reads none).
    pub(crate) fn columns(&self) -> usize {
        match self {
            SlotLeg::None | SlotLeg::Prepared | SlotLeg::PinnedAbsent => 0,
            SlotLeg::Ramp | SlotLeg::Timestamp => 1,
            SlotLeg::Fixed { form, .. } => match form {
                FixedLeg::Bitwise => crate::tables::bitwise::NUM_PRECOMPUTED_COLS,
                FixedLeg::LocalBytes => crate::tables::local_bytes::NUM_PRECOMPUTED_COLS,
                FixedLeg::JumpdestStep => crate::tables::jumpdest_step::NUM_PRECOMPUTED_COLS,
                FixedLeg::Const(c) | FixedLeg::Register { columns: c, .. } => c.len(),
                FixedLeg::PageW { init, .. } => 1 + init.len(),
                FixedLeg::PageWPrepared { .. } => 0,
            },
        }
    }
}

/// A test-only deviation of [`emit_slot_leg`] (each drops one barrier: the mutants of the leg's
/// refusal tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum LegMutation {
    Honest,
    /// No value assert.
    NoValueAssert,
    /// A fixed kind's height not pinned.
    NoHeightPin,
    /// PAGE_W's aux not pinned to its ELF page.
    NoAuxPin,
    /// PAGE_W's / a pinned-absent slot's presence not pinned.
    NoPresencePin,
}

/// Test only: the leg mutation every [`emit_slot_leg`] of the thread takes (the laptop refusal
/// tests' mutants).
#[cfg(test)]
pub(crate) mod leg_faults {
    use super::LegMutation;
    std::thread_local! {
        static ON: std::cell::Cell<LegMutation> = const { std::cell::Cell::new(LegMutation::Honest) };
    }
    pub(crate) fn get() -> LegMutation {
        ON.with(std::cell::Cell::get)
    }
    pub(crate) fn set(m: LegMutation) {
        ON.with(|c| c.set(m));
    }
}

/// The leg mutation in force: the thread's (tests), or the card arms' words (feature `r2-fault`,
/// prototype only; must not exist in any PR): `m4-ramp-bump-noassert` drops the value asserts,
/// `m4-pagew-aux-bump-nopin` the aux pin.
fn leg_mutation() -> LegMutation {
    #[cfg(test)]
    if leg_faults::get() != LegMutation::Honest {
        return leg_faults::get();
    }
    #[cfg(feature = "r2-fault")]
    match super::route2_open::r2_fault_word().as_deref() {
        Some("m4-ramp-bump-noassert" | "m4-ts-bump-noassert") => {
            return LegMutation::NoValueAssert;
        }
        Some("m4-pagew-aux-bump-nopin") => return LegMutation::NoAuxPin,
        _ => {}
    }
    LegMutation::Honest
}

/// Card arms (feature `r2-fault`; must not exist in any PR): which slot's leg is bumped, by list
/// position: `m4-ramp-bump[-noassert]` the first PRESENT ramp (PAGE_Z / PAGE_P) slot's OFFSET
/// value plus one; `m4-pagew-aux-bump[-nopin]` the first PAGE_W slot's pinned aux plus one.
#[allow(unused_variables)]
fn leg_bump_at(legs: &[SlotLeg], present: &[bool]) -> Option<usize> {
    #[cfg(feature = "r2-fault")]
    {
        let word = super::route2_open::r2_fault_word();
        let at = match word.as_deref() {
            Some("m4-ramp-bump" | "m4-ramp-bump-noassert") => {
                (0..legs.len()).find(|&s| matches!(legs[s], SlotLeg::Ramp) && present[s])
            }
            Some("m4-ts-bump" | "m4-ts-bump-noassert") => {
                (0..legs.len()).find(|&s| matches!(legs[s], SlotLeg::Timestamp) && present[s])
            }
            Some("m4-pagew-aux-bump" | "m4-pagew-aux-bump-nopin") => (0..legs.len()).find(|&s| {
                matches!(
                    legs[s],
                    SlotLeg::Fixed {
                        form: FixedLeg::PageW { .. } | FixedLeg::PageWPrepared { .. },
                        ..
                    }
                )
            }),
            _ => return None,
        };
        eprintln!(
            "R2FAULT {}: slot {at:?} (present {:?})",
            word.as_deref().unwrap_or(""),
            at.map(|s| present[s])
        );
        return at;
    }
    #[cfg(not(feature = "r2-fault"))]
    None
}

/// The OFFSET ramp `Σ_{k<h} 2^{h-1-k}·r_k` ([`super::preprocessed::emit_offset_ramp`] over
/// `r[..h]`) at a DATA height `h` given in unary (`unary[k] = [h > k]`, a non-increasing boolean
/// prefix: B1's cells): Horner `acc ← acc + u_k·(acc + r_k)` over `k < unary.len()` doubles and
/// adds exactly on the live coordinates and keeps `acc` past them; zero at `h = 0`.
pub(crate) fn emit_ramp_at_height(b: &mut LfmBuilder, r: &[Ext], unary: &[Felt]) -> Ext {
    use crate::tables::types::FEE;
    assert!(
        r.len() >= unary.len(),
        "a ramp's coordinates cover its height cells"
    );
    let mut acc = b.ext_const(&FEE::zero());
    for (&u, &rk) in unary.iter().zip(r) {
        let t = b.eadd(acc, rk);
        let step = b.emul_base(t, u);
        acc = b.eadd(acc, step);
    }
    acc
}

/// `eq(point, row)` with `point[0]` the row index's HIGH bit (the leg's order,
/// [`super::preprocessed::emit_const_mle_at`]'s).
fn emit_eq_at_row(b: &mut LfmBuilder, point: &[Ext], row: usize) -> Ext {
    use crate::tables::types::FEE;
    let n = point.len();
    let one = b.ext_const(&FEE::one());
    let mut acc = one;
    for (level, &p) in point.iter().enumerate() {
        let f = if (row >> (n - 1 - level)) & 1 == 1 {
            p
        } else {
            b.esub(one, p)
        };
        acc = b.emul(acc, f);
    }
    acc
}

/// M4: one slot's preprocessed leg ([`SlotLeg`]). `unary` the slot's height cells over the group's
/// round slots, `r` the phase-C point (at least as long), `aux` the slot's B1 aux cell (read by a
/// PAGE_W leg only). Every assert holds for an ABSENT slot (presence 0: zero reads, zero unary
/// cells) except PAGE_W's presence pin, which is the point of it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_slot_leg(
    b: &mut LfmBuilder,
    leg: &SlotLeg,
    stream: &super::route2_open::StreamTable,
    present: Felt,
    ord0: Felt,
    unary: &[Felt],
    aux: Felt,
    r: &[Ext],
    mutation: LegMutation,
    bump: bool,
) -> Result<(), String> {
    let fixed_vars = match leg {
        SlotLeg::None | SlotLeg::Prepared => return Ok(()),
        SlotLeg::PinnedAbsent => {
            if mutation != LegMutation::NoPresencePin {
                let zero = b.felt_const(FE::zero());
                b.assert_eq(present, zero);
            }
            return Ok(());
        }
        SlotLeg::Ramp | SlotLeg::Timestamp => None,
        SlotLeg::Fixed { vars, .. } => Some(*vars),
    };
    if let Some(vars) = fixed_vars
        && (vars == 0 || vars > unary.len() || vars > r.len())
    {
        return Err(format!(
            "route 2 M4: a fixed leg at 2^{vars} rows over {} height cells",
            unary.len()
        ));
    }
    if r.len() < unary.len() {
        return Err("route 2 M4: a leg's point is shorter than its height cells".into());
    }
    let values = super::route2_open::emit_member_columns(b, stream, present, ord0, leg.columns());
    let expected: Vec<Ext> = match leg {
        SlotLeg::Ramp => vec![emit_ramp_at_height(b, r, unary)],
        SlotLeg::Timestamp => {
            let ramp = emit_ramp_at_height(b, r, unary);
            let stride = b.ext_const(&crate::tables::types::FEE::from(
                crate::tables::cpu::TIMESTAMP_STRIDE,
            ));
            vec![b.emul_add(stride, ramp, stride)]
        }
        SlotLeg::Fixed { vars, form } => {
            let vars = *vars;
            if mutation != LegMutation::NoHeightPin {
                b.assert_eq(unary[vars - 1], present);
            }
            let point = &r[..vars];
            match form {
                FixedLeg::Bitwise => {
                    if vars != crate::tables::bitwise::NUM_VARS {
                        return Err(format!("route 2 M4: BITWISE at 2^{vars} rows"));
                    }
                    super::preprocessed::emit_bitwise_preprocessed(b, point).to_vec()
                }
                FixedLeg::LocalBytes => {
                    if vars != crate::tables::local_bytes::LOG_ROWS {
                        return Err(format!("route 2 M4: LOCAL_BYTES at 2^{vars} rows"));
                    }
                    super::preprocessed::emit_local_bytes_preprocessed(b, point).to_vec()
                }
                FixedLeg::JumpdestStep => {
                    if vars != super::preprocessed::JUMPDEST_STEP_VARS {
                        return Err(format!("route 2 M4: JUMPDEST_STEP at 2^{vars} rows"));
                    }
                    super::preprocessed::emit_jumpdest_step_preprocessed(b, point).to_vec()
                }
                FixedLeg::Const(columns) => {
                    if columns.iter().any(|c| c.len() != 1 << vars) {
                        return Err(format!("route 2 M4: constant columns not 2^{vars} rows"));
                    }
                    let view: Vec<&[FE]> = columns.iter().map(Vec::as_slice).collect();
                    super::preprocessed::emit_const_mle_at(b, &view, point)
                }
                FixedLeg::Register { columns, committed } => {
                    use crate::tables::register::inrow::cols;
                    let row = crate::tables::register::X254_INDEX / 2;
                    if columns.iter().any(|c| c.len() != 1 << vars)
                        || columns.len() <= cols::FINI_0
                        || columns[cols::FINI_0][row] != FE::zero()
                    {
                        return Err(
                            "route 2 M4: REGISTER's constant columns are not its skeleton".into(),
                        );
                    }
                    let view: Vec<&[FE]> = columns.iter().map(Vec::as_slice).collect();
                    let mut v = super::preprocessed::emit_const_mle_at(b, &view, point);
                    let eq = emit_eq_at_row(b, point, row);
                    let cb = b.emul_base(eq, *committed);
                    v[cols::FINI_0] = b.eadd(v[cols::FINI_0], cb);
                    v
                }
                FixedLeg::PageW { init, aux: want } => {
                    if vars != crate::tables::page_w::NUM_VARS
                        || init.len() != 4
                        || init.iter().any(|c| c.len() != 1 << vars)
                    {
                        return Err(format!("route 2 M4: PAGE_W at 2^{vars} rows"));
                    }
                    if mutation != LegMutation::NoPresencePin {
                        let one = b.felt_const(FE::one());
                        b.assert_eq(present, one);
                    }
                    if mutation != LegMutation::NoAuxPin {
                        let w = b.felt_const(FE::from(*want + u64::from(bump)));
                        b.assert_eq(aux, w);
                    }
                    let mut v = vec![super::preprocessed::emit_offset_ramp(b, point)];
                    let view: Vec<&[FE]> = init.iter().map(Vec::as_slice).collect();
                    v.extend(super::preprocessed::emit_sparse_mle_at(b, &view, point));
                    v
                }
                FixedLeg::PageWPrepared { aux: want } => {
                    if vars != crate::tables::page_w::NUM_VARS {
                        return Err(format!("route 2 M4: PAGE_W at 2^{vars} rows"));
                    }
                    if mutation != LegMutation::NoPresencePin {
                        let one = b.felt_const(FE::one());
                        b.assert_eq(present, one);
                    }
                    if mutation != LegMutation::NoAuxPin {
                        let w = b.felt_const(FE::from(*want + u64::from(bump)));
                        b.assert_eq(aux, w);
                    }
                    Vec::new()
                }
            }
        }
        SlotLeg::None | SlotLeg::Prepared | SlotLeg::PinnedAbsent => unreachable!(),
    };
    let mut expected = expected;
    if bump && matches!(leg, SlotLeg::Ramp | SlotLeg::Timestamp) {
        let one = b.ext_const(&crate::tables::types::FEE::one());
        expected[0] = b.eadd(expected[0], one);
    }
    if expected.len() != values.len() {
        return Err(format!(
            "route 2 M4: a leg of {} values over {} columns",
            expected.len(),
            values.len()
        ));
    }
    if mutation != LegMutation::NoValueAssert {
        for (e, v) in expected.iter().zip(&values) {
            let gated = b.emul_base(*e, present);
            b.assert_eq_ext(gated, *v);
        }
    }
    Ok(())
}

/// [`emit_phase_c_in_leaf`]'s typed capacity bodies ([`TypedPhaseC`]): the present members as
/// slots in B1 record order, each at its kind's capacity, factor values from the ONE stream table;
/// the partition walk over (presence, ordinal, width) tiles the stream and its count is returned;
/// the rebuilt sum at member rank over the same walk cells. Returns the padded slot terms in
/// member order, the rebuilt sum and the count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_typed_terms(
    b: &mut LfmBuilder,
    ty: &TypedPhaseC<'_, '_>,
    members: &[super::route2_routing::RoutedMember],
    claims: &[super::route2_routing::MemberClaim],
    shapes: &[super::whir_table::TableShape<'_>],
    heights: &[Vec<Felt>],
    presence: &[Felt],
    cells: Option<&GroupCells<'_>>,
    nv: &[Felt],
    ctx: &super::whir_batch::TermContext<'_>,
    z: Ext,
    alpha_powers: &[Ext],
    lambda: Ext,
    local: Option<&LocalPhaseC<'_>>,
    local_steps: Option<&LocalSteps>,
    claim_swap: bool,
) -> Result<(Vec<Ext>, Ext, Felt), String> {
    use super::route2_open::{EntryMutation, MemberOpenCells, OpeningSlot, emit_member_partition};
    use crate::tables::types::FEE;
    // Piece A.2a: `n` tables (members), `ns` positions of the slot list (every slot of the class
    // range under the tuple slot iteration; the present slots otherwise, `ns = n`). "By table"
    // (member order: shapes, factor values, splits, `ty.slot`) and "by slot" (list order:
    // bodies, floors, presence, ordinals, heights, ranks, the walk) are different indexings.
    let n = shapes.len();
    let ns = ty.cap_shapes.len();
    let k = nv.len();
    if ty.lo.len() != ns || ty.slot.len() != n || ty.positions.len() != ns || ns < n {
        return Err(format!(
            "route 2 phase C (typed): {n} tables, {ns} bodies, {} floors, {} member slots, {} \
             positions",
            ty.lo.len(),
            ty.slot.len(),
            ty.positions.len()
        ));
    }
    if ty.gmark.len() != ns || ty.lmark.len() != ns || ty.class_bus.len() != ns {
        return Err(format!(
            "route 2 phase C (typed): {} / {} marks, {} class buses for {ns} slots",
            ty.gmark.len(),
            ty.lmark.len(),
            ty.class_bus.len()
        ));
    }
    // The members' list positions, each position's presence and the plan walk: ONE view.
    let (inv, pos_presence_view, plan_order) = slot_list_view(ty, cells, presence)?;
    for (m, own) in shapes.iter().enumerate() {
        let s = ty.slot[m];
        let cap = &ty.cap_shapes[s];
        if cap.num_vars < own.num_vars
            || cap.num_columns != own.num_columns
            || (ty.lo[s] > own.num_vars)
        {
            return Err(format!(
                "route 2 phase C (typed): member {m} at height {} ({} columns) outside its \
                 kind's body at capacity {} ({} columns, lo {})",
                own.num_vars, own.num_columns, cap.num_vars, cap.num_columns, ty.lo[s]
            ));
        }
    }
    for (s, cap) in ty.cap_shapes.iter().enumerate() {
        if cap.num_vars > k {
            return Err(format!(
                "route 2 phase C (typed): slot {s}'s body at capacity {} past {k} rounds",
                cap.num_vars
            ));
        }
        // Review R-ROUTE2-PHASEC-LEAF M2 (b), fail closed: at lo = 0 the one-hot's floor is the
        // presence cell, which only a kind with no public selector may take on trust here (HALT:
        // 0 selectors); a lo-0 kind that reads the one-hot needs its own test first.
        if ty.lo[s] == 0 && !cap.ir.public_selectors().is_empty() {
            return Err(format!(
                "route 2 phase C (typed): slot {s} admitted at lo 0 reads {} public selectors",
                cap.ir.public_selectors().len()
            ));
        }
    }
    // Each table's presence: [`emit_phase_c_in_leaf`]'s (its B1 slot's cell with the descriptor).
    let presence = presence.to_vec();
    if presence.len() != n {
        return Err(format!(
            "route 2 phase C (typed): {} presences",
            presence.len()
        ));
    }
    // Each table's first column in the member-ordered stream: the member record's cell (item 3
    // (b), the share's same cell), or a plan constant without the descriptor.
    let ord0: Vec<Felt> = match cells {
        Some(c) => c.ord0.to_vec(),
        None => {
            let mut ord0 = Vec::with_capacity(n);
            let mut pos = 0u64;
            for s in shapes {
                ord0.push(b.felt_const(FE::from(pos)));
                pos += s.num_columns as u64;
            }
            ord0
        }
    };
    // Piece A.2a: each LIST position's presence, first ordinal and unary height: its class-range
    // slot's descriptor cells (absent slots included); without the descriptor (laptop) the
    // members' (then the list is the members).
    let pos_presence = pos_presence_view;
    let (pos_ord0, pos_heights): (Vec<Felt>, Vec<Vec<Felt>>) = match cells {
        Some(c) => {
            if ty.positions.iter().any(|&p| p >= c.ord0_all.len()) {
                return Err(format!(
                    "route 2 phase C (typed): positions {:?} past {} ordinals",
                    ty.positions,
                    c.ord0_all.len()
                ));
            }
            (
                ty.positions.iter().map(|&p| c.ord0_all[p]).collect(),
                ty.positions
                    .iter()
                    .map(|&p| c.slots[p].unary.clone())
                    .collect(),
            )
        }
        None => {
            // `slot_list_view` refused absent slots without the descriptor.
            let at = |s: usize| inv[s].expect("a member at every position");
            (
                (0..ns).map(|s| ord0[at(s)]).collect(),
                (0..ns).map(|s| heights[at(s)].clone()).collect(),
            )
        }
    }; // The global pair's split at the kind's capacity (its routed member's claim), by TABLE.
    let global_bus = |m: usize| -> Option<&[BusShape]> {
        match local {
            None => Some(ty.cap_shapes[ty.slot[m]].bus),
            // D12.4: by position, the slot body's global class.
            Some(l) if l.by_pos.is_some() => {
                let s = ty.slot[m];
                ty.gmark[s].then_some(&ty.class_bus[s].0[..])
            }
            Some(l) => l.global_bus[m],
        }
    };
    // The same by LIST position: a non-local slot's body's bus (absent slots included); in a
    // local group a present slot's table's global pair, an absent one its body's global class
    // (piece A.2b; `None` for a kind without a global pair).
    let bus_at = |s: usize| -> Option<&[BusShape]> {
        match (local, inv[s]) {
            (None, _) => Some(ty.cap_shapes[s].bus),
            (Some(l), _) if l.by_pos.is_some() => ty.gmark[s].then_some(&ty.class_bus[s].0[..]),
            (Some(_), Some(m)) => global_bus(m),
            (Some(_), None) => ty.gmark[s].then_some(&ty.class_bus[s].0[..]),
        }
    };
    let member_of = |m: usize| -> Option<usize> {
        match local {
            None => Some(m),
            Some(l) if l.by_pos.is_some() => ty.gmark[ty.slot[m]].then_some(m),
            Some(l) => l.global_of[m],
        }
    };
    // Rust's pairing (no rank cells): each table's own claim split; with rank cells the slots
    // read the claim table instead (below), so these are not emitted.
    let splits: Vec<Option<(Vec<Ext>, Vec<Ext>)>> = (0..if ty.rank.is_some() { 0 } else { n })
        .map(|m| {
            let cap = ty.cap_shapes[ty.slot[m]].num_vars;
            match (member_of(m), global_bus(m)) {
                (Some(g), Some(bus)) => {
                    let kk = super::whir_bus::claim_point_vars(bus.len(), 0);
                    Some(emit_claim_split(
                        b,
                        &claims[g],
                        &members[g].chunks,
                        kk,
                        &heights[m][..cap],
                        SplitMutation::Honest,
                    ))
                }
                _ => None,
            }
        })
        .collect();
    // The local pair's split (per block static: the native local claim `interaction ‖ rows`).
    let zero = b.ext_const(&FEE::zero());
    let mut local_splits: Vec<Option<(Vec<Ext>, Vec<Ext>)>> = Vec::with_capacity(n);
    for m in 0..n {
        let cap = ty.cap_shapes[ty.slot[m]].num_vars;
        let split = match local
            .filter(|l| l.by_pos.is_none())
            .and_then(|l| l.local[m])
        {
            None => None,
            Some((claim, bus)) => {
                let kl = super::whir_bus::claim_point_vars(bus.len(), 0);
                let rows = shapes[m].num_vars;
                if claim.0.len() != kl + rows {
                    return Err(format!(
                        "route 2 phase C (local): table {m}'s local claim has {} coordinates, \
                         {kl} + {rows} expected",
                        claim.0.len()
                    ));
                }
                let mut row = claim.0[kl..].to_vec();
                row.resize(cap, zero);
                Some((claim.0[..kl].to_vec(), row))
            }
        };
        local_splits.push(split);
    }
    // Item 3 (c): the global claim splits by slot. With rank cells, slot `s` reads its table's
    // claim at `ρ_s` from ONE table-ordered claim table (row `m` = `[ℓ_m, combine, point, zeros]`
    // of table `m`'s routed member, a zero row for a table without a global pair); the walk binds
    // `ρ_{walk[i]} = i`. Without them, Rust's inverse permutation pairs slot and table.
    let slot_splits: Vec<Option<(Vec<Ext>, Vec<Ext>)>> = match ty.rank {
        // Rust's pairing (the differential): a member's own split; an ABSENT slot (no member)
        // zeros of its body's lengths, its term gated by its zero presence.
        None => (0..ns)
            .map(|s| match inv[s] {
                Some(m) => splits[m].clone(),
                None => bus_at(s).map(|bus| {
                    let kk = super::whir_bus::claim_point_vars(bus.len(), 0);
                    (vec![zero; kk], vec![zero; ty.cap_shapes[s].num_vars])
                }),
            })
            .collect::<Vec<_>>(),
        Some(rank) => {
            if rank.len() != ns {
                return Err(format!(
                    "route 2 phase C (typed): {} rank cells for {ns} slots",
                    rank.len()
                ));
            }
            // Rows: table `m` (its routed member's claim) in a non-local group; in a LOCAL group
            // the routed units in UNIT order (review R-ROUTE2-LOCALTIE M1), read at the step's
            // global rank `ρ` (no Rust table-to-member map).
            // Piece A.2a: in a non-local group too the rows are the routed units in unit order
            // (unit `k` = member `k`): a slot reads its rank's row, an absent slot (rank 0) a row
            // its zero presence gates away.
            let members_with: Vec<(usize, usize)> = match (local_steps, local) {
                (Some(_), _) | (None, None) => (0..members.len()).map(|k| (k, k)).collect(),
                (None, Some(_)) => (0..n)
                    .filter_map(|m| match (member_of(m), global_bus(m)) {
                        (Some(g), Some(_)) => Some((m, g)),
                        _ => None,
                    })
                    .collect(),
            };
            let l_cap = members_with
                .first()
                .map_or(0, |&(_, g)| claims[g].combine.len());
            if members_with
                .iter()
                .any(|&(_, g)| claims[g].combine.len() != l_cap)
            {
                return Err("route 2 phase C (typed): claims of different combine lengths".into());
            }
            let max_point = members_with
                .iter()
                .map(|&(_, g)| claims[g].point.len())
                .max()
                .unwrap_or(0);
            let reads = |s: usize| -> usize {
                bus_at(s).map_or(0, |bus| {
                    super::whir_bus::claim_point_vars(bus.len(), 0) + ty.cap_shapes[s].num_vars
                })
            };
            let max_reads = (0..ns).map(reads).max().unwrap_or(0);
            let w = 1 + l_cap + max_point + max_reads;
            let zero_cell = zero.as_cell();
            let rows = match (local_steps, local) {
                (Some(_), _) => members.len() + 1,
                (None, None) => members.len(),
                (None, Some(_)) => n,
            };
            let mut nodes: Vec<super::builder::Cell> = vec![zero_cell; rows * w];
            for &(m, g) in &members_with {
                // ℓ = Σ_j [c > 2^j] over j < L_cap (as emit_claim_split).
                let mut ell = b.felt_const(FE::zero());
                for j in 0..l_cap {
                    if let Some(&c) = members[g].chunks.get(1 << j) {
                        ell = b.add(ell, c);
                    }
                }
                nodes[m * w] = super::builder::Cell(ell.addr());
                for (i, e) in claims[g].combine.iter().chain(&claims[g].point).enumerate() {
                    nodes[m * w + 1 + i] = e.as_cell();
                }
            }
            let table = b.cap_table(&nodes);
            let wc = b.felt_const(FE::from(w as u64));
            let lc = b.felt_const(FE::from(l_cap as u64 + 1));
            (0..ns)
                .map(|s| {
                    let paired = match (local, inv[s]) {
                        (None, _) => true,
                        (Some(_), Some(m)) => member_of(m).is_some(),
                        (Some(_), None) => ty.gmark[s],
                    };
                    let (true, Some(bus)) = (paired, bus_at(s)) else {
                        return None;
                    };
                    let kk = super::whir_bus::claim_point_vars(bus.len(), 0);
                    let cap = ty.cap_shapes[s].num_vars;
                    // Review R-ROUTE2-SLOTS L1: an ABSENT slot's rank is 0 (the rank binding), so it
                    // reads unit 0's REAL claim row; that row feeds only the absent slot's own term,
                    // which no live step reads (the partition), so nothing consumes it.
                    let at = match local_steps {
                        Some(steps) => Felt(b.cap_read_at(steps.rho_table, rank[s]).addr()),
                        None => rank[s],
                    };
                    let row = b.mul(at, wc);
                    let ell = Felt(b.cap_read_at(table, row).addr());
                    let off = b.sub(lc, ell);
                    let start = b.add(row, off);
                    let read = |b: &mut LfmBuilder, i: usize| {
                        let ic = b.felt_const(FE::from(i as u64));
                        let idx = b.add(start, ic);
                        b.cap_read_at(table, idx).as_ext()
                    };
                    let interaction: Vec<Ext> = (0..kk).map(|i| read(b, i)).collect();
                    let claim_row: Vec<Ext> = (0..cap).map(|i| read(b, kk + i)).collect();
                    Some((interaction, claim_row))
                })
                .collect()
        }
    };
    // Test fault (review R-ROUTE2-TYPED M2): two same-kind tables' claim splits exchanged (by
    // slot, after the pairing: Rust's or the rank cells').
    let mut slot_splits = slot_splits;
    if claim_swap {
        let same = |a: usize, c: usize| {
            let (x, y) = (&ty.cap_shapes[ty.slot[a]], &ty.cap_shapes[ty.slot[c]]);
            x.num_vars == y.num_vars
                && x.num_columns == y.num_columns
                && x.bus.len() == y.bus.len()
                && slot_splits[ty.slot[a]].is_some()
                && slot_splits[ty.slot[c]].is_some()
        };
        let pair = (0..n).find_map(|a| (a + 1..n).find(|&c| same(a, c)).map(|c| (a, c)));
        match pair {
            Some((a, c)) => {
                eprintln!("R2FAULT phasec-slot-claimswap: tables {a} and {c} exchange claims");
                slot_splits.swap(ty.slot[a], ty.slot[c]);
            }
            None => eprintln!("R2FAULT phasec-slot-claimswap: no same-kind pair (vacuous)"),
        }
    }
    // D10 (CPU, the global pair over the canonical shape; in a local group its global-class
    // interactions, LOCALC M2): `θ·Σ_p δ_p·α^{p+1}` an interaction, in slot order. The local pair
    // reads the instance's local bus, which carries no `ts_base` (refused at emission otherwise).
    // Piece A.2a: by LIST position (an absent CPU slot's `θ` is its record's cell too).
    if ty.cpu.is_some_and(|c| c.len() != ns) {
        return Err(format!(
            "route 2 phase C (typed): {} CPU entries for {ns} slots",
            ty.cpu.map_or(0, <[_]>::len)
        ));
    }
    let mut cpu_extras: Vec<Option<Vec<Ext>>> = vec![None; ns];
    for s in 0..ns {
        if let Some(terms) = ty.cpu.and_then(|c| c[s].as_ref()) {
            let mut sum: Option<Vec<Ext>> = None;
            for (theta, delta) in terms {
                if local.is_some() && bus_at(s).is_none_or(|bus| bus.len() != delta.len()) {
                    return Err(format!(
                        "route 2 phase C (typed): D10 slot {s}: {} delta rows for its global pair",
                        delta.len()
                    ));
                }
                let e = emit_cpu_extras(b, delta, *theta, alpha_powers);
                sum = Some(match sum {
                    None => e,
                    Some(prev) => {
                        if prev.len() != e.len() {
                            return Err(format!(
                                "route 2 phase C (typed): D10 slot {s}: terms of {} and {} \
                                 interactions",
                                prev.len(),
                                e.len()
                            ));
                        }
                        prev.iter().zip(&e).map(|(&x, &y)| b.eadd(x, y)).collect()
                    }
                });
            }
            cpu_extras[s] = sum;
        }
    }
    // Piece A.2b: an absent slot's local split (zeros of its body's local-class lengths).
    let mut absent_local: Vec<Option<(Vec<Ext>, Vec<Ext>)>> = vec![None; ns];
    if let Some(l) = local.filter(|l| l.by_pos.is_none()) {
        for s in (0..ns).filter(|&s| inv[s].is_none() && ty.lmark[s]) {
            let bus = &ty.class_bus[s].1;
            if super::whir_bus::alpha_powers_read(bus) > l.alpha_powers.len() {
                return Err(format!(
                    "route 2 phase C (local): absent slot {s}'s local bus reads more alpha powers \
                     than the group's {}",
                    l.alpha_powers.len()
                ));
            }
            let kl = super::whir_bus::claim_point_vars(bus.len(), 0);
            absent_local[s] = Some((vec![zero; kl], vec![zero; ty.cap_shapes[s].num_vars]));
        }
    }
    let slots: Vec<PhaseCSlot<'_, '_>> = (0..ns)
        .map(|s| {
            let global = match (&slot_splits[s], bus_at(s)) {
                (Some((interaction, claim_row)), Some(bus)) => Some(TermPair {
                    interaction,
                    claim_row,
                    bus,
                    z,
                    alpha_powers,
                    extras: if local.is_some() {
                        cpu_extras[s].as_deref()
                    } else {
                        None
                    },
                }),
                _ => None,
            };
            let pairs = local.map(|l| {
                // Piece A.2b: a present slot's local pair is its table's; an ABSENT slot of a kind
                // with a local pair takes zero splits of its body's local class (its term is gated
                // by its zero presence and never read by a live step).
                let lp = match (l.by_pos, inv[s]) {
                    // D12.4: by position, present and absent alike (absent: zeros).
                    (Some(bp), _) => bp[s].as_ref().map(|lp| TermPair {
                        interaction: &lp.interaction,
                        claim_row: &lp.rows,
                        bus: &ty.class_bus[s].1,
                        z: l.z,
                        alpha_powers: l.alpha_powers,
                        extras: None,
                    }),
                    (None, Some(m)) => match (&local_splits[m], l.local[m]) {
                        (Some((interaction, claim_row)), Some((_, bus))) => Some(TermPair {
                            interaction,
                            claim_row,
                            bus,
                            z: l.z,
                            alpha_powers: l.alpha_powers,
                            extras: None,
                        }),
                        _ => None,
                    },
                    (None, None) => {
                        absent_local[s]
                            .as_ref()
                            .map(|(interaction, claim_row)| TermPair {
                                interaction,
                                claim_row,
                                bus: &ty.class_bus[s].1,
                                z: l.z,
                                alpha_powers: l.alpha_powers,
                                extras: None,
                            })
                    }
                };
                [global, lp]
            });
            let (interaction, claim_row): (&[Ext], &[Ext]) = match &slot_splits[s] {
                Some((i, r)) => (i, r),
                None => (&[], &[]),
            };
            // D10: the one global pair's extras (a local group's ride on its global TermPair).
            let extras = match &pairs {
                None => cpu_extras[s].clone(),
                Some(_) => None,
            };
            PhaseCSlot {
                shape: &ty.cap_shapes[s],
                lo: ty.lo[s],
                present: pos_presence[s],
                ord0: pos_ord0[s],
                height: &pos_heights[s],
                interaction,
                claim_row,
                pairs,
                extras,
            }
        })
        .collect();
    let slot_terms = emit_slot_terms_from_stream(b, ty.stream, &slots, nv, z, alpha_powers, ctx);
    // M4: every slot's preprocessed leg in data form, by LIST position (absent slots included:
    // gated by their zero presence), at the slot's data height on the phase-C point.
    if let Some(legs) = ty.legs {
        if legs.len() != ns {
            return Err(format!(
                "route 2 phase C (typed): {} preprocessed legs for {ns} slots",
                legs.len()
            ));
        }
        let zero_aux = b.felt_const(FE::zero());
        let present: Vec<bool> = (0..ns).map(|s| inv[s].is_some()).collect();
        let bump_at = leg_bump_at(legs, &present);
        for (s, leg) in legs.iter().enumerate() {
            let page_w = matches!(
                leg,
                SlotLeg::Fixed {
                    form: FixedLeg::PageW { .. } | FixedLeg::PageWPrepared { .. },
                    ..
                }
            );
            let aux = match (page_w, cells) {
                (true, Some(c)) => c.slots[ty.positions[s]].aux,
                (true, None) => return Err("route 2 M4: a PAGE_W leg without B1's cells".into()),
                (false, _) => zero_aux,
            };
            emit_slot_leg(
                b,
                leg,
                ty.stream,
                pos_presence[s],
                pos_ord0[s],
                &pos_heights[s],
                aux,
                ctx.r,
                leg_mutation(),
                bump_at == Some(s),
            )
            .map_err(|e| format!("slot {s}: {e}"))?;
        }
    }
    // Review R-ROUTE2-DESC-LEAF H2: the walk and its liveness are the prover's hinted cells,
    // bound by the partition below (the same cells drive the rank binding and the rebuilt sum).
    // The differential keeps the plan's walk (step `i` visits table `i`'s slot, live = its
    // presence): a per-block comparison against native.
    let (walk, live): (Vec<Felt>, Vec<Felt>) = match ty.walk {
        Some((walk, live)) => {
            if walk.len() != ns || live.len() != ns {
                return Err(format!(
                    "route 2 phase C (typed): {} walk and {} live cells for {ns} slots",
                    walk.len(),
                    live.len()
                ));
            }
            (walk.to_vec(), live.to_vec())
        }
        None => (
            // The plan's walk ([`slot_list_view`]): live = the visited position's presence.
            plan_order
                .iter()
                .map(|&s| b.felt_const(FE::from(s as u64)))
                .collect(),
            plan_order.iter().map(|&s| pos_presence[s]).collect(),
        ),
    };
    if ty.rank.is_some() != ty.walk.is_some() {
        return Err("route 2 phase C (typed): rank cells without walk cells".into());
    }
    // Review R-ROUTE2-DESC-LEAF M1: a routed group's routed presence (and slot word) tied to the
    // walk's steps; in a local group through the steps' global ranks (LOCALC M2).
    if ty.walk.is_some() {
        if ty.records.len() != ns {
            return Err(format!(
                "route 2 phase C (typed): {} records for {ns} slots",
                ty.records.len()
            ));
        }
        // The partition's slot list to record indices (by list position).
        let records = ty.records.to_vec();
        match local {
            None => emit_walk_tie(b, members, &walk, &live, &records, walk_tie_dropped())?,
            Some(_) => {
                // The same steps (walk, live, global ranks) the claim reads, the claimed sum and
                // the presence site use.
                let steps = local_steps.ok_or("route 2 phase C (local): no global ranks")?;
                emit_walk_tie_local_at(b, members, steps, &records, walk_tie_dropped())?;
            }
        }
    }
    // Item 3 (c), review R-ROUTE2-TYPED M2: the walk binds each visited slot's rank cell to its
    // step, `ρ_{walk[i]} = i` on a live step (the walk tiles the member-ordered stream, so step
    // `i` is member rank `i`); an absent slot's rank is zero. The claim pairing above reads it.
    if let Some(rank) = ty.rank {
        emit_rank_binding(b, rank, &walk, &live, &pos_presence, rank_assert_dropped());
    }
    let open: Vec<MemberOpenCells> = (0..ns)
        .map(|s| MemberOpenCells {
            present: pos_presence[s],
            ord0: pos_ord0[s],
            pieces: Vec::new(),
        })
        .collect();
    // A slot's width is its kind's body's (a member's own width equals it: checked above).
    let opening: Vec<OpeningSlot<'_>> = open
        .iter()
        .zip(ty.cap_shapes.iter().map(|c| c.num_columns))
        .collect();
    let count = emit_member_partition(
        b,
        &opening,
        &walk,
        &live,
        if partition_dropped() {
            EntryMutation::NoPartition
        } else {
            EntryMutation::Honest
        },
    );
    // D12.3b part 2: in a group that runs the local form the stride is the claimed sum's
    // ([`emit_group_stride`], muxed on `any_local` in the replacing mode).
    let stride = match local {
        Some(l) => emit_group_stride(b, lambda, l.any),
        None => {
            let l2 = b.emul(lambda, lambda);
            b.emul(l2, lambda)
        }
    };
    let rebuilt =
        emit_rebuilt_sum_member_rank_at(b, stride, &slot_terms, &walk, &live, RankMutation::Honest);
    let terms = ty.slot.iter().map(|&s| slot_terms[s]).collect();
    Ok((terms, rebuilt, count))
}

#[cfg(all(test, feature = "route2-160"))]
mod walk_cap_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::edsl::WrapHash;
    use crate::lfm::executor::execute;
    use crate::lfm::word::base_word;

    #[test]
    fn the_walk_tie_refuses_a_present_unit_past_the_w_steps() {
        use crate::block_whir::slot_plan::WALK_LIST;
        use crate::lfm::route2_routing::{RoutedMember, route_caps};

        let steps: usize = WALK_LIST.iter().map(|&(_, count)| count).sum();
        let units = route_caps('W').expect("W caps").units;
        assert_eq!((steps, units), (23, 28));

        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(units as u32);
        let records: Vec<_> = (0..steps).map(|i| i + 1).collect();
        let walk: Vec<_> = (0..steps)
            .map(|i| b.felt_const(FE::from(i as u64)))
            .collect();
        let live = vec![b.felt_const(FE::one()); steps];
        let members: Vec<_> = (0..units)
            .map(|i| RoutedMember {
                present: b.hint_felt(arena, i as u32),
                slot: b.felt_const(FE::from(records.get(i).copied().unwrap_or(0) as u64)),
                chunks: Vec::new(),
                leaf_at: Vec::new(),
                draw_at: Vec::new(),
            })
            .collect();
        emit_walk_tie(&mut b, &members, &walk, &live, &records, false).expect("W walk tie");
        let program = compile(b.finish());
        let mut presence = vec![base_word(FE::zero()); units];
        presence[..steps].fill(base_word(FE::one()));
        assert!(execute(&program, &[presence.clone()]).is_ok());

        presence[steps] = base_word(FE::one());
        assert!(execute(&program, &[presence]).is_err());
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
    use multilinear::sumcheck::{RoundProof, verify_rounds};

    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::edsl::WrapHash;
    use crate::lfm::executor::execute;
    use crate::lfm::mask;
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_ext};
    use crate::tables::types::{FEE, GoldilocksExtension};

    /// Review R-ROUTE2-WALK (the partition's checks carry the walk's binding): on the hinted-cells
    /// fixture, each of the four checks dropped alone lets a WRONG walk execute, and the honest
    /// program refuses it: non-boolean liveness (slot 1 never visited: one step of weight 5/4
    /// covers slots 3 and 1's widths), a non-prefix liveness (the member ranks shift by one),
    /// a live step on an absent slot (slot 4 instead of slot 2), the final count dropped (the walk
    /// stops at 9 of 10). The rank binding runs on the same cells, each wrong walk with ranks
    /// consistent with it.
    #[test]
    fn each_partition_check_alone_refuses_a_wrong_walk() {
        use crate::lfm::route2_open::{EntryMutation, MemberOpenCells, emit_member_partition};
        let widths = [3usize, 1, 2, 4, 2];
        let presence = [1u64, 1, 1, 1, 0];
        let ord0 = [2u64, 9, 0, 5, 0];
        let n = widths.len();
        let build = |mutation: EntryMutation| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena((5 * n) as u32);
            let hint = |b: &mut LfmBuilder, k: usize, s: usize| b.hint_felt(a, (k * n + s) as u32);
            let cells: Vec<MemberOpenCells> = (0..n)
                .map(|s| MemberOpenCells {
                    present: hint(&mut b, 0, s),
                    ord0: hint(&mut b, 1, s),
                    pieces: Vec::new(),
                })
                .collect();
            let walk_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 2, s)).collect();
            let live_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 3, s)).collect();
            let rank_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 4, s)).collect();
            let slots: Vec<_> = cells.iter().zip(widths).collect();
            let count = emit_member_partition(&mut b, &slots, &walk_c, &live_c, mutation);
            let ten = b.felt_const(FE::from(10u64));
            b.assert_eq(count, ten);
            let presence_c: Vec<Felt> = cells.iter().map(|c| c.present).collect();
            emit_rank_binding(&mut b, &rank_c, &walk_c, &live_c, &presence_c, false);
            compile(b.finish())
        };
        let honest = build(EntryMutation::Honest);
        let run = |p: &LfmProgram, walk: &[u64], live: &[FE], rank: &[u64]| -> bool {
            let words = presence
                .iter()
                .chain(&ord0)
                .chain(walk)
                .map(|&x| FE::from(x))
                .chain(live.iter().copied())
                .chain(rank.iter().map(|&x| FE::from(x)))
                .map(base_word)
                .collect();
            execute(p, &[words]).is_ok()
        };
        let l = |v: &[u64]| -> Vec<FE> { v.iter().map(|&x| FE::from(x)).collect() };
        assert!(
            run(
                &honest,
                &[2, 0, 3, 1, 4],
                &l(&[1, 1, 1, 1, 0]),
                &[1, 3, 0, 2, 0]
            ),
            "the honest walk"
        );
        let five_quarters = FE::from(5u64) * FE::from(4u64).inv().expect("4 is invertible");
        let cases: [(EntryMutation, [u64; 5], Vec<FE>, [u64; 5]); 4] = [
            (
                EntryMutation::NoLiveBool,
                [2, 0, 3, 1, 4],
                vec![FE::one(), FE::one(), five_quarters, FE::zero(), FE::zero()],
                [1, 3, 0, 2, 0],
            ),
            (
                EntryMutation::NoMonotone,
                [2, 0, 4, 3, 1],
                l(&[1, 1, 0, 1, 1]),
                [1, 4, 0, 3, 0],
            ),
            (
                EntryMutation::NoPresentOnLive,
                [4, 0, 3, 1, 2],
                l(&[1, 1, 1, 1, 0]),
                [1, 3, 0, 2, 0],
            ),
            (
                EntryMutation::NoFinalCount,
                [2, 0, 3, 1, 4],
                l(&[1, 1, 1, 0, 0]),
                [1, 3, 0, 2, 0],
            ),
        ];
        for (m, walk, live, rank) in cases {
            assert!(
                !run(&honest, &walk, &live, &rank),
                "{m:?}: the honest program refuses the wrong walk"
            );
            assert!(
                run(&build(m), &walk, &live, &rank),
                "{m:?}: the wrong walk executes without the check"
            );
        }
    }

    /// Review R-ROUTE2-WALK B: the walk tie when the walk has more steps than the routed units
    /// (the tuple program: S slots, U_cap < S). Five slots, three units: three present slots
    /// execute (steps 3 and 4 dead); four present slots put a live step past the units: refused,
    /// and executed with the dead-step assert dropped (the tie alone reads units 0..2 only).
    #[test]
    fn the_walk_tie_refuses_a_live_step_past_the_unit_cap() {
        use crate::lfm::route2_open::{EntryMutation, MemberOpenCells, emit_member_partition};
        use crate::lfm::route2_routing::RoutedMember;
        let widths = [3usize, 1, 2, 4, 2];
        let records = [10usize, 11, 12, 13, 14];
        let n = widths.len();
        let build = || {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena((4 * n + 6) as u32);
            let hint = |b: &mut LfmBuilder, i: usize| b.hint_felt(a, i as u32);
            let cells: Vec<MemberOpenCells> = (0..n)
                .map(|s| MemberOpenCells {
                    present: hint(&mut b, s),
                    ord0: hint(&mut b, n + s),
                    pieces: Vec::new(),
                })
                .collect();
            let walk_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 2 * n + s)).collect();
            let live_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 3 * n + s)).collect();
            let units: Vec<RoutedMember> = (0..3)
                .map(|i| RoutedMember {
                    present: hint(&mut b, 4 * n + i),
                    slot: hint(&mut b, 4 * n + 3 + i),
                    chunks: Vec::new(),
                    leaf_at: Vec::new(),
                    draw_at: Vec::new(),
                })
                .collect();
            let slots: Vec<_> = cells.iter().zip(widths).collect();
            let _ = emit_member_partition(&mut b, &slots, &walk_c, &live_c, EntryMutation::Honest);
            emit_walk_tie(&mut b, &units, &walk_c, &live_c, &records, false).expect("dims");
            compile(b.finish())
        };
        let tied = build();
        tie_cap::set(true);
        let untied = build();
        tie_cap::set(false);
        let run = |p: &LfmProgram, cols: &[&[u64]]| -> bool {
            let words = cols
                .iter()
                .flat_map(|c| c.iter())
                .map(|&x| base_word(FE::from(x)))
                .collect();
            execute(p, &[words]).is_ok()
        };
        // Three present slots (2, 0, 3 at 0, 2, 5): steps 3 and 4 dead.
        let three: [&[u64]; 6] = [
            &[1, 0, 1, 1, 0],
            &[2, 0, 0, 5, 0],
            &[2, 0, 3, 1, 4],
            &[1, 1, 1, 0, 0],
            &[1, 1, 1],
            &[12, 10, 13],
        ];
        assert!(run(&tied, &three), "three present slots, three units");
        // Four present slots, three units: step 3 is live past the units.
        let four: [&[u64]; 6] = [
            &[1, 1, 1, 1, 0],
            &[2, 9, 0, 5, 0],
            &[2, 0, 3, 1, 4],
            &[1, 1, 1, 1, 0],
            &[1, 1, 1],
            &[12, 10, 13],
        ];
        assert!(!run(&tied, &four), "a live step past the unit cap");
        assert!(
            run(&untied, &four),
            "its twin without the dead-step assert executes"
        );
    }

    /// Review R-ROUTE2-DESC-LEAF M1 (the walk tie) on hinted cells: five partition slots (slot order
    /// permuted against member order, slot 4 absent, records 10..14) and six routed units (unit 4
    /// on the dead step, unit 5 past the steps: no table). The honest data executes; a table-less
    /// unit marked present is refused (and executes with the tie dropped: the tie alone refuses
    /// it); a dead step's unit marked present, a live step's unit marked absent and a moved slot
    /// word are refused (the moved slot word executes with the tie dropped).
    #[test]
    fn the_walk_tie_binds_every_routed_unit_on_hinted_cells() {
        use crate::lfm::route2_open::{EntryMutation, MemberOpenCells, emit_member_partition};
        use crate::lfm::route2_routing::RoutedMember;
        let widths = [3usize, 1, 2, 4, 2];
        let presence = [1u64, 1, 1, 1, 0];
        let ord0 = [2u64, 9, 0, 5, 0];
        let walk = [2u64, 0, 3, 1, 4];
        let live = [1u64, 1, 1, 1, 0];
        let records = [10usize, 11, 12, 13, 14];
        // Unit i on step i: present = live, slot = records[walk[i]]; units 4 and 5 absent.
        let unit_present = [1u64, 1, 1, 1, 0, 0];
        let unit_slot = [12u64, 10, 13, 11, 0, 0];
        let n = widths.len();
        let build = |dropped: bool| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(7 * 6);
            let hint =
                |b: &mut LfmBuilder, col: usize, i: usize| b.hint_felt(a, (6 * col + i) as u32);
            let cells: Vec<MemberOpenCells> = (0..n)
                .map(|s| MemberOpenCells {
                    present: hint(&mut b, 0, s),
                    ord0: hint(&mut b, 1, s),
                    pieces: Vec::new(),
                })
                .collect();
            let walk_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 2, s)).collect();
            let live_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 3, s)).collect();
            let units: Vec<RoutedMember> = (0..6)
                .map(|i| RoutedMember {
                    present: hint(&mut b, 4, i),
                    slot: hint(&mut b, 5, i),
                    chunks: Vec::new(),
                    leaf_at: Vec::new(),
                    draw_at: Vec::new(),
                })
                .collect();
            let slots: Vec<_> = cells.iter().zip(widths).collect();
            let _ = emit_member_partition(&mut b, &slots, &walk_c, &live_c, EntryMutation::Honest);
            emit_walk_tie(&mut b, &units, &walk_c, &live_c, &records, dropped).expect("dims");
            compile(b.finish())
        };
        let (tied, untied) = (build(false), build(true));
        let pad = |c: &[u64]| -> Vec<u64> {
            let mut v = c.to_vec();
            v.resize(6, 0);
            v
        };
        let run = |p: &LfmProgram, up: &[u64], us: &[u64]| -> bool {
            let cols = [
                pad(&presence),
                pad(&ord0),
                pad(&walk),
                pad(&live),
                up.to_vec(),
                us.to_vec(),
                vec![0; 6],
            ];
            let words = cols
                .iter()
                .flatten()
                .map(|&x| base_word(FE::from(x)))
                .collect();
            execute(p, &[words]).is_ok()
        };
        assert!(run(&tied, &unit_present, &unit_slot), "the honest data");
        let mut tableless = unit_present;
        tableless[5] = 1;
        assert!(
            !run(&tied, &tableless, &unit_slot),
            "a table-less unit marked present"
        );
        assert!(
            run(&untied, &tableless, &unit_slot),
            "its twin without the tie executes"
        );
        let mut dead = unit_present;
        dead[4] = 1;
        assert!(
            !run(&tied, &dead, &unit_slot),
            "a dead step's unit marked present"
        );
        let mut gone = unit_present;
        gone[2] = 0;
        assert!(
            !run(&tied, &gone, &unit_slot),
            "a live step's unit marked absent"
        );
        let mut moved = unit_slot;
        moved[1] += 1;
        assert!(!run(&tied, &unit_present, &moved), "a moved slot word");
        assert!(
            run(&untied, &unit_present, &moved),
            "its twin without the tie executes"
        );
    }

    /// ★ LOCALC M2 (the walk tie of a LOCAL group) on hinted cells: six partition slots (slot
    /// order permuted against member order; slots 1 and 4 local-only, slot 5 absent; records
    /// 20..25) and five routed units (the global-class tables in walk order: slots 2, 0, 3).
    /// The honest data executes. Refused, each executing with the tie dropped: a fourth unit
    /// marked present (no global step left for it), a moved slot word, two units exchanged (walk
    /// order), a unit pointing at a local-only table's record. Refused: a live global step's unit
    /// marked absent.
    #[test]
    fn the_local_walk_tie_binds_the_global_units_on_hinted_cells() {
        use crate::lfm::route2_open::{EntryMutation, MemberOpenCells, emit_member_partition};
        use crate::lfm::route2_routing::RoutedMember;
        let widths = [3usize, 1, 2, 4, 2, 1];
        let presence = [1u64, 1, 1, 1, 1, 0];
        let walk = [2u64, 1, 0, 4, 3, 5];
        let live = [1u64, 1, 1, 1, 1, 0];
        // The walk tiles the stream: each visited slot's first column.
        let ord0 = [3u64, 2, 0, 8, 6, 0];
        let global = [true, false, true, true, false, true];
        let records = [20usize, 21, 22, 23, 24, 25];
        let unit_present = [1u64, 1, 1, 0, 0, 0];
        let unit_slot = [22u64, 20, 23, 0, 0, 0];
        let (n, units) = (widths.len(), 5usize);
        let build = |dropped: bool| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(6 * 6);
            let hint =
                |b: &mut LfmBuilder, col: usize, i: usize| b.hint_felt(a, (6 * col + i) as u32);
            let cells: Vec<MemberOpenCells> = (0..n)
                .map(|s| MemberOpenCells {
                    present: hint(&mut b, 0, s),
                    ord0: hint(&mut b, 1, s),
                    pieces: Vec::new(),
                })
                .collect();
            let walk_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 2, s)).collect();
            let live_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 3, s)).collect();
            let members: Vec<RoutedMember> = (0..units)
                .map(|i| RoutedMember {
                    present: hint(&mut b, 4, i),
                    slot: hint(&mut b, 5, i),
                    chunks: Vec::new(),
                    leaf_at: Vec::new(),
                    draw_at: Vec::new(),
                })
                .collect();
            let slots: Vec<_> = cells.iter().zip(widths).collect();
            let _ = emit_member_partition(&mut b, &slots, &walk_c, &live_c, EntryMutation::Honest);
            emit_walk_tie_local(
                &mut b, &members, &walk_c, &live_c, &records, &global, dropped,
            )
            .expect("dims");
            compile(b.finish())
        };
        let (tied, untied) = (build(false), build(true));
        let run = |p: &LfmProgram, up: &[u64], us: &[u64]| -> bool {
            let cols = [
                presence.to_vec(),
                ord0.to_vec(),
                walk.to_vec(),
                live.to_vec(),
                up.to_vec(),
                us.to_vec(),
            ];
            let words = cols
                .iter()
                .flatten()
                .map(|&x| base_word(FE::from(x)))
                .collect();
            execute(p, &[words]).is_ok()
        };
        assert!(run(&tied, &unit_present, &unit_slot), "the honest data");
        let refused_untied_executes = |up: &[u64], us: &[u64], what: &str| {
            assert!(!run(&tied, up, us), "{what}: refused");
            assert!(
                run(&untied, up, us),
                "{what}: its twin without the tie executes"
            );
        };
        let mut extra = unit_present;
        extra[3] = 1;
        refused_untied_executes(&extra, &unit_slot, "a fourth unit present");
        let mut moved = unit_slot;
        moved[1] += 1;
        refused_untied_executes(&unit_present, &moved, "a moved slot word");
        let mut swapped = unit_slot;
        swapped.swap(0, 1);
        refused_untied_executes(&unit_present, &swapped, "two units exchanged");
        let mut local_only = unit_slot;
        local_only[1] = 21;
        refused_untied_executes(&unit_present, &local_only, "a local-only table's record");
        let mut gone = unit_present;
        gone[2] = 0;
        assert!(
            !run(&tied, &gone, &unit_slot),
            "a live global step's unit marked absent"
        );
    }

    /// Review R-ROUTE2-LOCALTIE L1: each of the local tie's three asserts alone is load-bearing,
    /// and the edge counts. On the six-slot fixture (three global steps, five units): without the
    /// PRESENCE assert, units present `[1, 1, 0, 1, 0]` (count kept, unit 2's live global step's
    /// unit absent) executes; without the SLOT assert a moved slot word executes; without the
    /// COUNT a fourth unit present executes; the honest tie refuses all three. G = U (three units),
    /// G > U (two units: the pad entry is absent), G = 0 (every live step local-only) and a last
    /// live step that is local-only.
    #[test]
    fn each_local_tie_assert_is_load_bearing_and_the_edge_counts() {
        use crate::lfm::route2_open::{EntryMutation, MemberOpenCells, emit_member_partition};
        use crate::lfm::route2_routing::RoutedMember;
        // Fixture: (widths, presence, walk, live, ord0, global marks, records).
        struct Fx {
            widths: Vec<usize>,
            presence: Vec<u64>,
            walk: Vec<u64>,
            live: Vec<u64>,
            ord0: Vec<u64>,
            global: Vec<bool>,
            records: Vec<usize>,
        }
        let six = Fx {
            widths: vec![3, 1, 2, 4, 2, 1],
            presence: vec![1, 1, 1, 1, 1, 0],
            walk: vec![2, 1, 0, 4, 3, 5],
            live: vec![1, 1, 1, 1, 1, 0],
            ord0: vec![3, 2, 0, 8, 6, 0],
            global: vec![true, false, true, true, false, true],
            records: vec![20, 21, 22, 23, 24, 25],
        };
        let run = |fx: &Fx, units: usize, mutant: PairingMutant, up: &[u64], us: &[u64]| -> bool {
            let n = fx.widths.len();
            PAIRING_MUTANT.with(|c| c.set(mutant));
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena((4 * n + 2 * units) as u32);
            let cells: Vec<MemberOpenCells> = (0..n)
                .map(|s| MemberOpenCells {
                    present: b.hint_felt(a, s as u32),
                    ord0: b.hint_felt(a, (n + s) as u32),
                    pieces: Vec::new(),
                })
                .collect();
            let walk_c: Vec<Felt> = (0..n).map(|s| b.hint_felt(a, (2 * n + s) as u32)).collect();
            let live_c: Vec<Felt> = (0..n).map(|s| b.hint_felt(a, (3 * n + s) as u32)).collect();
            let members: Vec<RoutedMember> = (0..units)
                .map(|i| RoutedMember {
                    present: b.hint_felt(a, (4 * n + i) as u32),
                    slot: b.hint_felt(a, (4 * n + units + i) as u32),
                    chunks: Vec::new(),
                    leaf_at: Vec::new(),
                    draw_at: Vec::new(),
                })
                .collect();
            let slots: Vec<_> = cells.iter().zip(fx.widths.iter().copied()).collect();
            let _ = emit_member_partition(&mut b, &slots, &walk_c, &live_c, EntryMutation::Honest);
            emit_walk_tie_local(
                &mut b,
                &members,
                &walk_c,
                &live_c,
                &fx.records,
                &fx.global,
                false,
            )
            .expect("dims");
            PAIRING_MUTANT.with(|c| c.set(PairingMutant::Honest));
            let p = compile(b.finish());
            let words = [
                fx.presence.clone(),
                fx.ord0.clone(),
                fx.walk.clone(),
                fx.live.clone(),
                up.to_vec(),
                us.to_vec(),
            ]
            .concat()
            .into_iter()
            .map(|x| base_word(FE::from(x)))
            .collect();
            execute(&p, &[words]).is_ok()
        };
        let h = PairingMutant::Honest;
        let (up, us) = ([1u64, 1, 1, 0, 0], [22u64, 20, 23, 0, 0]);
        assert!(run(&six, 5, h, &up, &us), "the honest data");
        let swapped = [1u64, 1, 0, 1, 0];
        assert!(
            !run(&six, 5, h, &swapped, &us),
            "present [1,1,0,1,0]: refused"
        );
        assert!(
            run(&six, 5, PairingMutant::TieNoPresence, &swapped, &us),
            "present [1,1,0,1,0] executes without the presence assert (count kept)"
        );
        let mut moved = us;
        moved[2] += 1;
        assert!(!run(&six, 5, h, &up, &moved), "a moved slot word: refused");
        assert!(
            run(&six, 5, PairingMutant::TieNoSlot, &up, &moved),
            "a moved slot word executes without the slot assert"
        );
        let extra = [1u64, 1, 1, 1, 0];
        assert!(
            !run(&six, 5, h, &extra, &us),
            "a fourth unit present: refused"
        );
        assert!(
            run(&six, 5, PairingMutant::TieNoCount, &extra, &us),
            "a fourth unit present executes without the count"
        );
        // G = U: three units, all present.
        assert!(run(&six, 3, h, &up[..3], &us[..3]), "G = U executes");
        // G > U: two units for three global steps (the third step reads the absent pad entry).
        assert!(
            !run(&six, 2, h, &up[..2], &us[..2]),
            "G > U: refused (the pad entry is absent)"
        );
        // G = 0: every live step local-only; no unit present.
        let none = Fx {
            global: vec![false; 6],
            ..six
        };
        assert!(
            run(&none, 2, h, &[0, 0], &[0, 0]),
            "G = 0, no unit present: executes"
        );
        assert!(
            !run(&none, 2, h, &[1, 0], &[0, 0]),
            "G = 0, a unit present: refused"
        );
        // A last live step that is local-only: steps visit slots 2, 0, 4, 3, 1 (live), 5 (dead);
        // slot 1 is local-only and is visited last; ord0 tiles that walk.
        let last_local = Fx {
            widths: vec![3, 1, 2, 4, 2, 1],
            presence: vec![1, 1, 1, 1, 1, 0],
            walk: vec![2, 0, 4, 3, 1, 5],
            live: vec![1, 1, 1, 1, 1, 0],
            ord0: vec![2, 11, 0, 7, 5, 0],
            global: vec![true, false, true, true, false, true],
            records: vec![20, 21, 22, 23, 24, 25],
        };
        let (lu, ls) = ([1u64, 1, 1, 0, 0], [22u64, 20, 23, 0, 0]);
        assert!(
            run(&last_local, 5, h, &lu, &ls),
            "a last live step that is local-only: executes"
        );
        assert!(
            !run(&last_local, 5, h, &[1, 1, 1, 1, 0], &ls),
            "a unit for the last (local-only) step: refused"
        );
    }

    /// Review R-ROUTE2-LOCALTIE M1: the three pairing sites read the routed member at the STEP's
    /// global rank, on a fixture where an ABSENT global slot precedes present ones (slot 1 global
    /// and absent; slots 3, 4 global and present; slot 2 local-only). Steps visit slots 0, 3, 2, 4
    /// (live), 1, 5 (dead): ranks 0, 1, -, 2. A rank counted over slot POSITIONS (Rust's
    /// table-to-member map over the tuple's slots, absent ones included) gives 0, 2, -, 3: under it
    /// the presence site refuses the honest data, the claimed sum executes to another value and
    /// the claim table's row index moves. Honest: the presence site executes, the claimed sum is
    /// the native formula over the tables in walk order, each slot's row index is its step's rank.
    #[test]
    fn the_local_pairing_sites_read_the_global_rank_of_the_step() {
        use crate::lfm::route2_routing::RoutedMember;
        use crate::tables::types::FEE;
        let global = [true, true, false, true, true, false];
        let walk = [0u64, 3, 2, 4, 1, 5];
        let live = [1u64, 1, 1, 1, 0, 0];
        // Per POSITION (review R-ROUTE2-LOCALRANK M1): its B1 presence (slots 1 and 5 absent).
        let step_presence = [1u64, 0, 1, 1, 1, 0];
        // Each slot's rank cell (the step that visits it), 0 for an absent slot.
        let rank = [0u64, 0, 2, 1, 3, 0];
        let units = 4usize;
        let unit_present = [1u64, 1, 1, 0];
        let fee = |k: u64| FEE::new([FE::from(k), FE::from(2 * k + 1), FE::from(k + 5)]);
        let (pv, qv): (Vec<FEE>, Vec<FEE>) = (0..units as u64)
            .map(|k| (fee(10 + k), fee(40 + k)))
            .unzip();
        let local_pair = |i: usize| (i == 2).then(|| (fee(90), fee(91)));
        let lambda = fee(7);
        let honest_rho = [0u64, 1, 2, 2, 3, 3];
        let position_rho: Vec<u64> = walk
            .iter()
            .map(|&s| global[..s as usize].iter().filter(|&&g| g).count() as u64)
            .collect();
        assert_eq!(
            &position_rho[..4],
            &[0, 2, 2, 3],
            "the position rank differs"
        );
        // site: 0 = presence, 1 = claimed sum, 2 = row index of slot 4. `forced`: the rank cells
        // replaced by the position rank (the Rust pairing).
        let build = |site: usize, forced: bool| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(64);
            let mut at = 0u32;
            let mut felt = |b: &mut LfmBuilder| {
                at += 1;
                b.hint_felt(a, at - 1)
            };
            let walk_c: Vec<Felt> = (0..6).map(|_| felt(&mut b)).collect();
            let live_c: Vec<Felt> = (0..6).map(|_| felt(&mut b)).collect();
            let pres_c: Vec<Felt> = (0..6).map(|_| felt(&mut b)).collect();
            let rank_c: Vec<Felt> = (0..6).map(|_| felt(&mut b)).collect();
            let members: Vec<RoutedMember> = (0..units)
                .map(|_| RoutedMember {
                    present: felt(&mut b),
                    slot: felt(&mut b),
                    chunks: Vec::new(),
                    leaf_at: Vec::new(),
                    draw_at: Vec::new(),
                })
                .collect();
            let lam = b.hint_word(a, 40).as_ext();
            let claims: Vec<(Ext, Ext)> = (0..units)
                .map(|k| {
                    (
                        b.hint_word(a, 41 + 2 * k as u32).as_ext(),
                        b.hint_word(a, 42 + 2 * k as u32).as_ext(),
                    )
                })
                .collect();
            let locals: Vec<Option<(Ext, Ext)>> = (0..6)
                .map(|i| {
                    (i == 2).then(|| (b.hint_word(a, 50).as_ext(), b.hint_word(a, 51).as_ext()))
                })
                .collect();
            let mut steps = emit_local_steps(&mut b, &members, &claims, &walk_c, &live_c, &global)
                .expect("steps");
            if forced {
                steps.rho = position_rho
                    .iter()
                    .map(|&r| b.felt_const(FE::from(r)))
                    .collect();
                let cells: Vec<super::super::builder::Cell> =
                    steps.rho.iter().map(Felt::as_cell).collect();
                steps.rho_table = b.cap_table(&cells);
            }
            let pos = emit_local_positions(&mut b, &pres_c, &locals).expect("positions");
            match site {
                0 => emit_local_presence(&mut b, &steps, &pos),
                1 => {
                    let sum = emit_local_claimed_sum(&mut b, lam, &steps, &pos);
                    b.public(sum.as_cell());
                }
                _ => {
                    let row = Felt(b.cap_read_at(steps.rho_table, rank_c[4]).addr());
                    b.public(row.as_cell());
                }
            }
            compile(b.finish())
        };
        let mut words: Vec<_> = walk
            .iter()
            .chain(&live)
            .chain(&step_presence)
            .chain(&rank)
            .map(|&x| base_word(FE::from(x)))
            .collect();
        for k in 0..units {
            words.push(base_word(FE::from(unit_present[k])));
            words.push(base_word(FE::from([0u64, 3, 4, 0][k])));
        }
        words.resize(40, base_word(FE::zero()));
        words.push(ext_word(&lambda));
        for k in 0..units {
            words.push(ext_word(&pv[k]));
            words.push(ext_word(&qv[k]));
        }
        words.resize(50, base_word(FE::zero()));
        let (lp, lq) = local_pair(2).expect("a local pair");
        words.push(ext_word(&lp));
        words.push(ext_word(&lq));
        words.resize(64, base_word(FE::zero()));
        let out = |p: &LfmProgram| -> Option<Vec<FEE>> {
            execute(p, &[words.clone()]).ok().map(|o| {
                o.public_words
                    .iter()
                    .map(|(_, w)| {
                        crate::lfm::word::word_as_ext(w).unwrap_or_else(|| {
                            FEE::new([
                                crate::lfm::word::word_as_base(w).expect("base"),
                                FE::zero(),
                                FE::zero(),
                            ])
                        })
                    })
                    .collect()
            })
        };
        // The presence site.
        assert!(
            out(&build(0, false)).is_some(),
            "presence: the honest data executes"
        );
        assert!(
            out(&build(0, true)).is_none(),
            "presence: the position rank refuses the honest data"
        );
        // The claimed sum: Σ_i λ^{5i}·presence_i·(e_i·(λ p[ρ_i] + λ² q[ρ_i]) + λ³ pL + λ⁴ qL).
        let l2 = lambda * lambda;
        let l3 = l2 * lambda;
        let l4 = l3 * lambda;
        let l5 = l4 * lambda;
        let mut want = FEE::zero();
        let mut w = FEE::one();
        for i in 0..6 {
            let e = live[i] == 1 && global[walk[i] as usize];
            let r = honest_rho[i] as usize;
            let mut inner = FEE::zero();
            if e {
                inner += lambda * pv[r] + l2 * qv[r];
            }
            if let Some((p, q)) = local_pair(walk[i] as usize) {
                inner += l3 * p + l4 * q;
            }
            if live[i] == 1 {
                want += w * inner;
            }
            w *= l5;
        }
        assert_eq!(
            out(&build(1, false)),
            Some(vec![want]),
            "claimed sum: native"
        );
        let forced = out(&build(1, true)).expect("executes");
        assert_ne!(
            forced,
            vec![want],
            "claimed sum: the position rank, another value"
        );
        // The claim table's row index of slot 4 (visited by step 3: rank 2).
        assert_eq!(
            out(&build(2, false)),
            Some(vec![FEE::from(2u64)]),
            "slot 4 reads row 2 (its step's rank)"
        );
        assert_eq!(
            out(&build(2, true)),
            Some(vec![FEE::from(3u64)]),
            "the position rank reads row 3 (an absent unit)"
        );
    }

    /// ★ D12.3b part 2 (section 9 D12's stride correction): the local form's claimed sum with the
    /// stride MUXED on a hinted `any_local` cell is the NATIVE claimed sum in both branches, and the
    /// wrong stride is refused. Positions: 0, 2, 4 global; 1 global ABSENT (before present ones); 3
    /// local-only (LOCAL_BYTES-like). Walk (member order unlike slot order): 2, 0, [3,] 4 live, the
    /// rest dead (a dead step points at a present slot). Units: 3 routed + 1 absent past the cap.
    /// (a) any_local 0: position 3 absent (its zero pair), the program asserts the sum equal to the
    /// native `Σ_t λ^{3t}·(λ p_t + λ² q_t)` over the present tables: executes; the stride-five
    /// mutant (any forced one) is refused. (b) any_local 1: position 3 present with its local pair,
    /// the native `Σ_t λ^{5t}·inner_t`: executes; the stride-three mutant (any forced zero) is
    /// refused. Both mutants are non-vacuous: the value they compute differs from native.
    #[test]
    fn the_group_stride_is_muxed_on_any_local() {
        use crate::lfm::route2_routing::RoutedMember;
        use crate::tables::types::FEE;
        let global = [true, true, true, false, true];
        let units = 4usize;
        let unit_present = [1u64, 1, 1, 0];
        let unit_slot = [0u64, 3, 4, 0];
        let fee = |k: u64| FEE::new([FE::from(k), FE::from(3 * k + 1), FE::from(k + 11)]);
        let (pv, qv): (Vec<FEE>, Vec<FEE>) = (0..units as u64)
            .map(|k| (fee(20 + k), fee(60 + k)))
            .unzip();
        let (lp, lq) = (fee(97), fee(98));
        let lambda = fee(5);
        // (walk, live, presence by position, local pair present at position 3)
        let case = |any: bool| -> (Vec<u64>, Vec<u64>, Vec<u64>) {
            if any {
                (
                    vec![2, 0, 3, 4, 2],
                    vec![1, 1, 1, 1, 0],
                    vec![1, 0, 1, 1, 1],
                )
            } else {
                (
                    vec![2, 0, 4, 2, 1],
                    vec![1, 1, 1, 0, 0],
                    vec![1, 0, 1, 0, 1],
                )
            }
        };
        let native = |any: bool| -> FEE {
            let (walk, live, _) = case(any);
            let l2 = lambda * lambda;
            let l3 = l2 * lambda;
            let l4 = l3 * lambda;
            let stride = if any { l4 * lambda } else { l3 };
            let mut want = FEE::zero();
            let mut w = FEE::one();
            let mut rho = 0usize;
            for i in 0..walk.len() {
                if live[i] == 0 {
                    continue;
                }
                let s = walk[i] as usize;
                let inner = if global[s] {
                    rho += 1;
                    lambda * pv[rho - 1] + l2 * qv[rho - 1]
                } else {
                    l3 * lp + l4 * lq
                };
                want += w * inner;
                w *= stride;
            }
            want
        };
        assert_ne!(native(false), FEE::zero());
        // `forced`: the any cell replaced by the other constant (the card's phasec-stride arms).
        let build = |any: bool, forced: bool| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(64);
            let mut at = 0u32;
            let mut felt = |b: &mut LfmBuilder| {
                at += 1;
                b.hint_felt(a, at - 1)
            };
            let walk_c: Vec<Felt> = (0..5).map(|_| felt(&mut b)).collect();
            let live_c: Vec<Felt> = (0..5).map(|_| felt(&mut b)).collect();
            let pres_c: Vec<Felt> = (0..5).map(|_| felt(&mut b)).collect();
            let any_c = felt(&mut b);
            let members: Vec<RoutedMember> = (0..units)
                .map(|_| RoutedMember {
                    present: felt(&mut b),
                    slot: felt(&mut b),
                    chunks: Vec::new(),
                    leaf_at: Vec::new(),
                    draw_at: Vec::new(),
                })
                .collect();
            let lam = b.hint_word(a, 40).as_ext();
            let claims: Vec<(Ext, Ext)> = (0..units)
                .map(|k| {
                    (
                        b.hint_word(a, 41 + 2 * k as u32).as_ext(),
                        b.hint_word(a, 42 + 2 * k as u32).as_ext(),
                    )
                })
                .collect();
            let locals: Vec<Option<(Ext, Ext)>> = (0..5)
                .map(|i| {
                    (i == 3).then(|| (b.hint_word(a, 50).as_ext(), b.hint_word(a, 51).as_ext()))
                })
                .collect();
            let want = b.hint_word(a, 52).as_ext();
            let steps = emit_local_steps(&mut b, &members, &claims, &walk_c, &live_c, &global)
                .expect("steps");
            let pos = emit_local_positions(&mut b, &pres_c, &locals).expect("positions");
            emit_local_presence(&mut b, &steps, &pos);
            let any_cell = if forced {
                b.felt_const(FE::from(u64::from(!any)))
            } else {
                any_c
            };
            let stride = emit_group_stride(&mut b, lam, Some(any_cell));
            let sum = emit_local_claimed_sum_at(&mut b, lam, stride, &steps, &pos);
            b.public(sum.as_cell());
            b.assert_eq_ext(sum, want);
            compile(b.finish())
        };
        let words = |any: bool, want: FEE| -> Vec<LfmWord> {
            let (walk, live, pres) = case(any);
            let mut w: Vec<LfmWord> = walk
                .iter()
                .chain(&live)
                .chain(&pres)
                .map(|&x| base_word(FE::from(x)))
                .collect();
            w.push(base_word(FE::from(u64::from(any))));
            for k in 0..units {
                w.push(base_word(FE::from(unit_present[k])));
                w.push(base_word(FE::from(unit_slot[k])));
            }
            w.resize(40, base_word(FE::zero()));
            w.push(ext_word(&lambda));
            for k in 0..units {
                w.push(ext_word(&pv[k]));
                w.push(ext_word(&qv[k]));
            }
            w.resize(50, base_word(FE::zero()));
            // An absent local position holds the zero pair (the leaf's form).
            let (p, q) = if any {
                (lp, lq)
            } else {
                (FEE::zero(), FEE::zero())
            };
            w.push(ext_word(&p));
            w.push(ext_word(&q));
            w.push(ext_word(&want));
            w.resize(64, base_word(FE::zero()));
            w
        };
        let runs = |p: &LfmProgram, w: Vec<LfmWord>| execute(p, &[w]).is_ok();
        for any in [false, true] {
            let want = native(any);
            assert!(
                runs(&build(any, false), words(any, want)),
                "any_local {any}: the muxed stride's sum is native"
            );
            assert!(
                !runs(&build(any, true), words(any, want)),
                "any_local {any}: the other stride is refused"
            );
            // Non-vacuous: the mutant's sum is another value (its program asserting that value
            // executes).
            let other = {
                let (walk, live, _) = case(any);
                let l2 = lambda * lambda;
                let l3 = l2 * lambda;
                let l4 = l3 * lambda;
                let stride = if any { l3 } else { l4 * lambda };
                let mut v = FEE::zero();
                let mut w = FEE::one();
                let mut rho = 0usize;
                for i in 0..walk.len() {
                    if live[i] == 1 {
                        let s = walk[i] as usize;
                        v += w * if global[s] {
                            rho += 1;
                            lambda * pv[rho - 1] + l2 * qv[rho - 1]
                        } else {
                            l3 * lp + l4 * lq
                        };
                    }
                    w *= stride;
                }
                v
            };
            assert_ne!(other, want, "any_local {any}: the strides differ");
            assert!(
                runs(&build(any, true), words(any, other)),
                "any_local {any}: the mutant computes the other stride's sum"
            );
        }
    }

    /// ★ D10 for PAGE_* (the lead's condition (3) / (4)): the base halves from a hinted aux cell
    /// equal the page AIR's two constants (`word_memory::halves` of the admitted base) at a low
    /// page, the stack page (0xFFFF_FFFF_FFFC_0000: aux 0xFFFFFFC0, halves 0xFFFC0000 /
    /// 0xFFFFFFFF), two aux words that differ only in the sign bit, the top page 0xFFFF_F800_0000_0000
    /// and the absent encoding (aux 0: both zero). An aux past 2^32 is refused (the recomposition).
    #[test]
    fn page_base_halves_from_aux_are_the_page_airs_constants() {
        use crate::block_whir::slot_plan::page_base_of_aux;
        let build = || {
            let mut b = LfmBuilder::new();
            let a = b.declare_arena(1);
            let aux = b.hint_felt(a, 0);
            let (lo, hi) = emit_page_base_halves(&mut b, aux);
            b.public(lo.as_cell());
            b.public(hi.as_cell());
            compile(b.finish())
        };
        let p = build();
        let run = |aux: u64| -> Option<(u64, u64)> {
            execute(&p, &[vec![base_word(FE::from(aux))]])
                .ok()
                .map(|o| {
                    let v: Vec<u64> = o
                        .public_words
                        .iter()
                        .map(|(_, w)| crate::lfm::word::word_as_base(w).expect("base").canonical())
                        .collect();
                    (v[0], v[1])
                })
        };
        for aux in [
            0u32,
            0x40,
            0xE00,
            0xF_F000,
            0x7FFF_FFC0,
            0xFFFF_FFC0,
            0x8000_0000,
        ] {
            let base = page_base_of_aux(aux);
            let (lo, hi) = crate::tables::word_memory::halves(base);
            assert_eq!(
                run(u64::from(aux)),
                Some((u64::from(lo), u64::from(hi))),
                "aux {aux:#x} (base {base:#x})"
            );
        }
        assert_eq!(
            run(0xFFFF_FFC0),
            Some((0xFFFC_0000, 0xFFFF_FFFF)),
            "the stack page"
        );
        assert_ne!(run(0x7FFF_FFC0), run(0xFFFF_FFC0), "the sign bit alone");
        assert_eq!(run(1 << 32), None, "aux past 2^32 is refused");
    }

    /// Review R-ROUTE2-DESC-LEAF H2 (the fixed-key form of item 3 (c)): the partition walk and the
    /// rank binding on HINTED walk and live cells (not constants), over five slots (slot order
    /// permuted against member order, one absent slot), presence and ordinals hinted too. The
    /// honest data executes (count 10); two ranks exchanged are refused; a walk that visits a
    /// present slot twice (skipping another) is refused by the partition; a live cell that is not
    /// a prefix is refused; an absent slot with a nonzero rank is refused; a rank moved off its row
    /// (one row up for the last member) is refused.
    /// ★ Review R-ROUTE2-LOCALRANK M1 / M2: the local sites read presence and the local pair at
    /// `walk[i]` from POSITION tables. Positions: 0 global, 1 global ABSENT (before present ones), 2
    /// local-only (pair A), 3 global + local (pair B), 4 global, 5 local-only (pair C). Live steps
    /// visit 3, 0, 5, 4, 2 (not the identity over the local positions), the dead step points at 2
    /// (a present local-only slot). The claimed sum is the native formula over the present tables
    /// in walk order (B, global, C, global, A); the presence site executes; the step list orders
    /// the local pairs B, C, A with the dead step gated off. Mutants: the step-indexed reads (the
    /// old form) refuse the presence site and move the sum; the local term gated by the visited
    /// position's presence counts A twice (another sum).
    #[test]
    fn the_local_sites_read_positions_at_the_walk() {
        use crate::lfm::route2_routing::RoutedMember;
        use crate::tables::types::FEE;
        let global = [true, true, false, true, true, false];
        let presence = [1u64, 0, 1, 1, 1, 1];
        let walk = [3u64, 0, 5, 4, 2, 2];
        let live = [1u64, 1, 1, 1, 1, 0];
        let units = 4usize;
        let unit_present = [1u64, 1, 1, 0];
        let unit_slot = [3u64, 0, 4, 0];
        let fee = |k: u64| FEE::new([FE::from(k), FE::from(3 * k + 1), FE::from(k + 9)]);
        let (pv, qv): (Vec<FEE>, Vec<FEE>) = (0..units as u64)
            .map(|k| (fee(10 + k), fee(40 + k)))
            .unzip();
        let local_pair = |s: usize| match s {
            2 => Some((fee(90), fee(91))),
            3 => Some((fee(92), fee(93))),
            5 => Some((fee(94), fee(95))),
            _ => None,
        };
        let lambda = fee(7);
        // site: 0 presence, 1 claimed sum, 2 the step list.
        let build = |site: usize, mutant: PairingMutant| {
            PAIRING_MUTANT.with(|m| m.set(mutant));
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(64);
            let mut at = 0u32;
            let mut felt = |b: &mut LfmBuilder| {
                at += 1;
                b.hint_felt(a, at - 1)
            };
            let walk_c: Vec<Felt> = (0..6).map(|_| felt(&mut b)).collect();
            let live_c: Vec<Felt> = (0..6).map(|_| felt(&mut b)).collect();
            let pres_c: Vec<Felt> = (0..6).map(|_| felt(&mut b)).collect();
            let members: Vec<RoutedMember> = (0..units)
                .map(|_| RoutedMember {
                    present: felt(&mut b),
                    slot: felt(&mut b),
                    chunks: Vec::new(),
                    leaf_at: Vec::new(),
                    draw_at: Vec::new(),
                })
                .collect();
            let lam = b.hint_word(a, 30).as_ext();
            let claims: Vec<(Ext, Ext)> = (0..units)
                .map(|k| {
                    (
                        b.hint_word(a, 31 + 2 * k as u32).as_ext(),
                        b.hint_word(a, 32 + 2 * k as u32).as_ext(),
                    )
                })
                .collect();
            let locals: Vec<Option<(Ext, Ext)>> = (0..6u32)
                .map(|s| {
                    local_pair(s as usize).map(|_| {
                        (
                            b.hint_word(a, 40 + 2 * s).as_ext(),
                            b.hint_word(a, 41 + 2 * s).as_ext(),
                        )
                    })
                })
                .collect();
            let steps = emit_local_steps(&mut b, &members, &claims, &walk_c, &live_c, &global)
                .expect("steps");
            let pos = emit_local_positions(&mut b, &pres_c, &locals).expect("positions");
            match site {
                0 => emit_local_presence(&mut b, &steps, &pos),
                1 => {
                    let sum = emit_local_claimed_sum(&mut b, lam, &steps, &pos);
                    b.public(sum.as_cell());
                }
                _ => {
                    for (p, q, g) in emit_local_step_list(&mut b, &steps, &pos) {
                        let pg = b.emul_base(p, g);
                        let qg = b.emul_base(q, g);
                        b.public(pg.as_cell());
                        b.public(qg.as_cell());
                    }
                }
            }
            PAIRING_MUTANT.with(|m| m.set(PairingMutant::Honest));
            compile(b.finish())
        };
        let mut words: Vec<_> = walk
            .iter()
            .chain(&live)
            .chain(&presence)
            .map(|&x| base_word(FE::from(x)))
            .collect();
        for k in 0..units {
            words.push(base_word(FE::from(unit_present[k])));
            words.push(base_word(FE::from(unit_slot[k])));
        }
        words.resize(30, base_word(FE::zero()));
        words.push(ext_word(&lambda));
        for k in 0..units {
            words.push(ext_word(&pv[k]));
            words.push(ext_word(&qv[k]));
        }
        words.resize(40, base_word(FE::zero()));
        for s in 0..6 {
            let (p, q) = local_pair(s).unwrap_or((FEE::zero(), FEE::zero()));
            words.push(ext_word(&p));
            words.push(ext_word(&q));
        }
        words.resize(64, base_word(FE::zero()));
        let out = |p: &LfmProgram| -> Option<Vec<FEE>> {
            execute(p, &[words.clone()]).ok().map(|o| {
                o.public_words
                    .iter()
                    .map(|(_, w)| crate::lfm::word::word_as_ext(w).expect("an extension"))
                    .collect()
            })
        };
        // The native sum over the present tables in walk (member) order.
        let (l2, mut want, mut w) = (lambda * lambda, FEE::zero(), FEE::one());
        let (l3, mut rho) = (l2 * lambda, 0usize);
        let (l4, l5) = (l3 * lambda, l3 * l2);
        for i in 0..5 {
            let s = walk[i] as usize;
            let mut inner = FEE::zero();
            if global[s] {
                inner += lambda * pv[rho] + l2 * qv[rho];
                rho += 1;
            }
            if let Some((p, q)) = local_pair(s) {
                inner += l3 * p + l4 * q;
            }
            want += w * inner;
            w *= l5;
        }
        assert!(
            out(&build(0, PairingMutant::Honest)).is_some(),
            "presence: executes"
        );
        assert!(
            out(&build(0, PairingMutant::StepIndexed)).is_none(),
            "presence: the step-indexed read refuses the honest data"
        );
        assert_eq!(
            out(&build(1, PairingMutant::Honest)),
            Some(vec![want]),
            "claimed sum: native"
        );
        for m in [PairingMutant::StepIndexed, PairingMutant::LocalByPresence] {
            let got = out(&build(1, m)).expect("the mutant executes");
            assert_ne!(got, vec![want], "claimed sum: {m:?} moves it");
        }
        let list = out(&build(2, PairingMutant::Honest)).expect("the step list");
        let mut gated: Vec<FEE> = Vec::new();
        for i in 0..6 {
            let s = walk[i] as usize;
            let (p, q) = local_pair(s)
                .filter(|_| live[i] == 1)
                .unwrap_or((FEE::zero(), FEE::zero()));
            gated.extend([p, q]);
        }
        assert_eq!(list, gated, "the step list: B, -, C, -, A, dead step off");
        assert_eq!(&list[..2], &[fee(92), fee(93)], "B first (step 0 visits 3)");
    }

    #[test]
    fn the_partition_and_the_rank_binding_on_hinted_walk_cells() {
        use crate::lfm::route2_open::{EntryMutation, MemberOpenCells, emit_member_partition};
        // Slot widths (kind constants); members 0..4 at slots [2, 0, 3, 1]; slot 4 absent.
        let widths = [3usize, 1, 2, 4, 2];
        let presence = [1u64, 1, 1, 1, 0];
        // Member order m: slots 2, 0, 3, 1 (widths 2, 3, 4, 1): starts 0, 2, 5, 9; count 10.
        let ord0 = [2u64, 9, 0, 5, 0];
        let walk = [2u64, 0, 3, 1, 4];
        let live = [1u64, 1, 1, 1, 0];
        let rank = [1u64, 3, 0, 2, 0];
        let n = widths.len();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena((5 * n) as u32);
        let hint = |b: &mut LfmBuilder, k: usize, s: usize| b.hint_felt(a, (k * n + s) as u32);
        let cells: Vec<MemberOpenCells> = (0..n)
            .map(|s| MemberOpenCells {
                present: hint(&mut b, 0, s),
                ord0: hint(&mut b, 1, s),
                pieces: Vec::new(),
            })
            .collect();
        let walk_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 2, s)).collect();
        let live_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 3, s)).collect();
        let rank_c: Vec<Felt> = (0..n).map(|s| hint(&mut b, 4, s)).collect();
        let slots: Vec<_> = cells.iter().zip(widths).collect();
        let count = emit_member_partition(&mut b, &slots, &walk_c, &live_c, EntryMutation::Honest);
        let ten = b.felt_const(FE::from(10u64));
        b.assert_eq(count, ten);
        let presence_c: Vec<Felt> = cells.iter().map(|c| c.present).collect();
        emit_rank_binding(&mut b, &rank_c, &walk_c, &live_c, &presence_c, false);
        let program = compile(b.finish());
        let run = |cols: [&[u64]; 5]| -> bool {
            let words = cols
                .iter()
                .flat_map(|c| c.iter())
                .map(|&x| base_word(FE::from(x)))
                .collect();
            execute(&program, &[words]).is_ok()
        };
        assert!(
            run([&presence, &ord0, &walk, &live, &rank]),
            "the honest data executes"
        );
        let mut r = rank;
        r.swap(0, 2);
        assert!(
            !run([&presence, &ord0, &walk, &live, &r]),
            "two ranks exchanged"
        );
        let skip = [2u64, 0, 0, 1, 4];
        assert!(
            !run([&presence, &ord0, &skip, &live, &rank]),
            "a walk visiting a slot twice"
        );
        let gap = [1u64, 1, 0, 1, 0];
        assert!(
            !run([&presence, &ord0, &walk, &gap, &rank]),
            "a live cell that is not a prefix"
        );
        let mut r = rank;
        r[4] = 1;
        assert!(
            !run([&presence, &ord0, &walk, &live, &r]),
            "an absent slot's nonzero rank"
        );
        let mut r = rank;
        r[1] = 4;
        assert!(
            !run([&presence, &ord0, &walk, &live, &r]),
            "a rank off its row"
        );
    }

    /// ★ Item 3 (c), review R-ROUTE2-TYPED M2: one program over five slots (slot order permuted
    /// against member order, one absent slot), the rank cells hinted, the walk constants (as the
    /// per-block leaf): the honest ranks execute; two present slots' ranks exchanged (the pairing
    /// moved as data) are refused by the walk's binding; the same exchange with the binding
    /// dropped EXECUTES (no other check here: in the leaf the rebuilt sum is the second layer); an
    /// absent slot with a nonzero rank is refused; a rank read through `ρ` from a member-ordered
    /// table returns the slot's own member's value.
    #[test]
    fn the_walk_binds_each_slots_member_rank() {
        // Members 0..4 laid out as slots: member m at slot `slot[m]`; slot 4 absent.
        let slot = [2usize, 0, 3, 1];
        let n_slots = 5;
        let honest: Vec<u64> = {
            let mut r = vec![0u64; n_slots];
            for (m, &s) in slot.iter().enumerate() {
                r[s] = m as u64;
            }
            r
        };
        let program = |dropped: bool| -> LfmProgram {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(n_slots as u32);
            let rank: Vec<Felt> = (0..n_slots as u32).map(|i| b.hint_felt(a, i)).collect();
            let one = b.felt_const(FE::one());
            let zero = b.felt_const(FE::zero());
            // The walk visits member i's slot at step i; the absent slot is never live.
            let walk: Vec<Felt> = slot
                .iter()
                .chain(&[4])
                .map(|&s| b.felt_const(FE::from(s as u64)))
                .collect();
            let live = vec![one, one, one, one, zero];
            let presence = vec![one, one, one, one, zero];
            emit_rank_binding(&mut b, &rank, &walk, &live, &presence, dropped);
            // A member-ordered value table read at each slot's rank: slot s reads 100 + ρ_s.
            let vals: Vec<super::super::builder::Cell> = (0..4u64)
                .map(|m| super::super::builder::Cell(b.felt_const(FE::from(100 + m)).addr()))
                .collect();
            let t = b.cap_table(&vals);
            for &r in &rank[..4] {
                let v = Felt(b.cap_read_at(t, r).addr());
                b.public(super::super::builder::Cell(v.addr()));
            }
            compile(b.finish())
        };
        let run = |p: &LfmProgram, r: &[u64]| -> Result<Vec<u64>, String> {
            let words = r.iter().map(|&x| base_word(FE::from(x))).collect();
            execute(p, &[words])
                .map(|e| {
                    e.public_words
                        .iter()
                        .map(|(_, w)| crate::lfm::word::word_as_base(w).expect("base").canonical())
                        .collect()
                })
                .map_err(|e| format!("{e:?}"))
        };
        let bound = program(false);
        let free = program(true);
        // Slot s reads its own member's value: 100 + (member at slot s).
        assert_eq!(
            run(&bound, &honest).expect("honest"),
            vec![101, 103, 100, 102]
        );
        let mut swapped = honest.clone();
        swapped.swap(0, 1);
        assert!(
            run(&bound, &swapped).is_err(),
            "a moved pairing is refused by the walk"
        );
        assert_eq!(
            run(&free, &swapped).expect("the binding dropped: executes"),
            vec![103, 101, 100, 102],
            "and pairs slots 0 and 1 with each other's members"
        );
        let mut absent = honest.clone();
        absent[4] = 2;
        assert!(
            run(&bound, &absent).is_err(),
            "an absent slot's rank is zero"
        );
    }

    type Host = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;

    /// Round slots and the reachable degrees of the fixture.
    const K: usize = 8;
    const DEGREES: [usize; 4] = [2, 3, 4, 6];

    fn ext_from(seed: u64) -> FEE {
        FEE::new([
            FE::from(seed),
            FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            FE::from(seed.wrapping_add(0x0F0F_0F0F_0F0F_0F0F)),
        ])
    }

    fn seed() -> Host {
        let mut h = Host::new(b"r2-b5-rounds");
        let _ = h.sample_field_element();
        h
    }

    /// The native run: `nv` rounds of degree `deg` (pseudo-random evaluations), the residual,
    /// the point, then an append and a draw, and the state.
    struct Native {
        claimed: FEE,
        rounds: Vec<Vec<FEE>>,
        point: Vec<FEE>,
        residual: FEE,
        next: FEE,
        state: [u8; 32],
    }

    fn native(nv: usize, deg: usize, salt: u64) -> Native {
        let claimed = ext_from(0xC0 + salt);
        let rounds: Vec<Vec<FEE>> = (0..nv)
            .map(|k| {
                (0..deg)
                    .map(|j| ext_from(salt * 1000 + 31 * k as u64 + j as u64))
                    .collect()
            })
            .collect();
        let proof: Vec<RoundProof<GoldilocksExtension>> = rounds
            .iter()
            .map(|e| RoundProof {
                evaluations: e.clone(),
            })
            .collect();
        let mut host = seed();
        let claim = verify_rounds(&proof, claimed, deg, &mut host).expect("rounds");
        host.append_bytes(b"end");
        let next = host.sample_field_element();
        Native {
            claimed,
            rounds,
            point: claim.point,
            residual: claim.expected_evaluation,
            next,
            state: host.state(),
        }
    }

    /// Arena: the claim, `K` unary live bits, the degree's one-hot, then `K × D_cap` values (zeros
    /// past a round's degree and in dead slots, unless `junk`).
    fn arena(n: &Native, deg: usize, junk: Option<(usize, usize)>) -> Vec<LfmWord> {
        let d_cap = *DEGREES.iter().max().expect("degrees");
        let mut a = vec![ext_word(&n.claimed)];
        a.extend((0..K).map(|k| base_word(FE::from(u64::from(k < n.rounds.len())))));
        a.extend(
            DEGREES
                .iter()
                .map(|&d| base_word(FE::from(u64::from(d == deg)))),
        );
        for k in 0..K {
            for j in 0..d_cap {
                let v = n.rounds.get(k).and_then(|r| r.get(j)).cloned();
                let v = match junk {
                    Some((jk, jj)) if (jk, jj) == (k, j) => ext_from(0xBAD),
                    _ => v.unwrap_or_else(FEE::zero),
                };
                a.push(ext_word(&v));
            }
        }
        a
    }

    fn program(mutation: RoundsMutation) -> LfmProgram {
        let d_cap = *DEGREES.iter().max().expect("degrees");
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena((1 + K + DEGREES.len() + K * d_cap) as u32);
        let mut at = 0u32;
        let mut hint = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(a, at - 1)
        };
        let claimed = Ext(hint(&mut b).addr());
        let cells: Vec<Felt> = (0..K).map(|_| hint(&mut b)).collect();
        let nv = match mask::height_cells(&mut b, cells) {
            mask::Height::Cell(c) => c,
            mask::Height::Const { .. } => unreachable!("cells"),
        };
        let bits: Vec<Felt> = DEGREES.iter().map(|_| hint(&mut b)).collect();
        let _ = emit_degree_onehot(&mut b, &bits, &DEGREES);
        let rounds: Vec<Vec<Ext>> = (0..K)
            .map(|_| (0..d_cap).map(|_| Ext(hint(&mut b).addr())).collect())
            .collect();
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"r2-b5-rounds");
        let _ = t.sample_ext(&mut b);
        let (point, residual) = emit_counted_rounds(
            &mut b,
            &mut t,
            claimed,
            &nv,
            (&bits, &DEGREES),
            &rounds,
            mutation,
        );
        t.absorb_const_bytes(b"end");
        let next = t.sample_ext(&mut b);
        for (r, &live) in point.iter().zip(&nv) {
            let m = b.emul_base(*r, live);
            b.public(m.as_cell());
        }
        b.public(residual.as_cell());
        b.public(next.as_cell());
        let s = t.state_digest(&mut b);
        for &c in s.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    fn run(p: &LfmProgram, arena: Vec<LfmWord>) -> Result<(Vec<FEE>, [u8; 32]), String> {
        let exec = execute(p, &[arena]).map_err(|e| format!("{e:?}"))?;
        let w: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        let n = w.len() - 2;
        let mut state = [0u8; 32];
        for (k, word) in w[n..].iter().enumerate() {
            for (h, lane) in word.iter().enumerate() {
                let v = u32::try_from(lane.canonical()).expect("u32");
                state[16 * k + 4 * h..16 * k + 4 * h + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        Ok((
            w[..n]
                .iter()
                .map(|x| word_as_ext(x).expect("ext"))
                .collect(),
            state,
        ))
    }

    fn want(n: &Native) -> Vec<FEE> {
        let mut w = n.point.clone();
        w.resize(K, FEE::zero());
        w.push(n.residual);
        w.push(n.next);
        w
    }

    /// Every record kind has a degree.
    /// Rd at data shape: a shifted table is a named refusal, an unshifted one of its kind's
    /// degree is admitted, a wrong degree is refused.
    #[test]
    fn a_shifted_table_is_refused_by_name() {
        use stark::multilinear_table::ArgueShape;
        let shape = |degree: usize, shifted: bool| ArgueShape {
            num_vars: 10,
            input_vars: 13,
            degree,
            shifted,
            interactions: 5,
        };
        assert!(check_table_kind("ECREC_W", &shape(4, false)).is_ok());
        let e = check_table_kind("ECREC_W", &shape(4, true)).expect_err("shifted");
        assert!(e.contains("shifted row"), "{e}");
        let e = check_table_kind("ECREC_W", &shape(3, false)).expect_err("degree");
        assert!(e.contains("has degree 3"), "{e}");
        // The no-shift rule alone (route-2 admission at both verifier entries).
        assert!(no_shift("ECREC_W", &shape(4, false)).is_ok());
        let e = no_shift("ECREC_W", &shape(4, true)).expect_err("shifted");
        assert!(e.contains("shifted row"), "{e}");
    }

    /// The predicate on a CONCRETE shifted AIR (HALT with a next-row transition,
    /// `table_airs::create_shifted_halt_air`): its layout's statement is shifted and `no_shift`
    /// refuses it by name; the release HALT at the same shape passes.
    #[test]
    fn a_concrete_shifted_air_is_refused_by_name() {
        use stark::multilinear_table::ArgueShape;
        let opts = crate::lfm::proof::block_base_options_under(
            &crate::block_whir::BlockFormat::DEFAULT.zf,
        );
        let shifted: crate::table_airs::VmAir =
            Box::new(crate::table_airs::create_shifted_halt_air(&opts).with_name("HALT"));
        let release: crate::table_airs::VmAir =
            Box::new(crate::table_airs::create_halt_air(&opts).with_name("HALT"));
        let shape_of = |air: &crate::table_airs::VmAir| {
            let layout = crate::multilinear_prove::layout_of(
                air.as_ref(),
                crate::tables::halt::cols::NUM_COLUMNS,
                4,
            )
            .expect("layout");
            ArgueShape::of(&layout.statement())
        };
        assert!(shape_of(&shifted).shifted);
        assert!(!shape_of(&release).shifted);
        // The admission predicate, without the layout, agrees.
        assert!(reads_shifted_row(shifted.as_ref()));
        assert!(!reads_shifted_row(release.as_ref()));
        let e = no_shift("HALT", &shape_of(&shifted)).expect_err("shifted");
        assert!(e.contains("table HALT") && e.contains("shifted row"), "{e}");
        assert!(no_shift("HALT", &shape_of(&release)).is_ok());
    }

    #[test]
    fn every_record_kind_has_a_degree() {
        for k in crate::block_whir::slot_plan::RECORD_KINDS {
            assert!(kind_degree(k).is_some(), "{k}");
        }
    }

    /// ★ B5 (fourth piece): a group's `degree_max` derived in the program from B1's presence cells
    /// and the kinds' degrees. Over `FFP` schedules (present kinds of degrees {3, 2}, {2}, {2, 4},
    /// none) the program's degree equals the host's maximum (2 for an empty group); the B1 digest
    /// it publishes is the host's, and a presence flipped in the arena publishes another.
    #[test]
    fn a_groups_degree_comes_from_its_present_kinds() {
        use crate::lfm::route2_descriptor::{
            descriptor_arena, descriptor_of, emit_descriptor, slots_of,
        };
        use crate::lfm::route2_routing::group_slots;
        const CLASSES: &str = "FFP";
        const REACH: [usize; 3] = [2, 3, 4];
        let slots = slots_of(CLASSES).expect("slots");
        let kinds: Vec<&str> = slots
            .iter()
            .map(|&(_, k)| crate::block_whir::slot_plan::RECORD_KINDS[k as usize])
            .collect();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a =
            b.declare_arena((slots.len() * crate::lfm::route2_descriptor::SLOT_ARENA_WORDS) as u32);
        let (cells, _) = emit_descriptor(&mut b, a, 0, CLASSES).expect("B1 cells");
        for g in 0..2 {
            let r = group_slots(CLASSES, g).expect("group");
            let bits =
                emit_group_degree(&mut b, &cells[r.clone()], &kinds[r], &REACH).expect("degrees");
            let zero = b.felt_const(FE::zero());
            let mut d = zero;
            for (&x, &deg) in bits.iter().zip(&REACH) {
                let c = b.felt_const(FE::from(deg as u64));
                d = b.mul_add(x, c, d);
            }
            b.public(super::super::builder::Cell(d.addr()));
        }
        let program = compile(b.finish());
        let g1 = group_slots(CLASSES, 1).expect("group 1").start;
        // F slot kinds: 1 ARITH256_DIV (3), 3 BRANCH (4), 8 BYTEWISE (2).
        let cases: [(&[usize], usize, usize); 4] = [
            (&[1, 8, g1 + 8], 3, 2),
            (&[8, g1 + 8, g1 + 3], 2, 4),
            (&[g1 + 1], 2, 3),
            (&[], 2, 2),
        ];
        for (present, d0, d1) in cases {
            let mut records = Vec::new();
            for (s, &(class, kind)) in slots.iter().enumerate() {
                let on = present.contains(&s);
                records.extend([kind, u8::from(on), if on { 5 } else { 0 }, class as u8]);
                records.extend([0u8; 8]);
            }
            let schedule = crate::block_whir::slot_plan::SlotSchedule {
                classes: CLASSES.into(),
                records,
                digest: [0; 32],
                member_slots: Vec::new(),
            };
            let desc = descriptor_of(&schedule).expect("descriptor");
            let words = descriptor_arena(&desc.words);
            let arena: Vec<LfmWord> = words.iter().map(|&w| base_word(FE::from(w))).collect();
            let exec = execute(&program, &[arena.clone()]).expect("executes");
            let pubs: Vec<u64> = exec
                .public_words
                .iter()
                .map(|(_, w)| w[0].canonical())
                .collect();
            assert_eq!(&pubs[2..], &[d0 as u64, d1 as u64], "{present:?}: degrees");
            // A presence flipped (with its height kept consistent at zero): another digest.
            if let Some(&s) = present.first() {
                let mut forged = arena.clone();
                let at = s * crate::lfm::route2_descriptor::SLOT_ARENA_WORDS;
                forged[at + 1] = base_word(FE::zero());
                forged[at + 2] = base_word(FE::zero());
                for k in 0..crate::lfm::route2_descriptor::HEIGHT_CAP {
                    forged[at + crate::lfm::route2_descriptor::RECORD_WORDS + k] =
                        base_word(FE::zero());
                }
                let honest = execute(&program, &[arena]).expect("executes");
                let other = execute(&program, &[forged]).expect("a forged presence executes");
                assert_ne!(
                    honest.public_words[..2],
                    other.public_words[..2],
                    "{present:?}: a presence flipped, same digest"
                );
            }
        }
    }

    /// ★ B5 (third piece): ONE program of `K = 8` round slots and degrees {2, 3, 4, 6} replays the
    /// native `verify_rounds` for every (num_vars_max, degree) in {0, 1, 5, 8} × {2, 3, 4, 6}: the
    /// point, the residual, the next draw after an append and the state. Refused: a non-zero value
    /// past a live round's degree in its final block, a non-zero value in a dead slot, a one-hot
    /// with two bits. Load-bearing mutants: a dead slot that advances the transcript, every round
    /// absorbing `D_cap` values.
    #[test]
    fn counted_constraint_rounds_replay_every_count_and_degree() {
        let honest = program(RoundsMutation::Honest);
        eprintln!(
            "B5 counted rounds (K {K}, degrees {DEGREES:?}): {} instructions",
            honest.instrs.len()
        );
        for nv in [0usize, 1, 5, 8] {
            for (salt, &deg) in DEGREES.iter().enumerate() {
                let n = native(nv, deg, salt as u64 + 1);
                let (got, state) = run(&honest, arena(&n, deg, None))
                    .unwrap_or_else(|e| panic!("nv {nv} degree {deg}: {e}"));
                assert_eq!(got, want(&n), "nv {nv} degree {deg}: point, residual, next");
                assert_eq!(state, n.state, "nv {nv} degree {deg}: state");
            }
        }
        let n = native(5, 3, 9);
        // A value past a live round's degree (degree 3, value 4 of round 0).
        assert!(
            run(&honest, arena(&n, 3, Some((0, 3)))).is_err(),
            "a live tail value"
        );
        // A value in a dead slot (slot 6 of 5 live).
        assert!(
            run(&honest, arena(&n, 3, Some((6, 0)))).is_err(),
            "a dead slot's value"
        );
        // Two degree bits.
        let mut two = arena(&n, 3, None);
        two[1 + K] = base_word(FE::one());
        assert!(run(&honest, two).is_err(), "two degree bits");
        for m in [RoundsMutation::DeadRoundAdvances, RoundsMutation::FullWidth] {
            let p = program(m);
            assert!(
                run(&p, arena(&n, 3, None)).map_or(true, |(g, s)| (g, s) != (want(&n), n.state)),
                "{m:?}"
            );
        }
    }

    /// Members of the rebuilt-sum fixture.
    const M: usize = 4;

    /// A rebuilt-sum case: each member's height and term, the present prefix, the stride.
    struct RebuiltCase {
        heights: [usize; M],
        present: usize,
        local: bool,
        salt: u64,
    }

    impl RebuiltCase {
        fn lambda(&self) -> FEE {
            ext_from(0x1A3 + self.salt)
        }
        fn r(&self) -> Vec<FEE> {
            (0..K)
                .map(|j| ext_from(0x5EED + 17 * self.salt + j as u64))
                .collect()
        }
        fn terms(&self) -> Vec<FEE> {
            (0..M)
                .map(|t| ext_from(0x7E2 + 101 * self.salt + t as u64))
                .collect()
        }
        fn nv(&self) -> usize {
            self.heights[..self.present]
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
        }
        /// Natively: `Σ_t λ^{s·t} · value_t · padding_product(point, n_t)` over the present
        /// tables, the point the first `num_vars_max` challenges.
        fn native(&self) -> FEE {
            let lambda = self.lambda();
            let stride = if self.local {
                lambda.pow(5u64)
            } else {
                lambda.pow(3u64)
            };
            let r = self.r();
            let point = &r[..self.nv()];
            let terms = self.terms();
            let mut acc = FEE::zero();
            let mut w = FEE::one();
            for t in 0..self.present {
                acc += &w
                    * &terms[t]
                    * multilinear::front_loaded::padding_product(point, self.heights[t]);
                w *= &stride;
            }
            acc
        }
        /// Arena: `λ`, the `K` challenges, `nv` in unary, per member (present, `K` unary height
        /// cells, term), then the residual. An absent member's height is zero (an absent B1 slot).
        fn arena(&self, residual: FEE) -> Vec<LfmWord> {
            let bit = |x: bool| base_word(FE::from(u64::from(x)));
            let mut a = vec![ext_word(&self.lambda())];
            a.extend(self.r().iter().map(ext_word));
            a.extend((0..K).map(|j| bit(self.nv() > j)));
            for (t, term) in self.terms().iter().enumerate() {
                let live = t < self.present;
                let h = if live { self.heights[t] } else { 0 };
                a.push(bit(live));
                a.extend((0..K).map(|j| bit(h > j)));
                a.push(ext_word(term));
            }
            a.push(ext_word(&residual));
            a
        }
    }

    /// The rebuilt-sum program: reads the arena, asserts the sum equal to the residual and
    /// publishes it.
    fn rebuilt_program(local: bool, mutation: RebuiltMutation) -> LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena((1 + 2 * K + M * (2 + K) + 1) as u32);
        let mut at = 0u32;
        let mut hint = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(a, at - 1)
        };
        let unary = |b: &mut LfmBuilder, cells: Vec<Felt>| match mask::height_cells(b, cells) {
            mask::Height::Cell(c) => c,
            mask::Height::Const { .. } => unreachable!("cells"),
        };
        let lambda = Ext(hint(&mut b).addr());
        let r: Vec<Ext> = (0..K).map(|_| Ext(hint(&mut b).addr())).collect();
        let cells: Vec<Felt> = (0..K).map(|_| hint(&mut b)).collect();
        let nv = unary(&mut b, cells);
        let mut present = Vec::new();
        let mut heights = Vec::new();
        let mut terms = Vec::new();
        for _ in 0..M {
            let p = hint(&mut b);
            present.push(match mask::presence_cell(&mut b, p) {
                mask::Presence::Cell(c) => c,
                mask::Presence::Const(_) => unreachable!("a cell"),
            });
            let cells: Vec<Felt> = (0..K).map(|_| hint(&mut b)).collect();
            heights.push(unary(&mut b, cells));
            terms.push(Ext(hint(&mut b).addr()));
        }
        let residual = Ext(hint(&mut b).addr());
        let rebuilt = emit_rebuilt_sum(
            &mut b, lambda, local, &present, &terms, &heights, &nv, &r, mutation,
        );
        b.assert_eq_ext(rebuilt, residual);
        b.public(rebuilt.as_cell());
        compile(b.finish())
    }

    fn rebuilt_run(p: &LfmProgram, arena: Vec<LfmWord>) -> Result<FEE, String> {
        let exec = execute(p, &[arena]).map_err(|e| format!("{e:?}"))?;
        word_as_ext(&exec.public_words[0].1).ok_or_else(|| "not an ext".to_string())
    }

    /// ★ B5: phase C's `BatchMismatch` sum with presence and the counted padding. Over members of
    /// mixed heights (one at the group's height, one shorter by several rounds, a zero-height one),
    /// every present prefix 1..4 and both strides, with `num_vars_max` below the `K` round slots (so
    /// dead slots' challenges are live values, not one), the program accepts exactly the native
    /// rebuilt value: a residual one off, a changed present term or a changed live challenge has
    /// no execution. Absent members' terms are junk and do not matter. Load-bearing mutants:
    /// `AbsentCounted`, `PaddingIgnoresCount`, `GlobalStride` each refuse the native residual.
    #[test]
    fn the_rebuilt_sum_is_native_with_presence_and_counted_padding() {
        let honest = [false, true].map(|l| rebuilt_program(l, RebuiltMutation::Honest));
        eprintln!(
            "B5 rebuilt sum (M {M}, K {K}): {} instructions",
            honest[0].instrs.len()
        );
        let mut cases = Vec::new();
        for (salt, heights) in [[5, 3, 5, 0], [2, 6, 1, 6], [4, 4, 4, 4]]
            .iter()
            .enumerate()
        {
            for present in 1..=M {
                for local in [false, true] {
                    cases.push(RebuiltCase {
                        heights: *heights,
                        present,
                        local,
                        salt: salt as u64 * 10 + present as u64,
                    });
                }
            }
        }
        for c in &cases {
            let p = &honest[usize::from(c.local)];
            let what = format!(
                "heights {:?} present {} local {}",
                c.heights, c.present, c.local
            );
            let want = c.native();
            assert_eq!(
                rebuilt_run(p, c.arena(want)).unwrap_or_else(|e| panic!("{what}: {e}")),
                want,
                "{what}"
            );
            assert!(
                rebuilt_run(p, c.arena(want + FEE::one())).is_err(),
                "{what}: a residual one off"
            );
            // A present member's term changed (the term words sit after each member's height).
            let term_at = |t: usize| 1 + 2 * K + t * (2 + K) + 1 + K;
            let mut f = c.arena(want);
            f[term_at(0)] = ext_word(&(c.terms()[0] + FEE::one()));
            assert!(rebuilt_run(p, f).is_err(), "{what}: a present term changed");
            // A live round's challenge changed where it pads a shorter member.
            let short = (0..c.present).find(|&t| c.heights[t] < c.nv());
            if let Some(t) = short {
                let j = c.heights[t];
                let mut f = c.arena(want);
                f[1 + j] = ext_word(&(c.r()[j] + FEE::one()));
                assert!(
                    rebuilt_run(p, f).is_err(),
                    "{what}: a padding challenge changed"
                );
            }
            // Absent members' terms are junk: unchanged answer.
            if c.present < M {
                let mut f = c.arena(want);
                f[term_at(M - 1)] = ext_word(&ext_from(0xBAD));
                assert_eq!(
                    rebuilt_run(p, f).unwrap_or_else(|e| panic!("{what}: junk absent: {e}")),
                    want,
                    "{what}: an absent term is not read"
                );
            }
        }
        // Load-bearing mutants: each refuses the native residual on a case that separates it.
        for (m, case) in [
            (
                RebuiltMutation::AbsentCounted,
                RebuiltCase {
                    heights: [5, 3, 5, 0],
                    present: 2,
                    local: false,
                    salt: 71,
                },
            ),
            (
                RebuiltMutation::PaddingIgnoresCount,
                RebuiltCase {
                    heights: [5, 3, 5, 0],
                    present: 4,
                    local: false,
                    salt: 72,
                },
            ),
            (
                RebuiltMutation::GlobalStride,
                RebuiltCase {
                    heights: [2, 6, 1, 6],
                    present: 3,
                    local: true,
                    salt: 73,
                },
            ),
        ] {
            let p = rebuilt_program(case.local, m);
            assert!(
                rebuilt_run(&p, case.arena(case.native())).is_err(),
                "{m:?} accepts the native residual"
            );
        }
    }
    /// ★ Condition 8: the rebuilt sum at the members' NATIVE indices on a group whose slot order
    /// is not its member order (five slots, slot 2 absent, member order 3, 0, 4, 1), over the
    /// partition walk's own cells: equal to the native `Σ_k stride^k · term(member k)` at both
    /// strides. Mutant: `SlotIndex` (the slot position as the rank) EXECUTES and differs. Refused
    /// by the partition the ranks come from: a walk that visits a slot twice, and one that swaps
    /// two members (each starts off its running position).
    #[test]
    fn the_rebuilt_sum_weighs_each_member_at_its_native_index() {
        use crate::lfm::route2_open::{EntryMutation, MemberOpenCells, emit_member_partition};
        const S: usize = 5;
        let widths = [2usize, 3, 1, 2, 4];
        let present = [1u64, 1, 0, 1, 1];
        let order = [3usize, 0, 4, 1];
        let mut ord0 = [0u64; S];
        let mut pos = 0u64;
        for &s in &order {
            ord0[s] = pos;
            pos += widths[s] as u64;
        }
        let terms: Vec<FEE> = (0..S as u64).map(|i| ext_from(0x7E + 31 * i)).collect();
        let lambda = ext_from(0x1A);
        let program = |local: bool, mutation: RankMutation| -> LfmProgram {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let arena = b.declare_arena((5 * S + 1) as u32);
            let cells: Vec<MemberOpenCells> = (0..S)
                .map(|s| MemberOpenCells {
                    present: b.hint_felt(arena, (2 * s) as u32),
                    ord0: b.hint_felt(arena, (2 * s + 1) as u32),
                    pieces: Vec::new(),
                })
                .collect();
            let walk: Vec<Felt> = (0..S)
                .map(|i| b.hint_felt(arena, (2 * S + i) as u32))
                .collect();
            let live: Vec<Felt> = (0..S)
                .map(|i| b.hint_felt(arena, (3 * S + i) as u32))
                .collect();
            let slot_terms: Vec<Ext> = (0..S)
                .map(|s| b.hint_word(arena, (4 * S + s) as u32).as_ext())
                .collect();
            let lambda = b.hint_word(arena, (5 * S) as u32).as_ext();
            let slots: Vec<(&MemberOpenCells, usize)> = cells.iter().zip(widths).collect();
            let count = emit_member_partition(&mut b, &slots, &walk, &live, EntryMutation::Honest);
            b.public(count.as_cell());
            let sum = emit_rebuilt_sum_member_rank(
                &mut b,
                lambda,
                local,
                &slot_terms,
                &walk,
                &live,
                mutation,
            );
            b.public(sum.as_cell());
            compile(b.finish())
        };
        let arena = |walk: [u64; S]| -> Vec<LfmWord> {
            let mut a = Vec::new();
            for s in 0..S {
                a.push(base_word(FE::from(present[s])));
                a.push(base_word(FE::from(ord0[s])));
            }
            a.extend(walk.iter().map(|&w| base_word(FE::from(w))));
            a.extend([1u64, 1, 1, 1, 0].iter().map(|&l| base_word(FE::from(l))));
            a.extend(terms.iter().map(ext_word));
            a.push(ext_word(&lambda));
            a
        };
        let run = |p: &LfmProgram, a: &[LfmWord]| -> Result<(FE, FEE), String> {
            let e = execute(p, &[a.to_vec()]).map_err(|e| format!("{e:?}"))?;
            let count = e.public_words[0].1[0];
            Ok((count, word_as_ext(&e.public_words[1].1).expect("ext")))
        };
        let honest_walk = [3u64, 0, 4, 1, 0];
        for local in [false, true] {
            let stride = if local {
                lambda * lambda * lambda * lambda * lambda
            } else {
                lambda * lambda * lambda
            };
            let mut want = FEE::zero();
            let mut w = FEE::one();
            for &s in &order {
                want += w * terms[s];
                w *= stride;
            }
            let honest = program(local, RankMutation::Honest);
            let (count, got) = run(&honest, &arena(honest_walk)).expect("executes");
            assert_eq!(count, FE::from(11u64), "the present widths");
            assert_eq!(got, want, "local {local}: the native member indices");
            let slot = program(local, RankMutation::SlotIndex);
            let (_, moved) = run(&slot, &arena(honest_walk)).expect("SlotIndex executes");
            assert_ne!(
                moved, want,
                "local {local}: the slot position is not the rank"
            );
            assert!(
                run(&honest, &arena([3, 0, 3, 1, 0])).is_err(),
                "a slot visited twice"
            );
            assert!(
                run(&honest, &arena([0, 3, 4, 1, 0])).is_err(),
                "two members swapped"
            );
        }
    }

    /// Item 1 (a) pricing (the lead's condition 1): each F / W kind's typed phase-C body at its
    /// capacity ([`kind_capacity`]): the claim split, the member's column reads from a stream
    /// table and [`emit_slot_term`] (the term at the data height and the counted padding over
    /// `K` = 27 slots), in rows by chip (the harness's convention); then for each statement the
    /// rows of the ABSENT slots' bodies a tuple program carries in every F and W group (the class
    /// list's slots minus the members). A fixed program executes every body: an absent slot's is
    /// paid in full (no gating of an instruction stream). Needs `CENSUS_ELF` + `CENSUS_FILES`.
    #[test]
    #[ignore = "route-2 pricing: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_typed_body_rows_of_fresh_statements() {
        use crate::block_whir::slot_plan::{class_list, frame_classes, kind_of};
        use crate::lfm::compiler::{NUM_CHIPS, chip_rows_of};
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        const KK: usize = super::super::route2_descriptor::HEIGHT_CAP;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut rows: BTreeMap<String, usize> = BTreeMap::new();
        let mut blocks: Vec<(String, Vec<(char, BTreeMap<String, usize>)>)> = Vec::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let refs = frame.airs.air_refs();
            let classes = frame_classes(&frame);
            let mut groups = Vec::new();
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let class = classes[g].unwrap_or('?');
                let mut present: BTreeMap<String, usize> = BTreeMap::new();
                for &air in &frame.order[at..at + size] {
                    let kind = kind_of(refs[air].name());
                    *present.entry(kind.clone()).or_default() += 1;
                    if !matches!(class, 'F' | 'W') || rows.contains_key(&kind) {
                        continue;
                    }
                    let cap = kind_capacity(&kind).expect("a capacity");
                    let mut dims = frame.shapes.clone();
                    dims[air].1 = cap;
                    let owned = crate::lfm::whir_block::Shapes::build(&refs, &dims, &[air])
                        .expect("a body");
                    let shape = &owned.table_shapes()[0];
                    let width = shape.num_columns;
                    let kk = crate::lfm::whir_bus::claim_point_vars(shape.bus.len(), 0);
                    let l_cap = 4usize;
                    let mut b = LfmBuilder::new()
                        .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
                        .with_b3_lean(true);
                    let arena = b.declare_arena(1 << 20);
                    let mut i = 0u32;
                    let mut ext = |b: &mut LfmBuilder| {
                        i += 1;
                        b.hint_word(arena, i - 1).as_ext()
                    };
                    let doubled: Vec<Ext> = (0..2 * width.max(2)).map(|_| ext(&mut b)).collect();
                    let r: Vec<Ext> = (0..KK).map(|_| ext(&mut b)).collect();
                    let xi: Vec<Ext> = (0..KK).map(|_| ext(&mut b)).collect();
                    let lambda = ext(&mut b);
                    let z = ext(&mut b);
                    let betas: Vec<Ext> = (0..shape.ir.num_roots().max(1))
                        .map(|_| ext(&mut b))
                        .collect();
                    let alphas: Vec<Ext> = (0..crate::lfm::whir_bus::alpha_powers_read(shape.bus)
                        .max(1))
                        .map(|_| ext(&mut b))
                        .collect();
                    let claim = crate::lfm::route2_routing::MemberClaim {
                        combine: (0..l_cap).map(|_| ext(&mut b)).collect(),
                        point: (0..2 * KK).map(|_| ext(&mut b)).collect(),
                        p: ext(&mut b),
                        q: ext(&mut b),
                    };
                    let mut felt = |b: &mut LfmBuilder| {
                        i += 1;
                        b.hint_felt(arena, i - 1)
                    };
                    let chunks: Vec<Felt> = (0..1 << l_cap).map(|_| felt(&mut b)).collect();
                    let height: Vec<Felt> = (0..KK).map(|_| felt(&mut b)).collect();
                    let nv: Vec<Felt> = (0..KK).map(|_| felt(&mut b)).collect();
                    let present_c = felt(&mut b);
                    let ord0 = felt(&mut b);
                    let stream = super::super::route2_open::emit_stream_table(&mut b, &doubled);
                    let l2 = b.emul(lambda, lambda);
                    let l3 = b.emul(l2, lambda);
                    let from = b.instrs().len();
                    let ctx = crate::lfm::whir_batch::TermContext {
                        r: &r,
                        xi: &xi,
                        betas: &betas,
                        lambdas: [lambda, l2, l3],
                        lambda4: None,
                    };
                    let (interaction, row) = emit_claim_split(
                        &mut b,
                        &claim,
                        &chunks,
                        kk,
                        &height[..cap],
                        SplitMutation::Honest,
                    );
                    let slot = PhaseCSlot {
                        shape,
                        lo: kind_lo(&kind),
                        present: present_c,
                        ord0,
                        height: &height,
                        interaction: &interaction,
                        claim_row: &row,
                        pairs: None,
                        extras: None,
                    };
                    let _ = emit_slot_terms_from_stream(
                        &mut b,
                        &stream,
                        std::slice::from_ref(&slot),
                        &nv,
                        z,
                        &alphas,
                        &ctx,
                    );
                    let mut by = [0usize; NUM_CHIPS];
                    for ins in &b.instrs()[from..] {
                        let (c, n) = chip_rows_of(ins);
                        by[c] += n;
                    }
                    let total: usize = by.iter().sum();
                    println!(
                        "R2TB kind {kind} cap {cap} width {width} rows {total} by chip {by:?}"
                    );
                    rows.insert(kind, total);
                }
                groups.push((class, present));
                at += size;
            }
            let block = path.rsplit('/').next().unwrap_or(path).to_string();
            blocks.push((block, groups));
        }
        // The kinds bank (D-ROUTE2-KINDS-astra option (e)): each heavy F kind's members a block
        // (its bank size at zero margin is the maximum), against Astra's normal bank of 25.
        const HEAVY: [(&str, usize); 10] = [
            ("KECCAK_RND", 4),
            ("ECREC_W", 2),
            ("ECDAS", 6),
            ("KECCAK_W", 2),
            ("BN254", 1),
            ("ECDAS_BN254", 3),
            ("FP254", 1),
            ("FP2_254", 2),
            ("FP381", 2),
            ("FP2_381", 2),
        ];
        let mut most: BTreeMap<&str, usize> = BTreeMap::new();
        for (block, groups) in &blocks {
            let mut per: Vec<usize> = Vec::new();
            for (kind, _) in HEAVY {
                let n: usize = groups
                    .iter()
                    .filter(|(c, _)| *c == 'F')
                    .map(|(_, p)| p.get(kind).copied().unwrap_or(0))
                    .sum();
                let e = most.entry(kind).or_default();
                *e = (*e).max(n);
                per.push(n);
            }
            let over: Vec<&str> = HEAVY
                .iter()
                .zip(&per)
                .filter(|((_, cap), n)| **n > *cap)
                .map(|((k, _), _)| *k)
                .collect();
            println!(
                "R2TB bank block {block}: heavy F members {per:?} over Astra's bank: {over:?}"
            );
        }
        let bank_rows: usize = most
            .iter()
            .map(|(k, n)| n * rows.get(*k).copied().unwrap_or(0))
            .sum();
        let astra_rows: usize = HEAVY
            .iter()
            .map(|(k, n)| n * rows.get(*k).copied().unwrap_or(0))
            .sum();
        println!(
            "R2TB bank census max {most:?}: {} bodies, {bank_rows} rows; Astra's 25: {astra_rows} rows",
            most.values().sum::<usize>()
        );
        // Per statement: present / absent bodies' rows over its F and W groups.
        for (block, groups) in &blocks {
            let (mut pres, mut abs, mut missing) = (0usize, 0usize, 0usize);
            let mut nf = 0usize;
            for (class, present) in groups {
                if !matches!(class, 'F' | 'W') {
                    continue;
                }
                nf += 1;
                for (kind, slots) in class_list(*class) {
                    let have = present.get(kind).copied().unwrap_or(0);
                    match rows.get(kind) {
                        Some(&r) => {
                            pres += have.min(slots) * r;
                            abs += slots.saturating_sub(have) * r;
                        }
                        None => missing += slots.saturating_sub(have),
                    }
                }
            }
            println!(
                "R2TB block {block}: F+W groups {nf}, present-slot body rows {:.3} M, absent-slot body rows {:.3} M (DERIVED {:.3} s at 0.0576 s/M), absent slots of unpriced kinds {missing}",
                pres as f64 / 1e6,
                abs as f64 / 1e6,
                abs as f64 / 1e6 * 0.0576
            );
        }
    }
}

/// M4 (reviews R-ROUTE2-BYPOS M4, R-ROUTE2-D10B M2): the per-slot preprocessed legs in data form,
/// each against the per-table leg's own emitters at the same point (the reference program), with
/// refusal tests and the mutants that show each barrier non-vacuous on the fixture it runs on.
#[cfg(all(test, not(feature = "blake2b-320")))]
mod slot_leg_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_ext};
    use crate::tables::types::FEE;

    const K: usize = super::super::route2_descriptor::HEIGHT_CAP;
    /// The stream's width and the slot's first ordinal in it (columns at `ORD0..`).
    const CELLS: usize = 16;
    const ORD0: usize = 3;

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true)
    }

    fn point() -> Vec<FEE> {
        (0..K)
            .map(|k| {
                FEE::new([
                    FE::from(7 + 13 * k as u64),
                    FE::from(3 * k as u64 + 1),
                    FE::from(1000 - k as u64),
                ])
            })
            .collect()
    }

    /// The per-table leg's values at `r[..h]`: `reference` emits them over hinted coordinates.
    fn reference(h: usize, emit: &dyn Fn(&mut LfmBuilder, &[Ext]) -> Vec<Ext>) -> Vec<FEE> {
        let mut b = builder();
        let a = b.declare_arena(h as u32);
        let r: Vec<Ext> = (0..h).map(|k| b.hint_word(a, k as u32).as_ext()).collect();
        for v in emit(&mut b, &r) {
            b.public(v.as_cell());
        }
        let program = compile(b.finish());
        let words: Vec<LfmWord> = point()[..h].iter().map(ext_word).collect();
        let out = execute(&program, &[words]).expect("the reference executes");
        out.public_words
            .iter()
            .map(|(_, w)| word_as_ext(w).expect("ext"))
            .collect()
    }

    /// One slot: presence `p`, data height `h` (its unary cells), aux, the stream with `values`
    /// at `ORD0..`; `Ok` iff the leg's program executes.
    struct Slot<'a> {
        p: u64,
        h: usize,
        aux: u64,
        values: &'a [FEE],
    }

    fn run(leg: &SlotLeg, slot: &Slot<'_>, mutation: LegMutation) -> Result<(), String> {
        run_with(&|_| leg.clone(), slot, mutation)
    }

    fn bump(values: &[FEE], j: usize) -> Vec<FEE> {
        let mut v = values.to_vec();
        v[j] += FEE::one();
        v
    }

    fn present(h: usize, values: &[FEE]) -> Slot<'_> {
        Slot {
            p: 1,
            h,
            aux: 0,
            values,
        }
    }

    impl Slot<'_> {
        fn shorter(&self) -> Self {
            Slot {
                p: self.p,
                h: self.h - 1,
                aux: self.aux,
                values: self.values,
            }
        }
    }

    const ABSENT: Slot<'static> = Slot {
        p: 0,
        h: 0,
        aux: 0,
        values: &[],
    };

    #[test]
    fn the_ramp_leg_is_offset_at_the_data_height() {
        let leg = SlotLeg::Ramp;
        for h in [1usize, 15, 17, 19] {
            let want = reference(h, &|b, r| {
                vec![super::super::preprocessed::emit_offset_ramp(b, r)]
            });
            run(&leg, &present(h, &want), LegMutation::Honest)
                .unwrap_or_else(|e| panic!("h {h}: honest {e}"));
            assert!(
                run(&leg, &present(h, &bump(&want, 0)), LegMutation::Honest).is_err(),
                "h {h}: a bumped OFFSET value is refused"
            );
            // The non-vacuous mutant: without the value assert the bump executes.
            run(
                &leg,
                &present(h, &bump(&want, 0)),
                LegMutation::NoValueAssert,
            )
            .unwrap_or_else(|e| panic!("h {h}: the mutant executes: {e}"));
            if h > 1 {
                // A slot stated one row-bit shorter with the taller table's values: refused (the
                // ramp is read at the DATA height).
                assert!(
                    run(&leg, &present(h - 1, &want), LegMutation::Honest).is_err(),
                    "h {h}: the values of another height are refused"
                );
            }
        }
        run(&leg, &ABSENT, LegMutation::Honest).expect("an absent ramp slot executes");
    }

    #[test]
    fn the_timestamp_leg_is_cpus_column_at_the_data_height() {
        let leg = SlotLeg::Timestamp;
        for h in [1usize, 17, 21] {
            let want = reference(h, &|b, r| {
                vec![super::super::preprocessed::emit_timestamp_ramp(b, r)]
            });
            run(&leg, &present(h, &want), LegMutation::Honest)
                .unwrap_or_else(|e| panic!("h {h}: honest {e}"));
            assert!(
                run(&leg, &present(h, &bump(&want, 0)), LegMutation::Honest).is_err(),
                "h {h}: a bumped TIMESTAMP value is refused"
            );
            run(
                &leg,
                &present(h, &bump(&want, 0)),
                LegMutation::NoValueAssert,
            )
            .unwrap_or_else(|e| panic!("h {h}: the mutant executes: {e}"));
            if h > 1 {
                assert!(
                    run(&leg, &present(h - 1, &want), LegMutation::Honest).is_err(),
                    "h {h}: the values of another height are refused"
                );
            }
        }
        run(&leg, &ABSENT, LegMutation::Honest).expect("an absent CPU slot executes");
    }

    fn fixed_case(leg: &SlotLeg, vars: usize, want: &[FEE]) {
        run(leg, &present(vars, want), LegMutation::Honest)
            .unwrap_or_else(|e| panic!("2^{vars}: honest {e}"));
        for j in [0, want.len() - 1] {
            assert!(
                run(leg, &present(vars, &bump(want, j)), LegMutation::Honest).is_err(),
                "2^{vars}: column {j} bumped is refused"
            );
            run(
                leg,
                &present(vars, &bump(want, j)),
                LegMutation::NoValueAssert,
            )
            .unwrap_or_else(|e| panic!("2^{vars}: the value mutant executes: {e}"));
        }
        // The height pin: the same values stated one row-bit shorter are refused; without the pin
        // they execute (the closed form reads the fixed point, so only the pin sees the height).
        assert!(
            run(leg, &present(vars - 1, want), LegMutation::Honest).is_err(),
            "2^{vars}: a shorter stated height is refused"
        );
        run(leg, &present(vars - 1, want), LegMutation::NoHeightPin)
            .unwrap_or_else(|e| panic!("2^{vars}: the height mutant executes: {e}"));
        run(leg, &ABSENT, LegMutation::Honest).expect("an absent fixed slot executes");
    }

    #[test]
    fn the_fixed_legs_are_the_per_table_legs() {
        use super::super::preprocessed as pp;
        // KECCAK_RC and SHA256_K: constant columns.
        for columns in [
            crate::tables::keccak_rc::preprocessed_columns(),
            crate::tables::sha256_k::preprocessed_columns(),
        ] {
            let vars = columns[0].len().trailing_zeros() as usize;
            let view: Vec<&[FE]> = columns.iter().map(Vec::as_slice).collect();
            let want = reference(vars, &|b, r| pp::emit_const_mle_at(b, &view, r));
            let leg = SlotLeg::Fixed {
                vars,
                form: FixedLeg::Const(columns.clone()),
            };
            fixed_case(&leg, vars, &want);
        }
        let bitwise = crate::tables::bitwise::NUM_VARS;
        let want = reference(bitwise, &|b, r| {
            pp::emit_bitwise_preprocessed(b, r).to_vec()
        });
        fixed_case(
            &SlotLeg::Fixed {
                vars: bitwise,
                form: FixedLeg::Bitwise,
            },
            bitwise,
            &want,
        );
        let lb = crate::tables::local_bytes::LOG_ROWS;
        let want = reference(lb, &|b, r| pp::emit_local_bytes_preprocessed(b, r).to_vec());
        fixed_case(
            &SlotLeg::Fixed {
                vars: lb,
                form: FixedLeg::LocalBytes,
            },
            lb,
            &want,
        );
        let js = pp::JUMPDEST_STEP_VARS;
        let want = reference(js, &|b, r| {
            pp::emit_jumpdest_step_preprocessed(b, r).to_vec()
        });
        fixed_case(
            &SlotLeg::Fixed {
                vars: js,
                form: FixedLeg::JumpdestStep,
            },
            js,
            &want,
        );
    }

    #[test]
    fn the_register_leg_takes_committed_bytes_from_its_cell() {
        use crate::tables::register::{self, inrow};
        let entry = 0x0001_2340u64;
        let skeleton = inrow::preprocessed_columns(
            &register::register_init_from_entry_point(entry),
            &register::halted_fini(0),
        );
        let vars = inrow::NUM_ROWS.trailing_zeros() as usize;
        for committed in [0u32, 192] {
            // The per-table route's columns: the instance's FINI with the committed bytes.
            let full = inrow::preprocessed_columns(
                &register::register_init_from_entry_point(entry),
                &register::halted_fini(committed),
            );
            let view: Vec<&[FE]> = full.iter().map(Vec::as_slice).collect();
            let want = reference(vars, &|b, r| {
                super::super::preprocessed::emit_const_mle_at(b, &view, r)
            });
            run_register(
                &skeleton,
                vars,
                committed,
                &present(vars, &want),
                LegMutation::Honest,
            )
            .unwrap_or_else(|e| panic!("cb {committed}: honest {e}"));
            assert!(
                run_register(
                    &skeleton,
                    vars,
                    committed + 1,
                    &present(vars, &want),
                    LegMutation::Honest
                )
                .is_err(),
                "cb {committed}: another committed-bytes cell is refused"
            );
            // The non-vacuous mutant: without the value asserts another cell executes.
            run_register(
                &skeleton,
                vars,
                committed + 1,
                &present(vars, &want),
                LegMutation::NoValueAssert,
            )
            .unwrap_or_else(|e| panic!("cb {committed}: the mutant executes: {e}"));
            assert!(
                run_register(
                    &skeleton,
                    vars,
                    committed,
                    &present(vars, &bump(&want, inrow::cols::FINI_0)),
                    LegMutation::Honest
                )
                .is_err(),
                "cb {committed}: FINI_0 bumped is refused"
            );
            run_register(&skeleton, vars, committed, &ABSENT, LegMutation::Honest)
                .expect("an absent REGISTER slot executes");
        }
    }

    /// [`run`] for a REGISTER leg whose committed-bytes cell is a constant of the leg's program.
    fn run_register(
        skeleton: &[Vec<FE>],
        vars: usize,
        committed: u32,
        slot: &Slot<'_>,
        mutation: LegMutation,
    ) -> Result<(), String> {
        run_with(
            &|b: &mut LfmBuilder| SlotLeg::Fixed {
                vars,
                form: FixedLeg::Register {
                    columns: skeleton.to_vec(),
                    committed: b.felt_const(FE::from(u64::from(committed))),
                },
            },
            slot,
            mutation,
        )
    }

    /// [`run`] with the leg built on the program's builder.
    fn run_with(
        leg_of: &dyn Fn(&mut LfmBuilder) -> SlotLeg,
        slot: &Slot<'_>,
        mutation: LegMutation,
    ) -> Result<(), String> {
        let mut b = builder();
        let a = b.declare_arena((K + K + 3 + CELLS) as u32);
        let r: Vec<Ext> = (0..K).map(|k| b.hint_word(a, k as u32).as_ext()).collect();
        let unary: Vec<Felt> = (0..K).map(|k| b.hint_felt(a, (K + k) as u32)).collect();
        let p = b.hint_felt(a, (2 * K) as u32);
        let ord0 = b.hint_felt(a, (2 * K + 1) as u32);
        let aux = b.hint_felt(a, (2 * K + 2) as u32);
        let cells: Vec<Ext> = (0..CELLS)
            .map(|c| b.hint_word(a, (2 * K + 3 + c) as u32).as_ext())
            .collect();
        let table = super::super::route2_open::emit_stream_table(&mut b, &cells);
        let leg = leg_of(&mut b);
        emit_slot_leg(
            &mut b, &leg, &table, p, ord0, &unary, aux, &r, mutation, false,
        )?;
        let program = compile(b.finish());
        let mut words: Vec<LfmWord> = point().iter().map(ext_word).collect();
        words.extend((0..K).map(|k| base_word(FE::from(u64::from(slot.p == 1 && k < slot.h)))));
        words.push(base_word(FE::from(slot.p)));
        words.push(base_word(FE::from(if slot.p == 1 {
            ORD0 as u64
        } else {
            0
        })));
        words.push(base_word(FE::from(slot.aux)));
        let mut stream = vec![FEE::new([FE::from(91u64), FE::from(5u64), FE::zero()]); CELLS];
        for (j, v) in slot.values.iter().enumerate() {
            stream[ORD0 + j] = *v;
        }
        words.extend(stream.iter().map(ext_word));
        execute(&program, &[words])
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn the_page_w_leg_is_its_elf_page_with_presence_and_aux_pinned() {
        let base = 0x0020_0000u64;
        let mut data = vec![0u8; 4096];
        for (i, byte) in data.iter_mut().enumerate().step_by(97) {
            *byte = (i % 251) as u8 + 1;
        }
        let config = crate::tables::page::PageConfig::with_data(base, data);
        let cols = crate::tables::page_w::preprocessed_columns(&config);
        let vars = crate::tables::page_w::NUM_VARS;
        let view: Vec<&[FE]> = cols.iter().map(Vec::as_slice).collect();
        // The per-table route's leg: OFFSET's ramp and the sparse INIT.
        let want = reference(vars, &|b, r| {
            let mut v = vec![super::super::preprocessed::emit_offset_ramp(b, r)];
            v.extend(super::super::preprocessed::emit_sparse_mle_at(
                b,
                &view[1..],
                r,
            ));
            v
        });
        let aux = base >> 12;
        let leg = SlotLeg::Fixed {
            vars,
            form: FixedLeg::PageW {
                init: cols[1..].to_vec(),
                aux,
            },
        };
        let at = |aux: u64, values: &[FEE]| -> Slot<'static> {
            Slot {
                p: 1,
                h: vars,
                aux,
                values: Box::leak(values.to_vec().into_boxed_slice()),
            }
        };
        run(&leg, &at(aux, &want), LegMutation::Honest).expect("honest PAGE_W");
        for j in [0usize, 1, 4] {
            assert!(
                run(&leg, &at(aux, &bump(&want, j)), LegMutation::Honest).is_err(),
                "column {j} bumped is refused"
            );
        }
        // The aux pin: the slot's aux one page off is refused; without the pin it executes.
        assert!(
            run(&leg, &at(aux + 1, &want), LegMutation::Honest).is_err(),
            "another page's aux is refused"
        );
        run(&leg, &at(aux + 1, &want), LegMutation::NoAuxPin).expect("the aux mutant executes");
        // The presence pin: an absent PAGE_W slot (zeros) where the ELF has a data page is
        // refused. B1 gives an absent page slot aux 0, which the aux pin refuses too (a data page
        // at base 0 would have aux 0): the presence mutant runs with the page's aux, so only the
        // presence pin stands between it and execution.
        assert!(
            run(&leg, &ABSENT, LegMutation::Honest).is_err(),
            "an ELF data page's slot absent is refused"
        );
        let absent_at_aux = Slot {
            p: 0,
            h: 0,
            aux,
            values: &[],
        };
        assert!(
            run(&leg, &absent_at_aux, LegMutation::Honest).is_err(),
            "absent at the page's aux is refused (the presence pin)"
        );
        run(&leg, &absent_at_aux, LegMutation::NoPresencePin)
            .expect("the presence mutant executes");
        // A PAGE_W slot past the ELF's data pages is pinned absent.
        let past = SlotLeg::PinnedAbsent;
        run(&past, &ABSENT, LegMutation::Honest).expect("a pinned-absent slot absent executes");
        assert!(
            run(&past, &at(aux, &want), LegMutation::Honest).is_err(),
            "a pinned-absent slot present is refused"
        );
        run(&past, &at(aux, &want), LegMutation::NoPresencePin)
            .expect("the pinned-absent mutant executes");
        // A DENSE page (the prepared stack settles its columns): pins only, no value read.
        let dense = SlotLeg::Fixed {
            vars,
            form: FixedLeg::PageWPrepared { aux },
        };
        let none: &[FEE] = &[];
        run(&dense, &at(aux, none), LegMutation::Honest).expect("a dense PAGE_W slot executes");
        assert!(
            run(&dense, &at(aux + 1, none), LegMutation::Honest).is_err(),
            "a dense page's slot at another aux is refused"
        );
        run(&dense, &at(aux + 1, none), LegMutation::NoAuxPin).expect("its aux mutant executes");
        assert!(
            run(&dense, &absent_at_aux, LegMutation::Honest).is_err(),
            "a dense page's slot absent is refused"
        );
        run(&dense, &absent_at_aux, LegMutation::NoPresencePin)
            .expect("its presence mutant executes");
        assert!(
            run(&dense, &at(aux, none).shorter(), LegMutation::Honest).is_err(),
            "a dense page's slot one row-bit short is refused"
        );
    }
}
